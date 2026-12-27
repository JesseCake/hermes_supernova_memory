"""Learning from a finished conversation: one model call turns the transcript into fact changes.

The model sees the conversation plus the stored facts most related to it (with their ids), and
answers with JSON: facts to add (about a named participant or the household), stored facts to update
with newer information, and stored facts to delete because they are no longer true. Everything it
returns is checked against what it was shown, so it can only touch facts of people who took part.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .store import HINTS, HOUSEHOLD, Fact, Turn

MAX_TURN_CHARS = 800
MAX_TRANSCRIPT_CHARS = 12000
MAX_FACT_CHARS = 300

SYSTEM_PROMPT = """You maintain a household assistant's long-term memory. You read one conversation and \
decide which durable facts to remember.

Remember things that will still matter in weeks or months: names and relationships, preferences, \
routines, plans and dates, health, work, home, possessions, and anything the person asks to be \
remembered. Do not remember small talk, the assistant's own replies, one-off requests (the weather, a \
timer, a song), what time it was, or anything that is only true for the moment.

Do not copy what the assistant's tools already keep and look up when needed: recipes, shopping and \
other lists, reminders and scheduled jobs, timetables, smart-home devices and their settings, files. A \
copy only goes stale. Remember the person's preference or habit behind them instead: "Jesse uses flax \
seed egg instead of egg in baking." is worth keeping; "Jesse has a recipe for pikelets." or "Milk is on \
the shopping list." is not.

Each fact is one short, self-contained sentence in the third person that names who it is about \
("Jesse is allergic to cats.", "Dean's sister Ruth lives in Hobart."). Say "about" with the id of the \
person it concerns, or "household" for things shared by everyone in the home (the house, pets, shared \
plans, the car). Only use the ids listed under People.

When someone explicitly asks the assistant to remember how to handle something ("when I ask about \
trains, use the train tool"), save it with "about": "hints". Write a hint as the kinds of questions it \
is for, in the words people would use, then what to do: "Questions about trains, like when is the next \
train or can I make the 8:30: use the train_departures tool straight away." Only save a hint someone \
asked for. Never make one up from a mistake, a correction or a complaint.

Compare with the stored facts you are shown. If something new replaces a stored fact (a changed \
preference, a moved date), update that fact by its id instead of adding a second one. If the \
conversation shows a stored fact is no longer true, delete it. Do not add what is already stored.

Reply with JSON only, no other text:
{"add": [{"about": "<id>", "fact": "<sentence>"}], "update": [{"id": <id>, "fact": "<sentence>"}], "delete": [<id>]}
Use empty lists when there is nothing to change. Most conversations have nothing worth remembering."""


@dataclass
class Changes:
    add: list[tuple[str, str]] = field(default_factory=list)      # (person or household, text)
    update: list[tuple[int, str]] = field(default_factory=list)   # (fact id, new text)
    delete: list[int] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.add or self.update or self.delete)


# "[Identified by voice: Name]", or the older "[Speaker: Name]" (still in queued turns from before).
_SPEAKER_TAG = re.compile(r"^\s*\[\s*(?:Identified by voice|Speaker)\s*:\s*([^\]\n]{0,60}?)\s*\]\s*",
                          re.IGNORECASE)
# The speakers' stamp: when it was said, not what was said. "[Current Time: 12:38 pm (twelve thirty-eight pm).
# Current Date: Sunday 13 December 2026]", or the older "[Sunday 13 December 2026, 12:38 pm AEDT]" (still in
# conversations from before 27 December 2026). Not only at the start: a conversation's first message has
# "[Via the Kitchen speaker]" or the like in front of it.
_TIME_TAG = re.compile(r"\s*\[\s*(?:Current Time:[^\]\n]{0,120}"
                       r"|[A-Z][a-z]+day \d{1,2} [A-Z][a-z]+ \d{4}, \d{1,2}:\d\d [ap]m(?: [^\]\n]{1,10})?)\s*\]\s*",
                       re.IGNORECASE)
_MEMORY_BLOCK = re.compile(r"<memory-context>.*?</memory-context>\s*", re.DOTALL | re.IGNORECASE)


def speaker_name(text: str) -> Optional[str]:
    """The name in a leading ``[Identified by voice: Name]`` tag (added by the speakers' voice ID), if any."""
    match = _SPEAKER_TAG.match(_MEMORY_BLOCK.sub("", text or ""))
    return match.group(1).strip() or None if match else None


def clean_user_text(text: str) -> str:
    """The person's words, without the speakers' voice and time tags or recalled-memory blocks."""
    return _TIME_TAG.sub(" ", _SPEAKER_TAG.sub("", _MEMORY_BLOCK.sub("", text or "")), count=1).strip()


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def transcript(turns: list[Turn], names: dict[str, str]) -> str:
    lines = []
    for t in turns:
        who = names.get(t.person or "", None) or "Unidentified person"
        lines.append(f"{who}: {_clip(clean_user_text(t.user_text), MAX_TURN_CHARS)}")
        if t.reply.strip():
            lines.append(f"Assistant: {_clip(t.reply, MAX_TURN_CHARS)}")
    text = "\n".join(lines)
    return text if len(text) <= MAX_TRANSCRIPT_CHARS else "…\n" + text[-MAX_TRANSCRIPT_CHARS:]


def build_messages(turns: list[Turn], people: dict[str, str], related: list[Fact]) -> list[dict]:
    """``people``: id -> name of the identified participants. ``related``: stored facts to compare."""
    people_lines = "\n".join(f"- {pid}: {name}" for pid, name in people.items())
    people_lines += f"\n- {HOUSEHOLD}: shared by everyone in the home"
    people_lines += f"\n- {HINTS}: how the assistant should handle a kind of question (only when asked)"
    stored = "\n".join(f"- id {f.id} ({f.person}): {f.text}" for f in related) or "(none)"
    user = (f"People:\n{people_lines}\n\nStored facts that may be related:\n{stored}\n\n"
            f"Conversation:\n{transcript(turns, people)}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _json_object(text: str) -> Optional[dict]:
    text = _THINK.sub("", text or "")
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _fact_text(value) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text[:MAX_FACT_CHARS] if text else None


def parse_changes(reply: str, allowed_people: set[str], shown_ids: set[int]) -> Changes:
    """Validate the model's answer: unknown people, ids it wasn't shown and malformed items are dropped."""
    data = _json_object(reply)
    changes = Changes()
    if not data:
        return changes
    for item in data.get("add") or []:
        if not isinstance(item, dict):
            continue
        about = str(item.get("about") or "").strip().lower()
        text = _fact_text(item.get("fact"))
        if text and (about in allowed_people or about in (HOUSEHOLD, HINTS)):
            changes.add.append((about, text))
    for item in data.get("update") or []:
        if not isinstance(item, dict):
            continue
        try:
            fid = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        text = _fact_text(item.get("fact"))
        if text and fid in shown_ids:
            changes.update.append((fid, text))
    updated = {fid for fid, _ in changes.update}
    for value in data.get("delete") or []:
        try:
            fid = int(value)
        except (TypeError, ValueError):
            continue
        if fid in shown_ids and fid not in updated:
            changes.delete.append(fid)
    return changes
