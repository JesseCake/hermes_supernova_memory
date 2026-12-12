"""The household memory, without Hermes: recall, remember/forget/search, and learning.

Privacy rule, applied everywhere: someone sees their own facts and the household's. An unidentified
person sees the household's only. Nobody's private facts are recalled for, or editable by, anyone else.
Hints (how to handle a kind of question) belong to the household: everyone gets them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import extract
from .embedder import Embedder, shared_embedder
from .people import People, Person
from .store import HINTS, HOUSEHOLD, Fact, MemoryStore

logger = logging.getLogger(__name__)

DIR_NAME = "supernova_memory"
SAME_FACT = 0.92        # a new fact this close to a stored one restates it: update instead of adding


@dataclass
class Settings:
    min_score: float = 0.33     # cosine similarity a fact needs to be recalled (MiniLM: relevant ~0.35+, unrelated <0.30)
    personal_k: int = 3         # recalled per turn from the person's own facts
    household_k: int = 2        # ... and from the household's
    hint_k: int = 2             # ... and hints
    hint_min_score: float = 0.35  # a little stricter: a hint is an instruction, so only clear matches
    related_k: int = 6          # stored facts shown to the learner per scope
    quiet_s: float = 300.0      # learn from a conversation once it has been quiet this long
    max_turns: int = 20         # ... or once this many turns are waiting


def data_dir(hermes_root: Path) -> Path:
    return Path(hermes_root) / DIR_NAME


class HouseholdMemory:
    def __init__(self, directory: Path, embedder: Optional[Embedder] = None, settings: Optional[Settings] = None):
        self.dir = Path(directory)
        self.store = MemoryStore(self.dir / "memory.db")
        self.people = People(self.dir / "people.yaml")
        self.embedder = embedder or shared_embedder()
        self.settings = settings or Settings()

    def close(self) -> None:
        self.store.close()

    # -- scopes --------------------------------------------------------------------------------

    @staticmethod
    def scopes(person: Optional[Person]) -> list[str]:
        return [person.id, HOUSEHOLD, HINTS] if person else [HOUSEHOLD, HINTS]

    def scope_for(self, about: Optional[str], person: Optional[Person]) -> tuple[Optional[str], str]:
        """Where a fact said by ``person`` and described as ``about`` goes: (scope, or None with a reason)."""
        about = (about or "").strip()
        if about.lower() in ("", "me", "speaker", "self", "user"):
            if person is None:
                return None, ("I don't know who is speaking, so I can only remember this as a household "
                              "fact (about='household').")
            return person.id, ""
        if about.lower() in (HOUSEHOLD, "home", "everyone", "shared", "family"):
            return HOUSEHOLD, ""
        if about.lower() in (HINTS, "hint", "how-to", "howto"):
            return HINTS, ""
        target = self.people.find(about)
        if target is None:
            known = ", ".join(p.name for p in self.people.all()) or "nobody yet"
            return None, f"{about!r} isn't someone I know (known: {known}). Use 'household' for shared facts."
        return target.id, ""

    # -- recall --------------------------------------------------------------------------------

    def recall(self, query: str, person: Optional[Person]) -> list[Fact]:
        query = extract.clean_user_text(query)
        if not query:
            return []
        vector = self.embedder.embed_one(query)
        s = self.settings
        hits: list[Fact] = []
        if person is not None:
            hits += self.store.search(vector, person.id, s.personal_k, s.min_score)
        hits += self.store.search(vector, HOUSEHOLD, s.household_k, s.min_score)
        hits += self.store.search(vector, HINTS, s.hint_k, s.hint_min_score)
        return hits

    def format_recall(self, hits: list[Fact]) -> str:
        facts = [h for h in hits if h.person != HINTS]
        hints = [h for h in hits if h.person == HINTS]
        parts = []
        if facts:
            lines = "\n".join(f"- {h.text}" for h in facts)
            parts.append(f"Things you remember that may be relevant (use them only if they help):\n{lines}")
        if hints:
            lines = "\n".join(f"- {h.text}" for h in hints)
            parts.append(f"How to handle this (the household asked for this):\n{lines}")
        return "\n\n".join(parts)

    # -- tools ---------------------------------------------------------------------------------

    def remember(self, text: str, about: Optional[str], person: Optional[Person], source: str = "") -> dict:
        text = " ".join((text or "").split())[:extract.MAX_FACT_CHARS]
        if not text:
            return {"error": "Nothing to remember."}
        scope, reason = self.scope_for(about, person)
        if scope is None:
            return {"error": reason}
        fid, updated = self._add_or_update(scope, text, source)
        return {"saved": text, "about": self.people.name(scope) if scope not in (HOUSEHOLD, HINTS) else scope,
                "id": fid, "replaced_similar": updated}

    def _add_or_update(self, scope: str, text: str, source: str) -> tuple[int, bool]:
        vector = self.embedder.embed_one(text)
        near = self.store.search(vector, scope, 1, SAME_FACT)
        if near:
            self.store.update_fact(near[0].id, text, vector)
            return near[0].id, True
        return self.store.add_fact(scope, text, vector, source), False

    def search(self, query: str, person: Optional[Person], k: int = 6) -> list[Fact]:
        vector = self.embedder.embed_one(extract.clean_user_text(query) or query)
        hits = [h for scope in self.scopes(person) for h in self.store.search(vector, scope, k, 0.15)]
        return sorted(hits, key=lambda h: -h.score)[:k]

    def forget(self, fact_id: int, person: Optional[Person]) -> dict:
        fact = self.store.get_fact(int(fact_id))
        if fact is None or fact.person not in self.scopes(person):
            return {"error": f"No memory with id {fact_id} that I can change for this person."}
        self.store.delete_fact(fact.id)
        return {"forgotten": fact.text}

    def describe(self, fact: Fact) -> dict:
        return {"id": fact.id, "about": fact.person if fact.person in (HOUSEHOLD, HINTS) else self.people.name(fact.person),
                "fact": fact.text}

    # -- learning ------------------------------------------------------------------------------

    def learn(self, agent: str, session: str, llm: Callable[[list[dict]], str]) -> Optional[extract.Changes]:
        """Claim one session's queued turns and learn from them. None when there was nothing to do."""
        turns = self.store.claim(agent, session)
        if not turns:
            return None
        ids = [t.id for t in turns]
        try:
            changes = self._learn(turns, llm)
        except Exception:
            self.store.release(ids)
            raise
        self.store.finish(ids)
        return changes

    def _learn(self, turns, llm) -> extract.Changes:
        participants = {}
        for t in turns:
            person = self.people.get(t.person)
            if person is not None:
                participants[person.id] = person.name
        if not participants:
            logger.info("supernova-memory: nobody identified in session %s, nothing learned", turns[0].session)
            return extract.Changes()

        # The stored facts most related to what was said, for the participants and the household.
        said = [extract.clean_user_text(t.user_text) for t in turns]
        said = [s for s in said if s]
        related: dict[int, Fact] = {}
        if said:
            vectors = self.embedder.embed(said)
            for scope in [*participants, HOUSEHOLD, HINTS]:
                best: dict[int, Fact] = {}
                for v in vectors:
                    for hit in self.store.search(v, scope, self.settings.related_k, 0.3):
                        if hit.id not in best or hit.score > best[hit.id].score:
                            best[hit.id] = hit
                for hit in sorted(best.values(), key=lambda h: -h.score)[:self.settings.related_k * 2]:
                    related[hit.id] = hit

        messages = extract.build_messages(turns, participants, list(related.values()))
        reply = llm(messages)
        changes = extract.parse_changes(reply, set(participants), set(related))
        source = f"learned:{turns[0].session}"
        for scope, text in changes.add:
            self._add_or_update(scope, text, source)
        for fid, text in changes.update:
            self.store.update_fact(fid, text, self.embedder.embed_one(text))
        for fid in changes.delete:
            self.store.delete_fact(fid)
        logger.info("supernova-memory: learned from session %s (%d turns): +%d ~%d -%d",
                    turns[0].session, len(turns), len(changes.add), len(changes.update), len(changes.delete))
        return changes
