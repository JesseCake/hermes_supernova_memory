"""The Hermes memory provider: recall before each reply, tools, rules, and learning in the background.

Hermes builds one instance per conversation (each speaker wake, each chat). It is bound to one
profile from ``initialize()``; the data itself is shared by every profile in ``<hermes root>/supernova_memory``.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import MemoryProvider, RecallStatus, ctx_bound, is_trivial_prompt, spawn_context_thread

from . import extract
from .embedder import model_dir, NEEDED
from .memory import HouseholdMemory, data_dir
from .people import Person

logger = logging.getLogger(__name__)

NAME = "supernova-memory"
AUX_TASK = "supernova_memory"
LABEL = "Supernova memory"


def hermes_root(hermes_home: str) -> Path:
    """The Hermes root (``~/.hermes``) above a profile's home, where the shared data lives."""
    try:
        from hermes_constants import get_default_hermes_root

        return Path(get_default_hermes_root(home=hermes_home))
    except Exception:
        home = Path(hermes_home)
        return home.parent.parent if home.parent.name == "profiles" else home


def profile_name(hermes_home: str) -> str:
    home = Path(hermes_home)
    return home.name if home.parent.name == "profiles" else "default"


def _response_text(response: Any) -> str:
    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return str(response or "")
    return getattr(message, "content", None) or ""


def _ask_model(messages: list[dict]) -> str:
    from agent.auxiliary_client import call_llm

    return _response_text(call_llm(task=AUX_TASK, messages=messages, temperature=0, max_tokens=1500, timeout=300))


TOOLS = [
    {
        "name": "remember",
        "description": ("Save a lasting fact to long-term memory: something about the person you are talking with, "
                        "about someone else in the household, or about the household itself. Write one short "
                        "third-person sentence that names who it is about. Facts are also learned automatically "
                        "after conversations, so use this when asked to remember something or for something "
                        "important."),
        "parameters": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "e.g. 'Jesse is allergic to cats.'"},
                "about": {"type": "string",
                          "description": "'me' (the person speaking, the default), a household member's name, "
                                         "or 'household' for things shared by everyone."},
            },
            "required": ["fact"],
        },
    },
    {
        "name": "search_memory",
        "description": ("Search long-term memory. Relevant memories are already added to messages automatically; "
                        "use this to look for something specific, or before forgetting something to find its id."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "forget",
        "description": "Delete a memory that is wrong or no longer true, by its id from search_memory.",
        "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    {
        "name": "add_rule",
        "description": ("Add a lasting behaviour rule when asked to always or never do something "
                        "(e.g. 'Answer time questions by running date.'). Rules apply from the next conversation."),
        "parameters": {
            "type": "object",
            "properties": {
                "rule": {"type": "string", "description": "A short imperative rule."},
                "everywhere": {"type": "boolean",
                               "description": "True to apply in every agent, false (default) for this agent only."},
            },
            "required": ["rule"],
        },
    },
    {
        "name": "remove_rule",
        "description": "Remove a behaviour rule by its id from list_rules.",
        "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    {
        "name": "list_rules",
        "description": "List the behaviour rules in effect, with their ids.",
        "parameters": {"type": "object", "properties": {}},
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}


class SupernovaMemoryProvider(MemoryProvider):
    def __init__(self) -> None:
        self._memory: Optional[HouseholdMemory] = None
        self._profile = "default"
        self._platform = ""
        self._session_id = ""
        self._writes = True
        self._person: Optional[Person] = None
        self._author_is_bot = False
        self._turn = 0
        self._last_count: Optional[int] = None
        self._timer: Optional[threading.Timer] = None
        self._timer_lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._closed = False

    @property
    def name(self) -> str:
        return NAME

    # -- lifecycle -----------------------------------------------------------------------------

    def is_available(self) -> bool:
        try:
            import numpy, onnxruntime, sqlite_vec, tokenizers, yaml  # noqa: F401
        except ImportError:
            return False
        return True

    def unavailable_reason(self) -> str:
        return ("supernova-memory's Python dependencies are missing; run "
                "`hermes plugins enable supernova-memory` or `hermes memory setup` to install them.")

    def initialize(self, session_id: str, **kwargs) -> None:
        hermes_home = kwargs["hermes_home"]
        self._profile = profile_name(hermes_home)
        self._platform = str(kwargs.get("platform") or "")
        self._session_id = session_id
        self._writes = (kwargs.get("agent_context") or "primary") == "primary"
        self._memory = HouseholdMemory(data_dir(hermes_root(hermes_home)))
        owner = self._memory.people.owner_of(self._profile)
        self._person = owner
        if self._writes:
            self._start_worker(self._warm_and_catch_up, "supernova-memory-warm")

    def shutdown(self) -> None:
        self._closed = True
        with self._timer_lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
        worker = self._worker
        if worker and worker.is_alive():
            worker.join(timeout=2)
        if self._memory and not (worker and worker.is_alive()):
            self._memory.close()

    def on_session_switch(self, new_session_id: str, **kwargs) -> None:
        self._session_id = new_session_id
        self._turn = 0

    # -- who is speaking -----------------------------------------------------------------------

    def _resolve(self, author_id: Optional[str]) -> Optional[Person]:
        if self._memory is None:
            return None
        return self._memory.people.resolve(author_id, self._platform, self._profile)

    def on_turn_start(self, turn_number: int, message: str, author_id: Optional[str] = None,
                      author_is_bot: bool = False, **kwargs) -> None:
        self._turn = turn_number
        self._author_is_bot = bool(author_is_bot)
        self._person = self._resolve(author_id)

    # -- recall --------------------------------------------------------------------------------

    def system_prompt_block(self) -> str:
        if self._memory is None:
            return ""
        try:
            return self._memory.rules_block(self._profile)
        except Exception:
            logger.warning("supernova-memory: could not read rules", exc_info=True)
            return ""

    def _model_ready(self) -> bool:
        return self._memory is not None and (
            self._memory.embedder.loaded or all((model_dir() / n).is_file() for n in NEEDED))

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self._last_count = None
        if self._memory is None or is_trivial_prompt(extract.clean_user_text(query)) or not self._model_ready():
            return ""
        try:
            hits = self._memory.recall(query, self._person)
        except Exception:
            logger.warning("supernova-memory: recall failed", exc_info=True)
            return ""
        self._last_count = len(hits)
        parts = []
        if self._person is not None and self._turn <= 1 and not extract._SPEAKER_TAG.match(query or ""):
            parts.append(f"You are talking with {self._person.name}.")
        if hits:
            logger.debug("supernova-memory: recalled %d for %s: %s", len(hits),
                         self._person.id if self._person else "unidentified",
                         "; ".join(f"{h.score:.2f} {h.text[:40]}" for h in hits))
            parts.append(self._memory.format_recall(hits))
        return "\n\n".join(parts)

    def recall_status(self) -> Optional[RecallStatus]:
        if not self._last_count:
            return None
        return RecallStatus(provider_label=LABEL, count=self._last_count)

    # -- tools ---------------------------------------------------------------------------------

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return TOOLS

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        if self._memory is None:
            return json.dumps({"error": "memory is not ready"})
        try:
            result = self._tool(tool_name, args or {})
        except Exception as exc:
            logger.warning("supernova-memory: %s failed", tool_name, exc_info=True)
            result = {"error": f"{tool_name} failed: {exc}"}
        return json.dumps(result, ensure_ascii=False)

    def _tool(self, name: str, args: dict) -> dict:
        mem, person = self._memory, self._person
        if name == "remember":
            if self._author_is_bot:
                return {"error": "Memories can only be saved for people."}
            return mem.remember(str(args.get("fact") or ""), args.get("about"), person,
                                source=f"tool:{self._profile}:{self._session_id}")
        if name == "search_memory":
            hits = mem.search(str(args.get("query") or ""), person)
            return {"results": [mem.describe(h) for h in hits]}
        if name == "forget":
            return mem.forget(int(args.get("id")), person)
        if name == "add_rule":
            text = str(args.get("rule") or "").strip()
            if not text:
                return {"error": "The rule is empty."}
            rule = mem.add_rule(text, self._profile, bool(args.get("everywhere")))
            return {"added": rule.text, "id": rule.id, "applies": "everywhere" if rule.scope == "*" else self._profile,
                    "note": "Takes effect from the next conversation."}
        if name == "remove_rule":
            rule = mem.store.remove_rule(int(args.get("id")))
            return {"removed": rule.text} if rule else {"error": f"No rule with id {args.get('id')}."}
        if name == "list_rules":
            return {"rules": [{"id": r.id, "rule": r.text, "applies": "everywhere" if r.scope == "*" else r.scope}
                              for r in mem.store.rules(self._profile)]}
        return {"error": f"Unknown tool {name}"}

    # -- learning ------------------------------------------------------------------------------

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "",
                  messages: Optional[list[dict[str, Any]]] = None,
                  turn_author: Optional[dict[str, Any]] = None) -> None:
        if self._memory is None or not self._writes:
            return
        author = turn_author if isinstance(turn_author, dict) else {}
        if author.get("is_bot") or self._author_is_bot:
            return
        person = self._resolve(author.get("id")) if author else self._person
        session = session_id or self._session_id
        try:
            self._memory.store.queue_turn(self._profile, session, person.id if person else None,
                                          author.get("name"), user_content or "", assistant_content or "")
        except Exception:
            logger.warning("supernova-memory: could not queue the turn", exc_info=True)
            return
        self._arm_timer()

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if self._memory is not None and self._writes:
            self._start_worker(lambda: self._learn_due(force_session=self._session_id), "supernova-memory-learn")

    def _arm_timer(self) -> None:
        if self._closed:
            return
        delay = self._memory.settings.quiet_s + 5
        with self._timer_lock:
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(delay, ctx_bound(self._on_timer))
            self._timer.daemon = True
            self._timer.start()
        # A long conversation is learned from in chunks, without waiting for it to go quiet.
        if self._memory.store.sessions_ready(self._profile, quiet_s=float("inf"),
                                             max_turns=self._memory.settings.max_turns):
            self._start_worker(self._learn_due, "supernova-memory-learn")

    def _on_timer(self) -> None:
        if not self._closed:
            self._start_worker(self._learn_due, "supernova-memory-learn")

    def _start_worker(self, target, name: str) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._worker = spawn_context_thread(target, name=name)
        self._worker.start()

    def _warm_and_catch_up(self) -> None:
        try:
            self._memory.embedder.load()
        except Exception:
            logger.warning("supernova-memory: embedding model unavailable; recall is off until it loads",
                           exc_info=True)
            return
        self._learn_due()

    def _learn_due(self, force_session: str = "") -> None:
        """Learn from every conversation of this profile that is due (including ones a restart left behind)."""
        mem = self._memory
        s = mem.settings
        sessions = mem.store.sessions_ready(self._profile, s.quiet_s, s.max_turns)
        if force_session and force_session not in sessions:
            sessions.append(force_session)
        for session in sessions:
            if self._closed and session != force_session:
                break
            try:
                mem.learn(self._profile, session, _ask_model)
            except Exception:
                logger.warning("supernova-memory: learning from session %s failed (will retry)", session,
                               exc_info=True)

    # -- setup ---------------------------------------------------------------------------------

    def get_config_schema(self) -> list[dict[str, Any]]:
        return []

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        return None

    def post_setup(self, hermes_home: str, config: dict) -> None:
        from .setup_wizard import run_setup

        run_setup(hermes_home)
