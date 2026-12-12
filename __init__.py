"""supernova-memory: household long-term memory for Hermes, per person, recalled by meaning.

A Hermes memory provider (``memory.provider: supernova-memory``). See README.md.
"""

from __future__ import annotations

import logging

# Said by Supernova speakers while a tool runs (any plugin may define this; nothing else reads it).
SPOKEN_CUES = {
    "remember": "Noting that.",
    "search_memory": "Checking my notes.",
    "forget": "Forgetting that.",
}

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    from .provider import AUX_TASK, LABEL, SupernovaMemoryProvider

    try:
        # Learning runs as its own background task (auxiliary.supernova_memory in config.yaml), so it
        # can have its own model or llama-server slot; setup gives it the slot the profile's other
        # background tasks use.
        ctx.register_auxiliary_task(
            AUX_TASK, display_name=LABEL,
            description="Learns lasting facts from finished conversations")
    except Exception as exc:  # older Hermes, or already registered by another profile's load
        logger.debug("supernova-memory: auxiliary task not registered: %s", exc)
    ctx.register_memory_provider(SupernovaMemoryProvider())
