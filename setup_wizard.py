"""``hermes memory setup`` (choosing supernova-memory) and ``hermes supernova-memory setup``.

Everything the plugin needs happens here, for the profile being set up:
1. who the profile belongs to (or nobody, for shared devices like the speakers);
2. sorting the built-in MEMORY.md / USER.md notes into people, the household, hints, or SOUL.md;
3. turning the built-in notes off, so memory comes from one place;
4. activating the provider and fetching the embedding model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .embedder import ensure_model
from .memory import HouseholdMemory, data_dir
from .people import Person
from .provider import AUX_TASK, NAME, hermes_root, profile_name
from .store import HINTS, HOUSEHOLD

ENTRY_SEPARATOR = "\n§\n"


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"  {prompt}{suffix}: ").strip()
    except EOFError:
        answer = ""
    return answer or default


def _yes(prompt: str, default: bool = True) -> bool:
    answer = _ask(f"{prompt} ({'Y/n' if default else 'y/N'})").lower()
    return default if not answer else answer.startswith("y")


def builtin_entries(hermes_home: str) -> list[tuple[str, str]]:
    """(file, entry) for every entry in the profile's MEMORY.md and USER.md."""
    out = []
    for name in ("USER.md", "MEMORY.md"):
        path = Path(hermes_home) / "memories" / name
        if path.is_file():
            for entry in path.read_text(encoding="utf-8").split(ENTRY_SEPARATOR):
                if entry.strip():
                    out.append((name, entry.strip()))
    return out


def append_to_soul(hermes_home: str, text: str) -> None:
    """Standing instructions belong in the profile's SOUL.md (always in the prompt), not in memory."""
    soul = Path(hermes_home) / "SOUL.md"
    existing = soul.read_text(encoding="utf-8") if soul.is_file() else ""
    if text.strip() in existing:
        return
    soul.write_text(existing.rstrip() + ("\n\n" if existing.strip() else "") + text.strip() + "\n", encoding="utf-8")


def sort_builtin(mem: HouseholdMemory, hermes_home: str, profile: str) -> None:
    """Ask, entry by entry, where each built-in note belongs. The files themselves are left as they are."""
    entries = builtin_entries(hermes_home)
    if not entries:
        print("  No built-in memory notes to bring over.")
        return
    print(f"\n  {len(entries)} built-in notes. For each one, choose where it goes, or type a person's name"
          " (someone new is added to the registry).")
    for i, (source, entry) in enumerate(entries, 1):
        keys = {str(n + 1): p for n, p in enumerate(mem.people.all())}
        menu = "  ".join([f"{k}) {p.name}" for k, p in keys.items()] +
                         ["h) household", "t) hint (how to handle a kind of question, used when it comes up)",
                          "o) SOUL.md (an instruction that always applies)", "s) skip"])
        print(f"\n  [{i}/{len(entries)}] ({source}) {entry}\n  {menu}")
        while True:
            answer = _ask("→", "s")
            choice = answer.lower()
            if len(answer) > 1 and not choice.isdigit():
                found = mem.people.find(answer) or mem.people.upsert(answer)
                result = mem.remember(entry, found.id, None, source=f"builtin:{profile}")
            elif choice in keys:
                result = mem.remember(entry, keys[choice].id, None, source=f"builtin:{profile}")
            elif choice == "h":
                result = mem.remember(entry, HOUSEHOLD, None, source=f"builtin:{profile}")
            elif choice == "t":
                print("    A hint is found by matching questions, so start with the questions it is for, in everyday\n"
                      "    words, then say what to do: \"Questions about trains, like when is the next train: use\n"
                      "    train_departures.\" Press Enter to keep the note as it is.")
                text = _ask("Hint", entry)
                result = mem.remember(text, HINTS, None, source=f"builtin:{profile}")
            elif choice == "o":
                append_to_soul(hermes_home, entry)
                result = {"saved": "added to SOUL.md"}
            elif choice == "s":
                result = {"saved": "skipped"}
            else:
                print(f"    choose one of: {', '.join([*keys, 'h', 't', 'o', 's'])}")
                continue
            print(f"    ✓ {result.get('saved') or result.get('error')}")
            break


def _choose_owner(mem: HouseholdMemory, profile: str) -> Optional[Person]:
    current = mem.people.owner_of(profile)
    known = ", ".join(p.name for p in mem.people.all()) or "nobody yet"
    print(f"\n  Whose agent is '{profile}'? Chats here are that person's unless someone else is identified.")
    print("  Leave it blank for a shared agent (like the speakers), where only recognised voices are personal.")
    print(f"  People so far: {known}")
    answer = _ask("Name", current.name if current else "")
    if not answer or answer == "-":
        if current:
            mem.people.unlink(current.id, profiles=(profile,))
        return None
    return mem.people.upsert(answer, profiles=(profile,))


def _write_config(hermes_home: str, values: dict) -> None:
    from hermes_cli.config_backend import write_config_keys

    write_config_keys(Path(hermes_home) / "config.yaml", values)


def background_slot(hermes_home: str) -> Optional[int]:
    """The llama-server slot the profile's background tasks are pinned to (the speakers' setup pins them
    away from the voice slot), so learning doesn't evict the conversation's cache. None if unpinned."""
    import yaml
    from collections import Counter

    try:
        config = yaml.safe_load((Path(hermes_home) / "config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    slots = Counter()
    for task, block in (config.get("auxiliary") or {}).items():
        if task == AUX_TASK or not isinstance(block, dict):
            continue
        slot = (block.get("extra_body") or {}).get("id_slot")
        if isinstance(slot, int):
            slots[slot] += 1
    return slots.most_common(1)[0][0] if slots else None


def run_setup(hermes_home: str) -> None:
    profile = profile_name(hermes_home)
    directory = data_dir(hermes_root(hermes_home))
    print(f"\n  supernova-memory for profile '{profile}'")
    print(f"  Shared memory and people registry: {directory}")
    mem = HouseholdMemory(directory)
    try:
        owner = _choose_owner(mem, profile)
        print(f"  ✓ {'owner: ' + owner.name if owner else 'shared agent (no owner)'}")

        entries = builtin_entries(hermes_home)
        if entries and _yes(f"Sort the {len(entries)} built-in MEMORY.md/USER.md notes into the new memory now?"):
            sort_builtin(mem, hermes_home, profile)
        if _yes("Turn off the built-in MEMORY.md/USER.md notes for this profile (memory then comes from "
                "supernova-memory only; the files stay on disk)?"):
            _write_config(hermes_home, {"memory.memory_enabled": False, "memory.user_profile_enabled": False})
            print("  ✓ built-in notes off")

        print("  Fetching the embedding model (once, about 83 MB)...")
        print(f"  ✓ model ready in {ensure_model()}")
        slot = background_slot(hermes_home)
        if slot is not None:
            _write_config(hermes_home, {f"auxiliary.{AUX_TASK}.extra_body.id_slot": slot})
            print(f"  ✓ learning uses llama-server slot {slot}, like this profile's other background tasks")
        _write_config(hermes_home, {"memory.provider": NAME})
        print(f"  ✓ memory provider: {NAME}")
        print("\n  Restart the gateway to use it: hermes gateway restart")
        print(f"  Manage people and facts with: hermes{'' if profile == 'default' else ' -p ' + profile} "
              f"{NAME} --help\n")
    finally:
        mem.close()
