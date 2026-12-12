"""``hermes supernova-memory ...``: people, facts, rules, imports and setup.

Hermes shows these commands in profiles whose ``memory.provider`` is supernova-memory. The data is
shared by every profile, so they work on the same people and facts wherever you run them.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import Counter
from pathlib import Path

from .memory import HouseholdMemory, data_dir
from .store import EVERYWHERE, HOUSEHOLD

OLD_SUPERNOVA_DB = Path("~/supernova/data/memory/chromadb/chroma.sqlite3")


def _home() -> str:
    from hermes_constants import get_hermes_home

    return str(get_hermes_home())


def _open() -> tuple[HouseholdMemory, str]:
    from .provider import hermes_root, profile_name

    home = _home()
    return HouseholdMemory(data_dir(hermes_root(home))), profile_name(home)


def _who(mem: HouseholdMemory, pid: str) -> str:
    return HOUSEHOLD if pid == HOUSEHOLD else mem.people.name(pid)


# -- commands ----------------------------------------------------------------------------------

def cmd_status(mem: HouseholdMemory, profile: str, args) -> int:
    owner = mem.people.owner_of(profile)
    print(f"Data:      {mem.dir}")
    print(f"Profile:   {profile} ({'owner ' + owner.name if owner else 'shared, no owner'})")
    counts = mem.store.count_by_person()
    print("Facts:     " + (", ".join(f"{_who(mem, p)} {n}" for p, n in sorted(counts.items())) or "none"))
    print(f"Rules:     {len(mem.store.rules(profile))} for this profile ({len(mem.store.rules())} in all)")
    print(f"Waiting:   {mem.store.queued(profile)} turns to learn from")
    return 0


def cmd_people(mem: HouseholdMemory, profile: str, args) -> int:
    action = args.people_action or "list"
    if action == "list":
        people = mem.people.all()
        if not people:
            print("Nobody yet. Add someone: hermes supernova-memory people add NAME [--profile P] [--account telegram:ID]")
        for p in people:
            extra = []
            if p.profiles:
                extra.append("profiles " + ", ".join(p.profiles))
            if p.accounts:
                extra.append("accounts " + ", ".join(p.accounts))
            print(f"{p.id:<14} {p.name:<16} {'; '.join(extra)}")
        return 0
    if action == "add":
        person = mem.people.upsert(args.name, tuple(args.profile or ()), tuple(args.account or ()))
        print(f"✓ {person.name} ({person.id})")
        return 0
    if action == "unlink":
        person = mem.people.unlink(args.id, tuple(args.profile or ()), tuple(args.account or ()))
        print(f"✓ {person.name}" if person else f"No one with id {args.id!r}")
        return 0 if person else 1
    if action == "remove":
        if mem.store.facts(args.id) and not args.keep_facts:
            print(f"{args.id} still has facts; forget them first, or pass --keep-facts to leave them unowned.")
            return 1
        person = mem.people.remove(args.id)
        print(f"✓ removed {person.name}" if person else f"No one with id {args.id!r}")
        return 0 if person else 1
    return 1


def cmd_facts(mem: HouseholdMemory, profile: str, args) -> int:
    action = args.facts_action or "list"
    if action == "list":
        person = None
        if getattr(args, "person", None):
            found = mem.people.find(args.person)
            person = HOUSEHOLD if args.person == HOUSEHOLD else (found.id if found else args.person)
        if getattr(args, "search", None):
            vector = mem.embedder.embed_one(args.search)
            scopes = [person] if person else [p.id for p in mem.people.all()] + [HOUSEHOLD]
            facts = sorted((h for s in scopes for h in mem.store.search(vector, s, 8, 0.1)), key=lambda h: -h.score)[:12]
            for f in facts:
                print(f"{f.id:>5}  {f.score:.2f}  [{_who(mem, f.person)}] {f.text}")
        else:
            for f in mem.store.facts(person):
                print(f"{f.id:>5}  [{_who(mem, f.person)}] {f.text}")
        return 0
    if action == "add":
        result = mem.remember(args.text, args.about, None, source="cli")
        print(f"✓ {result['saved']} (id {result['id']})" if "saved" in result else result["error"])
        return 0 if "saved" in result else 1
    if action == "forget":
        fact = mem.store.delete_fact(args.id)
        print(f"✓ forgot: {fact.text}" if fact else f"No fact {args.id}")
        return 0 if fact else 1
    return 1


def cmd_rules(mem: HouseholdMemory, profile: str, args) -> int:
    action = args.rules_action or "list"
    if action == "list":
        for r in mem.store.rules(None if getattr(args, "all", False) else profile):
            print(f"{r.id:>4}  [{'everywhere' if r.scope == EVERYWHERE else r.scope}] {r.text}")
        return 0
    if action == "add":
        rule = mem.add_rule(args.text, profile, args.everywhere)
        print(f"✓ rule {rule.id} ({'everywhere' if rule.scope == EVERYWHERE else profile})")
        return 0
    if action == "remove":
        rule = mem.store.remove_rule(args.id)
        print(f"✓ removed: {rule.text}" if rule else f"No rule {args.id}")
        return 0 if rule else 1
    return 1


def read_old_supernova(path: Path) -> list[tuple[str, str]]:
    """(user_id, text) for every memory in the original Supernova's ChromaDB."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT id, key, string_value FROM embedding_metadata "
                          "WHERE key IN ('chroma:document', 'user_id')").fetchall()
    finally:
        db.close()
    by_id: dict = {}
    for rid, key, value in rows:
        by_id.setdefault(rid, {})[key] = value
    out = []
    for entry in by_id.values():
        text = (entry.get("chroma:document") or "").strip()
        if text and text.lower() != "none":
            out.append((entry.get("user_id") or "global", text))
    return out


def cmd_import_supernova(mem: HouseholdMemory, profile: str, args) -> int:
    path = Path(args.path).expanduser()
    if path.is_dir():
        path = path / "chroma.sqlite3"
    if not path.is_file():
        print(f"No ChromaDB database at {path}")
        return 1
    memories = read_old_supernova(path)
    print(f"{len(memories)} memories: " + ", ".join(f"{u} {n}" for u, n in Counter(u for u, _ in memories).items()))
    if args.dry_run:
        for user, text in memories:
            print(f"  [{user}] {text}")
        return 0
    added = updated = 0
    for user, text in memories:
        if user == "global":
            about = HOUSEHOLD
        else:
            about = (mem.people.find(user) or mem.people.upsert(user.replace("-", " ").title())).id
        result = mem.remember(text, about, None, source="supernova-import")
        if result.get("replaced_similar"):
            updated += 1
        elif "saved" in result:
            added += 1
    print(f"✓ {added} added, {updated} matched existing facts")
    return 0


def cmd_import_builtin(mem: HouseholdMemory, profile: str, args) -> int:
    from .setup_wizard import sort_builtin

    sort_builtin(mem, _home(), profile)
    return 0


def cmd_learn(mem: HouseholdMemory, profile: str, args) -> int:
    from .provider import _ask_model

    sessions = mem.store.sessions_ready(profile, quiet_s=0, max_turns=1)
    if not sessions:
        print("Nothing waiting to be learned from.")
    for session in sessions:
        changes = mem.learn(profile, session, _ask_model)
        if changes is not None:
            print(f"session {session}: +{len(changes.add)} ~{len(changes.update)} -{len(changes.delete)}")
            for about, text in changes.add:
                print(f"  + [{_who(mem, about)}] {text}")
            for fid, text in changes.update:
                print(f"  ~ {fid}: {text}")
            for fid in changes.delete:
                print(f"  - {fid}")
    return 0


def cmd_setup(mem: HouseholdMemory, profile: str, args) -> int:
    from .setup_wizard import run_setup

    mem.close()
    run_setup(_home())
    return 0


COMMANDS = {
    "status": cmd_status, "people": cmd_people, "facts": cmd_facts, "rules": cmd_rules,
    "import-supernova": cmd_import_supernova, "import-builtin": cmd_import_builtin,
    "learn": cmd_learn, "setup": cmd_setup,
}


def supernova_memory_command(args: argparse.Namespace) -> int:
    handler = COMMANDS.get(getattr(args, "sm_command", None) or "status")
    mem, profile = _open()
    try:
        return handler(mem, profile, args)
    finally:
        try:
            mem.close()
        except Exception:
            pass


def register_cli(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="sm_command")
    subs.add_parser("status", help="What is stored, and who this profile belongs to")

    people = subs.add_parser("people", help="The people registry").add_subparsers(dest="people_action")
    people.add_parser("list", help="List people")
    p = people.add_parser("add", help="Add someone, or link profiles/accounts to them")
    p.add_argument("name")
    p.add_argument("--profile", action="append", help="A profile that belongs to them (repeatable)")
    p.add_argument("--account", action="append", help="platform:id, e.g. telegram:123456789 (repeatable)")
    p = people.add_parser("unlink", help="Remove profiles/accounts from someone")
    p.add_argument("id")
    p.add_argument("--profile", action="append")
    p.add_argument("--account", action="append")
    p = people.add_parser("remove", help="Remove someone from the registry")
    p.add_argument("id")
    p.add_argument("--keep-facts", action="store_true")

    facts = subs.add_parser("facts", help="Stored facts").add_subparsers(dest="facts_action")
    p = facts.add_parser("list", help="List facts (all, one person's, or the best matches for --search)")
    p.add_argument("--person", help="A name, id, or 'household'")
    p.add_argument("--search")
    p = facts.add_parser("add", help="Add a fact")
    p.add_argument("about", help="A name, or 'household'")
    p.add_argument("text")
    p = facts.add_parser("forget", help="Delete a fact by id")
    p.add_argument("id", type=int)

    rules = subs.add_parser("rules", help="Behaviour rules").add_subparsers(dest="rules_action")
    p = rules.add_parser("list", help="Rules for this profile")
    p.add_argument("--all", action="store_true", help="Every profile's rules")
    p = rules.add_parser("add", help="Add a rule for this profile")
    p.add_argument("text")
    p.add_argument("--everywhere", action="store_true", help="For every profile")
    p = rules.add_parser("remove", help="Remove a rule by id")
    p.add_argument("id", type=int)

    p = subs.add_parser("import-supernova", help="Import memories from the original Supernova (ChromaDB)")
    p.add_argument("path", nargs="?", default=str(OLD_SUPERNOVA_DB))
    p.add_argument("--dry-run", action="store_true")
    subs.add_parser("import-builtin", help="Sort this profile's MEMORY.md/USER.md notes into the memory")
    subs.add_parser("learn", help="Learn now from conversations waiting in the queue")
    subs.add_parser("setup", help="Owner, built-in notes, activation (same as `hermes memory setup`)")
    parser.set_defaults(func=supernova_memory_command)
