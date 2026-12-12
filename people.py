"""``people.yaml``: who's who, shared by every Hermes profile using the plugin.

```yaml
people:
  jesse:
    name: Jesse
    profiles: [default]                 # chats in this profile are Jesse's unless someone else is identified
    accounts: ["telegram:123456789"]    # <platform>:<id> as Hermes reports the message author
```

A person's id is their name lowercased, the same rule the speakers' voice ID uses, so a voice
enrolled as "Jesse" is the registry's ``jesse`` with nothing to link.

Who wrote a message, in order:
1. an account listed for someone (``telegram:123456789``, or the bare id);
2. an author id that is a person's id (what the speakers send for a recognised voice);
3. the profile's owner (a personal profile on the web UI or the command line);
4. nobody: an unrecognised voice on a shared device, who gets household memories only.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

HEADER = ("# Who's who for supernova-memory, shared by every Hermes profile that uses it.\n"
          "# Edit with `hermes supernova-memory people ...`, or by hand (it is re-read when it changes).\n")


def person_id_for(name: str) -> str:
    """``"Jesse"`` -> ``"jesse"``, ``"Mary Jane"`` -> ``"mary-jane"`` (as the speakers' voice ID does)."""
    pid = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not pid:
        raise ValueError(f"{name!r} has no letters or digits to make an id from")
    if pid in ("household", "hints"):
        raise ValueError(f"{pid!r} is reserved for shared memories")
    return pid


@dataclass
class Person:
    id: str
    name: str
    profiles: list[str] = field(default_factory=list)
    accounts: list[str] = field(default_factory=list)

    def to_yaml(self) -> dict:
        out: dict = {"name": self.name}
        if self.profiles:
            out["profiles"] = list(self.profiles)
        if self.accounts:
            out["accounts"] = list(self.accounts)
        return out


class People:
    """The registry file, re-read whenever it changes on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mtime: Optional[float] = None
        self._people: dict[str, Person] = {}

    def _load(self) -> dict[str, Person]:
        with self._lock:
            try:
                mtime = self.path.stat().st_mtime
            except FileNotFoundError:
                self._mtime, self._people = None, {}
                return self._people
            if mtime == self._mtime:
                return self._people
            data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            people = {}
            for pid, entry in (data.get("people") or {}).items():
                entry = entry or {}
                people[str(pid)] = Person(
                    id=str(pid), name=str(entry.get("name") or pid),
                    profiles=[str(p) for p in entry.get("profiles") or []],
                    accounts=[str(a) for a in entry.get("accounts") or []])
            self._mtime, self._people = mtime, people
            return people

    def all(self) -> list[Person]:
        return list(self._load().values())

    def get(self, pid: Optional[str]) -> Optional[Person]:
        return self._load().get(pid) if pid else None

    def find(self, name_or_id: str) -> Optional[Person]:
        people = self._load()
        key = name_or_id.strip()
        if key in people:
            return people[key]
        try:
            return people.get(person_id_for(key))
        except ValueError:
            return None

    def name(self, pid: Optional[str]) -> str:
        person = self.get(pid)
        return person.name if person else (pid or "someone")

    def owner_of(self, profile: str) -> Optional[Person]:
        for person in self._load().values():
            if profile in person.profiles:
                return person
        return None

    def resolve(self, author_id: Optional[str], platform: str, profile: str) -> Optional[Person]:
        people = self._load()
        if author_id:
            author_id = str(author_id)
            qualified = f"{platform}:{author_id}" if platform else author_id
            for person in people.values():
                if qualified in person.accounts or author_id in person.accounts:
                    return person
            if author_id in people:
                return people[author_id]
        return self.owner_of(profile)

    # -- editing -------------------------------------------------------------------------------

    def save(self, people: list[Person]) -> None:
        body = {"people": {p.id: p.to_yaml() for p in people}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".people.", suffix=".yaml")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(HEADER)
            yaml.safe_dump(body, f, sort_keys=False, allow_unicode=True)
        os.replace(tmp, self.path)
        with self._lock:
            self._mtime = None

    def upsert(self, name: str, profiles: tuple[str, ...] = (), accounts: tuple[str, ...] = ()) -> Person:
        """Add someone, or add profiles/accounts to an existing person. A profile has one owner."""
        pid = person_id_for(name)
        people = {p.id: p for p in self.all()}
        person = people.get(pid) or Person(id=pid, name=name.strip())
        people[pid] = person
        for profile in profiles:
            for other in people.values():
                if other is not person and profile in other.profiles:
                    other.profiles.remove(profile)
            if profile not in person.profiles:
                person.profiles.append(profile)
        for account in accounts:
            if account not in person.accounts:
                person.accounts.append(account)
        self.save(list(people.values()))
        return person

    def unlink(self, pid: str, profiles: tuple[str, ...] = (), accounts: tuple[str, ...] = ()) -> Optional[Person]:
        people = {p.id: p for p in self.all()}
        person = people.get(pid)
        if person is None:
            return None
        person.profiles = [p for p in person.profiles if p not in profiles]
        person.accounts = [a for a in person.accounts if a not in accounts]
        self.save(list(people.values()))
        return person

    def remove(self, pid: str) -> Optional[Person]:
        people = {p.id: p for p in self.all()}
        person = people.pop(pid, None)
        if person is not None:
            self.save(list(people.values()))
        return person
