"""One SQLite file for the whole household: facts (with their vectors), rules, and turns waiting to be learned from.

Facts belong to a person (their id from ``people.yaml``) or to ``household`` (shared with everyone).
Vectors live in a ``sqlite-vec`` table whose rowid is the fact's id. Every Hermes profile using the
plugin opens the same file; SQLite's WAL mode lets the gateway and the command line use it at once.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .embedder import DIMS

HOUSEHOLD = "household"
EVERYWHERE = "*"

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS facts (
    id       INTEGER PRIMARY KEY,
    person   TEXT NOT NULL,
    text     TEXT NOT NULL,
    created  REAL NOT NULL,
    updated  REAL NOT NULL,
    source   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS facts_person ON facts(person);
CREATE VIRTUAL TABLE IF NOT EXISTS fact_vectors USING vec0(
    embedding float[{DIMS}] distance_metric=cosine,
    person text
);
CREATE TABLE IF NOT EXISTS rules (
    id       INTEGER PRIMARY KEY,
    scope    TEXT NOT NULL,
    text     TEXT NOT NULL,
    created  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id        INTEGER PRIMARY KEY,
    agent     TEXT NOT NULL,
    session   TEXT NOT NULL,
    person    TEXT,
    speaker   TEXT,
    user_text TEXT NOT NULL,
    reply     TEXT NOT NULL,
    ts        REAL NOT NULL,
    claimed   REAL,
    attempts  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(agent, session);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass
class Fact:
    id: int
    person: str
    text: str
    updated: float = 0.0
    score: float = 0.0  # cosine similarity to the query, when found by search


@dataclass
class Rule:
    id: int
    scope: str
    text: str


@dataclass
class Turn:
    id: int
    session: str
    person: Optional[str]
    speaker: Optional[str]
    user_text: str
    reply: str
    ts: float


def _blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, np.float32).tobytes()


class MemoryStore:
    def __init__(self, path: Path):
        import sqlite_vec

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        db = sqlite3.connect(str(self.path), timeout=10, check_same_thread=False, isolation_level=None)
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=10000")
        db.executescript(_SCHEMA)
        self._db = db

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- facts ---------------------------------------------------------------------------------

    def add_fact(self, person: str, text: str, vector: np.ndarray, source: str = "") -> int:
        now = time.time()
        with self._lock:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                cur = db.execute("INSERT INTO facts(person, text, created, updated, source) VALUES (?,?,?,?,?)",
                                 (person, text, now, now, source))
                fid = cur.lastrowid
                db.execute("INSERT INTO fact_vectors(rowid, embedding, person) VALUES (?,?,?)",
                           (fid, _blob(vector), person))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return fid

    def update_fact(self, fact_id: int, text: str, vector: np.ndarray) -> bool:
        with self._lock:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT person FROM facts WHERE id=?", (fact_id,)).fetchone()
                if row is None:
                    db.execute("ROLLBACK")
                    return False
                db.execute("UPDATE facts SET text=?, updated=? WHERE id=?", (text, time.time(), fact_id))
                db.execute("DELETE FROM fact_vectors WHERE rowid=?", (fact_id,))
                db.execute("INSERT INTO fact_vectors(rowid, embedding, person) VALUES (?,?,?)",
                           (fact_id, _blob(vector), row[0]))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return True

    def delete_fact(self, fact_id: int) -> Optional[Fact]:
        with self._lock:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT id, person, text, updated FROM facts WHERE id=?", (fact_id,)).fetchone()
                if row is None:
                    db.execute("ROLLBACK")
                    return None
                db.execute("DELETE FROM facts WHERE id=?", (fact_id,))
                db.execute("DELETE FROM fact_vectors WHERE rowid=?", (fact_id,))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return Fact(*row)

    def get_fact(self, fact_id: int) -> Optional[Fact]:
        with self._lock:
            row = self._db.execute("SELECT id, person, text, updated FROM facts WHERE id=?", (fact_id,)).fetchone()
        return Fact(*row) if row else None

    def facts(self, person: Optional[str] = None) -> list[Fact]:
        sql = "SELECT id, person, text, updated FROM facts"
        args: tuple = ()
        if person is not None:
            sql, args = sql + " WHERE person=?", (person,)
        with self._lock:
            return [Fact(*r) for r in self._db.execute(sql + " ORDER BY person, id", args)]

    def count_by_person(self) -> dict[str, int]:
        with self._lock:
            return dict(self._db.execute("SELECT person, COUNT(*) FROM facts GROUP BY person"))

    def search(self, vector: np.ndarray, person: str, k: int = 3, min_score: float = 0.0) -> list[Fact]:
        """The ``k`` facts of one person (or ``household``) nearest the query, best first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT v.rowid, v.distance, f.person, f.text, f.updated FROM fact_vectors v "
                "JOIN facts f ON f.id = v.rowid "
                "WHERE v.embedding MATCH ? AND k = ? AND v.person = ? ORDER BY v.distance",
                (_blob(vector), int(k), person)).fetchall()
        hits = [Fact(fid, p, text, upd, 1.0 - dist) for fid, dist, p, text, upd in rows]
        return [h for h in hits if h.score >= min_score]

    def rename_person(self, old: str, new: str) -> int:
        with self._lock:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                n = db.execute("UPDATE facts SET person=? WHERE person=?", (new, old)).rowcount
                db.execute("UPDATE fact_vectors SET person=? WHERE person=?", (new, old))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return n

    # -- rules ---------------------------------------------------------------------------------

    def add_rule(self, scope: str, text: str) -> int:
        with self._lock:
            return self._db.execute("INSERT INTO rules(scope, text, created) VALUES (?,?,?)",
                                    (scope, text, time.time())).lastrowid

    def remove_rule(self, rule_id: int) -> Optional[Rule]:
        with self._lock:
            row = self._db.execute("SELECT id, scope, text FROM rules WHERE id=?", (rule_id,)).fetchone()
            if row:
                self._db.execute("DELETE FROM rules WHERE id=?", (rule_id,))
        return Rule(*row) if row else None

    def rules(self, agent: Optional[str] = None) -> list[Rule]:
        """Rules for one profile (its own plus the ones for everywhere), or all rules."""
        with self._lock:
            if agent is None:
                rows = self._db.execute("SELECT id, scope, text FROM rules ORDER BY id")
            else:
                rows = self._db.execute("SELECT id, scope, text FROM rules WHERE scope IN (?, ?) ORDER BY id",
                                        (EVERYWHERE, agent))
            return [Rule(*r) for r in rows]

    # -- turns waiting for extraction -------------------------------------------------------------

    def queue_turn(self, agent: str, session: str, person: Optional[str], speaker: Optional[str],
                   user_text: str, reply: str) -> None:
        with self._lock:
            self._db.execute("INSERT INTO turns(agent, session, person, speaker, user_text, reply, ts) "
                             "VALUES (?,?,?,?,?,?,?)", (agent, session, person, speaker, user_text, reply, time.time()))

    def sessions_ready(self, agent: str, quiet_s: float, max_turns: int, stale_claim_s: float = 900) -> list[str]:
        """Sessions of this profile whose queued turns are due: quiet for ``quiet_s`` or ``max_turns`` long."""
        now = time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT session, MAX(ts), COUNT(*) FROM turns WHERE agent=? "
                "AND (claimed IS NULL OR claimed < ?) GROUP BY session", (agent, now - stale_claim_s)).fetchall()
        return [s for s, last, n in rows if now - last >= quiet_s or n >= max_turns]

    def claim(self, agent: str, session: str, stale_claim_s: float = 900) -> list[Turn]:
        """Atomically take a session's queued turns (another process may be looking at the same queue)."""
        now = time.time()
        with self._lock:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("UPDATE turns SET claimed=?, attempts=attempts+1 WHERE agent=? AND session=? "
                           "AND (claimed IS NULL OR claimed < ?)", (now, agent, session, now - stale_claim_s))
                rows = db.execute("SELECT id, session, person, speaker, user_text, reply, ts FROM turns "
                                  "WHERE agent=? AND session=? AND claimed=? ORDER BY id",
                                  (agent, session, now)).fetchall()
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return [Turn(*r) for r in rows]

    def finish(self, turn_ids: Iterable[int]) -> None:
        ids = list(turn_ids)
        with self._lock:
            self._db.executemany("DELETE FROM turns WHERE id=?", [(i,) for i in ids])

    def release(self, turn_ids: Iterable[int], max_attempts: int = 3) -> None:
        """Put turns back after a failed extraction; give up on ones that keep failing."""
        ids = list(turn_ids)
        with self._lock:
            self._db.executemany("UPDATE turns SET claimed=NULL WHERE id=?", [(i,) for i in ids])
            self._db.execute("DELETE FROM turns WHERE attempts >= ?", (max_attempts,))

    def queued(self, agent: Optional[str] = None) -> int:
        with self._lock:
            if agent is None:
                return self._db.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            return self._db.execute("SELECT COUNT(*) FROM turns WHERE agent=?", (agent,)).fetchone()[0]
