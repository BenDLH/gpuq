"""The devices paired with the UI, and the one-time codes that pair them.

This machine's browser uses the key in ~/.gpuq/ui_token, which `gpuq ui`
hands it. Any other device pairs once: a page that is already paired, or
`gpuq pair`, makes a six-digit code; the new device sends that code with a
name and gets a key of its own. Only a hash of each key is kept, and each
device can be revoked by itself.

A six-digit code can be guessed, so there is one code at a time, it works
once, it lasts two minutes, and a few wrong tries end it.
"""

import hashlib
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

from gpuq.store import gpuq_home, utc_now

CODE_SECONDS = 120
CODE_TRIES = 5
NAME_LIMIT = 40
# How stale a device's last-seen time may get before a request updates it,
# so a page asking every 2 s does not write every 2 s.
SEEN_EVERY_SECONDS = 60

SCHEMA = """
create table if not exists devices (
  id text primary key,
  name text not null,
  key_hash text not null unique,
  added_at text not null,
  seen_at text
);
create table if not exists pairing_codes (
  code_hash text primary key,
  expires_at text not null,
  wrong_tries integer not null default 0
);
"""


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    added_at: datetime
    seen_at: datetime | None


@dataclass(frozen=True)
class PairingCode:
    code: str
    expires_at: datetime

    @property
    def spaced(self) -> str:
        """The code as it is shown, e.g. "482 913"."""
        return f"{self.code[:3]} {self.code[3:]}"


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _device(row: sqlite3.Row) -> Device:
    return Device(id=row["id"], name=row["name"], added_at=datetime.fromisoformat(row["added_at"]),
                  seen_at=datetime.fromisoformat(row["seen_at"]) if row["seen_at"] else None)


def clean_name(name: str) -> str:
    return " ".join(str(name or "").split())[:NAME_LIMIT] or "Device"


class Devices:
    """Kept in the queue's own SQLite file, beside the jobs."""

    def __init__(self, home: Path | None = None):
        self.path = (home or gpuq_home()) / "gpuq.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def new_code(self) -> PairingCode:
        """A code for the next device to pair, replacing any code not yet used."""
        code = f"{secrets.randbelow(10 ** 6):06d}"
        expires_at = utc_now() + timedelta(seconds=CODE_SECONDS)
        with self._connect() as db:
            db.execute("begin immediate")
            db.execute("delete from pairing_codes")
            db.execute("insert into pairing_codes (code_hash, expires_at) values (?, ?)",
                       (_hash(code), expires_at.isoformat()))
        return PairingCode(code, expires_at)

    def pair(self, code: str, name: str) -> tuple[Device, str] | None:
        """The new device and its key, or None for a wrong or expired code, which counts against the code."""
        given = "".join(character for character in str(code) if character.isdigit())
        now = utc_now()
        with self._connect() as db:
            db.execute("begin immediate")
            db.execute("delete from pairing_codes where expires_at <= ?", (now.isoformat(),))
            row = db.execute("select code_hash from pairing_codes").fetchone()
            if row is None:
                return None
            if len(given) != 6 or not secrets.compare_digest(row["code_hash"], _hash(given)):
                db.execute("update pairing_codes set wrong_tries = wrong_tries + 1")
                db.execute("delete from pairing_codes where wrong_tries >= ?", (CODE_TRIES,))
                return None
            db.execute("delete from pairing_codes")
            key = secrets.token_urlsafe(32)
            device = Device(id=secrets.token_hex(4), name=clean_name(name), added_at=now, seen_at=now)
            db.execute("insert into devices (id, name, key_hash, added_at, seen_at) values (?, ?, ?, ?, ?)",
                       (device.id, device.name, _hash(key), now.isoformat(), now.isoformat()))
        return device, key

    def device_for(self, key: str) -> Device | None:
        """The device a key belongs to, noting that it was seen; None for no device."""
        if not key:
            return None
        now = utc_now()
        stale = (now - timedelta(seconds=SEEN_EVERY_SECONDS)).isoformat()
        with self._connect() as db:
            row = db.execute("select * from devices where key_hash = ?", (_hash(key),)).fetchone()
            if row is None:
                return None
            if not row["seen_at"] or row["seen_at"] < stale:
                db.execute("update devices set seen_at = ? where id = ?", (now.isoformat(), row["id"]))
        return _device(row)

    def list(self) -> list[Device]:
        with self._connect() as db:
            return [_device(row) for row in db.execute("select * from devices order by added_at")]

    def revoke(self, device_id: str) -> bool:
        with self._connect() as db:
            return db.execute("delete from devices where id = ?", (device_id,)).rowcount > 0
