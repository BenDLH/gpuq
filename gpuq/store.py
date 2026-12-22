"""The job queue, in one SQLite file the CLI and the daemon both write in short transactions."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

QUEUED = "queued"
# Keeps its place in the queue, and the daemon does not start it. Its own state
# rather than a flag, so no query for queued jobs can mistake it for one, an
# older daemon's included.
PAUSED = "paused"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"
FINISHED = (SUCCEEDED, FAILED, CANCELLED, INTERRUPTED)
# Has not started: it holds a place in the queue.
WAITING = (QUEUED, PAUSED)
PAUSED_REASON = "paused until resumed"

# What decides which Python and which tools a bare name such as `python` means:
# a job keeps these from the shell it was added in, so that an activated venv
# or conda environment still counts. Anything else it keeps only when asked
# with `gpuq add --env`, as a shell's environment can hold secrets.
SHELL_ENV = ("PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV")

# Which waiting job goes first. ADDED: the one added first. SHORTEST: the one
# with the shortest estimate, so a quick job need not wait behind a long one.
# Either way `gpuq move` can change the order by hand afterwards.
ADDED = "added"
SHORTEST = "shortest"
ORDERS = (ADDED, SHORTEST)
DEFAULT_ORDER = ADDED

SCHEMA = """
create table if not exists jobs (
  id text primary key,
  seq integer not null,
  label text not null,
  command text not null,
  cwd text not null,
  idle_seconds integer,
  not_before text,
  after_id text,
  skip_platform_wait integer not null default 0,
  state text not null,
  reason text,
  added_at text not null,
  started_at text,
  ended_at text,
  exit_code integer,
  pid integer,
  log_path text not null,
  estimate_seconds integer,
  estimate_runs integer,
  stop_reason text,
  environment text
);
create index if not exists jobs_state_seq on jobs (state, seq);
-- How long pruned jobs took, which estimates still use.
create table if not exists past_runs (
  label text not null,
  command text not null,
  started_at text not null,
  ended_at text not null
);
"""
# Columns added after the table was first made, which an older queue lacks.
# An older daemon reads rows by name, so it carries on beside them.
ADDED_COLUMNS = (("estimate_seconds", "integer"), ("estimate_runs", "integer"), ("stop_reason", "text"),
                 ("environment", "text"))


def gpuq_home() -> Path:
    override = os.environ.get("GPUQ_HOME")
    if override:
        return Path(override)
    # Not under AppData: Windows gives a packaged app (Claude Desktop, and so
    # every shell its sessions run) a private copy of any AppData folder it
    # creates, so the CLI and the daemon the logon task starts would each
    # see a queue of their own.
    return Path.home() / ".gpuq"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime | None) -> str | None:
    return moment.astimezone(timezone.utc).isoformat() if moment else None


def _moment(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


@dataclass(frozen=True)
class Job:
    id: str
    seq: int
    label: str
    command: list[str]
    cwd: str
    idle_seconds: int | None
    not_before: datetime | None
    after: str | None
    skip_platform_wait: bool
    state: str
    reason: str | None
    added_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    exit_code: int | None
    pid: int | None
    log_path: Path
    # How long it should run, in seconds, and how that is known: no runs
    # means it was given with --estimate, a number is how many past runs it
    # is the median of. No seconds means no estimate.
    estimate_seconds: int | None = None
    estimate_runs: int | None = None
    # A running job someone asked the daemon to stop, and why.
    stop_reason: str | None = None
    # What it kept of the shell it was added in (gpuq.process.shell_environment),
    # and what `gpuq add --env` passed. Those values are gone once it has ended.
    environment: dict[str, str | None] | None = None

    @property
    def short_id(self) -> str:
        return self.id[:8]

    @property
    def finished(self) -> bool:
        return self.state in FINISHED

    @property
    def waiting(self) -> bool:
        return self.state in WAITING

    @property
    def passed_env(self) -> list[str]:
        """The names of the variables `gpuq add --env` passed. Their values are never shown."""
        return [name for name in self.environment or {} if name not in SHELL_ENV]


def _job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        seq=row["seq"],
        label=row["label"],
        command=json.loads(row["command"]),
        cwd=row["cwd"],
        idle_seconds=row["idle_seconds"],
        not_before=_moment(row["not_before"]),
        after=row["after_id"],
        skip_platform_wait=bool(row["skip_platform_wait"]),
        state=row["state"],
        reason=row["reason"],
        added_at=_moment(row["added_at"]),
        started_at=_moment(row["started_at"]),
        ended_at=_moment(row["ended_at"]),
        exit_code=row["exit_code"],
        pid=row["pid"],
        log_path=Path(row["log_path"]),
        estimate_seconds=row["estimate_seconds"],
        estimate_runs=row["estimate_runs"],
        stop_reason=row["stop_reason"],
        environment=json.loads(row["environment"]) if row["environment"] else None,
    )


def _forget_passed_env(db: sqlite3.Connection, job_id: str) -> None:
    """Drops the values `gpuq add --env` passed, which can be secrets, once the
    job has ended and needs them no more. Their names stay, for `gpuq show`."""
    row = db.execute("select environment from jobs where id = ?", (job_id,)).fetchone()
    if row is None or not row["environment"]:
        return
    kept = json.loads(row["environment"])
    cleared = {name: value if name in SHELL_ENV else None for name, value in kept.items()}
    if cleared != kept:
        db.execute("update jobs set environment = ? where id = ?", (json.dumps(cleared), job_id))


class AmbiguousId(LookupError):
    pass


class Store:
    def __init__(self, home: Path | None = None):
        self.home = home or gpuq_home()
        self.logs = self.home / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.path = self.home / "gpuq.db"
        with self._connect() as db:
            db.executescript(SCHEMA)
            present = {row["name"] for row in db.execute("pragma table_info(jobs)")}
            for name, kind in ADDED_COLUMNS:
                if name not in present:
                    try:
                        db.execute(f"alter table jobs add column {name} {kind}")
                    except sqlite3.OperationalError as error:
                        # The CLI and the daemon opening an older queue at once.
                        if "duplicate column" not in str(error):
                            raise

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        # What is dropped is overwritten in the file, not only unlinked: it can
        # be a value `gpuq add --env` passed.
        db.execute("pragma secure_delete = on")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(
        self,
        *,
        label: str,
        command: list[str],
        cwd: str,
        idle_seconds: int | None = None,
        not_before: datetime | None = None,
        after: str | None = None,
        skip_platform_wait: bool = False,
        estimate_seconds: int | None = None,
        estimate_runs: int | None = None,
        environment: dict[str, str] | None = None,
        order: str = DEFAULT_ORDER,
    ) -> Job:
        """Queues a job: at the back, or with order SHORTEST in its place by its estimate (see `_place`)."""
        job_id = uuid.uuid4().hex
        with self._connect() as db:
            # Taken before reading where the job goes, so two adds at once
            # cannot both take the same place.
            db.execute("begin immediate")
            seq = self._place(db, estimate_seconds if order == SHORTEST else None, after)
            db.execute(
                "insert into jobs (id, seq, label, command, cwd, idle_seconds, not_before, after_id,"
                " skip_platform_wait, state, added_at, log_path, estimate_seconds, estimate_runs, environment)"
                " values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, seq, label, json.dumps(command), cwd, idle_seconds, _iso(not_before), after,
                 int(skip_platform_wait), QUEUED, _iso(utc_now()), str(self.logs / f"{job_id}.log"),
                 estimate_seconds, estimate_runs, json.dumps(environment) if environment else None),
            )
        return self.get(job_id)

    @staticmethod
    def _place(db: sqlite3.Connection, estimate_seconds: int | None, after: str | None,
               moving: str | None = None) -> int:
        """The seq a job takes: shortest estimate first.

        It goes ahead of the first job that has not started and has a longer
        estimate or none, so behind every job whose estimate is the same or
        shorter. A job with no estimate goes to the back, as does one with
        nothing longer to pass. It never goes ahead of a waiting job it runs
        after. The jobs from its place on move back one, keeping their order,
        and `gpuq move` can still change any of it afterwards. `moving` is a
        job already in the queue that is being placed again.
        """
        target = None
        if estimate_seconds is not None:
            rows = db.execute(
                "select id, seq, estimate_seconds from jobs where state in ('queued', 'paused')"
                " and id is not ? order by seq", (moving,),
            ).fetchall()
            parent = next((row["seq"] for row in rows if after is not None and row["id"] == after), None)
            for row in rows:
                if parent is not None and row["seq"] <= parent:
                    continue
                if row["estimate_seconds"] is None or row["estimate_seconds"] > estimate_seconds:
                    target = row["seq"]
                    break
        if target is None:
            return db.execute(
                "select coalesce(max(seq), 0) + 1 from jobs where id is not ?", (moving,)).fetchone()[0]
        db.execute("update jobs set seq = seq + 1 where seq >= ? and id is not ?", (target, moving))
        return target

    def set_estimate(self, job_id: str, seconds: int, order: str = DEFAULT_ORDER) -> bool:
        """Gives a job that has not ended an estimate by hand; False when it has ended.

        With order SHORTEST a job that has not started takes its place again
        by the new estimate, as `add` would place it, even if it was moved by
        hand before. With order ADDED it keeps its place.
        """
        with self._connect() as db:
            db.execute("begin immediate")
            row = db.execute("select state, after_id from jobs where id = ?", (job_id,)).fetchone()
            if row is None or row["state"] not in (QUEUED, PAUSED, RUNNING):
                return False
            if row["state"] == RUNNING or order != SHORTEST:
                db.execute("update jobs set estimate_seconds = ?, estimate_runs = null where id = ?",
                           (seconds, job_id))
                return True
            seq = self._place(db, seconds, row["after_id"], moving=job_id)
            db.execute("update jobs set estimate_seconds = ?, estimate_runs = null, seq = ? where id = ?",
                       (seconds, seq, job_id))
            return True

    def reorder(self, order: str) -> int:
        """Puts every job that has not started in the order `order` gives them; how many there are.

        Each is placed as `add` would have placed it had the order been this
        one all along, so jobs moved by hand go back to their places.
        """
        if order not in ORDERS:
            raise ValueError(f"order is {' or '.join(ORDERS)}, not {order!r}")
        with self._connect() as db:
            db.execute("begin immediate")
            rows = db.execute(
                "select id, seq, estimate_seconds, after_id, added_at from jobs"
                " where state in ('queued', 'paused') order by seq").fetchall()
            places = [row["seq"] for row in rows]
            ordered = []
            for row in sorted(rows, key=lambda row: (row["added_at"], row["seq"])):
                index = len(ordered)
                if order == SHORTEST and row["estimate_seconds"] is not None:
                    parent = next((i for i, other in enumerate(ordered) if other["id"] == row["after_id"]), -1)
                    index = next((i for i, other in enumerate(ordered) if i > parent and (
                        other["estimate_seconds"] is None or other["estimate_seconds"] > row["estimate_seconds"])),
                        len(ordered))
                ordered.insert(index, row)
            for seq, row in zip(places, ordered):
                db.execute("update jobs set seq = ? where id = ?", (seq, row["id"]))
            return len(ordered)

    def past_durations(self, label: str, command: list[str], limit: int) -> list[float]:
        """How long the latest runs that succeeded took, in seconds, newest first.

        Runs with the same label, or failing that the same command, pruned
        ones too. A failed run is left out: it often stopped early.
        """
        with self._connect() as db:
            for column, value in (("label", label), ("command", json.dumps(command))):
                rows = db.execute(
                    f"select started_at, ended_at from jobs where state = 'succeeded' and {column} = ?"
                    " and started_at is not null and ended_at is not null"
                    f" union all select started_at, ended_at from past_runs where {column} = ?"
                    " order by ended_at desc limit ?",
                    (value, value, limit),
                ).fetchall()
                if rows:
                    return [(_moment(row["ended_at"]) - _moment(row["started_at"])).total_seconds()
                            for row in rows]
        return []

    def get(self, id_or_prefix: str) -> Job:
        """A job by its id or any unique prefix of it."""
        prefix = id_or_prefix.lower().replace("-", "")
        if not prefix or any(character not in "0123456789abcdef" for character in prefix):
            raise LookupError(f"no job {id_or_prefix}")
        with self._connect() as db:
            rows = db.execute(
                "select * from jobs where id like ? order by seq", (prefix + "%",),
            ).fetchall()
        if not rows:
            raise LookupError(f"no job {id_or_prefix}")
        if len(rows) > 1:
            raise AmbiguousId(f"{id_or_prefix} matches {len(rows)} jobs")
        return _job(rows[0])

    def jobs(self, *, include_finished: bool = False) -> list[Job]:
        query = "select * from jobs"
        if not include_finished:
            query += " where state in ('queued', 'paused', 'running')"
        with self._connect() as db:
            return [_job(row) for row in db.execute(query + " order by seq").fetchall()]

    def queued(self) -> list[Job]:
        with self._connect() as db:
            return [_job(row) for row in db.execute(
                "select * from jobs where state = 'queued' order by seq").fetchall()]

    def queued_job(self, job_id: str) -> Job | None:
        """The job as it is now, when it is still queued."""
        with self._connect() as db:
            row = db.execute("select * from jobs where id = ? and state = 'queued'", (job_id,)).fetchone()
        return _job(row) if row else None

    def waiting(self) -> list[Job]:
        """Every job that has not started, paused ones included, in queue order."""
        with self._connect() as db:
            return [_job(row) for row in db.execute(
                "select * from jobs where state in ('queued', 'paused') order by seq").fetchall()]

    def state_of(self, job_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("select state from jobs where id = ?", (job_id,)).fetchone()
        return row["state"] if row else None

    def set_reason(self, job_id: str, reason: str) -> None:
        with self._connect() as db:
            db.execute("update jobs set reason = ? where id = ? and state = 'queued'", (reason, job_id))

    def claim(self, job_id: str) -> bool:
        """Takes a queued job for starting, before its process exists; False when it is no longer queued.

        This and the pause, reschedule and cancel below are one conditional
        UPDATE each, so whichever lands first decides. A paused or cancelled
        job does not start, and a started job cannot be changed. Only
        `request_stop` reaches a running job, and the daemon does the stopping.
        """
        with self._connect() as db:
            cursor = db.execute(
                "update jobs set state = 'running', started_at = ?, ended_at = null, reason = null"
                " where id = ? and state = 'queued'",
                (_iso(utc_now()), job_id),
            )
            return cursor.rowcount == 1

    def set_pid(self, job_id: str, pid: int) -> None:
        with self._connect() as db:
            db.execute("update jobs set pid = ? where id = ? and state = 'running'", (pid, job_id))

    def finish(self, job_id: str, state: str, *, exit_code: int | None = None, reason: str | None = None) -> None:
        with self._connect() as db:
            db.execute(
                "update jobs set state = ?, exit_code = ?, reason = ?, ended_at = ? where id = ?",
                (state, exit_code, reason, _iso(utc_now()), job_id),
            )
            _forget_passed_env(db, job_id)

    def cancel(self, job_id: str, reason: str = "cancelled") -> bool:
        """Only a job that has not started; False otherwise."""
        with self._connect() as db:
            cursor = db.execute(
                "update jobs set state = 'cancelled', reason = ?, ended_at = ?"
                " where id = ? and state in ('queued', 'paused')",
                (reason, _iso(utc_now()), job_id),
            )
            if cursor.rowcount == 1:
                _forget_passed_env(db, job_id)
            return cursor.rowcount == 1

    def request_stop(self, job_id: str, reason: str) -> bool:
        """Asks the daemon to kill a running job; False when it is not running.

        The daemon owns the process, so it stops it at its next look and
        records it cancelled. Asking again keeps the first reason.
        """
        with self._connect() as db:
            cursor = db.execute(
                "update jobs set stop_reason = coalesce(stop_reason, ?) where id = ? and state = 'running'",
                (reason, job_id),
            )
            return cursor.rowcount == 1

    def stop_requested(self, job_id: str) -> str | None:
        """Why a running job is to be stopped; None when nobody asked."""
        with self._connect() as db:
            row = db.execute(
                "select stop_reason from jobs where id = ? and state = 'running'", (job_id,)).fetchone()
        return row["stop_reason"] if row else None

    def pause(self, job_id: str) -> bool:
        """Only a queued job; False otherwise."""
        with self._connect() as db:
            cursor = db.execute(
                "update jobs set state = 'paused', reason = ? where id = ? and state = 'queued'",
                (PAUSED_REASON, job_id),
            )
            return cursor.rowcount == 1

    def resume(self, job_id: str) -> bool:
        """Only a paused job; False otherwise. The daemon gives it a new reason at its next look."""
        with self._connect() as db:
            cursor = db.execute(
                "update jobs set state = 'queued', reason = null where id = ? and state = 'paused'",
                (job_id,),
            )
            return cursor.rowcount == 1

    def reschedule(self, job_id: str, *, idle_seconds: int | None, not_before: datetime | None) -> bool:
        """Replaces the `--when` conditions of a job that has not started; False otherwise.

        A paused job stays paused. A queued job's reason described the old
        conditions, so it goes until the daemon's next look.
        """
        with self._connect() as db:
            cursor = db.execute(
                "update jobs set idle_seconds = ?, not_before = ?,"
                " reason = case when state = 'paused' then reason end"
                " where id = ? and state in ('queued', 'paused')",
                (idle_seconds, _iso(not_before), job_id),
            )
            return cursor.rowcount == 1

    def move(self, job_id: str, direction: str) -> bool:
        """Swaps a job that has not started with its neighbour in the queue; False when it is already at that end."""
        if direction not in ("up", "down"):
            raise ValueError(f"direction is up or down, not {direction!r}")
        with self._connect() as db:
            row = db.execute(
                "select seq from jobs where id = ? and state in ('queued', 'paused')", (job_id,),
            ).fetchone()
            if row is None:
                return False
            seq = row["seq"]
            neighbour = db.execute(
                "select id, seq from jobs where state in ('queued', 'paused') and seq < ? order by seq desc limit 1"
                if direction == "up" else
                "select id, seq from jobs where state in ('queued', 'paused') and seq > ? order by seq limit 1",
                (seq,),
            ).fetchone()
            if neighbour is None:
                return False
            db.execute("update jobs set seq = ? where id = ?", (neighbour["seq"], job_id))
            db.execute("update jobs set seq = ? where id = ?", (seq, neighbour["id"]))
            return True

    def history(self, limit: int = 50) -> list[Job]:
        """Finished jobs, the most recently ended first."""
        with self._connect() as db:
            return [_job(row) for row in db.execute(
                "select * from jobs where state in ('succeeded', 'failed', 'cancelled', 'interrupted')"
                " order by ended_at desc limit ?", (limit,)).fetchall()]

    def running(self) -> list[Job]:
        with self._connect() as db:
            return [_job(row) for row in db.execute(
                "select * from jobs where state = 'running' order by seq").fetchall()]

    def prune(self) -> int:
        """Forgets finished jobs and deletes their logs; how many.

        How long the ones that succeeded took is kept, for estimates. A job
        another one still waits on stays, or that one would be cancelled.
        """
        # Listed first, so the log of a job that starts meanwhile is not in it.
        logs = list(self.logs.glob("*.log"))
        prunable = ("state in ('succeeded', 'failed', 'cancelled', 'interrupted') and id not in"
                    " (select after_id from jobs where state in ('queued', 'paused') and after_id is not null)")
        with self._connect() as db:
            db.execute("begin immediate")
            db.execute("insert into past_runs select label, command, started_at, ended_at from jobs"
                       f" where state = 'succeeded' and started_at is not null and ended_at is not null and {prunable}")
            removed = db.execute(f"delete from jobs where {prunable}").rowcount
            left = {row["id"] for row in db.execute("select id from jobs").fetchall()}
        for path in logs:
            if path.stem not in left:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass  # Someone is reading it: the next prune takes it.
        return removed
