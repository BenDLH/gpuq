"""
One step of the daemon at a time: start the next job whose conditions hold,
under a hold the arbiter grants, record how it ended, and keep a granted
reservation for a job that follows straight on, which still starts only once
the arbiter's reading lets it, and stop a running job someone asked to stop. Everything it touches is passed in, so
tests drive it with recorded readings and fake processes.
"""

import logging
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import IO, Callable, Protocol

from gpuq import store as jobs
from gpuq.arbiters import HELD, Arbiter, Hold, Reading
from gpuq.conditions import OthersIdle, readiness
from gpuq.files import FileLock
from gpuq.store import Job, Store

log = logging.getLogger("gpuq")

# Held while a gpuq job or a `gpu_run` command has the card, so the two never
# run at once. The card's memory cannot tell: a job that is still loading its
# model uses almost none.
CARD_LOCK_FILENAME = "card.lock"


class Process(Protocol):
    pid: int

    def poll(self) -> int | None: ...

    def kill(self) -> None: ...


@dataclass
class Running:
    job: Job
    process: Process
    log_file: IO[bytes]
    # Whether the store has its pid yet.
    recorded: bool = False
    # Why it is being stopped, once the daemon has tried to kill it.
    stopping: str | None = None
    # Whether a kill has failed already, so a retry each tick logs it once.
    kill_failed: bool = False


def kill_process(job: Job, process: Process) -> None:
    """The plain kill, for tests and anything without a tree of its own."""
    process.kill()


class Scheduler:
    def __init__(
        self,
        *,
        store: Store,
        arbiter: Arbiter,
        spawn: Callable[[Job, str, IO[bytes]], Process],
        now: Callable[[], datetime],
        kill: Callable[[Job, Process], None] = kill_process,
        card_lock: FileLock | None = None,
    ):
        self.store = store
        self.arbiter = arbiter
        self.spawn = spawn
        self.kill = kill
        self.now = now
        self.card_lock = card_lock
        self.others = OthersIdle()
        self.hold: Hold | None = None
        # The arbiter granted the hold, and it stays gpuq's until released.
        self.granted = False
        # The last reading, for the daemon's status.
        self.reading: Reading | None = None
        # The job the pending reservation was asked for.
        self.waiting_for: Job | None = None
        self.running: Running | None = None
        # A job that was claimed and could not start: (id, reason), until the
        # store has that written down.
        self.failed_start: tuple[str, str] | None = None

    def adopt(self, job: Job, process: Process) -> None:
        """Takes over a job an earlier daemon started and that still runs.

        From here on it is like one this daemon started: nothing starts
        beside it, it can be stopped, and its end is recorded as its own.
        """
        job.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.running = Running(job=job, process=process, log_file=open(job.log_path, "ab"), recorded=True)
        # The earlier daemon's reservation expires without its heartbeat.
        self.hold = self.arbiter.hold(job.label)
        self.hold.open()
        self.granted = False

    # -- one step ---------------------------------------------------------

    def tick(self) -> None:
        now = self.now()
        reading = self.arbiter.read(
            hold_id=self.hold.id if self.hold else None,
            own_job_running=self.running is not None,
        )
        self.reading = reading
        self.others.observe(reading.others_busy, now)
        if self.failed_start is not None:
            self._record_failed_start()
        self._cancel_blocked(now, reading)
        self._renew_lost_hold()

        if self.running is not None:
            # Held already, unless the job was taken over and a gpu_run
            # command got in while no daemon ran.
            if self.card_lock is not None:
                self.card_lock.acquire()
            if not self.running.recorded:
                self._record_running()
            code = self.running.process.poll()
            if code is None:
                self._stop_if_asked()
                self._next_ready(now, reading, chosen_reason="ready; after the running job")
                return
            self._finish(code)
            following = self._next_ready(now, reading)
            if following is not None and self.hold is not None and self.granted and not self.hold.lost:
                log.info("Keeping the GPU for %s", following.short_id)
                self.hold.relabel(following.label)
                self.waiting_for = following
                # Held is not everything: with several arbiters, another may
                # want to look again first.
                self._await_grant(now, reading)
                return
            self._release()
            return

        if self.hold is not None:
            self._await_grant(now, reading)
            return

        job = self._next_ready(now, reading)
        if job is not None:
            self._reserve(job)
            # A free card needs nobody to grant it: it can start now.
            self._await_grant(now, reading)

    # -- the pieces -------------------------------------------------------

    def _readiness(self, job: Job, now: datetime, reading: Reading):
        return readiness(
            idle_seconds=job.idle_seconds,
            not_before=job.not_before,
            after=job.after,
            skip_platform_wait=job.skip_platform_wait,
            dependency_state=self.store.state_of(job.after) if job.after else None,
            others_idle_since=self.others.since,
            ahead=reading.ahead,
            now=now,
        )

    def _cancel_blocked(self, now: datetime, reading: Reading) -> None:
        # Paused jobs too: the job they run after will never succeed now, so
        # resuming them could only cancel them later.
        for job in self.store.waiting():
            if job.after is None:
                continue
            verdict = self._readiness(job, now, reading)
            if verdict.blocked:
                log.info("Cancelling %s: %s", job.short_id, verdict.reason)
                self.store.cancel(job.id, verdict.reason)

    def _next_ready(
        self, now: datetime, reading: Reading, *, chosen_reason: str | None = None,
    ) -> Job | None:
        """The first queued job whose conditions hold; every queued job gets its reason.

        chosen_reason: the reason to show on the first ready job, when it is
        not about to start.
        """
        chosen = None
        for job in self.store.queued():
            verdict = self._readiness(job, now, reading)
            if chosen is None and verdict.ready:
                chosen = job
                reason = chosen_reason
            else:
                reason = verdict.reason if not verdict.ready else "ready; in line"
            if reason is not None and reason != job.reason:
                self.store.set_reason(job.id, reason)
        return chosen

    def _renew_lost_hold(self) -> None:
        """An arbiter can drop a hold, as the companion does one that went 60 s without a heartbeat, granted or not."""
        if self.hold is None or not self.hold.lost:
            return
        if self.running is None:
            log.warning("Reservation %s expired before it was used; asking again", self.hold.id)
            self._release()
            return
        job = self.running.job
        log.warning("Reservation %s expired while %s ran; reserving again so others stay off the card",
                    self.hold.id, job.short_id)
        self.hold.release()
        self.hold = self.arbiter.hold(job.label)
        self.hold.open()
        self.granted = False

    def _reserve(self, job: Job) -> None:
        log.info("Reserving the GPU for %s (%s)", job.short_id, job.label)
        self.hold = self.arbiter.hold(job.label)
        self.hold.open()
        self.granted = False
        self.waiting_for = job
        self.store.set_reason(job.id, "asking for the GPU")

    def _await_grant(self, now: datetime, reading: Reading) -> None:
        if self.waiting_for is None:
            # Granted, but the job it was held for never started.
            self._release()
            return
        # Read again each time: it may have been paused or rescheduled since.
        job = self.store.queued_job(self.waiting_for.id)
        if job is None:
            log.info("%s left the queue before its turn", self.waiting_for.short_id)
            self._release()
            return
        verdict = self._readiness(job, now, reading)
        if not verdict.ready:
            # Work the arbiter puts first arrived, say: let it go first.
            log.info("%s no longer ready (%s); giving the reservation up", job.short_id, verdict.reason)
            self.store.set_reason(job.id, verdict.reason)
            self._release()
            return
        # The queue may have changed while the card was busy: a shorter job
        # was added, or one was moved up. The first in line starts, not the
        # one that was first when the card was asked for.
        first = self._next_ready(now, reading)
        if first is not None and first.id != job.id:
            log.info("%s goes ahead of %s, which had not started", first.short_id, job.short_id)
            self.hold.relabel(first.label)
            self.waiting_for = job = first
        if reading.grant is None:
            self.store.set_reason(job.id, reading.wait_reason)
            return
        if self.card_lock is not None and not self.card_lock.acquire():
            self.store.set_reason(job.id, "waiting for a gpu_run command to end")
            return
        self.granted = reading.grant == HELD
        self._start(job)

    def _start(self, job: Job) -> None:
        # Before the process exists: a job paused or cancelled up to this
        # moment does not start, and from here on neither can touch it.
        claimed = self.store.claim(job.id)
        self.waiting_for = None
        if not claimed:
            log.info("%s left the queue as it was about to start", job.short_id)
            return
        log_file = None
        try:
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(job.log_path, "ab")
            log_file.write(f"[gpuq] {self._stamp()} starting: {subprocess.list2cmdline(job.command)}\n".encode())
            log_file.flush()
            process = self.spawn(job, self.hold.id, log_file)
        except Exception as error:
            # Anything at all: the store has it running now, and no process
            # will ever end to say otherwise.
            log.warning("%s could not start: %s", job.short_id, error)
            if log_file is not None:
                try:
                    log_file.write(f"[gpuq] could not start: {error}\n".encode())
                    log_file.close()
                except OSError:
                    pass
            self.failed_start = (job.id, f"could not start: {error}")
            self._record_failed_start()
            return
        self.running = Running(job=job, process=process, log_file=log_file)
        log.info("Started %s as pid %s", job.short_id, process.pid)
        self._record_running()

    def _stop_if_asked(self) -> None:
        """Kills the running job when someone asked; it is recorded cancelled once it ends.

        Tried again each tick until the process is gone.
        """
        running = self.running
        reason = running.stopping or self.store.stop_requested(running.job.id)
        if reason is None:
            return
        if running.stopping is None:
            running.stopping = reason
            log.info("Stopping %s: %s", running.job.short_id, reason)
            if not running.log_file.closed:
                running.log_file.write(f"[gpuq] {self._stamp()} stopping: {reason}\n".encode())
                running.log_file.flush()
        try:
            self.kill(running.job, running.process)
        except Exception as error:
            if not running.kill_failed:
                log.warning("Could not stop %s yet: %s", running.job.short_id, error)
            running.kill_failed = True

    def _record_running(self) -> None:
        # Retried every tick until it lands.
        self.store.set_pid(self.running.job.id, self.running.process.pid)
        self.running.recorded = True

    def _record_failed_start(self) -> None:
        # Retried every tick until it lands, as _finish is.
        job_id, reason = self.failed_start
        self.store.finish(job_id, jobs.FAILED, reason=reason)
        self.failed_start = None

    def _finish(self, code: int) -> None:
        # The job stays ours until the store records its end; poll() keeps
        # returning the code, so a failed write is retried next tick.
        running = self.running
        if not running.log_file.closed:
            running.log_file.write(f"[gpuq] {self._stamp()} exited with {code}\n".encode())
            running.log_file.close()
        if running.stopping is not None:
            # Once killed, however it ended: a wrapper can exit 0 as its child dies.
            state, reason = jobs.CANCELLED, f"stopped: {running.stopping}"
        else:
            state = jobs.SUCCEEDED if code == 0 else jobs.FAILED
            reason = None if code == 0 else f"exit {code}"
        self.store.finish(running.job.id, state, exit_code=code, reason=reason)
        self.running = None
        log.info("%s %s (exit %s)", running.job.short_id, state, code)

    def _stamp(self) -> str:
        """Now, for a job's log: this machine's time, as everything else shows it."""
        return self.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")

    def _release(self) -> None:
        if self.hold is not None:
            log.info("Releasing the GPU")
            self.hold.release()
        if self.card_lock is not None:
            self.card_lock.release()
        self.hold = None
        self.granted = False
        self.waiting_for = None

    # -- stopping ---------------------------------------------------------

    def stop(self) -> None:
        """The daemon is going. A running job keeps going, and its reservation
        is left to expire, so the companion's inference does not start beside
        it; with no job running the card is handed back at once."""
        if self.running is None:
            self._release()

    def status(self) -> dict:
        return {
            # Only one somebody else sees; the others are just an id.
            "reservationId": self.hold.id if self.hold and self.arbiter.reserves else None,
            "granted": self.granted,
            "runningJob": self.running.job.id if self.running else None,
            "waitingFor": self.waiting_for.id if self.waiting_for else None,
            "othersIdleSince": self.others.since.isoformat() if self.others.since else None,
            "arbiter": self.arbiter.name,
            "card": self.reading.card.to_json() if self.reading else None,
        }
