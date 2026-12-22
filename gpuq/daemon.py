"""`gpuq serve`: the long-running process that starts queued jobs."""

import ctypes
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import IO

from gpuq.arbiters import Arbiter, Broken, ConfigError, choose, tray_wanted
from gpuq.files import FileLock, write_atomic
from gpuq.process import Survivor, find_survivor, kill_job, labelled_for_job, spawn
from gpuq.scheduler import CARD_LOCK_FILENAME, Scheduler
from gpuq.store import INTERRUPTED, Job, Store, gpuq_home, utc_now

TICK_SECONDS = 2
STATUS_FILENAME = "daemon.json"
# A status file older than this means no daemon is running.
STATUS_STALE_SECONDS = 15

log = logging.getLogger("gpuq")


def pid_alive(pid: int) -> bool:
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    # os.kill(pid, 0) on Windows sends Ctrl+C to the process group, so ask
    # the kernel instead.
    process_query_limited_information = 0x1000
    still_active = 259
    access_denied = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        # A process this user may not ask about is there all the same.
        return ctypes.get_last_error() == access_denied
    try:
        code = ctypes.c_ulong()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def process_image(pid: int) -> str | None:
    """The file name of the program a process runs, e.g. "pythonw.exe"; None when it cannot be read."""
    if sys.platform != "win32":
        return None
    process_query_limited_information = 0x1000
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return None
    try:
        size = ctypes.c_ulong(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return None
        return Path(buffer.value).name
    finally:
        kernel32.CloseHandle(handle)


def recover(store: Store) -> tuple[Job, Survivor] | None:
    """The job the last daemon left running, for this one to take over.

    It still has the card, so nothing may start beside it. One that ended
    while no daemon ran is recorded interrupted, as nobody saw its exit code,
    and never started again.
    """
    survivor = None
    for job in store.running():
        # One job runs at a time, so there is only one to find.
        process = find_survivor(job.pid, job.started_at) if job.pid is not None and survivor is None else None
        if process is not None:
            log.info("%s still runs as pid %s; taking it over", job.short_id, job.pid)
            survivor = (job, process)
            continue
        reason = "the daemon stopped while it ran, and it ended before the next one started"
        if job.pid is None:
            reason = "the daemon stopped as it started this job; it may or may not have run"
        log.warning("Marking %s interrupted: %s", job.short_id, reason)
        store.finish(job.id, INTERRUPTED, reason=reason)
    return survivor


def _job_spawner(arbiter: Arbiter):
    def spawn_job(job: Job, reservation_id: str, log_file: IO[bytes]):
        return spawn(
            labelled_for_job(arbiter.prepare(job.command, reservation_id), job.id),
            reservation_id=reservation_id,
            job_id=job.id,
            cwd=job.cwd,
            environment=job.environment,
            log=log_file,
            hidden=True,
        )
    return spawn_job


def _kill(job: Job, process) -> None:
    kill_job(job.id, process.pid)


def _arbiter(home: Path) -> Arbiter:
    """The config's arbiter. A config it cannot use starts no job, and says why
    on every queued job and in the UI, rather than ending the daemon, which
    Task Scheduler would only start again each minute."""
    try:
        return choose(home)
    except ConfigError as error:
        log.error("Starting no job until the config is fixed and the daemon restarted: %s", error)
        return Broken(str(error))


def _setup_logging(home: Path) -> None:
    handler = logging.handlers.RotatingFileHandler(
        home / "daemon.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    # pythonw has no console to print to.
    if sys.stderr is not None:
        log.addHandler(logging.StreamHandler(sys.stderr))


def read_status(home: Path | None = None) -> dict | None:
    """The running daemon's status, or None when no daemon is running."""
    try:
        status = json.loads(((home or gpuq_home()) / STATUS_FILENAME).read_text(encoding="utf-8"))
        beat = time.time() - status["beatAt"]
        pid = int(status["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # The file outlives a daemon that was killed, so look for the process too.
    return status if beat <= STATUS_STALE_SECONDS and pid_alive(pid) else None


def serve() -> int:
    home = gpuq_home()
    home.mkdir(parents=True, exist_ok=True)
    _setup_logging(home)
    # Held for the daemon's lifetime; a second daemon finds it taken and leaves.
    lock = FileLock(home / "daemon.lock")
    if not lock.acquire():
        log.info("Another gpuq daemon is already running")
        return 0

    store = Store(home)
    survivor = recover(store)
    arbiter = _arbiter(home)
    scheduler = Scheduler(
        store=store,
        arbiter=arbiter,
        spawn=_job_spawner(arbiter),
        now=utc_now,
        kill=_kill,
        card_lock=FileLock(home / CARD_LOCK_FILENAME),
    )
    if survivor is not None:
        scheduler.adopt(*survivor)
    started_at = time.time()
    log.info("gpuq daemon started as pid %s, with the %s arbiter", os.getpid(), arbiter.name)

    def status() -> dict:
        return {"pid": os.getpid(), "startedAt": started_at, "beatAt": time.time(), **scheduler.status()}

    # Set when someone quits gpuq.
    quitting = threading.Event()
    tray = None

    # Imported here: ui imports this module.
    from gpuq.ui import start_in_daemon, stop_in_daemon
    ui_server = None
    try:
        ui_server = start_in_daemon(store, home, status)
        log.info("UI at %s", ui_server.url.split("#")[0])
    except Exception:
        log.exception("Could not start the UI")
    if sys.platform == "win32" and tray_wanted(home):
        from gpuq.tray import Tray, view
        tray = Tray(
            look=lambda: view(store, scheduler.status()),
            open_page=lambda: webbrowser.open(ui_server.url) if ui_server else None,
            quit=quitting.set,
            home=home,
        )
        tray.start()
    try:
        while not quitting.is_set():
            try:
                scheduler.tick()
            except Exception:
                log.exception("Tick failed")
            write_status(home, status())
            quitting.wait(TICK_SECONDS)
        # Exits with 0, which Task Scheduler does not take for a crash to restart after.
        log.info("gpuq daemon stopping, as asked")
    except KeyboardInterrupt:
        log.info("gpuq daemon stopping")
    except BaseException:
        # pythonw has nowhere to print a traceback, so without this a crash
        # leaves nothing behind but the task's exit code.
        log.exception("gpuq daemon stopped on an error")
        raise
    finally:
        if tray is not None:
            tray.stop()
        if ui_server is not None:
            stop_in_daemon(ui_server, home)
        scheduler.stop()
        try:
            (home / STATUS_FILENAME).unlink(missing_ok=True)
        except OSError:
            pass
        lock.release()
    return 0


def write_status(home: Path, status: dict) -> bool:
    """One heartbeat. A reader holding the file (the UI, `gpuq status`, a
    virus scan) can refuse the rename on Windows; that beat is skipped rather
    than ending the daemon, which once died this way overnight."""
    try:
        write_atomic(home / STATUS_FILENAME, status)
        return True
    except OSError as error:
        log.warning("Could not write the daemon status: %s", error)
        return False
