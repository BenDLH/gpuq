"""`gpuq`: queue GPU work on this machine for the daemon to start when its conditions hold."""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from gpuq import __version__, store as jobs
from gpuq.arbiters import ORDER_TEXT, ConfigError, card_now, choose, queue_order, save_order
from gpuq.conditions import format_duration, format_estimate, parse_duration, parse_when
from gpuq.describe import condition as _condition, local_time as _local, refused
from gpuq.daemon import STATUS_FILENAME, pid_alive, process_image, read_status, serve
from gpuq.files import unlink_when_free
from gpuq.process import resolve_executable, shell_environment
from gpuq.store import ORDERS, SHORTEST, AmbiguousId, Job, Store, gpuq_home, utc_now
from gpuq.timing import (earliest_starts, estimate_from_history, estimate_text, left_text, queued_work,
                         start_text)
from gpuq.devices import Devices
from gpuq.tray import ask_to_quit
from gpuq.ui import HOSTS_FILENAME, open_ui, other_addresses, serve_ui

TASK_NAME = "gpuq"
WAIT_POLL_SECONDS = 2
# What `gpuq wait` exits with for a job that did not run to an exit code.
EXIT_CANCELLED = 3
EXIT_INTERRUPTED = 4
# How long `gpuq cancel --kill` waits to see the job end.
KILL_WAIT_SECONDS = 30
# How long `gpuq install` waits for the daemon it started to be up.
START_WAIT_SECONDS = 30
# How long `gpuq uninstall` waits for a daemon it asked to stop. It may be
# asking nvidia-smi or ComfyUI something just then.
QUIT_WAIT_SECONDS = 15
# The options of `gpuq add`, to notice one typed after the command.
ADD_OPTIONS = ("--label", "--when", "--after", "--now", "--estimate", "--env", "--cwd")


def _find(store: Store, id_or_prefix: str) -> Job:
    try:
        return store.get(id_or_prefix)
    except AmbiguousId as error:
        raise SystemExit(f"gpuq: {error}; give more of the id")
    except LookupError as error:
        raise SystemExit(f"gpuq: {error}")


def _warn_without_daemon() -> None:
    if read_status() is None:
        print("gpuq: no daemon is running, so nothing will start; run `gpuq serve` or `gpuq install`",
              file=sys.stderr)


def _passed_env(given: list[str]) -> dict[str, str]:
    """What `--env NAME` and `--env NAME=VALUE` ask for."""
    passed = {}
    for text in given:
        name, equals, value = text.partition("=")
        # Windows takes a name in any case, and os.environ has them in capitals:
        # the same variable must not reach the job twice.
        name = name.upper() if sys.platform == "win32" else name
        if not name:
            raise SystemExit(f"gpuq add: --env takes NAME or NAME=VALUE, not {text!r}")
        if not equals:
            value = os.environ.get(name)
            if value is None:
                raise SystemExit(f"gpuq add: --env {name}: it is not set in this shell")
        passed[name] = value
    return passed


def cmd_add(args: argparse.Namespace, store: Store) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("gpuq add: give the command to run after --")
    if args.command[0] != "--":
        # Without the --, everything from the command on is the command's own.
        late = next((word for word in command if word.split("=")[0] in ADD_OPTIONS), None)
        if late:
            raise SystemExit(
                f"gpuq add: {late} comes after the command, so it would go to {command[0]}, not to gpuq.\n"
                "Put gpuq's options first, then -- and the command: gpuq add --estimate 20m -- python train.py\n"
                f"If {late} is the command's own, put -- in front of the command.")
    cwd = os.path.abspath(args.cwd)
    if resolve_executable(command[0], cwd) is None:
        raise SystemExit(f"gpuq add: {command[0]} not found (from {cwd})")
    try:
        idle_seconds, not_before = parse_when(args.when or [], utc_now())
    except ValueError as error:
        raise SystemExit(f"gpuq add: {error}")
    after = _find(store, args.after).id if args.after else None
    passed_env = _passed_env(args.env or [])
    label = args.label or " ".join(command)[:80]
    estimate_runs = None
    if args.estimate:
        try:
            estimate_seconds = parse_duration(args.estimate)
        except ValueError as error:
            raise SystemExit(f"gpuq add: --estimate: {error}")
    else:
        estimate_seconds, estimate_runs = estimate_from_history(store, label, command)

    job = store.add(
        label=label,
        command=command,
        cwd=cwd,
        idle_seconds=idle_seconds,
        not_before=not_before,
        after=after,
        skip_platform_wait=args.now,
        estimate_seconds=estimate_seconds,
        estimate_runs=estimate_runs,
        environment={**shell_environment(), **passed_env},
        order=queue_order(store.home),
    )
    # The id alone on stdout, for scripts that keep it; the rest is for people.
    print(job.short_id)
    print(f"gpuq: {_placed(store, job)}", file=sys.stderr)
    _warn_without_daemon()
    return 0


def _starts(store: Store) -> dict:
    running = store.running()
    since = (read_status() or {}).get("othersIdleSince")
    return earliest_starts(running[0] if running else None, store.waiting(), utc_now(),
                           datetime.fromisoformat(since) if since else None)


def _placed(store: Store, job: Job) -> str:
    """Where a job that has not started stands, e.g. "2 of 3 in the queue, estimate 6m (given), earliest 10:52"."""
    waiting = store.waiting()
    position = next((index for index, other in enumerate(waiting, 1) if other.id == job.id), None)
    text = f"{position} of {len(waiting)} in the queue" if position else job.state
    if job.estimate_seconds is None:
        if queue_order(store.home) == SHORTEST:
            return text + "; no estimate, so it waits behind jobs that have one (give one with --estimate 20m)"
        return text + "; no estimate, so the jobs behind it have no start time (give one with --estimate 20m)"
    text += f", estimate {estimate_text(job)}"
    start = start_text(job, _starts(store), utc_now())
    return text + (f", {start}" if start else "")


def _job_line(job: Job, starts: dict | None = None, *, daemon: bool = True) -> str:
    detail = job.reason or ""
    if job.state == jobs.RUNNING:
        detail = f"since {_local(job.started_at)}"
        left = left_text(job, utc_now())
        detail += f", {left}" if left else ""
        if not daemon:
            detail += "; no daemon is watching it, so it may have ended"
    elif job.finished:
        if not detail and job.exit_code is not None:
            detail = f"exit {job.exit_code}"
        if job.ended_at:
            detail += f"{'; ' if detail else ''}ended {_local(job.ended_at)[:-3]}"
            if job.started_at:
                detail += f" after {format_duration((job.ended_at - job.started_at).total_seconds())}"
    elif starts is not None:
        start = start_text(job, starts, utc_now())
        detail += f"; {start}" if detail and start else start
    estimate = f"~{format_estimate(job.estimate_seconds)}" if job.estimate_seconds is not None else "-"
    return (f"{job.short_id}  {job.state:<11}  {_condition(job):<24}  {job.label[:40]:<40}  "
            f"{estimate:>6}  {detail}").rstrip()


def cmd_list(args: argparse.Namespace, store: Store) -> int:
    listed = store.jobs(include_finished=args.all)
    if not listed:
        print("No jobs." if args.all else "No queued or running jobs.")
        return 0
    # Finished ones first, as they ended, then the running one and the queue:
    # read downwards, it is the order things happen in.
    listed.sort(key=lambda job: (not job.finished, job.ended_at.timestamp() if job.finished and job.ended_at else 0,
                                 job.state != jobs.RUNNING))
    starts = _starts(store)
    daemon = read_status() is not None
    print(f"{'ID':<8}  {'STATE':<11}  {'STARTS WHEN':<24}  {'LABEL':<40}  {'TIME':>6}  NOTE")
    for job in listed:
        print(_job_line(job, starts, daemon=daemon))
    if not all(job.finished for job in listed):
        _warn_without_daemon()
    return 0


def cmd_show(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    fields = {
        "id": job.id,
        "label": job.label,
        "state": job.state,
        "reason": job.reason,
        "when": _condition(job),
        "estimate": estimate_text(job),
        "command": " ".join(job.command),
        "cwd": job.cwd,
        "python env": (job.environment or {}).get("VIRTUAL_ENV") or (job.environment or {}).get("CONDA_PREFIX"),
        # Names only: a value can be a secret.
        "env": ", ".join(job.passed_env) or None,
        "added": _local(job.added_at),
        "started": _local(job.started_at),
        "ended": _local(job.ended_at),
        "exit code": job.exit_code,
        "pid": job.pid,
        "log": str(job.log_path),
    }
    if job.state == jobs.RUNNING:
        fields["left"] = left_text(job, utc_now()) or None
    elif job.state == jobs.QUEUED:
        fields["start"] = start_text(job, _starts(store), utc_now()) or "once its conditions hold"
    for name, value in fields.items():
        print(f"{name + ':':<11} {'-' if value is None else value}")
    return 0


def cmd_log(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    position = 0
    while True:
        if job.log_path.exists():
            with open(job.log_path, "rb") as file:
                file.seek(position)
                chunk = file.read()
                position += len(chunk)
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
        if not args.follow or job.finished:
            return 0
        time.sleep(1)
        job = store.get(job.id)


def cmd_wait(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    if not job.finished:
        _warn_without_daemon()
    while not job.finished:
        time.sleep(WAIT_POLL_SECONDS)
        job = store.get(job.id)
    print(f"{job.short_id} {job.state}" + (f" ({job.reason})" if job.reason else ""))
    if job.state == jobs.CANCELLED:
        return EXIT_CANCELLED
    if job.state == jobs.INTERRUPTED:
        return EXIT_INTERRUPTED
    return job.exit_code if job.exit_code is not None else 1


def cmd_cancel(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    if store.cancel(job.id):
        print(f"{job.short_id} cancelled")
        return 0
    state = store.state_of(job.id)
    if state != jobs.RUNNING:
        print(f"gpuq cancel: {job.short_id} is {state}; only a job that has not ended can be cancelled",
              file=sys.stderr)
        return 1
    if not args.kill:
        print(f"gpuq cancel: {job.short_id} is running; add --kill to stop it", file=sys.stderr)
        return 1
    return _kill(store, job)


def _kill(store: Store, job: Job) -> int:
    if read_status() is None:
        print(f"gpuq cancel: no daemon is running to stop {job.short_id}"
              + (f"; it may still be running as pid {job.pid}" if job.pid else ""), file=sys.stderr)
        return 1
    if not store.request_stop(job.id, "cancelled with gpuq cancel --kill"):
        job = store.get(job.id)
        print(f"gpuq cancel: {job.short_id} is {job.state}; it ended before it could be stopped", file=sys.stderr)
        return 1
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    while time.monotonic() < deadline:
        job = store.get(job.id)
        if job.finished:
            break
        time.sleep(0.5)
    if not job.finished:
        print(f"gpuq cancel: asked the daemon to stop {job.short_id}, and it has not ended yet; "
              f"`gpuq wait {job.short_id}` waits for it", file=sys.stderr)
        return 1
    if job.state != jobs.CANCELLED:
        # It ended on its own just before the kill.
        print(f"gpuq cancel: {job.short_id} {job.state} before it could be stopped", file=sys.stderr)
        return 1
    print(f"{job.short_id} stopped")
    return 0


def cmd_reschedule(args: argparse.Namespace, store: Store) -> int:
    try:
        idle_seconds, not_before = parse_when(args.when, utc_now())
    except ValueError as error:
        raise SystemExit(f"gpuq reschedule: {error}")
    job = _find(store, args.id)
    if not store.reschedule(job.id, idle_seconds=idle_seconds, not_before=not_before):
        print("gpuq reschedule: " + refused(job, store.state_of(job.id), "a job that has not started can be rescheduled"),
              file=sys.stderr)
        return 1
    job = store.get(job.id)
    print(f"{job.short_id} rescheduled: {_condition(job)}" + (" (still paused)" if job.state == jobs.PAUSED else ""))
    _warn_without_daemon()
    return 0


def cmd_estimate(args: argparse.Namespace, store: Store) -> int:
    try:
        seconds = parse_duration(args.duration)
    except ValueError as error:
        raise SystemExit(f"gpuq estimate: {error}")
    job = _find(store, args.id)
    if not store.set_estimate(job.id, seconds, order=queue_order(store.home)):
        print("gpuq estimate: " + refused(job, store.state_of(job.id), "a job that has not ended can be given one"),
              file=sys.stderr)
        return 1
    job = store.get(job.id)
    if job.waiting:
        print(f"{job.short_id} is now {_placed(store, job)}")
    else:
        print(f"{job.short_id} estimate {format_estimate(seconds)}, {left_text(job, utc_now())}")
    return 0


def cmd_order(args: argparse.Namespace, store: Store) -> int:
    if args.order is None:
        order = queue_order(store.home)
        print(f"Queue order: {ORDER_TEXT[order]} ({order}). Change it with gpuq order "
              + " or gpuq order ".join(other for other in ORDERS if other != order) + ".")
        return 0
    try:
        save_order(store.home, args.order)
    except ConfigError as error:
        raise SystemExit(f"gpuq order: {error}")
    count = store.reorder(args.order)
    print(f"Queue order: {ORDER_TEXT[args.order]}."
          + (f" The {count} waiting job{'s' * (count != 1)} now stand{'s' * (count == 1)} in that order." if count else ""))
    return 0


def cmd_pause(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    if store.pause(job.id):
        print(f"{job.short_id} paused")
        return 0
    state = store.state_of(job.id)
    if state == jobs.PAUSED:
        print(f"{job.short_id} is already paused")
        return 0
    print("gpuq pause: " + refused(job, state, "a queued job can be paused"), file=sys.stderr)
    return 1


def cmd_resume(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    if store.resume(job.id):
        print(f"{job.short_id} resumed")
        _warn_without_daemon()
        return 0
    state = store.state_of(job.id)
    if state == jobs.QUEUED:
        print(f"{job.short_id} is not paused")
        return 0
    print("gpuq resume: " + refused(job, state, "a paused job can be resumed"), file=sys.stderr)
    return 1


def cmd_status(args: argparse.Namespace, store: Store) -> int:
    status = read_status()
    if status is None:
        print("daemon:      not running")
    else:
        print(f"daemon:      running as pid {status['pid']}")
        running = store.get(status["runningJob"]) if status.get("runningJob") else None
        left = left_text(running, utc_now()) if running else ""
        print(f"running:     {running.label if running else '-'}" + (f" ({left})" if left else ""))
        if status.get("reservationId"):
            print(f"reservation: {status['reservationId']}" + (" (granted)" if status.get("granted") else ""))
        since = status.get("othersIdleSince")
        print(f"other work:  {'none on the card since ' + _local(datetime.fromisoformat(since)) if since else 'on the card'}")
    waiting = store.waiting()
    paused = sum(job.state == jobs.PAUSED for job in waiting)
    seconds, unknown = queued_work(waiting)
    work = ([f"~{format_estimate(seconds)} of estimated work"] if seconds else []) + (
        [f"{unknown} without an estimate"] if unknown else [])
    print(f"queued:      {len(waiting)}" + (f" ({paused} paused)" if paused else "")
          + (f"; {', '.join(work)}" if work else ""))
    starts = _starts(store)
    for job in waiting:
        print(f"  {_job_line(job, starts, daemon=status is not None)}")
    print(f"order:       {ORDER_TEXT[queue_order(store.home)]}")
    name, card = card_now(store.home, status)
    print(f"arbiter:     {name}")
    print(f"card:        {card_text(card)}")
    if card.get("note"):
        print(f"             {card['note']}")
    return 0


def card_text(card: dict) -> str:
    """"Image generation, idle, since 2026-12-13 10:42:00"."""
    detail = card.get("detail") or (f"since {_local(datetime.fromisoformat(card['since']))}" if card.get("since") else "")
    return card["text"] + (f", {detail}" if detail else "")


def _pythonw() -> str:
    candidate = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    return candidate if os.path.exists(candidate) else sys.executable


def _task_xml(user: str, pythonw: str) -> str:
    # `schtasks /SC ONLOGON` means any user's logon, which needs an admin; a
    # trigger for this user alone does not. With no ExecutionTimeLimit Task
    # Scheduler would stop the daemon after 72 hours. RestartOnFailure brings
    # back a daemon that exits with an error a minute later; it takes over a
    # job that still runs, and never starts one twice.
    user, pythonw = escape(user), escape(pythonw)
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <LogonTrigger><Enabled>true</Enabled><UserId>{user}</UserId></LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{user}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec><Command>{pythonw}</Command><Arguments>-m gpuq serve</Arguments></Exec>
  </Actions>
</Task>
"""


def private_app_of(folder: str) -> str | None:
    """The Store-packaged app whose private copy of AppData this folder is in, or None.

    A program started from such an app, like the shells of the Claude desktop
    app, has the new folders it makes in AppData put there, which is where
    pipx installs. Python from the Microsoft Store keeps its own packages
    there too, and those are no other app's.
    """
    found = re.search(r"\\AppData\\Local\\Packages\\([^\\]+)\\LocalCache\\", folder, re.IGNORECASE)
    if found is None or found[1].lower().startswith("pythonsoftwarefoundation."):
        return None
    return found[1].split("_")[0]


def _warn_of_private_install() -> None:
    app = private_app_of(os.path.realpath(sys.prefix))
    if app is None:
        return
    print(f"""
gpuq works, but it is installed in the private folder of the app you installed it
from ({app}). `pipx upgrade gpuq-cli` won't work in a normal terminal, and if
that app is removed, gpuq goes with it. To move it, run this here:

    gpuq uninstall
    py -m pipx uninstall gpuq-cli
    py -m pip uninstall -y pipx

and then this in a PowerShell window you open yourself:

    py -m pip install --user pipx
    py -m pipx ensurepath
    py -m pipx install gpuq-cli
    & "$HOME\\.local\\bin\\gpuq.exe" install

The queue, its history and your settings stay.""", file=sys.stderr)


def cmd_install(args: argparse.Namespace, store: Store) -> int:
    user = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
    handle, path = tempfile.mkstemp(suffix=".xml")
    os.close(handle)
    try:
        Path(path).write_text(_task_xml(user, _pythonw()), encoding="utf-16")
        created = subprocess.run(
            ["schtasks", "/Create", "/F", "/TN", TASK_NAME, "/XML", path],
            capture_output=True, text=True,
        )
    finally:
        os.unlink(path)
    if created.returncode != 0:
        print(created.stderr or created.stdout, file=sys.stderr)
        return created.returncode
    print(f"Registered the {TASK_NAME} logon task for {user}: \"{_pythonw()}\" -m gpuq serve")
    if read_status() is None:
        subprocess.run(["schtasks", "/Run", "/TN", TASK_NAME], capture_output=True, text=True)
        # Until it is up, `gpuq add` would say that no daemon is running.
        deadline = time.time() + START_WAIT_SECONDS
        while read_status() is None:
            if time.time() > deadline:
                print(f"The daemon has not started within {START_WAIT_SECONDS} seconds. See what "
                      f"{gpuq_home() / 'daemon.log'} says, or run `gpuq serve` to see it start.", file=sys.stderr)
                return 1
            time.sleep(0.2)
        print("Started the daemon. Try it: gpuq add --label hello --estimate 1m -- nvidia-smi")
    _warn_of_private_install()
    return 0


def _stop_hidden_daemon() -> None:
    """Stops the daemon when it is the hidden one the logon task starts.

    It is asked first, so that it takes its icon away, and killed when it has
    no icon to be asked through or does not go.

    One started by hand in a console is left to be stopped there. A job the
    daemon is running keeps going, and the next daemon takes it over: its
    reservation is left to expire, so whoever the arbiter would give the card
    to does not start beside it.
    """
    status = read_status()
    if status is None:
        return
    pid = status["pid"]
    if (process_image(pid) or "").lower() != "pythonw.exe":
        print(f"A gpuq daemon is running in a console as pid {pid}; stop it there with Ctrl+C.")
        return

    def gone_within(seconds: float) -> bool:
        deadline = time.time() + seconds
        while pid_alive(pid) and time.time() < deadline:
            time.sleep(0.2)
        return not pid_alive(pid)

    if not (ask_to_quit(pid) and gone_within(QUIT_WAIT_SECONDS)):
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, text=True)
    if not gone_within(10):
        print(f"Could not stop the gpuq daemon (pid {pid}).", file=sys.stderr)
        return
    # Harmless if they stay: a status file goes stale, and the next daemon
    # locks the same lock file.
    for leftover in (STATUS_FILENAME, "daemon.lock"):
        unlink_when_free(gpuq_home() / leftover)
    print(f"Stopped the background gpuq daemon (pid {pid}).")

    try:
        # The one the daemon used, which may not be the config's any more.
        arbiter = choose(name=status.get("arbiter"))
    except ConfigError:
        return
    if not arbiter.reserves:
        return
    running = status.get("runningJob")
    reservation = status.get("reservationId")
    if running:
        print(f"Job {running[:8]} keeps running; its GPU reservation expires within a minute.")
    elif reservation:
        if arbiter.forget(reservation):
            print("Gave its GPU reservation back.")
        else:
            print("Could not give its GPU reservation back; it expires within a minute.")


def cmd_uninstall(args: argparse.Namespace, store: Store) -> int:
    removed = subprocess.run(["schtasks", "/Delete", "/F", "/TN", TASK_NAME], capture_output=True, text=True)
    if removed.returncode == 0:
        print(f"Removed the {TASK_NAME} logon task.")
    else:
        print(f"No {TASK_NAME} logon task to remove.")
    _stop_hidden_daemon()
    return 0


def cmd_prune(args: argparse.Namespace, store: Store) -> int:
    print(f"Removed {store.prune()} finished jobs and their logs. Estimates still know how long they took.")
    return 0


def cmd_move(args: argparse.Namespace, store: Store) -> int:
    job = _find(store, args.id)
    if store.move(job.id, args.direction):
        print(f"{job.short_id} moved {args.direction}")
        return 0
    print(f"gpuq move: {job.short_id} cannot move {args.direction} "
          f"({'it is ' + job.state if not job.waiting else 'it is already at that end'})",
          file=sys.stderr)
    return 1


def cmd_pair(args: argparse.Namespace, store: Store) -> int:
    code = Devices(store.home).new_code()
    print(f"Pairing code: {code.spaced}")
    print(f"It works once, until {_local(code.expires_at)}. On the new device, open the gpuq page and enter it.")
    addresses = sorted(other_addresses(store.home))
    if addresses:
        print("Other devices reach the page at: " + ", ".join(addresses))
    else:
        print(f"No address is listed in {store.home / HOSTS_FILENAME}, so other devices cannot reach the page yet. "
              "See the README's section on opening the page from your phone.")
    return 0


def cmd_devices(args: argparse.Namespace, store: Store) -> int:
    devices = Devices(store.home)
    if args.revoke:
        if devices.revoke(args.revoke):
            print(f"{args.revoke} revoked; it can pair again with a new code")
            return 0
        print(f"gpuq devices: no paired device {args.revoke}", file=sys.stderr)
        return 1
    paired = devices.list()
    if not paired:
        print("No device is paired. Run gpuq pair for a code.")
    for device in paired:
        seen = _local(device.seen_at) if device.seen_at else "never"
        print(f"{device.id}  {device.name[:24]:<24}  added {_local(device.added_at)}, last seen {seen}")
    return 0


def cmd_ui(args: argparse.Namespace, store: Store | None) -> int:
    if args.serve:
        return serve_ui(exit_when_idle=True)
    return open_ui(foreground=args.foreground)


def cmd_serve(args: argparse.Namespace, store: Store | None) -> int:
    return serve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpuq", description=__doc__)
    parser.add_argument("--version", action="version", version=f"gpuq {__version__}")
    commands = parser.add_subparsers(dest="name", required=True)

    add = commands.add_parser("add", help="queue a job")
    add.add_argument("--label", default="", help="shown in gpuq, and by an arbiter that shows reservations")
    add.add_argument("--when", action="append",
                     help="free (default), idle:<duration> (e.g. idle:20m) or at:<time> (e.g. at:02:00); "
                          "give idle and at both to need both")
    add.add_argument("--after", help="start only after this job succeeded")
    add.add_argument("--now", action="store_true",
                     help="do not wait for work the arbiter puts first (image-studio: platform jobs); "
                          "nvidia-smi and none put nothing first")
    add.add_argument("--estimate", metavar="DURATION",
                     help="how long it should run, e.g. 20m or 1h30m; it gives start times, and with "
                          "`gpuq order shortest` shorter jobs go ahead. Without it: the median of the "
                          "latest runs with this label or command, if any")
    add.add_argument("--env", action="append", metavar="NAME[=VALUE]",
                     help="pass this shell's variable NAME to the job, or give it a value; repeat it for more. "
                          "gpuq shows the name, never the value. Without it a job gets PATH and the venv or "
                          "conda environment from this shell, and nothing else")
    add.add_argument("--cwd", default=os.getcwd(), help="where the command runs (default: here)")
    add.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command")
    add.set_defaults(handler=cmd_add)

    listing = commands.add_parser("list", help="queued and running jobs")
    listing.add_argument("--all", action="store_true", help="finished jobs too")
    listing.set_defaults(handler=cmd_list)

    for name, handler, text in (
        ("show", cmd_show, "one job in full"),
        ("wait", cmd_wait, "block until a job ends; exits with its exit code"),
        ("pause", cmd_pause, "keep a queued job's place, but do not start it"),
        ("resume", cmd_resume, "let a paused job start again"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("id")
        sub.set_defaults(handler=handler)

    cancel = commands.add_parser(
        "cancel", help="take a job that has not started out of the queue; --kill stops a running one")
    cancel.add_argument("id")
    cancel.add_argument("--kill", action="store_true",
                        help="if it is running, kill it (its process tree, and containers labelled with it)")
    cancel.set_defaults(handler=cmd_cancel)

    reschedule = commands.add_parser("reschedule", help="change when a job that has not started may start")
    reschedule.add_argument("id")
    reschedule.add_argument("--when", action="append", required=True,
                            help="as for add, and replaces what it had: free, idle:<duration> or at:<time>; "
                                 "give idle and at both to need both")
    reschedule.set_defaults(handler=cmd_reschedule)

    estimate = commands.add_parser(
        "estimate", help="say how long a job should run; with order shortest, one that has not started "
                         "takes its place again by it")
    estimate.add_argument("id")
    estimate.add_argument("duration", help="e.g. 20m or 1h30m; a bare number is minutes")
    estimate.set_defaults(handler=cmd_estimate)

    log_command = commands.add_parser("log", help="a job's output")
    log_command.add_argument("id")
    log_command.add_argument("-f", "--follow", action="store_true", help="keep printing until the job ends")
    log_command.set_defaults(handler=cmd_log)

    order = commands.add_parser(
        "order", help="which waiting job goes first: added (first added, first run) or shortest (shortest estimate)")
    order.add_argument("order", nargs="?", choices=ORDERS, help="set it, and put the waiting jobs in that order")
    order.set_defaults(handler=cmd_order)

    move = commands.add_parser("move", help="move a queued job up or down the queue")
    move.add_argument("id")
    move.add_argument("direction", choices=("up", "down"))
    move.set_defaults(handler=cmd_move)

    ui = commands.add_parser("ui", help="open the queue in the browser")
    ui.add_argument("--foreground", action="store_true", help="serve from this console until Ctrl+C")
    ui.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ui.set_defaults(handler=cmd_ui)

    commands.add_parser("pair", help="a one-time code to pair another device with the UI").set_defaults(
        handler=cmd_pair)
    devices = commands.add_parser("devices", help="the devices paired with the UI")
    devices.add_argument("--revoke", metavar="ID", help="unpair a device; it can pair again with a new code")
    devices.set_defaults(handler=cmd_devices)

    for name, handler, text in (
        ("status", cmd_status, "the daemon, the queue and the card"),
        ("prune", cmd_prune, "forget finished jobs and delete their logs"),
        ("serve", cmd_serve, "run the daemon (the logon task does this)"),
        ("install", cmd_install, "start the daemon at logon, and now"),
        ("uninstall", cmd_uninstall, "remove the logon task and stop the background daemon"),
    ):
        commands.add_parser(name, help=text).set_defaults(handler=handler)
    for command in commands.choices.values():
        command.set_defaults(parser=command)
    return parser


def _refuse_unknown(parser: argparse.ArgumentParser, unknown: list[str]) -> None:
    """Exits with the command's own usage, and the option that was probably meant."""
    options = [option for action in parser._actions for option in action.option_strings]
    close = difflib.get_close_matches(unknown[0].split("=")[0], options, n=1)
    parser.error(f"unrecognized arguments: {' '.join(unknown)}" + (f" (did you mean {close[0]}?)" if close else ""))


def _tolerate_unencodable_output() -> None:
    # Labels, commands and paths come from jobs, and a Windows console's code
    # page (cp1252) cannot encode most of Unicode; pythonw has no streams.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    _tolerate_unencodable_output()
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        _refuse_unknown(args.parser, unknown)
    if args.handler in (cmd_serve, cmd_ui):
        return args.handler(args, None)
    return args.handler(args, Store())


if __name__ == "__main__":
    sys.exit(main())
