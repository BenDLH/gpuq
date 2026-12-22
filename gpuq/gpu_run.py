"""
Run a command once the GPU is free, holding it while the command runs; the
foreground sibling of `gpuq add`.

  gpu_run --label "eval arm C" -- docker run --gpus all ...
  gpu_run --status

Asks the arbiter in ~/.gpuq/config.json for the card, the same one the daemon
uses, waits until it says the card is free, runs the command, and releases the
card when the command exits (Ctrl+C included), exiting with its code. It takes
the next free moment rather than a place in gpuq's queue, and it never runs
beside one of gpuq's jobs, nor one of them beside it. Its own messages go to
stderr, so stdout is the command's alone.

With the image-studio arbiter it waits its turn behind whatever the companion
has on the card or queued for it. A `docker run` gets the reservation's label;
a script that starts containers itself finds the id in GPU_RESERVATION_ID and
should label them `--label image-studio.gpu-reservation=<id>`. Run containers
attached (no -d): the card is released when the command returns.
"""

import argparse
import json
import os
import subprocess
import sys
import time

from gpuq import __version__
from gpuq.arbiters import HELD, RESERVATION_ENV, Arbiter, ConfigError, Hold, choose
from gpuq.files import FileLock
from gpuq.process import resolve_executable, spawn
from gpuq.scheduler import CARD_LOCK_FILENAME
from gpuq.store import gpuq_home

POLL_SECONDS = 2


def say(text: str) -> None:
    # Flushed: whoever captures the output should see it is waiting, not hung.
    print(f"[gpu-run] {text}", file=sys.stderr, flush=True)


def card_lock() -> FileLock | None:
    """What keeps this off the card while a gpuq job runs, and the other way round.

    None inside a gpuq job or another gpu_run, which has the card already:
    waiting for it to end would be waiting for itself.
    """
    if os.environ.get(RESERVATION_ENV):
        return None
    return FileLock(gpuq_home() / CARD_LOCK_FILENAME)


def wait_for_grant(arbiter: Arbiter, hold: Hold, lock: FileLock | None = None) -> None:
    last = None
    while True:
        reading = arbiter.read(hold_id=hold.id, own_job_running=False)
        reason = reading.wait_reason
        if reading.grant is not None:
            if lock is None or lock.acquire():
                say("GPU granted" if reading.grant == HELD else "The GPU is free")
                return
            reason = "waiting for the running gpuq job, or another gpu_run, to end"
        if reason != last:
            say(reason)
            last = reason
        time.sleep(POLL_SECONDS)


def run(command: list[str], reservation_id: str) -> int:
    try:
        process = spawn(command, reservation_id=reservation_id)
    except OSError as error:
        say(f"Could not start {command[0]}: {error}")
        return 127
    try:
        return process.wait()
    except KeyboardInterrupt:
        # The console sent Ctrl+C to the command too; give it time to stop.
        try:
            return process.wait(timeout=30)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            process.kill()
            return 130


def print_status(arbiter: Arbiter) -> int:
    reading = arbiter.read(hold_id=None, own_job_running=False)
    card = reading.card
    print(f"arbiter: {arbiter.name}")
    print(f"card:    {card.text}" + (f", {card.detail}" if card.detail else ""))
    if card.note:
        print(f"         {card.note}")
    if reading.raw is not None:
        print(json.dumps(reading.raw, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu_run", description="Run a command once the GPU is free.")
    parser.add_argument("--version", action="version", version=f"gpu_run {__version__}")
    parser.add_argument("--label", default="", help="shown by an arbiter that shows reservations")
    parser.add_argument("--status", action="store_true", help="print what the arbiter says about the card, and exit")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = parser.parse_args(argv)

    try:
        arbiter = choose()
    except ConfigError as error:
        say(str(error))
        return 2
    if args.status:
        return print_status(arbiter)

    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the command to run after --")
    if command[:2] == ["docker", "run"] and ("-d" in command or "--detach" in command):
        say("warning: a detached container outlives this command, so the GPU is released while it still runs")
    if resolve_executable(command[0]) is None:
        say(f"{command[0]} not found")
        return 127

    hold = arbiter.hold(args.label or " ".join(command)[:80])
    hold.open()
    if arbiter.reserves:
        say(f"Reserved as {hold.id}")
    lock = card_lock()
    try:
        wait_for_grant(arbiter, hold, lock)
        return run(arbiter.prepare(command, hold.id), hold.id)
    except KeyboardInterrupt:
        say("Cancelled")
        return 130
    finally:
        hold.release()
        if lock is not None:
            lock.release()
        if arbiter.reserves:
            say("GPU released")


if __name__ == "__main__":
    sys.exit(main())
