"""
The image-studio arbiter: the client side of the Image Studio companion's GPU
reservation protocol (docs/arbiters.md). Reserve the card, keep the
reservation alive, read the companion's state.json. With no companion running,
the card's memory decides, as with the nvidia-smi arbiter.
"""

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from gpuq.arbiters import FREE, HELD, Card, ConfigError, Hold, Reading
from gpuq.arbiters.nvidia_smi import NvidiaSmi
from gpuq.files import unlink_when_free, write_atomic

VERSION = 1
HEARTBEAT_SECONDS = 10
STATE_STALE_SECONDS = 15
CONTAINER_LABEL = "image-studio.gpu-reservation"
FOLDER_ENV = "IMAGE_STUDIO_GPU_DIR"

log = logging.getLogger("gpuq")


def companion_gpu_folder() -> Path:
    override = os.environ.get(FOLDER_ENV)
    if override:
        return Path(override)
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise ConfigError(f"the image-studio arbiter needs %APPDATA% or {FOLDER_ENV} to find the companion")
    return Path(appdata) / "image-studio-companion" / "gpu"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(value: str) -> datetime:
    # Python 3.10 reads no trailing Z.
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def read_companion_state(folder: Path) -> dict | None:
    """The companion's state.json, or None when it is missing, unreadable or stale."""
    try:
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if state.get("version") != VERSION or not state.get("running"):
        return None
    try:
        age = (datetime.now(timezone.utc) - parse_iso(state["writtenAt"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None
    return state if age <= STATE_STALE_SECONDS else None


def grant_status(state: dict | None, reservation_id: str) -> str | None:
    """"granted", "waiting", or None when the companion has not listed the reservation."""
    if state is None:
        return None
    for entry in state.get("reservations") or []:
        if entry.get("id") == reservation_id:
            return entry.get("status")
    return None


def labelled(command: list[str], reservation_id: str) -> list[str]:
    """Puts the reservation's label on a `docker run`, so the companion does not take its container for another program."""
    if command[:2] != ["docker", "run"]:
        return command
    return ["docker", "run", "--label", f"{CONTAINER_LABEL}={reservation_id}", *command[2:]]


def platform_waiting(state: dict | None) -> int:
    counts = (state or {}).get("platformWaiting") or {}
    return sum(value for value in counts.values() if isinstance(value, int))


def busy_for_others(state: dict, own_reservation_id: str | None) -> bool:
    """Whether anyone but gpuq needs the card, by one state.json reading."""
    used_by = state.get("usedBy")
    if used_by in ("training", "caption", "otherProgram"):
        return True
    if used_by == "reservation" and state.get("reservationId") != own_reservation_id:
        return True
    # Generation holds the card and is not idle: an image job is running.
    if used_by == "generation" and state.get("idleSince") is None:
        return True
    if platform_waiting(state) > 0:
        return True
    return any(
        entry.get("id") != own_reservation_id or entry.get("kind") != "reservation"
        for entry in state.get("queue") or []
    )


def _since(value) -> datetime | None:
    try:
        return parse_iso(value) if value else None
    except (TypeError, ValueError):
        return None


def describe(state: dict, own_reservation_id: str | None) -> Card:
    """Who has the card, by one state.json reading."""
    counts = state.get("platformWaiting") or {}
    waiting = [f"{count} {kind}" for kind, count in counts.items() if isinstance(count, int) and count > 0]
    note = f"Platform jobs waiting: {', '.join(waiting)}" if waiting else "No platform jobs waiting"
    used_by = state.get("usedBy")
    if used_by == "generation":
        idle_since = _since(state.get("idleSince"))
        if idle_since:
            return Card("ok", "Image generation, idle", since=idle_since, note=note)
        return Card("info", "Image generation", "running an image job", note=note)
    if used_by == "training":
        return Card("info", "A training run", note=note)
    if used_by == "caption":
        return Card("info", "A caption run", note=note)
    if used_by == "otherProgram":
        return Card("info", "Another program", ", ".join(state.get("otherGpuContainers") or []), note=note)
    if used_by == "reservation":
        if own_reservation_id and state.get("reservationId") == own_reservation_id:
            return Card("info", "gpuq", own=True, note=note)
        return Card("info", "Another program's reservation", note=note)
    return Card("", used_by or "Unknown", note=note)


class Reservation:
    """One reservation file, refreshed every 10 s from a thread until released."""

    def __init__(self, label: str, folder: Path):
        self.id = str(uuid.uuid4())
        self.label = label
        self.requested_at = now_iso()
        self.path = folder / "reservations" / f"{self.id}.json"
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.lost = False

    def _write(self) -> None:
        write_atomic(self.path, {
            "version": VERSION,
            "id": self.id,
            "label": self.label,
            "requestedAt": self.requested_at,
            "heartbeatAt": now_iso(),
        })

    def _heartbeat(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            with self._lock:
                if self._stop.is_set():
                    return
                # Gone means the companion expired it: recreating it would
                # queue a fresh request behind whatever took the card.
                if not self.path.exists():
                    self.lost = True
                    return
                # The companion allows 60 s between heartbeats: a failed
                # write is retried at the next one rather than ending them.
                try:
                    self._write()
                except OSError as error:
                    log.warning("Could not refresh reservation %s: %s", self.id, error)

    def open(self) -> None:
        self._write()
        self._thread.start()

    def relabel(self, label: str) -> None:
        with self._lock:
            self.label = label
            if not self._stop.is_set() and self.path.exists():
                self._write()

    def release(self) -> None:
        with self._lock:
            self._stop.set()
            self.path.unlink(missing_ok=True)


class ImageStudio:
    """The companion pauses its image jobs, stops its inference container and
    grants the card. Its queued platform work goes ahead of gpuq's jobs. A
    reservation file is written even while no companion runs, so a companion
    launched meanwhile sees it before it starts inference."""

    name = "image-studio"
    reserves = True

    def __init__(
        self,
        folder: Path,
        *,
        memory: NvidiaSmi,
        read_state: Callable[[], dict | None] | None = None,
        make_hold: Callable[[str], Hold] | None = None,
    ):
        self.folder = folder
        self.memory = memory
        self.read_state = read_state or (lambda: read_companion_state(folder))
        self.make_hold = make_hold or (lambda label: Reservation(label, folder))

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        state = self.read_state()
        if state is None:
            # No companion: the card's memory is all there is to read, and
            # gpuq's own job fills it.
            _, free = self.memory.look()
            return Reading(
                others_busy=not own_job_running and not free,
                grant=FREE if free else None,
                wait_reason="no companion; waiting for the card's memory to free",
                card=Card("warning", "Companion not running", "jobs start once nvidia-smi shows the card free"),
            )
        waiting = platform_waiting(state)
        ahead = None
        if waiting > 0:
            ahead = f"{waiting} platform {'job' if waiting == 1 else 'jobs'} queued first"
        granted = hold_id is not None and grant_status(state, hold_id) == "granted"
        return Reading(
            others_busy=busy_for_others(state, hold_id),
            grant=HELD if granted else None,
            wait_reason=f"waiting for the companion: {state.get('usedBy', '?')} has the GPU",
            card=describe(state, hold_id),
            ahead=ahead,
            raw=state,
        )

    def hold(self, label: str) -> Hold:
        return self.make_hold(label)

    def prepare(self, command: list[str], hold_id: str) -> list[str]:
        return labelled(command, hold_id)

    def forget(self, hold_id: str) -> bool:
        return unlink_when_free(self.folder / "reservations" / f"{hold_id}.json")
