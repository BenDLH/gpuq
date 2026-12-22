"""
The comfyui arbiter: a ComfyUI server on this machine, through its HTTP API.

ComfyUI keeps its models in the card's memory between prompts, and nothing
tells it to step aside. So gpuq waits while it runs prompts, asks it to unload
its models once it is idle (POST /free), and starts a job once they are gone.
ComfyUI can't be paused: a prompt queued there while gpuq's job runs loads its
models beside the job. Nothing is kept between jobs; gpuq looks again before
each one.

Since 0.3x ComfyUI may keep its weights outside torch's memory pool (the
comfy-aimdo allocator), and then nothing it reports shows them: torch's figure
stays at a few MiB with 20 GB loaded. So gpuq doesn't trust "nothing loaded":
before each job, and again after any prompt it sees, it asks an idle ComfyUI
to unload, and starts the job a moment later. Where torch's figure does show
models, it also waits for that to fall.
"""

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

from gpuq.arbiters import FREE, Card, Hold, PlainHold, Reading
from gpuq.arbiters.nvidia_smi import gib

DEFAULT_URL = "http://127.0.0.1:8188"
# torch's reserved memory in ComfyUI at or under this counts as no models loaded.
LOADED_ABOVE_MIB = 512
# While gpuq waits, how often it asks an idle ComfyUI to unload again.
FREE_EVERY_SECONDS = 15
# How long after asking gpuq lets ComfyUI unload before a job starts. ComfyUI
# unloads between prompts, within a second of being asked.
UNLOAD_SECONDS = 1
TIMEOUT_SECONDS = 2
# Windows takes 2 s to refuse a closed port on this machine, so a quick
# connect decides whether anything listens before the request is sent.
CONNECT_SECONDS = 0.3
# A ComfyUI that isn't running is looked for again this often, not every tick.
ABSENT_SECONDS = 10


class Unreadable(Exception):
    """Something answered at the address, but not as ComfyUI does."""


def http_json(url: str, body: dict | None = None) -> dict | None:
    """GET, or POST body, as JSON. None when nothing listens there.

    Raises Unreadable for any other failure.
    """
    address = urllib.parse.urlsplit(url)
    try:
        socket.create_connection(
            (address.hostname, address.port or (443 if address.scheme == "https" else 80)),
            timeout=CONNECT_SECONDS,
        ).close()
    except OSError:
        return None
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            text = response.read()
    except urllib.error.HTTPError as error:
        raise Unreadable(f"HTTP {error.code} from {url}") from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return None
        raise Unreadable(f"{url}: {error.reason}") from None
    except (OSError, ValueError) as error:  # timeouts, resets
        raise Unreadable(f"{url}: {error}") from None
    if not text:
        return {}
    try:
        return json.loads(text)
    except ValueError:
        raise Unreadable(f"{url} did not answer with JSON") from None


class ComfyUI:
    name = "comfyui"
    reserves = False

    def __init__(self, url: str = DEFAULT_URL, *,
                 call: Callable[[str, dict | None], dict | None] = http_json,
                 clock: Callable[[], float] = time.monotonic):
        self.url = url.rstrip("/")
        self.call = call
        self.clock = clock
        # The hold gpuq asked ComfyUI to unload for, when it first asked, and
        # when it last did. Cleared when ComfyUI may have loaded models since:
        # it ran a prompt, or one of gpuq's jobs ran (the next job asks again).
        self._freed: tuple[str, float, float] | None = None
        # When ComfyUI was last found not running.
        self._absent_at: float | None = None

    def look(self) -> dict | None:
        """{"running", "pending", "loaded_mib"}, or None when ComfyUI isn't running.

        Raises Unreadable.
        """
        if self._absent_at is not None and self.clock() - self._absent_at < ABSENT_SECONDS:
            return None
        queue = self.call(f"{self.url}/queue", None)
        if queue is None:
            self._absent_at = self.clock()
            return None
        self._absent_at = None
        stats = self.call(f"{self.url}/system_stats", None) or {}
        try:
            running = len(queue.get("queue_running") or [])
            pending = len(queue.get("queue_pending") or [])
            # torch's reserved memory on ComfyUI's devices: its loaded models.
            loaded = sum(device.get("torch_vram_total") or 0 for device in stats.get("devices") or [])
        except (AttributeError, TypeError):
            raise Unreadable(f"{self.url} answered, but not as ComfyUI does") from None
        return {"running": running, "pending": pending, "loaded_mib": loaded // (1024 * 1024)}

    def _unload(self, hold_id: str) -> None:
        """POST /free for the hold, at most every FREE_EVERY_SECONDS.

        The first ask's time is kept, so asking again doesn't restart the wait.
        """
        now = self.clock()
        if self._freed and self._freed[0] == hold_id:
            if now - self._freed[2] < FREE_EVERY_SECONDS:
                return
            self._freed = (hold_id, self._freed[1], now)
        else:
            self._freed = (hold_id, now, now)
        try:
            self.call(f"{self.url}/free", {"unload_models": True, "free_memory": True})
        except Unreadable:
            pass  # The next reading says how it went.

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        try:
            seen = self.look()
        except Unreadable as error:
            return Reading(
                others_busy=False, grant=FREE, wait_reason="",
                card=Card("warning", "ComfyUI unreadable", f"{error}; it counts as not running"),
                raw={"url": self.url, "error": str(error)},
            )
        if seen is None:
            return Reading(others_busy=False, grant=FREE, wait_reason="",
                           card=Card("", "ComfyUI not running", self.url), raw={"url": self.url})
        raw = {"url": self.url, **seen}
        prompts = seen["running"] + seen["pending"]
        if prompts or own_job_running:
            self._freed = None
        if prompts:
            detail = f"running {seen['running']} prompt{'s' * (seen['running'] != 1)}"
            if seen["pending"]:
                detail += f", {seen['pending']} queued"
            return Reading(
                others_busy=True, grant=None,
                wait_reason=f"waiting for ComfyUI: {prompts} prompt{'s' * (prompts != 1)}",
                card=Card("info", "ComfyUI", detail), raw=raw,
            )
        shown = seen["loaded_mib"] > LOADED_ABOVE_MIB
        detail = f"{gib(seen['loaded_mib'])} of models loaded" if shown else ""
        if hold_id is None or own_job_running:
            # Nothing to start: idle is enough. Models it may have warm are
            # unloaded only once gpuq has a job to start.
            return Reading(others_busy=False, grant=None if shown else FREE,
                           wait_reason="", card=Card("ok", "ComfyUI, idle", detail), raw=raw)
        # Idle, and a job to start: its models, seen or not, must go first.
        self._unload(hold_id)
        settled = self.clock() - self._freed[1] >= UNLOAD_SECONDS
        if shown or not settled:
            return Reading(
                others_busy=False, grant=None,
                wait_reason="asking ComfyUI to unload its models",
                card=Card("ok", "ComfyUI, idle", detail or "unloading its models"), raw=raw,
            )
        return Reading(others_busy=False, grant=FREE, wait_reason="",
                       card=Card("ok", "ComfyUI, idle", "models unloaded"), raw=raw)

    def hold(self, label: str) -> Hold:
        return PlainHold(label)

    def prepare(self, command: list[str], hold_id: str) -> list[str]:
        return command

    def forget(self, hold_id: str) -> bool:
        return True
