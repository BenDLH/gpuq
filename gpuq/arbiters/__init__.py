"""
Arbiters: who else uses the card, and how gpuq gets it.

The daemon asks its arbiter once per tick for a Reading: whether anyone but
gpuq needs the card, whether gpuq may start a job now, what the arbiter puts
ahead of gpuq's jobs, and how to describe the card to people. Three are built
in:

- nvidia-smi: the card is free while its memory used is under a threshold.
  Nothing is reserved and nobody is asked. The default.
- image-studio: the Image Studio companion's file-based reservation protocol
  (docs/arbiters.md), which pauses its own work and hands the card over.
- comfyui: a ComfyUI server, which gpuq waits for and asks to unload its
  models.
- none: the card always counts as free, for the queue and estimates alone.

Which one is in ~/.gpuq/config.json, or GPUQ_ARBITER for one process. A card
that several programs hold takes a list of them: a job starts once all agree.
The same file holds the queue's order, which `queue_order` reads, and whether
the daemon shows its icon, which `tray_wanted` does.
"""

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from gpuq.store import DEFAULT_ORDER, ORDERS

RESERVATION_ENV = "GPU_RESERVATION_ID"
CONFIG_FILENAME = "config.json"
ARBITER_ENV = "GPUQ_ARBITER"
DEFAULT_ARBITER = "nvidia-smi"
NAMES = ("nvidia-smi", "image-studio", "comfyui", "none")
CONFIG_KEYS = {
    "arbiter": "which arbiter, or a list of them: " + ", ".join(NAMES),
    "free_below_mib": "the card counts as free below this much memory used, in MiB",
    "comfyui": 'the comfyui arbiter\'s settings: {"url": "http://127.0.0.1:8188"}',
    "order": 'which waiting job goes first: "added" (the first added, the default) or "shortest" (the shortest estimate)',
    "tray": "whether the daemon shows its icon beside the clock: true (the default) or false",
}
# How each order is said to people.
ORDER_TEXT = {"added": "first added, first run", "shortest": "shortest estimate first"}

# Reading.grant: a job may start now. HELD: the arbiter granted the hold, and
# it stays gpuq's until released, so gpuq keeps it for a job that follows
# straight on (which still waits for its own grant). FREE: nothing is held,
# the card is just free at this moment.
HELD = "held"
FREE = "free"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Card:
    """Who has the card, for people: the UI's GPU line and `gpuq status`."""

    tone: str  # "ok", "info", "warning", "error", or "" for none
    text: str
    detail: str = ""
    # Shown as "since 10:42" when there is no detail.
    since: datetime | None = None
    # gpuq's own job has it: the page shows that job's label.
    own: bool = False
    # A second line, e.g. "No platform jobs waiting".
    note: str | None = None

    def to_json(self) -> dict:
        data = asdict(self)
        data["since"] = self.since.isoformat() if self.since else None
        return data


@dataclass(frozen=True)
class Reading:
    # Anyone but gpuq needs the card, so `idle:` stops counting.
    others_busy: bool
    # HELD, FREE, or None while gpuq has to wait.
    grant: str | None
    # Why a job that is ready waits for the card, when grant is None.
    wait_reason: str
    card: Card
    # Work the arbiter runs before gpuq's, e.g. "2 platform jobs queued first";
    # None when there is none. Jobs added with --now don't wait for it.
    ahead: str | None = None
    # The arbiter's own data, for `gpu_run --status`.
    raw: dict | None = None


class Hold(Protocol):
    id: str
    lost: bool

    def open(self) -> None: ...
    def relabel(self, label: str) -> None: ...
    def release(self) -> None: ...


class Arbiter(Protocol):
    name: str
    # Whether its holds are reservations someone else sees, which a stopped
    # daemon can leave behind.
    reserves: bool

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        """One look at the card. hold_id: gpuq's hold, if it has one."""

    def hold(self, label: str) -> Hold:
        """Asks for the card. Nothing starts until a reading grants it."""

    def prepare(self, command: list[str], hold_id: str) -> list[str]:
        """The command as it should run under the hold."""

    def forget(self, hold_id: str) -> bool:
        """Gives back a hold a stopped daemon left behind; whether it is gone."""


class PlainHold:
    """A hold nobody else sees: only an id for GPU_RESERVATION_ID."""

    def __init__(self, label: str):
        self.id = str(uuid.uuid4())
        self.label = label
        self.lost = False

    def open(self) -> None:
        pass

    def relabel(self, label: str) -> None:
        self.label = label

    def release(self) -> None:
        pass


class NoArbiter:
    """The card always counts as free."""

    name = "none"
    reserves = False

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        card = Card("", "Not watched", "the none arbiter counts the card as always free")
        return Reading(others_busy=False, grant=FREE, wait_reason="", card=card)

    def hold(self, label: str) -> Hold:
        return PlainHold(label)

    def prepare(self, command: list[str], hold_id: str) -> list[str]:
        return command

    def forget(self, hold_id: str) -> bool:
        return True


class Broken(NoArbiter):
    """For a daemon whose config is wrong: it starts nothing and says why."""

    def __init__(self, message: str):
        self.name = "(config error)"
        self.message = message

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        return Reading(
            others_busy=True,
            grant=None,
            wait_reason=f"gpuq's config: {self.message}",
            card=Card("error", "gpuq's config is wrong", self.message),
        )


def config_path(home: Path) -> Path:
    return home / CONFIG_FILENAME


def load_config(home: Path) -> dict:
    """The config file's settings; empty when there is no file."""
    path = config_path(home)
    try:
        # utf-8-sig: PowerShell 5 starts a file it writes as utf8 with a BOM.
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except OSError as error:
        raise ConfigError(f"cannot read {path}: {error}") from None
    try:
        config = json.loads(text)
    except ValueError as error:
        raise ConfigError(f"{path} is not JSON: {error}") from None
    if not isinstance(config, dict):
        raise ConfigError(f"{path} must hold a JSON object")
    unknown = sorted(set(config) - set(CONFIG_KEYS))
    if unknown:
        known = "; ".join(f"{key}: {text}" for key, text in CONFIG_KEYS.items())
        raise ConfigError(f"{path} has unknown settings {', '.join(unknown)}. It takes {known}")
    threshold = config.get("free_below_mib")
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, int) or threshold <= 0):
        raise ConfigError(f"free_below_mib in {path} must be a whole number of MiB above 0")
    arbiter = config.get("arbiter")
    if arbiter is not None and not (
        isinstance(arbiter, str) or (isinstance(arbiter, list) and all(isinstance(name, str) for name in arbiter))
    ):
        raise ConfigError(f"arbiter in {path} must be a name or a list of names")
    comfyui = config.get("comfyui")
    if comfyui is not None:
        if not isinstance(comfyui, dict) or set(comfyui) - {"url"}:
            raise ConfigError(f'comfyui in {path} takes only {{"url": "http://..."}}')
        url = comfyui.get("url")
        if url is not None and not (isinstance(url, str) and url.startswith(("http://", "https://"))):
            raise ConfigError(f"comfyui's url in {path} must start with http:// or https://")
    order = config.get("order")
    if order is not None and order not in ORDERS:
        raise ConfigError(f'order in {path} must be {" or ".join(map(json.dumps, ORDERS))}')
    if not isinstance(config.get("tray", True), bool):
        raise ConfigError(f"tray in {path} must be true or false")
    return config


def tray_wanted(home: Path) -> bool:
    """Whether the daemon shows its icon. With a config that cannot be read it does, to say so."""
    try:
        return load_config(home).get("tray", True)
    except ConfigError:
        return True


def queue_order(home: Path) -> str:
    """Which waiting job goes first, by the config; the default when the config cannot be read,
    which the daemon reports."""
    try:
        return load_config(home).get("order", DEFAULT_ORDER)
    except ConfigError:
        return DEFAULT_ORDER


def save_order(home: Path, order: str) -> None:
    """Sets the queue's order in the config file, keeping its other settings. Raises ConfigError."""
    if order not in ORDERS:
        raise ConfigError(f'the order is {" or ".join(map(json.dumps, ORDERS))}, not {order!r}')
    config = load_config(home)
    config["order"] = order
    path = config_path(home)
    try:
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot write {path}: {error}") from None


def arbiter_names(value: str | list[str]) -> list[str]:
    """The names in a config list, or in text such as "image-studio,comfyui" or a
    running daemon's "image-studio + comfyui". Raises ConfigError."""
    if isinstance(value, str):
        value = value.replace("+", ",").split(",")
    names = [name.strip() for name in value if name.strip()]
    if not names:
        raise ConfigError("no arbiter named")
    for name in names:
        if name not in NAMES:
            raise ConfigError(f"no arbiter called {name!r}; there are {', '.join(NAMES)}")
    if len(set(names)) != len(names):
        raise ConfigError(f"an arbiter is named twice in {', '.join(names)}")
    if len(names) > 1 and "none" in names:
        raise ConfigError("none can't be combined with other arbiters")
    return names


def choose(home: Path | None = None, *, name: str | None = None) -> Arbiter:
    """The arbiter the config names. name: this one instead, e.g. the one a running daemon uses.

    Raises ConfigError for a config it cannot use.
    """
    # Imported here: they import this module.
    from gpuq.arbiters.comfyui import DEFAULT_URL, ComfyUI
    from gpuq.arbiters.image_studio import ImageStudio, companion_gpu_folder
    from gpuq.arbiters.nvidia_smi import FREE_BELOW_MIB, NvidiaSmi
    from gpuq.arbiters.several import Several
    from gpuq.store import gpuq_home

    config = load_config(home or gpuq_home())
    names = arbiter_names(name or os.environ.get(ARBITER_ENV) or config.get("arbiter", DEFAULT_ARBITER))
    memory = NvidiaSmi(free_below_mib=config.get("free_below_mib", FREE_BELOW_MIB))
    made = {
        "nvidia-smi": lambda: memory,
        "image-studio": lambda: ImageStudio(companion_gpu_folder(), memory=memory),
        "comfyui": lambda: ComfyUI((config.get("comfyui") or {}).get("url") or DEFAULT_URL),
        "none": NoArbiter,
    }
    parts = [made[name]() for name in names]
    return parts[0] if len(parts) == 1 else Several(parts)


def card_now(home: Path, daemon_status: dict | None) -> tuple[str, dict]:
    """(the arbiter's name, its card as JSON) for status and the UI: the
    daemon's last reading while it runs, or a fresh one by the config."""
    if daemon_status and daemon_status.get("card"):
        return daemon_status.get("arbiter") or "?", daemon_status["card"]
    try:
        arbiter = choose(home)
    except ConfigError as error:
        return "(config error)", Card("error", "gpuq's config is wrong", str(error)).to_json()
    return arbiter.name, arbiter.read(hold_id=None, own_job_running=False).card.to_json()
