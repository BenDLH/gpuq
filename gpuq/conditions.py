"""
When a queued job may start: its `--when` conditions, its `--after` job, and
work the arbiter puts first. Pure, so it is tested without a card.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

DURATION_PART = re.compile(r"(\d+)([hms])")
CLOCK_TIME = re.compile(r"^(\d{1,2}):(\d{2})$")


def parse_duration(text: str) -> int:
    """Seconds in "20m", "1h30m", "90s" or "2h". A bare number is minutes."""
    text = text.strip().lower()
    if text.isdigit():
        return int(text) * 60
    seconds = 0
    position = 0
    for match in DURATION_PART.finditer(text):
        if match.start() != position:
            raise ValueError(f"not a duration: {text!r}")
        value, unit = int(match.group(1)), match.group(2)
        seconds += value * {"h": 3600, "m": 60, "s": 1}[unit]
        position = match.end()
    if position != len(text) or seconds <= 0:
        raise ValueError(f"not a duration: {text!r}")
    return seconds


def parse_time(text: str, now: datetime) -> datetime:
    """A local time: "02:00" is its next occurrence after `now`; "2026-10-26T02:00" is that moment.

    `now` is aware; the result is aware.
    """
    text = text.strip()
    local_now = now.astimezone()
    clock = CLOCK_TIME.match(text)
    if clock:
        hour, minute = int(clock.group(1)), int(clock.group(2))
        if hour > 23 or minute > 59:
            raise ValueError(f"not a time: {text!r}")
        moment = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if moment <= local_now:
            moment += timedelta(days=1)
        return moment
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"not a time: {text!r}") from None
    return moment.astimezone() if moment.tzinfo is None else moment


def parse_when(values: list[str], now: datetime) -> tuple[int | None, datetime | None]:
    """(idle seconds, not before) from the `--when` values: free, idle:<duration>, at:<time>."""
    idle_seconds: int | None = None
    not_before: datetime | None = None
    for value in values:
        kind, _, argument = value.partition(":")
        if kind == "free" and not argument:
            continue
        if kind == "idle" and argument:
            if idle_seconds is not None:
                raise ValueError("--when idle given twice")
            idle_seconds = parse_duration(argument)
        elif kind == "at" and argument:
            if not_before is not None:
                raise ValueError("--when at given twice")
            not_before = parse_time(argument, now)
        else:
            raise ValueError(f"--when takes free, idle:<duration> or at:<time>, not {value!r}")
    return idle_seconds, not_before


class OthersIdle:
    """Since when nobody but gpuq has needed the card, from successive readings.

    An arbiter's own idea of idle cannot say this: the companion's idleSince
    is null while any reservation holds the card, gpuq's included.
    """

    def __init__(self) -> None:
        self.since: datetime | None = None

    def observe(self, others_busy: bool, now: datetime) -> None:
        if others_busy:
            self.since = None
        elif self.since is None:
            self.since = now


@dataclass(frozen=True)
class Readiness:
    ready: bool
    reason: str
    # The job it runs after failed or was cancelled: it never will run.
    blocked: bool = False


def format_duration(seconds: float) -> str:
    """"45s", "20m", "1h30m"."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    hours, minutes = divmod(seconds // 60, 60)
    if hours == 0:
        return f"{minutes}m"
    return f"{hours}h{minutes}m" if minutes else f"{hours}h"


def format_estimate(seconds: float) -> str:
    """An estimate, said roughly, as the page says it: "45s", "90s", "6m", "1h20m"."""
    seconds = round(seconds)
    if seconds < 120 and seconds % 60:
        return f"{seconds}s"
    return format_duration(60 * int(seconds / 60 + 0.5))


def clock_time(moment: datetime, now: datetime) -> str:
    """"10:52" today, "2026-12-02 10:52" on another day."""
    local = moment.astimezone()
    if local.date() == now.astimezone().date():
        return local.strftime("%H:%M")
    return local.strftime("%Y-%m-%d %H:%M")


def readiness(
    *,
    idle_seconds: int | None,
    not_before: datetime | None,
    after: str | None,
    skip_platform_wait: bool,
    dependency_state: str | None,
    others_idle_since: datetime | None,
    ahead: str | None,
    now: datetime,
) -> Readiness:
    """ahead: the work the arbiter puts before gpuq's, e.g. "2 platform jobs
    queued first"; None when there is none. skip_platform_wait (--now) does
    not wait for it."""
    if after is not None:
        if dependency_state in ("failed", "cancelled", "interrupted", None):
            what = dependency_state or "gone"
            return Readiness(False, f"job {after[:8]} it runs after is {what}", blocked=True)
        if dependency_state != "succeeded":
            paused = ", which is paused" if dependency_state == "paused" else ""
            return Readiness(False, f"waiting for job {after[:8]}{paused}")
    if not_before is not None and now < not_before:
        return Readiness(False, f"waiting until {clock_time(not_before, now)}")
    if not skip_platform_wait and ahead:
        return Readiness(False, f"waiting: {ahead}")
    if idle_seconds is not None:
        if others_idle_since is None:
            return Readiness(False, "waiting: the card is in use")
        idle_for = (now - others_idle_since).total_seconds()
        if idle_for < idle_seconds:
            return Readiness(
                False,
                f"waiting: idle {format_duration(idle_for)} of {format_duration(idle_seconds)}",
            )
    return Readiness(True, "ready")
