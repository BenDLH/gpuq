"""How a job is described to people, the same way in the CLI and the UI."""

from datetime import datetime

from gpuq.conditions import format_duration
from gpuq.store import Job


def local_time(moment: datetime | None) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M:%S") if moment else "-"


def condition_parts(job: Job) -> list[str]:
    """Each condition the job waits on, e.g. ["idle 20m", "at 2026-10-26 02:00"]; empty means free."""
    parts = []
    if job.idle_seconds is not None:
        parts.append(f"idle {format_duration(job.idle_seconds)}")
    if job.not_before is not None:
        parts.append(f"at {local_time(job.not_before)[:-3]}")
    if job.after:
        parts.append(f"after job {job.after[:8]}")
    if job.skip_platform_wait:
        parts.append("now")
    return parts


def condition(job: Job) -> str:
    return ", ".join(condition_parts(job)) or "free"


def refused(job: Job, state: str, allowed: str) -> str:
    """Why a job was left alone, e.g. "7f3a is running; only a queued job can be paused"."""
    return f"{job.short_id} is {state}; only {allowed}"
