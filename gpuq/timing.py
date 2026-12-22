"""
How long jobs take, and when a queued one could start at the earliest.

Pure apart from `estimate_from_history`, which reads past runs from the store.
"""

from datetime import datetime, timedelta
from statistics import median

from gpuq.conditions import clock_time, format_duration, format_estimate
from gpuq.store import QUEUED, Job, Store

# An estimate from history is the median of this many latest runs, at most.
HISTORY_RUNS = 5


def estimate_from_history(store: Store, label: str, command: list[str]) -> tuple[int | None, int | None]:
    """(seconds, runs): the median of the latest runs that succeeded with this label, or this command."""
    durations = store.past_durations(label, command, HISTORY_RUNS)
    if not durations:
        return None, None
    return max(1, round(median(durations))), len(durations)


def estimate_text(job: Job) -> str:
    """"20m (given)", "6m (median of 5 past runs)", "4m (1 past run)" or "none"."""
    if job.estimate_seconds is None:
        return "none"
    amount = format_estimate(job.estimate_seconds)
    if job.estimate_runs is None:
        return f"{amount} (given)"
    if job.estimate_runs == 1:
        return f"{amount} (1 past run)"
    return f"{amount} (median of {job.estimate_runs} past runs)"


def expected_end(job: Job) -> datetime | None:
    """When a running job should end by its estimate."""
    if job.started_at is None or job.estimate_seconds is None:
        return None
    return job.started_at + timedelta(seconds=job.estimate_seconds)


def left_text(job: Job, now: datetime) -> str:
    """"~4m left" or "3m over its estimate" for a running job; empty without an estimate."""
    end = expected_end(job)
    if end is None:
        return ""
    left = (end - now).total_seconds()
    if left >= 60:
        return f"~{format_duration(left)} left"
    if left >= 0:
        return "under a minute left"
    return f"{format_duration(-left)} over its estimate"


def earliest_starts(running: Job | None, waiting: list[Job], now: datetime,
                    others_idle_since: datetime | None = None) -> dict[str, datetime | None]:
    """When each queued job could start at the earliest, by queue order and estimates.

    As the daemon does: one job at a time, each time the first queued job
    that is ready, where ready here means its `at` time has come, the card has
    been left alone for its `idle` time, and the job it runs after has ended.
    A running job past its estimate counts as ending now. Other programs using
    the card can only make a start later, so these are earliest starts, not
    predictions. others_idle_since: since when they have not; None counts from
    now.

    Every queued job has an entry. It is None where the answer depends on a
    job with no estimate, the running one included, or on a paused job.
    Paused jobs have none: they do not start.
    """
    queued = [job for job in waiting if job.state == QUEUED]
    starts: dict[str, datetime | None] = {job.id: None for job in queued}
    if running is not None:
        end = expected_end(running)
        if end is None:
            return starts
        clock = max(now, end)
    else:
        clock = now
    ready_at = {job.id: _ready_at(job, others_idle_since or now) for job in queued}
    in_queue = {job.id for job in waiting}
    ended: set[str] = set()
    pending = list(queued)
    while pending:
        free = [job for job in pending if job.after is None or job.after not in in_queue or job.after in ended]
        if not free:
            break
        startable = [job for job in free if ready_at[job.id] is None or ready_at[job.id] <= clock]
        if not startable:
            clock = min(ready_at[job.id] for job in free)
            continue
        job = startable[0]
        starts[job.id] = clock
        pending.remove(job)
        if job.estimate_seconds is None:
            break
        clock += timedelta(seconds=job.estimate_seconds)
        ended.add(job.id)
    return starts


def _ready_at(job: Job, idle_since: datetime) -> datetime | None:
    """When its `at` and `idle` conditions both hold, if nobody else uses the card meanwhile."""
    times = [job.not_before] if job.not_before else []
    if job.idle_seconds is not None:
        times.append(idle_since + timedelta(seconds=job.idle_seconds))
    return max(times, default=None)


def start_text(job: Job, starts: dict[str, datetime | None], now: datetime) -> str:
    """"earliest 10:52", "start unknown", or empty when it could start now, is paused, or waits for its time anyway."""
    if job.id not in starts:
        return ""
    start = starts[job.id]
    if start is None:
        return "" if job.not_before and job.not_before > now else "start unknown"
    if start <= now + timedelta(seconds=30):
        return ""
    return f"earliest {clock_time(start, now)}"


def queued_work(waiting: list[Job]) -> tuple[int, int]:
    """(seconds, jobs without an estimate) of the queued jobs, paused ones aside.

    The running job is not in it: it is shown on its own, with its time left.
    """
    seconds, unknown = 0, 0
    for job in waiting:
        if job.state != QUEUED:
            continue
        if job.estimate_seconds is None:
            unknown += 1
        else:
            seconds += job.estimate_seconds
    return seconds, unknown
