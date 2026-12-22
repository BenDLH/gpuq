import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpuq.conditions import format_estimate
from gpuq.store import PAUSED, QUEUED, RUNNING, Job, Store
from gpuq.timing import (earliest_starts, estimate_from_history, estimate_text, left_text, queued_work,
                         start_text)

NOW = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)


def job(name, *, state=QUEUED, estimate=None, runs=None, after=None, not_before=None, started=None, idle=None):
    return Job(
        id=name, seq=0, label=name, command=["python"], cwd=".", idle_seconds=idle, not_before=not_before,
        after=after, skip_platform_wait=False, state=state, reason=None, added_at=NOW, started_at=started,
        ended_at=None, exit_code=None, pid=None, log_path=Path(f"{name}.log"),
        estimate_seconds=None if estimate is None else int(estimate.total_seconds()), estimate_runs=runs,
    )


class EarliestStartTests(unittest.TestCase):
    def test_jobs_follow_one_another_by_their_estimates(self):
        queue = [job("a", estimate=5 * MINUTE), job("b", estimate=10 * MINUTE), job("c")]
        self.assertEqual(earliest_starts(None, queue, NOW),
                         {"a": NOW, "b": NOW + 5 * MINUTE, "c": NOW + 15 * MINUTE})

    def test_they_wait_for_the_running_job_to_end(self):
        running = job("r", state=RUNNING, estimate=10 * MINUTE, started=NOW - 4 * MINUTE)
        starts = earliest_starts(running, [job("a", estimate=5 * MINUTE), job("b")], NOW)
        self.assertEqual(starts, {"a": NOW + 6 * MINUTE, "b": NOW + 11 * MINUTE})

    def test_a_running_job_over_its_estimate_counts_as_ending_now(self):
        running = job("r", state=RUNNING, estimate=10 * MINUTE, started=NOW - 30 * MINUTE)
        self.assertEqual(earliest_starts(running, [job("a")], NOW), {"a": NOW})

    def test_a_job_with_no_estimate_leaves_the_jobs_after_it_unknown(self):
        queue = [job("a", estimate=5 * MINUTE), job("b"), job("c", estimate=MINUTE)]
        self.assertEqual(earliest_starts(None, queue, NOW), {"a": NOW, "b": NOW + 5 * MINUTE, "c": None})
        running = job("r", state=RUNNING, started=NOW - MINUTE)
        self.assertEqual(earliest_starts(running, queue, NOW), {"a": None, "b": None, "c": None})

    def test_a_job_waiting_for_its_time_lets_the_ones_behind_it_go_first(self):
        queue = [job("late", estimate=5 * MINUTE, not_before=NOW + 60 * MINUTE),
                 job("a", estimate=20 * MINUTE), job("b", estimate=60 * MINUTE)]
        self.assertEqual(earliest_starts(None, queue, NOW), {
            "a": NOW, "b": NOW + 20 * MINUTE,
            # Due at 11:00 while b runs, so it starts when b ends.
            "late": NOW + 80 * MINUTE,
        })
        queue = [job("late", estimate=5 * MINUTE, not_before=NOW + 60 * MINUTE), job("a", estimate=MINUTE)]
        self.assertEqual(earliest_starts(None, queue, NOW), {"a": NOW, "late": NOW + 60 * MINUTE})

    def test_a_job_waiting_for_quiet_starts_no_sooner_than_that(self):
        queue = [job("quiet", estimate=MINUTE, idle=1200), job("a", estimate=5 * MINUTE)]
        self.assertEqual(earliest_starts(None, queue, NOW), {"a": NOW, "quiet": NOW + 20 * MINUTE})
        self.assertEqual(earliest_starts(None, queue, NOW, NOW - 12 * MINUTE),
                         {"a": NOW, "quiet": NOW + 8 * MINUTE})

    def test_a_job_waits_for_the_job_it_runs_after(self):
        queue = [job("child", estimate=MINUTE, after="parent"), job("parent", estimate=10 * MINUTE)]
        self.assertEqual(earliest_starts(None, queue, NOW), {"parent": NOW, "child": NOW + 10 * MINUTE})
        # One that already ended, or is running, holds nothing up.
        self.assertEqual(earliest_starts(None, [job("child", estimate=MINUTE, after="gone")], NOW), {"child": NOW})

    def test_paused_jobs_do_not_start_and_hold_up_only_what_runs_after_them(self):
        queue = [job("held", state=PAUSED, estimate=30 * MINUTE), job("child", after="held"),
                 job("a", estimate=MINUTE)]
        self.assertEqual(earliest_starts(None, queue, NOW), {"child": None, "a": NOW})

    def test_start_text(self):
        a, b, c = job("a"), job("b"), job("c", state=PAUSED)
        starts = {"a": NOW, "b": NOW + 90 * MINUTE}
        self.assertEqual(start_text(a, starts, NOW), "")
        self.assertRegex(start_text(b, starts, NOW), r"^earliest \d\d:\d\d$")
        self.assertEqual(start_text(c, starts, NOW), "")
        self.assertEqual(start_text(a, {"a": None}, NOW), "start unknown")


class EstimateTests(unittest.TestCase):
    def test_estimate_text_says_where_it_came_from(self):
        self.assertEqual(estimate_text(job("a")), "none")
        self.assertEqual(estimate_text(job("a", estimate=20 * MINUTE)), "20m (given)")
        self.assertEqual(estimate_text(job("a", estimate=6 * MINUTE, runs=5)), "6m (median of 5 past runs)")
        self.assertEqual(estimate_text(job("a", estimate=4 * MINUTE, runs=1)), "4m (1 past run)")

    def test_estimates_are_said_as_the_page_says_them(self):
        for seconds, text in ((45, "45s"), (60, "1m"), (90, "90s"), (150, "3m"), (372, "6m"), (5400, "1h30m")):
            self.assertEqual(format_estimate(seconds), text)

    def test_time_left_of_a_running_job(self):
        running = job("r", state=RUNNING, estimate=10 * MINUTE, started=NOW - 4 * MINUTE)
        self.assertEqual(left_text(running, NOW), "~6m left")
        self.assertEqual(left_text(running, NOW + 5.5 * MINUTE), "under a minute left")
        self.assertEqual(left_text(running, NOW + 9 * MINUTE), "3m over its estimate")
        self.assertEqual(left_text(job("r", state=RUNNING, started=NOW), NOW), "")

    def test_queued_work_adds_up_the_queued_jobs_only(self):
        queue = [job("a", estimate=5 * MINUTE), job("b"), job("held", state=PAUSED, estimate=60 * MINUTE)]
        self.assertEqual(queued_work(queue), (5 * 60, 1))
        self.assertEqual(queued_work([]), (0, 0))

    def test_an_estimate_from_history_is_the_median_of_the_latest_runs_that_succeeded(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder))
            self.assertEqual(estimate_from_history(store, "render", ["python", "render.py"]), (None, None))
            for minutes in (3, 4, 100, 5):
                finished(store, "render", ["python", "render.py"], minutes * MINUTE)
            finished(store, "render", ["python", "render.py"], 1 * MINUTE, state="failed")
            self.assertEqual(estimate_from_history(store, "render", ["python", "render.py"]), (270, 4))
            # Another label, the same command.
            self.assertEqual(estimate_from_history(store, "render again", ["python", "render.py"]), (270, 4))
            self.assertEqual(estimate_from_history(store, "other", ["python", "other.py"]), (None, None))


def finished(store, label, command, took, state="succeeded"):
    """A job that ran for `took` and ended in `state`, recorded as the store records one."""
    added = store.add(label=label, command=command, cwd=".")
    store.claim(added.id)
    store.finish(added.id, state, exit_code=0 if state == "succeeded" else 1)
    with store._connect() as db:
        ended = datetime.fromisoformat(db.execute("select ended_at from jobs where id = ?",
                                                  (added.id,)).fetchone()[0])
        db.execute("update jobs set started_at = ? where id = ?", ((ended - took).isoformat(), added.id))
    return store.get(added.id)


if __name__ == "__main__":
    unittest.main()
