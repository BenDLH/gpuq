import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpuq.daemon import pid_alive, recover
from gpuq.store import ADDED, PAUSED_REASON, SHORTEST, AmbiguousId, Store

# The table as it was before jobs could be paused, as the live queue has it.
SCHEMA_BEFORE_PAUSING = """
create table jobs (
  id text primary key, seq integer not null, label text not null, command text not null, cwd text not null,
  idle_seconds integer, not_before text, after_id text, skip_platform_wait integer not null default 0,
  state text not null, reason text, added_at text not null, started_at text, ended_at text,
  exit_code integer, pid integer, log_path text not null
);
create index jobs_state_seq on jobs (state, seq);
"""


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.folder.name))

    def tearDown(self):
        self.folder.cleanup()

    def add(self, label="job", **fields):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=self.folder.name, **fields)

    def start(self, job, pid=1):
        self.assertTrue(self.store.claim(job.id))
        self.store.set_pid(job.id, pid)

    def test_jobs_keep_the_order_they_were_added_in(self):
        first, second = self.add("first"), self.add("second")
        self.assertEqual([job.id for job in self.store.queued()], [first.id, second.id])
        self.assertLess(first.seq, second.seq)
        self.assertEqual(self.store.get(first.id).command, ["python", "-c", "pass"])

    def test_finds_a_job_by_a_unique_prefix(self):
        job = self.add()
        self.assertEqual(self.store.get(job.id[:6]).id, job.id)
        for bad in ("", "zz", "a%", "a_"):
            with self.assertRaises(LookupError, msg=bad):
                self.store.get(bad)

    def test_an_ambiguous_prefix_says_so(self):
        # Seventeen ids cannot all start with a different hex digit.
        ids = [self.add().id for _ in range(17)]
        shared = next(digit for digit, count in Counter(job_id[0] for job_id in ids).items() if count > 1)
        with self.assertRaises(AmbiguousId):
            self.store.get(shared)

    def test_only_a_queued_job_can_be_cancelled(self):
        job = self.add()
        self.start(job)
        self.assertFalse(self.store.cancel(job.id))
        other = self.add()
        self.assertTrue(self.store.cancel(other.id))
        self.assertEqual(self.store.get(other.id).state, "cancelled")

    def test_a_job_is_claimed_once_and_only_while_queued(self):
        job = self.add()
        self.assertTrue(self.store.claim(job.id))
        self.assertEqual(self.store.get(job.id).state, "running")
        self.assertFalse(self.store.claim(job.id))

        paused, cancelled = self.add(), self.add()
        self.store.pause(paused.id)
        self.store.cancel(cancelled.id)
        self.assertFalse(self.store.claim(paused.id))
        self.assertFalse(self.store.claim(cancelled.id))
        self.assertEqual(self.store.get(paused.id).state, "paused")
        self.assertEqual(self.store.get(cancelled.id).state, "cancelled")

    def test_a_pause_and_a_claim_at_once_have_one_winner(self):
        for _ in range(40):
            job = self.add()
            barrier = threading.Barrier(2)
            results = {}

            def race(name, action):
                barrier.wait()
                results[name] = action(job.id)

            threads = [threading.Thread(target=race, args=("pause", self.store.pause)),
                       threading.Thread(target=race, args=("claim", self.store.claim))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertNotEqual(results["pause"], results["claim"])
            self.assertEqual(self.store.get(job.id).state, "paused" if results["pause"] else "running")

    def test_a_paused_job_keeps_its_place_and_says_so(self):
        first, second = self.add("first"), self.add("second")
        self.assertTrue(self.store.pause(first.id))

        paused = self.store.get(first.id)
        self.assertEqual(paused.state, "paused")
        self.assertEqual(paused.reason, PAUSED_REASON)
        self.assertEqual(paused.seq, first.seq)
        self.assertFalse(paused.finished)
        self.assertEqual([job.id for job in self.store.queued()], [second.id])
        self.assertEqual([job.id for job in self.store.waiting()], [first.id, second.id])
        self.assertEqual([job.id for job in self.store.jobs()], [first.id, second.id])

        self.assertTrue(self.store.resume(first.id))
        resumed = self.store.get(first.id)
        self.assertEqual(resumed.state, "queued")
        self.assertIsNone(resumed.reason)
        self.assertEqual([job.id for job in self.store.queued()], [first.id, second.id])

    def test_the_daemon_cannot_overwrite_a_paused_jobs_reason(self):
        job = self.add()
        self.store.pause(job.id)
        self.store.set_reason(job.id, "waiting until 13:00")
        self.assertEqual(self.store.get(job.id).reason, PAUSED_REASON)

    def test_only_a_queued_job_can_be_paused_and_only_a_paused_one_resumed(self):
        queued, running, finished = self.add(), self.add(), self.add()
        self.start(running)
        self.store.claim(finished.id)
        self.store.finish(finished.id, "succeeded", exit_code=0)
        before = {job.id: self.store.get(job.id) for job in (running, finished)}

        self.assertFalse(self.store.resume(queued.id))
        for job in (running, finished):
            self.assertFalse(self.store.pause(job.id))
            self.assertFalse(self.store.resume(job.id))
            self.assertEqual(self.store.get(job.id), before[job.id])
        self.assertTrue(self.store.pause(queued.id))
        self.assertFalse(self.store.pause(queued.id))

    def test_rescheduling_changes_the_conditions_and_nothing_else(self):
        moment = datetime(2026, 11, 1, 13, 0, tzinfo=timezone.utc)
        parent = self.add("parent")
        job = self.store.add(label="job", command=["python", "-c", "pass"], cwd=self.folder.name,
                             not_before=moment - timedelta(hours=1), after=parent.id, skip_platform_wait=True)
        self.add("behind")
        self.store.set_reason(job.id, "waiting until 12:00")
        before = self.store.get(job.id)

        self.assertTrue(self.store.reschedule(job.id, idle_seconds=600, not_before=moment))
        self.assertEqual(self.store.get(job.id), replace(before, idle_seconds=600, not_before=moment, reason=None))

        self.assertTrue(self.store.reschedule(job.id, idle_seconds=None, not_before=None))
        self.assertEqual(self.store.get(job.id), replace(before, idle_seconds=None, not_before=None, reason=None))

    def test_rescheduling_a_paused_job_leaves_it_paused(self):
        job = self.add()
        self.store.pause(job.id)
        self.assertTrue(self.store.reschedule(job.id, idle_seconds=60, not_before=None))
        rescheduled = self.store.get(job.id)
        self.assertEqual(rescheduled.state, "paused")
        self.assertEqual(rescheduled.reason, PAUSED_REASON)
        self.assertEqual(rescheduled.idle_seconds, 60)

    def test_a_job_that_has_started_cannot_be_rescheduled(self):
        running, finished = self.add(), self.add()
        self.start(running)
        self.store.claim(finished.id)
        self.store.finish(finished.id, "failed", exit_code=1)
        for job in (running, finished):
            before = self.store.get(job.id)
            self.assertFalse(self.store.reschedule(job.id, idle_seconds=60, not_before=None))
            self.assertEqual(self.store.get(job.id), before)

    def test_a_paused_job_can_be_cancelled(self):
        job = self.add()
        self.store.pause(job.id)
        self.assertTrue(self.store.cancel(job.id, "changed my mind"))
        self.assertEqual(self.store.get(job.id).state, "cancelled")
        self.assertEqual(self.store.get(job.id).reason, "changed my mind")

    def test_paused_jobs_hold_their_places_when_others_move(self):
        first, second, third = self.add("first"), self.add("second"), self.add("third")
        self.store.pause(second.id)

        self.assertTrue(self.store.move(third.id, "up"))
        self.assertEqual([job.label for job in self.store.waiting()], ["first", "third", "second"])
        self.assertTrue(self.store.move(second.id, "up"))
        self.assertEqual([job.label for job in self.store.waiting()], ["first", "second", "third"])
        self.assertEqual(self.store.get(second.id).state, "paused")

    def test_a_queue_from_before_pausing_keeps_its_rows_and_works(self):
        with tempfile.TemporaryDirectory() as folder:
            db = sqlite3.connect(Path(folder) / "gpuq.db")
            db.executescript(SCHEMA_BEFORE_PAUSING)
            db.execute(
                "insert into jobs (id, seq, label, command, cwd, not_before, state, reason, added_at, log_path)"
                " values ('abc123', 1, 'old', '[\"python\"]', '.', '2026-11-01T12:00:00+00:00', 'queued',"
                " 'waiting until 13:00', '2026-11-01T09:00:00+00:00', 'abc123.log')")
            db.commit()
            db.close()

            store = Store(Path(folder))
            job = store.get("abc123")
            self.assertEqual((job.state, job.label, job.reason), ("queued", "old", "waiting until 13:00"))
            self.assertEqual(job.not_before, datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc))
            self.assertTrue(store.pause(job.id))
            self.assertTrue(store.resume(job.id))
            self.assertTrue(store.claim(job.id))

    def test_an_older_queue_gains_the_estimate_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            db = sqlite3.connect(Path(folder) / "gpuq.db")
            db.executescript(SCHEMA_BEFORE_PAUSING)
            db.execute(
                "insert into jobs (id, seq, label, command, cwd, state, added_at, log_path)"
                " values ('abc123', 1, 'old', '[\"python\"]', '.', 'queued', '2026-11-01T09:00:00+00:00', 'a.log')")
            db.commit()
            db.close()

            store = Store(Path(folder))
            self.assertIsNone(store.get("abc123").estimate_seconds)
            # Opening it again, as the daemon and the CLI each do, finds the columns there.
            store = Store(Path(folder))
            short = store.add(label="short", command=["python"], cwd=".", estimate_seconds=60, order=SHORTEST)
            self.assertEqual([job.label for job in store.waiting()], ["short", "old"])
            self.assertEqual(store.get(short.id).estimate_seconds, 60)

    def add_estimated(self, label, minutes=None, order=SHORTEST, **fields):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=self.folder.name,
                              estimate_seconds=None if minutes is None else minutes * 60, order=order, **fields)

    def labels(self):
        return [job.label for job in self.store.waiting()]

    def test_shorter_estimates_go_ahead_and_jobs_without_one_go_behind(self):
        self.add_estimated("30m", 30)
        self.add_estimated("unknown")
        self.add_estimated("10m", 10)
        self.assertEqual(self.labels(), ["10m", "30m", "unknown"])
        # The same estimate keeps the order they came in.
        self.add_estimated("10m again", 10)
        self.add_estimated("unknown again")
        self.add_estimated("1h", 60)
        self.assertEqual(self.labels(), ["10m", "10m again", "30m", "1h", "unknown", "unknown again"])

    def test_a_job_does_not_pass_one_that_has_started_or_ended(self):
        running, ended = self.add_estimated("running", 30), self.add_estimated("ended", 30)
        self.start(running)
        self.store.finish(ended.id, "succeeded", exit_code=0)
        later = self.add_estimated("later", 30)
        short = self.add_estimated("short", 1)
        self.assertEqual(self.labels(), ["short", "later"])
        self.assertGreater(short.seq, running.seq)
        self.assertEqual([job.label for job in self.store.jobs(include_finished=True)],
                         ["running", "ended", "short", "later"])
        self.assertEqual(self.store.get(later.id).state, "queued")

    def test_a_job_never_goes_ahead_of_the_job_it_runs_after(self):
        parent = self.add_estimated("parent", 30)
        self.add_estimated("other", 20)
        self.add_estimated("child", 1, after=parent.id)
        self.assertEqual(self.labels(), ["other", "parent", "child"])

    def test_a_paused_job_keeps_its_place_but_can_be_passed(self):
        held = self.add_estimated("held", 30)
        self.store.pause(held.id)
        self.add_estimated("short", 5)
        self.assertEqual(self.labels(), ["short", "held"])
        self.assertEqual(self.store.get(held.id).state, "paused")

    def test_moving_by_hand_still_works(self):
        self.add_estimated("short", 5)
        long = self.add_estimated("long", 60)
        self.assertTrue(self.store.move(long.id, "up"))
        self.assertEqual(self.labels(), ["long", "short"])

    def test_by_default_jobs_run_in_the_order_they_were_added(self):
        self.add_estimated("30m", 30, order=ADDED)
        self.add_estimated("unknown", order=ADDED)
        self.add_estimated("10m", 10, order=ADDED)
        self.assertEqual(self.labels(), ["30m", "unknown", "10m"])
        # And a new estimate leaves a job where it is.
        self.assertTrue(self.store.set_estimate(self.store.waiting()[2].id, 60))
        self.assertEqual(self.labels(), ["30m", "unknown", "10m"])

    def test_reordering_puts_the_waiting_jobs_in_either_order(self):
        long = self.add_estimated("long", 60, order=ADDED)
        self.add_estimated("unknown", order=ADDED)
        short = self.add_estimated("short", 5, order=ADDED)
        self.add_estimated("child", 1, order=ADDED, after=long.id)
        running = self.add_estimated("running", 1, order=ADDED)
        self.start(running)
        self.store.pause(short.id)
        self.assertEqual(self.store.reorder(SHORTEST), 4)
        # As if each had been added with this order: a child never goes ahead of its parent,
        # and a paused job takes its place like any other.
        self.assertEqual(self.labels(), ["short", "long", "child", "unknown"])
        self.assertEqual(self.store.get(short.id).state, "paused")
        self.assertEqual(self.store.get(running.id).state, "running")
        # Moved by hand, then back to the order they came in.
        self.store.move(long.id, "up")
        self.assertEqual(self.store.reorder(ADDED), 4)
        self.assertEqual(self.labels(), ["long", "unknown", "short", "child"])
        with self.assertRaises(ValueError):
            self.store.reorder("fastest")

    def test_a_new_estimate_places_a_waiting_job_again(self):
        first, second, third = self.add_estimated("a", 10), self.add_estimated("b", 20), self.add_estimated("c", 30)
        self.assertTrue(self.store.set_estimate(third.id, 60 * 60, order=SHORTEST))
        self.assertEqual(self.labels(), ["a", "b", "c"])
        self.assertTrue(self.store.set_estimate(third.id, 5 * 60, order=SHORTEST))
        self.assertEqual(self.labels(), ["c", "a", "b"])
        self.assertTrue(self.store.set_estimate(third.id, 25 * 60, order=SHORTEST))
        self.assertEqual(self.labels(), ["a", "b", "c"])
        changed = self.store.get(third.id)
        self.assertEqual((changed.estimate_seconds, changed.estimate_runs), (25 * 60, None))
        self.assertEqual((changed.id, changed.state, changed.label), (third.id, "queued", "c"))

    def test_a_new_estimate_for_a_running_job_moves_nothing_and_an_ended_job_takes_none(self):
        running = self.add_estimated("running", 10)
        waiting = self.add_estimated("waiting", 20)
        self.start(running)
        self.assertTrue(self.store.set_estimate(running.id, 60 * 60))
        self.assertEqual(self.store.get(running.id).estimate_seconds, 3600)
        self.assertEqual(self.store.get(running.id).state, "running")
        self.store.finish(running.id, "succeeded", exit_code=0)
        self.assertFalse(self.store.set_estimate(running.id, 60))
        self.assertFalse(self.store.set_estimate("f" * 32, 60))
        self.assertEqual(self.labels(), ["waiting"])

    def test_past_durations_are_runs_that_succeeded_newest_first(self):
        def finished(label, command, minutes, state="succeeded"):
            job = self.store.add(label=label, command=command, cwd=".")
            self.store.claim(job.id)
            self.store.finish(job.id, state, exit_code=0)
            with self.store._connect() as db:
                ended = db.execute("select ended_at from jobs where id = ?", (job.id,)).fetchone()[0]
                started = datetime.fromisoformat(ended) - timedelta(minutes=minutes)
                db.execute("update jobs set started_at = ? where id = ?", (started.isoformat(), job.id))

        for minutes in (1, 2, 3):
            finished("render", ["python", "render.py"], minutes)
        finished("render", ["python", "render.py"], 9, state="failed")
        finished("other", ["python", "render.py"], 7)
        self.add("render")
        self.assertEqual(self.store.past_durations("render", ["python", "render.py"], 2), [180, 120])
        self.assertEqual(self.store.past_durations("new label", ["python", "render.py"], 5), [420, 180, 120, 60])
        self.assertEqual(self.store.past_durations("new label", ["python", "new.py"], 5), [])

    def test_lists_and_prunes_finished_jobs(self):
        done, waiting = self.add("done"), self.add("waiting")
        self.store.finish(done.id, "succeeded", exit_code=0)
        self.assertEqual([job.id for job in self.store.jobs()], [waiting.id])
        self.assertEqual(len(self.store.jobs(include_finished=True)), 2)
        self.assertEqual(self.store.prune(), 1)
        self.assertEqual([job.id for job in self.store.jobs(include_finished=True)], [waiting.id])

    def test_pruning_keeps_what_estimates_need_and_takes_the_logs(self):
        done, failed = self.add("eval"), self.add("eval")
        for job, state in ((done, "succeeded"), (failed, "failed")):
            self.store.claim(job.id)
            job.log_path.write_text("output", encoding="utf-8")
            self.store.finish(job.id, state, exit_code=0)
        waiting = self.add("next")
        waiting.log_path.write_text("kept", encoding="utf-8")
        before = self.store.past_durations("eval", [], 5)
        self.assertEqual(len(before), 1)
        self.assertEqual(self.store.prune(), 2)
        self.assertEqual(self.store.past_durations("eval", [], 5), before)
        self.assertEqual([path.stem for path in self.store.logs.iterdir()], [waiting.id])

    def test_pruning_leaves_a_job_that_another_still_runs_after(self):
        parent = self.add("parent")
        self.store.finish(parent.id, "succeeded", exit_code=0)
        child = self.store.add(label="child", command=["python"], cwd=".", after=parent.id)
        self.assertEqual(self.store.prune(), 0)
        self.store.cancel(child.id)
        self.assertEqual(self.store.prune(), 2)

    def test_moves_a_queued_job_past_its_queued_neighbour(self):
        first, running, second, third = self.add("first"), self.add("running"), self.add("second"), self.add("third")
        self.start(running)

        self.assertTrue(self.store.move(third.id, "up"))
        self.assertEqual([job.label for job in self.store.queued()], ["first", "third", "second"])
        self.assertTrue(self.store.move(third.id, "up"))
        self.assertEqual([job.label for job in self.store.queued()], ["third", "first", "second"])
        self.assertFalse(self.store.move(third.id, "up"))
        self.assertFalse(self.store.move(running.id, "down"))
        with self.assertRaises(ValueError):
            self.store.move(first.id, "sideways")

    def test_history_is_finished_jobs_newest_first(self):
        older, newer, waiting = self.add("older"), self.add("newer"), self.add("waiting")
        self.store.finish(older.id, "failed", exit_code=1)
        self.store.finish(newer.id, "succeeded", exit_code=0)
        self.assertEqual([job.label for job in self.store.history()], ["newer", "older"])

    def test_recovery_marks_running_jobs_interrupted(self):
        gone, starting = self.add("gone"), self.add("starting")
        self.start(gone, pid=999_999)
        self.store.claim(starting.id)
        self.assertIsNone(recover(self.store))

        self.assertEqual(self.store.get(gone.id).state, "interrupted")
        self.assertIn("ended before the next one started", self.store.get(gone.id).reason)
        self.assertEqual(self.store.get(starting.id).state, "interrupted")
        self.assertIn("may or may not have run", self.store.get(starting.id).reason)

    @unittest.skipUnless(sys.platform == "win32", "only Windows is supported")
    def test_recovery_hands_over_a_job_that_still_runs(self):
        job = self.add("still running")
        self.store.claim(job.id)
        process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        self.addCleanup(process.wait)
        self.addCleanup(process.stdin.close)
        self.store.set_pid(job.id, process.pid)
        with self.assertLogs("gpuq", level="INFO"):
            found, survivor = recover(self.store)
        self.assertEqual((found.id, survivor.pid), (job.id, process.pid))
        self.assertEqual(self.store.get(job.id).state, "running")

    def test_a_passed_variable_is_forgotten_once_the_job_ends(self):
        environment = {"PATH": "C:\\tools", "API_KEY": "hush-hush-hush"}
        ran, dropped = self.add("ran", environment=environment), self.add("dropped", environment=environment)
        self.start(ran)
        self.assertEqual(self.store.get(ran.id).environment, environment)
        self.store.finish(ran.id, "succeeded", exit_code=0)
        self.assertTrue(self.store.cancel(dropped.id))
        for job in (self.store.get(ran.id), self.store.get(dropped.id)):
            self.assertEqual(job.environment, {"PATH": "C:\\tools", "API_KEY": None})
            self.assertEqual(job.passed_env, ["API_KEY"])
        self.assertNotIn(b"hush-hush-hush", self.store.path.read_bytes())

    def test_pid_alive(self):
        self.assertTrue(pid_alive(os.getpid()))
        self.assertFalse(pid_alive(999_999))


if __name__ == "__main__":
    unittest.main()
