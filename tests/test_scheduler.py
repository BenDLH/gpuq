import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpuq.arbiters.image_studio import ImageStudio
from gpuq.arbiters.nvidia_smi import NvidiaSmi
from gpuq.files import FileLock
from gpuq.scheduler import Scheduler
from gpuq.store import PAUSED_REASON, SHORTEST, Store

T0 = datetime(2026, 10, 25, 10, 0, tzinfo=timezone.utc)


def companion(**fields):
    base = {
        "usedBy": "generation",
        "reservationId": None,
        "idleSince": "2026-10-25T09:00:00.000Z",
        "queue": [],
        "reservations": [],
        "platformWaiting": {"image": 0, "training": 0, "caption": 0},
    }
    return {**base, **fields}


class FakeHold:
    count = 0

    def __init__(self, label):
        FakeHold.count += 1
        self.id = f"res-{FakeHold.count}"
        self.label = label
        self.lost = False
        self.opened = False
        self.released = False

    def open(self):
        self.opened = True

    def relabel(self, label):
        self.label = label

    def release(self):
        self.released = True


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid
        self.code = None
        self.kills = 0
        # What a kill does: the exit code it leaves, or an error it raises.
        self.on_kill = 1

    def poll(self):
        return self.code

    def kill(self):
        self.kills += 1
        if isinstance(self.on_kill, Exception):
            raise self.on_kill
        self.code = self.on_kill


class World:
    """A scheduler over a real store, with the companion and processes played by hand."""

    def __init__(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.folder.name))
        self.time = T0
        self.state = companion()
        self.free = True
        self.holds = []
        self.processes = {}
        self.spawned = []
        self.arbiter = ImageStudio(
            Path(self.folder.name) / "companion",
            memory=NvidiaSmi(used_mib=lambda: 0 if self.free else 8000),
            read_state=lambda: self.state,
            make_hold=self._hold,
        )
        self.scheduler = Scheduler(
            store=self.store,
            arbiter=self.arbiter,
            spawn=self._spawn,
            now=lambda: self.time,
        )

    def _hold(self, label):
        hold = FakeHold(label)
        self.holds.append(hold)
        return hold

    def _spawn(self, job, reservation_id, log_file):
        process = FakeProcess(1000 + len(self.processes))
        self.spawned.append(job.id)
        self.processes[job.id] = process
        return process

    def add(self, label="job", **fields):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=self.folder.name, **fields)

    def grant(self):
        hold = self.holds[-1]
        self.state = companion(usedBy="reservation", reservationId=hold.id, idleSince=None,
                               reservations=[{"id": hold.id, "status": "granted"}])

    def tick(self, minutes=0):
        self.time += timedelta(minutes=minutes)
        self.scheduler.tick()

    def job_state(self, job):
        return self.store.get(job.id).state

    def close(self):
        if self.scheduler.running is not None:
            self.scheduler.running.log_file.close()
        self.folder.cleanup()


class AdoptTests(unittest.TestCase):
    """A job an earlier daemon started and that still runs when the next one comes."""

    def setUp(self):
        self.world = World()
        self.addCleanup(self.world.close)
        world = self.world
        world.scheduler.card_lock = FileLock(Path(world.folder.name) / "card.lock")
        self.addCleanup(world.scheduler.card_lock.release)
        self.job, self.child, self.other = world.add("surviving"), None, world.add("next")
        self.child = world.add("child", after=self.job.id)
        world.store.claim(self.job.id)
        world.store.set_pid(self.job.id, 77)
        self.process = FakeProcess(77)
        world.scheduler.adopt(world.store.get(self.job.id), self.process)

    def test_nothing_starts_beside_it_and_its_end_is_its_own(self):
        world = self.world
        for _ in range(3):
            world.tick()
        self.assertEqual(world.spawned, [])
        self.assertTrue(world.holds[-1].opened)
        self.assertFalse(FileLock(world.scheduler.card_lock.path).acquire())
        self.assertEqual(world.scheduler.status()["runningJob"], self.job.id)

        self.process.code = 0
        world.tick()
        self.assertEqual(world.job_state(self.job), "succeeded")
        world.tick()
        world.grant()
        world.tick()
        self.assertEqual(world.spawned, [self.other.id])
        self.assertEqual(world.job_state(self.child), "queued")

    def test_it_can_be_stopped(self):
        self.world.store.request_stop(self.job.id, "enough")
        self.world.tick()
        self.world.tick()
        self.assertEqual(self.process.kills, 1)
        self.assertEqual(self.world.job_state(self.job), "cancelled")


class SchedulerCase(unittest.TestCase):
    def setUp(self):
        self.world = World()

    def tearDown(self):
        self.world.close()

    def fail_once(self, method):
        """The store's `method` raises the first time it is called, as a locked database does."""
        real = getattr(self.world.store, method)
        calls = []

        def flaky(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                raise sqlite3.OperationalError("database is locked")
            return real(*args, **kwargs)

        setattr(self.world.store, method, flaky)


class SchedulerTests(SchedulerCase):
    def test_a_free_job_starts_once_its_reservation_is_granted(self):
        job = self.world.add()
        self.world.tick()
        self.assertEqual(len(self.world.holds), 1)
        self.assertEqual(self.world.job_state(job), "queued")

        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "running")

        self.world.processes[job.id].code = 0
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "succeeded")
        self.assertTrue(self.world.holds[0].released)

    def test_a_shorter_job_added_while_the_card_is_busy_starts_first(self):
        self.world.state = None
        self.world.free = False
        long = self.world.add("long", estimate_seconds=7200, order=SHORTEST)
        self.world.tick()
        self.assertIn("memory to free", self.world.store.get(long.id).reason)
        short = self.world.add("short", estimate_seconds=60, order=SHORTEST)
        self.world.tick()
        # The reason sits on the job that is next, not on the one asked for first.
        self.assertIn("memory to free", self.world.store.get(short.id).reason)
        self.assertEqual(self.world.store.get(long.id).reason, "ready; in line")
        self.world.free = True
        self.world.tick()
        self.assertEqual(self.world.spawned, [short.id])

    def test_a_job_moved_up_takes_over_a_pending_reservation(self):
        first, second = self.world.add("first"), self.world.add("second")
        self.world.tick()
        self.world.store.move(second.id, "up")
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.spawned, [second.id])
        self.assertEqual(len(self.world.holds), 1)
        self.assertEqual(self.world.holds[0].label, "second")
        self.assertEqual(self.world.job_state(first), "queued")

    def test_a_job_and_gpu_run_never_have_the_card_at_once(self):
        path = Path(self.world.folder.name) / "card.lock"
        self.world.scheduler.card_lock, gpu_run = FileLock(path), FileLock(path)
        self.world.state = None
        self.assertTrue(gpu_run.acquire())
        job = self.world.add()
        self.world.tick()
        self.assertEqual(self.world.spawned, [])
        self.assertIn("gpu_run", self.world.store.get(job.id).reason)
        gpu_run.release()
        self.world.tick()
        self.assertEqual(self.world.spawned, [job.id])
        self.assertFalse(gpu_run.acquire())
        self.world.processes[job.id].code = 0
        self.world.tick()
        self.assertTrue(gpu_run.acquire())
        gpu_run.release()

    def test_waits_for_platform_jobs_first(self):
        job = self.world.add()
        self.world.state = companion(platformWaiting={"image": 2})
        self.world.tick()
        self.assertEqual(self.world.holds, [])
        self.assertIn("2 platform jobs", self.world.store.get(job.id).reason)

    def test_gives_up_a_pending_reservation_when_platform_work_arrives(self):
        self.world.add()
        self.world.tick()
        self.world.state = companion(usedBy="training", platformWaiting={"image": 1})
        self.world.tick()
        self.assertTrue(self.world.holds[0].released)

    def test_keeps_the_reservation_for_a_job_that_follows_straight_on(self):
        first = self.world.add("first")
        second = self.world.add("second")
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.processes[first.id].code = 0
        self.world.tick()

        self.assertEqual(len(self.world.holds), 1)
        self.assertFalse(self.world.holds[0].released)
        self.assertEqual(self.world.holds[0].label, "second")
        self.assertEqual(self.world.job_state(second), "running")

    def test_lets_platform_work_in_between_its_own_jobs(self):
        first = self.world.add("first")
        second = self.world.add("second")
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.state = {**self.world.state, "platformWaiting": {"image": 1}}
        self.world.processes[first.id].code = 0
        self.world.tick()

        self.assertTrue(self.world.holds[0].released)
        self.assertEqual(self.world.job_state(second), "queued")

    def test_an_idle_job_waits_until_others_have_been_quiet_long_enough(self):
        job = self.world.add(idle_seconds=600)
        self.world.state = companion(usedBy="training")
        self.world.tick()
        self.world.state = companion()
        self.world.tick(minutes=1)
        self.world.tick(minutes=5)
        self.assertEqual(self.world.holds, [])
        self.assertIn("idle 5m of 10m", self.world.store.get(job.id).reason)
        self.world.tick(minutes=5)
        self.assertEqual(len(self.world.holds), 1)

    def test_a_timed_job_waits_for_its_time(self):
        self.world.add(not_before=T0 + timedelta(hours=2))
        self.world.tick(minutes=119)
        self.assertEqual(self.world.holds, [])
        self.world.tick(minutes=1)
        self.assertEqual(len(self.world.holds), 1)

    def test_a_failure_cancels_the_jobs_after_it(self):
        first = self.world.add("first")
        second = self.world.add("second", after=first.id)
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.processes[first.id].code = 2
        self.world.tick()
        self.world.tick()

        self.assertEqual(self.world.job_state(first), "failed")
        self.assertEqual(self.world.store.get(first.id).exit_code, 2)
        self.assertEqual(self.world.job_state(second), "cancelled")

    def test_a_job_cancelled_while_its_reservation_waits_gives_it_back(self):
        job = self.world.add()
        self.world.tick()
        self.world.store.cancel(job.id)
        self.world.tick()
        self.assertTrue(self.world.holds[0].released)

    def test_without_a_companion_starts_once_the_card_is_free(self):
        job = self.world.add()
        self.world.state = None
        self.world.free = False
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "queued")
        self.world.free = True
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "running")

    def test_stopping_leaves_a_running_jobs_reservation_to_expire(self):
        self.world.add()
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.scheduler.stop()
        self.assertFalse(self.world.holds[0].released)

    def test_a_job_that_cannot_start_fails(self):
        job = self.world.add()

        def refuse(*_):
            raise FileNotFoundError("no such program")

        self.world.scheduler.spawn = refuse
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "failed")
        self.assertIn("could not start", self.world.store.get(job.id).reason)

    def test_asks_again_when_a_pending_reservation_expires(self):
        job = self.world.add()
        self.world.tick()
        self.world.holds[0].lost = True
        self.world.tick()
        self.assertTrue(self.world.holds[0].released)
        self.assertEqual(len(self.world.holds), 2)
        self.assertTrue(self.world.holds[1].opened)

        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "running")

    def test_reserves_again_when_a_running_jobs_reservation_expires(self):
        first = self.world.add("first")
        second = self.world.add("second")
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.holds[0].lost = True
        self.world.tick()

        self.assertTrue(self.world.holds[0].released)
        self.assertEqual(len(self.world.holds), 2)
        self.assertTrue(self.world.holds[1].opened)
        self.assertEqual(self.world.holds[1].label, "first")
        self.assertEqual(self.world.job_state(first), "running")

        # Not granted, so the next job does not start on it.
        self.world.processes[first.id].code = 0
        self.world.tick()
        self.assertTrue(self.world.holds[1].released)
        self.assertEqual(self.world.job_state(second), "queued")

    def test_a_job_whose_start_was_not_recorded_is_not_started_again(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        self.fail_once("set_pid")
        with self.assertRaises(sqlite3.OperationalError):
            self.world.tick()
        self.world.tick()
        self.world.tick()
        self.assertEqual(self.world.spawned, [job.id])
        self.assertEqual(self.world.job_state(job), "running")

    def test_a_job_whose_end_was_not_recorded_is_recorded_next_tick(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.processes[job.id].code = 0
        self.fail_once("finish")
        with self.assertRaises(sqlite3.OperationalError):
            self.world.tick()
        self.assertEqual(self.world.job_state(job), "running")

        self.world.tick()
        self.assertEqual(self.world.job_state(job), "succeeded")
        self.assertIsNone(self.world.scheduler.running)
        self.assertEqual(job.log_path.read_bytes().count(b"exited with 0"), 1)

    def test_a_job_whose_claim_failed_is_started_once_next_tick(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        self.fail_once("claim")
        with self.assertRaises(sqlite3.OperationalError):
            self.world.tick()
        self.assertEqual(self.world.spawned, [])
        self.assertEqual(self.world.job_state(job), "queued")

        self.world.tick()
        self.assertEqual(self.world.spawned, [job.id])
        self.assertEqual(self.world.job_state(job), "running")
        self.assertEqual(len(self.world.holds), 1)

    def test_a_job_that_cannot_start_for_any_reason_fails_rather_than_sticking_as_running(self):
        job = self.world.add()

        def refuse(*_):
            raise ValueError("embedded null byte")

        self.world.scheduler.spawn = refuse
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "failed")
        self.assertIn("embedded null byte", self.world.store.get(job.id).reason)

    def test_a_job_whose_log_cannot_be_opened_fails_rather_than_sticking_as_running(self):
        job = self.world.add()
        job.log_path.mkdir()
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "failed")
        self.assertIn("could not start", self.world.store.get(job.id).reason)

    def test_a_failed_start_that_could_not_be_recorded_is_recorded_next_tick(self):
        job = self.world.add()

        def refuse(*_):
            raise FileNotFoundError("no such program")

        self.world.scheduler.spawn = refuse
        self.world.tick()
        self.world.grant()
        self.fail_once("finish")
        with self.assertRaises(sqlite3.OperationalError):
            self.world.tick()
        self.assertEqual(self.world.job_state(job), "running")

        self.world.tick()
        self.assertEqual(self.world.job_state(job), "failed")
        self.assertIsNone(self.world.scheduler.failed_start)


class PauseAndRescheduleTests(SchedulerCase):
    def test_a_paused_job_does_not_start_and_the_one_behind_it_does(self):
        first, second = self.world.add("first"), self.world.add("second")
        self.world.store.pause(first.id)
        self.world.tick()
        self.assertEqual([hold.label for hold in self.world.holds], ["second"])

        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.spawned, [second.id])
        self.assertEqual(self.world.job_state(first), "paused")
        self.assertEqual(self.world.store.get(first.id).reason, PAUSED_REASON)

    def test_a_resumed_job_goes_first_again(self):
        first, second = self.world.add("first"), self.world.add("second")
        self.world.store.pause(first.id)
        self.world.store.resume(first.id)
        self.world.tick()
        self.assertEqual([hold.label for hold in self.world.holds], ["first"])

    def test_a_resumed_job_gets_a_new_reason_from_the_daemon(self):
        job = self.world.add(not_before=T0 + timedelta(hours=1))
        self.world.store.pause(job.id)
        self.world.tick()
        self.assertEqual(self.world.store.get(job.id).reason, PAUSED_REASON)
        self.world.store.resume(job.id)
        self.world.tick()
        self.assertIn("waiting until", self.world.store.get(job.id).reason)

    def test_a_time_that_passes_during_a_pause_does_not_cancel_the_job(self):
        job = self.world.add(not_before=T0 + timedelta(hours=1))
        self.world.store.pause(job.id)
        self.world.tick(minutes=120)
        self.assertEqual(self.world.job_state(job), "paused")
        self.assertEqual(self.world.holds, [])

        self.world.store.resume(job.id)
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.spawned, [job.id])

    def test_a_job_after_a_paused_job_keeps_waiting(self):
        parent = self.world.add("parent")
        child = self.world.add("child", after=parent.id)
        self.world.store.pause(parent.id)
        self.world.tick()
        self.assertEqual(self.world.holds, [])
        self.assertEqual(self.world.job_state(child), "queued")
        self.assertIn("which is paused", self.world.store.get(child.id).reason)

        self.world.store.resume(parent.id)
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.processes[parent.id].code = 0
        self.world.tick()
        self.assertEqual(self.world.spawned, [parent.id, child.id])

    def test_a_paused_job_is_cancelled_when_the_job_it_runs_after_fails(self):
        parent = self.world.add("parent")
        child = self.world.add("child", after=parent.id)
        self.world.store.pause(child.id)
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.world.processes[parent.id].code = 1
        self.world.tick()
        self.world.tick()
        self.assertEqual(self.world.job_state(child), "cancelled")

    def test_pausing_a_job_whose_reservation_waits_gives_it_back_and_the_next_goes(self):
        first, second = self.world.add("first"), self.world.add("second")
        self.world.tick()
        self.world.store.pause(first.id)
        self.world.tick()
        self.assertTrue(self.world.holds[0].released)
        self.assertEqual(self.world.job_state(first), "paused")

        self.world.tick()
        self.assertEqual(self.world.holds[1].label, "second")

    def test_pausing_a_job_once_its_reservation_is_granted_does_not_start_it(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        self.world.store.pause(job.id)
        self.world.tick()
        self.assertEqual(self.world.spawned, [])
        self.assertTrue(self.world.holds[0].released)

    def test_a_job_paused_just_before_its_start_does_not_start(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        read = self.world.store.queued_job

        def paused_after_the_read(job_id):
            found = read(job_id)
            self.world.store.pause(job_id)
            return found

        self.world.store.queued_job = paused_after_the_read
        self.world.tick()
        self.world.store.queued_job = read
        self.assertEqual(self.world.spawned, [])
        self.assertEqual(self.world.job_state(job), "paused")

        self.world.tick()
        self.assertTrue(self.world.holds[0].released)

    def test_a_job_cancelled_just_before_its_start_does_not_start(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        read = self.world.store.queued_job

        def cancelled_after_the_read(job_id):
            found = read(job_id)
            self.world.store.cancel(job_id)
            return found

        self.world.store.queued_job = cancelled_after_the_read
        self.world.tick()
        self.assertEqual(self.world.spawned, [])
        self.assertEqual(self.world.job_state(job), "cancelled")

    def test_a_job_paused_as_it_would_follow_straight_on_does_not_start(self):
        first, second = self.world.add("first"), self.world.add("second")
        self.world.tick()
        self.world.grant()
        self.world.tick()
        hold = self.world.holds[0]
        hold.relabel = lambda label: self.world.store.pause(second.id)
        self.world.processes[first.id].code = 0
        self.world.tick()
        self.assertEqual(self.world.spawned, [first.id])
        self.assertEqual(self.world.job_state(second), "paused")

        self.world.tick()
        self.assertTrue(hold.released)

    def test_nothing_changes_a_job_from_the_moment_its_process_is_being_made(self):
        job = self.world.add()
        self.world.tick()
        self.world.grant()
        spawn = self.world.scheduler.spawn
        tried = []

        def spawn_while_others_try(*args):
            tried.append(self.world.store.pause(job.id))
            tried.append(self.world.store.reschedule(job.id, idle_seconds=60, not_before=None))
            tried.append(self.world.store.cancel(job.id))
            return spawn(*args)

        self.world.scheduler.spawn = spawn_while_others_try
        self.world.tick()
        self.assertEqual(tried, [False, False, False])
        running = self.world.store.get(job.id)
        self.assertEqual(running.state, "running")
        self.assertEqual(running.pid, self.world.processes[job.id].pid)
        self.assertIsNone(running.idle_seconds)
        self.assertIsNone(self.world.processes[job.id].poll())

    def test_a_reschedule_to_later_gives_a_waiting_reservation_back(self):
        job = self.world.add()
        self.world.tick()
        self.world.store.reschedule(job.id, idle_seconds=None, not_before=T0 + timedelta(hours=1))
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.spawned, [])
        self.assertTrue(self.world.holds[0].released)
        self.assertIn("waiting until", self.world.store.get(job.id).reason)

        self.world.state = companion()
        self.world.tick(minutes=59)
        self.assertEqual(len(self.world.holds), 1)
        self.world.tick(minutes=1)
        self.assertEqual(len(self.world.holds), 2)
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.spawned, [job.id])

    def test_a_reschedule_to_sooner_lets_it_start_from_its_old_place(self):
        first = self.world.add("first", not_before=T0 + timedelta(hours=8))
        second = self.world.add("second", not_before=T0 + timedelta(hours=8))
        self.world.tick()
        self.assertEqual(self.world.holds, [])
        self.world.store.reschedule(second.id, idle_seconds=None, not_before=None)
        self.world.store.reschedule(first.id, idle_seconds=None, not_before=None)
        self.assertIsNone(self.world.store.get(first.id).reason)
        self.world.tick()
        self.assertEqual([hold.label for hold in self.world.holds], ["first"])

    def test_a_rescheduled_paused_job_stays_paused_until_resumed(self):
        job = self.world.add(not_before=T0 + timedelta(hours=8))
        self.world.store.pause(job.id)
        self.world.store.reschedule(job.id, idle_seconds=None, not_before=None)
        self.world.tick()
        self.assertEqual(self.world.holds, [])
        self.assertEqual(self.world.job_state(job), "paused")

        self.world.store.resume(job.id)
        self.world.tick()
        self.assertEqual(len(self.world.holds), 1)



class StopTests(SchedulerCase):
    def start(self, label="job", **fields):
        job = self.world.add(label, **fields)
        self.world.tick()
        self.world.grant()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "running")
        return job

    def test_a_running_job_asked_to_stop_is_killed_and_recorded_cancelled(self):
        job = self.start()
        self.assertTrue(self.world.store.request_stop(job.id, "stopped from the UI"))
        self.world.tick()
        self.assertEqual(self.world.processes[job.id].kills, 1)
        self.world.tick()

        ended = self.world.store.get(job.id)
        self.assertEqual(ended.state, "cancelled")
        self.assertEqual(ended.exit_code, 1)
        self.assertEqual(ended.reason, "stopped: stopped from the UI")
        self.assertIn(b"stopping: stopped from the UI", ended.log_path.read_bytes())
        self.assertTrue(self.world.holds[0].released)

    def test_a_job_that_ends_on_its_own_before_the_kill_keeps_its_own_end(self):
        job = self.start()
        self.world.store.request_stop(job.id, "too late")
        self.world.processes[job.id].code = 0
        self.world.tick()
        self.assertEqual(self.world.processes[job.id].kills, 0)
        self.assertEqual(self.world.job_state(job), "succeeded")

    def test_a_killed_job_is_cancelled_even_when_it_exits_0(self):
        job = self.start()
        self.world.processes[job.id].on_kill = 0
        self.world.store.request_stop(job.id, "asked")
        self.world.tick()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "cancelled")

    def test_a_kill_that_fails_is_tried_again_next_tick(self):
        job = self.start()
        process = self.world.processes[job.id]
        process.on_kill = RuntimeError("access denied")
        self.world.store.request_stop(job.id, "asked")
        self.world.tick()
        self.world.tick()
        self.assertEqual(process.kills, 2)
        self.assertEqual(self.world.job_state(job), "running")
        process.on_kill = 1
        self.world.tick()
        self.world.tick()
        self.assertEqual(self.world.job_state(job), "cancelled")

    def test_stopping_a_job_cancels_the_jobs_after_it_and_the_next_starts(self):
        first = self.start("first")
        after = self.world.add("after", after=first.id)
        other = self.world.add("other")
        self.world.store.request_stop(first.id, "asked")
        self.world.tick()
        self.world.tick()
        self.world.tick()
        self.assertEqual(self.world.job_state(after), "cancelled")
        self.assertEqual(self.world.job_state(other), "running")

    def test_a_stop_request_only_lands_on_a_running_job(self):
        queued = self.world.add()
        self.assertFalse(self.world.store.request_stop(queued.id, "asked"))
        self.assertIsNone(self.world.store.get(queued.id).stop_reason)


if __name__ == "__main__":
    unittest.main()
