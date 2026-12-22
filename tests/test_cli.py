import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

from gpuq import cli
from gpuq.arbiters import RESERVATION_ENV
from gpuq.devices import Devices
from gpuq.files import FileLock
from gpuq.scheduler import CARD_LOCK_FILENAME
from gpuq.store import PAUSED_REASON, SUCCEEDED, Store
from gpuq.ui import job_json

# A job that writes in the console's code page: 0xb7 is "·" in cp1252 and
# not valid UTF-8, so decoding it as UTF-8 yields U+FFFD, which cp1252 cannot encode.
LOG_BYTES = b"step 1 \xb7 loss 0.12\r\n\xff\xfe done\r\n"


class Cp1252ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        environment = mock.patch.dict(os.environ, {"GPUQ_HOME": self.folder.name})
        environment.start()
        self.addCleanup(environment.stop)
        store = Store(Path(self.folder.name))
        self.job = store.add(label="rin ✓ lora · 日本", command=["python", "-c", "pass"],
                             cwd=self.folder.name)
        self.job.log_path.write_bytes(LOG_BYTES)
        store.finish(self.job.id, SUCCEEDED, exit_code=0)

    def tearDown(self):
        self.folder.cleanup()

    def run_cli(self, *argv: str) -> bytes:
        output = io.BytesIO()
        console = io.TextIOWrapper(output, encoding="cp1252", errors="strict", newline="")
        with mock.patch("sys.stdout", console), mock.patch("sys.stderr", console):
            self.assertEqual(cli.main(list(argv)), 0)
            console.flush()
        return output.getvalue()

    def test_log_passes_the_job_bytes_through_unchanged(self):
        self.assertEqual(self.run_cli("log", self.job.short_id), LOG_BYTES)
        self.assertEqual(self.run_cli("log", "-f", self.job.short_id), LOG_BYTES)

    def test_commands_printing_a_label_replace_what_the_console_cannot_encode(self):
        for argv in (("list", "--all"), ("show", self.job.short_id)):
            printed = self.run_cli(*argv).decode("cp1252")
            self.assertIn("rin ? lora · ??", printed, msg=argv)


class QueueCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        home = Path(self.folder.name)
        environment = mock.patch.dict(os.environ, {
            "GPUQ_HOME": str(home), "GPUQ_ARBITER": "none"})
        environment.start()
        self.addCleanup(environment.stop)
        self.store = Store(home)

    def tearDown(self):
        self.folder.cleanup()

    def add(self, label="job", **fields):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=self.folder.name, **fields)

    def running(self):
        job = self.add("running")
        self.store.claim(job.id)
        self.store.set_pid(job.id, 4242)
        return job

    def finished(self):
        job = self.add("finished")
        self.store.claim(job.id)
        self.store.finish(job.id, SUCCEEDED, exit_code=0)
        return job

    def run_cli(self, *argv):
        """(exit code, stdout, stderr), as the shell would see them."""
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
                if isinstance(code, str):
                    err.write(code)
                    code = 1
        return code, out.getvalue(), err.getvalue()


class PauseAndRescheduleTests(QueueCase):
    def test_cancel_leaves_a_running_job_alone_without_kill(self):
        job = self.running()
        code, _, err = self.run_cli("cancel", job.short_id)
        self.assertEqual(code, 1)
        self.assertIn("add --kill", err)
        self.assertIsNone(self.store.get(job.id).stop_reason)

    def test_cancel_kill_needs_a_daemon(self):
        job = self.running()
        with mock.patch.object(cli, "read_status", return_value=None):
            code, _, err = self.run_cli("cancel", "--kill", job.short_id)
        self.assertEqual(code, 1)
        self.assertIn("no daemon", err)
        self.assertIsNone(self.store.get(job.id).stop_reason)

    def test_cancel_kill_asks_the_daemon_and_waits_for_the_end(self):
        job = self.running()

        def daemon():
            # The daemon's next look: it kills the job and records it.
            while self.store.stop_requested(job.id) is None:
                time.sleep(0.05)
            self.store.finish(job.id, "cancelled", exit_code=1, reason="stopped: asked")

        worker = threading.Thread(target=daemon)
        worker.start()
        with mock.patch.object(cli, "read_status", return_value={"pid": 1}):
            code, printed, _ = self.run_cli("cancel", "--kill", job.short_id)
        worker.join(timeout=10)
        self.assertEqual(code, 0)
        self.assertIn("stopped", printed)

    def test_cancel_kill_on_a_queued_job_just_cancels_it(self):
        job = self.add()
        self.assertEqual(self.run_cli("cancel", "--kill", job.short_id)[0], 0)
        self.assertEqual(self.store.get(job.id).state, "cancelled")

    def test_reschedule_takes_what_add_takes_and_replaces_what_the_job_had(self):
        job = self.add(idle_seconds=1200)

        code, printed, _ = self.run_cli("reschedule", job.short_id, "--when", "at:2026-12-01T13:00")
        self.assertEqual(code, 0)
        self.assertIn("at 2026-12-01 13:00", printed)
        changed = self.store.get(job.id)
        self.assertIsNone(changed.idle_seconds)
        self.assertEqual(changed.not_before.astimezone().strftime("%Y-%m-%d %H:%M"), "2026-12-01 13:00")

        self.assertEqual(self.run_cli("reschedule", job.short_id, "--when", "idle:20m")[0], 0)
        changed = self.store.get(job.id)
        self.assertEqual(changed.idle_seconds, 1200)
        self.assertIsNone(changed.not_before)

        self.assertEqual(self.run_cli("reschedule", job.short_id, "--when", "at:13:00", "--when", "idle:5m")[0], 0)
        changed = self.store.get(job.id)
        self.assertEqual(changed.idle_seconds, 300)
        self.assertEqual(changed.not_before.astimezone().strftime("%H:%M"), "13:00")

        self.assertEqual(self.run_cli("reschedule", job.short_id, "--when", "free")[0], 0)
        changed = self.store.get(job.id)
        self.assertIsNone(changed.idle_seconds)
        self.assertIsNone(changed.not_before)

    def test_reschedule_keeps_everything_but_the_condition(self):
        parent = self.add("parent")
        job = self.add("mine", after=parent.id, skip_platform_wait=True, not_before=None)
        self.add("behind")
        self.assertEqual(self.run_cli("reschedule", job.short_id, "--when", "idle:5m")[0], 0)
        changed = self.store.get(job.id)
        self.assertEqual((changed.id, changed.seq, changed.label, changed.command, changed.cwd, changed.after,
                          changed.skip_platform_wait, changed.log_path, changed.added_at),
                         (job.id, job.seq, job.label, job.command, job.cwd, job.after,
                          job.skip_platform_wait, job.log_path, job.added_at))

    def test_reschedule_needs_a_when(self):
        job = self.add()
        code, _, printed = self.run_cli("reschedule", job.short_id)
        self.assertEqual(code, 2)
        self.assertIn("--when", printed)

    def test_a_bad_when_changes_nothing(self):
        job = self.add(idle_seconds=60)
        for bad in ("at:25:00", "idle:soon", "sometime", "idle:5m,at:13:00"):
            code, _, printed = self.run_cli("reschedule", job.short_id, "--when", bad)
            self.assertEqual(code, 1, msg=bad)
            self.assertIn("gpuq reschedule:", printed, msg=bad)
            self.assertEqual(self.store.get(job.id), job, msg=bad)

    def test_an_unknown_id_is_an_error(self):
        for argv in (("pause", "abcdef"), ("resume", "abcdef"), ("reschedule", "abcdef", "--when", "free")):
            code, _, printed = self.run_cli(*argv)
            self.assertEqual(code, 1, msg=argv)
            self.assertIn("no job abcdef", printed, msg=argv)

    def test_a_job_that_has_started_or_ended_is_refused_and_left_alone(self):
        for job in (self.running(), self.finished()):
            before = self.store.get(job.id)
            for argv in (("pause", job.short_id), ("resume", job.short_id),
                         ("reschedule", job.short_id, "--when", "at:13:00")):
                code, printed, complaint = self.run_cli(*argv)
                self.assertEqual(code, 1, msg=argv)
                self.assertEqual(printed, "", msg=argv)
                self.assertIn(f"gpuq {argv[0]}: {job.short_id} is {before.state}; only ", complaint, msg=argv)
                self.assertEqual(self.store.get(job.id), before, msg=argv)

    def test_pause_and_resume_change_the_state_and_doing_it_twice_is_harmless(self):
        job = self.add()
        self.assertEqual(self.run_cli("pause", job.short_id)[:2], (0, f"{job.short_id} paused\n"))
        self.assertEqual(self.store.get(job.id).state, "paused")
        self.assertEqual(self.run_cli("pause", job.short_id)[:2], (0, f"{job.short_id} is already paused\n"))
        self.assertEqual(self.store.get(job.id).state, "paused")

        self.assertEqual(self.run_cli("resume", job.short_id)[:2], (0, f"{job.short_id} resumed\n"))
        self.assertEqual(self.store.get(job.id).state, "queued")
        self.assertEqual(self.run_cli("resume", job.short_id)[:2], (0, f"{job.short_id} is not paused\n"))
        self.assertEqual(self.store.get(job.id).state, "queued")

    def test_a_rescheduled_paused_job_says_it_stays_paused(self):
        job = self.add()
        self.run_cli("pause", job.short_id)
        code, printed, _ = self.run_cli("reschedule", job.short_id, "--when", "idle:5m")
        self.assertEqual(code, 0)
        self.assertIn("idle 5m", printed)
        self.assertIn("still paused", printed)
        self.assertEqual(self.store.get(job.id).state, "paused")

    def test_a_cancel_and_a_move_work_on_a_paused_job(self):
        first, second = self.add("first"), self.add("second")
        self.run_cli("pause", second.short_id)
        self.assertEqual(self.run_cli("move", second.short_id, "up")[0], 0)
        self.assertEqual([job.label for job in self.store.waiting()], ["second", "first"])
        code, _, complaint = self.run_cli("move", second.short_id, "up")
        self.assertEqual(code, 1)
        self.assertIn("already at that end", complaint)
        self.assertEqual(self.run_cli("cancel", second.short_id)[0], 0)
        self.assertEqual(self.store.get(second.id).state, "cancelled")

    def test_list_show_and_status_show_the_pause_and_the_condition(self):
        job = self.add("mine", idle_seconds=1200)
        other = self.add("other", idle_seconds=60)
        self.run_cli("pause", job.short_id)

        for argv in (("list",), ("status",)):
            printed = self.run_cli(*argv)[1]
            line = next(line for line in printed.splitlines() if job.short_id in line)
            for expected in ("paused", "idle 20m", "mine", PAUSED_REASON):
                self.assertIn(expected, line, msg=argv)
            line = next(line for line in printed.splitlines() if other.short_id in line)
            self.assertIn("queued", line, msg=argv)
            self.assertIn("idle 1m", line, msg=argv)

        self.assertIn("queued:      2 (1 paused)", self.run_cli("status")[1])

        shown = self.run_cli("show", job.short_id)[1]
        self.assertRegex(shown, r"state:\s+paused")
        self.assertRegex(shown, rf"reason:\s+{PAUSED_REASON}")
        self.assertRegex(shown, r"when:\s+idle 20m")

    def test_status_says_nothing_of_pausing_when_nothing_is_paused(self):
        self.add()
        self.assertRegex(self.run_cli("status")[1], r"queued:\s+1; 1 without an estimate\n")

    def test_a_wait_keeps_blocking_through_a_reschedule_and_a_pause(self):
        job = self.add()
        codes = []
        with mock.patch("gpuq.cli.WAIT_POLL_SECONDS", 0.01), mock.patch("sys.stdout", io.StringIO()):
            waiter = threading.Thread(target=lambda: codes.append(
                cli.cmd_wait(argparse.Namespace(id=job.short_id), self.store)))
            waiter.start()
            for argv in (("reschedule", job.short_id, "--when", "at:13:00"), ("pause", job.short_id),
                         ("reschedule", job.short_id, "--when", "free"), ("resume", job.short_id)):
                self.assertEqual(self.run_cli(*argv)[0], 0, msg=argv)
                waiter.join(0.05)
                self.assertTrue(waiter.is_alive(), msg=argv)
            self.store.claim(job.id)
            self.store.finish(job.id, "failed", exit_code=7)
            waiter.join(5)
        self.assertEqual(codes, [7])


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name)
        environment = mock.patch.dict(os.environ, {"GPUQ_HOME": str(self.home)})
        environment.start()
        self.addCleanup(environment.stop)

    run_cli = PauseAndRescheduleTests.run_cli

    def test_pair_gives_a_code_that_pairs_a_device(self):
        code, out, _ = self.run_cli("pair")
        self.assertEqual(code, 0)
        given = re.search(r"Pairing code: (\d{3} \d{3})\n", out).group(1)
        self.assertIn("cannot reach the page yet", out)
        device, _ = Devices(self.home).pair(given, "Pixel")
        (self.home / "ui_hosts").write_text("pc.tailnet.ts.net:8443\n", encoding="utf-8")
        self.assertIn("reach the page at: pc.tailnet.ts.net:8443", self.run_cli("pair")[1])

        code, out, _ = self.run_cli("devices")
        self.assertEqual(code, 0)
        self.assertRegex(out, rf"^{device.id}  Pixel\s+added \d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d, last seen ")
        self.assertEqual(self.run_cli("devices", "--revoke", device.id)[0], 0)
        self.assertEqual(self.run_cli("devices")[1], "No device is paired. Run gpuq pair for a code.\n")
        code, _, err = self.run_cli("devices", "--revoke", device.id)
        self.assertEqual(code, 1)
        self.assertIn("no paired device", err)


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        home = Path(self.folder.name)
        environment = mock.patch.dict(os.environ, {
            "GPUQ_HOME": str(home), "GPUQ_ARBITER": "none"})
        environment.start()
        self.addCleanup(environment.stop)
        self.store = Store(home)

    def tearDown(self):
        self.folder.cleanup()

    run_cli = PauseAndRescheduleTests.run_cli

    def add(self, *argv):
        return self.run_cli("add", "--cwd", self.folder.name, *argv)

    def test_add_prints_the_id_alone_and_says_where_the_job_went(self):
        self.assertEqual(self.run_cli("order", "shortest")[0], 0)
        code, printed, said = self.add("--label", "long", "--estimate", "1h", "--", "python", "-c", "pass")
        self.assertEqual(code, 0)
        long = self.store.get(printed.strip())
        self.assertEqual((long.estimate_seconds, long.estimate_runs), (3600, None))
        self.assertIn("1 of 1 in the queue, estimate 1h (given)", said)

        code, printed, said = self.add("--label", "short", "--estimate", "5", "--", "python", "-c", "pass")
        self.assertEqual(code, 0)
        self.assertEqual(self.store.get(printed.strip()).estimate_seconds, 300)
        self.assertIn("1 of 2 in the queue, estimate 5m (given)", said)
        self.assertEqual([job.label for job in self.store.waiting()], ["short", "long"])

        code, printed, said = self.add("--label", "unknown", "--", "python", "-c", "pass")
        self.assertIn("3 of 3 in the queue; no estimate, so it waits behind jobs that have one", said)
        self.assertIn("--estimate", said)
        # The long job waits for the short one.
        self.assertRegex(self.run_cli("list")[1].splitlines()[2], r"long .*~1h  earliest (\d{4}-\d\d-\d\d )?\d\d:\d\d$")

    def test_by_default_a_job_goes_to_the_back_and_order_switches_it(self):
        code, said, _ = self.run_cli("order")
        self.assertIn("first added, first run (added)", said)
        self.add("--label", "long", "--estimate", "1h", "--", "python", "-c", "pass")
        code, printed, said = self.add("--label", "short", "--estimate", "5", "--", "python", "-c", "pass")
        self.assertIn("2 of 2 in the queue", said)
        self.assertEqual([job.label for job in self.store.waiting()], ["long", "short"])
        code, said, _ = self.run_cli("order", "shortest")
        self.assertEqual(code, 0)
        self.assertIn("The 2 waiting jobs now stand in that order", said)
        self.assertEqual([job.label for job in self.store.waiting()], ["short", "long"])
        self.assertIn('"order": "shortest"', (Path(self.folder.name) / "config.json").read_text())
        self.assertIn("order:       shortest estimate first", self.run_cli("status")[1])
        self.run_cli("order", "added")
        self.assertEqual([job.label for job in self.store.waiting()], ["long", "short"])

    def test_order_keeps_the_config_s_other_settings_and_refuses_a_broken_one(self):
        config = Path(self.folder.name) / "config.json"
        config.write_text('{"free_below_mib": 8192}', encoding="utf-8")
        self.run_cli("order", "shortest")
        self.assertEqual(json.loads(config.read_text()), {"free_below_mib": 8192, "order": "shortest"})
        config.write_text("not json", encoding="utf-8")
        code, _, said = self.run_cli("order", "added")
        self.assertEqual(code, 1)
        self.assertIn("is not JSON", said)
        self.assertEqual(config.read_text(), "not json")

    def test_add_takes_an_estimate_from_past_runs_with_the_same_label(self):
        for minutes in (4, 6, 5):
            job = self.store.add(label="render", command=["python", "-c", "pass"], cwd=self.folder.name)
            self.store.claim(job.id)
            self.store.finish(job.id, SUCCEEDED, exit_code=0)
            ended = self.store.get(job.id).ended_at
            with self.store._connect() as db:
                db.execute("update jobs set started_at = ? where id = ?",
                           ((ended - timedelta(minutes=minutes)).isoformat(), job.id))
        code, printed, said = self.add("--label", "render", "--", "python", "-c", "pass")
        self.assertEqual(code, 0)
        job = self.store.get(printed.strip())
        self.assertEqual((job.estimate_seconds, job.estimate_runs), (300, 3))
        self.assertIn("estimate 5m (median of 3 past runs)", said)

    def test_a_bad_estimate_queues_nothing(self):
        code, _, said = self.add("--estimate", "soon", "--", "python", "-c", "pass")
        self.assertEqual(code, 1)
        self.assertIn("--estimate", said)
        self.assertEqual(self.store.waiting(), [])

    def test_estimate_places_a_waiting_job_again(self):
        long = self.store.add(label="long", command=["python"], cwd=".", estimate_seconds=3600)
        self.store.add(label="medium", command=["python"], cwd=".", estimate_seconds=1200)
        code, printed, _ = self.run_cli("estimate", long.short_id, "10m")
        self.assertEqual(code, 0)
        self.assertIn(f"{long.short_id} is now 1 of 2 in the queue, estimate 10m (given)", printed)
        self.assertEqual([job.label for job in self.store.waiting()], ["long", "medium"])

    def test_estimate_on_a_running_job_says_how_long_is_left(self):
        job = self.store.add(label="running", command=["python"], cwd=".")
        self.store.claim(job.id)
        code, printed, _ = self.run_cli("estimate", job.short_id, "1h")
        self.assertEqual(code, 0)
        self.assertIn("estimate 1h, ~59m left", printed)
        self.assertIn("~59m left", self.run_cli("list")[1])
        self.assertIn("left:", self.run_cli("show", job.short_id)[1])

    def test_estimate_refuses_a_job_that_ended_or_a_bad_duration(self):
        job = self.store.add(label="done", command=["python"], cwd=".")
        self.store.finish(job.id, SUCCEEDED, exit_code=0)
        code, _, said = self.run_cli("estimate", job.short_id, "10m")
        self.assertEqual(code, 1)
        self.assertIn("is succeeded; only a job that has not ended", said)
        waiting = self.store.add(label="waiting", command=["python"], cwd=".")
        self.assertEqual(self.run_cli("estimate", waiting.short_id, "a while")[0], 1)
        self.assertIsNone(self.store.get(waiting.id).estimate_seconds)

    def test_a_running_job_does_not_count_as_queued_work(self):
        running = self.store.add(label="running", command=["python"], cwd=".")
        self.store.claim(running.id)
        self.assertRegex(self.run_cli("status")[1], r"queued:\s+0\n")
        self.store.add(label="next", command=["python"], cwd=".", estimate_seconds=600)
        self.assertIn("queued:      1; ~10m of estimated work\n", self.run_cli("status")[1])

    def test_list_show_and_status_give_the_timing(self):
        first = self.store.add(label="first", command=["python"], cwd=".", estimate_seconds=1800)
        second = self.store.add(label="second", command=["python"], cwd=".", estimate_seconds=3600)
        self.store.add(label="third", command=["python"], cwd=".")
        header, *listed = self.run_cli("list")[1].splitlines()
        self.assertTrue(header.startswith("ID "), header)
        self.assertIn("~30m", listed[0])
        self.assertNotIn("earliest", listed[0])
        self.assertIn("~1h", listed[1])
        # A start that falls on another day, as it does when run late in the evening, carries the date.
        self.assertRegex(listed[1], r"earliest (\d{4}-\d\d-\d\d )?\d\d:\d\d")
        self.assertRegex(listed[2], r"  -  .*earliest")
        shown = self.run_cli("show", second.short_id)[1]
        self.assertIn("estimate:   1h (given)", shown)
        self.assertRegex(shown, r"start: +earliest")
        self.assertIn("start:      once its conditions hold", self.run_cli("show", first.short_id)[1])
        self.assertIn("queued:      3; ~1h30m of estimated work, 1 without an estimate", self.run_cli("status")[1])


class ListAndAddTests(QueueCase):
    def test_list_all_reads_in_the_order_things_happen(self):
        waiting = self.add("waiting")
        self.finished()
        running = self.running()
        lines = self.run_cli("list", "--all")[1].splitlines()[1:]
        self.assertRegex(lines[0], r"finished .*exit 0; ended \d{4}-\d\d-\d\d \d\d:\d\d after 0s$")
        self.assertTrue(lines[1].startswith(running.short_id))
        self.assertTrue(lines[2].startswith(waiting.short_id))

    def test_list_and_wait_say_when_no_daemon_is_running(self):
        self.running()
        _, listed, said = self.run_cli("list")
        self.assertIn("no daemon is watching it", listed)
        self.assertIn("no daemon is running", said)

    def test_an_option_after_the_command_is_refused_unless_the_command_is_marked(self):
        code, _, said = self.run_cli("add", sys.executable, "train.py", "--estimate", "5m")
        self.assertEqual(code, 1)
        self.assertIn("--estimate comes after the command", said)
        self.assertEqual(self.store.jobs(), [])
        self.assertEqual(self.run_cli("add", "--", sys.executable, "train.py", "--estimate", "5m")[0], 0)
        self.assertEqual(self.store.jobs()[0].command[1:], ["train.py", "--estimate", "5m"])

    def test_a_mistyped_option_names_the_right_one(self):
        code, _, said = self.run_cli("add", "--lable", "x", "--", sys.executable)
        self.assertEqual(code, 2)
        self.assertIn("did you mean --label?", said)
        self.assertIn("usage: gpuq add", said)

    def test_no_command_at_all_prints_the_help(self):
        code, printed, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("queue a job", printed)

    def test_a_job_keeps_the_environment_it_was_added_in(self):
        with mock.patch.dict(os.environ, {"VIRTUAL_ENV": "C:\\work\\.venv", "SECRET_KEY": "hush"}):
            printed = self.run_cli("add", "--", sys.executable, "-c", "pass")[1]
        job = self.store.get(printed.strip())
        self.assertEqual(job.environment["VIRTUAL_ENV"], "C:\\work\\.venv")
        self.assertIn("PATH", job.environment)
        self.assertNotIn("SECRET_KEY", job.environment)
        self.assertIn("python env: C:\\work\\.venv", self.run_cli("show", job.short_id)[1])


    def test_env_passes_a_variable_and_shows_only_its_name(self):
        with mock.patch.dict(os.environ, {"API_KEY": "hush"}):
            code, printed, said = self.run_cli(
                "add", "--env", "api_key", "--env", "MODE=a=b", "--", sys.executable, "-c", "pass")
        self.assertEqual(code, 0)
        job = self.store.get(printed.strip())
        self.assertEqual((job.environment["API_KEY"], job.environment["MODE"]), ("hush", "a=b"))
        self.assertIn("PATH", job.environment)
        shown = self.run_cli("show", job.short_id)[1]
        self.assertIn("API_KEY, MODE", shown)
        for text in (said, shown, self.run_cli("list")[1], json.dumps(job_json(job))):
            self.assertNotIn("hush", text)

    def test_env_refuses_a_variable_the_shell_does_not_have(self):
        code, _, said = self.run_cli("add", "--env", "NOT_SET_ANYWHERE", "--", sys.executable)
        self.assertEqual(code, 1)
        self.assertIn("NOT_SET_ANYWHERE: it is not set in this shell", said)
        self.assertEqual(self.store.jobs(), [])


class GpuRunTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.environment = {**os.environ, "GPUQ_HOME": str(self.home), "GPUQ_ARBITER": "none"}
        self.environment.pop(RESERVATION_ENV, None)

    def start(self, **environment):
        return subprocess.Popen([sys.executable, "-m", "gpuq.gpu_run", "--", sys.executable, "-c", "print('mine')"],
                                cwd=Path(cli.__file__).parents[1], env={**self.environment, **environment},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_stdout_is_the_commands_alone(self):
        out, err = self.start().communicate(timeout=30)
        self.assertEqual(out.strip(), "mine")
        self.assertIn("The GPU is free", err)

    def test_it_waits_for_a_running_job_and_says_so(self):
        lock = FileLock(self.home / CARD_LOCK_FILENAME)
        self.assertTrue(lock.acquire())
        self.addCleanup(lock.release)
        waiting = self.start()
        # Read as it comes: it must not sit in a buffer until the end.
        self.assertIn("waiting for the running gpuq job", waiting.stderr.readline())
        self.assertIsNone(waiting.poll())
        lock.release()
        out, _ = waiting.communicate(timeout=30)
        self.assertEqual((out.strip(), waiting.returncode), ("mine", 0))

    def test_inside_a_job_it_does_not_wait_for_that_job(self):
        lock = FileLock(self.home / CARD_LOCK_FILENAME)
        self.assertTrue(lock.acquire())
        self.addCleanup(lock.release)
        out, _ = self.start(**{RESERVATION_ENV: "the job's"}).communicate(timeout=30)
        self.assertEqual(out.strip(), "mine")


class StopHiddenDaemonTests(unittest.TestCase):
    """taskkill is played by hand here, and the daemon's pid is made up: no real process is touched."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name)
        self.lock = self.home / "daemon.lock"
        self.lock.write_text("", encoding="utf-8")
        (self.home / "daemon.json").write_text("{}", encoding="utf-8")
        companion = self.home / "companion"
        self.reservation = companion / "reservations" / "res-1.json"
        self.reservation.parent.mkdir(parents=True)
        self.reservation.write_text("{}", encoding="utf-8")
        (self.home / "config.json").write_text('{"arbiter": "image-studio"}', encoding="utf-8")
        for patcher in (
            mock.patch.dict(os.environ, {"GPUQ_HOME": str(self.home), "IMAGE_STUDIO_GPU_DIR": str(companion)}),
            mock.patch("gpuq.cli.read_status", return_value={"pid": 999_999, "reservationId": "res-1"}),
            mock.patch("gpuq.cli.process_image", return_value="pythonw.exe"),
            mock.patch("gpuq.cli.pid_alive", return_value=False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        taskkill = mock.patch("gpuq.cli.subprocess.run")
        self.taskkill = taskkill.start()
        self.addCleanup(taskkill.stop)
        sleep = mock.patch("gpuq.cli.time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def stop_daemon(self) -> str:
        printed = io.StringIO()
        with mock.patch("sys.stdout", printed):
            cli._stop_hidden_daemon()
        return printed.getvalue()

    def test_removes_what_the_daemon_left_and_gives_back_its_reservation(self):
        printed = self.stop_daemon()
        self.assertEqual(self.taskkill.call_args.args[0], ["taskkill", "/F", "/PID", "999999"])
        self.assertFalse(self.lock.exists())
        self.assertFalse((self.home / "daemon.json").exists())
        self.assertFalse(self.reservation.exists())
        self.assertIn("Stopped", printed)
        self.assertIn("Gave its GPU reservation back", printed)

    @unittest.skipUnless(sys.platform == "win32", "only Windows refuses to delete an open file")
    def test_waits_for_a_killed_daemon_to_let_go_of_its_lock_file(self):
        held = open(self.lock, "a+")
        self.addCleanup(held.close)
        self.sleep.side_effect = lambda _: held.close()
        printed = self.stop_daemon()
        self.assertFalse(self.lock.exists())
        self.assertIn("Stopped", printed)

    @unittest.skipUnless(sys.platform == "win32", "only Windows refuses to delete an open file")
    def test_a_lock_file_that_stays_held_does_not_stop_the_rest(self):
        with open(self.lock, "a+"):
            printed = self.stop_daemon()
            self.assertTrue(self.lock.exists())
        self.assertIn("Stopped", printed)
        self.assertFalse(self.reservation.exists())
        self.assertIn("Gave its GPU reservation back", printed)

    @unittest.skipUnless(sys.platform == "win32", "only Windows refuses to delete an open file")
    def test_a_reservation_that_stays_held_is_left_to_expire(self):
        with open(self.reservation, "a+"):
            printed = self.stop_daemon()
        self.assertIn("Stopped", printed)
        self.assertIn("expires within a minute", printed)
        self.assertNotIn("Gave its GPU reservation back", printed)



class InstallTests(unittest.TestCase):
    def install(self, statuses):
        """`gpuq install`, with Task Scheduler left out and these answers to whether a daemon runs."""
        answers = iter(statuses)
        done = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(cli.subprocess, "run", return_value=done), \
                mock.patch.object(cli, "read_status", lambda: next(answers, statuses[-1])), \
                mock.patch.object(cli, "START_WAIT_SECONDS", 1), \
                mock.patch("sys.stdout", io.StringIO()) as out, mock.patch("sys.stderr", io.StringIO()) as err:
            return cli.cmd_install(argparse.Namespace(), None), out.getvalue(), err.getvalue()

    def test_it_says_started_only_once_the_daemon_is_up(self):
        code, out, err = self.install([None, None, None, {"pid": 1}])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Started the daemon", out)

    def test_an_install_in_another_apps_private_folder_is_pointed_out(self):
        local = r"C:\Users\Ann\AppData\Local"
        venv = r"pipx\pipx\venvs\gpuq-cli"
        private = rf"{local}\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\{venv}"
        self.assertEqual(cli.private_app_of(private), "Claude")
        self.assertIsNone(cli.private_app_of(rf"{local}\{venv}"))
        self.assertIsNone(cli.private_app_of(
            rf"{local}\Packages\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0\LocalCache\Local\{venv}"))
        for prefix, warned in ((private, True), (sys.prefix, False)):
            with mock.patch.object(cli.sys, "prefix", prefix):
                code, out, err = self.install([{"pid": 1}])
            self.assertEqual((code, "PowerShell" in err), (0, warned))

    def test_a_daemon_that_does_not_start_is_reported(self):
        code, out, err = self.install([None])
        self.assertEqual(code, 1)
        self.assertNotIn("Started the daemon", out)
        self.assertIn("daemon.log", err)


class VersionTests(unittest.TestCase):
    def test_both_commands_print_the_packages_version(self):
        from gpuq import __version__, gpu_run
        for main, name in ((cli.main, "gpuq"), (gpu_run.main, "gpu_run")):
            printed = io.StringIO()
            with mock.patch("sys.stdout", printed), self.assertRaises(SystemExit) as exited:
                main(["--version"])
            self.assertEqual(exited.exception.code, 0)
            self.assertEqual(printed.getvalue().strip(), f"{name} {__version__}")


if __name__ == "__main__":
    unittest.main()
