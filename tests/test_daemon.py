import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gpuq.daemon import STATUS_FILENAME, read_status, write_status
from gpuq.store import RUNNING, Store


class WriteStatusTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.home = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_writes_the_heartbeat(self):
        self.assertTrue(write_status(self.home, {"pid": 1, "beatAt": 2}))
        self.assertEqual(json.loads((self.home / STATUS_FILENAME).read_text()), {"pid": 1, "beatAt": 2})

    def test_a_daemon_that_was_killed_does_not_count_as_running(self):
        write_status(self.home, {"pid": os.getpid(), "beatAt": time.time()})
        self.assertIsNotNone(read_status(self.home))
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait(timeout=30)
        write_status(self.home, {"pid": gone.pid, "beatAt": time.time()})
        self.assertIsNone(read_status(self.home))

    def test_skips_a_beat_a_reader_blocks_instead_of_raising(self):
        with mock.patch("gpuq.daemon.write_atomic", side_effect=PermissionError("in use")):
            with self.assertLogs("gpuq", level="WARNING"):
                self.assertFalse(write_status(self.home, {"pid": 1}))


# A daemon beside the real one: any free port for its page, and quick looks.
DAEMON = ("import gpuq.ui, gpuq.daemon; gpuq.ui.UI_PORT = 0; gpuq.daemon.TICK_SECONDS = 0.1;"
          " gpuq.daemon.serve()")
# Runs until the file `end` appears, and says when it ran.
JOB = ("import os, sys, time; name = sys.argv[1]; open(name + '.began', 'w').close();\n"
       "while not os.path.exists(name + '.end'): time.sleep(0.05)\n"
       "print('last words'); sys.exit(int(sys.argv[2]))")


@unittest.skipUnless(sys.platform == "win32", "only Windows is supported")
class RestartTests(unittest.TestCase):
    """Real daemons and real jobs, in a home of their own."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home / "config.json").write_text('{"tray": false}', encoding="utf-8")
        self.store = Store(self.home)
        self.addCleanup(self.end_everything)

    def end_everything(self):
        for name in ("first", "child", "other"):
            (self.home / f"{name}.end").touch()
        try:
            self.until(lambda: not self.store.running())
        finally:
            self.kill_daemon()

    def kill_daemon(self):
        """The daemon itself: in a venv, what was started is a launcher that ends with it."""
        self.until(lambda: read_status(self.home) is not None)
        os.kill(read_status(self.home)["pid"], signal.SIGTERM)
        self.daemon.wait(timeout=30)

    def start_daemon(self):
        self.daemon = subprocess.Popen(
            [sys.executable, "-c", DAEMON], cwd=Path(__file__).parents[1], stderr=subprocess.DEVNULL,
            env={**os.environ, "GPUQ_HOME": str(self.home), "GPUQ_ARBITER": "none"})

    def add(self, name, code=0, **fields):
        return self.store.add(label=name, command=[sys.executable, "-c", JOB, name, str(code)],
                              cwd=str(self.home), **fields)

    def until(self, condition):
        deadline = time.time() + 30
        while not condition() and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(condition())

    def restart_during(self, first):
        self.start_daemon()
        self.until((self.home / "first.began").exists)
        self.until(lambda: self.store.get(first.id).pid is not None)
        self.kill_daemon()
        self.assertIsNone(read_status(self.home))
        self.start_daemon()
        self.until(lambda: read_status(self.home) is not None)

    def test_a_running_job_keeps_the_card_when_the_daemon_restarts(self):
        first = self.add("first")
        other, child = self.add("other"), self.add("child", after=first.id)
        self.restart_during(first)
        time.sleep(1)
        self.assertEqual(self.store.state_of(first.id), RUNNING)
        self.assertFalse((self.home / "other.began").exists())

        for name in ("first", "other", "child"):
            (self.home / f"{name}.end").touch()
        self.until(lambda: self.store.get(child.id).finished)
        self.assertEqual([self.store.state_of(job.id) for job in (first, other, child)], ["succeeded"] * 3)
        self.assertGreaterEqual(self.store.get(other.id).started_at, self.store.get(first.id).ended_at)
        log = first.log_path.read_text(encoding="utf-8")
        self.assertIn("last words", log)
        self.assertIn("exited with 0", log)

    def test_its_failure_is_seen_too(self):
        first = self.add("first", code=7)
        self.restart_during(first)
        (self.home / "first.end").touch()
        self.until(lambda: self.store.get(first.id).finished)
        job = self.store.get(first.id)
        self.assertEqual((job.state, job.exit_code), ("failed", 7))


if __name__ == "__main__":
    unittest.main()
