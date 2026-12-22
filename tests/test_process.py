import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

from gpuq.daemon import pid_alive
from gpuq.process import JOB_ENV, find_survivor, kill_job, labelled_for_job, resolve_executable, spawn
from gpuq.store import utc_now


class SpawnTests(unittest.TestCase):
    def test_a_python_job_can_print_what_the_console_code_page_cannot_encode(self):
        environment = {name: value for name, value in os.environ.items()
                       if name not in ("PYTHONIOENCODING", "PYTHONUTF8")}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, environment, clear=True):
            log_path = Path(folder) / "job.log"
            with open(log_path, "ab") as log:
                process = spawn([sys.executable, "-c", "print('loss \\u2713 \\u65e5\\u672c')"],
                                reservation_id="res-1", cwd=folder, log=log, hidden=True)
                self.assertEqual(process.wait(timeout=30), 0)
            self.assertIn("loss ✓ 日本".encode("utf-8"), log_path.read_bytes())


    def test_a_job_runs_in_the_environment_it_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            tools = Path(folder) / "tools"
            tools.mkdir()
            (tools / "which-one.cmd").write_text("@echo mine %VIRTUAL_ENV%\n", encoding="ascii")
            log_path = Path(folder) / "job.log"
            with open(log_path, "ab") as log, mock.patch.dict(os.environ, {"CONDA_PREFIX": "the daemon's"}):
                process = spawn(["which-one"], reservation_id="res-1", cwd=folder, log=log, hidden=True,
                                environment={"PATH": str(tools), "VIRTUAL_ENV": "my-venv"})
                self.assertEqual(process.wait(timeout=30), 0)
            self.assertIn(b"mine my-venv", log_path.read_bytes())

    def test_a_script_in_the_jobs_own_folder_is_found_by_its_name(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "run-it.cmd"
            script.write_text("@exit /b 0\n", encoding="ascii")
            self.assertEqual(Path(resolve_executable("run-it.cmd", folder)), script)
            self.assertIsNone(resolve_executable("run-it.cmd"))

    def test_a_job_knows_its_own_id(self):
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / "job.log"
            with open(log_path, "ab") as log:
                process = spawn([sys.executable, "-c", f"import os; print(os.environ['{JOB_ENV}'])"],
                                reservation_id="res-1", job_id="abc123", cwd=folder, log=log, hidden=True)
                self.assertEqual(process.wait(timeout=30), 0)
            self.assertIn(b"abc123", log_path.read_bytes())


@unittest.skipUnless(sys.platform == "win32", "only Windows is supported")
class SurvivorTests(unittest.TestCase):
    def setUp(self):
        self.started_at = utc_now()
        self.process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read(1); sys.exit(7)"], stdin=subprocess.PIPE)
        self.addCleanup(self.process.wait)
        self.addCleanup(self.process.stdin.close)

    def test_a_process_someone_else_started_gives_its_exit_code(self):
        survivor = find_survivor(self.process.pid, self.started_at)
        self.assertIsNone(survivor.poll())
        self.process.communicate(b"\n", timeout=30)
        self.assertEqual((survivor.poll(), survivor.poll()), (7, 7))

    def test_a_pid_that_went_to_another_process_is_not_the_jobs(self):
        self.assertIsNone(find_survivor(self.process.pid, self.started_at - timedelta(hours=1)))
        self.assertIsNone(find_survivor(self.process.pid, self.started_at + timedelta(hours=1)))
        self.assertIsNone(find_survivor(999_999, self.started_at))


def completed(code=0, stdout=""):
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr="")


class KillTests(unittest.TestCase):
    def test_labels_only_a_docker_run(self):
        self.assertEqual(labelled_for_job(["docker", "run", "-it", "image"], "j1"),
                         ["docker", "run", "--label", "gpuq.job=j1", "-it", "image"])
        self.assertEqual(labelled_for_job(["python", "x.py"], "j1"), ["python", "x.py"])

    def test_kills_the_jobs_containers_then_its_tree(self):
        calls = []

        def run(command):
            calls.append(command)
            return completed(stdout="c1\nc2\n") if command[1] == "ps" else completed()

        kill_job("j1", 42, run=run, docker="docker")
        self.assertEqual(calls, [
            ["docker", "ps", "-q", "--filter", "label=gpuq.job=j1"],
            ["docker", "kill", "c1", "c2"],
            ["taskkill", "/PID", "42", "/T", "/F"],
        ])

    def test_a_process_already_gone_counts_as_stopped(self):
        kill_job("j1", 42, run=lambda command: completed(128 if command[0] == "taskkill" else 0), docker="docker")

    def test_a_docker_without_an_engine_still_kills_the_tree(self):
        calls = []

        def run(command):
            calls.append(command[0])
            return completed(1) if command[1] == "ps" else completed()

        kill_job("j1", 42, run=run, docker="docker")
        self.assertEqual(calls, ["docker", "taskkill"])

    def test_a_kill_that_fails_raises(self):
        with self.assertRaises(RuntimeError):
            kill_job("j1", 42, run=lambda command: completed(1), docker=None)

    @unittest.skipUnless(sys.platform == "win32", "taskkill")
    def test_kills_the_grandchildren_too(self):
        with tempfile.TemporaryDirectory() as folder:
            pid_file = Path(folder) / "grandchild.pid"
            grandchild = "import time; time.sleep(120)"
            child = (f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', {grandchild!r}]);"
                     f" open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(120)")
            # Not in the folder: a killed process stops counting as alive a
            # moment before Windows lets go of the folder it ran in.
            process = spawn([sys.executable, "-c", child], reservation_id="res-1", job_id="j1",
                            cwd=tempfile.gettempdir(), hidden=True)
            deadline = time.monotonic() + 30
            while not pid_file.exists() or not pid_file.read_text():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.1)
            grandchild_pid = int(pid_file.read_text())
            kill_job("j1", process.pid, docker=None)
            self.assertIsNotNone(process.wait(timeout=30))
            deadline = time.monotonic() + 10
            while pid_alive(grandchild_pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertFalse(pid_alive(grandchild_pid))


if __name__ == "__main__":
    unittest.main()
