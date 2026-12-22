import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gpuq.store import Store

REPO = Path(__file__).resolve().parent.parent
THE_OTHER_GPUQ = "the other gpuq"


@unittest.skipUnless(sys.platform == "win32", "the launchers are .cmd files")
class LauncherTests(unittest.TestCase):
    """A checkout of its own with a real venv, called from a folder holding another gpuq, as a worktree does."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.checkout = root / "checkout"
        shutil.copytree(REPO / "gpuq", cls.checkout / "gpuq", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(REPO / "bin", cls.checkout / "bin")
        shutil.copy(REPO / "bootstrap.py", cls.checkout)
        subprocess.run([sys.executable, "bootstrap.py"], cwd=cls.checkout, check=True, capture_output=True)

        cls.worktree = root / "worktree"
        (cls.worktree / "gpuq").mkdir(parents=True)
        (cls.worktree / "gpuq" / "__init__.py").write_text(f'print("{THE_OTHER_GPUQ}")\n', encoding="utf-8")

        cls.home = root / "home"
        cls.env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        cls.env.update(GPUQ_HOME=str(cls.home), GPUQ_ARBITER="none")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def launch(self, launcher, *argv):
        return subprocess.run([str(self.checkout / "bin" / launcher), *argv], cwd=self.worktree, env=self.env,
                              capture_output=True, text=True)

    def test_gpuq_runs_its_own_checkout(self):
        done = self.launch("gpuq.cmd", "--help")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("usage: gpuq", done.stdout)
        self.assertNotIn(THE_OTHER_GPUQ, done.stdout)

    def test_gpu_run_runs_its_own_checkout(self):
        done = self.launch("gpu_run.cmd", "--help")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("usage: gpu_run", done.stdout)
        self.assertNotIn(THE_OTHER_GPUQ, done.stdout)

    def test_the_exit_code_comes_through(self):
        done = self.launch("gpuq.cmd", "pause", "ffffffff")
        self.assertEqual(done.returncode, 1)
        self.assertIn("no job ffffffff", done.stderr)

    def test_a_job_still_runs_in_the_folder_it_was_added_from(self):
        done = self.launch("gpuq.cmd", "add", "--label", "here", "--", sys.executable, "-c", "pass")
        self.assertEqual(done.returncode, 0, done.stderr)
        job = next(job for job in Store(self.home).queued() if job.label == "here")
        self.assertTrue(os.path.samefile(job.cwd, self.worktree))
        self.assertEqual(job.command, [sys.executable, "-c", "pass"])


if __name__ == "__main__":
    unittest.main()
