import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gpuq.daemon import STATUS_FILENAME, read_status, write_status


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


if __name__ == "__main__":
    unittest.main()
