import json
import tempfile
import time
import unittest
from unittest import mock

from pathlib import Path

from gpuq.arbiters import image_studio as reservation
from gpuq.arbiters.image_studio import Reservation


class ReservationTests(unittest.TestCase):
    def test_a_failed_heartbeat_is_retried_at_the_next_one(self):
        real_write = reservation.write_atomic
        writes = []

        def flaky_write(path, data):
            writes.append(data)
            if len(writes) == 2:
                raise PermissionError("the companion is reading it")
            real_write(path, data)

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(reservation, "HEARTBEAT_SECONDS", 0.01), \
                mock.patch.object(reservation, "write_atomic", flaky_write):
            hold = Reservation("job", Path(folder))
            hold.open()
            try:
                deadline = time.time() + 5
                while len(writes) < 4 and time.time() < deadline:
                    time.sleep(0.01)
                self.assertGreaterEqual(len(writes), 4)
                self.assertFalse(hold.lost)
                # The heartbeat holds this while it writes, and Windows refuses
                # to open a file that is just being replaced.
                with hold._lock:
                    self.assertEqual(json.loads(hold.path.read_text(encoding="utf-8"))["id"], hold.id)
            finally:
                hold.release()


if __name__ == "__main__":
    unittest.main()
