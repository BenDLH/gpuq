import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest import mock

from gpuq.devices import CODE_SECONDS, CODE_TRIES, Devices, clean_name
from gpuq.store import Store, utc_now


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name)
        self.devices = Devices(self.home)

    def test_a_code_pairs_one_device_once(self):
        code = self.devices.new_code()
        self.assertRegex(code.code, r"^\d{6}$")
        self.assertRegex(code.spaced, r"^\d{3} \d{3}$")
        device, key = self.devices.pair(code.spaced, "  My   phone ")
        self.assertEqual(device.name, "My phone")
        self.assertEqual(self.devices.device_for(key).id, device.id)
        self.assertEqual([listed.id for listed in self.devices.list()], [device.id])
        # Spent.
        self.assertIsNone(self.devices.pair(code.code, "again"))

    def test_only_a_hash_of_the_key_is_kept(self):
        _, key = self.devices.pair(self.devices.new_code().code, "phone")
        with closing(sqlite3.connect(self.home / "gpuq.db")) as db:
            stored = db.execute("select key_hash from devices").fetchone()[0]
        self.assertNotIn(key, stored)
        self.assertNotEqual(stored, key)

    def test_a_code_expires(self):
        code = self.devices.new_code()
        later = utc_now() + timedelta(seconds=CODE_SECONDS + 1)
        with mock.patch("gpuq.devices.utc_now", return_value=later):
            self.assertIsNone(self.devices.pair(code.code, "phone"))
        self.assertEqual(self.devices.list(), [])

    def test_a_few_wrong_tries_end_the_code(self):
        code = self.devices.new_code()
        wrong = f"{(int(code.code) + 1) % 10 ** 6:06d}"
        for _ in range(CODE_TRIES - 1):
            self.assertIsNone(self.devices.pair(wrong, "guess"))
        # Still good after fewer tries than the limit.
        self.assertIsNotNone(self.devices.pair(code.code, "phone"))
        code = self.devices.new_code()
        for _ in range(CODE_TRIES):
            self.assertIsNone(self.devices.pair(wrong, "guess"))
        self.assertIsNone(self.devices.pair(code.code, "phone"))

    def test_a_new_code_replaces_the_last(self):
        first = self.devices.new_code()
        second = self.devices.new_code()
        if first.code != second.code:
            self.assertIsNone(self.devices.pair(first.code, "phone"))
        self.assertIsNotNone(self.devices.pair(second.code, "phone"))

    def test_no_code_pairs_nothing(self):
        self.assertIsNone(self.devices.pair("123456", "phone"))
        self.assertIsNone(self.devices.pair("", "phone"))

    def test_revoking_a_device_ends_its_key_and_leaves_the_others(self):
        phone, phone_key = self.devices.pair(self.devices.new_code().code, "phone")
        laptop, laptop_key = self.devices.pair(self.devices.new_code().code, "laptop")
        self.assertTrue(self.devices.revoke(phone.id))
        self.assertFalse(self.devices.revoke(phone.id))
        self.assertIsNone(self.devices.device_for(phone_key))
        self.assertEqual(self.devices.device_for(laptop_key).id, laptop.id)
        self.assertIsNone(self.devices.device_for(""))
        self.assertIsNone(self.devices.device_for("guess"))

    def test_seen_is_updated_now_and_then_not_on_every_request(self):
        device, key = self.devices.pair(self.devices.new_code().code, "phone")
        soon = utc_now() + timedelta(seconds=10)
        with mock.patch("gpuq.devices.utc_now", return_value=soon):
            self.devices.device_for(key)
        self.assertEqual(self.devices.list()[0].seen_at, device.seen_at)
        later = utc_now() + timedelta(minutes=5)
        with mock.patch("gpuq.devices.utc_now", return_value=later):
            self.devices.device_for(key)
        self.assertEqual(self.devices.list()[0].seen_at, later)

    def test_lives_beside_the_jobs_and_leaves_them_be(self):
        store = Store(self.home)
        job = store.add(label="job", command=["python"], cwd=".")
        self.devices.pair(self.devices.new_code().code, "phone")
        self.assertEqual(Store(self.home).get(job.id).label, "job")

    def test_names_are_tidied_and_kept_short(self):
        self.assertEqual(clean_name(""), "Device")
        self.assertEqual(clean_name("a\n b"), "a b")
        self.assertEqual(len(clean_name("x" * 100)), 40)


if __name__ == "__main__":
    unittest.main()
