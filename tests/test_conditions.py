import unittest
from datetime import datetime, timedelta, timezone

from gpuq.conditions import OthersIdle, parse_duration, parse_time, parse_when, readiness

NOW = datetime(2026, 10, 25, 10, 0, tzinfo=timezone.utc)


def ready(**overrides):
    arguments = {
        "idle_seconds": None,
        "not_before": None,
        "after": None,
        "skip_platform_wait": False,
        "dependency_state": None,
        "others_idle_since": NOW - timedelta(hours=1),
        "ahead": None,
        "now": NOW,
    }
    return readiness(**{**arguments, **overrides})


class ParseTests(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(parse_duration("20m"), 1200)
        self.assertEqual(parse_duration("1h30m"), 5400)
        self.assertEqual(parse_duration("90s"), 90)
        self.assertEqual(parse_duration("15"), 900)
        for bad in ("", "m", "20x", "1h 30m", "0m"):
            with self.assertRaises(ValueError, msg=bad):
                parse_duration(bad)

    def test_a_clock_time_is_its_next_occurrence(self):
        now = datetime(2026, 10, 25, 10, 0).astimezone()
        later = parse_time("23:30", now)
        self.assertEqual((later.date(), later.hour, later.minute), (now.date(), 23, 30))
        earlier = parse_time("02:00", now)
        self.assertEqual(earlier.date(), now.date() + timedelta(days=1))
        self.assertEqual(earlier.hour, 2)

    def test_a_full_time_is_local(self):
        moment = parse_time("2026-10-26T02:00", NOW)
        self.assertIsNotNone(moment.tzinfo)
        self.assertEqual(moment.astimezone().replace(tzinfo=None), datetime(2026, 10, 26, 2, 0))

    def test_when(self):
        self.assertEqual(parse_when([], NOW), (None, None))
        self.assertEqual(parse_when(["free"], NOW), (None, None))
        idle, not_before = parse_when(["idle:20m", "at:2026-10-26T02:00"], NOW)
        self.assertEqual(idle, 1200)
        self.assertIsNotNone(not_before)
        for bad in (["idle"], ["soon"], ["idle:1m", "idle:2m"], ["at:25:00"]):
            with self.assertRaises(ValueError, msg=bad):
                parse_when(bad, NOW)


class OthersIdleTests(unittest.TestCase):
    def test_counts_from_the_first_quiet_reading(self):
        idle = OthersIdle()
        idle.observe(True, NOW)
        self.assertIsNone(idle.since)
        idle.observe(False, NOW)
        idle.observe(False, NOW + timedelta(minutes=5))
        self.assertEqual(idle.since, NOW)
        idle.observe(True, NOW + timedelta(minutes=6))
        self.assertIsNone(idle.since)


class ReadinessTests(unittest.TestCase):
    def test_a_free_job_is_ready(self):
        self.assertTrue(ready().ready)

    def test_platform_first(self):
        verdict = ready(ahead="3 platform jobs queued first")
        self.assertFalse(verdict.ready)
        self.assertEqual(verdict.reason, "waiting: 3 platform jobs queued first")
        self.assertTrue(ready(ahead="3 platform jobs queued first", skip_platform_wait=True).ready)

    def test_idle(self):
        verdict = ready(idle_seconds=1200, others_idle_since=NOW - timedelta(minutes=6))
        self.assertFalse(verdict.ready)
        self.assertIn("idle 6m of 20m", verdict.reason)
        self.assertFalse(ready(idle_seconds=1200, others_idle_since=None).ready)
        self.assertTrue(ready(idle_seconds=1200, others_idle_since=NOW - timedelta(minutes=20)).ready)

    def test_not_before(self):
        self.assertFalse(ready(not_before=NOW + timedelta(minutes=1)).ready)
        self.assertTrue(ready(not_before=NOW).ready)

    def test_after(self):
        self.assertFalse(ready(after="abc", dependency_state="running").ready)
        self.assertTrue(ready(after="abc", dependency_state="succeeded").ready)
        for state_name in ("failed", "cancelled", "interrupted", None):
            verdict = ready(after="abc", dependency_state=state_name)
            self.assertTrue(verdict.blocked, state_name)

    def test_after_a_paused_job_keeps_waiting_and_says_why(self):
        verdict = ready(after="abc", dependency_state="paused")
        self.assertFalse(verdict.ready)
        self.assertFalse(verdict.blocked)
        self.assertIn("job abc, which is paused", verdict.reason)


if __name__ == "__main__":
    unittest.main()
