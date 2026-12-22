import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from gpuq import cli
from gpuq.arbiters import FREE, HELD, Broken, ConfigError, NoArbiter, card_now, choose
from gpuq.arbiters.image_studio import ImageStudio, busy_for_others, platform_waiting
from gpuq.arbiters.nvidia_smi import NvidiaSmi
from gpuq.daemon import _arbiter
from gpuq.scheduler import Scheduler
from gpuq.store import Store

T0 = datetime(2026, 10, 25, 10, 0, tzinfo=timezone.utc)


def state(**fields):
    base = {
        "usedBy": "generation",
        "reservationId": None,
        "idleSince": "2026-10-25T09:00:00.000Z",
        "queue": [],
        "reservations": [],
        "platformWaiting": {"image": 0, "training": 0, "caption": 0},
    }
    return {**base, **fields}


def no_arbiter_env():
    """The environment with no arbiter chosen and no companion folder, as on Linux."""
    return {name: value for name, value in os.environ.items()
            if name not in ("GPUQ_ARBITER", "IMAGE_STUDIO_GPU_DIR", "APPDATA")}


class HomeCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        environment = mock.patch.dict(os.environ, no_arbiter_env(), clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def config(self, **settings):
        (self.home / "config.json").write_text(json.dumps(settings), encoding="utf-8")


class ChooseTests(HomeCase):
    def test_nvidia_smi_without_a_config(self):
        arbiter = choose(self.home)
        self.assertEqual(arbiter.name, "nvidia-smi")
        self.assertEqual(arbiter.free_below_mib, 4096)

    def test_the_config_names_it(self):
        self.config(arbiter="none")
        self.assertEqual(choose(self.home).name, "none")

    def test_image_studio_finds_the_companion_folder(self):
        self.config(arbiter="image-studio", free_below_mib=2048)
        with mock.patch.dict(os.environ, {"APPDATA": str(self.home / "Roaming")}):
            arbiter = choose(self.home)
        self.assertEqual(arbiter.name, "image-studio")
        self.assertEqual(arbiter.folder, self.home / "Roaming" / "image-studio-companion" / "gpu")
        self.assertEqual(arbiter.memory.free_below_mib, 2048)
        with mock.patch.dict(os.environ, {"IMAGE_STUDIO_GPU_DIR": str(self.home / "elsewhere")}):
            self.assertEqual(choose(self.home).folder, self.home / "elsewhere")

    def test_image_studio_without_appdata_says_what_it_needs(self):
        self.config(arbiter="image-studio")
        with self.assertRaisesRegex(ConfigError, "IMAGE_STUDIO_GPU_DIR"):
            choose(self.home)

    def test_the_environment_and_a_given_name_win(self):
        self.config(arbiter="image-studio")
        with mock.patch.dict(os.environ, {"GPUQ_ARBITER": "none"}):
            self.assertEqual(choose(self.home).name, "none")
        self.assertEqual(choose(self.home, name="nvidia-smi").name, "nvidia-smi")

    def test_a_config_it_cannot_use(self):
        for text, message in (
            ('{"arbiter": "companion"}', "nvidia-smi, image-studio, comfyui, none"),
            ('{"arbiter": ["comfyui", "comfyui"]}', "named twice"),
            ('{"arbiter": ["none", "comfyui"]}', "none can't be combined"),
            ('{"arbiter": []}', "no arbiter named"),
            ('{"arbiter": 3}', "a name or a list"),
            ('{"comfyui": {"port": 8000}}', "takes only"),
            ('{"comfyui": {"url": "127.0.0.1:8000"}}', "must start with http"),
            ('{"arbiter": "none", "free_below": 1}', "unknown settings free_below"),
            ('{"free_below_mib": "4G"}', "whole number"),
            ('{"free_below_mib": 0}', "whole number"),
            ("arbiter = none", "not JSON"),
            ('["none"]', "JSON object"),
        ):
            (self.home / "config.json").write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, message, msg=text):
                choose(self.home)

    def test_the_daemon_starts_nothing_on_a_broken_config_and_says_why(self):
        self.config(arbiter="companion")
        with self.assertLogs("gpuq", level="ERROR"):
            arbiter = _arbiter(self.home)
        self.assertIsInstance(arbiter, Broken)
        reading = arbiter.read(hold_id=None, own_job_running=False)
        self.assertIsNone(reading.grant)
        self.assertIn("no arbiter called 'companion'", reading.wait_reason)
        self.assertEqual(reading.card.tone, "error")


class ConfigFileTests(HomeCase):
    def test_a_config_written_by_powershell_5_starts_with_a_bom(self):
        (self.home / "config.json").write_text('{"arbiter": "none"}', encoding="utf-8-sig")
        self.assertEqual(choose(self.home).name, "none")


class NvidiaSmiTests(unittest.TestCase):
    def arbiter(self, used):
        return NvidiaSmi(free_below_mib=4096, used_mib=lambda: used)

    def test_free_below_the_threshold(self):
        reading = self.arbiter(1000).read(hold_id=None, own_job_running=False)
        self.assertEqual(reading.grant, FREE)
        self.assertFalse(reading.others_busy)
        self.assertIsNone(reading.ahead)
        self.assertEqual(reading.card.text, "Free")

    def test_in_use_at_the_threshold(self):
        reading = self.arbiter(4096).read(hold_id="mine", own_job_running=False)
        self.assertIsNone(reading.grant)
        self.assertTrue(reading.others_busy)
        self.assertIn("4096 MiB used", reading.wait_reason)
        self.assertEqual(reading.card.text, "In use")

    def test_gpuqs_own_job_is_not_others(self):
        reading = self.arbiter(20000).read(hold_id="mine", own_job_running=True)
        self.assertFalse(reading.others_busy)
        self.assertTrue(reading.card.own)

    def test_no_reading_counts_as_free_and_says_so(self):
        reading = self.arbiter(None).read(hold_id=None, own_job_running=False)
        self.assertEqual(reading.grant, FREE)
        self.assertEqual(reading.card.tone, "warning")

    def test_holds_and_commands_are_plain(self):
        arbiter = self.arbiter(0)
        hold = arbiter.hold("job")
        self.assertTrue(hold.id)
        self.assertEqual(arbiter.prepare(["docker", "run", "x"], hold.id), ["docker", "run", "x"])
        self.assertFalse(arbiter.reserves)


class NoArbiterTests(unittest.TestCase):
    def test_always_free(self):
        reading = NoArbiter().read(hold_id=None, own_job_running=False)
        self.assertEqual(reading.grant, FREE)
        self.assertFalse(reading.others_busy)


class ImageStudioTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.state = state()
        self.used = 0
        self.arbiter = ImageStudio(self.folder, memory=NvidiaSmi(used_mib=lambda: self.used),
                                   read_state=lambda: self.state)

    def read(self, hold_id=None, own_job_running=False):
        return self.arbiter.read(hold_id=hold_id, own_job_running=own_job_running)

    def test_an_idle_generation_card_is_free_but_not_granted(self):
        reading = self.read("mine")
        self.assertFalse(reading.others_busy)
        self.assertIsNone(reading.grant)
        self.assertIn("generation has the GPU", reading.wait_reason)
        self.assertEqual(reading.card.text, "Image generation, idle")
        self.assertEqual(reading.card.since, datetime(2026, 10, 25, 9, 0, tzinfo=timezone.utc))
        self.assertEqual(reading.card.note, "No platform jobs waiting")

    def test_a_grant_is_held(self):
        self.state = state(usedBy="reservation", reservationId="mine", idleSince=None,
                           reservations=[{"id": "mine", "status": "granted"}])
        reading = self.read("mine", own_job_running=True)
        self.assertEqual(reading.grant, HELD)
        self.assertFalse(reading.others_busy)
        self.assertTrue(reading.card.own)
        self.assertIsNone(self.read("theirs").grant)

    def test_platform_work_goes_first(self):
        self.state = state(platformWaiting={"image": 2, "training": 0})
        reading = self.read()
        self.assertEqual(reading.ahead, "2 platform jobs queued first")
        self.assertEqual(reading.card.note, "Platform jobs waiting: 2 image")
        self.state = state(platformWaiting={"image": 1})
        self.assertEqual(self.read().ahead, "1 platform job queued first")

    def test_without_a_companion_the_card_memory_decides(self):
        self.state = None
        reading = self.read()
        self.assertEqual(reading.grant, FREE)
        self.assertEqual(reading.card.text, "Companion not running")
        self.used = 8000
        reading = self.read()
        self.assertIsNone(reading.grant)
        self.assertTrue(reading.others_busy)
        self.assertEqual(reading.wait_reason, "no companion; waiting for the card's memory to free")
        self.assertFalse(self.read(own_job_running=True).others_busy)

    def test_reads_a_fresh_state_file_and_ignores_a_stale_one(self):
        arbiter = ImageStudio(self.folder, memory=NvidiaSmi(used_mib=lambda: 0))
        written = datetime.now(timezone.utc)
        for age, expected in ((0, "Image generation, idle"), (60, "Companion not running")):
            stamp = (written - timedelta(seconds=age)).isoformat().replace("+00:00", "Z")
            (self.folder / "state.json").write_text(
                json.dumps(state(version=1, running=True, writtenAt=stamp)), encoding="utf-8")
            self.assertEqual(arbiter.read(hold_id=None, own_job_running=False).card.text, expected, age)

    def test_labels_docker_and_gives_back_a_left_reservation(self):
        self.assertEqual(self.arbiter.prepare(["docker", "run", "x"], "res-1"),
                         ["docker", "run", "--label", "image-studio.gpu-reservation=res-1", "x"])
        self.assertEqual(self.arbiter.prepare(["python", "x"], "res-1"), ["python", "x"])
        left = self.folder / "reservations" / "res-1.json"
        left.parent.mkdir()
        left.write_text("{}", encoding="utf-8")
        self.assertTrue(self.arbiter.forget("res-1"))
        self.assertFalse(left.exists())


class BusyTests(unittest.TestCase):
    def test_an_idle_generation_card_is_free(self):
        self.assertFalse(busy_for_others(state(), "mine"))

    def test_others_on_the_card(self):
        for used_by in ("training", "caption", "otherProgram"):
            self.assertTrue(busy_for_others(state(usedBy=used_by), "mine"), used_by)
        self.assertTrue(busy_for_others(state(usedBy="reservation", reservationId="theirs"), "mine"))

    def test_an_image_job_running(self):
        self.assertTrue(busy_for_others(state(idleSince=None), "mine"))

    def test_platform_jobs_waiting(self):
        self.assertTrue(busy_for_others(state(platformWaiting={"image": 2}), "mine"))
        self.assertEqual(platform_waiting(state(platformWaiting={"image": 2, "training": 1})), 3)
        self.assertEqual(platform_waiting(None), 0)

    def test_gpuqs_own_reservation_is_not_someone_else(self):
        self.assertFalse(busy_for_others(
            state(usedBy="reservation", reservationId="mine", idleSince=None), "mine"))
        self.assertFalse(busy_for_others(state(queue=[{"kind": "reservation", "id": "mine"}]), "mine"))
        self.assertTrue(busy_for_others(state(queue=[{"kind": "training"}]), "mine"))


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid
        self.code = None

    def poll(self):
        return self.code


class NvidiaSmiSchedulerTests(HomeCase):
    """The scheduler with no companion anywhere: the card's memory decides."""

    def setUp(self):
        super().setUp()
        self.store = Store(self.home)
        self.time = T0
        self.used = 500
        self.processes = []
        arbiter = NvidiaSmi(used_mib=lambda: self.used)
        self.scheduler = Scheduler(store=self.store, arbiter=arbiter, spawn=self.spawn, now=lambda: self.time)
        self.addCleanup(self.close_logs)

    def spawn(self, job, hold_id, log_file):
        process = FakeProcess(1000 + len(self.processes))
        process.log_file = log_file
        self.processes.append(process)
        return process

    def close_logs(self):
        if self.scheduler.running is not None:
            self.scheduler.running.log_file.close()

    def add(self, label="job", **fields):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=str(self.home), **fields)

    def tick(self, minutes=0):
        self.time += timedelta(minutes=minutes)
        self.scheduler.tick()

    def test_a_job_starts_at_once_on_a_free_card(self):
        job = self.add()
        self.tick()
        self.assertEqual(self.store.get(job.id).state, "running")
        self.processes[0].code = 0
        self.tick()
        self.assertEqual(self.store.get(job.id).state, "succeeded")
        self.assertIsNone(self.scheduler.hold)

    def test_waits_while_the_card_is_in_use(self):
        self.used = 9000
        job = self.add()
        self.tick()
        self.assertEqual(self.store.get(job.id).state, "queued")
        self.assertIn("waiting for the card's memory to free (9000 MiB used)", self.store.get(job.id).reason)
        self.used = 300
        self.tick()
        self.assertEqual(self.store.get(job.id).state, "running")

    def test_checks_the_card_again_before_the_next_job(self):
        first, second = self.add("first"), self.add("second")
        self.tick()
        self.used = 12000  # the first job's own memory
        self.processes[0].code = 0
        self.tick()
        # Nothing is held between jobs: the next one waits for its own look.
        self.assertEqual(self.store.get(first.id).state, "succeeded")
        self.assertEqual(self.store.get(second.id).state, "queued")
        self.used = 300
        self.tick()
        self.assertEqual(self.store.get(second.id).state, "running")

    def test_idle_counts_from_when_the_memory_dropped(self):
        self.used = 9000
        job = self.add(idle_seconds=600)
        self.tick()
        self.used = 300
        self.tick(minutes=1)
        self.tick(minutes=5)
        self.assertIn("idle 5m of 10m", self.store.get(job.id).reason)
        self.tick(minutes=5)
        self.assertEqual(self.store.get(job.id).state, "running")

    def test_the_status_carries_the_card(self):
        self.tick()
        status = self.scheduler.status()
        self.assertEqual(status["arbiter"], "nvidia-smi")
        self.assertEqual(status["card"]["text"], "Free")


class StatusTests(HomeCase):
    def test_status_without_appdata_or_a_config(self):
        printed = io.StringIO()
        with mock.patch.dict(os.environ, {"GPUQ_HOME": str(self.home)}), \
                mock.patch("gpuq.cli.read_status", return_value=None), \
                mock.patch("gpuq.arbiters.nvidia_smi.gpu_memory_used_mib", return_value=1024), \
                mock.patch("sys.stdout", printed):
            self.assertEqual(cli.main(["status"]), 0)
        self.assertIn("arbiter:     nvidia-smi", printed.getvalue())
        self.assertIn("card:        Free, 1.0 GiB used, under 4.0 GiB", printed.getvalue())

    def test_the_card_comes_from_the_running_daemon(self):
        daemon = {"arbiter": "image-studio", "card": {"text": "A training run", "note": "No platform jobs waiting"}}
        self.assertEqual(card_now(self.home, daemon), ("image-studio", daemon["card"]))

    def test_a_broken_config_shows_on_the_card(self):
        self.config(arbiter="companion")
        name, card = card_now(self.home, None)
        self.assertEqual(name, "(config error)")
        self.assertEqual(card["tone"], "error")


if __name__ == "__main__":
    unittest.main()
