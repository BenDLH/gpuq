import os
import socket
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from gpuq.arbiters import FREE, HELD, ConfigError, arbiter_names, choose
from gpuq.arbiters import comfyui as comfyui_module
from gpuq.arbiters.comfyui import ComfyUI, Unreadable, http_json
from gpuq.arbiters.image_studio import ImageStudio
from gpuq.arbiters.nvidia_smi import NvidiaSmi
from gpuq.arbiters.several import Several
from gpuq.scheduler import Scheduler
from gpuq.store import Store

T0 = datetime(2026, 10, 25, 10, 0, tzinfo=timezone.utc)
GIB = 1024 ** 3


def companion(**fields):
    base = {
        "usedBy": "generation",
        "reservationId": None,
        "idleSince": "2026-10-25T09:00:00.000Z",
        "queue": [],
        "reservations": [],
        "platformWaiting": {"image": 0},
    }
    return {**base, **fields}


class FakeComfy:
    """ComfyUI's API, played by hand: call(url, body) as http_json does."""

    def __init__(self):
        self.up = True
        self.running = 0
        self.pending = 0
        self.loaded = 0  # bytes torch has reserved
        self.unreadable = None
        self.calls = []
        self.frees = 0

    def __call__(self, url, body):
        path = url.rsplit("/", 1)[1]
        self.calls.append(path)
        if not self.up:
            return None
        if self.unreadable:
            raise Unreadable(self.unreadable)
        if path == "queue":
            return {"queue_running": [["p"]] * self.running, "queue_pending": [["p"]] * self.pending}
        if path == "system_stats":
            return {"devices": [{"torch_vram_total": self.loaded}]}
        if path == "free":
            self.frees += 1
            assert body == {"unload_models": True, "free_memory": True}
            return {}
        raise AssertionError(url)


class ComfyUITests(unittest.TestCase):
    def setUp(self):
        self.api = FakeComfy()
        self.clock = 100.0
        self.arbiter = ComfyUI("http://127.0.0.1:8188/", call=self.api, clock=lambda: self.clock)

    def read(self, hold_id=None, own_job_running=False):
        return self.arbiter.read(hold_id=hold_id, own_job_running=own_job_running)

    def test_not_running_is_free_and_looked_for_again_every_ten_seconds(self):
        self.api.up = False
        reading = self.read()
        self.assertEqual(reading.grant, FREE)
        self.assertFalse(reading.others_busy)
        self.assertEqual(reading.card.text, "ComfyUI not running")
        self.api.up = True
        self.clock += 5
        self.assertEqual(self.read().card.text, "ComfyUI not running")
        self.assertEqual(self.api.calls, ["queue"])
        self.clock += 6
        self.assertEqual(self.read().card.text, "ComfyUI, idle")

    def test_waits_while_it_runs_prompts(self):
        self.api.running, self.api.pending = 1, 2
        reading = self.read("hold")
        self.assertIsNone(reading.grant)
        self.assertTrue(reading.others_busy)
        self.assertEqual(reading.wait_reason, "waiting for ComfyUI: 3 prompts")
        self.assertEqual(reading.card.detail, "running 1 prompt, 2 queued")
        self.assertEqual(self.api.frees, 0)

    def test_warm_models_are_unloaded_only_for_a_job(self):
        self.api.loaded = 6 * GIB
        reading = self.read()
        self.assertIsNone(reading.grant)
        self.assertFalse(reading.others_busy)
        self.assertEqual(reading.card.detail, "6.0 GiB of models loaded")
        self.assertEqual(self.api.frees, 0)
        self.read(own_job_running=True, hold_id="hold")
        self.assertEqual(self.api.frees, 0)

        self.assertEqual(self.read("hold").wait_reason, "asking ComfyUI to unload its models")
        self.assertEqual(self.api.frees, 1)
        self.clock += 10
        self.read("hold")
        self.assertEqual(self.api.frees, 1)
        self.clock += 10
        self.read("hold")
        self.assertEqual(self.api.frees, 2)
        self.read("another hold")
        self.assertEqual(self.api.frees, 3)

        self.api.loaded = 100 * 1024 * 1024
        self.clock += 2
        reading = self.read("another hold")
        self.assertEqual(reading.grant, FREE)
        self.assertEqual(reading.card.detail, "models unloaded")

    def test_models_it_does_not_show_are_unloaded_before_each_job(self):
        # Newer ComfyUI keeps weights outside torch's pool: nothing shows.
        reading = self.read()
        self.assertEqual(reading.grant, FREE)
        self.assertEqual(reading.card.detail, "")
        self.assertEqual(self.api.frees, 0)

        reading = self.read("hold")
        self.assertIsNone(reading.grant)
        self.assertEqual(reading.wait_reason, "asking ComfyUI to unload its models")
        self.assertEqual(self.api.frees, 1)
        self.clock += 2
        self.assertEqual(self.read("hold").grant, FREE)
        self.assertEqual(self.api.frees, 1)

        # A job ran under the hold: the next one asks again.
        self.read("hold", own_job_running=True)
        self.assertIsNone(self.read("hold").grant)
        self.assertEqual(self.api.frees, 2)
        self.clock += 2
        self.assertEqual(self.read("hold").grant, FREE)

        # So does a prompt ComfyUI ran meanwhile.
        self.api.running = 1
        self.read("hold")
        self.api.running = 0
        self.assertIsNone(self.read("hold").grant)
        self.assertEqual(self.api.frees, 3)

    def test_an_unreadable_answer_counts_as_not_running_and_says_so(self):
        self.api.unreadable = "HTTP 401 from http://127.0.0.1:8188/queue"
        reading = self.read()
        self.assertEqual(reading.grant, FREE)
        self.assertEqual(reading.card.tone, "warning")
        self.assertIn("HTTP 401", reading.card.detail)

    def test_nothing_listening_answers_quickly(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        started = time.monotonic()
        self.assertIsNone(http_json(f"http://127.0.0.1:{port}/queue"))
        self.assertLess(time.monotonic() - started, 1.5)


class SeveralTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.state = companion()
        self.api = FakeComfy()
        self.studio = ImageStudio(self.folder, memory=NvidiaSmi(used_mib=lambda: 0),
                                  read_state=lambda: self.state)
        self.clock = 0.0
        self.comfy = ComfyUI(call=self.api, clock=lambda: self.clock)
        self.arbiter = Several([self.comfy, self.studio])

    def grant(self, hold_id):
        self.state = companion(usedBy="reservation", reservationId=hold_id, idleSince=None,
                               reservations=[{"id": hold_id, "status": "granted"}])

    def read(self, hold_id=None, own_job_running=False):
        return self.arbiter.read(hold_id=hold_id, own_job_running=own_job_running)

    def test_named_and_reserving_by_its_parts(self):
        self.assertEqual(self.arbiter.name, "comfyui + image-studio")
        self.assertTrue(self.arbiter.reserves)

    def test_the_hold_is_the_companions_reservation(self):
        hold = self.arbiter.hold("job")
        self.assertEqual(hold.id, hold.parts[1].id)
        self.assertEqual(self.arbiter.prepare(["docker", "run", "x"], hold.id),
                         ["docker", "run", "--label", f"image-studio.gpu-reservation={hold.id}", "x"])

    def test_a_job_waits_for_every_arbiter(self):
        hold = self.arbiter.hold("job")
        self.api.running = 1
        self.grant(hold.id)
        reading = self.read(hold.id)
        self.assertIsNone(reading.grant)
        self.assertEqual(reading.wait_reason, "waiting for ComfyUI: 1 prompt")
        self.assertTrue(reading.others_busy)

        self.api.running = 0
        self.state = companion()
        reading = self.read(hold.id)
        self.assertIsNone(reading.grant)
        self.assertIn("generation has the GPU", reading.wait_reason)

        self.grant(hold.id)
        self.clock += 2  # ComfyUI was asked to unload above.
        self.assertEqual(self.read(hold.id).grant, HELD)

    def test_free_when_no_arbiter_holds_anything(self):
        arbiter = Several([self.comfy, NvidiaSmi(used_mib=lambda: 0)])
        self.assertEqual(arbiter.read(hold_id=None, own_job_running=False).grant, FREE)

    def test_the_card_shows_each_view(self):
        self.api.loaded = 6 * GIB
        card = self.read().card
        self.assertEqual(card.tone, "ok")
        self.assertTrue(card.text.startswith("ComfyUI, idle (6.0 GiB of models loaded); Image generation, idle (since "))
        self.assertEqual(card.note, "No platform jobs waiting")
        hold = self.arbiter.hold("job")
        self.grant(hold.id)
        card = self.read(hold.id, own_job_running=True).card
        self.assertTrue(card.own)
        self.assertEqual(card.text, "gpuq")

    def test_forget_gives_back_the_companions_reservation(self):
        left = self.folder / "reservations" / "res-1.json"
        left.parent.mkdir()
        left.write_text("{}", encoding="utf-8")
        self.assertTrue(self.arbiter.forget("res-1"))
        self.assertFalse(left.exists())


class NamesTests(unittest.TestCase):
    def test_lists_and_text(self):
        self.assertEqual(arbiter_names("image-studio"), ["image-studio"])
        self.assertEqual(arbiter_names("image-studio, comfyui"), ["image-studio", "comfyui"])
        self.assertEqual(arbiter_names("image-studio + comfyui"), ["image-studio", "comfyui"])
        self.assertEqual(arbiter_names(["comfyui", "nvidia-smi"]), ["comfyui", "nvidia-smi"])

    def test_the_config_names_several(self):
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.dict(os.environ, {"IMAGE_STUDIO_GPU_DIR": home}, clear=False):
            os.environ.pop("GPUQ_ARBITER", None)
            Path(home, "config.json").write_text(
                '{"arbiter": ["comfyui", "image-studio"], "comfyui": {"url": "http://127.0.0.1:8000"}}',
                encoding="utf-8")
            arbiter = choose(Path(home))
            self.assertIsInstance(arbiter, Several)
            self.assertEqual(arbiter.parts[0].url, "http://127.0.0.1:8000")
            # The name a running daemon reports, as gpuq uninstall passes it back.
            self.assertEqual(choose(Path(home), name=arbiter.name).name, arbiter.name)
            with self.assertRaises(ConfigError):
                choose(Path(home), name="(config error)")


class FakeHold:
    count = 0

    def __init__(self, label):
        FakeHold.count += 1
        self.id = f"res-{FakeHold.count}"
        self.label = label
        self.lost = False
        self.released = False

    def open(self):
        pass

    def relabel(self, label):
        self.label = label

    def release(self):
        self.released = True


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid
        self.code = None

    def poll(self):
        return self.code


class SeveralSchedulerTests(unittest.TestCase):
    """The companion and ComfyUI on one card."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.store = Store(self.home)
        self.time = T0
        self.state = companion()
        self.api = FakeComfy()
        self.holds = []
        self.processes = []
        studio = ImageStudio(self.home / "companion", memory=NvidiaSmi(used_mib=lambda: 0),
                             read_state=lambda: self.state, make_hold=self.hold)
        arbiter = Several([ComfyUI(call=self.api, clock=lambda: self.time.timestamp()), studio])
        self.scheduler = Scheduler(store=self.store, arbiter=arbiter, spawn=self.spawn, now=lambda: self.time)
        self.addCleanup(self.close_logs)

    def hold(self, label):
        hold = FakeHold(label)
        self.holds.append(hold)
        return hold

    def spawn(self, job, hold_id, log_file):
        process = FakeProcess(1000 + len(self.processes))
        self.processes.append(process)
        return process

    def close_logs(self):
        if self.scheduler.running is not None:
            self.scheduler.running.log_file.close()

    def add(self, label="job"):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=str(self.home))

    def grant(self):
        hold = self.holds[-1]
        self.state = companion(usedBy="reservation", reservationId=hold.id, idleSince=None,
                               reservations=[{"id": hold.id, "status": "granted"}])

    def tick(self, seconds=2):
        self.time += timedelta(seconds=seconds)
        self.scheduler.tick()

    def test_comfyui_unloads_and_the_companion_grants_before_a_job_starts(self):
        self.api.loaded = 6 * GIB
        job = self.add()
        self.tick()
        self.assertEqual(len(self.holds), 1)
        self.tick()
        self.assertEqual(self.api.frees, 1)
        self.assertEqual(self.store.get(job.id).state, "queued")
        self.grant()
        self.tick()
        self.assertEqual(self.store.get(job.id).reason, "asking ComfyUI to unload its models")
        self.api.loaded = 0
        self.tick()
        self.assertEqual(self.store.get(job.id).state, "running")

    def test_the_reservation_is_kept_for_the_next_job_while_comfyui_runs_a_prompt(self):
        first, second = self.add("first"), self.add("second")
        self.tick()
        self.grant()
        self.tick()
        self.tick()  # ComfyUI was asked to unload.
        self.assertEqual(self.store.get(first.id).state, "running")

        # Someone queues in ComfyUI during the first job.
        self.api.running = 1
        self.processes[0].code = 0
        self.tick()
        self.assertEqual(self.store.get(first.id).state, "succeeded")
        self.assertEqual(self.store.get(second.id).state, "queued")
        self.assertEqual(self.store.get(second.id).reason, "waiting for ComfyUI: 1 prompt")
        self.assertEqual(len(self.holds), 1)
        self.assertFalse(self.holds[0].released)
        self.assertEqual(self.holds[0].label, "second")

        self.api.running = 0
        self.tick()
        self.assertEqual(self.store.get(second.id).reason, "asking ComfyUI to unload its models")
        self.assertEqual(self.api.frees, 2)
        self.tick()
        self.assertEqual(self.store.get(second.id).state, "running")
        self.assertEqual(len(self.holds), 1)


if __name__ == "__main__":
    unittest.main()
