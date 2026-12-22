import http.client
import io
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import gpuq
from gpuq.devices import Devices
from gpuq.store import PAUSED_REASON, SHORTEST, Store
from gpuq.ui import UI_FILENAME, Server, open_ui, start_in_daemon, stop_in_daemon

TAILNET = "pc.tailnet.ts.net:8443"
FREE = json.dumps({"when": ["free"]})


class UiTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        home = Path(self.folder.name)
        # No companion and no daemon: the page still answers.
        self.env = mock.patch.dict(os.environ, {"GPUQ_ARBITER": "none"})
        self.env.start()
        self.store = Store(home)
        self.server = Server(self.store, home)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.env.stop()
        self.folder.cleanup()

    def request(self, method, path, *, token=None, host=None, origin="same", body=None, extra=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Host": host or f"127.0.0.1:{self.port}", **(extra or {})}
        if token is not None:
            headers["X-Gpuq-Token"] = token
        if origin == "same":
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        elif origin is not None:
            headers["Origin"] = origin
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    def add(self, label):
        return self.store.add(label=label, command=["python", "-c", "pass"], cwd=self.folder.name)

    def test_serves_the_page(self):
        status, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"<title>gpuq</title>", body)

    def test_this_machine_needs_no_key(self):
        job = self.add("job")
        self.assertEqual(self.request("GET", "/api/state")[0], 200)
        self.assertEqual(self.request("GET", "/api/state", origin=None)[0], 200)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/pause")[0], 200)
        # A key the browser kept from before is no hindrance.
        self.assertEqual(self.request("GET", "/api/state", token="old")[0], 200)

    def test_a_request_through_a_proxy_needs_a_key_even_when_it_claims_this_machine_s_address(self):
        # Tailscale Serve passes on whatever Host the client sent, and adds the X-Forwarded headers.
        job = self.add("job")
        for extra in ({"X-Forwarded-For": "100.64.0.9"}, {"x-forwarded-host": "127.0.0.1"},
                      {"Forwarded": "for=100.64.0.9"}, {"X-Real-IP": "100.64.0.9"}, {"Via": "1.1 proxy"},
                      {"Tailscale-User-Login": "someone@example.com"}):
            for token in (None, "guess"):
                self.assertEqual(self.request("GET", "/api/state", token=token, extra=extra)[0], 403, extra)
                self.assertEqual(self.request("GET", f"/api/jobs/{job.id}/log", token=token, extra=extra)[0], 403)
                self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/cancel", token=token, extra=extra)[0], 403)
                self.assertEqual(self.request("POST", "/api/devices/code", token=token, extra=extra)[0], 403)
        self.assertEqual(self.store.get(job.id).state, "queued")
        key = self.pair()["key"]
        self.assertEqual(self.request("GET", "/api/state", token=key, extra={"X-Forwarded-For": "100.64.0.9"})[0], 200)

    def test_refuses_another_host(self):
        # A rebound DNS name pointing here still names itself as the Host.
        self.assertEqual(self.request("GET", "/", host="evil.example:80")[0], 403)
        self.assertEqual(self.request("GET", "/api/state", host="evil.example:80")[0], 403)

    def test_refuses_actions_from_another_origin(self):
        job = self.add("job")
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/cancel", origin="https://evil.example")[0], 403)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/cancel", origin=None)[0], 403)
        self.assertEqual(self.store.get(job.id).state, "queued")
        for action in ("pause", "resume", "reschedule"):
            path = f"/api/jobs/{job.id}/{action}"
            self.assertEqual(self.request("POST", path, origin="https://evil.example")[0], 403)
            self.assertEqual(self.request("POST", path, origin=None)[0], 403)
        self.assertEqual(self.store.get(job.id).state, "queued")

    def pair(self, host=None, origin="same", name="phone"):
        code = Devices(Path(self.folder.name)).new_code().code
        status, body = self.request("POST", "/api/pair", token=None, host=host, origin=origin,
                                    body=json.dumps({"code": code, "name": name}))
        self.assertEqual(status, 200, body)
        return json.loads(body)

    def test_answers_at_an_address_listed_in_ui_hosts(self):
        job = self.add("job")
        tailnet = "pc.tailnet.ts.net:8443"
        self.assertEqual(self.request("GET", "/", host=tailnet)[0], 403)
        hosts = Path(self.folder.name) / "ui_hosts"
        # With the BOM PowerShell 5 writes, and the address first, where the BOM would stick to it.
        hosts.write_text("https://PC.tailnet.ts.net:8443/  # Tailscale Serve\n\n", encoding="utf-8-sig")
        self.assertEqual(self.request("GET", "/", host=tailnet, token=None)[0], 200)
        key = self.pair(host=tailnet, origin=f"https://{tailnet}")["key"]
        self.assertEqual(self.request("GET", "/api/state", host=tailnet, token=key)[0], 200)
        self.assertEqual(self.request("GET", "/api/state", host=tailnet, token="guess")[0], 403)
        # Another name, or the same name on another port, is still refused.
        self.assertEqual(self.request("GET", "/", host="evil.example:8443")[0], 403)
        self.assertEqual(self.request("GET", "/api/state", host="pc.tailnet.ts.net:9000", token=key)[0], 403)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/pause", host=tailnet, token=key,
                                      origin="https://pc.tailnet.ts.net:9000")[0], 403)
        # A proxy may pass its own address as the Host or put 127.0.0.1 there; the Origin is the page's.
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/pause", host=tailnet, token=key,
                                      origin=f"https://{tailnet}")[0], 200)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/resume", token=key,
                                      origin=f"https://{tailnet}")[0], 200)
        # The file is read on each request, so taking the address out needs no restart.
        hosts.unlink()
        self.assertEqual(self.request("GET", "/api/state", host=tailnet, token=key)[0], 403)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/pause", token=key,
                                      origin=f"https://{tailnet}")[0], 403)
        self.assertEqual(self.store.get(job.id).state, "queued")

    def test_another_address_needs_a_key(self):
        job = self.add("job")
        (Path(self.folder.name) / "ui_hosts").write_text(TAILNET, encoding="utf-8")
        for token in (None, "guess"):
            self.assertEqual(self.request("GET", "/api/state", host=TAILNET, token=token)[0], 403)
            for host in (TAILNET, None):
                self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/pause", host=host, token=token,
                                              origin=f"https://{TAILNET}")[0], 403)
        self.assertEqual(self.store.get(job.id).state, "queued")

    def test_a_device_pairs_with_a_code_and_can_be_revoked(self):
        # No key needed to pair, but the code, the Host and the Origin all are.
        code = Devices(Path(self.folder.name)).new_code().code
        pairing = json.dumps({"code": code, "name": "Pixel"})
        self.assertEqual(self.request("POST", "/api/pair", token=None, origin="https://evil.example",
                                      body=pairing)[0], 403)
        self.assertEqual(self.request("POST", "/api/pair", token=None, host="evil.example:80", body=pairing)[0], 403)
        wrong = f"{(int(code) + 1) % 10 ** 6:06d}"
        self.assertEqual(self.request("POST", "/api/pair", token=None,
                                      body=json.dumps({"code": wrong, "name": "Pixel"}))[0], 403)
        self.assertEqual(self.request("POST", "/api/pair", token=None, body="not json")[0], 400)
        status, body = self.request("POST", "/api/pair", token=None, body=pairing)
        self.assertEqual(status, 200)
        paired = json.loads(body)
        self.assertEqual(paired["device"]["name"], "Pixel")
        key, device_id = paired["key"], paired["device"]["id"]
        self.assertEqual(self.request("POST", "/api/pair", token=None, body=pairing)[0], 403)

        (Path(self.folder.name) / "ui_hosts").write_text(TAILNET, encoding="utf-8")
        there = {"host": TAILNET, "origin": f"https://{TAILNET}", "token": key}
        listing = json.loads(self.request("GET", "/api/devices", **there)[1])
        self.assertEqual(listing["you"], device_id)
        self.assertEqual([device["name"] for device in listing["devices"]], ["Pixel"])
        self.assertEqual(json.loads(self.request("GET", "/api/devices")[1])["you"], "this-machine")

        # A paired device can make the next code, and revoke.
        self.assertEqual(self.request("POST", "/api/devices/code", **{**there, "origin": None})[0], 403)
        status, body = self.request("POST", "/api/devices/code", **there)
        self.assertEqual(status, 200)
        self.assertRegex(json.loads(body)["code"], r"^\d{6}$")
        self.assertEqual(self.request("POST", f"/api/devices/{device_id}/revoke", origin=None)[0], 403)
        self.assertEqual(self.request("POST", f"/api/devices/{device_id}/revoke")[0], 200)
        self.assertEqual(self.request("POST", f"/api/devices/{device_id}/revoke")[0], 404)
        self.assertEqual(self.request("GET", "/api/state", **there)[0], 403)

    def test_the_page_pairs_a_browser_that_has_no_working_key(self):
        page = self.request("GET", "/", token=None)[1].decode("utf-8")
        self.assertIn('<form id="pair-form">', page)
        self.assertIn('fetch("/api/pair"', page)
        self.assertIn('localStorage.setItem("gpuq-key", token)', page)
        self.assertIn('<dialog id="devices"', page)
        # The form sits outside what is redrawn every 2 s.
        self.assertLess(page.index('<section id="pair"'), page.index("<h2>GPU</h2>"))

    def test_state_lists_the_queue_in_order_with_reasons(self):
        first, second = self.add("first"), self.add("second")
        self.store.set_reason(second.id, "waiting: idle 6m of 20m")
        status, body = self.request("GET", "/api/state")
        state = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual([job["label"] for job in state["queue"]], ["first", "second"])
        self.assertEqual(state["queue"][1]["reason"], "waiting: idle 6m of 20m")
        self.assertIsNone(state["daemon"])
        self.assertEqual(state["arbiter"], "none")
        self.assertEqual(state["card"]["text"], "Not watched")

    def test_state_gives_estimates_and_earliest_starts(self):
        self.store.add(label="long", command=["python"], cwd=".", estimate_seconds=3600, order=SHORTEST)
        self.store.add(label="short", command=["python"], cwd=".", estimate_seconds=300, estimate_runs=4,
                       order=SHORTEST)
        self.add("unknown")
        self.store.pause(self.store.add(label="held", command=["python"], cwd=".").id)
        state = json.loads(self.request("GET", "/api/state")[1])
        queue = {job["label"]: job for job in state["queue"]}
        self.assertEqual([job["label"] for job in state["queue"]], ["short", "long", "unknown", "held"])
        self.assertEqual((queue["short"]["estimateSeconds"], queue["short"]["estimateRuns"]), (300, 4))
        self.assertEqual((queue["long"]["estimateSeconds"], queue["long"]["estimateRuns"]), (3600, None))
        self.assertIsNone(queue["unknown"]["estimateSeconds"])
        starts = {label: datetime.fromisoformat(job["earliestStart"])
                  for label, job in queue.items() if job["earliestStart"]}
        self.assertEqual(starts["long"] - starts["short"], timedelta(seconds=300))
        self.assertEqual(starts["unknown"] - starts["long"], timedelta(seconds=3600))
        self.assertNotIn("held", starts)

    def test_the_page_shows_estimates_time_left_and_earliest_starts(self):
        page = self.request("GET", "/")[1].decode()
        for needed in ("estimateSeconds", "earliestStart", "earliest start", "left`", "over its estimate",
                       "queue-total", "No estimate"):
            self.assertIn(needed, page)

    def test_cancels_and_reorders(self):
        first, second = self.add("first"), self.add("second")
        self.assertEqual(self.request("POST", f"/api/jobs/{second.id}/up")[0], 200)
        self.assertEqual([job.label for job in self.store.queued()], ["second", "first"])
        self.assertEqual(self.request("POST", f"/api/jobs/{second.id}/up")[0], 409)
        self.assertEqual(self.request("POST", f"/api/jobs/{first.id}/cancel")[0], 200)
        self.assertEqual(self.store.get(first.id).state, "cancelled")
        self.assertEqual(self.request("POST", f"/api/jobs/{first.id}/cancel")[0], 409)

    def test_the_order_is_shown_and_switching_it_reorders_the_queue(self):
        long = self.store.add(label="long", command=["python"], cwd=".", estimate_seconds=3600)
        self.store.add(label="short", command=["python"], cwd=".", estimate_seconds=60)
        self.assertEqual(self.state()["order"], "added")
        status, _ = self.request("POST", "/api/order", body=json.dumps({"order": "shortest"}))
        self.assertEqual(status, 200)
        state = self.state()
        self.assertEqual(state["order"], "shortest")
        self.assertEqual([job["label"] for job in state["queue"]], ["short", "long"])
        for body in (None, "{}", '{"order": "fastest"}', "not json"):
            self.assertEqual(self.request("POST", "/api/order", body=body)[0], 400, msg=body)
        self.assertEqual(self.state()["order"], "shortest")
        # A job that runs after another is named by that job's label.
        child = self.store.add(label="child", command=["python"], cwd=".", after=long.id)
        shown = next(job for job in self.state()["queue"] if job["id"] == child.id)
        self.assertEqual((shown["after"], shown["afterLabel"]), (long.id, "long"))

    def test_the_page_switches_the_order_and_keeps_a_job_s_actions_in_a_menu(self):
        page = self.request("GET", "/", token=None)[1].decode("utf-8")
        self.assertIn('data-order="added"', page)
        self.assertIn('data-order="shortest"', page)
        self.assertIn('act("/api/order"', page)
        self.assertIn('data-menu="${job.id}" aria-haspopup="menu"', page)
        # The menu sits outside the queue, which is redrawn every 2 s.
        self.assertGreater(page.index('<div id="menu"'), page.index('<ul id="queue">'))

    def test_stops_a_running_job_only_while_a_daemon_runs(self):
        job = self.add("running")
        self.store.claim(job.id)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/stop")[0], 409)
        self.assertIsNone(self.store.get(job.id).stop_reason)

        self.server.daemon_status = lambda: {"pid": 1}
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/stop")[0], 200)
        self.assertEqual(self.store.get(job.id).stop_reason, "stopped from the UI")
        self.assertTrue(self.state()["running"][0]["stopping"])

        queued = self.add("queued")
        self.assertEqual(self.request("POST", f"/api/jobs/{queued.id}/stop")[0], 409)

    def state(self):
        return json.loads(self.request("GET", "/api/state")[1])

    def test_pauses_and_resumes_and_the_job_keeps_its_place_on_the_page(self):
        first, second = self.add("first"), self.add("second")
        self.assertEqual(self.request("POST", f"/api/jobs/{first.id}/pause")[0], 200)

        queue = self.state()["queue"]
        self.assertEqual([job["label"] for job in queue], ["first", "second"])
        self.assertEqual(queue[0]["state"], "paused")
        self.assertEqual(queue[0]["reason"], PAUSED_REASON)
        self.assertEqual(queue[1]["state"], "queued")

        status, body = self.request("POST", f"/api/jobs/{first.id}/pause")
        self.assertEqual(status, 409)
        self.assertIn("only a queued job", json.loads(body)["message"])

        self.assertEqual(self.request("POST", f"/api/jobs/{first.id}/resume")[0], 200)
        self.assertEqual(self.state()["queue"][0]["state"], "queued")
        self.assertEqual(self.request("POST", f"/api/jobs/{first.id}/resume")[0], 409)

    def test_reschedules_and_the_page_shows_the_new_condition(self):
        job = self.add("job")
        status, _ = self.request("POST", f"/api/jobs/{job.id}/reschedule",
                                 body=json.dumps({"when": ["at:2026-12-01T13:00", "idle:90s"]}))
        self.assertEqual(status, 200)
        shown = self.state()["queue"][0]
        self.assertEqual(shown["conditions"], ["idle 1m", "at 2026-12-01 13:00"])
        self.assertEqual(shown["idleSeconds"], 90)
        self.assertEqual(shown["notBefore"], self.store.get(job.id).not_before.isoformat())

        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/reschedule", body=FREE)[0], 200)
        shown = self.state()["queue"][0]
        self.assertEqual(shown["conditions"], [])
        self.assertIsNone(shown["idleSeconds"])
        self.assertIsNone(shown["notBefore"])

    def test_rescheduling_a_paused_job_leaves_it_paused(self):
        job = self.add("job")
        self.store.pause(job.id)
        self.assertEqual(self.request("POST", f"/api/jobs/{job.id}/reschedule", body=FREE)[0], 200)
        self.assertEqual(self.store.get(job.id).state, "paused")
        self.assertEqual(self.store.get(job.id).reason, PAUSED_REASON)

    def test_a_bad_reschedule_says_why_and_changes_nothing(self):
        job = self.add("job")
        self.store.reschedule(job.id, idle_seconds=60, not_before=None)
        before = self.store.get(job.id)
        for body in (None, "", "not json", "[]", "{}", '{"when": []}', '{"when": "free"}', '{"when": [1]}',
                     '{"when": ["at:25:00"]}', '{"when": ["idle:soon"]}', '{"when": ["sometime"]}'):
            status, answer = self.request("POST", f"/api/jobs/{job.id}/reschedule", body=body)
            self.assertEqual(status, 400, msg=body)
            self.assertTrue(json.loads(answer)["error"], msg=body)
            self.assertEqual(self.store.get(job.id), before, msg=body)

    def test_a_job_that_has_started_or_ended_is_refused_and_left_alone(self):
        running, finished = self.add("running"), self.add("finished")
        self.store.claim(running.id)
        self.store.set_pid(running.id, 4242)
        self.store.claim(finished.id)
        self.store.finish(finished.id, "succeeded", exit_code=0)
        for job in (running, finished):
            before = self.store.get(job.id)
            for action in ("pause", "resume", "reschedule"):
                status, body = self.request("POST", f"/api/jobs/{job.id}/{action}",
                                            body=FREE if action == "reschedule" else None)
                self.assertEqual(status, 409, msg=action)
                self.assertIn(f"is {before.state}; only ", json.loads(body)["message"], msg=action)
                self.assertEqual(self.store.get(job.id), before, msg=action)

    def test_the_page_offers_pause_and_reschedule_outside_what_it_redraws(self):
        page = self.request("GET", "/", token=None)[1].decode("utf-8")
        self.assertIn('data-action="pause"', page)
        self.assertIn('data-action="resume"', page)
        self.assertIn("data-reschedule=", page)
        # The queue is redrawn every 2 s: a form inside it would lose what is typed.
        self.assertGreater(page.index('<dialog id="reschedule"'), page.index('<ul id="queue">'))
        self.assertNotIn('<input', page[page.index('<ul id="queue">'):page.index('<dialog id="reschedule"')])

    def test_the_page_opens_a_log_inside_its_job_and_keeps_it_through_a_redraw(self):
        page = self.request("GET", "/", token=None)[1].decode("utf-8")
        self.assertNotIn('id="log-panel"', page)
        self.assertIn('<button data-log="${job.id}"', page)
        self.assertIn('"aria-expanded"', page)
        # Rebuilding a list with innerHTML would take an open log's scroll position and selection with it.
        self.assertNotIn('$("history").innerHTML', page)
        self.assertNotIn('$("running").innerHTML', page)

    def test_the_page_shows_every_job_s_id(self):
        page = self.request("GET", "/", token=None)[1].decode("utf-8")
        # The running job, each queued one and each finished one, beside the label rather than
        # after it, where a long label would cut it off, and not hidden on a narrow screen.
        self.assertEqual(page.count("${jobTitle(job"), 3)
        self.assertIn('<span class="job-id mono faint"', page)
        self.assertNotIn("hide-narrow", page)

    def test_the_page_slides_queued_jobs_to_their_new_places(self):
        page = self.request("GET", "/", token=None)[1].decode("utf-8")
        self.assertIn('<div class="row" data-queued="${job.id}">', page)
        # Where each row was, taken before the queue is redrawn, then each slides from there.
        self.assertLess(page.index("const before = queuedRowTops();"), page.index("renderQueueRows(queue);"))
        self.assertIn("slideQueuedRows(before);", page)
        self.assertIn('matchMedia("(prefers-reduced-motion: reduce)")', page)

    def test_the_page_keeps_a_paired_device_s_key_and_takes_none_from_the_address(self):
        page = self.request("GET", "/")[1].decode("utf-8")
        self.assertIn('localStorage.getItem("gpuq-key")', page)
        self.assertNotIn("location.hash", page)

    def test_reads_a_log_from_an_offset(self):
        job = self.add("job")
        job.log_path.write_bytes(b"line one\nline two\n")
        status, body = self.request("GET", f"/api/jobs/{job.id}/log?from=-1")
        chunk = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(chunk["text"], "line one\nline two\n")
        with open(job.log_path, "ab") as log:
            log.write(b"line three\n")
        chunk = json.loads(self.request("GET", f"/api/jobs/{job.id}/log?from={chunk['next']}")[1])
        self.assertEqual(chunk["text"], "line three\n")

    def test_answers_an_error_instead_of_dropping_the_connection(self):
        with mock.patch("gpuq.ui.state_json", side_effect=RuntimeError("boom")):
            with self.assertLogs("gpuq", level="ERROR"):
                status, body = self.request("GET", "/api/state")
        self.assertEqual(status, 500)
        self.assertIn("error", json.loads(body))

    def test_takes_another_port_when_the_fixed_one_is_in_use(self):
        taken = self.port
        other = Server(self.store, Path(self.folder.name), port=taken)
        try:
            self.assertNotEqual(other.server_address[1], taken)
        finally:
            other.server_close()

    def test_has_no_way_to_add_a_job(self):
        self.assertEqual(self.request("POST", "/api/jobs")[0], 404)
        self.assertEqual(self.request("POST", "/api/jobs/add")[0], 404)



class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.home = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_the_server_it_starts_runs_this_same_code_from_any_folder(self):
        with mock.patch.dict(os.environ, {"GPUQ_HOME": str(self.home)}), \
                mock.patch("gpuq.ui.running_ui", side_effect=[None, "http://127.0.0.1:1/"]), \
                mock.patch("gpuq.ui.subprocess.Popen") as popen, \
                mock.patch("gpuq.ui.webbrowser.open") as browser, \
                mock.patch("gpuq.ui.time.sleep"), \
                mock.patch("sys.stdout", io.StringIO()):
            self.assertEqual(open_ui(foreground=False), 0)
        self.assertEqual(popen.call_args.args[0][1:], ["-m", "gpuq", "ui", "--serve"])
        self.assertEqual(Path(popen.call_args.kwargs["cwd"]), Path(gpuq.__file__).resolve().parent.parent)
        browser.assert_called_once_with("http://127.0.0.1:1/")

    def test_the_daemon_serves_the_page_and_records_where(self):
        store = Store(self.home)
        with mock.patch("gpuq.ui.UI_PORT", 0):
            server = start_in_daemon(store, self.home, lambda: {"pid": os.getpid()})
        try:
            info = json.loads((self.home / UI_FILENAME).read_text())
            self.assertEqual(info["pid"], os.getpid())
            self.assertEqual(info["url"], f"http://{server.address}/")
            connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            connection.request("GET", "/api/state", headers={"Host": server.address})
            state = json.loads(connection.getresponse().read())
            connection.close()
            self.assertEqual(state["daemon"], {"pid": os.getpid()})
        finally:
            stop_in_daemon(server, self.home)
        self.assertFalse((self.home / UI_FILENAME).exists())


if __name__ == "__main__":
    unittest.main()
