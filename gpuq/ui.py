"""
`gpuq ui`: a page in the browser showing what the GPU is doing and what is
waiting for it, with cancel, stop, reorder, pause, reschedule, the queue's
order and start-the-daemon.
It cannot add a job. It is its own process, reading the same store the CLI
reads, so the daemon stays small and jobs never depend on it.

Any page open in the browser can send requests to 127.0.0.1, so every
request must carry a key, name this exact address as its Host (no DNS
rebinding), and, for an action, come from this page's own Origin.

The server listens on 127.0.0.1 only. To reach it from other devices, a proxy
such as Tailscale Serve forwards to it, and the address the proxy serves is
listed in ~/.gpuq/ui_hosts so that it passes the same checks. This machine's
key (~/.gpuq/ui_token) works only at 127.0.0.1; every other device pairs and
gets a key of its own (see gpuq.devices).
"""

import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from gpuq.arbiters import ConfigError, card_now, queue_order, save_order
from gpuq.conditions import parse_when
from gpuq.daemon import pid_alive, read_status
from gpuq.describe import condition_parts, refused
from gpuq.devices import Device, Devices, clean_name
from gpuq.store import ORDERS, AmbiguousId, Job, Store, gpuq_home, utc_now
from gpuq.timing import earliest_starts

PAGE = Path(__file__).with_name("ui_page.html")
UI_FILENAME = "ui.json"
TOKEN_FILENAME = "ui_token"
HOSTS_FILENAME = "ui_hosts"
# Fixed, with a key kept across restarts, so the page's address stays the
# same and an open page reconnects by itself after the daemon restarts.
UI_PORT = 47823
HISTORY_LIMIT = 50
LOG_CHUNK_BYTES = 64_000
LOG_TAIL_BYTES = 16_000
# The page asks every 2 s; a server nobody has asked for this long exits.
IDLE_EXIT_SECONDS = 120
TASK_NAME = "gpuq"
# As much of a refused request's body as is read.
REFUSED_BODY_LIMIT = 64_000
log = logging.getLogger("gpuq")
JOB_PATH = re.compile(r"^/api/jobs/([0-9a-f]{1,32})/(cancel|stop|up|down|pause|resume|reschedule|log)$")
DEVICE_PATH = re.compile(r"^/api/devices/([0-9a-f]{8})/revoke$")
# Who a request came from when it carries this machine's key.
THIS_MACHINE = "this-machine"


def _iso(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment else None


def device_json(device: Device) -> dict:
    return {"id": device.id, "name": device.name, "addedAt": _iso(device.added_at), "seenAt": _iso(device.seen_at)}


def job_json(job: Job, starts: dict | None = None, labels: dict | None = None) -> dict:
    duration = None
    if job.started_at and job.ended_at:
        duration = (job.ended_at - job.started_at).total_seconds()
    return {
        "id": job.id,
        "shortId": job.short_id,
        "label": job.label,
        "state": job.state,
        "conditions": condition_parts(job),
        "idleSeconds": job.idle_seconds,
        "notBefore": _iso(job.not_before),
        # The job it runs after, and that job's label while the page lists it.
        "after": job.after,
        "afterLabel": (labels or {}).get(job.after) if job.after else None,
        "reason": job.reason,
        "command": " ".join(job.command),
        "cwd": job.cwd,
        "addedAt": _iso(job.added_at),
        "startedAt": _iso(job.started_at),
        "endedAt": _iso(job.ended_at),
        "durationSeconds": duration,
        "exitCode": job.exit_code,
        "pid": job.pid,
        "stopping": job.stop_reason is not None,
        "estimateSeconds": job.estimate_seconds,
        # None: given by hand. A number: how many past runs it is the median of.
        "estimateRuns": job.estimate_runs,
        # Queued jobs only, and None when a job with no estimate decides it.
        "earliestStart": _iso(starts.get(job.id)) if starts else None,
    }


def state_json(store: Store, home: Path, daemon_status=None) -> dict:
    running = store.running()
    waiting = store.waiting()
    daemon = daemon_status() if daemon_status else read_status(home)
    since = (daemon or {}).get("othersIdleSince")
    starts = earliest_starts(running[0] if running else None, waiting, utc_now(),
                             datetime.fromisoformat(since) if since else None)
    arbiter, card = card_now(home, daemon)
    history = store.history(HISTORY_LIMIT)
    labels = {job.id: job.label for job in (*running, *waiting, *history)}
    return {
        "daemon": daemon,
        "arbiter": arbiter,
        "card": card,
        "order": queue_order(home),
        "running": [job_json(job) for job in running],
        "queue": [job_json(job, starts, labels) for job in waiting],
        "history": [job_json(job) for job in history],
    }


def read_log(job: Job, start: int) -> dict:
    """The log from byte `start` on; a negative start means its last few kilobytes."""
    try:
        size = job.log_path.stat().st_size
    except OSError:
        return {"text": "", "next": 0, "finished": job.finished}
    if start < 0:
        start = max(0, size - LOG_TAIL_BYTES)
    start = min(start, size)
    with open(job.log_path, "rb") as file:
        file.seek(start)
        chunk = file.read(LOG_CHUNK_BYTES)
    return {
        "text": chunk.decode("utf-8", errors="replace"),
        "next": start + len(chunk),
        "finished": job.finished and start + len(chunk) >= size,
    }


def start_daemon() -> tuple[bool, str]:
    if read_status() is not None:
        return True, "already running"
    started = subprocess.run(
        ["schtasks", "/Run", "/TN", TASK_NAME], capture_output=True, text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if started.returncode != 0:
        return False, "the gpuq logon task is not installed; run `gpuq install`"
    return True, "started"


def ui_token(home: Path) -> str:
    """The page's key, made once and kept, so its address survives restarts."""
    path = home / TOKEN_FILENAME
    try:
        token = path.read_text(encoding="utf-8").strip()
        if token:
            return token
    except OSError:
        pass
    token = secrets.token_urlsafe(24)
    path.write_text(token, encoding="utf-8")
    return token


def other_addresses(home: Path) -> set[str]:
    """The addresses besides 127.0.0.1 the page may be reached at, from ~/.gpuq/ui_hosts.

    One per line, as the address bar shows it, e.g. `pc.tailnet.ts.net:8443`;
    `#` starts a comment. The file is read on every request, so a change to it
    needs no restart.
    """
    try:
        # utf-8-sig: PowerShell 5's Add-Content -Encoding utf8 starts the file with a BOM.
        text = (home / HOSTS_FILENAME).read_text(encoding="utf-8-sig")
    except OSError:
        return set()
    addresses = set()
    for line in text.splitlines():
        address = line.split("#", 1)[0].strip().lower()
        address = address.removeprefix("https://").removeprefix("http://").rstrip("/")
        if address:
            addresses.add(address)
    return addresses


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server bind a port that is in
    # use, and the two then share its connections.
    allow_reuse_address = False

    def __init__(self, store: Store, home: Path, token: str, *, port: int = 0, daemon_status=None):
        try:
            super().__init__(("127.0.0.1", port), Handler)
        except OSError:
            if port == 0:
                raise
            log.warning("UI port %s is in use; taking any free port", port)
            super().__init__(("127.0.0.1", 0), Handler)
        self.store = store
        self.home = home
        self.token = token
        self.devices = Devices(home)
        self.daemon_status = daemon_status
        self.page = PAGE.read_bytes()
        self.last_request = time.time()

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self.server_address[1]}"

    @property
    def url(self) -> str:
        return f"http://{self.address}/#{self.token}"


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, format: str, *args) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: object) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _refuse(self) -> None:
        # Closing with the request's body unread resets the connection, and the
        # caller may then see that instead of this answer.
        length = self.headers.get("Content-Length") or ""
        if length.isdecimal():
            self.rfile.read(min(int(length), REFUSED_BODY_LIMIT))
        self._json(403, {"error": "forbidden"})

    def _host_ok(self) -> bool:
        host = self.headers.get("Host") or ""
        return host == self.server.address or host.lower() in other_addresses(self.server.home)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin") or ""
        if origin == f"http://{self.server.address}":
            return True
        scheme, _, address = origin.partition("://")
        return scheme in ("http", "https") and address.lower() in other_addresses(self.server.home)

    def _caller(self) -> str | None:
        """Whose key the request carries: THIS_MACHINE, a paired device's id, or None.

        This machine's key works only at 127.0.0.1, so a copy of it that leaks
        does not open the page from anywhere else.
        """
        key = self.headers.get("X-Gpuq-Token", "")
        if not key:
            return None
        if self.headers.get("Host") == self.server.address and secrets.compare_digest(key, self.server.token):
            return THIS_MACHINE
        device = self.server.devices.device_for(key)
        return device.id if device else None

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length > 0 else {}
        return body if isinstance(body, dict) else {}

    def _job(self, job_id: str) -> Job | None:
        try:
            return self.server.store.get(job_id)
        except (LookupError, AmbiguousId):
            return None

    def _when_values(self) -> list[str]:
        """The `when` list of a reschedule's JSON body; ValueError when there is no such thing."""
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("a reschedule takes a JSON body")
        body = json.loads(self.rfile.read(length))
        when = body.get("when") if isinstance(body, dict) else None
        if not when or not isinstance(when, list) or not all(isinstance(value, str) for value in when):
            raise ValueError('a reschedule takes {"when": ["free" or "idle:<duration>" or "at:<time>", ...]}')
        return when

    def _pair(self) -> None:
        """A new device trades a pairing code, which needs no key, for a key of its own."""
        try:
            body = self._body()
        except ValueError:
            return self._json(400, {"error": 'pairing takes {"code": "123456", "name": "Phone"}'})
        paired = self.server.devices.pair(str(body.get("code", "")), clean_name(body.get("name", "")))
        if paired is None:
            return self._json(403, {"error": "That code is wrong or has expired. Get a new one and try again."})
        device, key = paired
        self.server.last_request = time.time()
        self._json(200, {"key": key, "device": device_json(device)})

    def _order(self) -> None:
        """Sets which waiting job goes first, and puts the queue in that order."""
        try:
            order = self._body().get("order")
        except ValueError:
            order = None
        if order not in ORDERS:
            return self._json(400, {"error": f'the order takes {{"order": "{ORDERS[0]}" or "{ORDERS[1]}"}}'})
        try:
            save_order(self.server.home, order)
        except ConfigError as error:
            return self._json(409, {"ok": False, "message": str(error)})
        self.server.store.reorder(order)
        self._json(200, {"ok": True, "message": "reordered"})

    def _stop(self, job: Job) -> None:
        """Asks the daemon to kill a running job; the page sees it end at its next look."""
        store = self.server.store
        daemon = self.server.daemon_status() if self.server.daemon_status else read_status(self.server.home)
        if daemon is None:
            return self._json(409, {"ok": False, "message": f"no daemon is running to stop {job.short_id}"})
        ok = store.request_stop(job.id, "stopped from the UI")
        message = "stopping" if ok else refused(job, store.state_of(job.id), "a running job can be stopped")
        self._json(200 if ok else 409, {"ok": ok, "message": message})

    def _reschedule(self, job: Job) -> None:
        store = self.server.store
        try:
            idle_seconds, not_before = parse_when(self._when_values(), utc_now())
        except ValueError as error:
            return self._json(400, {"error": str(error)})
        ok = store.reschedule(job.id, idle_seconds=idle_seconds, not_before=not_before)
        message = "rescheduled" if ok else refused(
            job, store.state_of(job.id), "a job that has not started can be rescheduled")
        self._json(200 if ok else 409, {"ok": ok, "message": message})

    def _answer(self, handle) -> None:
        # An error answers 500 rather than dropping the connection, which the
        # page would take for the server being gone.
        try:
            handle()
        except Exception:
            log.exception("UI request %s %s failed", self.command, self.path)
            try:
                self._json(500, {"error": "the UI server hit an error; see the daemon log"})
            except OSError:
                pass

    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    def _get(self) -> None:
        if not self._host_ok():
            return self._refuse()
        url = urlparse(self.path)
        # The page holds no data: the key rides in its URL's fragment, which
        # the browser never sends, or comes from pairing; the page remembers
        # it in the browser, and every API call carries it as a header.
        if url.path == "/":
            return self._send(200, self.server.page, "text/html; charset=utf-8")
        caller = self._caller()
        if caller is None:
            return self._refuse()
        self.server.last_request = time.time()
        if url.path == "/api/state":
            return self._json(200, state_json(self.server.store, self.server.home, self.server.daemon_status))
        if url.path == "/api/devices":
            return self._json(200, {"you": caller, "devices": [device_json(device)
                                                               for device in self.server.devices.list()]})
        match = JOB_PATH.match(url.path)
        if match and match.group(2) == "log":
            job = self._job(match.group(1))
            if job is None:
                return self._json(404, {"error": "no such job"})
            start = int(parse_qs(url.query).get("from", ["-1"])[0])
            return self._json(200, read_log(job, start))
        self._json(404, {"error": "not found"})

    def _post(self) -> None:
        if not self._host_ok() or not self._origin_ok():
            return self._refuse()
        path = urlparse(self.path).path
        if path == "/api/pair":
            return self._pair()
        if self._caller() is None:
            return self._refuse()
        self.server.last_request = time.time()
        if path == "/api/daemon/start":
            ok, message = start_daemon()
            return self._json(200 if ok else 409, {"ok": ok, "message": message})
        if path == "/api/order":
            return self._order()
        if path == "/api/devices/code":
            code = self.server.devices.new_code()
            return self._json(200, {"code": code.code, "expiresAt": _iso(code.expires_at)})
        device = DEVICE_PATH.match(path)
        if device:
            ok = self.server.devices.revoke(device.group(1))
            return self._json(200 if ok else 404, {"ok": ok, "message": "revoked" if ok else "no such device"})
        match = JOB_PATH.match(path)
        if not match or match.group(2) == "log":
            return self._json(404, {"error": "not found"})
        job = self._job(match.group(1))
        if job is None:
            return self._json(404, {"error": "no such job"})
        action = match.group(2)
        store = self.server.store
        if action == "reschedule":
            return self._reschedule(job)
        if action == "stop":
            return self._stop(job)
        if action == "cancel":
            ok = store.cancel(job.id, "cancelled from the UI")
            message = "cancelled" if ok else f"{job.short_id} is {job.state}; only a job that has not started can be cancelled"
        elif action == "pause":
            ok = store.pause(job.id)
            message = "paused" if ok else refused(job, store.state_of(job.id), "a queued job can be paused")
        elif action == "resume":
            ok = store.resume(job.id)
            message = "resumed" if ok else refused(job, store.state_of(job.id), "a paused job can be resumed")
        else:
            ok = store.move(job.id, action)
            message = "moved" if ok else f"{job.short_id} cannot move {action}"
        self._json(200 if ok else 409, {"ok": ok, "message": message})


# -- running it -----------------------------------------------------------

def _ui_file(home: Path) -> Path:
    return home / UI_FILENAME


def running_ui(home: Path) -> str | None:
    """The URL of a UI server already running, if there is one."""
    try:
        info = json.loads(_ui_file(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info["url"] if pid_alive(info.get("pid", 0)) else None


def start_in_daemon(store: Store, home: Path, daemon_status) -> Server:
    """Serves the page from a thread of the daemon, for as long as it runs."""
    server = Server(store, home, ui_token(home), port=UI_PORT, daemon_status=daemon_status)
    _ui_file(home).write_text(json.dumps({"url": server.url, "pid": os.getpid()}), encoding="utf-8")
    threading.Thread(target=server.serve_forever, name="gpuq-ui", daemon=True).start()
    return server


def stop_in_daemon(server: Server, home: Path) -> None:
    server.shutdown()
    server.server_close()
    try:
        if json.loads(_ui_file(home).read_text(encoding="utf-8")).get("pid") == os.getpid():
            _ui_file(home).unlink()
    except (OSError, ValueError):
        pass


def serve_ui(*, exit_when_idle: bool) -> int:
    """The page without a daemon: it shows that the daemon is down and can start it."""
    home = gpuq_home()
    server = Server(Store(home), home, ui_token(home), port=UI_PORT)
    _ui_file(home).write_text(json.dumps({"url": server.url, "pid": os.getpid()}), encoding="utf-8")

    def watch_idle() -> None:
        while time.time() - server.last_request < IDLE_EXIT_SECONDS:
            time.sleep(5)
        server.shutdown()

    if exit_when_idle:
        threading.Thread(target=watch_idle, daemon=True).start()
    else:
        print(f"gpuq UI at {server.url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _ui_file(home).unlink(missing_ok=True)
    return 0


def open_ui(*, foreground: bool) -> int:
    home = gpuq_home()
    if foreground:
        return serve_ui(exit_when_idle=False)
    url = running_ui(home)
    if url is None:
        pythonw = Path(sys.executable).with_name("pythonw.exe")
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(
            [str(pythonw if pythonw.exists() else sys.executable), "-m", "gpuq", "ui", "--serve"],
            # -m looks in the current folder first: from here it finds this same code.
            cwd=Path(__file__).resolve().parent.parent,
            creationflags=flags,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 10
        while url is None and time.time() < deadline:
            time.sleep(0.2)
            url = running_ui(home)
        if url is None:
            print("gpuq ui: the UI server did not start", file=sys.stderr)
            return 1
    webbrowser.open(url)
    print(url)
    return 0
