"""The model helper (tools/model-helper/continuo_model_helper.py) for its tests: loaded from this checkout, a running serve
on a free port of 127.0.0.1 in this process, Hugging Face's stand-in in its place (an opener, or a plain HTTP server for a
helper that runs as a process of its own), and a client that pairs and signs as Continuo does.

Nothing here reaches the network: the stand-ins answer the pinned addresses with made-up bytes, and the real source list
is used with only the size and sha256 of the files under test replaced.
"""
from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import hmac
import http.client
import http.server
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO / "tools" / "model-helper" / "continuo_model_helper.py"
LAUNCH = REPO / "tests" / "backend" / "model_helper_launch.py"
REAL_SOURCES = json.loads((REPO / "workflows" / "model-sources.json").read_text(encoding="utf-8"))
ENGINE = "http://192.0.2.10:8188"
LORA = "loras/krea2/krea2_general_edit_v2.safetensors"
VAE = "vae/qwen_image_vae.safetensors"
TEXT = "text_encoders/qwen_3_06b_base.safetensors"
GATED = "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors"
SIZE = 300_000


def load_helper(name: str = "continuo_model_helper_test"):  # noqa: ANN201 - the module
    spec = importlib.util.spec_from_file_location(name, HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up(key: str, size: int = SIZE) -> bytes:
    seed = hashlib.sha256(key.encode()).digest()
    return (seed * (size // len(seed) + 1))[:size]


def nonce() -> str:
    return base64.urlsafe_b64encode(os.urandom(16)).rstrip(b"=").decode("ascii")


def mac(key: bytes, text: bytes) -> str:
    return hmac.new(key, text, hashlib.sha256).hexdigest()


class Hub:
    """Hugging Face as fetch() sees it, in this process: the pinned address answers with the file's bytes (Range honoured
    unless ``ignore_range``). ``hold_after`` holds a body after that many bytes until ``release``; ``cut_after`` breaks the
    line after that many bytes of the next body."""

    def __init__(self) -> None:
        self.content: dict[str, bytes] = {}
        self.requests: list[dict] = []
        self.ignore_range = False
        self.hold_after: int | None = None
        self.cut_after: int | None = None
        self.held, self.release = threading.Event(), threading.Event()

    def open(self, request: urllib.request.Request, timeout: float | None = None):  # noqa: ANN201
        headers = {k.lower(): v for k, v in request.header_items()}
        self.requests.append({"url": request.full_url, "range": headers.get("range")})
        data, start, status, sent = self.content[request.full_url], 0, 200, {}
        if headers.get("range") and not self.ignore_range:
            start, status = int(headers["range"].split("=")[1].rstrip("-")), 206
            sent["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        cut, self.cut_after = self.cut_after, None
        return Response(data[start:], status, request.full_url.replace("huggingface.co", "cas-bridge.xethub.hf.co"), self, sent, cut)


class Response:
    def __init__(self, data: bytes, status: int, url: str, hub: Hub, headers: dict, cut: int | None) -> None:
        self.data, self.status, self.url, self.hub, self.headers, self.cut, self.sent = data, status, url, hub, headers, cut, 0

    def read1(self, size: int = -1) -> bytes:
        if self.hub.hold_after is not None and self.sent >= self.hub.hold_after:
            self.hub.held.set()
            self.hub.release.wait(20)
            self.hub.hold_after = None
        if self.cut is not None and self.sent >= self.cut:
            raise ConnectionResetError(104, "Connection reset by peer")
        chunk = self.data[self.sent:self.sent + min(size if size > 0 else len(self.data), 65536)]
        self.sent += len(chunk)
        return chunk

    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *exc) -> bool:
        return False


class HubServer:
    """Hugging Face's stand-in as a plain HTTP server on 127.0.0.1, for a helper that runs as a process of its own
    (tests/backend/model_helper_launch.py sends its requests here). ``hold_after`` holds a body after that many bytes
    until ``release`` is set, then sends the rest."""

    def __init__(self) -> None:
        self.content: dict[str, bytes] = {}
        self.requests: list[dict] = []
        self.hold_after: int | None = None
        self.held, self.release = threading.Event(), threading.Event()
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                hub.requests.append({"path": self.path, "range": self.headers.get("Range")})
                data, start = hub.content[self.path], 0
                if self.headers.get("Range"):
                    start = int(self.headers["Range"].split("=")[1].rstrip("-"))
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                body = data[start:]
                if hub.hold_after is not None and start < hub.hold_after:
                    self.wfile.write(body[:hub.hold_after - start])
                    self.wfile.flush()
                    hub.held.set()
                    hub.release.wait(30)
                    body = body[hub.hold_after - start:]
                try:
                    self.wfile.write(body)
                except OSError:  # the helper was killed meanwhile
                    pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


class Client:
    """Continuo's side of the protocol: hello, a signed session, signed calls with their seq, every answer's signature
    checked (``signed`` in each result)."""

    def __init__(self, port: int, name: str, key: str, engine: str = ENGINE, catalog: str = "0" * 64) -> None:
        self.port, self.name, self.key, self.engine, self.catalog = port, name, key.encode("ascii"), engine, catalog
        self.sid: str | None = None
        self.seq, self.skey, self.answers = 1, b"", []

    sent = 0  # requests of every client, for the test of one console line per request

    def send(self, method: str, path: str, body: bytes = b"", headers: dict | None = None) -> tuple[int, bytes, dict]:
        Client.sent += 1
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            connection.request(method, path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            body = response.read()
            self.answers.append(body)
            return response.status, body, {k.lower(): v for k, v in response.getheaders()}
        finally:
            connection.close()

    def hello(self) -> str:
        status, body, _headers = self.send("GET", "/v1/hello")
        assert status == 200, body
        return json.loads(body)["challenge"]

    def session(self, replaces: str | None = None, engine: str | None = None, challenge: str | None = None,
                key: bytes | None = None, **extra) -> tuple[int, dict, bool]:
        challenge = challenge or self.hello()
        doc = {"client": self.name, "challenge": challenge, "client_nonce": nonce(), "catalog_sha256": self.catalog,
               "engine": engine or self.engine, **({"replaces": replaces} if replaces else {}), **extra}
        body = json.dumps(doc).encode("utf-8")
        status, answer, headers = self.send("POST", "/v1/session", body, {"X-CMH-Signature": mac(key or self.key, b"POST /v1/session\n" + body)})
        signed = hmac.compare_digest(headers.get("x-cmh-signature", ""), mac(self.key, f"{status}\n".encode() + answer))
        out = json.loads(answer)
        if status == 200 and signed:
            self.sid, self.seq = out["session"], out["next_seq"]
            self.skey = hmac.new(self.key, f"session\n{challenge}\n{doc['client_nonce']}".encode(), hashlib.sha256).digest()
        return status, out, signed

    def call(self, method: str, path: str, doc: dict | None = None, seq: int | None = None, sid: str | None = None) -> tuple[int, dict, bool]:
        body = b"" if doc is None else json.dumps(doc).encode("utf-8")
        seq = self.seq if seq is None else seq
        sig = mac(self.skey, f"{method} {path}\n{seq}\n".encode() + body)
        status, answer, headers = self.send(method, path, body, {"X-CMH-Session": sid or self.sid or "", "X-CMH-Seq": str(seq), "X-CMH-Signature": sig})
        self.seq = max(self.seq, seq + 1)
        signed = hmac.compare_digest(headers.get("x-cmh-signature", ""), mac(self.skey, f"{status}\n{seq}\n".encode() + answer))
        return status, json.loads(answer), signed

    def check(self, *items: dict) -> dict:
        status, out, signed = self.call("POST", "/v1/check", {"files": list(items)})
        assert (status, signed) == (200, True), (status, out)
        return out

    def start(self, item: dict, start_id: str | None = None) -> tuple[int, dict, bool]:
        self.last_start_id = start_id or nonce()
        return self.call("POST", "/v1/downloads", {**item, "start_id": self.last_start_id})

    def status(self, job: str) -> tuple[int, dict, bool]:
        return self.call("GET", f"/v1/downloads/{job}")

    def stop(self, job: str) -> tuple[int, dict, bool]:
        return self.call("POST", f"/v1/downloads/{job}/stop")

    def wait(self, job: str, timeout: float = 30) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, out, signed = self.status(job)
            assert (status, signed) == (200, True), (status, out)
            if out["state"] not in ("running", "stopping"):
                return out
            time.sleep(0.03)
        raise AssertionError(f"job {job} did not end")


def snapshot(folder: Path) -> dict:
    """Every name below ``folder`` (links not followed) with what it is: a file's size and sha256, a link's target."""
    out = {}
    for root, dirs, files in os.walk(folder):
        for name in [*dirs, *files]:
            path = Path(root) / name
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode):
                out[path.relative_to(folder).as_posix()] = ("link", os.readlink(path))
            elif stat.S_ISDIR(info.st_mode):
                out[path.relative_to(folder).as_posix()] = ("dir",)
            else:
                out[path.relative_to(folder).as_posix()] = ("file", info.st_size, hashlib.sha256(path.read_bytes()).hexdigest())
    return out


class HelperCase(unittest.TestCase):
    """A models folder with ComfyUI's kind folders, a state folder, the real source list with made-up bytes for the files
    under test, and helpers to pair, serve and stop."""

    H = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.H = load_helper()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.models = self.tmp / "models"
        for folder in ("diffusion_models", "text_encoders", "vae", "loras", "checkpoints"):
            (self.models / folder).mkdir(parents=True)
        self.state = self.tmp / "state"
        self.sources = copy.deepcopy(REAL_SOURCES)
        self.hub = Hub()
        self.data = {key: self.serve_file(key) for key in (LORA, VAE, TEXT, GATED)}
        self.console: list[str] = []
        self.fetch = self.H.load_fetch()
        self.running: list = []
        self.addCleanup(self.stop_all)

    def serve_file(self, key: str, size: int = SIZE) -> bytes:
        data = made_up(key, size)
        self.sources["models"][key].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.hub.content[self.sources["models"][key]["url"]] = data
        return data

    def item(self, key: str, **changes) -> dict:
        entry = self.sources["models"][key]
        return {"file": key, "sha256": entry["sha256"], "bytes": entry["bytes"], **changes}

    def dest(self, key: str) -> Path:
        entry = self.sources["models"][key]
        return self.models.joinpath(entry["folder"], *entry["name"].split("/"))

    def pair(self, name: str = "workstation") -> str:
        return self.H.pair(self.state, name, self.fetch, say=self.console.append)

    def serve(self, max_bytes: int | None = None, models: Path | None = None, look: bool = True):  # noqa: ANN201 - the Helper
        """A serve as the command starts it (start_serve: models check, serve.lock, the source list), with this test's
        source list and Hugging Face's stand-in, its requests answered on a thread; the pairing file read every LOOK_S."""
        args = type("Args", (), {"models": str(models or self.models), "state": str(self.state), "port": 0,
                                 "max_bytes": max_bytes or self.H.DEFAULT_MAX_BYTES})()
        with mock.patch.object(self.H, "load_catalog", return_value=copy.deepcopy(self.sources)), \
                mock.patch.object(self.H, "load_fetch", return_value=self.fetch):
            server, helper, lock = self.H.start_serve(args, say=self.console.append)
        stop = threading.Event()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        if look:
            threading.Thread(target=lambda: [helper.look() for _ in iter(lambda: stop.wait(self.H.LOOK_S), True)], daemon=True).start()
        self.running.append((server, helper, lock, stop))
        self.port = server.server_address[1]
        return helper

    def stop_serve(self, helper) -> None:  # noqa: ANN001
        for entry in [e for e in self.running if e[1] is helper]:
            server, _helper, lock, stop = entry
            self.running.remove(entry)
            stop.set()
            self.hub.release.set()
            with helper.lock:
                active = list(helper.active)
            for job in active:
                job.stop.set()
                job.ended.wait(30)
            server.shutdown()
            server.server_close()
            os.close(lock)

    def stop_all(self) -> None:
        for entry in list(self.running):
            self.stop_serve(entry[1])

    def stand_in(self) -> tuple:
        """Hugging Face's stand-in for a helper process, this test's source list in a file, and a pairing key."""
        stand_in = HubServer()
        self.addCleanup(stand_in.close)
        stand_in.content[self.sources["models"][LORA]["url"].split("huggingface.co", 1)[1]] = self.data[LORA]
        sources = self.tmp / "sources.json"
        sources.write_text(json.dumps(self.sources), encoding="utf-8")
        return stand_in, sources, self.pair()

    def launched(self, stand_in: HubServer, sources: Path, hard_links: bool, open_files: int | None = None) -> subprocess.Popen:
        """serve as a process of its own (tests/backend/model_helper_launch.py); ``open_files`` lowers its limit of open
        files (POSIX). Its console lines gather in ``.lines``; the port is ``self.port``."""
        env = {**os.environ, **({"CMH_TEST_OPEN_FILES": str(open_files)} if open_files else {})}
        process = subprocess.Popen([sys.executable, "-u", str(LAUNCH), str(stand_in.port), str(sources), "1" if hard_links else "0", "serve",
                                    "--models", str(self.models), "--state", str(self.state), "--port", "0"],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in process.stdout:
            if line.strip().startswith("listens"):
                self.port = int(line.split()[1].split(":")[1])
                process.lines = [line]
                process.drain = threading.Thread(target=lambda: process.lines.extend(process.stdout), daemon=True)
                process.drain.start()
                return process
        process.wait(10)
        raise AssertionError("the helper did not start")

    @staticmethod
    def ended(process: subprocess.Popen) -> None:
        process.wait(20)
        process.drain.join(10)
        process.stdout.close()

    def client(self, name: str = "workstation", key: str | None = None, session: bool = True, **kwargs) -> Client:
        client = Client(self.port, name, key or self.pair(name), **kwargs)
        if session:
            status, out, signed = client.session()
            self.assertEqual((status, signed), (200, True), out)
        return client

    @contextlib.contextmanager
    def opened(self):  # noqa: ANN201
        """Hugging Face's stand-in in place of the network, for the helper's fetch()."""
        with mock.patch.object(self.fetch, "opener", return_value=self.hub):
            yield

    def no_hard_links(self, stack: contextlib.ExitStack) -> None:
        stack.enter_context(mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "Operation not permitted")))

    @contextlib.contextmanager
    def way(self, hard_links: bool):  # noqa: ANN201
        """One way of putting a file in place: with hard links, or with os.link failing (then a move that never replaces)."""
        with self.subTest(hard_links=hard_links), contextlib.ExitStack() as stack:
            if not hard_links:
                self.no_hard_links(stack)
            yield

    def wait_until(self, what, timeout: float = 20) -> None:  # noqa: ANN001
        deadline = time.monotonic() + timeout
        while not what():
            if time.monotonic() > deadline:
                raise AssertionError("waited in vain")
            time.sleep(0.02)

    def assert_kept(self, before: dict, after: dict, made: tuple = ()) -> None:
        """No name that was there before is gone or changed; a new name is one of ``made`` (relative paths)."""
        self.assertEqual({k: v for k, v in after.items() if k in before}, before)
        self.assertEqual(sorted(k for k in after if k not in before and k not in made), [])
