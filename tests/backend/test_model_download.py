"""Loading a model's missing files from the Image picker when ComfyUI runs on this computer.

Continuo fetches each file itself: only from its pinned address in workflows/model-sources.json, into ComfyUI's models
folder (subfolders included), never under the final name before the size and sha256 on record are matched, never over
a file that is there, resumed after an interruption. The page names a family and file keys, never an address; an
agent call never starts a download.

The routes and the download line run for real against a temporary models folder. The engine is a stand-in that lists
that folder as ComfyUI does (GET /experiment/models/<folder>); Hugging Face is a stand-in opener that serves made-up
bytes for the pinned addresses, with Range, redirects and failures where a test asks for them. The real model catalog
and model-sources file are used; only the size and sha256 of the files under test are replaced by the made-up bytes.
"""
from __future__ import annotations

import asyncio
import builtins
import contextlib
import copy
import errno
import hashlib
import io
import json
import ntpath
import os
import posixpath
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import namedtuple
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api

HERE = "http://127.0.0.1:8188"
ELSEWHERE = "http://192.0.2.10:8188"
ANIMA = ["diffusion_models/anima-turbo-v1.1.safetensors", "text_encoders/qwen_3_06b_base.safetensors", "vae/qwen_image_vae.safetensors"]
KREA_EDIT_LORA = "loras/krea2/krea2_general_edit_v2.safetensors"
GATED = "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors"
REAL_SOURCES = json.loads((Path(__file__).resolve().parents[2] / "workflows" / "model-sources.json").read_text(encoding="utf-8"))
PART = ".continuo-part"
LOADERS = {"UNETLoader": ("unet_name", "diffusion_models"), "CLIPLoader": ("clip_name", "text_encoders"),
           "VAELoader": ("vae_name", "vae"), "LoraLoader": ("lora_name", "loras")}


def comfy_folder_paths(models: Path) -> dict:
    """GET /internal/folder_paths of a ComfyUI whose models folder is ``models`` (ComfyUI 0.45.1's folder_paths.py: two
    folders for diffusion_models and text_encoders, the custom nodes beside the models folder)."""
    two = {"diffusion_models": ("unet", "diffusion_models"), "text_encoders": ("text_encoders", "clip")}
    out = {kind: [str(models / sub) for sub in two.get(kind, (kind,))]
           for kind in ("checkpoints", "loras", "vae", "text_encoders", "diffusion_models", "model_patches", "upscale_models")}
    out["custom_nodes"] = [str(models.parent / "custom_nodes")]
    return out


def made_up(key: str, size: int = 300_000) -> bytes:
    seed = hashlib.sha256(key.encode()).digest()
    return (seed * (size // len(seed) + 1))[:size]


class FakeHub:
    """Hugging Face as the download sees it: the pinned address answers with the file's bytes (Range honoured unless
    told otherwise); a test can hold a download half-way, change the bytes, or answer with an error."""

    def __init__(self) -> None:
        self.content: dict[str, bytes] = {}
        self.requests: list[dict] = []
        self.ignore_range = False
        self.status: dict[str, int] = {}
        self.final_url: dict[str, str] = {}
        self.hold_after: int | None = None
        self.held = threading.Event()
        self.release = threading.Event()
        self.range_start: int | None = None  # a 206 that starts elsewhere than asked for

    def open(self, request: urllib.request.Request, timeout: float | None = None):
        url = request.full_url
        headers = {k.lower(): v for k, v in request.header_items()}
        self.requests.append({"url": url, "range": headers.get("range")})
        if url in self.status:
            raise urllib.error.HTTPError(url, self.status[url], "refused", {}, io.BytesIO(b""))
        data = self.content[url]
        start = 0
        status = 200
        sent: dict[str, str] = {}
        if headers.get("range") and not self.ignore_range:
            start = int(headers["range"].split("=")[1].rstrip("-")) if self.range_start is None else self.range_start
            status = 206
            sent["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        return FakeResponse(data[start:], status, self.final_url.get(url, url.replace("huggingface.co", "cas-bridge.xethub.hf.co")), self, sent)


class FakeResponse:
    def __init__(self, data: bytes, status: int, url: str, hub: FakeHub, headers: dict | None = None) -> None:
        self.data, self.status, self.url, self.hub, self.sent = data, status, url, hub, 0
        self.headers = headers or {}

    def read1(self, size: int = -1) -> bytes:
        """What has arrived, up to 64 KiB (a socket's worth), as http.client's read1 gives it."""
        if self.hub.hold_after is not None and self.sent >= self.hub.hold_after:
            self.hub.held.set()
            self.hub.release.wait(10)
            self.hub.hold_after = None
        size = min(size if size > 0 else len(self.data), 65536)
        chunk = self.data[self.sent:self.sent + size]
        self.sent += len(chunk)
        return chunk

    def read(self, size: int = -1) -> bytes:
        """As http.client's read: blocks until ``size`` bytes or the end, so a large block hides the progress."""
        out = b""
        while (size < 0 or len(out) < size) and (chunk := self.read1(size - len(out) if size > 0 else -1)):
            out += chunk
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeEngine:
    """ComfyUI on this computer as far as the routes see it: it lists the models folder (names with subfolders, sizes),
    names the folders it reads per kind as GET /internal/folder_paths does (``folders``; None: an engine without that
    route), answers /object_info and /system_stats."""

    def __init__(self, api, models: Path) -> None:
        self.api, self.models = api, models
        self.reachable = True
        self.absent_classes: set[str] = set()
        self.folders: dict | None = comfy_folder_paths(models)

    def error(self, status: int | None):
        cls = self.api._comfy_client_module.ComfyClientError
        return cls("ComfyUI HTTP %s" % status if status else "ComfyUI unreachable", reason_code="unreachable", http_status=status)

    def install(self, test: unittest.TestCase) -> None:
        engine = self
        client = self.api._comfy_client_module.ComfyUIClient

        def listed(folder):
            root = engine.models / folder
            if root.resolve().parent != engine.models.resolve():  # a folder kind is a folder of models, never C:/Windows
                return []
            return [{"name": p.relative_to(root).as_posix(), "pathIndex": 0, "size": p.stat().st_size}
                    for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in (".safetensors", ".sft", ".gguf", ".pth", ".bin")]

        async def system_stats(_self):
            if not engine.reachable:
                raise engine.error(None)
            return {"system": {"comfyui_version": "0.45.1"}, "devices": []}

        async def object_info(_self, class_type):
            if not engine.reachable:
                raise engine.error(None)
            if class_type in engine.absent_classes:
                return {}
            if class_type in LOADERS:  # a loader's options are the files of its folder, as ComfyUI lists them
                field, folder = LOADERS[class_type]
                return {class_type: {"input": {"required": {field: [[row["name"] for row in listed(folder)], {}]}}, "output": []}}
            return {class_type: {"input": {"required": {}}, "output": []}}

        async def model_files(_self, folder):
            if not engine.reachable:
                raise engine.error(None)
            return listed(folder)

        async def models(_self, folder):
            if not engine.reachable:
                raise engine.error(None)
            return [row["name"] for row in listed(folder)]

        async def folder_paths(_self):
            if not engine.reachable:
                raise engine.error(None)
            if engine.folders is None:
                raise engine.error(404)
            return engine.folders

        for name, fn in (("system_stats", system_stats), ("object_info", object_info), ("model_files", model_files), ("models", models),
                         ("folder_paths", folder_paths)):
            patch = mock.patch.object(client, name, fn, create=True)
            patch.start()
            test.addCleanup(patch.stop)


class PathWatch:
    """For one test, these calls that hand a path to the system: os.stat, lstat, open, scandir, listdir, access, mkdir,
    readlink and statvfs, os.path's isdir, isfile, exists, lexists, islink, ismount, isjunction, samefile and realpath,
    shutil.disk_usage and open (builtins and io; Path.open, read_text and write_text go through it), where the system has
    them. A call naming a folder the engine named (as named, in Windows' long form or normalized, or a path below it), or
    any path that starts with \\\\ or //, is recorded and never reaches the system, unless it is one of ``ours`` or below
    it: the questions answer False, realpath the path as given, the others raise PermissionError."""

    QUESTIONS = ("isdir", "isfile", "exists", "lexists", "islink", "ismount", "isjunction", "access")

    CALLS = ((os, ("stat", "lstat", "open", "scandir", "listdir", "access", "mkdir", "readlink", "statvfs")),
             (os.path, ("isdir", "isfile", "exists", "lexists", "islink", "ismount", "isjunction", "samefile", "realpath")),
             (shutil, ("disk_usage",)), (builtins, ("open",)), (io, ("open",)))

    def __init__(self, test: unittest.TestCase, named: list[str], ours: list[Path]) -> None:
        self.seen: list[tuple[str, str]] = []
        self.named = {self.key(text) for text in named}
        self.ours = {self.key(text) for path in ours for text in (os.path.abspath(path), os.path.realpath(path))}
        for module, names in self.CALLS:
            for name in [name for name in names if hasattr(module, name)]:
                patch = mock.patch.object(module, name, self.watched(name, getattr(module, name)))
                patch.start()
                test.addCleanup(patch.stop)

    @staticmethod
    def key(text: str) -> str:
        if text.startswith("\\\\?\\UNC\\"):
            text = "\\\\" + text[8:]
        elif text.startswith("\\\\?\\"):
            text = text[4:]
        return os.path.normcase(os.path.normpath(text)) if text else text

    @staticmethod
    def below(key: str, keys: set[str]) -> bool:
        return any(key == other or key.startswith(other.rstrip("\\/") + os.sep) for other in keys)

    def watched(self, name: str, real):
        def call(*args, **kwargs):
            given = [*(args[:2] if name == "samefile" else args[:1]), *(kwargs[k] for k in ("path", "file", "f1", "f2") if k in kwargs)]
            for path in given:
                text = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else None
                if text:
                    key = self.key(text)
                    if (key.startswith(("\\\\", "//")) or self.below(key, self.named)) and not self.below(key, self.ours):
                        self.seen.append((name, text))
                        if name in self.QUESTIONS:
                            return False
                        if name == "realpath":
                            return text
                        raise PermissionError(13, "a folder the engine named was handed to the system", text)
            return real(*args, **kwargs)
        return call


def folder_link(link: Path, target: Path) -> None:
    """A link to a folder: a junction on Windows (no privilege needed), a symbolic link elsewhere."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


class ModelDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.models = self.tmp / "models"
        for folder in ("diffusion_models", "text_encoders", "vae", "loras", "model_patches"):
            (self.models / folder).mkdir(parents=True)
        self.sources = copy.deepcopy(REAL_SOURCES)
        self.hub = FakeHub()
        for key in [*ANIMA, KREA_EDIT_LORA, GATED]:
            self.serve(key)
        sources_path = self.tmp / "model-sources.json"
        sources_path.write_text(json.dumps(self.sources), encoding="utf-8")
        self.state = self.tmp / "model-downloads.json"
        patches = [mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": HERE, "FILM_SUITE_COMFY_MODELS": str(self.models)}),
                   mock.patch.object(self.api, "_MODEL_SOURCES_PATH", sources_path),
                   mock.patch.object(self.api, "_model_download_state_path", return_value=self.state),
                   mock.patch.object(self.api._dl_fetch, "opener", return_value=self.hub)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        readiness = self.api._image_readiness_module()
        readiness._CACHE.clear()
        self.addCleanup(readiness._CACHE.clear)
        self.addCleanup(self.settle)
        self.addCleanup(self.drop_engine_lists)
        self.engine = FakeEngine(self.api, self.models)
        self.engine.install(self)
        # Anima's VAE is shared with other families: it is on the engine, the other two files are not.
        self.place(ANIMA[2])
        self.app = FastAPI()
        self.app.include_router(self.api.router)

    def drop_engine_lists(self) -> None:
        self.api._image_engine_lists_drop(self.api._IMAGE_ENGINE_LISTS_FROM["origin"])
        self.api._IMAGE_ENGINE_LISTS_FROM["origin"] = None

    def serve(self, key: str, size: int = 300_000) -> bytes:
        data = made_up(key, size)
        entry = self.sources["models"][key]
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.hub.content[entry["url"]] = data
        return data

    def place(self, key: str, data: bytes | None = None) -> Path:
        entry = self.sources["models"][key]
        path = self.models / entry["folder"] / entry["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.hub.content[entry["url"]] if data is None else data)
        return path

    def dest(self, key: str) -> Path:
        entry = self.sources["models"][key]
        return self.models / entry["folder"] / entry["name"]

    def settle(self) -> None:
        self.hub.release.set()
        deadline = time.time() + 20
        while self.api._DL_LINE["thread"] is not None and time.time() < deadline:
            time.sleep(0.02)
        self.api._DL_LINE["waiting"].clear()

    def call(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> httpx.Response:
        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                return await c.request(method, path, json=body, params=params)
        return asyncio.run(run())

    def plan(self) -> dict:
        response = self.call("GET", "/models/download", params={"plan": "1"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def start(self, family: str, files: list[str]) -> httpx.Response:
        return self.call("POST", "/models/download/start", {"family": family, "files": files})

    def finish(self, timeout: float = 20) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            tasks = self.call("GET", "/models/download").json()["tasks"]
            if not any(task["state"] in ("waiting", "running") for task in tasks.values()):
                return tasks
            time.sleep(0.05)
        self.fail("the downloads did not end")

    # --- what the page is told -----------------------------------------------------------------------------------
    def test_the_plan_names_each_missing_file_with_size_licence_and_this_computer(self) -> None:
        answer = self.plan()
        self.assertEqual((answer["engine"]["on"], answer["check"]), ("this computer", "sha256"))
        self.assertEqual(answer["families"]["anima"]["missing"], ANIMA[:2])
        for key in ANIMA[:2]:
            row, entry = answer["files"][key], self.sources["models"][key]
            self.assertEqual((row["name"], row["folder"], row["bytes"], row["license"], row["state"], row["can"], row["why"]),
                             (entry["name"], entry["folder"], entry["bytes"], entry["license"], "missing", True, None))
            self.assertNotIn("url", row)  # the page never gets an address it could send back

    def test_a_subfolder_file_can_be_loaded_and_a_gated_file_stays_by_hand(self) -> None:
        answer = self.plan()
        self.assertTrue(answer["files"][KREA_EDIT_LORA]["can"], answer["files"][KREA_EDIT_LORA])
        gated = answer["files"][GATED]
        self.assertEqual((gated["can"], gated["why"]["code"]), (False, "gated"))
        self.assertEqual(gated["url"], self.sources["models"][GATED]["url"])  # by hand: the pinned address to copy
        response = self.start("flux3_klein", [GATED])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["started"], [])
        self.assertEqual(self.hub.requests, [])

    def test_the_node_classes_the_engine_still_lacks_are_named(self) -> None:
        self.engine.absent_classes = {"Krea2EditGroundedEncode"}
        self.assertIn("Krea2EditGroundedEncode", self.plan()["families"]["krea2"]["nodes_missing"])

    # --- loading -------------------------------------------------------------------------------------------------
    def test_all_missing_files_arrive_checked_and_the_model_is_no_longer_missing(self) -> None:
        response = self.start("anima", ANIMA[:2])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["started"], ANIMA[:2])
        tasks = self.finish()
        for key in ANIMA[:2]:
            self.assertEqual((tasks[key]["state"], tasks[key]["checked"]), ("done", "sha256"), tasks[key])
            entry = self.sources["models"][key]
            self.assertEqual(self.dest(key).read_bytes(), self.hub.content[entry["url"]])
            self.assertFalse(Path(str(self.dest(key)) + PART).exists())
        self.assertEqual([r["url"] for r in self.hub.requests], [self.sources["models"][k]["url"] for k in ANIMA[:2]])
        self.assertNotIn("anima", self.plan()["families"])

    def test_one_file_can_be_loaded_on_its_own(self) -> None:
        self.assertEqual(self.start("anima", [ANIMA[1]]).json()["started"], [ANIMA[1]])
        self.finish()
        self.assertTrue(self.dest(ANIMA[1]).is_file())
        self.assertFalse(self.dest(ANIMA[0]).exists())
        self.assertEqual(self.plan()["families"]["anima"]["missing"], [ANIMA[0]])

    def test_a_file_lands_in_its_subfolder(self) -> None:
        self.start("krea2", [KREA_EDIT_LORA])
        tasks = self.finish()
        self.assertEqual(tasks[KREA_EDIT_LORA]["state"], "done", tasks[KREA_EDIT_LORA])
        self.assertTrue((self.models / "loras" / "krea2" / "krea2_general_edit_v2.safetensors").is_file())

    def test_nothing_is_under_the_final_name_while_it_loads(self) -> None:
        self.hub.hold_after = 131072
        self.start("anima", [ANIMA[0]])
        self.assertTrue(self.hub.held.wait(10))
        self.assertFalse(self.dest(ANIMA[0]).exists())
        self.assertTrue(Path(str(self.dest(ANIMA[0])) + PART).is_file())
        running = self.call("GET", "/models/download").json()["tasks"][ANIMA[0]]
        self.assertEqual(running["state"], "running")
        self.assertGreaterEqual(running["done_bytes"], 131072)
        self.assertNotIn("dest", running)  # no path of this computer goes to the page
        self.hub.release.set()
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")

    def test_a_file_whose_sha256_differs_is_never_put_in_place(self) -> None:
        url = self.sources["models"][ANIMA[0]]["url"]
        self.hub.content[url] = bytes(reversed(self.hub.content[url]))  # same size, other bytes
        self.start("anima", [ANIMA[0]])
        task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task["code"]), ("failed", "sha256"), task)
        self.assertIn("sha256", task["reason"])
        self.assertFalse(self.dest(ANIMA[0]).exists())
        self.assertFalse(Path(str(self.dest(ANIMA[0])) + PART).exists())

    def test_another_file_of_that_name_is_never_replaced(self) -> None:
        path = self.place(ANIMA[0], b"not the pinned file")
        row = self.plan()["files"][ANIMA[0]]
        self.assertEqual((row["state"], row["can"], row["why"]["code"]), ("different", False, "different"))
        self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [])
        time.sleep(0.2)
        self.assertEqual(path.read_bytes(), b"not the pinned file")
        self.assertEqual(self.hub.requests, [])

    def test_another_file_of_that_name_is_named_with_both_sizes(self) -> None:
        # In the unit the page uses (amount); two sizes that would read the same once rounded, or lie within a thousandth
        # of each other across a unit, are given in bytes.
        for record, size, text in ((300_000, 150_000, "150 KB, 300 KB on record"), (300_000, 2_600_000, "3 MB, 300 KB on record"),
                                   (300_000, 300_001, "300001 bytes, 300000 bytes on record"),
                                   (1_000_000, 999_999, "999999 bytes, 1000000 bytes on record")):
            with self.subTest(size=size, record=record):
                self.serve(ANIMA[0], record)
                self.api._MODEL_SOURCES_PATH.write_text(json.dumps(self.sources), encoding="utf-8")
                self.place(ANIMA[0], b"x" * size)
                row = self.plan()["files"][ANIMA[0]]
                self.assertEqual((row["state"], row["why"]["code"], row["why"]["text"]),
                                 ("different", "different", f"The engine has another file of this name ({text})"), row)

    def test_a_file_that_appears_while_loading_is_kept_and_the_download_says_so(self) -> None:
        self.hub.hold_after = 131072
        self.start("anima", [ANIMA[0]])
        self.assertTrue(self.hub.held.wait(10))
        self.dest(ANIMA[0]).write_bytes(b"put there by hand")
        self.hub.release.set()
        task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task["code"]), ("failed", "exists"), task)
        self.assertEqual(self.dest(ANIMA[0]).read_bytes(), b"put there by hand")
        # The complete, checked download stays beside it, and the dialog names it: name, folder, size.
        part = Path(str(self.dest(ANIMA[0])) + PART)
        self.assertEqual(part.stat().st_size, 300_000)
        self.assertEqual(task["done_bytes"], 300_000)
        self.assertTrue(task["reason"].endswith(f". anima-turbo-v1.1.safetensors{PART} (300 KB) stayed beside it in {self.models / 'diffusion_models'}"),
                        task["reason"])
        row = self.plan()["files"][ANIMA[0]]  # the engine lists the other file: by hand, and the failure stays on the row
        self.assertEqual((row["state"], row["can"]), ("different", False))

    def test_an_interrupted_file_goes_on_from_its_part(self) -> None:
        data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
        part = Path(str(self.dest(ANIMA[0])) + PART)
        part.write_bytes(data[:100_000])
        self.assertEqual(self.plan()["files"][ANIMA[0]]["part_bytes"], 100_000)
        self.start("anima", [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.assertEqual(self.hub.requests[-1]["range"], "bytes=100000-")
        self.assertEqual(self.dest(ANIMA[0]).read_bytes(), data)

    def test_a_server_that_ignores_the_range_starts_the_part_over(self) -> None:
        data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
        Path(str(self.dest(ANIMA[0])) + PART).write_bytes(b"x" * 1000)
        self.hub.ignore_range = True
        self.start("anima", [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.assertEqual(self.dest(ANIMA[0]).read_bytes(), data)

    def test_a_resume_answered_from_another_point_starts_the_part_over_cleanly(self) -> None:
        data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
        part = Path(str(self.dest(ANIMA[0])) + PART)
        part.write_bytes(data[:100_000])
        self.hub.range_start = 50_000  # asked for bytes=100000-, sent from 50000 on
        self.start("anima", [ANIMA[0]])
        task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task.get("checked")), ("done", "sha256"), task)
        self.assertEqual([r["range"] for r in self.hub.requests], ["bytes=100000-", None])
        self.assertEqual(self.dest(ANIMA[0]).read_bytes(), data)
        self.assertFalse(part.exists())

    def test_stop_keeps_what_arrived_and_resume_goes_on_from_there(self) -> None:
        self.hub.hold_after = 131072
        self.start("anima", [ANIMA[0]])
        self.assertTrue(self.hub.held.wait(10))
        stop = self.call("POST", "/models/download/stop", {"files": [ANIMA[0]]})
        self.assertEqual(stop.status_code, 200, stop.text)
        self.hub.release.set()
        task = self.finish()[ANIMA[0]]
        self.assertEqual(task["state"], "stopped", task)
        self.assertFalse(self.dest(ANIMA[0]).exists())
        kept = Path(str(self.dest(ANIMA[0])) + PART).stat().st_size
        self.assertGreater(kept, 0)
        self.assertEqual(task["done_bytes"], kept)
        self.start("anima", [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.assertEqual(self.hub.requests[-1]["range"], f"bytes={kept}-")

    def test_while_a_kept_part_is_read_back_the_bytes_read_so_far_are_reported(self) -> None:
        data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
        Path(str(self.dest(ANIMA[0])) + PART).write_bytes(data[:200_000])
        real, seen, go = self.api._dl_fetch.fetch, threading.Event(), threading.Event()

        def held(*args, checking=None, **kwargs):
            def hold(count):
                checking(count)
                if count == 65536:
                    seen.set()
                    go.wait(10)
            return real(*args, checking=hold, **kwargs)

        with mock.patch.object(self.api._dl_fetch, "fetch", held), mock.patch.object(self.api._dl_fetch, "CHUNK_BYTES", 65536):
            self.start("anima", [ANIMA[0]])
            self.assertTrue(seen.wait(10))
            running = self.call("GET", "/models/download").json()["tasks"][ANIMA[0]]
            go.set()
            task = self.finish()[ANIMA[0]]
        self.assertEqual((running["state"], running["checking_bytes"], running["done_bytes"]), ("running", 65536, 0), running)
        self.assertEqual(task["state"], "done")
        self.assertNotIn("checking_bytes", task)

    def test_a_waiting_file_leaves_the_line_on_stop(self) -> None:
        self.hub.hold_after = 65536
        self.start("anima", ANIMA[:2])
        self.assertTrue(self.hub.held.wait(10))
        self.call("POST", "/models/download/stop", {"files": [ANIMA[1]]})
        self.hub.release.set()
        tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["state"], tasks[ANIMA[1]]["state"]), ("done", "stopped"))
        self.assertEqual([r["url"] for r in self.hub.requests], [self.sources["models"][ANIMA[0]]["url"]])

    def test_two_clicks_load_each_file_once(self) -> None:
        self.hub.hold_after = 65536

        async def both():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                body = {"family": "anima", "files": ANIMA[:2]}
                return await asyncio.gather(c.post("/models/download/start", json=body), c.post("/models/download/start", json=body))

        first, second = asyncio.run(both())
        self.assertEqual(sorted(first.json()["started"] + second.json()["started"]), sorted(ANIMA[:2]))
        self.hub.release.set()
        self.finish()
        self.assertEqual(sorted(r["url"] for r in self.hub.requests), sorted(self.sources["models"][k]["url"] for k in ANIMA[:2]))

    def test_refusals_of_hugging_face_are_plain_facts(self) -> None:
        url0, url1 = (self.sources["models"][k]["url"] for k in ANIMA[:2])
        self.hub.status.update({url0: 401, url1: 404})
        self.start("anima", ANIMA[:2])
        tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["code"], tasks[ANIMA[1]]["code"]), ("refused", "gone"))
        self.assertIn("HTTP 401", tasks[ANIMA[0]]["reason"])
        self.assertFalse(any(self.dest(k).exists() for k in ANIMA[:2]))

    def test_a_redirect_away_from_hugging_face_is_refused(self) -> None:
        url = self.sources["models"][ANIMA[0]]["url"]
        self.hub.final_url[url] = "https://files.example.net/blob"
        self.start("anima", [ANIMA[0]])
        task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task["code"]), ("failed", "redirect"), task)
        self.assertFalse(self.dest(ANIMA[0]).exists())
        handler = self.api._dl_fetch._HostRedirects()
        request = urllib.request.Request(url)
        with self.assertRaises(self.api._dl_fetch.FetchError):
            handler.redirect_request(request, None, 302, "Found", {}, "https://files.example.net/blob")
        self.assertIsNotNone(handler.redirect_request(request, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/x"))

    def test_too_little_disk_space_is_said_before_any_byte(self) -> None:
        usage = namedtuple("usage", "total used free")

        def filled_meanwhile(_path):  # room when the file was started, none when its turn came on the line
            line = threading.current_thread().name == "film-suite-model-download"
            return usage(10**12, 10**12, 1000 if line else 10**12)

        with mock.patch.object(self.api._dl_fetch.shutil, "disk_usage", filled_meanwhile):
            self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task["code"], task["reason"]),
                         ("failed", "disk_space", "The disk has 1 KB free; this file needs 300 KB more, and 268 MB stay free beside it"), task)
        self.assertEqual(self.hub.requests, [])

    def test_with_a_part_on_disk_the_space_check_counts_the_rest_and_keeps_the_part(self) -> None:
        # 100 000 of 300 000 bytes are on disk: the file needs 200 000 more. Too little room for that, or for the reserve
        # beside it, ends before any byte with the part on record; exactly the rest and the reserve, though not room for
        # the whole file, loads it.
        usage = namedtuple("usage", "total used free")
        data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
        part = Path(str(self.dest(ANIMA[0])) + PART)
        part.write_bytes(data[:100_000])
        free = {"line": 1000}

        def on_the_line(_path):  # the start's own check of the set sees room; the file's check on the line sees free["line"]
            line = threading.current_thread().name == "film-suite-model-download"
            return usage(10**12, 10**12, free["line"] if line else 10**12)

        with mock.patch.object(self.api._dl_fetch.shutil, "disk_usage", on_the_line):
            self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
            self.assertEqual((task["state"], task["code"], task["reason"], task["done_bytes"]),
                             ("failed", "disk_space", "The disk has 1 KB free; this file needs 200 KB more, and 268 MB stay free beside it", 100_000), task)
            self.assertEqual((part.stat().st_size, self.hub.requests), (100_000, []))
            free["line"] = 250_000  # room for the rest, not for the reserve beside it
            self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
            self.assertEqual((task["state"], task["reason"]),
                             ("failed", "The disk has 250 KB free; this file needs 200 KB more, and 268 MB stay free beside it"), task)
            free["line"] = self.api._dl_fetch.SPARE_BYTES + 200_000  # exactly the rest and the reserve
            self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task.get("checked")), ("done", "sha256"), task)
        self.assertEqual([r["range"] for r in self.hub.requests], ["bytes=100000-"])
        self.assertEqual(self.dest(ANIMA[0]).read_bytes(), data)

    def test_a_resume_that_ends_before_its_first_byte_keeps_the_part_on_record(self) -> None:
        # Whatever ends a resumed download before a new byte arrives, the part stays on disk and the page is told how much
        # (done_bytes: the row offers Resume, not Retry from nothing).
        entry = self.sources["models"][ANIMA[0]]
        data, url, fetch = self.hub.content[entry["url"]], entry["url"], self.api._dl_fetch
        part = Path(str(self.dest(ANIMA[0])) + PART)
        release = threading.Event()
        self.addCleanup(release.set)
        real_open = self.hub.open

        def asked(request) -> None:
            self.hub.requests.append({"url": request.full_url, "range": dict(request.header_items()).get("Range")})

        def silent(request, timeout=None):  # connects and never answers
            asked(request)
            release.wait(10)
            raise ConnectionResetError(104, "Connection reset by peer")

        def raising(error):
            def open_url(request, timeout=None):
                asked(request)
                raise error
            return open_url

        cases = [("no answer within the deadline", "connection", silent, mock.patch.object(fetch, "ANSWER_S", 0.3)),
                 ("a redirect refused on the way", "redirect",
                  raising(fetch.FetchError("redirect", "Hugging Face sent the download on to files.example.net, which is not one of its file hosts")), None),
                 ("no connection", "connection", raising(ConnectionRefusedError(111, "Connection refused")), None),
                 ("HTTP 403", "refused", None, None), ("HTTP 404", "gone", None, None),
                 ("a file host that is not Hugging Face's", "redirect", None, None)]
        for name, code, open_url, patch in cases:
            with self.subTest(name):
                part.write_bytes(data[:100_000])
                self.hub.status.clear()
                self.hub.final_url.clear()
                if name.startswith("HTTP"):
                    self.hub.status[url] = int(name.split()[1])
                if name.startswith("a file host"):
                    self.hub.final_url[url] = "https://files.example.net/blob"
                with mock.patch.object(self.hub, "open", open_url or real_open), patch or contextlib.nullcontext():
                    self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
                    task = self.finish()[ANIMA[0]]
                self.assertEqual((task["state"], task["code"], task["done_bytes"]), ("failed", code, 100_000), task)
                self.assertEqual(part.read_bytes(), data[:100_000])
                self.assertEqual(self.hub.requests[-1]["range"], "bytes=100000-")
                self.assertFalse(self.dest(ANIMA[0]).exists())

    def test_download_all_needs_free_space_for_the_whole_set_before_any_byte(self) -> None:
        usage = namedtuple("usage", "total used free")
        free = self.api._dl_fetch.SPARE_BYTES + 450_000  # room for one file of 300 000 bytes, not for two
        with mock.patch.object(self.api._dl_fetch.shutil, "disk_usage", return_value=usage(10**12, 10**12, free)):
            response = self.start("anima", ANIMA[:2])
            self.assertEqual((response.status_code, response.json()["error"]["code"]), (507, "disk_space"), response.text)
            self.assertEqual(response.json()["error"]["message"], f"The disk of {self.models / 'diffusion_models'} has 269 MB free; "
                             "these files need 600 KB, and 268 MB stay free beside them")
            self.assertEqual(self.call("GET", "/models/download").json()["tasks"], {})
            self.assertEqual(self.hub.requests, [])
            # What a part on disk holds counts as there: with 200 000 bytes of the first file kept, both fit.
            data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
            Path(str(self.dest(ANIMA[0])) + PART).write_bytes(data[:200_000])
            self.assertEqual(self.start("anima", ANIMA[:2]).json()["started"], ANIMA[:2])
            tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["state"], tasks[ANIMA[1]]["state"]), ("done", "done"), tasks)

    def test_the_space_for_another_download_counts_the_file_already_loading(self) -> None:
        # One file is loading (held half-way); a second Download asks for a file that would fit alone, not beside what the
        # first still needs: refused before any byte of it, and the first goes on.
        usage = namedtuple("usage", "total used free")
        self.hub.hold_after = 131072
        self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
        self.assertTrue(self.hub.held.wait(10))
        free = self.api._dl_fetch.SPARE_BYTES + 400_000  # 300 000 for the second file, about 169 000 still for the first
        with mock.patch.object(self.api._dl_fetch.shutil, "disk_usage", return_value=usage(10**12, 10**12, free)):
            response = self.start("anima", [ANIMA[1]])
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (507, "disk_space"), response.text)
        self.hub.release.set()
        tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["state"], ANIMA[1] in tasks), ("done", False), tasks)
        self.assertEqual([r["url"] for r in self.hub.requests], [self.sources["models"][ANIMA[0]]["url"]])

    def test_the_space_for_another_download_counts_the_files_waiting_on_the_line(self) -> None:
        # One file is loading (held half-way) and one waits behind it; a third Download asks for a file that fits beside
        # what the first still needs, not beside the waiting one too: refused before any byte of it, and both go on.
        usage = namedtuple("usage", "total used free")
        self.hub.hold_after = 131072
        self.assertEqual(self.start("anima", ANIMA[:2]).json()["started"], ANIMA[:2])
        self.assertTrue(self.hub.held.wait(10))
        self.assertEqual(self.call("GET", "/models/download").json()["tasks"][ANIMA[1]]["state"], "waiting")
        # 300 000 for the third and at most 300 000 for the rest of the first fit; the waiting 300 000 do not.
        free = self.api._dl_fetch.SPARE_BYTES + 650_000
        with mock.patch.object(self.api._dl_fetch.shutil, "disk_usage", return_value=usage(10**12, 10**12, free)):
            response = self.start("krea2", [KREA_EDIT_LORA])
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (507, "disk_space"), response.text)
        self.hub.release.set()
        tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["state"], tasks[ANIMA[1]]["state"], KREA_EDIT_LORA in tasks), ("done", "done", False), tasks)
        self.assertEqual([r["url"] for r in self.hub.requests], [self.sources["models"][k]["url"] for k in ANIMA[:2]])

    def test_a_file_another_continuo_is_loading_is_refused_and_its_part_is_not_reported_as_this_ones(self) -> None:
        # Another Continuo backend on the same folder holds the file's claim and writes its part: this one refuses with
        # "busy", asks Hugging Face for nothing and does not report the other's part as kept for its own Resume.
        part = Path(str(self.dest(ANIMA[0])) + PART)
        part.write_bytes(b"x" * 50_000)
        path = Path(__file__).resolve().parents[2] / "backend" / "film-suite" / "dashboard" / "generation" / "model_fetch.py"
        holder = subprocess.Popen(
            [sys.executable, "-c", "import importlib.util, os, sys; from pathlib import Path\n"
             "spec = importlib.util.spec_from_file_location('mf', sys.argv[1]); mf = importlib.util.module_from_spec(spec)\n"
             "spec.loader.exec_module(mf); mf._claim(mf.lock_path(mf.long_path(Path(sys.argv[2])))); print('held', flush=True); sys.stdin.read(); os._exit(1)",
             str(path), str(self.dest(ANIMA[0]))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(holder.stdout.readline().strip(), "held")
            self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
        finally:
            # The end of its input ends the holder, without any cleanup. kill() would end only the starter that a
            # virtual environment's python.exe is on Windows, and the file stays in use a moment longer than that.
            holder.communicate(timeout=10)
        self.assertEqual((task["state"], task["code"], task["done_bytes"]), ("failed", "busy", 0), task)
        self.assertEqual((part.stat().st_size, self.hub.requests), (50_000, []))

    def test_a_download_that_hermes_dropped_reads_as_stopped_with_what_is_on_disk(self) -> None:
        part = Path(str(self.dest(ANIMA[0])) + PART)
        part.write_bytes(b"x" * 4096)
        engine = self.api._comfy_endpoint_module.comfy_label()
        self.state.write_text(json.dumps({"schema": "studio.model-downloads/1", "engines": {engine: {ANIMA[0]: {
            "state": "running", "bytes": 300_000, "done_bytes": 0, "family": "anima", "dest": str(self.dest(ANIMA[0]))}}}}), encoding="utf-8")
        task = self.call("GET", "/models/download").json()["tasks"][ANIMA[0]]
        self.assertEqual((task["state"], task["done_bytes"], task["code"]), ("stopped", 4096, "interrupted"))

    def test_after_a_restart_of_hermes_the_file_goes_on_from_its_part(self) -> None:
        data = self.hub.content[self.sources["models"][ANIMA[0]]["url"]]
        Path(str(self.dest(ANIMA[0])) + PART).write_bytes(data[:70_000])
        engine = self.api._comfy_endpoint_module.comfy_label()
        self.state.write_text(json.dumps({"schema": "studio.model-downloads/1", "engines": {engine: {ANIMA[0]: {
            "state": "running", "bytes": len(data), "done_bytes": 65536, "family": "anima", "dest": str(self.dest(ANIMA[0]))}}}}), encoding="utf-8")
        self.assertEqual(self.call("GET", "/models/download").json()["tasks"][ANIMA[0]]["state"], "stopped")
        self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.assertEqual(self.hub.requests[-1]["range"], "bytes=70000-")
        self.assertEqual(self.dest(ANIMA[0]).read_bytes(), data)

    def test_a_part_name_another_program_holds_open_is_named_and_the_file_is_in_place(self) -> None:
        real_unlink = os.unlink

        def held(path, *args, **kwargs):
            if str(path).endswith(PART):
                raise PermissionError(13, "held open by another program")
            return real_unlink(path, *args, **kwargs)

        with mock.patch.object(self.api._dl_fetch.os, "unlink", held), mock.patch.object(self.api._dl_fetch, "LOCKED_PAUSE_S", 0):
            self.start("anima", [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
        self.assertEqual((task["state"], task["leftover"]), ("done", "anima-turbo-v1.1.safetensors" + PART), task)
        self.assertTrue(self.dest(ANIMA[0]).is_file())

    def test_a_loaded_file_that_was_deleted_since_can_be_loaded_again(self) -> None:
        self.start("anima", [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.dest(ANIMA[0]).unlink()  # moved away or deleted in the models folder
        answer = self.plan()
        self.assertEqual((answer["files"][ANIMA[0]]["state"], answer["files"][ANIMA[0]]["can"]), ("missing", True))
        self.assertNotIn(ANIMA[0], answer["tasks"])  # "done" holds only while the file is there
        self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.assertTrue(self.dest(ANIMA[0]).is_file())
        self.assertEqual(len(self.hub.requests), 2)

    def test_a_state_file_that_cannot_be_written_stops_neither_the_download_nor_the_line(self) -> None:
        real_write = self.api._dl_write

        def refused_from_the_line(engines):
            if threading.current_thread().name == "film-suite-model-download":
                raise PermissionError(13, "the state file is held by another program")
            return real_write(engines)

        with mock.patch.object(self.api, "_dl_write", refused_from_the_line), mock.patch.object(self.api, "_DL_SAVE_EVERY_BYTES", 1):
            self.start("anima", [ANIMA[0]])
            task = self.finish()[ANIMA[0]]
            self.assertEqual((task["state"], task["checked"]), ("done", "sha256"), task)
            self.assertTrue(self.dest(ANIMA[0]).is_file())
            deadline = time.time() + 10
            while self.api._DL_LINE["thread"] is not None and time.time() < deadline:
                time.sleep(0.02)
            self.assertIsNone(self.api._DL_LINE["thread"])
            self.assertIsNone(self.api._DL_LINE["current"])
            # The line is free for the next file.
            self.assertEqual(self.start("anima", [ANIMA[1]]).json()["started"], [ANIMA[1]])
            self.assertEqual(self.finish()[ANIMA[1]]["state"], "done")
        self.assertTrue(self.dest(ANIMA[1]).is_file())

    def test_the_line_goes_on_when_recording_a_file_fails(self) -> None:
        real_set = self.api._dl_set

        def first_running_refused(engine_key, key, entry):
            if threading.current_thread().name == "film-suite-model-download" and entry and entry.get("state") == "running" and key == ANIMA[0]:
                raise OSError(28, "No space left on device")
            return real_set(engine_key, key, entry)

        with mock.patch.object(self.api, "_dl_set", first_running_refused):
            self.start("anima", ANIMA[:2])
            tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["state"], tasks[ANIMA[1]]["state"]), ("done", "done"), tasks)
        self.assertIsNone(self.api._DL_LINE["thread"])

    def test_an_unexpected_error_after_one_file_does_not_hold_up_the_next(self) -> None:
        calls = []

        def forget_fails(*_args):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("an engine list cache that cannot be cleared")

        with mock.patch.object(self.api, "_dl_forget_lists", forget_fails):
            self.start("anima", ANIMA[:2])
            tasks = self.finish()
        self.assertEqual((tasks[ANIMA[0]]["state"], tasks[ANIMA[1]]["state"]), ("done", "done"), tasks)
        self.assertTrue(self.dest(ANIMA[1]).is_file())

    def test_a_loaded_model_counts_as_installed_at_once_not_after_the_kept_lists_expire(self) -> None:
        name = "anima-turbo-v1.1.safetensors"
        availability = self.api._image_model_availability()
        self.assertNotIn(name, asyncio.run(self.api._image_live_model_files())["diffusion_model"])  # kept for 30 s
        self.assertNotIn(name, availability.live_names("diffusion_models") or {"-"})
        self.start("anima", [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        # Every list kept from this engine goes together (caches and availability lists), so the next look reads it anew.
        self.assertIsNone(self.api._IMAGE_MODEL_FILES_CACHE["lists"])
        self.assertIsNone(availability.live_names("diffusion_models"))
        self.assertIn(name, asyncio.run(self.api._image_live_model_files())["diffusion_model"])
        self.assertIn(name, availability.live_names("diffusion_models"))

    def test_a_switch_of_address_while_a_file_loads_keeps_the_lists_of_the_new_engine(self) -> None:
        readiness = self.api._image_readiness_module()
        self.hub.hold_after = 131072
        self.start("anima", [ANIMA[0]])
        self.assertTrue(self.hub.held.wait(10))
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": "http://127.0.0.1:8199"}):
            asyncio.run(self.api._image_live_model_files())  # the new engine's lists, kept for its address
            kept_from = self.api._IMAGE_ENGINE_LISTS_FROM["origin"]
            now = time.monotonic()
            readiness._CACHE[("127.0.0.1:8199", "0.45.1")] = (now, {"UNETLoader": {}})
            readiness._CACHE[("127.0.0.1:8188", "0.45.1")] = (now, {"UNETLoader": {}})
            self.hub.release.set()
            deadline = time.time() + 20
            while self.api._DL_LINE["thread"] is not None and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(self.dest(ANIMA[0]).is_file())  # the file arrived on the engine it was started for
            self.assertEqual(self.api._IMAGE_ENGINE_LISTS_FROM["origin"], kept_from)
            self.assertIsNotNone(self.api._IMAGE_MODEL_FILES_CACHE["lists"])
            self.assertGreater(self.api._IMAGE_MODEL_FILES_CACHE["until"], time.monotonic())
            self.assertIsNotNone(self.api._image_model_availability().live_names("diffusion_models"))
            self.assertIn(("127.0.0.1:8199", "0.45.1"), readiness._CACHE)
            self.assertNotIn(("127.0.0.1:8188", "0.45.1"), readiness._CACHE)

    # --- who may start, and what the page may send ---------------------------------------------------------------
    def test_an_agent_call_never_starts_a_download(self) -> None:
        token = self.api._FILM_CALLER.set("hermes")
        try:
            response = self.start("anima", ANIMA[:2])
        finally:
            self.api._FILM_CALLER.reset(token)
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (403, "person_only"))
        self.assertEqual(self.hub.requests, [])

    def test_the_page_cannot_send_an_address_or_a_file_of_another_family(self) -> None:
        sneaky = self.call("POST", "/models/download/start", {"family": "anima", "files": [ANIMA[0]], "url": "https://example.com/x"})
        self.assertEqual((sneaky.status_code, sneaky.json()["error"]["code"]), (422, "invalid_request"))
        other = self.start("anima", [KREA_EDIT_LORA])
        self.assertEqual((other.status_code, other.json()["error"]["code"]), (422, "file_not_in_family"))
        self.assertEqual(self.hub.requests, [])

    def test_an_engine_on_another_computer_is_not_loaded_into_from_here(self) -> None:
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": ELSEWHERE}):
            answer = self.plan()
            row = answer["files"][ANIMA[0]]
            self.assertEqual((answer["engine"]["on"], row["can"], row["why"]["code"]), ("192.0.2.10", False, "elsewhere"))
            response = self.start("anima", ANIMA[:2])
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (409, "elsewhere"))
        self.assertEqual(self.hub.requests, [])

    # --- only into a folder this ComfyUI reads ---------------------------------------------------------------------
    def assert_by_hand_and_nothing_made(self, keys: list[str], code: str, text: str, made: list[Path], family: str = "anima") -> None:
        answer = self.plan()
        for key in keys:
            row = answer["files"][key]
            self.assertEqual((row["can"], row["why"]["code"]), (False, code), row)
            self.assertIn(text, row["why"]["text"])
            self.assertEqual(row["url"], self.sources["models"][key]["url"])  # by hand: the pinned address to copy
            self.assertNotIn("into", row)
        response = self.start(family, keys)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["started"], [])
        self.settle()
        self.assertEqual(self.hub.requests, [])
        for path in made:
            self.assertFalse(path.exists(), path)

    def test_with_no_comfyui_folder_set_nothing_is_loaded_and_no_folder_is_made(self) -> None:
        # The default ComfyUI folder (ComfyUI-Easy-Install in Documents) is not there; ComfyUI on 127.0.0.1 runs from
        # another folder.
        home = self.tmp / "home"
        home.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("FILM_SUITE_COMFY_MODELS", "FILM_SUITE_COMFY_ROOT")}
        with mock.patch.dict(os.environ, {**env, "HOME": str(home), "USERPROFILE": str(home)}, clear=True):
            default = self.api._models_root()
            self.assertTrue(str(default).startswith(str(home)), default)
            self.assert_by_hand_and_nothing_made(ANIMA[:2], "not_read", f"There is no models folder {default} on this computer",
                                                 [home / "Documents"])

    def test_a_comfyui_that_reads_other_folders_gets_no_file_from_here(self) -> None:
        # Docker, WSL, an SSH tunnel or a second install: the engine on 127.0.0.1 names folders that are not these. A local
        # path on every system (on Windows with its drive), so the fact names it.
        other = Path(os.path.abspath("/app/ComfyUI/models"))
        self.engine.folders = comfy_folder_paths(other)
        self.assertEqual(self.plan()["files"][ANIMA[0]]["why"]["text"],
                         f"ComfyUI at 127.0.0.1:8188 reads diffusion_models from {other / 'unet'}, not from {self.models / 'diffusion_models'}")
        self.assert_by_hand_and_nothing_made(ANIMA[:2], "not_read", f"from {other}",
                                             [Path(str(self.dest(k)) + PART) for k in ANIMA[:2]] + [self.dest(k) for k in ANIMA[:2]])

    def test_the_fact_names_a_folder_of_the_engine_that_is_there(self) -> None:
        # ComfyUI names models/unet first for diffusion models; when only its diffusion_models folder is there, that one.
        other = self.tmp / "ComfyUI" / "models"
        (other / "diffusion_models").mkdir(parents=True)
        self.engine.folders = comfy_folder_paths(other)
        self.assertEqual(self.plan()["files"][ANIMA[0]]["why"]["text"],
                         f"ComfyUI at 127.0.0.1:8188 reads diffusion_models from {other / 'diffusion_models'}, not from {self.models / 'diffusion_models'}")

    def test_a_comfyui_that_does_not_name_its_folders_gets_no_file(self) -> None:
        self.engine.folders = None  # an older ComfyUI: no GET /internal/folder_paths
        self.assert_by_hand_and_nothing_made(ANIMA[:2], "folders_unknown", "does not name the folders it reads",
                                             [self.dest(k) for k in ANIMA[:2]])

    def test_the_folder_of_a_kind_is_never_created(self) -> None:
        (self.models / "loras").rmdir()  # the engine still names models/loras, as ComfyUI does for a folder that is not there
        self.assert_by_hand_and_nothing_made([KREA_EDIT_LORA], "not_read", f"There is no loras folder in {self.models}",
                                             [self.models / "loras"], family="krea2")

    def test_the_dialog_is_told_the_folder_each_file_goes_into(self) -> None:
        files = self.plan()["files"]
        self.assertEqual(files[ANIMA[0]]["into"], str(self.models / "diffusion_models"))
        self.assertEqual(files[ANIMA[1]]["into"], str(self.models / "text_encoders"))
        self.assertEqual(files[KREA_EDIT_LORA]["into"], str(self.models / "loras" / "krea2"))

    def test_a_folder_or_name_outside_a_model_folder_is_never_loaded(self) -> None:
        # The engine names and has these folders, so only the rule on the data file's folder and name refuses them.
        (self.models / "upscale_models").mkdir()
        (self.models / "custom_nodes").mkdir()
        self.engine.folders["custom_nodes"] = [str(self.models / "custom_nodes")]
        bad = [("../custom_nodes", "evil.py"), ("C:/Windows", "x.safetensors"), ("custom_nodes", "evil.safetensors"),
               ("upscale_models", "x.safetensors"), ("diffusion_models", "evil.py"), ("diffusion_models", "x.safetensors."),
               ("diffusion_models", "x.safetensors "), ("diffusion_models", "CON"), ("diffusion_models", "con.safetensors"),
               ("diffusion_models", "nul.x.safetensors"), ("diffusion_models", "krea2./x.safetensors"),
               ("diffusion_models", "../../custom_nodes/x.safetensors"), ("diffusion_models", "a/b/c/x.safetensors"),
               ("diffusion_models", "x"), ("diffusion_models", ".x.safetensors"), ("diffusion_models", "x\\y.safetensors")]
        entry = self.sources["models"][ANIMA[0]]
        for folder, name in bad:
            with self.subTest(folder=folder, name=name):
                entry.update(folder=folder, name=name)
                self.api._MODEL_SOURCES_PATH.write_text(json.dumps(self.sources), encoding="utf-8")
                row = self.plan()["files"][ANIMA[0]]
                self.assertEqual((row["can"], row["why"]["code"]), (False, "name"), row)
                self.assertEqual(self.start("anima", [ANIMA[0]]).json()["started"], [])
                self.settle()
                self.assertEqual(self.hub.requests, [])
        self.assertEqual(sorted(p.name for p in self.models.rglob("*") if p.is_file()), ["qwen_image_vae.safetensors"])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["model-sources.json", "models"])
        for folder, name in [("loras", "krea2/x.sft"), ("diffusion_models", "x.gguf"), ("checkpoints", "x.safetensors"),
                             ("text_encoders", "Model-1.2_b+c.SafeTensors")]:
            with self.subTest(folder=folder, name=name):  # plain model files in model folders
                entry.update(folder=folder, name=name)
                self.api._MODEL_SOURCES_PATH.write_text(json.dumps(self.sources), encoding="utf-8")
                (self.models / folder).mkdir(exist_ok=True)
                self.assertTrue(self.plan()["files"][ANIMA[0]]["can"])

    def test_the_file_goes_into_the_folder_the_engine_reads_for_its_kind(self) -> None:
        # ComfyUI reads diffusion models from models/unet too: with only that folder there, the file goes there.
        (self.models / "diffusion_models").rmdir()
        (self.models / "unet").mkdir()
        self.assertEqual(self.plan()["files"][ANIMA[0]]["into"], str(self.models / "unet"))
        self.start("anima", [ANIMA[0]])
        self.assertEqual(self.finish()[ANIMA[0]]["state"], "done")
        self.assertTrue((self.models / "unet" / "anima-turbo-v1.1.safetensors").is_file())
        self.assertFalse((self.models / "diffusion_models").exists())

    # --- a folder the engine names is compared by its text, never handed to the system ------------------------------
    def test_a_folder_the_engine_names_is_never_handed_to_the_system(self) -> None:
        # Whatever answers on 127.0.0.1:8188 (a container's port, another person's program)
        # names network paths, among them our own folder through \\127.0.0.1\C$, and a path relative to the backend's
        # folder that leads to ours. On Windows a \\ path handed to stat, isdir or samefile opens a session to its host
        # with the person's logon, on the event loop, as soon as the picker reads the plan.
        def named(kind: str) -> list[str]:
            tail = str(self.models / kind).split(":", 1)[-1].lstrip("\\/")  # our folder without its drive
            return ["\\\\unreachable.invalid\\share\\" + kind, "\\\\127.0.0.1\\C$\\" + tail.replace("/", "\\"),
                    "//127.0.0.1/C$/" + tail.replace("\\", "/"), "\\\\127.0.0.1\\no-such-share\\x", "//unreachable.invalid/share/" + kind,
                    "\\\\?\\UNC\\unreachable.invalid\\share\\" + kind, "\\??\\UNC\\unreachable.invalid\\share\\" + kind,
                    os.path.join("models", kind)]

        self.engine.folders = {kind: named(kind) for kind in self.engine.folders}
        watch = PathWatch(self, [path for paths in self.engine.folders.values() for path in paths], [self.tmp])
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)  # the relative path leads to our models folder
        files = self.plan()["files"]
        self.assertEqual(watch.seen, [])
        for key, kind in ((ANIMA[0], "diffusion_models"), (ANIMA[1], "text_encoders"), (KREA_EDIT_LORA, "loras")):
            row = files[key]
            self.assertEqual((row["can"], row["why"]["code"]), (False, "not_read"), row)
            self.assertEqual(row["why"]["text"], f"ComfyUI at 127.0.0.1:8188 reads {kind} from a folder that is not a local path, "
                                                 f"not from {self.models / kind}")
        self.assertEqual(self.start("anima", ANIMA[:2]).json()["started"], [])
        self.assertEqual(self.start("krea2", [KREA_EDIT_LORA]).json()["started"], [])
        self.settle()
        self.assertEqual(watch.seen, [])
        self.assertEqual(self.hub.requests, [])
        self.assertEqual(sorted(p.name for p in self.models.rglob("*") if p.is_file()), ["qwen_image_vae.safetensors"])
        # A path that is not local beside one that is: only the local one is looked at (isdir) and named back, as
        # normpath reads it. Its raw text (C:\..\..\x\..\\127.0.0.1\share\<kind> on Windows, /../../x/..//127.0.0.1/...
        # elsewhere) reads like a share; the folder it names is <drive>\127.0.0.1\share\<kind>.
        root = os.path.abspath(os.sep)
        self.engine.folders = {kind: ["\\\\unreachable.invalid\\share\\" + kind,
                                      root + os.sep.join(["..", "..", "x", "..", "", "127.0.0.1", "share", kind])] for kind in self.engine.folders}
        files = self.plan()["files"]
        self.assertEqual(watch.seen, [])
        for key, kind in ((ANIMA[0], "diffusion_models"), (ANIMA[1], "text_encoders"), (KREA_EDIT_LORA, "loras")):
            row = files[key]
            self.assertEqual((row["can"], row["why"]["code"]), (False, "not_read"), row)
            self.assertEqual(row["why"]["text"], f"ComfyUI at 127.0.0.1:8188 reads {kind} from {os.path.join(root, '127.0.0.1', 'share', kind)}, "
                                                 f"not from {self.models / kind}")
        self.assertEqual(self.start("anima", ANIMA[:2]).json()["started"], [])
        self.settle()
        self.assertEqual(watch.seen, [])
        self.assertEqual(self.hub.requests, [])

    def test_only_a_local_path_of_the_engine_is_looked_at_or_named(self) -> None:
        # By text alone, with Windows' rules and the others' on every system: a drive path on Windows, an absolute path
        # that does not start with // elsewhere.
        local = self.api._dl_local
        for text in ("C:\\ComfyUI\\models\\loras", "c:/ComfyUI/models/../models/loras", "D:\\"):
            self.assertTrue(local(text, ntpath), text)
        for text in ("\\\\host\\share\\loras", "//host/share/loras", "\\\\?\\C:\\loras", "\\\\?\\UNC\\host\\share\\loras", "\\\\.\\C:\\loras",
                     "\\??\\UNC\\host\\share\\loras", "/??/UNC/host/share/loras", "\\loras", "/app/ComfyUI/models/loras", "C:loras",
                     "models/loras", "", "C:\\lo\0ras", None):
            self.assertFalse(local(text, ntpath), text)
        for text in ("/app/ComfyUI/models/loras", "/srv/../srv/models", "///srv/models"):
            self.assertTrue(local(text, posixpath), text)
        for text in ("//host/share/loras", "\\\\host\\share\\loras", "models/loras", "", "/lo\0ras", None):
            self.assertFalse(local(text, posixpath), text)
        self.assertEqual(self.api._dl_key("C:/ComfyUI/Models/./loras/", ntpath), self.api._dl_key("c:\\comfyui\\models\\loras", ntpath))

    def test_the_engine_may_name_a_folder_of_ours_in_another_spelling_of_its_text(self) -> None:
        ours = str(self.models / "diffusion_models")
        same = [ours, ours + os.sep, os.path.join(ours, ".", "x", "..")]
        windows = [ours.replace("\\", "/"), ours.upper(), ours.lower()] if os.name == "nt" else []
        for form in same + windows:
            with self.subTest(form=form):
                self.engine.folders = {**comfy_folder_paths(self.models), "diffusion_models": [form]}
                row = self.plan()["files"][ANIMA[0]]
                self.assertEqual((row["can"], row.get("into")), (True, ours), row)
        if os.name != "nt":  # another case is another folder here
            self.engine.folders = {**comfy_folder_paths(self.models), "diffusion_models": [ours.upper()]}
            self.assertEqual(self.plan()["files"][ANIMA[0]]["why"]["code"], "not_read")

    def test_only_our_folder_is_resolved_never_the_engines(self) -> None:
        # Continuo's models folder set through a link (a junction on Windows) to the folder the engine names: ours is
        # resolved, so it is the same. The other way round, the engine naming a link to our folder, is not: its path is
        # not resolved, only named back (a local path).
        link = self.tmp / "models-link"
        folder_link(link, self.models)
        self.engine.folders = comfy_folder_paths(Path(os.path.realpath(self.models)))  # as ComfyUI names its own: resolved
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_MODELS": str(link)}):
            row = self.plan()["files"][ANIMA[0]]
            self.assertEqual((row["can"], row.get("into")), (True, str(link / "diffusion_models")), row)
        self.engine.folders = comfy_folder_paths(link)
        row = self.plan()["files"][ANIMA[0]]
        why = (row["why"] or {}).get("text")
        self.assertEqual((row["can"], why), (False, f"ComfyUI at 127.0.0.1:8188 reads diffusion_models from {link / 'diffusion_models'}, "
                                                    f"not from {self.models / 'diffusion_models'}"), row)

    @unittest.skipUnless(os.name == "nt", "8.3 names are Windows'")
    def test_the_engine_may_name_a_folder_of_ours_by_its_8_3_name(self) -> None:
        import ctypes
        root = self.tmp / "Continuo models folder"
        (root / "diffusion_models").mkdir(parents=True)
        buffer = ctypes.create_unicode_buffer(32768)
        size = ctypes.windll.kernel32.GetShortPathNameW(str(root / "diffusion_models"), buffer, len(buffer))
        short = buffer.value if 0 < size < len(buffer) else ""
        if not short or Path(short).parent.name.lower() == root.name.lower():
            self.skipTest(f"no 8.3 names on the volume of {root}")
        self.engine.folders = {**comfy_folder_paths(root), "diffusion_models": [short]}
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_MODELS": str(root)}):
            row = self.plan()["files"][ANIMA[0]]
        self.assertEqual((row["can"], row.get("into")), (True, str(root / "diffusion_models")), row)


FILE_NAME_CASES = json.loads((Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "model-file-names.json")
                             .read_text(encoding="utf-8"))["cases"]


class ModelFileNameTests(unittest.TestCase):
    """The shared file name cases (tests/fixtures/model-file-names.json) against the rule of the local download
    (_dl_plain). checks/model-sources.cjs runs the same cases in its vector mode (tests/backend/test_model_sources.py)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def test_each_shared_file_name_case_gets_its_answer_and_its_names_from_the_download(self) -> None:
        self.assertGreaterEqual(len(FILE_NAME_CASES), 30)
        for case in FILE_NAME_CASES:
            with self.subTest(case["case"]):
                try:
                    folder, parts = self.api._dl_plain({"folder": case["folder"], "name": case["name"]})
                except ValueError:
                    self.assertFalse(case["plain"])
                    continue
                self.assertTrue(case["plain"])
                self.assertEqual([folder, *parts], case["dest"])
                dest = Path(folder, *parts)
                self.assertEqual((self.api._dl_fetch.part_path(dest).name, self.api._dl_fetch.lock_path(dest).name),
                                 (case["part"], case["lock"]))

    def test_the_model_helper_offers_by_name_exactly_the_plain_safetensors_files_of_the_source_list(self) -> None:
        # tools/model-helper/continuo_model_helper.py keeps its own copy of the rule (it is one stdlib file): for every
        # entry of workflows/model-sources.json its answer is _dl_plain's and a .safetensors suffix.
        from tests.backend.model_helper_harness import load_helper
        helper = load_helper()
        for key, entry in REAL_SOURCES["models"].items():
            with self.subTest(key):
                try:
                    self.api._dl_plain(entry)
                    plain = True
                except ValueError:
                    plain = False
                offered = plain and Path(entry["name"]).suffix.lower() == ".safetensors"
                self.assertEqual(helper.name_refusal(entry["folder"], entry["name"]) is None, offered)


def load_model_fetch():
    """generation/model_fetch.py on its own (stdlib only), as the route loads it: no plugin, no Hermes checkout."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "backend" / "film-suite" / "dashboard" / "generation" / "model_fetch.py"
    spec = importlib.util.spec_from_file_location("film_suite_model_fetch_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ModelFetchTests(unittest.TestCase):
    """generation/model_fetch.py on its own, on every CI platform: Windows paths and locks, no hard links."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fetch = load_model_fetch()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.data = made_up("fetch", 200_000)
        self.url = "https://huggingface.co/o/r/resolve/" + "c" * 40 + "/f.safetensors"
        self.hub = FakeHub()
        self.hub.content[self.url] = self.data

    def run_fetch(self, dest: Path, **kwargs) -> bool:
        return self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir,
                                open_url=self.hub.open, **kwargs)

    def test_without_hard_links_the_file_is_put_in_place_by_a_move_that_never_replaces(self) -> None:
        dest = self.dir / "sub" / "f.safetensors"
        with mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")):
            self.assertTrue(self.run_fetch(dest))
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in dest.parent.iterdir()), ["f.safetensors"])

    def test_without_hard_links_a_file_that_appeared_is_not_replaced(self) -> None:
        dest = self.dir / "f.safetensors"

        def late(src, dst, *args, **kwargs):
            if os.path.basename(str(dst)) == dest.name:
                # The file arrives as the hard link is refused, before the move that never replaces.
                dest.write_bytes(b"theirs")
            raise OSError(1, "no hard links here")

        with mock.patch.object(self.fetch.os, "link", late):
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.run_fetch(dest)
        self.assertEqual(caught.exception.code, "exists")
        self.assertEqual(dest.read_bytes(), b"theirs")
        self.assertTrue(caught.exception.part_kept)
        self.assertIn(f"f.safetensors{PART} (200 KB) stayed beside it in {self.dir}", caught.exception.text)

    def test_a_rename_refused_for_a_moment_is_tried_again_on_windows(self) -> None:
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError(13, "the process cannot access the file because it is being used by another process")

        with mock.patch.object(self.fetch.os, "name", "nt"), mock.patch.object(self.fetch, "LOCKED_PAUSE_S", 0):
            self.fetch._when_free(flaky)
        self.assertEqual(len(calls), 3)
        with mock.patch.object(self.fetch.os, "name", "posix"), self.assertRaises(PermissionError):
            self.fetch._when_free(lambda: (_ for _ in ()).throw(PermissionError(13, "refused")))

    def test_windows_paths_take_their_long_form(self) -> None:
        from pathlib import PureWindowsPath
        with mock.patch.object(self.fetch.os, "name", "nt"), mock.patch.object(self.fetch, "Path", PureWindowsPath):
            self.assertEqual(str(self.fetch.long_path("C:\\Users\\artist\\ComfyUI\\models\\loras\\krea2\\x.safetensors")),
                             "\\\\?\\C:\\Users\\artist\\ComfyUI\\models\\loras\\krea2\\x.safetensors")
            self.assertEqual(str(self.fetch.long_path("\\\\nas\\share\\models\\x.safetensors")), "\\\\?\\UNC\\nas\\share\\models\\x.safetensors")
            self.assertEqual(str(self.fetch.long_path("\\\\?\\C:\\m\\x.safetensors")), "\\\\?\\C:\\m\\x.safetensors")
            part = self.fetch.part_path(self.fetch.long_path("C:\\m\\x.safetensors"))
            self.assertEqual(str(part), "\\\\?\\C:\\m\\x.safetensors" + PART)
        self.assertEqual(self.fetch.long_path("/srv/m/x.safetensors"), Path("/srv/m/x.safetensors"))

    def test_a_folder_deeper_than_260_characters_works(self) -> None:
        deep = self.dir
        while len(str(deep)) < 280:
            deep = deep / ("subfolder-of-a-deep-models-tree-" + "x" * 20)
        dest = deep / "f.safetensors"
        self.assertTrue(self.run_fetch(dest))
        self.assertEqual(self.fetch.long_path(dest).read_bytes(), self.data)

    def test_a_part_held_open_by_another_program_for_a_moment_is_still_put_in_place(self) -> None:
        dest = self.dir / "f.safetensors"
        real_link = os.link
        released = threading.Event()

        def link_then_hold(src, dst, *args, **kwargs):
            real_link(src, dst, *args, **kwargs)
            holder = open(src, "rb")  # on Windows this refuses the part's removal until it is closed
            threading.Timer(0.6, lambda: (holder.close(), released.set())).start()

        with mock.patch.object(self.fetch.os, "link", link_then_hold), mock.patch.object(self.fetch, "LOCKED_PAUSE_S", 0.1):
            clean = self.run_fetch(dest)
        released.wait(5)
        self.assertTrue(clean)
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertFalse(self.fetch.part_path(dest).exists())

    def test_the_bytes_read_back_are_reported_while_a_part_is_checked(self) -> None:
        dest = self.dir / "f.safetensors"
        self.fetch.part_path(dest).write_bytes(self.data[:150_000])
        read_back, progress = [], []
        with mock.patch.object(self.fetch, "CHUNK_BYTES", 65536):
            self.assertTrue(self.run_fetch(dest, checking=read_back.append, progress=progress.append))
        # The kept part, then the whole file once more from the download's own handle before it gets its final name.
        self.assertEqual(read_back, [65536, 131072, 150_000, 65536, 131072, 196608, 200_000])
        self.assertEqual(progress[0], 150_000)
        self.assertEqual(dest.read_bytes(), self.data)

    def test_stop_holds_while_a_part_is_read_back(self) -> None:
        dest = self.dir / "f.safetensors"
        self.fetch.part_path(dest).write_bytes(self.data[:150_000])
        stop = threading.Event()
        stop.set()
        with self.assertRaises(self.fetch.Stopped):
            self.run_fetch(dest, stop=stop)
        self.assertEqual(self.hub.requests, [])
        self.assertEqual(self.fetch.part_path(dest).stat().st_size, 150_000)

    def test_a_second_download_of_one_file_is_refused_while_the_first_holds_it(self) -> None:
        # Two downloads on one destination 0.3 s apart (two Continuo backends at once).
        dest = self.dir / "f.safetensors"
        self.hub.hold_after = 131072
        first: dict = {}

        def run_first():
            try:
                first["clean"] = self.run_fetch(dest)
            except Exception as exc:  # noqa: BLE001 - the assertion below names it
                first["error"] = exc

        thread = threading.Thread(target=run_first)
        thread.start()
        self.assertTrue(self.hub.held.wait(10))
        time.sleep(0.3)
        with self.assertRaises(self.fetch.FetchError) as caught:
            self.run_fetch(dest)
        self.assertEqual(caught.exception.code, "busy")
        self.assertEqual(len(self.hub.requests), 1)  # the second one asked Hugging Face for nothing
        self.hub.release.set()
        thread.join(20)
        self.assertEqual(first, {"clean": True})
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["f.safetensors"])  # no part, no lock left

    def test_a_claim_of_another_process_is_refused_and_one_left_by_a_process_that_ended_is_not(self) -> None:
        dest = self.dir / "f.safetensors"
        path = Path(__file__).resolve().parents[2] / "backend" / "film-suite" / "dashboard" / "generation" / "model_fetch.py"
        holder = subprocess.Popen(
            [sys.executable, "-c", "import importlib.util, os, sys; from pathlib import Path\n"
             "spec = importlib.util.spec_from_file_location('mf', sys.argv[1]); mf = importlib.util.module_from_spec(spec)\n"
             "spec.loader.exec_module(mf); mf._claim(mf.lock_path(Path(sys.argv[2]))); print('held', flush=True); sys.stdin.read(); os._exit(1)",
             str(path), str(dest)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(holder.stdout.readline().strip(), "held")
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.run_fetch(dest)
            self.assertEqual(caught.exception.code, "busy")
            self.assertEqual(self.hub.requests, [])
        finally:
            # The end of its input ends the holder, without any cleanup. kill() would end only the starter that a
            # virtual environment's python.exe is on Windows, and the file stays in use a moment longer than that.
            holder.communicate(timeout=10)
        self.assertTrue(self.fetch.lock_path(dest).exists())  # the name stays when its owner ends; the claim does not
        self.assertTrue(self.run_fetch(dest))
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertFalse(self.fetch.lock_path(dest).exists())

    def test_a_part_that_stays_on_disk_after_a_failure_is_said_to_stay(self) -> None:
        # part_kept tells the route to report the part's bytes (done_bytes, Resume on the page); each of these failures
        # leaves the part on disk, so each says so.
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)

        def full(_fd: int) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        def broken(_fd: int) -> None:
            raise OSError(errno.EIO, "Input/output error")

        def held(path, *args, **kwargs):
            raise PermissionError(13, "held open by another program", str(path))

        wrong = bytes(reversed(self.data))  # the size on record, another sha256
        cases = [("the disk is full", "disk_full", self.data, [mock.patch.object(self.fetch.os, "fsync", full)]),
                 ("the part cannot be written", "no_write", self.data, [mock.patch.object(self.fetch.os, "fsync", broken)]),
                 ("a wrong part another program holds open", "sha256", wrong, [mock.patch.object(self.fetch.os, "unlink", held)]),
                 ("a checked part another program holds open, no hard links", "locked", self.data,
                  [mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")),
                   mock.patch.object(self.fetch, "_move_without_replacing",
                                     side_effect=PermissionError(13, "held open by another program"))]),
                 ("the disk fills during placement", "disk_full", self.data,
                  [mock.patch.object(self.fetch.os, "link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links here")),
                   mock.patch.object(self.fetch, "_move_without_replacing",
                                     side_effect=OSError(errno.ENOSPC, "No space left on device"))])]
        for name, code, served, patches in cases:
            with self.subTest(name):
                for path in (part, dest):
                    path.unlink(missing_ok=True)
                self.hub.content[self.url] = served
                with contextlib.ExitStack() as stack:
                    for patch in [mock.patch.object(self.fetch, "LOCKED_PAUSE_S", 0), *patches]:
                        stack.enter_context(patch)
                    with self.assertRaises(self.fetch.FetchError) as caught:
                        self.run_fetch(dest)
                self.assertEqual((caught.exception.code, caught.exception.part_kept), (code, True), caught.exception.text)
                self.assertEqual(part.read_bytes(), served)
                self.assertFalse(dest.exists())

    def test_an_oversized_part_that_cannot_be_removed_is_reported_as_kept(self) -> None:
        dest = self.dir / "f.safetensors"
        part, lock = self.fetch.part_path(dest), self.fetch.lock_path(dest)
        oversized = self.data + b"extra"
        part.write_bytes(oversized)
        real_unlink = os.unlink

        def refused(path, *args, **kwargs):
            if os.path.basename(path) == part.name:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real_unlink(path, *args, **kwargs)

        with mock.patch.object(self.fetch, "LOCKED_PAUSE_S", 0), mock.patch.object(self.fetch.os, "unlink", refused):
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.run_fetch(dest)
        self.assertEqual((caught.exception.code, caught.exception.part_kept), ("no_write", True))
        self.assertEqual(part.read_bytes(), oversized)
        self.assertEqual(self.hub.requests, [])
        self.assertFalse(dest.exists())
        self.assertFalse(lock.exists())

    def test_a_part_from_before_stays_on_record_when_the_lock_cannot_be_written(self) -> None:
        dest = self.dir / "f.safetensors"
        part, lock = self.fetch.part_path(dest), self.fetch.lock_path(dest)
        part.write_bytes(self.data[:50_000])
        real_open = os.open

        def refused(path, flags, *args):
            if os.path.basename(str(path)) == lock.name:
                raise PermissionError(13, "Permission denied", str(path))
            return real_open(path, flags, *args)

        with mock.patch.object(self.fetch.os, "open", refused), self.assertRaises(self.fetch.FetchError) as caught:
            self.run_fetch(dest)
        self.assertEqual((caught.exception.code, caught.exception.part_kept), ("no_write", True), caught.exception.text)
        self.assertEqual((part.read_bytes(), self.hub.requests), (self.data[:50_000], []))

    def test_the_size_of_the_part_on_disk_is_checked_before_it_is_put_in_place(self) -> None:
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        real_fsync = os.fsync

        def another_writer(fd: int) -> None:  # all bytes received, hashed and on disk; a writer that holds no claim adds more
            real_fsync(fd)
            with open(part, "ab") as other:
                other.write(b"x" * 4096)

        with mock.patch.object(self.fetch.os, "fsync", another_writer), self.assertRaises(self.fetch.FetchError) as caught:
            self.run_fetch(dest)
        self.assertEqual(caught.exception.code, "size")
        self.assertIn(f"holds {len(self.data) + 4096} bytes, not the {len(self.data)} on record; it was removed", caught.exception.text)
        self.assertFalse(dest.exists())
        self.assertFalse(part.exists())

    def test_a_part_whose_name_is_gone_after_the_file_is_in_place_is_not_named_as_left(self) -> None:
        dest = self.dir / "f.safetensors"
        real_unlink = os.unlink

        def gone(path, *args, **kwargs):
            if str(path).endswith(PART):
                real_unlink(path)
                raise FileNotFoundError(2, "No such file or directory")
            return real_unlink(path, *args, **kwargs)

        with mock.patch.object(self.fetch.os, "unlink", gone):
            self.assertTrue(self.run_fetch(dest))
        self.assertEqual(dest.read_bytes(), self.data)

    # Another program or account that can write in the models folder: a download never writes, cuts, replaces or removes
    # a file that is not its own, and never puts bytes under the final name that were not checked there.

    def symlinks_or_skip(self) -> None:
        """Skips where this account may not make a symbolic link (Windows without the privilege or Developer Mode)."""
        probe = self.dir / "symlink-probe"
        try:
            os.symlink(self.dir / "absent", probe)
        except OSError as exc:
            self.skipTest(f"no symbolic links here: {exc}")
        probe.unlink()

    def fetch_into(self, dest: Path, **kwargs) -> bool:
        return self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir,
                                open_url=self.hub.open, **kwargs)

    def test_a_link_under_the_name_of_the_lock_or_the_part_is_never_written_through(self) -> None:
        # A link under the lock's or the part's name, to a file elsewhere or to a name that is not there yet: nothing is
        # opened, created or written through it, the link stays, and the download says why before any request. Also the
        # way Windows takes, where os.open has no O_NOFOLLOW: the name's own entry is looked at before the open.
        self.symlinks_or_skip()
        for windows_way in (False, True):
            for which in ("lock", "part"):
                for there in (True, False):
                    with self.subTest(windows_way=windows_way, which=which, there=there), contextlib.ExitStack() as stack:
                        if windows_way:
                            stack.enter_context(mock.patch.object(self.fetch, "NO_FOLLOW", 0))
                        folder = self.dir / f"link-{which}-{there}-{windows_way}"
                        folder.mkdir()
                        target = folder / "elsewhere.txt"
                        if there:
                            target.write_bytes(b"not a model")
                        dest = folder / "f.safetensors"
                        name = (self.fetch.lock_path if which == "lock" else self.fetch.part_path)(dest)
                        os.symlink(target, name)
                        self.hub.requests.clear()
                        with self.assertRaises(self.fetch.FetchError) as caught:
                            self.fetch_into(dest)
                        self.assertEqual(caught.exception.code, "link", caught.exception.text)
                        self.assertIn(name.name, caught.exception.text)
                        self.assertEqual(self.hub.requests, [])
                        self.assertTrue(os.path.islink(name))
                        self.assertEqual(target.read_bytes() if there else os.path.lexists(target), b"not a model" if there else False)
                        self.assertFalse(os.path.lexists(dest))

    def test_a_name_that_becomes_a_link_as_it_is_opened_is_not_written_through(self) -> None:
        # The lock's or the part's name is a plain file when it is looked at and a link to another file when it is opened.
        # POSIX refuses the link in the open itself (O_NOFOLLOW); on the way Windows takes, the open file is not the one
        # the name holds, and it is closed unwritten. The other file stays as it was.
        self.symlinks_or_skip()
        real_open = os.open
        for windows_way in (False, True):
            for which in ("lock", "part"):
                with self.subTest(windows_way=windows_way, which=which), contextlib.ExitStack() as stack:
                    folder = self.dir / f"turn-{which}-{windows_way}"
                    folder.mkdir()
                    other = folder / "elsewhere.txt"
                    other.write_bytes(b"not a model")
                    dest = folder / "f.safetensors"
                    name = (self.fetch.lock_path if which == "lock" else self.fetch.part_path)(dest)
                    name.write_bytes(b"x" * 1000)  # a lock or a part from before
                    turned: list = []

                    def turn(path, flags, *args, name=name, other=other, turned=turned):
                        if os.path.basename(str(path)) == name.name and not turned:
                            turned.append(path)
                            os.unlink(name)
                            os.symlink(other, name)
                        return real_open(path, flags, *args)

                    stack.enter_context(mock.patch.object(self.fetch.os, "open", turn))
                    if windows_way:
                        stack.enter_context(mock.patch.object(self.fetch, "NO_FOLLOW", 0))
                    with self.assertRaises(self.fetch.FetchError) as caught:
                        self.fetch_into(dest)
                    self.assertEqual(caught.exception.code, "link", caught.exception.text)
                    self.assertTrue(turned)
                    self.assertEqual(other.read_bytes(), b"not a model")
                    self.assertTrue(os.path.islink(name))
                    self.assertFalse(os.path.lexists(dest))

    def test_a_lock_or_part_that_is_a_second_name_of_another_file_is_never_written(self) -> None:
        # The lock's or the part's name is a second name (a hard link) of another file in the folder: that file is neither
        # written nor cut, both names stay, and the download says why before any request.
        for which in ("lock", "part"):
            with self.subTest(which):
                folder = self.dir / f"second-{which}"
                folder.mkdir()
                other = folder / "other.bin"
                other.write_bytes(b"another file")
                dest = folder / "f.safetensors"
                name = (self.fetch.lock_path if which == "lock" else self.fetch.part_path)(dest)
                os.link(other, name)
                self.hub.requests.clear()
                with self.assertRaises(self.fetch.FetchError) as caught:
                    self.fetch_into(dest)
                self.assertEqual(caught.exception.code, "link", caught.exception.text)
                self.assertEqual(self.hub.requests, [])
                self.assertEqual((other.read_bytes(), name.read_bytes(), os.stat(other).st_nlink), (b"another file", b"another file", 2))
                self.assertFalse(os.path.lexists(dest))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes in a folder are POSIX's")
    def test_a_lock_or_part_that_is_no_plain_file_is_refused(self) -> None:
        # A named pipe under the lock's or the part's name: not a file the download writes to; it stays. The test holds the
        # pipe's reading end, so no open of it waits for a reader, and a download that writes into the pipe fails the test
        # instead of hanging (closing that end ends its write).
        for which in ("lock", "part"):
            with self.subTest(which):
                folder = self.dir / f"pipe-{which}"
                folder.mkdir()
                dest = folder / "f.safetensors"
                name = (self.fetch.lock_path if which == "lock" else self.fetch.part_path)(dest)
                os.mkfifo(name)
                reader = os.open(name, os.O_RDONLY | os.O_NONBLOCK)
                ended: dict = {}

                def run(dest=dest, ended=ended) -> None:
                    try:
                        ended["clean"] = self.fetch_into(dest)
                    except BaseException as exc:  # noqa: BLE001 - the assertion below names it
                        ended["error"] = exc

                thread = threading.Thread(target=run, daemon=True)
                thread.start()
                thread.join(10)
                os.close(reader)
                thread.join(10)
                self.assertFalse(thread.is_alive())
                caught = ended.get("error")
                self.assertIsInstance(caught, self.fetch.FetchError, ended)
                self.assertEqual(caught.code, "link", caught.text)
                self.assertEqual(self.hub.requests, [])
                self.assertTrue(stat.S_ISFIFO(os.lstat(name).st_mode))
                self.assertFalse(os.path.lexists(dest))

    def test_bytes_changed_on_disk_at_the_same_length_are_never_put_in_place(self) -> None:
        # All bytes arrived, were hashed and are on disk; then another writer, which holds no claim, rewrites some of them
        # in place. The length stays, but the bytes on disk are not the ones checked: the file is read once more from the
        # download's own handle, fails its sha256 and is removed, on both ways of putting a file in place.
        real_fsync = os.fsync
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links), contextlib.ExitStack() as stack:
                dest = self.dir / f"same-length-{hard_links}" / "f.safetensors"
                part = self.fetch.part_path(dest)

                def rewrite(fd: int, part=part) -> None:
                    real_fsync(fd)
                    with open(part, "r+b") as other:
                        other.seek(1000)
                        other.write(bytes(255 - b for b in self.data[1000:1100]))

                stack.enter_context(mock.patch.object(self.fetch.os, "fsync", rewrite))
                if not hard_links:
                    stack.enter_context(mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")))
                with self.assertRaises(self.fetch.FetchError) as caught:
                    self.fetch_into(dest)
                self.assertEqual(caught.exception.code, "sha256", caught.exception.text)
                self.assertFalse(os.path.lexists(dest))
                self.assertFalse(part.exists())

    def test_a_file_moved_onto_the_part_name_before_the_final_name_is_not_put_in_place_as_checked(self) -> None:
        # Right after the last check, another writer moves a file of its own with the same size onto the part's name.
        # That file is not given out as the checked one: the download fails, and what the other writer put down stays,
        # since whose it is cannot be told; on both ways of putting a file in place.
        theirs = bytes(reversed(self.data))
        real_link, real_replace, real_move = os.link, os.replace, self.fetch._move_without_replacing
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links), contextlib.ExitStack() as stack:
                dest = self.dir / f"moved-{hard_links}" / "f.safetensors"
                part = self.fetch.part_path(dest)
                other = self.dir / f"theirs-{hard_links}.bin"

                def move_theirs(part=part, other=other) -> None:
                    other.write_bytes(theirs)
                    real_replace(other, part)

                if hard_links:
                    def link(src, dst, *args, part=part, move_theirs=move_theirs, **kwargs):
                        if os.path.basename(str(src)) == part.name:
                            move_theirs()
                        return real_link(src, dst, *args, **kwargs)
                    stack.enter_context(mock.patch.object(self.fetch.os, "link", link))
                else:
                    def move(src, dst, *args, part=part, move_theirs=move_theirs, **kwargs):
                        if os.path.basename(str(src)) == part.name:
                            move_theirs()
                        return real_move(src, dst, *args, **kwargs)
                    stack.enter_context(mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")))
                    stack.enter_context(mock.patch.object(self.fetch, "_move_without_replacing", move))
                with self.assertRaises(self.fetch.FetchError) as caught:
                    self.fetch_into(dest)
                self.assertEqual(caught.exception.code, "changed", caught.exception.text)
                self.assertEqual(dest.read_bytes(), theirs)

    def test_a_file_moved_onto_the_part_name_while_it_is_checked_gets_no_final_name(self) -> None:
        # While the part is read for the last time, another writer moves a file of its own onto the part's name. Where
        # that move is made, that file gets no final name at all: nothing is put in place, and it stays where it is.
        # Windows refuses the move (CPython opens files without FILE_SHARE_DELETE, so the name of an open file is not
        # replaced): the other writer's file stays where it was, and the checked file is put in place. The second case
        # refuses the move as Windows does, so both outcomes are checked on every system.
        for refuse in (False, True):
            with self.subTest("the move refused as on Windows" if refuse else "the move as this system makes it"):
                dest = self.dir / ("refused" if refuse else "moved") / "f.safetensors"
                part = self.fetch.part_path(dest)
                other = self.dir / f"theirs-{'refused' if refuse else 'moved'}.bin"
                refused: list = []

                def move_at_the_end(count: int, refuse=refuse, part=part, other=other, refused=refused) -> None:
                    if count == len(self.data) and not refused and not other.exists() and part.exists():
                        other.write_bytes(b"theirs")
                        try:
                            if refuse:
                                raise PermissionError(errno.EACCES, "Access is denied")
                            os.replace(other, part)
                        except PermissionError:
                            refused.append(count)

                try:
                    outcome = self.fetch_into(dest, checking=move_at_the_end)
                except self.fetch.FetchError as exc:
                    outcome = exc
                if refuse or os.name == "nt":
                    self.assertEqual(refused, [len(self.data)])
                if refused:
                    self.assertIs(outcome, True, getattr(outcome, "text", outcome))
                    self.assertEqual(dest.read_bytes(), self.data)
                    self.assertFalse(os.path.lexists(part))
                    self.assertEqual(other.read_bytes(), b"theirs")
                else:
                    self.assertIsInstance(outcome, self.fetch.FetchError)
                    self.assertEqual(outcome.code, "changed", outcome.text)
                    self.assertFalse(os.path.lexists(dest))
                    self.assertEqual(part.read_bytes(), b"theirs")

    def test_a_part_started_over_from_zero_keeps_only_the_new_bytes(self) -> None:
        # A part from before, and a server that sends the whole file instead of the rest: the part is written anew from
        # its first byte. Stopped after one block, it holds that block only, and the next download goes on from there.
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        part.write_bytes(b"x" * 150_000)
        self.hub.ignore_range = True
        stop = threading.Event()
        with self.assertRaises(self.fetch.Stopped):
            self.fetch_into(dest, stop=stop, progress=lambda count: 0 < count < 150_000 and stop.set())
        self.assertEqual(part.read_bytes(), self.data[:65536])
        self.hub.ignore_range = False
        self.assertTrue(self.fetch_into(dest))
        self.assertEqual(self.hub.requests[-1]["range"], "bytes=65536-")
        self.assertEqual(dest.read_bytes(), self.data)

    def test_a_file_moved_onto_the_part_name_after_the_final_name_stays_beside_the_file(self) -> None:
        # The checked file has its final name (a hard link); before the part's name is removed, another writer puts a file
        # of its own under that name, or a link to the placed file. The download is done and says a file stayed beside
        # it; what the other writer put there stays.
        real_link, real_replace = os.link, os.replace
        for theirs in ("file", "link"):
            with self.subTest(theirs):
                if theirs == "link":
                    self.symlinks_or_skip()
                dest = self.dir / theirs / "f.safetensors"
                part = self.fetch.part_path(dest)
                other = self.dir / f"theirs-{theirs}"

                def link_then_put(src, dst, *args, theirs=theirs, dest=dest, part=part, other=other, **kwargs):
                    real_link(src, dst, *args, **kwargs)
                    if os.path.basename(str(src)) != part.name:
                        return
                    if theirs == "link":
                        os.symlink(dest, other)
                    else:
                        other.write_bytes(b"theirs")
                    real_replace(other, part)

                with mock.patch.object(self.fetch.os, "link", link_then_put):
                    self.assertFalse(self.fetch_into(dest))
                self.assertEqual(dest.read_bytes(), self.data)
                self.assertEqual(os.path.islink(part), theirs == "link")
                self.assertEqual(part.read_bytes(), self.data if theirs == "link" else b"theirs")

    def test_stop_holds_while_the_file_is_read_for_the_last_time(self) -> None:
        # Stop during the last reading of the whole file: nothing is put in place, the part stays whole, and the next
        # download asks Hugging Face for nothing more and puts it in place.
        dest = self.dir / "f.safetensors"
        stop = threading.Event()
        with self.assertRaises(self.fetch.Stopped):
            self.fetch_into(dest, stop=stop, checking=lambda count: stop.set())
        self.assertFalse(os.path.lexists(dest))
        self.assertEqual(self.fetch.part_path(dest).stat().st_size, len(self.data))
        self.assertEqual(len(self.hub.requests), 1)
        self.assertTrue(self.fetch_into(dest))
        self.assertEqual((len(self.hub.requests), dest.read_bytes()), (1, self.data))

    @unittest.skipIf(os.name == "nt", "CreateHardLinkW follows a link given as the source; the check of the final name then fails")
    def test_a_link_put_under_the_part_name_before_the_final_name_gives_its_target_no_second_name(self) -> None:
        # Right before the hard link, the part's name becomes a link to a file elsewhere. The hard link is made to that link
        # itself, never to the file it points to (macOS and the BSDs follow it with a plain link()): the file elsewhere
        # gets no second name in the models folder, and the download ends with "changed".
        self.symlinks_or_skip()
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        private = self.dir / "private"
        private.mkdir()
        elsewhere = private / "elsewhere.bin"
        elsewhere.write_bytes(b"not a model")
        real_link = os.link

        def turn_then_link(src, dst, *args, **kwargs):
            if os.path.basename(str(src)) == part.name:
                os.unlink(part)
                os.symlink(elsewhere, part)
            return real_link(src, dst, *args, **kwargs)

        with mock.patch.object(self.fetch.os, "link", turn_then_link), self.assertRaises(self.fetch.FetchError) as caught:
            self.fetch_into(dest)
        self.assertEqual(caught.exception.code, "changed", caught.exception.text)
        self.assertEqual(os.stat(elsewhere).st_nlink, 1)

    def test_a_file_put_under_the_part_name_during_the_download_is_never_written(self) -> None:
        # No part when the download starts (or an oversized one, which it removes); before the first bytes are written,
        # another writer puts a file of its own under the part's name. The download does not take it as its part: it ends
        # with "changed" and that file stays as it is.
        for before in (None, b"x" * (len(self.data) + 10)):
            with self.subTest(oversized=before is not None):
                dest = self.dir / f"taken-{before is not None}" / "f.safetensors"
                part = self.fetch.part_path(dest)
                if before:
                    dest.parent.mkdir()
                    part.write_bytes(before)
                real_open = self.hub.open

                def answer_and_take(request, timeout=None, part=part):
                    part.write_bytes(b"theirs")
                    return real_open(request, timeout)

                with mock.patch.object(self.hub, "open", answer_and_take), self.assertRaises(self.fetch.FetchError) as caught:
                    self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir,
                                     open_url=self.hub.open)
                self.assertEqual(caught.exception.code, "changed", caught.exception.text)
                self.assertEqual(part.read_bytes(), b"theirs")
                self.assertFalse(os.path.lexists(dest))

    def test_a_resume_answered_from_another_point_keeps_no_old_bytes_when_the_whole_file_does_not_come(self) -> None:
        # A part from before; the resume is answered from another point, so the part starts over and the whole file is asked
        # for, which fails. The page is told no bytes stayed, and none did.
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        part.write_bytes(self.data[:100_000])
        self.hub.range_start = 50_000
        real_open = self.hub.open

        def then_refused(request, timeout=None):
            if self.hub.requests:
                self.hub.requests.append({"url": request.full_url, "range": request.get_header("Range")})
                raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, io.BytesIO(b""))
            return real_open(request, timeout)

        with self.assertRaises(self.fetch.FetchError) as caught:
            self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir, open_url=then_refused)
        self.assertEqual((caught.exception.code, caught.exception.part_kept), ("http", False), caught.exception.text)
        self.assertEqual([r["range"] for r in self.hub.requests], ["bytes=100000-", None])
        self.assertEqual(part.stat().st_size if part.exists() else 0, 0)

    @unittest.skipIf(os.name == "nt", "file modes are POSIX's")
    def test_the_file_gets_the_mode_any_new_file_gets_here(self) -> None:
        # The part, and so the model file, is made as open() makes a new file: 0o666 less the umask (with umask 002 the
        # group may write it, as the person set up).
        old = os.umask(0o002)
        try:
            self.assertTrue(self.fetch_into(self.dir / "f.safetensors"))
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(os.stat(self.dir / "f.safetensors").st_mode), 0o664)

    def test_a_part_that_cannot_be_read_back_stays_and_is_said_to_stay(self) -> None:
        # The last reading of the whole file fails (a read error of the disk or the share): the download ends with that
        # fact, not an unexpected error, and the part stays on record for the next download.
        dest = self.dir / "f.safetensors"
        reads = []

        def failing(fd, count):
            reads.append(fd)
            raise OSError(errno.EIO, "Input/output error")

        with mock.patch.object(self.fetch.os, "read", failing), self.assertRaises(self.fetch.FetchError) as caught:
            self.fetch_into(dest)
        self.assertTrue(reads)
        self.assertEqual((caught.exception.code, caught.exception.part_kept), ("no_read", True), caught.exception.text)
        self.assertEqual(self.fetch.part_path(dest).stat().st_size, len(self.data))
        self.assertFalse(os.path.lexists(dest))

    def test_a_lock_name_another_writer_took_meanwhile_is_not_removed_at_the_end(self) -> None:
        # While the download holds its lock, another writer moves a file of its own onto the lock's name. The download
        # ends and that file stays: the lock's name goes only while it holds the download's own file.
        dest = self.dir / "f.safetensors"
        lock = self.fetch.lock_path(dest)
        self.hub.hold_after = 65536
        ended: dict = {}

        def run() -> None:
            try:
                ended["clean"] = self.fetch_into(dest)
            except Exception as exc:  # noqa: BLE001 - the assertion below names it
                ended["error"] = exc

        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(self.hub.held.wait(10))
        other = self.dir / "theirs.bin"
        other.write_bytes(b"theirs")
        try:
            os.replace(other, lock)
        except PermissionError:
            self.hub.release.set()
            thread.join(20)
            self.skipTest("the name of a file that is open does not change here (Windows)")
        self.hub.release.set()
        thread.join(20)
        self.assertEqual(ended, {"clean": True})
        self.assertEqual(lock.read_bytes() if lock.exists() else None, b"theirs")

    def test_a_part_name_another_writer_took_is_not_removed_when_the_check_fails(self) -> None:
        # The bytes served have another sha256; once they are on disk, another writer moves a file of its own onto the
        # part's name. The failed check drops the download's own bytes, never that file.
        self.hub.content[self.url] = bytes(reversed(self.data))
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        other = self.dir / "theirs.bin"
        real_fsync, real_replace = os.fsync, os.replace
        refused: list = []

        def take(fd: int) -> None:
            real_fsync(fd)
            other.write_bytes(b"theirs")
            try:
                real_replace(other, part)
            except PermissionError:
                refused.append(fd)

        with mock.patch.object(self.fetch.os, "fsync", take), self.assertRaises(self.fetch.FetchError) as caught:
            self.fetch_into(dest)
        if refused:
            self.skipTest("the name of a file that is open does not change here (Windows)")
        self.assertEqual(caught.exception.code, "sha256", caught.exception.text)
        self.assertEqual(part.read_bytes() if part.exists() else None, b"theirs")
        self.assertFalse(dest.exists())

    def test_without_hard_links_a_file_moved_onto_the_final_name_stays_when_the_part_cannot_be_moved(self) -> None:
        # The part cannot be moved onto the final name (another program holds it open), and meanwhile another writer moved
        # a file of its own onto that name. Nothing under the final name is removed: that file stays, and so does the part.
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        other = self.dir / "theirs.bin"
        real_move = self.fetch._move_without_replacing

        def refused(src, dst, *args, **kwargs):
            if os.path.basename(str(src)) != part.name:
                return real_move(src, dst, *args, **kwargs)  # the check of the folder before the first byte
            other.write_bytes(b"theirs")
            os.replace(other, dest)
            raise PermissionError(13, "held open by another program")

        with mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")), \
                mock.patch.object(self.fetch, "_move_without_replacing", refused), mock.patch.object(self.fetch, "LOCKED_PAUSE_S", 0):
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.fetch_into(dest)
        self.assertEqual((caught.exception.code, caught.exception.part_kept), ("locked", True), caught.exception.text)
        self.assertEqual(dest.read_bytes() if dest.exists() else None, b"theirs")
        self.assertEqual(part.stat().st_size, len(self.data))

    def test_without_hard_links_a_file_put_under_the_final_name_after_the_check_keeps_every_byte(self) -> None:
        # Without hard links the folder is checked before the first byte. Afterwards another writer puts a file of its own
        # under the final name: while the part is written, or at the very moment the checked part is moved there. The move
        # never replaces it: the download ends with "exists", that file keeps every byte, and the part stays.
        theirs = made_up("theirs", 4096)
        real_move, real_fsync = self.fetch._move_without_replacing, os.fsync
        for when in ("while the part is written", "as the part is moved"):
            with self.subTest(when=when), contextlib.ExitStack() as stack:
                dest = self.dir / when.replace(" ", "-") / "f.safetensors"
                part = self.fetch.part_path(dest)
                moves: list = []

                def put_theirs(dest=dest) -> None:
                    other = self.dir / "theirs.bin"
                    other.write_bytes(theirs)
                    os.replace(other, dest)

                def fsync(fd, when=when, put_theirs=put_theirs) -> None:
                    real_fsync(fd)
                    if when == "while the part is written":
                        put_theirs()

                def move(src, dst, *args, when=when, part=part, moves=moves, put_theirs=put_theirs, **kwargs):
                    moves.append((os.path.basename(str(dst)), len(self.hub.requests)))
                    if when == "as the part is moved" and os.path.basename(str(src)) == part.name:
                        put_theirs()
                    return real_move(src, dst, *args, **kwargs)

                stack.enter_context(mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")))
                stack.enter_context(mock.patch.object(self.fetch.os, "fsync", fsync))
                stack.enter_context(mock.patch.object(self.fetch, "_move_without_replacing", move))
                requests = len(self.hub.requests)
                with self.assertRaises(self.fetch.FetchError) as caught:
                    self.fetch_into(dest)
                self.assertEqual((caught.exception.code, caught.exception.part_kept), ("exists", True), caught.exception.text)
                self.assertEqual(dest.read_bytes(), theirs)
                self.assertEqual(part.read_bytes(), self.data)
                self.assertEqual(moves[-1], (dest.name, requests + 1))  # the part's move, after its one request
                if os.name != "nt":  # the check, before that request; Windows needs none (a rename never replaces)
                    self.assertEqual((moves[0][0].endswith(self.fetch.PROBE_SUFFIX), moves[0][1]), (True, requests), moves)

    def c_move_failing(self, code: int):  # noqa: ANN201 - what _c_library_move gives
        """A stand-in for the C library's move that never replaces: it fails with ``code`` the way the C call does."""
        import ctypes

        def call(source: bytes, target: bytes) -> int:
            ctypes.set_errno(code)
            return -1
        return ctypes, call

    @unittest.skipIf(os.name == "nt", "Windows moves with a rename, which never replaces, on every file system")
    def test_a_folder_with_neither_hard_links_nor_a_move_that_never_replaces_is_found_before_any_byte(self) -> None:
        # No hard links, and no move that never replaces: the C library has no such call, the system has none (ENOSYS),
        # or the file system lacks the flag (EINVAL on Linux, ENOTSUP on macOS). That is found before the first request:
        # nothing is loaded, a part from before stays as it is (also one larger than the file on record, which a download
        # that goes on removes), no name of the check stays behind, and the fact says why.
        cases = [("no such call", None, None), *((errno.errorcode[code], code, self.c_move_failing(code))
                                                 for code in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP))]
        for name, code, found in cases:
            for kept in (b"", self.data[:65536], self.data + b"x" * 10):
                with self.subTest(name, part_from_before=len(kept)):
                    dest = self.dir / f"{name.replace(' ', '-')}-{len(kept)}" / "f.safetensors"
                    part = self.fetch.part_path(dest)
                    dest.parent.mkdir()
                    if kept:
                        part.write_bytes(kept)
                    requests = len(self.hub.requests)
                    with mock.patch.object(self.fetch.os, "link", side_effect=OSError(errno.EPERM, os.strerror(errno.EPERM))), \
                            mock.patch.object(self.fetch, "_c_library_move", return_value=found):
                        with self.assertRaises(self.fetch.FetchError) as caught:
                            self.fetch_into(dest)
                    self.assertEqual((caught.exception.code, caught.exception.part_kept), ("no_safe_move", bool(kept)),
                                     caught.exception.text)
                    self.assertIn(f"Neither a hard link nor a move that never replaces a file works in {dest.parent} (hard link: "
                                  f"{os.strerror(errno.EPERM)}; move: {os.strerror(errno.ENOSYS if found is None else code)})",
                                  caught.exception.text)
                    self.assertEqual(len(self.hub.requests), requests)
                    self.assertEqual(sorted(p.name for p in dest.parent.iterdir()), [part.name] if kept else [])
                    if kept:
                        self.assertEqual(part.read_bytes(), kept)

    def test_a_folder_with_hard_links_but_no_move_that_never_replaces_still_gets_the_file(self) -> None:
        # Some shares have hard links but no move that never replaces (EINVAL): the check passes with a hard link, and the
        # file is put in place.
        dest = self.dir / "f.safetensors"
        with mock.patch.object(self.fetch, "_c_library_move", return_value=self.c_move_failing(errno.EINVAL)):
            self.assertTrue(self.fetch_into(dest))
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["f.safetensors"])

    @unittest.skipIf(os.name == "nt", "Windows needs no check of the folder: its rename never replaces")
    def test_a_check_that_fails_in_another_way_proves_nothing_and_the_download_goes_on(self) -> None:
        # The move of the check fails for another reason than missing support (an I/O error), or there is no such move and
        # the hard link of the check fails for another reason (no space for a moment): neither says that the folder lacks
        # a way, so the download goes on and the file gets its name with a hard link.
        real_link = os.link

        def link(src, dst, *args, **kwargs):
            if str(dst).endswith(self.fetch.PROBE_SUFFIX):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_link(src, dst, *args, **kwargs)

        for name, code, patch_link in (("the move fails with EIO", errno.EIO, False),
                                       ("no move, the hard link fails with ENOSPC", errno.EINVAL, True)):
            with self.subTest(name), contextlib.ExitStack() as stack:
                dest = self.dir / name.replace(" ", "-").replace(",", "") / "f.safetensors"
                stack.enter_context(mock.patch.object(self.fetch, "_c_library_move", return_value=self.c_move_failing(code)))
                if patch_link:
                    stack.enter_context(mock.patch.object(self.fetch.os, "link", link))
                self.assertTrue(self.fetch_into(dest))
                self.assertEqual(dest.read_bytes(), self.data)
                self.assertEqual(sorted(p.name for p in dest.parent.iterdir()), ["f.safetensors"])

    @unittest.skipIf(os.name == "nt", "Windows moves with a rename, which never replaces, on every file system")
    def test_a_checked_part_that_can_get_its_name_neither_way_stays_and_the_fact_says_why(self) -> None:
        # The check before the first byte passed with a hard link, but the checked part gets none, and there is no move that
        # never replaces: the part stays as it is, nothing is under the final name, and the fact says why.
        dest = self.dir / "f.safetensors"
        part = self.fetch.part_path(dest)
        real_link = os.link

        def link(src, dst, *args, **kwargs):
            if os.path.basename(str(src)) == part.name:
                raise OSError(errno.EPERM, "no hard links here")
            return real_link(src, dst, *args, **kwargs)

        with mock.patch.object(self.fetch.os, "link", link), \
                mock.patch.object(self.fetch, "_c_library_move", return_value=self.c_move_failing(errno.EINVAL)):
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.fetch_into(dest)
        self.assertEqual((caught.exception.code, caught.exception.part_kept), ("no_safe_move", True), caught.exception.text)
        self.assertIn(f"the checked file stayed as {part.name}", caught.exception.text)
        self.assertEqual(part.read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), [part.name])
        self.assertEqual(len(self.hub.requests), 1)

    @unittest.skipIf(os.name == "nt", "Windows needs no check of the folder: its rename never replaces")
    def test_the_names_the_folder_is_checked_with_are_removed_only_while_they_hold_the_downloads_own_file(self) -> None:
        # Right after the check used them (the move, or the hard link where there is no move that never replaces), another
        # writer puts files of its own under the names the folder is checked with. Those files stay byte for byte, and the
        # download goes on and puts its file in place.
        real_move, real_link = self.fetch._move_without_replacing, os.link
        for way in ("move", "hard link"):
            with self.subTest(way=way), contextlib.ExitStack() as stack:
                dest = self.dir / way.replace(" ", "-") / "f.safetensors"
                taken: list = []

                def take(*names, taken=taken) -> None:
                    for name in map(Path, names):
                        other = self.dir / "theirs.bin"
                        other.write_bytes(b"theirs " + name.name.encode())
                        os.replace(other, name)
                        taken.append(name)

                def move(src, dst, *args, take=take, **kwargs) -> None:
                    real_move(src, dst, *args, **kwargs)
                    if str(dst).endswith(self.fetch.PROBE_SUFFIX):
                        take(dst)

                def link(src, dst, *args, take=take, **kwargs) -> None:
                    real_link(src, dst, *args, **kwargs)
                    if str(dst).endswith(self.fetch.PROBE_SUFFIX):
                        take(src, dst)

                if way == "move":
                    stack.enter_context(mock.patch.object(self.fetch, "_move_without_replacing", move))
                else:
                    stack.enter_context(mock.patch.object(self.fetch, "_c_library_move", return_value=self.c_move_failing(errno.EINVAL)))
                    stack.enter_context(mock.patch.object(self.fetch.os, "link", link))
                self.assertTrue(self.fetch_into(dest))
                self.assertEqual(dest.read_bytes(), self.data)
                self.assertEqual(len(taken), 1 if way == "move" else 2)
                for name in taken:
                    self.assertEqual(name.read_bytes(), b"theirs " + name.name.encode())
                self.assertEqual(sorted(p.name for p in dest.parent.iterdir()), sorted([dest.name, *(name.name for name in taken)]))

    def test_an_interrupted_download_goes_on_from_its_part_on_both_ways_of_putting_it_in_place(self) -> None:
        # Stopped after its first block, then started again: only the rest is asked for, the whole file is checked and put
        # in place, with hard links and without. A kept part whose bytes were changed meanwhile at the same length fails
        # its check and is removed, and the next download starts from zero.
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links), contextlib.ExitStack() as stack:
                if not hard_links:
                    stack.enter_context(mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")))
                dest = self.dir / f"resumed-{hard_links}" / "f.safetensors"
                part = self.fetch.part_path(dest)
                stop = threading.Event()
                with self.assertRaises(self.fetch.Stopped):
                    self.fetch_into(dest, stop=stop, progress=lambda count, stop=stop: count >= 65536 and stop.set())
                self.assertEqual((part.stat().st_size, os.path.lexists(dest)), (65536, False))
                self.assertTrue(self.fetch_into(dest))
                self.assertEqual(self.hub.requests[-1]["range"], "bytes=65536-")
                self.assertEqual(dest.read_bytes(), self.data)
                self.assertEqual(sorted(p.name for p in dest.parent.iterdir()), ["f.safetensors"])
                changed = dest.with_name("g.safetensors")
                kept = bytearray(self.data[:100_000])
                kept[5000] ^= 0xFF
                self.fetch.part_path(changed).write_bytes(bytes(kept))
                with self.assertRaises(self.fetch.FetchError) as caught:
                    self.fetch_into(changed)
                self.assertEqual(caught.exception.code, "sha256", caught.exception.text)
                self.assertEqual(self.hub.requests[-1]["range"], "bytes=100000-")
                self.assertFalse(self.fetch.part_path(changed).exists())
                self.assertTrue(self.fetch_into(changed))
                self.assertEqual(self.hub.requests[-1]["range"], None)
                self.assertEqual(changed.read_bytes(), self.data)

    def test_each_block_is_counted_just_before_it_is_written_and_a_restart_from_zero_counts_again(self) -> None:
        # wrote() gets the length of each block before the block reaches the part: a part from before that is read back
        # counts nothing, the rest after a Range counts once, a part started over from zero after a 200 to a Range counts
        # whole, and a block whose writing fails still counts.
        for name, kept, ignore_range, counted_bytes in (("from zero", 0, False, 200_000), ("resumed", 65536, False, 200_000 - 65536),
                                                        ("started over", 150_000, True, 200_000)):
            with self.subTest(name):
                dest = self.dir / name.replace(" ", "-") / "f.safetensors"
                dest.parent.mkdir()
                part = self.fetch.part_path(dest)
                if kept:
                    part.write_bytes(self.data[:kept])
                self.hub.ignore_range = ignore_range
                counted: list = []
                before: list = []

                def wrote(count: int, part=part, counted=counted, before=before) -> None:
                    before.append(part.stat().st_size)
                    counted.append(count)

                self.assertTrue(self.fetch_into(dest, wrote=wrote))
                self.assertEqual(sum(counted), counted_bytes)
                self.assertTrue(all(0 < count <= self.fetch.CHUNK_BYTES for count in counted), counted)
                start = 0 if ignore_range else kept
                self.assertEqual(before, [start + sum(counted[:i]) for i in range(len(counted))])  # not written yet
                self.assertEqual(dest.read_bytes(), self.data)
        self.hub.ignore_range = False
        dest = self.dir / "full" / "f.safetensors"
        real_open = open
        writes: list = []

        class Full(io.FileIO):
            def write(self, block) -> int:  # the second block fails as it is written
                writes.append(len(block))
                if len(writes) == 2:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return super().write(block)

        def opened(file, mode="r", *args, **kwargs):
            if isinstance(file, int) and mode == "wb":
                return Full(file, "wb", closefd=False)
            return real_open(file, mode, *args, **kwargs)

        counted = []
        with mock.patch.object(self.fetch, "open", opened, create=True), self.assertRaises(self.fetch.FetchError) as caught:
            self.fetch_into(dest, wrote=counted.append)
        self.assertEqual(caught.exception.code, "disk_full", caught.exception.text)
        self.assertEqual(counted, writes)

    def test_without_hard_links_a_second_download_of_one_file_is_refused_and_then_finds_it_in_place(self) -> None:
        # Two downloads of one file at once on a file system without hard links: the second is refused while the first
        # holds the file; once the first is done, the second finds the file under its name and leaves it.
        dest = self.dir / "f.safetensors"
        self.hub.hold_after = 131072
        first: dict = {}

        def run_first() -> None:
            try:
                first["clean"] = self.fetch_into(dest)
            except Exception as exc:  # noqa: BLE001 - the assertion below names it
                first["error"] = exc

        with mock.patch.object(self.fetch.os, "link", side_effect=OSError(1, "no hard links here")):
            thread = threading.Thread(target=run_first)
            thread.start()
            self.assertTrue(self.hub.held.wait(10))
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.fetch_into(dest)
            self.assertEqual(caught.exception.code, "busy")
            self.hub.release.set()
            thread.join(20)
            self.assertEqual(first, {"clean": True})
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.fetch_into(dest)
        self.assertEqual(caught.exception.code, "exists")
        self.assertEqual(len(self.hub.requests), 1)
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["f.safetensors"])

    def test_a_server_that_sends_a_trickle_ends_with_connection_and_keeps_the_part(self) -> None:
        dest = self.dir / "f.safetensors"
        ended = threading.Event()

        class Trickle(FakeResponse):
            def read1(self, size: int = -1) -> bytes:  # one byte every 10 ms, without end
                if ended.wait(0.01):
                    return b""
                self.sent += 1
                return self.data[self.sent - 1:self.sent]

        outcome: dict = {}

        def run() -> None:
            try:
                self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir,
                                 open_url=lambda request, timeout=None: Trickle(self.data, 200, self.url, self.hub))
            except self.fetch.FetchError as exc:
                outcome.update(code=exc.code, kept=exc.part_kept, text=exc.text)

        with mock.patch.object(self.fetch, "MIN_PROGRESS_S", 0.5), mock.patch.object(self.fetch, "MIN_PROGRESS_BYTES", 1000):
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(10)
        trickling = thread.is_alive()
        ended.set()
        thread.join(5)
        self.assertFalse(trickling, "a trickle held the download with no end")
        self.assertEqual((outcome["code"], outcome["kept"]), ("connection", True), outcome)
        self.assertIn("sent less than 0.001 MB in 0.5 s", outcome["text"])
        self.assertGreater(self.fetch.part_path(dest).stat().st_size, 0)

    def test_after_a_good_start_a_trickle_still_ends_the_download(self) -> None:
        # The minimum progress is counted per window, each window anew: a first burst does not buy a trickle the line.
        dest = self.dir / "f.safetensors"
        ended = threading.Event()

        class Burst(FakeResponse):
            def read1(self, size: int = -1) -> bytes:  # 5 000 bytes at once, then one byte every 10 ms
                if self.sent < 5000:
                    self.sent = 5000
                    return self.data[:5000]
                if ended.wait(0.01):
                    return b""
                self.sent += 1
                return self.data[self.sent - 1:self.sent]

        outcome: dict = {}

        def run() -> None:
            try:
                self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir,
                                 open_url=lambda request, timeout=None: Burst(self.data, 200, self.url, self.hub))
            except self.fetch.FetchError as exc:
                outcome.update(code=exc.code, kept=exc.part_kept)

        with mock.patch.object(self.fetch, "MIN_PROGRESS_S", 0.5), mock.patch.object(self.fetch, "MIN_PROGRESS_BYTES", 1000):
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(10)
        trickling = thread.is_alive()
        ended.set()
        thread.join(5)
        self.assertFalse(trickling, "after a first burst a trickle held the download with no end")
        self.assertEqual(outcome, {"code": "connection", "kept": True})
        self.assertGreater(self.fetch.part_path(dest).stat().st_size, 5000)

    def test_a_file_already_under_the_final_name_is_found_before_any_byte(self) -> None:
        # One that arrived after the route looked and before the claim: found under the claim, before a request.
        dest = self.dir / "f.safetensors"
        dest.write_bytes(b"theirs")
        with self.assertRaises(self.fetch.FetchError) as caught:
            self.run_fetch(dest)
        self.assertEqual((caught.exception.code, caught.exception.text), ("exists", "A file of this name is already in the folder; it was left as it is"))
        self.assertEqual(self.hub.requests, [])
        self.assertEqual(dest.read_bytes(), b"theirs")
        self.assertFalse(self.fetch.part_path(dest).exists())

    def test_a_lock_file_that_cannot_be_written_is_named(self) -> None:
        # A <name>.continuo-lock left behind read-only made every later download of that file fail with "The folder ...
        # could not be written", though the folder is writable. Where the system lets this process write it anyway (root
        # on POSIX), the refusal is a stand-in for the system's.
        dest = self.dir / "f.safetensors"
        lock = self.fetch.lock_path(dest)
        real_open = os.open

        def refused(path, flags, *args):
            if os.path.basename(str(path)) == lock.name:
                raise PermissionError(13, "Permission denied", str(path))
            return real_open(path, flags, *args)

        lock.write_text("4242", encoding="ascii")
        os.chmod(lock, 0o444)
        self.addCleanup(lambda: os.chmod(lock, 0o666) if lock.exists() else None)
        try:
            os.close(os.open(lock, os.O_RDWR))
            stand_in = True
        except PermissionError:
            stand_in = False
        with mock.patch.object(self.fetch.os, "open", refused) if stand_in else contextlib.nullcontext():
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.run_fetch(dest)
        self.assertEqual((caught.exception.code, caught.exception.text),
                         ("no_write", f"The lock file {lock.name} in {self.dir} could not be written (Permission denied)"))
        self.assertEqual(self.hub.requests, [])
        os.chmod(lock, 0o666)
        lock.unlink()
        with mock.patch.object(self.fetch.os, "open", refused), self.assertRaises(self.fetch.FetchError) as caught:
            self.run_fetch(dest)  # no lock file there: the folder itself could not be written
        self.assertEqual(caught.exception.text, f"The folder {self.dir.name} could not be written (Permission denied)")

    def test_stop_and_a_deadline_hold_while_the_answer_is_still_on_its_way(self) -> None:
        # TIMEOUT_S holds per receive: a server that sends its headers a byte at a time held the line after Stop. Here an
        # answer (or an HTTP error, which holds the connection too) comes only when the test lets it; one that comes after
        # Stop or the deadline is closed unread.
        closed: list[str] = []

        class Late:
            def close(self) -> None:
                closed.append("answer")

        class Connection(io.BytesIO):
            def close(self) -> None:
                closed.append("error")
                super().close()

        def on_its_way(release: threading.Event, refused: bool = False):
            self.addCleanup(release.set)

            def open_url(request, timeout=None):
                release.wait(30)
                if refused:
                    raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, Connection(b""))
                return Late()
            return open_url

        def closed_soon(count: int) -> list[str]:
            deadline = time.monotonic() + 5
            while len(closed) < count and time.monotonic() < deadline:
                time.sleep(0.02)
            return closed

        dest = self.dir / "f.safetensors"
        digest = hashlib.sha256(self.data).hexdigest()
        stop, first = threading.Event(), threading.Event()
        ended: dict = {}

        def run() -> None:
            try:
                self.fetch.fetch(self.url, dest, len(self.data), digest, base=self.dir, stop=stop, open_url=on_its_way(first))
            except BaseException as exc:  # noqa: BLE001 - the assertion below names it
                ended["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        time.sleep(0.3)
        stop.set()
        thread.join(3)
        self.assertFalse(thread.is_alive(), "Stop did not end a download whose answer was still on its way")
        self.assertIsInstance(ended.get("error"), self.fetch.Stopped)
        first.set()  # the answer comes after Stop
        self.assertEqual(closed_soon(1), ["answer"])
        second = threading.Event()
        with mock.patch.object(self.fetch, "ANSWER_S", 0.5), self.assertRaises(self.fetch.FetchError) as caught:
            began = time.monotonic()
            self.fetch.fetch(self.url, dest, len(self.data), digest, base=self.dir, open_url=on_its_way(second, refused=True))
        self.assertLess(time.monotonic() - began, 5)
        self.assertEqual((caught.exception.code, caught.exception.text), ("connection", "Hugging Face did not answer within 0.5 s"))
        second.set()  # an HTTP error comes after the deadline
        self.assertEqual(closed_soon(2), ["answer", "error"])
        self.assertTrue(self.run_fetch(dest))  # neither left a claim behind
        self.assertEqual(dest.read_bytes(), self.data)

    def test_only_subfolders_below_the_folder_of_its_kind_are_created(self) -> None:
        kind = self.dir / "loras"
        dest = kind / "krea2" / "deeper" / "f.safetensors"
        with self.assertRaises(self.fetch.FetchError) as caught:
            self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=kind, open_url=self.hub.open)
        self.assertEqual(caught.exception.code, "no_folder")
        self.assertFalse(kind.exists())
        self.assertEqual(self.hub.requests, [])
        kind.mkdir()
        self.assertTrue(self.fetch.fetch(self.url, dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=kind, open_url=self.hub.open))
        self.assertEqual(dest.read_bytes(), self.data)
        with self.assertRaises(self.fetch.FetchError) as caught:  # a destination outside the folder of its kind
            self.fetch.fetch(self.url, self.dir / "elsewhere" / "f.safetensors", len(self.data), hashlib.sha256(self.data).hexdigest(),
                             base=kind, open_url=self.hub.open)
        self.assertEqual(caught.exception.code, "no_folder")
        self.assertFalse((self.dir / "elsewhere").exists())

    def test_the_disclosures_name_every_host_a_download_may_follow_and_the_files_it_leaves(self) -> None:
        data = json.loads((Path(__file__).resolve().parents[2] / "scripts" / "catalog-disclosures.json").read_text(encoding="utf-8"))
        for host in ("cdn-lfs.hf.co", "cas-bridge.xethub.hf.co", "cdn.huggingface.co"):
            self.assertTrue(self.fetch.file_host_allowed(f"https://{host}/x"), host)
        self.assertIn("*.hf.co and *.huggingface.co", data["network_hosts"]["huggingface.co"])
        models = [line for line in data["state_locations"] if line.startswith("ComfyUI's models folder")]
        self.assertEqual(len(models), 1, data["state_locations"])
        for name in (PART, self.fetch.LOCK_SUFFIX, self.fetch.PROBE_SUFFIX, "Download in the Image model picker"):
            self.assertIn(name, models[0])

    def test_only_a_pinned_hugging_face_address_is_fetched(self) -> None:
        pin = "/resolve/" + "c" * 40 + "/"
        for url in ("https://huggingface.co/o/r/resolve/main/f.safetensors", "http://huggingface.co/o/r" + pin + "f.safetensors",
                    "https://example.com/o/r" + pin + "f.safetensors",
                    # a ".", ".." or empty part, also percent-encoded: Hugging Face would answer with another file
                    "https://huggingface.co/o/r" + pin + "../../other/r/resolve/main/f.safetensors", "https://huggingface.co/o/r" + pin + "./f.safetensors",
                    "https://huggingface.co/o/r" + pin + "sub/%2e%2e/f.safetensors", "https://huggingface.co/o/r" + pin + "sub/%2E/f.safetensors",
                    "https://huggingface.co/o/r" + pin + "sub//f.safetensors", "https://huggingface.co/../r" + pin + "f.safetensors",
                    "https://huggingface.co/o/r" + pin + "x/%2e%2e%2fother/f.safetensors", "https://huggingface.co/o/r" + pin + "x/..%5cf.safetensors",
                    "https://huggingface.co/o/.." + pin + "f.safetensors"):
            with self.assertRaises(self.fetch.FetchError) as caught:
                self.fetch.fetch(url, self.dir / "f.safetensors", len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir,
                                 open_url=self.hub.open)
            self.assertEqual(caught.exception.code, "no_source")
            self.assertFalse(self.fetch.pinned(url), url)
        self.assertEqual(self.hub.requests, [])
        self.assertTrue(self.fetch.pinned("https://huggingface.co/o/r" + pin + "sub/f.v1..2.safetensors"))


class ModelFetchNetworkTests(unittest.TestCase):
    """The real opener of generation/model_fetch.py (urllib with its redirect rule, TLS, headers, timeout) against
    Hugging Face's stand-in over real HTTPS on 127.0.0.1 (tests/backend/loopback_https.py): no request leaves this
    computer, nothing inside model_fetch is replaced."""

    @classmethod
    def setUpClass(cls) -> None:
        from tests.backend.loopback_https import LoopbackHub
        cls.fetch = load_model_fetch()
        cls.folder = tempfile.TemporaryDirectory()
        cls.net = LoopbackHub(Path(cls.folder.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.net.close()
        cls.folder.cleanup()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.net.requests.clear()
        self.net.answers.clear()
        self.net.route = "trusted"
        self.data = made_up("network", 300_000)
        self.path = "/o/r/resolve/" + "d" * 40 + "/f.safetensors"
        self.url = "https://huggingface.co" + self.path
        self.dest = self.dir / "f.safetensors"

    def run_fetch(self, **env: str) -> bool:
        with self.net.online(**env):
            return self.fetch.fetch(self.url, self.dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir)

    def refused(self, code: str, **env: str):
        with self.assertRaises(self.fetch.FetchError) as caught:
            self.run_fetch(**env)
        self.assertEqual(caught.exception.code, code, caught.exception.text)
        return caught.exception

    def test_the_real_opener_follows_hugging_face_to_its_file_host_with_no_token_or_cookie(self) -> None:
        self.net.answers[("huggingface.co", self.path)] = self.net.redirect("https://cas-bridge.xethub.hf.co/xet/f?sig=1")
        self.net.answers[("cas-bridge.xethub.hf.co", "/xet/f?sig=1")] = self.net.file(self.data)
        self.assertTrue(self.run_fetch(HF_TOKEN="hf_" + "t" * 34))
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual([(r["server"], r["host"], r["path"]) for r in self.net.requests],
                         [("trusted", "huggingface.co", self.path), ("trusted", "cas-bridge.xethub.hf.co", "/xet/f?sig=1")])
        for request in self.net.requests:
            self.assertNotIn("authorization", request["headers"])
            self.assertNotIn("cookie", request["headers"])
            self.assertEqual(request["headers"]["user-agent"], "continuo-model-download")

    def test_a_redirect_to_plain_http_to_another_host_or_to_this_computer_is_refused(self) -> None:
        port = self.net.port("trusted")
        # file: is refused by urllib itself before the redirect rule is asked (HTTP 302 on record as the answer).
        for target, host, code in (("http://cas-bridge.xethub.hf.co/x", "cas-bridge.xethub.hf.co", "redirect"),
                                   ("https://evilhf.co/x", "evilhf.co", "redirect"), (f"https://127.0.0.1:{port}/x", "127.0.0.1", "redirect"),
                                   ("https://huggingface.co.evil.example/x", None, "redirect"), ("file:///etc/hosts", None, "http")):
            with self.subTest(target=target):
                self.net.requests.clear()
                self.net.answers[("huggingface.co", self.path)] = self.net.redirect(target)
                if host:
                    self.net.answers[(host, "/x")] = self.net.file(self.data)
                self.refused(code)
                self.assertEqual([r["host"] for r in self.net.requests], ["huggingface.co"])  # the target was never asked
                self.assertFalse(self.dest.exists())
                self.assertFalse(self.fetch.part_path(self.dest).exists())

    def test_more_than_ten_hops_end_the_download(self) -> None:
        for hop in range(12):
            here = self.path if hop == 0 else f"/hop{hop}"
            self.net.answers[("huggingface.co", here)] = self.net.redirect(f"https://huggingface.co/hop{hop + 1}")
        error = self.refused("http")
        self.assertIn("HTTP 302", error.text)
        self.assertLessEqual(len(self.net.requests), 11)

    def test_a_part_is_resumed_from_its_size_and_a_range_from_another_point_starts_it_over(self) -> None:
        self.fetch.part_path(self.dest).write_bytes(self.data[:100_000])
        self.net.answers[("huggingface.co", self.path)] = self.net.file(self.data)
        self.assertTrue(self.run_fetch())
        self.assertEqual(self.net.requests[0]["headers"]["range"], "bytes=100000-")
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.dest.unlink()
        self.net.requests.clear()
        self.fetch.part_path(self.dest).write_bytes(self.data[:100_000])
        self.net.answers[("huggingface.co", self.path)] = self.net.file(self.data, start_at=0)  # 206 with bytes 0-...
        self.assertTrue(self.run_fetch())
        self.assertEqual([r["headers"].get("range") for r in self.net.requests], ["bytes=100000-", None])
        self.assertEqual(self.dest.read_bytes(), self.data)

    def test_a_line_that_breaks_off_or_a_short_body_keeps_the_part_and_resume_finishes_it(self) -> None:
        # A line cut after 120 000 of 300 000 announced bytes reads as the end of the body (http.client's read1) or, where
        # the system resets it, as an error; a server that sends a short file ends cleanly. Both keep what arrived.
        for answer, codes in ((self.net.file(self.data, cut_after=120_000), ("short", "connection")), (self.net.file(self.data[:120_000]), ("short",))):
            with self.subTest(codes=codes):
                self.net.requests.clear()
                self.net.answers[("huggingface.co", self.path)] = answer
                with self.assertRaises(self.fetch.FetchError) as caught:
                    self.run_fetch()
                error = caught.exception
                self.assertIn(error.code, codes, error.text)
                self.assertTrue(error.part_kept)
                self.assertEqual(self.fetch.part_path(self.dest).stat().st_size, 120_000)
                self.assertFalse(self.dest.exists())
                self.net.answers[("huggingface.co", self.path)] = self.net.file(self.data)
                self.assertTrue(self.run_fetch())
                self.assertEqual(self.net.requests[-1]["headers"]["range"], "bytes=120000-")
                self.assertEqual(self.dest.read_bytes(), self.data)
                self.dest.unlink()

    def test_a_body_longer_than_the_record_is_refused_and_removed(self) -> None:
        self.net.answers[("huggingface.co", self.path)] = self.net.file(self.data + b"more than on record")
        error = self.refused("size")
        self.assertIn(f"more than the {len(self.data)} bytes on record", error.text)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.fetch.part_path(self.dest).exists())

    def test_a_certificate_this_computer_does_not_trust_is_refused(self) -> None:
        self.net.route = "untrusted"
        self.net.answers[("huggingface.co", self.path)] = self.net.file(self.data)
        self.refused("connection")
        self.assertEqual(self.net.requests, [])  # the request never got past the handshake
        self.assertFalse(self.dest.exists())

    def stopped_while_on_its_way(self, arrived) -> None:
        """Start a download, set Stop once ``arrived()`` (the request is on its way) and require it to end at once."""
        stop = threading.Event()
        ended: dict = {}

        def run() -> None:
            try:
                with self.net.online():
                    self.fetch.fetch(self.url, self.dest, len(self.data), hashlib.sha256(self.data).hexdigest(), base=self.dir, stop=stop)
            except BaseException as exc:  # noqa: BLE001 - the assertion below names it
                ended["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not arrived() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(arrived())
        time.sleep(0.3)
        stop.set()
        thread.join(3)
        stuck = thread.is_alive()
        self.net.released.set()  # the servers let go, so a download that did not stop ends too
        self.net.servers["silent"].drop()
        thread.join(30)
        self.net.released.clear()
        self.assertFalse(stuck, "Stop did not end the download")
        self.assertIsInstance(ended.get("error"), self.fetch.Stopped)
        self.assertFalse(self.dest.exists())

    def test_stop_ends_a_download_while_the_server_still_sends_its_headers(self) -> None:
        # Headers sent a byte at a time held the line for 36 s after Stop.
        self.net.answers[("huggingface.co", self.path)] = self.net.trickle(self.data, 0.1)
        self.stopped_while_on_its_way(lambda: bool(self.net.requests))

    def test_stop_ends_a_download_while_the_tls_handshake_runs(self) -> None:
        self.net.route = "silent"
        self.stopped_while_on_its_way(lambda: bool(self.net.servers["silent"].held))

    def test_a_server_that_stalls_ends_with_connection_and_keeps_the_part(self) -> None:
        self.net.answers[("huggingface.co", self.path)] = self.net.stall(self.data, 65536)
        ended: dict = {}

        def run() -> None:
            try:
                self.run_fetch()
            except self.fetch.FetchError as exc:
                ended["code"], ended["kept"] = exc.code, exc.part_kept

        with mock.patch.object(self.fetch, "TIMEOUT_S", 1):
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(20)
        stalled = thread.is_alive()
        self.net.released.set()  # the server lets go, so a download without a timeout ends too
        thread.join(10)
        self.net.released.clear()
        self.assertFalse(stalled, "the download waited on a stalled server with no end")
        self.assertEqual(ended, {"code": "connection", "kept": True})
        self.assertEqual(self.fetch.part_path(self.dest).stat().st_size, 65536)


if __name__ == "__main__":
    unittest.main()
