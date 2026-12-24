"""The routes take a pinned model file in a subfolder on an engine that lists it with its own separator (#47).

ComfyUI lists ``krea2/x.safetensors`` on Linux and macOS and ``krea2\\x.safetensors`` on Windows. The pinned Krea 2
Edit V2 graphs carry ``krea2\\...`` and a LoRA chain carries this computer's separator, so every check of a model file
against the engine's lists compares by path, and the prompt goes out with the engine's spelling. Each test runs the
real routes, the real ComfyUI client and a stand-in engine on 127.0.0.1 that reports its system in ``/system_stats``,
lists every model file of the pinned graphs with that system's separator in ``/object_info`` and keeps every body sent
to ``/prompt``: health, admission and submit with the pinned graph; the area edit (Kroma, Turbo); a LoRA chain on a
Create target. What is stored (the pinned graphs, the request snapshots) is not part of this: the engine's spelling
exists on the wire only.
"""
from __future__ import annotations

import copy
import importlib
import json
import os
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend import test_image_edit as support
from tests.backend.engine_inputs import declare_sent
from tests.backend.helpers import repository_root, own_name

GENERAL, IDENTITY, CREATE = "krea2-general-edit-v2", "krea2-identity-edit-v2", "anima-turbo-create-v1"
GENERAL_LORA = "krea2\\krea2_general_edit_v2.safetensors"  # pinned, written on Windows
IDENTITY_LORA = "krea2\\krea2_identity_edit_v2.safetensors"
KROMA = "kroma-v0.3.1-turbo-opd-int8-convrot.safetensors"  # the area edit's Replace model (krea2_edit_adapter)
CHAIN_LORA = "styles/anima-style-f.safetensors"  # a LoRA the artist picks: stored with "/"
FILE_INPUTS = ("unet_name", "clip_name", "vae_name", "lora_name", "ckpt_name", "model_name")


def _pinned_files() -> dict[tuple[str, str], list[str]]:
    """(class, input) -> every model file a pinned graph loads there, as the graph writes it."""
    files: dict[tuple[str, str], list[str]] = {}
    for path in sorted((repository_root() / "workflows").glob("*/workflow-api.json")):
        graph = json.loads(path.read_text(encoding="utf-8"))
        for node in graph.values() if isinstance(graph, dict) else ():
            for name, value in (node.get("inputs") or {}).items() if isinstance(node, dict) else ():
                if name in FILE_INPUTS and type(value) is str:
                    listed = files.setdefault((node["class_type"], name), [])
                    if value not in listed:
                        listed.append(value)
    files.setdefault(("UNETLoader", "unet_name"), []).append(KROMA)
    for loader in ("LoraLoaderModelOnly", "LoraLoader"):
        files.setdefault((loader, "lora_name"), []).append(CHAIN_LORA)
    return files


def _slots() -> dict[str, dict[str, dict[str, list]]]:
    """class -> group -> input -> the schema the targets of these tests pinned (their slots)."""
    slots: dict[str, dict[str, dict[str, list]]] = {}
    for target in (GENERAL, IDENTITY, CREATE):
        manifest = json.loads((repository_root() / "workflows" / target / "manifest.json").read_text(encoding="utf-8"))
        for slot in manifest["slots"]:
            group = slots.setdefault(slot["class_type"], {"required": {}, "optional": {}})[slot["schema_group"]]
            group.setdefault(slot["input_name"], copy.deepcopy(slot["schema"]))
    return slots


class _Engine:
    """A stand-in ComfyUI on ``system``: every model file listed with that system's separator."""

    def __init__(self, system: str, separator: str) -> None:
        self.system, self.separator = system, separator
        self.posted: list[dict] = []
        self.uploads: list[str] = []
        self.pictures: dict[str, bytes] = {}
        self.files = {key: [name.replace("\\", "/").replace("/", separator) for name in names]
                      for key, names in _pinned_files().items()}
        self.slots = _slots()
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                return None

            def _send(self, code: int, data: bytes, kind: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _json(self, payload) -> None:
                self._send(200, json.dumps(payload).encode("utf-8"))

            def do_GET(self) -> None:  # noqa: N802 - http.server hook
                path, _, query = self.path.partition("?")
                if path == "/system_stats":
                    return self._json({"system": {"os": engine.system, "comfyui_version": "0.45.1"}, "devices": []})
                if path.startswith("/object_info/"):
                    name = path[len("/object_info/"):]
                    return self._json({name: engine.object_info(name)})
                if path == "/queue":
                    return self._json({"queue_running": [], "queue_pending": []})
                if path.startswith("/history"):
                    return self._json({})
                if path == "/view":
                    name = re.search(r"filename=([^&]*)", query)
                    picture = engine.pictures.get(name.group(1) if name else "")
                    return self._send(200, picture, "image/png") if picture else self._send(404, b"{}")
                return self._send(404, b"{}")

            def do_POST(self) -> None:  # noqa: N802 - http.server hook
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/upload/image":
                    start = body.index(b'filename="') + len(b'filename="')
                    name = body[start:body.index(b'"', start)].decode()
                    engine.uploads.append(name)
                    return self._json({"name": name, "subfolder": "", "type": "temp"})
                if self.path == "/prompt":
                    engine.posted.append(json.loads(body))
                    return self._json({"prompt_id": f"p-{len(engine.posted)}", "number": len(engine.posted), "node_errors": {}})
                return self._send(404, b"{}")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self.server.server_address[1]}"

    def object_info(self, name: str) -> dict:
        schema = copy.deepcopy(self.slots.get(name, {"required": {}, "optional": {}}))
        for (class_type, field), names in self.files.items():
            if class_type == name:
                schema["optional"].pop(field, None)
                schema["required"][field] = [list(names), {}]
        return declare_sent(name, {"input": schema})

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Routes(support.RouteTests):
    """The real routes on a real composition root; the real ComfyUI client asks the stand-in engine. Only the source
    picture's own Krea 2 Create job is a stand-in (support.RouteTests), so the edits have a published picture."""

    system, separator = "posix", "/"

    async def asyncSetUp(self) -> None:
        self.api = support.Modules.load()
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name) / "home"
        self.composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        self.endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        self.engine = _Engine(self.system, self.separator)
        self.apple = support._picture(1024, 1024)
        self.engine.pictures["ComfyUI_temp_src_.png"] = support._png_rgb(self.apple)

        async def fake_submit(adapter_self, **kwargs):
            return krea.SubmitOutcome("accepted", provider_prompt_id="krea-src")

        async def fake_poll(adapter_self, pid, **kwargs):
            return krea.PollOutcome("ready", "ready", output_identity={"filename": "ComfyUI_temp_src_.png", "subfolder": "", "type": "temp",
                                                                      "mime_type": "image/png", "extension": ".png"})

        self.patches = [
            mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": self.engine.origin}),
            mock.patch.object(self.api, "_active_hermes_home", return_value=home),
            mock.patch.object(self.composition, "_active_hermes_home", return_value=home),
            mock.patch.object(krea.Krea2CreateAdapter, "submit", fake_submit),
            mock.patch.object(krea.Krea2CreateAdapter, "poll", fake_poll),
        ]
        for patch in self.patches:
            patch.start()
        self.endpoint.forget()
        self.api._IMAGE_LORA_CACHE.update(until=0.0, names=None)
        self.api._EDIT_ENGINE_PROBE.update(until=0.0, error=None)
        self.api._EDIT_STORES.clear()
        self.api._EDIT_RESULT_CACHE.clear()
        self.api._edit_adapter_import()._probe.update(until=0.0, present=None, tiny_vae=None)
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        app = FastAPI()
        app.include_router(self.api.router)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60)
        sub = (await self.http.post("/projects/image-producer/submit", json={
            "schema": support.OP_SCHEMA, "kind": "image_producer_submit", "owner_scope": support.SCOPE,
            "operation_id": "imgop_" + "e" * 32, "prompt": "a red apple", "seed": 1, "width": 1024, "height": 1024})).json()
        self.assertIn("image_producer_job_id", sub, sub)
        self.source_job = sub["image_producer_job_id"]
        state = (await self.http.post("/projects/image-producer/status", json={
            "schema": support.OP_SCHEMA, "kind": "image_producer_status", "owner_scope": support.SCOPE,
            "image_producer_job_id": self.source_job})).json()
        self.assertEqual(state["state"], "published", state)
        self.mask = support._disc_mask(1024, 1024, 480, 520, 70, soft=8)

    async def asyncTearDown(self) -> None:
        await super().asyncTearDown()
        self.endpoint.forget()
        self.engine.close()

    def spelled(self, name: str) -> str:
        return name.replace("\\", "/").replace("/", self.separator)

    def workflow(self, target: str, **over) -> dict:
        body = {"schema": "studio.image-workflow-request/1", "target_id": target, "prompt": "Put a lantern on the table",
                "controls": {}, "references": []}
        body.update(over)
        return body

    async def health_and_submit(self, target: str, lora: str) -> dict:
        health = (await self.http.post("/projects/image-producer/workflow-health", json=self.workflow(target))).json()
        self.assertEqual((health["state"], health["availability"], health["missing_files"]), ("ready_static", "runnable", []), health)
        refs = [{"image_producer_job_id": self.source_job, "role": "target"}]
        answer = await self.http.post("/projects/image-producer/workflow-submit", json=self.workflow(
            target, owner_scope=support.SCOPE, operation_id="imgop_" + "f" * 32, references=refs))
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(len(self.engine.posted), 1)
        sent = self.engine.posted[0]["prompt"]
        self.assertEqual(sent["13"]["inputs"]["lora_name"], self.spelled(lora))
        # The rest of the pinned graph goes as the adapter compiles it; only the model file is spelled for the engine.
        workflow = importlib.import_module(own_name("film_suite_generation") + ".image_workflow_contract")
        compiled = workflow.compiler(target).compile(self.workflow(target, references=[{"image": sent["5"]["inputs"]["image"], "role": "target"}]))
        self.assertEqual(compiled["13"]["inputs"]["lora_name"], lora)
        self.assertEqual({**sent, "13": {**sent["13"], "inputs": {**sent["13"]["inputs"], "lora_name": lora}}}, compiled)
        return sent

    async def test_krea2_general_edit_is_ready_admitted_and_sent_in_the_engines_spelling(self) -> None:
        await self.health_and_submit(GENERAL, GENERAL_LORA)

    async def test_krea2_identity_edit_is_ready_admitted_and_sent_in_the_engines_spelling(self) -> None:
        await self.health_and_submit(IDENTITY, IDENTITY_LORA)

    async def test_the_area_edit_on_kroma_and_turbo_takes_the_pinned_lora(self) -> None:
        for operation, model in (("replace", KROMA), ("restyle", "krea2_turbo_int8_convrot.safetensors")):
            answer = await self.http.post("/image/edit", json=self.body(model={"family": "krea2"}, variants=1, operation=operation,
                                                                       prompt="a pine tree"))
            self.assertEqual(answer.status_code, 200, answer.text)
            sent = self.engine.posted[-1]["prompt"]
            self.assertEqual(sent["10"]["inputs"]["unet_name"], model)
            self.assertEqual(sent["13"]["inputs"]["lora_name"], self.spelled(GENERAL_LORA))
        self.assertEqual(len(self.engine.posted), 2)

    async def test_a_lora_chain_on_a_create_target_is_admitted_and_sent_in_the_engines_spelling(self) -> None:
        loras = [{"file": CHAIN_LORA, "strength": 0.8}]
        health = (await self.http.post("/projects/image-producer/workflow-health", json=self.workflow(CREATE, loras=loras))).json()
        self.assertEqual((health["state"], health["missing_files"]), ("ready_static", []), health)
        answer = await self.http.post("/projects/image-producer/workflow-submit", json=self.workflow(
            CREATE, owner_scope=support.SCOPE, operation_id="imgop_" + "d" * 32, loras=loras))
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["loras"], loras)
        sent = self.engine.posted[-1]["prompt"]
        self.assertEqual(sent["1200"]["inputs"]["lora_name"], self.spelled(CHAIN_LORA))
        unknown = await self.http.post("/projects/image-producer/workflow-submit", json=self.workflow(
            CREATE, owner_scope=support.SCOPE, operation_id="imgop_" + "c" * 32, loras=[{"file": "styles/other.safetensors"}]))
        self.assertEqual(unknown.json()["error"]["code"], "lora_unknown", unknown.text)
        self.assertEqual(len(self.engine.posted), 1)


for _name in [n for n in vars(support.RouteTests) if n.startswith("test_")]:
    setattr(_Routes, _name, None)
_Routes.__test__ = False


class PosixEngineRoutes(_Routes):
    """An engine that reports ``posix`` (os.name, older ComfyUI) and lists with ``/``."""

    __test__ = True
    system, separator = "posix", "/"


class LinuxEngineRoutes(_Routes):
    __test__ = True
    system, separator = "linux", "/"


class WindowsEngineRoutes(_Routes):
    __test__ = True
    system, separator = "win32", "\\"
