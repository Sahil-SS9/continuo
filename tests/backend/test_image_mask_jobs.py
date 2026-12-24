"""R3 mask jobs: POST /image/mask-job (studio.image-mask-job/1).

- graph builder per mode is byte-stable (recorded sha256 per mode)
- route contract on a REAL composition root: owned published picture only
  (foreign/unknown = 404), host keys ignored, bad own values 422
- ComfyUI round trip through a fake client: /object_info check, upload to
  temp, submit, history, /view -> 8-bit mask at source size, bbox, coverage
- cache by (picture sha, mode, prompt): the second call never submits again
- ComfyUI down / node missing / model missing are finite answers; a failure
  is not cached (retry submits again)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import io
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI
from PIL import Image

from tests.backend.helpers import load_repository_plugin_api, own_name

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"


def _png(width: int, height: int, *, disc: bool = False) -> bytes:
    image = Image.new("RGB", (width, height), (120, 120, 120))
    if disc:
        for y in range(height):
            for x in range(width):
                if (x - width // 2) ** 2 + (y - height // 2) ** 2 <= (min(width, height) // 4) ** 2:
                    image.putpixel((x, y), (200, 40, 40))
    out = io.BytesIO(); image.save(out, format="PNG"); return out.getvalue()


def _mask_png(width: int, height: int, box: tuple[int, int, int, int] | None) -> bytes:
    image = Image.new("RGB", (width, height), (0, 0, 0))
    if box:
        x, y, w, h = box
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                image.putpixel((xx, yy), (255, 255, 255))
    out = io.BytesIO(); image.save(out, format="PNG"); return out.getvalue()


OBJECT_INFO = {
    "LoadImage": {"input": {"required": {"image": [["x.png"], {}]}}},
    "LoadBackgroundRemovalModel": {"input": {"required": {"bg_removal_name": ["COMBO", {"options": ["birefnet.safetensors"]}]}}},
    "RemoveBackground": {"input": {}}, "MaskToImage": {"input": {}}, "PreviewImage": {"input": {}},
    "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sam3.1_multiplex_fp16.safetensors"], {}]}}},
    "SAM3_Detect": {"input": {}}, "PrimitiveString": {"input": {}}, "PrimitiveBoundingBox": {"input": {}}, "CLIPTextEncode": {"input": {}},
}


class FakeComfy:
    """Stands in for the fixed-origin client (object_info/submit/history/view) and the upload opener."""

    origin = "http://127.0.0.1:8188"

    def __init__(self) -> None:
        self.down = False
        self.missing: set[str] = set()
        self.models_missing = False
        self.submits: list[dict] = []
        self.uploads: list[bytes] = []
        self.mask_box: tuple[int, int, int, int] | None = (10, 20, 30, 40)
        self.size = (1024, 1024)
        self.fail_with = ""

    def _unreachable(self):
        mod = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        return mod.ComfyClientError("ComfyUI unreachable: refused", reason_code="unreachable")

    async def object_info(self, name):
        if self.down:
            raise self._unreachable()
        if name in self.missing:
            return {}
        info = json.loads(json.dumps(OBJECT_INFO[name]))
        if self.models_missing and name == "CheckpointLoaderSimple":
            info["input"]["required"]["ckpt_name"] = [[], {}]
        return {name: info}

    async def submit(self, graph, *, client_id=None, extra_data=None):
        self.submits.append({"graph": graph, "client_id": client_id, "extra_data": extra_data})
        return {"prompt_id": "mask-" + secrets.token_hex(4), "number": 1, "node_errors": {}}

    async def history(self, prompt_id):
        if self.fail_with:
            return {prompt_id: {"status": {"status_str": "error", "completed": False, "messages": [["execution_error", {"exception_message": self.fail_with}]]}, "outputs": {}}}
        return {prompt_id: {"status": {"status_str": "success", "completed": True}, "outputs": {"5": {"images": [{"filename": "ComfyUI_temp_x.png", "subfolder": "", "type": "temp"}]}}}}

    async def view(self, ref):
        return _mask_png(self.size[0], self.size[1], self.mask_box)

    def opener(self, request, timeout=None):
        test = self

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                test.uploads.append(request.data)
                return json.dumps({"name": "filmsuite-mask-x.png", "subfolder": "", "type": "temp"}).encode()
        if self.down:
            raise OSError("refused")
        return Response()


class GraphBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.m = cls.api._mask_jobs_module

    def test_graphs_are_byte_stable_per_mode(self) -> None:
        cases = {
            "background": ({"mode": "background"}, ""),
            "points": ({"mode": "points", "points": [{"x": 10, "y": 12, "label": 1}, {"x": 40, "y": 30, "label": 0}]}, ""),
            "box": ({"mode": "box", "box": [4, 6, 30, 20]}, ""),
            "text": ({"mode": "text", "text": "  red   apple "}, ""),
        }
        digests = {}
        for name, (raw, _) in cases.items():
            spec = self.m.normalize(raw, 64, 48)
            graph = self.m.build_graph(spec, "filmsuite-mask-abc.png [temp]")
            text = json.dumps(graph, sort_keys=True, separators=(",", ":"))
            self.assertEqual(text, json.dumps(self.m.build_graph(self.m.normalize(raw, 64, 48), "filmsuite-mask-abc.png [temp]"), sort_keys=True, separators=(",", ":")))
            digests[name] = hashlib.sha256(text.encode()).hexdigest()[:16]
        self.assertEqual(digests, RECORDED_GRAPH_DIGESTS, digests)

    def test_graph_shapes(self) -> None:
        bg = self.m.build_graph(self.m.normalize({"mode": "background"}, 64, 48), "p [temp]")
        self.assertEqual([bg[k]["class_type"] for k in sorted(bg)], ["LoadImage", "LoadBackgroundRemovalModel", "RemoveBackground", "MaskToImage", "PreviewImage"])
        self.assertEqual(bg["2"]["inputs"]["bg_removal_name"], "birefnet.safetensors")
        pts = self.m.build_graph(self.m.normalize({"mode": "points", "points": [{"x": 1, "y": 2, "label": 1}, {"x": 3, "y": 4, "label": 0}]}, 64, 48), "p [temp]")
        self.assertEqual(pts["6"]["inputs"]["value"], '[{"x":1,"y":2}]')
        self.assertEqual(pts["7"]["inputs"]["value"], '[{"x":3,"y":4}]')
        self.assertEqual(pts["3"]["inputs"]["positive_coords"], ["6", 0])
        self.assertEqual(pts["2"]["inputs"]["ckpt_name"], "sam3.1_multiplex_fp16.safetensors")
        box = self.m.build_graph(self.m.normalize({"mode": "box", "box": [4, 6, 30, 20]}, 64, 48), "p [temp]")
        self.assertEqual(box["6"], {"class_type": "PrimitiveBoundingBox", "inputs": {"x": 4, "y": 6, "width": 30, "height": 20}})
        text = self.m.build_graph(self.m.normalize({"mode": "text", "text": " red  apple "}, 64, 48), "p [temp]")
        self.assertEqual(text["6"]["inputs"], {"text": "red apple", "clip": ["2", 1]})
        self.assertEqual(text["3"]["inputs"]["conditioning"], ["6", 0])

    def test_normalize_rejects_bad_values(self) -> None:
        bad = [{"mode": "lasso"}, {"mode": "points", "points": []}, {"mode": "points", "points": [{"x": 99, "y": 1, "label": 1}]},
               {"mode": "points", "points": [{"x": 1, "y": 1, "label": 0}]}, {"mode": "box", "box": [60, 0, 10, 10]},
               {"mode": "box", "box": [0, 0, 1, 10]}, {"mode": "text", "text": "  "}, {"mode": "text", "text": "a\nb"},
               {"mode": "points", "points": [{"x": True, "y": 1, "label": 1}]}]
        for raw in bad:
            with self.assertRaises(self.m.MaskJobError, msg=raw):
                self.m.normalize(raw, 64, 48)

    def test_mask_png_is_l_at_source_size_with_bbox_and_coverage(self) -> None:
        png, bbox, coverage = self.m.mask_from_png(_mask_png(32, 24, (2, 3, 8, 6)), 64, 48)
        with Image.open(io.BytesIO(png)) as image:
            self.assertEqual((image.mode, image.size), ("L", (64, 48)))
        self.assertEqual(bbox, [4, 6, 16, 12])
        self.assertAlmostEqual(coverage, 100 * 16 * 12 / (64 * 48), places=1)
        _png0, none, zero = self.m.mask_from_png(_mask_png(8, 8, None), 8, 8)
        self.assertEqual((none, zero), (None, 0.0))

    def test_click_and_box_masks_are_one_object_without_holes(self) -> None:
        # A speckled box result (measured live: 301 regions) becomes one solid region.
        image = Image.new("L", (40, 40), 0)
        for y in range(5, 30):
            for x in range(5, 30):
                if (x * 7 + y * 3) % 11 or x in (5, 29) or y in (5, 29):  # dithered holes inside, solid rim
                    image.putpixel((x, y), 255)
        image.putpixel((36, 36), 255)  # a stray speck far away
        raw = io.BytesIO(); image.convert("RGB").save(raw, format="PNG")
        png, bbox, _ = self.m.mask_from_png(raw.getvalue(), 40, 40, one_object=True)
        with Image.open(io.BytesIO(png)) as out:
            on = sum(1 for v in out.getdata() if v >= 128)
        self.assertEqual((bbox, on), ([5, 5, 25, 25], 625), "holes filled, the stray speck dropped")
        _p, bbox_raw, _c = self.m.mask_from_png(raw.getvalue(), 40, 40)
        self.assertEqual(bbox_raw, [5, 5, 32, 32])  # text/background keep every object


RECORDED_GRAPH_DIGESTS: dict[str, str] = {"background": "e930068aa8f0eb55", "points": "f094866415abdd9a", "box": "b57ca662a9143a00", "text": "504dc02b2137208b"}


class MaskRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _png(1024, 1024)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        home = base / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=home)
            patch.start(); self.addCleanup(patch.stop)
        test = self

        async def fake_submit(adapter_self, **kwargs):
            return adapter_module.SubmitOutcome("accepted", provider_prompt_id="prompt-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            return adapter_module.PollOutcome("ready", "ready", output_identity={
                "filename": "ComfyUI_temp_00001_.png", "subfolder": "", "type": "temp", "mime_type": "image/png", "extension": ".png"})

        async def fake_view(client_self, output_ref):
            return type(test).png

        for target, name, value in ((adapter_module.Krea2CreateAdapter, "submit", fake_submit),
                                    (adapter_module.Krea2CreateAdapter, "poll", fake_poll),
                                    (client_module.ComfyUIClient, "view", fake_view)):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        project_dir = base / "project"; project_dir.mkdir()
        created = self.root._project_store.create_project(project_dir, "Other")
        self.project_scope = "film_owner:" + created["project"]["project_id"]
        self.root.open_project(project_dir, expected_project_id=created["project"]["project_id"])
        self.comfy = FakeComfy()
        self.service = self.api._mask_jobs_module.MaskJobService(lambda: self.comfy, self.comfy.opener)
        self.service_poll = mock.patch.object(self.api._mask_jobs_module, "POLL_SECONDS", 0.0)
        self.service_poll.start(); self.addCleanup(self.service_poll.stop)
        patch = mock.patch.object(self.api, "_IMAGE_MASK_JOBS", self.service)
        patch.start(); self.addCleanup(patch.stop)
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    def call(self, path: str, body: dict):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=30) as c:
                return await c.post(path, json=body)
        return asyncio.run(go())

    def generate(self, scope: str = SCRATCH) -> str:
        body = self.call("/projects/image-producer/submit", {"schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": scope,
                         "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a red apple", "seed": 42, "width": 1024, "height": 1024}).json()
        job_id = body["image_producer_job_id"]
        status = self.call("/projects/image-producer/status", {"schema": SCHEMA, "kind": "image_producer_status", "owner_scope": scope, "image_producer_job_id": job_id}).json()
        self.assertEqual(status.get("picture"), "available", status)
        return job_id

    def mask(self, job_id: str, scope: str = SCRATCH, **extra):
        body = {"schema": "studio.image-mask-job/1", "owner_scope": scope, "picture": {"image_producer_job_id": job_id}, "mode": "background", "wait_ms": 5000, **extra}
        return self.call("/image/mask-job", body)

    def test_background_job_runs_once_and_is_cached(self) -> None:
        job_id = self.generate()
        first = self.mask(job_id, profile="default", extra_host_key=1)  # host keys are ignored
        self.assertEqual(first.status_code, 200, first.text)
        body = first.json()
        self.assertEqual(body["state"], "done", body)
        self.assertEqual(body["schema"], "studio.image-mask-job/1")
        self.assertEqual(body["picture"], {"sha256": hashlib.sha256(self.png).hexdigest(), "width": 1024, "height": 1024})
        self.assertEqual(body["mask"]["bbox"], [10, 20, 30, 40])
        self.assertAlmostEqual(body["mask"]["coverage_pct"], 100 * 30 * 40 / (1024 * 1024), places=2)
        with Image.open(io.BytesIO(base64.b64decode(body["mask"]["png_b64"]))) as image:
            self.assertEqual((image.mode, image.size), ("L", (1024, 1024)))
        self.assertEqual(body["model"], {"class": "RemoveBackground", "file": "birefnet.safetensors"})
        self.assertTrue(body["prompt_id"].startswith("mask-"))
        self.assertEqual(len(self.comfy.submits), 1)
        sent = self.comfy.submits[0]
        self.assertEqual(sent["client_id"], "filmsuite-mask")
        self.assertNotIn("front", json.dumps(sent))
        self.assertEqual(sent["graph"]["1"]["inputs"]["image"], "filmsuite-mask-x.png [temp]")
        self.assertIn(b'name="type"\r\n\r\ntemp', self.comfy.uploads[0])
        self.assertIn(self.png, self.comfy.uploads[0])
        again = self.mask(job_id).json()
        self.assertEqual((again["state"], again["prompt_id"]), ("done", body["prompt_id"]))
        self.assertEqual(len(self.comfy.submits), 1, "the same picture, mode and prompt is answered from the cache")
        other = self.mask(job_id, mode="text", text="apple").json()
        self.assertEqual(other["state"], "done", other)
        self.assertEqual(len(self.comfy.submits), 2)
        self.assertEqual(self.comfy.submits[1]["graph"]["6"]["inputs"]["text"], "apple")

    def test_points_and_box_reach_sam3(self) -> None:
        job_id = self.generate()
        pts = self.mask(job_id, mode="points", points=[{"x": 512, "y": 512, "label": 1}, {"x": 2, "y": 2, "label": 0}]).json()
        self.assertEqual((pts["state"], pts["model"]["class"]), ("done", "SAM3_Detect"), pts)
        box = self.mask(job_id, mode="box", box=[8, 8, 40, 30]).json()
        self.assertEqual(box["state"], "done", box)
        graphs = [s["graph"] for s in self.comfy.submits]
        self.assertEqual(graphs[0]["3"]["inputs"]["positive_coords"], ["6", 0])
        self.assertEqual(graphs[0]["7"]["inputs"]["value"], '[{"x":2,"y":2}]')
        self.assertEqual(graphs[1]["6"]["inputs"], {"x": 8, "y": 8, "width": 40, "height": 30})

    def test_owner_checks_and_invalid_values(self) -> None:
        job_id = self.generate(self.project_scope)
        self.assertEqual(self.mask(job_id).status_code, 404)  # scratch does not own a project picture
        self.assertEqual(self.mask("imgjob_" + "0" * 32).status_code, 404)
        self.assertEqual(self.mask(job_id, scope=self.project_scope).json()["state"], "done")
        self.assertEqual(self.mask(job_id, scope=self.project_scope, mode="box", box=[1000, 40, 30, 30]).status_code, 422)
        self.assertEqual(self.mask(job_id, scope=self.project_scope, mode="paint").status_code, 422)
        self.assertEqual(self.mask(job_id, scope=self.project_scope, wait_ms=999999).status_code, 422)

    def test_comfyui_down_is_finite_and_not_cached(self) -> None:
        job_id = self.generate()
        self.comfy.down = True
        body = self.mask(job_id).json()
        self.assertEqual((body["state"], body["error"]["code"]), ("failed", "comfyui_unreachable"), body)
        self.assertIn("ComfyUI is not running", body["error"]["message"])
        self.comfy.down = False
        retry = self.mask(job_id).json()
        self.assertEqual(retry["state"], "done", retry)
        self.assertEqual(len(self.comfy.submits), 1)

    def test_missing_node_or_model_is_named_and_never_submitted(self) -> None:
        job_id = self.generate()
        self.comfy.missing = {"SAM3_Detect"}
        body = self.mask(job_id, mode="text", text="apple").json()
        self.assertEqual((body["state"], body["error"]["code"]), ("failed", "mask_node_missing"))
        self.assertIn("SAM3_Detect", body["error"]["message"])
        self.comfy.missing = set(); self.comfy.models_missing = True
        self.service._classes.clear()
        body = self.mask(job_id, mode="text", text="apple").json()
        self.assertEqual(body["error"]["code"], "mask_model_missing")
        self.assertEqual(self.comfy.submits, [])

    def get(self, path: str):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=30) as c:
                return await c.get(path)
        return asyncio.run(go())

    def test_capabilities_name_what_each_kind_lacks_and_never_submit(self) -> None:
        body = self.get("/image/mask-capabilities").json()
        self.assertEqual((body["schema"], body["engine"]), ("studio.image-mask-capabilities/1", "on"), body)
        self.assertEqual({k: v["ok"] for k, v in body["kinds"].items()}, {k: True for k in ("subject", "background", "object", "words", "sky")})
        self.service._classes.clear(); self.comfy.missing = {"CLIPTextEncode"}
        body = self.get("/image/mask-capabilities").json()
        self.assertEqual((body["kinds"]["words"], body["kinds"]["sky"]["ok"], body["kinds"]["object"]["ok"], body["kinds"]["subject"]["ok"]),
                         ({"ok": False, "missing": "CLIPTextEncode node"}, False, True, True), body)
        self.service._classes.clear(); self.comfy.missing = set(); self.comfy.models_missing = True
        body = self.get("/image/mask-capabilities").json()
        self.assertEqual((body["kinds"]["object"], body["kinds"]["subject"]["ok"]), ({"ok": False, "missing": "sam3.1_multiplex_fp16.safetensors"}, True), body)
        self.service._classes.clear(); self.comfy.down = True
        body = self.get("/image/mask-capabilities").json()
        self.assertEqual((body["engine"], body["kinds"]), ("off", {}), body)
        self.assertEqual(self.comfy.submits, [])

    def test_execution_error_and_empty_result(self) -> None:
        job_id = self.generate()
        self.comfy.fail_with = "CUDA out of memory\nTraceback"
        body = self.mask(job_id).json()
        self.assertEqual(body["error"]["code"], "mask_job_failed")
        self.assertEqual(body["error"]["message"], "ComfyUI could not make the mask: CUDA out of memory")
        self.comfy.fail_with = ""; self.comfy.mask_box = None
        empty = self.mask(job_id, mode="text", text="giraffe").json()
        self.assertEqual((empty["state"], empty["empty"], empty["mask"]["bbox"]), ("done", True, None))

    def test_running_state_without_wait_and_event_loop_stays_free(self) -> None:
        job_id = self.generate()
        gate = asyncio.Event()
        original = self.comfy.history

        async def slow_history(prompt_id):
            await gate.wait()
            return await original(prompt_id)

        async def scenario():
            self.comfy.history = slow_history
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=30) as c:
                body = {"schema": "studio.image-mask-job/1", "owner_scope": SCRATCH, "picture": {"image_producer_job_id": job_id}, "mode": "background"}
                first = (await c.post("/image/mask-job", json=body)).json()
                tick = await asyncio.wait_for(asyncio.sleep(0, result="free"), 1)
                gate.set()
                done = (await c.post("/image/mask-job", json={**body, "wait_ms": 5000})).json()
                return first, tick, done
        first, tick, done = asyncio.run(scenario())
        self.assertEqual(first["state"], "running")
        self.assertEqual(tick, "free")
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(len(self.comfy.submits), 1)


if __name__ == "__main__":
    unittest.main()
