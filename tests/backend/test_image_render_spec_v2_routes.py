"""Routes for Krea render spec v2: a run of N pictures and the catalog limits.

A v2 submit with batch_size N creates N ledger jobs (one picture each, own
seed, own batch_index) on the unchanged single-image publication seam, so
every picture is published, shown and kept on its own.  The catalog route
exposes every limit so the UI never hard-codes one.  Real root, real ledger,
real ingestor; only the provider is faked.  No ComfyUI.
"""
from __future__ import annotations

import asyncio
import importlib
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_image_picture_route import _png

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"


class RenderSpecV2RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.spec = importlib.import_module(own_name("film_suite_generation") + ".krea2_render_spec")
        root = cls.spec.MODEL_ROOT
        if not all((root / f / n).is_file() for f, n in (
                ("diffusion_models", "krea2_turbo_int8_convrot.safetensors"),
                ("diffusion_models", "krea2_raw_int8_convrot.safetensors"),
                ("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors"), ("vae", "qwen_image_vae.safetensors"))):
            raise unittest.SkipTest("Krea model files are not on this machine")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=home)
            patch.start(); self.addCleanup(patch.stop)
        self.submitted: list[dict] = []
        self.sizes: dict[str, tuple[int, int]] = {}
        test = self

        async def fake_submit(adapter_self, **kwargs):
            graph = adapter_self.compile_graph(kwargs["request_snapshot"])
            test.submitted.append({"job": kwargs["image_producer_job_id"], "graph": graph})
            prompt_id = "prompt-" + secrets.token_hex(6)
            latent = graph["37"]["inputs"]
            test.sizes[prompt_id] = (latent["width"], latent["height"])
            return adapter_module.SubmitOutcome("accepted", provider_prompt_id=prompt_id)

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            return adapter_module.PollOutcome("ready", "ready", output_identity={
                "filename": "ComfyUI_temp_" + provider_prompt_id[-6:] + "_.png", "subfolder": "", "type": "temp",
                "mime_type": "image/png", "extension": ".png"})

        async def fake_view(client_self, output_ref):
            key = "prompt-" + output_ref["filename"].split("_")[2]
            width, height = next(size for pid, size in test.sizes.items() if pid.endswith(key[-6:]))
            return _png(width, height)

        for target, name, value in ((adapter_module.Krea2CreateAdapter, "submit", fake_submit),
                                    (adapter_module.Krea2CreateAdapter, "poll", fake_poll),
                                    (client_module.ComfyUIClient, "view", fake_view)):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    def post(self, path: str, body: dict):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                return await c.post(path, json=body)
        return asyncio.run(call())

    def submit(self, render_spec: dict, seed: int, width: int, height: int, op: str | None = None):
        return self.post("/projects/image-producer/submit", {
            "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": SCRATCH,
            "operation_id": op or "imgop_" + secrets.token_hex(16), "prompt": "a lighthouse at dusk",
            "seed": seed, "width": width, "height": height, "render_spec": render_spec})

    def test_run_of_four_publishes_four_pictures_each_keepable(self) -> None:
        run = {**self.spec.default_spec_v2(100, 1344, 768), "batch_size": 4}
        op = "imgop_" + secrets.token_hex(16)
        body = self.submit(run, 100, 1344, 768, op).json()
        self.assertNotIn("error", body, body)
        members = body["run"]["jobs"]
        self.assertEqual(body["run"]["batch_size"], 4)
        self.assertEqual([m["batch_index"] for m in members], [0, 1, 2, 3])
        self.assertEqual([m["seed"] for m in members], [100, 101, 102, 103])
        self.assertEqual(body["image_producer_job_id"], members[0]["image_producer_job_id"])
        self.assertEqual(len({m["image_producer_job_id"] for m in members}), 4)
        self.assertEqual(len(self.submitted), 4)
        for item in self.submitted:
            self.assertEqual(item["graph"]["37"]["inputs"]["batch_size"], 1)
        hashes = set()
        for member in members:
            status = self.post("/projects/image-producer/status", {
                "schema": SCHEMA, "kind": "image_producer_status", "owner_scope": SCRATCH,
                "image_producer_job_id": member["image_producer_job_id"]}).json()
            self.assertEqual(status["state"], "published", status)
            self.assertEqual(status["render_spec"]["batch_index"], member["batch_index"])
            picture = self.post("/projects/image-producer/picture", {
                "schema": SCHEMA, "kind": "image_producer_picture", "owner_scope": SCRATCH,
                "image_producer_job_id": member["image_producer_job_id"]}).json()
            self.assertEqual((picture["width"], picture["height"]), (1344, 768))
            hashes.add(member["image_producer_job_id"])
        # Replaying the same run is idempotent: same four jobs, no new submit.
        # (Before a keep: a keep moves the draft basis, and a replay after it
        # is refused for v1 and v2 alike - pre-existing ledger behaviour.)
        again = self.submit(run, 100, 1344, 768, op).json()
        self.assertNotIn("error", again, again)
        self.assertEqual([m["image_producer_job_id"] for m in again["run"]["jobs"]],
                         [m["image_producer_job_id"] for m in members])
        self.assertEqual(len(self.submitted), 4)
        # Keep picture 2 only; the others stay unkept and independent.
        kept = self.post("/projects/image-producer/keep", {
            "schema": SCHEMA, "kind": "image_producer_keep", "owner_scope": SCRATCH,
            "image_producer_job_id": members[2]["image_producer_job_id"], "name": "Third"}).json()
        self.assertNotIn("error", kept, kept)
        self.assertEqual(kept["render_spec"]["seed"], 102)
        kept_other = self.post("/projects/image-producer/keep", {
            "schema": SCHEMA, "kind": "image_producer_keep", "owner_scope": SCRATCH,
            "image_producer_job_id": members[0]["image_producer_job_id"], "name": "First"}).json()
        self.assertNotIn("error", kept_other, kept_other)
        self.assertNotEqual(kept_other["revision_id"], kept["revision_id"])

    def test_v2_file_choice_reaches_the_graph(self) -> None:
        run = {**self.spec.default_spec_v2(5, 1024, 1024, "raw"),
               "files": {"diffusion_model": "krea2_turbo_int8_convrot.safetensors",
                         "text_encoder": "qwen3vl_4b_fp8_scaled.safetensors", "vae": "qwen_image_vae.safetensors"}}
        body = self.submit(run, 5, 1024, 1024).json()
        self.assertNotIn("error", body, body)
        self.assertEqual(body["run"]["batch_size"], 1)
        graph = self.submitted[-1]["graph"]
        self.assertEqual(graph["289"]["inputs"]["unet_name"], "krea2_turbo_int8_convrot.safetensors")
        self.assertEqual(graph["38"]["inputs"]["steps"], 52)

    def test_invalid_v2_is_refused_before_the_ledger(self) -> None:
        base = self.spec.default_spec_v2(5, 1024, 1024)
        for change in ({"batch_size": 9}, {"batch_index": 1}, {"width": 1000},
                       {"files": {**base["files"], "diffusion_model": "x.safetensors"}}):
            spec = {**base, **change}
            response = self.submit(spec, 5, spec["width"], 1024)
            self.assertEqual(response.status_code, 422, (change, response.text))
        self.assertEqual(self.submitted, [])

    def test_v1_submit_answer_is_unchanged(self) -> None:
        body = self.submit(self.spec.default_spec(7, 1024, 1024), 7, 1024, 1024).json()
        self.assertNotIn("run", body)
        self.assertEqual(set(body), {"schema", "kind", "owner_scope", "operation_id", "image_producer_job_id",
                                     "state", "target_id", "provider_id", "render_spec",
                                     "result_name"})  # lane p6-name: the file name reserved at submit

    def test_catalog_exposes_every_v2_limit(self) -> None:
        payload = self.post("/projects/image-producer/catalog", {"schema": SCHEMA, "kind": "image_producer_catalog"}).json()
        self.assertEqual(payload["sampling"]["batch_max"], 1)  # v1 key unchanged
        v2 = payload["render_spec_v2"]
        self.assertEqual(v2["schema"], "studio.krea2-render-spec/2")
        self.assertEqual(v2["batch"], {"min": 1, "max": 8})
        self.assertEqual(v2["size"], {"min_px": 512, "max_px": 2048, "step": 16, "max_pixels": 4194304})
        self.assertEqual([p["id"] for p in v2["aspect_presets"]], ["1:1", "4:5", "3:4", "2:3", "9:16", "16:9", "3:2", "21:9"])
        files = v2["files"]["diffusion_model"]
        self.assertEqual([f["name"] for f in files], ["krea2_turbo_int8_convrot.safetensors", "krea2_raw_int8_convrot.safetensors"])
        self.assertTrue(all(set(f) == {"name", "variant", "installed"} for f in files))
        self.assertTrue(all(f["installed"] is True for f in files))
        self.assertEqual(set(v2["profiles"]), {"turbo", "raw"})
        self.assertEqual(v2["profiles"]["raw"]["files"]["diffusion_model"], "krea2_raw_int8_convrot.safetensors")
        self.assertEqual(v2["profiles"]["turbo"]["values"]["cfg"], 1.0)
        self.assertNotIn("C:", str(v2))


if __name__ == "__main__":
    unittest.main()
