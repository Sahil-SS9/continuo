"""Lane w24-models items 1 + 4 through the real routes (real root, real ledger; provider faked, no ComfyUI).

Item 1: a project's history lists a job whose model file is gone today, with its stored recipe.
Item 4: a submit naming a file ComfyUI cannot load is refused ``model_file_missing`` with file and folder.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"
MOVED = "kroma-v0.3.1-turbo-opd-int8-convrot.safetensors"
FILES = (("diffusion_models", "krea2_turbo_int8_convrot.safetensors"), ("diffusion_models", MOVED),
         ("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors"), ("vae", "qwen_image_vae.safetensors"))


class W24ModelsRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.spec = importlib.import_module(own_name("film_suite_generation") + ".krea2_render_spec")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.models = self.tmp / "ComfyUI" / "models"
        for folder, name in FILES:
            (self.models / folder).mkdir(parents=True, exist_ok=True)
            (self.models / folder / name).write_bytes(b"x")
        home = self.tmp / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        self.composition = composition
        adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        availability = getattr(self.spec, "_availability", None)
        if availability is not None:
            availability.forget_live()
            self.addCleanup(availability.forget_live)
        self.engine_lists = {"UNETLoader": ("unet_name", []), "CLIPLoader": ("clip_name", ["qwen3vl_4b_fp8_scaled.safetensors"]),
                             "VAELoader": ("vae_name", ["qwen_image_vae.safetensors"]),
                             "LoraLoader": ("lora_name", []), "LoraLoaderModelOnly": ("lora_name", [])}
        test = self

        async def object_info(client_self, class_type):
            field, names = test.engine_lists[class_type]
            return {class_type: {"input": {"required": {field: [list(names)]}}}}

        async def fake_submit(adapter_self, **kwargs):
            adapter_self.compile_graph(kwargs["request_snapshot"])
            return adapter_module.SubmitOutcome("accepted", provider_prompt_id="prompt-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            return adapter_module.PollOutcome("running", "running")

        self.api._IMAGE_MODEL_FILES_CACHE.update(until=0.0, lists=None)
        self.addCleanup(self.api._IMAGE_MODEL_FILES_CACHE.update, until=0.0, lists=None)
        if hasattr(self.api, "_IMAGE_LORA_CACHE"):
            self.api._IMAGE_LORA_CACHE.update(until=0.0, names=None)
            self.addCleanup(self.api._IMAGE_LORA_CACHE.update, until=0.0, names=None)
        for target, name, value in ((self.api, "_active_hermes_home", mock.Mock(return_value=home)),
                                    (composition, "_active_hermes_home", mock.Mock(return_value=home)),
                                    (self.spec, "MODEL_ROOT", self.models),
                                    (adapter_module.Krea2CreateAdapter, "submit", fake_submit),
                                    (adapter_module.Krea2CreateAdapter, "poll", fake_poll),
                                    (client_module.ComfyUIClient, "object_info", object_info),
                                    (self.api._comfy_client_module.ComfyUIClient, "object_info", object_info)):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        self.open_root()
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    def open_root(self) -> None:
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)

    def post(self, path: str, body: dict):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                return await c.post(path, json=body)
        return asyncio.run(call())

    def spec_v2(self, model=MOVED):
        good = self.spec.default_spec_v2(7, 1024, 1024)
        return {**good, "files": {**good["files"], "diffusion_model": model}}

    def submit(self, render_spec):
        return self.post("/projects/image-producer/submit", {
            "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": SCRATCH,
            "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a lighthouse at dusk",
            "seed": 7, "width": 1024, "height": 1024, "render_spec": render_spec})

    def jobs(self):
        return self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": SCRATCH})

    def test_history_lists_a_job_whose_model_is_gone_and_submit_refuses_named(self) -> None:
        self.engine_lists.update(UNETLoader=("unet_name", [MOVED, "krea2_turbo_int8_convrot.safetensors"]),
                                 CLIPLoader=("clip_name", ["qwen3vl_4b_fp8_scaled.safetensors"]),
                                 VAELoader=("vae_name", ["qwen_image_vae.safetensors"]))
        first = self.submit(self.spec_v2()).json()
        self.assertNotIn("error", first, first)
        job_id = first["image_producer_job_id"]
        # The artist moves the file away (no extra_model_paths entry); ComfyUI no longer lists it.
        (self.models / "diffusion_models" / MOVED).unlink()
        self.engine_lists["UNETLoader"] = ("unet_name", ["krea2_turbo_int8_convrot.safetensors"])
        self.api._IMAGE_MODEL_FILES_CACHE.update(until=0.0, lists=None)
        self.root.close()
        self.open_root()  # a fresh process reads the stored ledger
        listed = self.jobs()
        self.assertEqual(listed.status_code, 200, listed.text)
        rows = listed.json()["jobs"]
        self.assertIn(job_id, str(rows))  # the job lists normally
        status = self.post("/projects/image-producer/status", {"schema": SCHEMA, "kind": "image_producer_status",
                                                               "owner_scope": SCRATCH, "image_producer_job_id": job_id})
        self.assertEqual(status.status_code, 200, status.text)
        self.assertEqual(status.json()["render_spec"]["files"]["diffusion_model"], MOVED)  # its recipe names the file
        refused = self.submit(self.spec_v2())
        self.assertEqual(refused.status_code, 422, refused.text)
        error = refused.json()["error"]
        self.assertEqual(error["code"], "model_file_missing")
        self.assertIn(MOVED, error["message"])
        self.assertIn("diffusion_models", error["message"])
        self.assertEqual(error["missing"], [{"role": "diffusion_model", "name": MOVED, "folder": "diffusion_models"}])

    def test_a_file_only_on_another_drive_is_available_everywhere(self) -> None:
        other = self.tmp / "F" / "models" / "diffusion_models"
        other.mkdir(parents=True)
        (self.models / "diffusion_models" / MOVED).replace(other / MOVED)
        (self.models.parent / "extra_model_paths.yaml").write_text(
            f"moved_to_other:\n  base_path: {other.parent.as_posix()}\n  diffusion_models: diffusion_models\n", encoding="utf-8")
        # Engine down: the folder fallback reads extra_model_paths.yaml.
        async def down(client_self, class_type):
            raise RuntimeError("engine down")
        with mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", down):
            self.assertEqual(self.spec.missing_files(self.spec_v2()), [])
        # Engine up and listing it: picker rows, submit and the catalog's installed flag agree.
        self.engine_lists["UNETLoader"] = ("unet_name", [MOVED, "krea2_turbo_int8_convrot.safetensors"])
        files = self.post("/projects/image-producer/model-files", {"schema": SCHEMA, "kind": "image_producer_model_files", "refresh": True}).json()
        self.assertIn(MOVED, [r["name"] for r in files["roles"]["diffusion_model"]])
        body = self.submit(self.spec_v2()).json()
        self.assertNotIn("error", body, body)

    def test_a_lora_only_on_another_drive_lists_as_installed(self) -> None:
        other = self.tmp / "F" / "loras"
        other.mkdir(parents=True)
        (other / "ink.safetensors").write_bytes(b"x")
        (self.models.parent / "extra_model_paths.yaml").write_text(
            f"moved_to_other:\n  base_path: {other.parent.as_posix()}\n  loras: loras\n", encoding="utf-8")
        self.engine_lists["LoraLoader"] = ("lora_name", ["ink.safetensors"])
        body = self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras", "refresh": True}).json()
        row = next(r for r in body["loras"] if r["name"] == "ink.safetensors")
        self.assertTrue(row["installed"], row)

    def test_picker_missing_list_catalog_and_submit_agree_on_a_file_only_on_another_drive(self) -> None:
        """Item 2 check: one file on F: through extra_model_paths; every reader says available."""
        comfy = self.models.parent
        other = self.tmp / "F" / "models" / "diffusion_models"
        other.mkdir(parents=True)
        (self.models / "diffusion_models" / MOVED).replace(other / MOVED)
        (comfy / "extra_model_paths.yaml").write_text(
            f"moved_to_other:\n  base_path: {other.parent.as_posix()}\n  diffusion_models: diffusion_models\n", encoding="utf-8")
        sources = {"schema": "studio.model-sources/1",
                   "models": {"diffusion_models/" + MOVED: {"name": MOVED, "folder": "diffusion_models", "bytes": None,
                                                            "sha256": None, "url": "https://huggingface.co/o/r/resolve/" + "a" * 40 + "/" + MOVED,
                                                            "license": "apache-2.0", "gated": False}},
                   "workflows": {"wf-moved-v1": {"models": ["diffusion_models/" + MOVED], "node_packages": []}}}
        path = self.tmp / "model-sources.json"
        path.write_text(json.dumps(sources), encoding="utf-8")
        for patch in (mock.patch.object(self.api, "_MODEL_SOURCES_PATH", path),
                      mock.patch.object(self.api, "_model_hash_cache_path", return_value=self.tmp / "hashes.json"),
                      mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_ROOT": str(comfy)})):
            patch.start(); self.addCleanup(patch.stop)
        self.engine_lists["UNETLoader"] = ("unet_name", [MOVED, "krea2_turbo_int8_convrot.safetensors"])

        async def get(url):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t") as c:
                return await c.get(url)
        missing = asyncio.run(get("/models/missing?workflow=wf-moved-v1")).json()
        self.assertEqual(missing["workflows"]["wf-moved-v1"]["missing"], [])
        files = self.post("/projects/image-producer/model-files", {"schema": SCHEMA, "kind": "image_producer_model_files", "refresh": True}).json()
        self.assertIn(MOVED, [r["name"] for r in files["roles"]["diffusion_model"]])
        self.assertEqual(self.spec.missing_files(self.spec_v2()), [])
        body = self.submit(self.spec_v2()).json()
        self.assertNotIn("error", body, body)

    def test_fresh_machine_without_models_refuses_named_then_works_once_installed(self) -> None:
        """Item 5: no image model on the machine and no engine list: Generate refuses named; installing the
        files makes the very next submit pass in the same process (no Hermes restart)."""
        for folder, name in FILES:
            (self.models / folder / name).unlink()
        async def down(client_self, class_type):
            raise RuntimeError("engine down")
        with mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", down):
            default = self.spec.default_spec_v2(7, 1024, 1024)
            refused = self.submit(default)
            self.assertEqual(refused.status_code, 422, refused.text)
            self.assertEqual(refused.json()["error"]["code"], "model_file_missing")
            self.assertEqual({m["role"] for m in refused.json()["error"]["missing"]}, {"diffusion_model", "text_encoder", "vae"})
        # ComfyUI comes up without the files: refused, named, from the engine's own list.
        self.assertEqual(self.submit(self.spec.default_spec_v2(7, 1024, 1024)).json()["error"]["code"], "model_file_missing")
        # The artist installs them; ComfyUI lists them on its next /object_info. The cached (30 s) list still lacks
        # them, so the submit re-reads once before refusing: it passes at once, no Hermes restart.
        for folder, name in FILES:
            (self.models / folder / name).write_bytes(b"x")
        self.engine_lists.update(UNETLoader=("unet_name", ["krea2_turbo_int8_convrot.safetensors"]),
                                 CLIPLoader=("clip_name", ["qwen3vl_4b_fp8_scaled.safetensors"]),
                                 VAELoader=("vae_name", ["qwen_image_vae.safetensors"]))
        body = self.submit(self.spec.default_spec_v2(7, 1024, 1024)).json()
        self.assertNotIn("error", body, body)

    def test_picker_lists_folder_files_when_the_engine_is_down(self) -> None:
        """Item 2/4: engine down: the picker still gets the files in ComfyUI's folders (models/ + extra paths)."""
        other = self.tmp / "F" / "models" / "diffusion_models"
        other.mkdir(parents=True)
        (self.models / "diffusion_models" / MOVED).replace(other / MOVED)
        (self.models.parent / "extra_model_paths.yaml").write_text(
            f"moved_to_other:\n  base_path: {other.parent.as_posix()}\n  diffusion_models: diffusion_models\n", encoding="utf-8")
        async def down(client_self, class_type):
            raise RuntimeError("engine down")
        with mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", down):
            body = self.post("/projects/image-producer/model-files", {"schema": SCHEMA, "kind": "image_producer_model_files", "refresh": True}).json()
        self.assertEqual((body["state"], body["roles"]), ("unreachable", None))
        self.assertEqual(sorted(r["name"] for r in body["local"]["diffusion_model"]), sorted(["krea2_turbo_int8_convrot.safetensors", MOVED]))
