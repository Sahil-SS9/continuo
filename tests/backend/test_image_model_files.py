"""WP6 M2: any model file ComfyUI lists for a Krea 2 role can be chosen.

The live list comes from /object_info loader inputs (faked here; never a real
ComfyUI).  The route tags catalog files; a submit naming a non-catalog file is
admitted only when the bare name is an exact member of that live list, and the
render-spec contract accepts it only as an installed regular file of the role.
"""
from __future__ import annotations

import asyncio
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name

SCHEMA = "studio.image-producer-operation/1"
CUSTOM = "my_finetune_v3.safetensors"


def _object_info(unet=(), clip=(), vae=()):
    table = {"UNETLoader": ("unet_name", unet), "CLIPLoader": ("clip_name", clip), "VAELoader": ("vae_name", vae)}

    async def fake(client_self, class_type):
        field, names = table[class_type]
        # Newer ComfyUI shape for one loader, the classic list shape for the others.
        spec = ["COMBO", {"options": list(names)}] if class_type == "UNETLoader" else [list(names)]
        return {class_type: {"input": {"required": {field: spec}}}}
    return fake


class ModelFilesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.spec = importlib.import_module(own_name("film_suite_generation") + ".krea2_render_spec")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder, name in (("diffusion_models", "krea2_turbo_int8_convrot.safetensors"), ("diffusion_models", CUSTOM),
                             ("unet", "old_unet.gguf"), ("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors"),
                             ("vae", "qwen_image_vae.safetensors"), ("vae", "other_vae.safetensors")):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
            (self.root / folder / name).write_bytes(b"x")
        patch = mock.patch.object(self.spec, "MODEL_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        self.api._IMAGE_MODEL_FILES_CACHE.update(until=0.0, lists=None)
        self.addCleanup(self.api._IMAGE_MODEL_FILES_CACHE.update, until=0.0, lists=None)
        self.spec._availability.forget_live()  # w24-models: the engine's list is per test
        self.addCleanup(self.spec._availability.forget_live)
        self.calls = 0
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    def fake(self, **lists):
        inner = _object_info(**lists)
        test = self

        async def counted(client_self, class_type):
            test.calls += 1
            return await inner(client_self, class_type)
        patch = mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", counted)
        patch.start(); self.addCleanup(patch.stop)

    def post(self, body):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t") as c:
                return await c.post("/projects/image-producer/model-files", json=body)
        return asyncio.run(call())

    def test_route_lists_installed_live_files_per_role_and_tags_catalog_files(self) -> None:
        self.fake(unet=["krea2_turbo_int8_convrot.safetensors", CUSTOM, "old_unet.gguf", "gone.safetensors", "sub/dir.safetensors"],
                  clip=["qwen3vl_4b_fp8_scaled.safetensors"], vae=["other_vae.safetensors", "qwen_image_vae.safetensors"])
        body = self.post({"schema": SCHEMA, "kind": "image_producer_model_files"}).json()
        self.assertEqual(body["state"], "ready")
        unet = body["roles"]["diffusion_model"]
        # Changed by w24-models (item 2): "available" is ComfyUI's own list, so a listed file that is not under
        # ComfyUI/models (another drive through extra_model_paths) is offered; a path-like name stays out.
        self.assertEqual([row["name"] for row in unet], ["gone.safetensors", "krea2_turbo_int8_convrot.safetensors", CUSTOM, "old_unet.gguf"])
        self.assertEqual(unet[0], {"name": "gone.safetensors", "known": False})  # Changed by w24-models (item 2)
        self.assertEqual(unet[1], {"name": "krea2_turbo_int8_convrot.safetensors", "known": True, "variant": "turbo"})
        self.assertEqual(unet[2], {"name": CUSTOM, "known": False})
        self.assertEqual([row["name"] for row in body["roles"]["vae"]], ["other_vae.safetensors", "qwen_image_vae.safetensors"])
        # Cached briefly: a second read does not ask the engine again; refresh does.
        n = self.calls
        self.post({"schema": SCHEMA, "kind": "image_producer_model_files"})
        self.assertEqual(self.calls, n)
        self.post({"schema": SCHEMA, "kind": "image_producer_model_files", "refresh": True})
        self.assertEqual(self.calls, n + 3)

    def test_route_says_unreachable_without_an_engine_and_rejects_unknown_keys(self) -> None:
        async def down(client_self, class_type):
            raise self.api._comfy_client_module.ComfyClientError("down", reason_code="unreachable")
        with mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", down):
            body = self.post({"schema": SCHEMA, "kind": "image_producer_model_files"}).json()
        # Changed by w24-models (item 2): the engine is down, so the files in ComfyUI's folders come as ``local``;
        # the engine's own ``roles`` stay None (as strict: the exact keys and the folder files are pinned).
        self.assertEqual(set(body), {"schema", "state", "roles", "local"})
        self.assertEqual((body["schema"], body["state"], body["roles"]), ("studio.image-model-files/1", "unreachable", None))
        self.assertEqual([row["name"] for row in body["local"]["diffusion_model"]], ["krea2_turbo_int8_convrot.safetensors", CUSTOM, "old_unet.gguf"])
        self.assertEqual(self.post({"schema": SCHEMA, "kind": "image_producer_model_files", "path": "C:/x"}).status_code, 422)

    def test_picker_only_projects_live_and_local_lists(self) -> None:
        names = {
            "diffusion_model": ("diffusion_models", "drama3_fp8experts_bf16.safetensors", CUSTOM,
                                "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "seedvr2_7b_int8_convrot.safetensors"),
            "text_encoder": ("text_encoders", "t5-base.safetensors", "qwen3vl_4b_fp8_scaled.safetensors",
                             "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            "vae": ("vae", "minimax_h3_video_vae_fp16.safetensors", "qwen_image_vae.safetensors",
                    "other_vae.safetensors", "seedvr2_ema_vae_fp16.safetensors"),
        }
        raw = {}
        for role, (folder, hidden, *visible) in names.items():
            directory = self.root / folder
            for name in (hidden, *visible):
                (directory / name).write_bytes(b"x")
            (directory / "nested").mkdir()
            (directory / "nested" / hidden).write_bytes(b"x")
            raw[role] = [hidden, *visible, f"nested/{hidden}", f"nested\\{hidden}"]
        sa3_encoder = "t5gemma_b_b_ul2.safetensors"
        (self.root / "text_encoders" / sa3_encoder).write_bytes(b"x")
        raw["text_encoder"].append(sa3_encoder)
        self.fake(unet=raw["diffusion_model"], clip=raw["text_encoder"], vae=raw["vae"])
        default = self.spec.default_spec_v2(1, 1024, 1024)
        choices = self.spec.v2_file_choices()
        recipe = {**default, "files": {role: entry[1] for role, entry in names.items()}}

        def unfiltered():
            self.assertEqual(asyncio.run(self.api._image_live_model_files()), raw)
            self.assertEqual(self.spec.v2_file_choices(), choices)
            self.assertEqual(self.spec.default_spec_v2(1, 1024, 1024), default)
            self.assertIsNone(asyncio.run(self.api._image_model_files_admit(recipe)))
            self.assertEqual(self.spec.missing_files(recipe), [])
            with mock.patch.object(self.api, "_image_live_loras", new=mock.AsyncMock(return_value=[])):
                self.assertIsNone(asyncio.run(self.api._image_model_missing_before_w45(recipe)))
            self.assertEqual(self.spec.validate_spec(recipe)["files"], recipe["files"])

        unfiltered()
        request = {"schema": SCHEMA, "kind": "image_producer_model_files"}
        with mock.patch.object(self.api, "_IMAGE_NON_IMAGE_FILES", frozenset()):
            before_live = self.post(request).json()["roles"]
        live = self.post(request).json()
        self.assertEqual(live["state"], "ready")
        for role, (_, hidden, *visible) in names.items():
            omitted = {hidden, sa3_encoder} if role == "text_encoder" else {hidden}
            self.assertEqual({row["name"] for row in before_live[role]}, {*visible, *omitted}, role)
            self.assertEqual({row["name"] for row in live["roles"][role]}, set(visible), role)
        unfiltered()

        async def down(client_self, class_type):
            raise self.api._comfy_client_module.ComfyClientError("down", reason_code="unreachable")
        with mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", down):
            local = self.post({**request, "refresh": True}).json()
            with mock.patch.object(self.api, "_IMAGE_NON_IMAGE_FILES", frozenset()):
                before_local = self.api._image_model_files_local(self.spec)
        self.assertEqual((local["state"], local["roles"]), ("unreachable", None))
        for role, rows in local["local"].items():
            live_names = {row["name"] for row in live["roles"][role]}
            omitted = {row["name"] for row in before_live[role]} - live_names
            self.assertEqual(rows, [row for row in before_local[role] if row["name"] not in omitted])
            self.assertEqual([row for row in rows if row["name"] in live_names], live["roles"][role])
        self.assertEqual(self.spec.missing_files(recipe), [])

    def test_a_future_image_use_keeps_a_file_in_the_picker(self) -> None:
        name = "synthetic_shared_weights.safetensors"
        (self.root / "diffusion_models" / name).write_bytes(b"x")
        variant = {"files": {"diffusion_model": {"folder": "diffusion_models", "names": [name]}}}
        voice = {"kind": "voice", "variants": [variant]}
        image = {"kind": "image", "variants": [variant]}
        target = {"kind": "image", "models": [{"folder": "unet", "filename": name}]}
        for families, manifests, expected in (
            ([voice], [], []), ([voice, image], [], [name]), ([voice], [target], [name]),
            ([voice], [{**target, "kind": "unknown"}], [name]),
        ):
            with self.subTest(families=families, manifests=manifests):
                blocked = self.api._image_non_image_files({"families": families}, manifests)
                with mock.patch.object(self.api, "_IMAGE_NON_IMAGE_FILES", blocked):
                    rows = self.api._image_model_files_rows(self.spec, {"diffusion_model": [name]})
                self.assertEqual([row["name"] for row in rows["diffusion_model"]], expected)

    def test_admission_requires_exact_live_membership_for_non_catalog_files(self) -> None:
        self.fake(unet=["krea2_turbo_int8_convrot.safetensors", CUSTOM])
        good = {**self.spec.default_spec_v2(1, 1024, 1024)}
        self.assertIsNone(asyncio.run(self.api._image_model_files_admit(good)))
        self.assertEqual(self.calls, 0)  # catalog files never ask the engine
        custom = {**good, "files": {**good["files"], "diffusion_model": CUSTOM}}
        self.assertIsNone(asyncio.run(self.api._image_model_files_admit(custom)))
        for name in ("not_listed.safetensors", "../" + CUSTOM, CUSTOM.upper(), "diffusion_models/" + CUSTOM):
            refused = asyncio.run(self.api._image_model_files_admit({**good, "files": {**good["files"], "diffusion_model": name}}))
            self.assertEqual(refused.status_code, 422, name)

    def test_contract_accepts_an_installed_custom_file_and_refuses_paths(self) -> None:
        good = self.spec.default_spec_v2(1, 1024, 1024)
        self.assertEqual(self.spec.validate_spec({**good, "files": {**good["files"], "diffusion_model": CUSTOM}})["files"]["diffusion_model"], CUSTOM)
        self.assertEqual(self.spec.validate_spec({**good, "files": {**good["files"], "diffusion_model": "old_unet.gguf"}})["files"]["diffusion_model"], "old_unet.gguf")
        self.assertEqual(self.spec.validate_spec({**good, "files": {**good["files"], "vae": "other_vae.safetensors"}})["files"]["vae"], "other_vae.safetensors")
        for role, name in (("diffusion_model", "missing.safetensors"), ("diffusion_model", "../vae/other_vae.safetensors"),
                           ("diffusion_model", "C:/models/x.safetensors"), ("diffusion_model", "a\\b.safetensors"),
                           ("diffusion_model", "notes.txt"), ("vae", CUSTOM), ("text_encoder", "other_vae.safetensors")):
            with self.assertRaises(ValueError, msg=(role, name)):
                self.spec.validate_spec({**good, "files": {**good["files"], role: name}})
        self.assertFalse(self.spec.custom_file_name_ok("x..safetensors"))


if __name__ == "__main__":
    unittest.main()
