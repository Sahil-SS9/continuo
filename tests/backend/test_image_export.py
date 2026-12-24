"""Picture export with the Suite's recipe in the file, and restore by drop (lane w1-imgout).

- round trip of every format on a real published picture of a real project: PNG 8 and 16 bit,
  JPEG (quality), WebP (lossy and lossless), TIFF 8 and 16 bit: dimensions, bit depth, the sRGB
  ICC profile, and the recipe (studio.image-recipe/1: model, prompt, seed, settings, parent
  sha256) read back from the file; sizes original / long edge / percent
- metadata off writes no recipe (no iTXt, no XMP), the pixels are the same
- the file lands in <project>/exports/images/ and never replaces one (-2); No project is refused
- 16 bit after a resize carries more than 256 levels (resampled in float, not 8-bit x 257)
- Display P3 is refused with the reason; bad settings 422; owner 404
- POST /image/recipe/read answers the recipe of dropped bytes or an approved file, and a plain
  picture answers no_recipe; the agent tools name the routes
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import io
import json
import secrets
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from fastapi import FastAPI
from PIL import Image

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name

SCHEMA = "studio.image-producer-operation/1"


def _picture_png(width: int, height: int) -> bytes:
    y, x = np.mgrid[0:height, 0:width]
    arr = np.stack([(x * 255 // max(1, width - 1)), (y * 255 // max(1, height - 1)), ((x + y) % 256)], axis=-1).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(arr, "RGB").save(out, "PNG")
    return out.getvalue()


def _png_chunks(data: bytes) -> list[bytes]:
    pos, kinds = 8, []
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kinds.append(data[pos + 4:pos + 8])
        pos += 12 + length
    return kinds


class ExportRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _picture_png(640, 480)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        approve_for_test(self, self.api, tmp.name)  # lane p5-prj: the artist approved the test folder
        base = Path(tmp.name)
        self.home = base / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=self.home)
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
        self.project_dir = base / "project"; self.project_dir.mkdir()
        # Through the recent registry, as /projects/create does: the export resolves the project by its id.
        created = self.api.studio_core.RecentProjectStore(hermes_home=self.home).create_project(self.project_dir, name="Export")
        self.project_id = created["project"]["project_id"]
        self.root.open_project(self.project_dir, expected_project_id=self.project_id)
        self.scope = "film_owner:" + self.project_id
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app
        self.job = self.generate()

    def call(self, method: str, path: str, body=None):
        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as client:
                return await client.request(method, path, json=body)
        return asyncio.run(run())

    def generate(self) -> str:
        body = self.call("POST", "/projects/image-producer/submit", {"schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": self.scope,
                         "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a lighthouse at dusk", "seed": 42,
                         "width": 640, "height": 480}).json()
        self.assertNotIn("error", body, body)
        st = self.call("POST", "/projects/image-producer/status", {"schema": SCHEMA, "kind": "image_producer_status", "owner_scope": self.scope,
                       "image_producer_job_id": body["image_producer_job_id"]}).json()
        self.assertEqual(st["state"], "published", st)
        return body["image_producer_job_id"]

    def export(self, **over):
        body = {"schema": "studio.image-export-request/1", "owner_scope": self.scope, "source": {"image_producer_job_id": self.job},
                "profile": "default", **over}
        return self.call("POST", "/image/export", body)

    def written(self, answer) -> bytes:
        self.assertTrue(answer["file"].startswith("exports/images/"), answer)
        return (self.project_dir / answer["file"]).read_bytes()

    def test_every_format_round_trips_with_icc_and_the_recipe(self) -> None:
        facts = importlib.import_module(self.api._image_contract_module().__package__ + ".image_export").file_facts
        cases = [({"format": "png"}, "png", 8, (640, 480)),
                 ({"format": "png", "bit_depth": 16, "size": {"mode": "long_edge", "value": 1000}}, "png", 16, (1000, 750)),
                 ({"format": "jpeg", "quality": 85, "size": {"mode": "percent", "value": 50}}, "jpeg", 8, (320, 240)),
                 ({"format": "webp", "quality": 80}, "webp", 8, (640, 480)),
                 ({"format": "webp", "lossless": True}, "webp", 8, (640, 480)),
                 ({"format": "tiff"}, "tiff", 16, (640, 480)),
                 ({"format": "tiff", "bit_depth": 8, "size": {"mode": "long_edge", "value": 320}}, "tiff", 8, (320, 240))]
        for over, fmt, depth, size in cases:
            with self.subTest(**{k: str(v) for k, v in over.items()}):
                r = self.export(**over)
                self.assertEqual(r.status_code, 200, r.text)
                ans = r.json()
                data = self.written(ans)
                self.assertEqual(hashlib.sha256(data).hexdigest(), ans["sha256"])
                f = facts(data)
                self.assertEqual((f["format"], f["bit_depth"], (f["width"], f["height"])), (fmt, depth, size))
                self.assertEqual(f["icc"], "sRGB built-in")
                recipe = f["recipe"]
                self.assertEqual(recipe["schema"], "studio.image-recipe/1")
                self.assertEqual((recipe["prompt"], recipe["seed"], recipe["operation"]), ("a lighthouse at dusk", 42, "create"))
                self.assertEqual(recipe["model"], "krea2_turbo_int8_convrot.safetensors")
                self.assertEqual(recipe["settings"]["steps"], recipe["apply"]["render_spec"]["steps"] if recipe["apply"]["render_spec"] else recipe["settings"]["steps"])
                self.assertEqual(recipe["picture_sha256"], ans["source"]["sha256"])
                self.assertEqual(recipe["export"]["format"], fmt)
                self.assertEqual(recipe, ans["recipe"])
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    self.assertEqual(im.size, size)

    def test_metadata_off_writes_no_recipe(self) -> None:
        reader = importlib.import_module(self.api._image_contract_module().__package__ + ".image_export").read_recipe
        for fmt in ("png", "jpeg", "webp", "tiff"):
            with self.subTest(fmt=fmt):
                on, off = self.export(format=fmt).json(), self.export(format=fmt, metadata=False).json()
                self.assertIsNone(off["recipe"])
                self.assertFalse(off["metadata"])
                data = self.written(off)
                self.assertEqual(reader(data)["reason"], "no_recipe")
                self.assertNotIn(b"studio.image-recipe", data)
                self.assertNotIn(b"filmsuite:recipe", data)
                if fmt == "png":
                    self.assertNotIn(b"iTXt", _png_chunks(data))
                    on_px = np.asarray(Image.open(io.BytesIO(self.written(on))))
                    self.assertTrue(np.array_equal(on_px, np.asarray(Image.open(io.BytesIO(data)))))
                else:
                    with Image.open(io.BytesIO(data)) as im:
                        self.assertFalse(im.info.get("xmp"))

    def test_png_8_bit_pixels_are_the_published_picture(self) -> None:
        data = self.written(self.export(format="png").json())
        self.assertTrue(np.array_equal(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")),
                                       np.asarray(Image.open(io.BytesIO(self.png)).convert("RGB"))))

    def shown(self, arr) -> dict:
        out = io.BytesIO(); Image.fromarray(arr, "RGB").save(out, "PNG"); data = out.getvalue()
        return {"png_b64": base64.b64encode(data).decode(), "sha256": hashlib.sha256(data).hexdigest(), "recipe": {"adjusted": True, "masks": 0}}

    def test_m43_export_writes_the_shown_pixels(self) -> None:
        # Exposure +1 on screen: the page sends the flattened picture; the file is that picture, not the Original.
        src = np.asarray(Image.open(io.BytesIO(self.png)).convert("RGB")).astype(np.float64)
        brighter = np.clip(src * 2.0, 0, 255).astype(np.uint8)
        answer = self.export(format="png", pixels=self.shown(brighter)).json()
        self.assertTrue(answer.get("shown"), answer)
        got = np.asarray(Image.open(io.BytesIO(self.written(answer))).convert("RGB")).astype(np.float64)
        self.assertTrue(np.array_equal(got, brighter.astype(np.float64)))
        self.assertGreater(got.mean() - src.mean(), 40.0)
        self.assertEqual(answer["recipe"]["edit"]["adjusted"], True)
        # A crop: the size follows the shown picture.
        crop = self.export(format="png", pixels=self.shown(brighter[10:110, 20:220])).json()
        self.assertEqual((crop["width"], crop["height"]), (200, 100), crop)
        bad = self.shown(brighter); bad["sha256"] = "0" * 64
        self.assertEqual(self.export(format="png", pixels=bad).json()["error"]["code"], "invalid_pixels")

    def test_m43_saved_edits_are_never_dropped_silently(self) -> None:
        sha = self.call("POST", "/projects/image-producer/status", {"schema": SCHEMA, "kind": "image_producer_status", "owner_scope": self.scope,
                        "image_producer_job_id": self.job}).json()
        sha = (sha.get("artifact") or {}).get("artifact_sha256") or hashlib.sha256(self.png).hexdigest()
        wrote = self.call("POST", "/image/edits/write", {"schema": "studio.image-edits/1", "owner_scope": self.scope, "sha256": sha, "expected_revision": 0,
                          "develop": {"schema": "studio.image-develop/1", "light": {"exposure": 1}}, "history": None}).json()
        self.assertEqual(wrote.get("revision"), 1, wrote)
        refused = self.export(format="png")
        self.assertEqual(refused.status_code, 409)
        self.assertEqual(refused.json()["error"]["code"], "export_has_edits")
        self.assertIn("export_edit", refused.json()["error"]["message"])
        self.assertFalse((self.project_dir / "exports" / "images").exists() and any((self.project_dir / "exports" / "images").iterdir()))
        original = self.export(format="png", original=True).json()
        self.assertTrue(np.array_equal(np.asarray(Image.open(io.BytesIO(self.written(original))).convert("RGB")),
                                       np.asarray(Image.open(io.BytesIO(self.png)).convert("RGB"))))

    def test_16_bit_after_a_resize_is_real_16_bit(self) -> None:
        data = self.written(self.export(format="png", bit_depth=16, size={"mode": "long_edge", "value": 1280}).json())
        width, height = struct.unpack(">II", data[16:24])
        pos, idat = 8, b""
        while pos < len(data):
            length = struct.unpack(">I", data[pos:pos + 4])[0]
            if data[pos + 4:pos + 8] == b"IDAT":
                idat += data[pos + 8:pos + 8 + length]
            pos += 12 + length
        raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, 1 + width * 6)[:, 1:]
        values = raw.copy().view(">u2").reshape(height, width, 3)
        self.assertGreater(int((values % 257 != 0).sum()), width * height // 4)  # not 8-bit x 257
        same = self.written(self.export(format="png", bit_depth=16).json())
        idat = b""; pos = 8
        while pos < len(same):
            length = struct.unpack(">I", same[pos:pos + 4])[0]
            if same[pos + 4:pos + 8] == b"IDAT":
                idat += same[pos + 8:pos + 8 + length]
            pos += 12 + length
        raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(480, 1 + 640 * 6)[:, 1:]
        self.assertTrue(np.all(raw.copy().view(">u2") % 257 == 0))  # original size: exact x257 promotion

    def test_files_are_never_replaced_and_no_project_is_refused(self) -> None:
        a = self.export(format="png", name="Light house").json()
        b = self.export(format="png", name="Light house").json()
        self.assertEqual(a["file"], "exports/images/Light house-640x480.png")
        self.assertEqual(b["file"], "exports/images/Light house-640x480-2.png")
        r = self.call("POST", "/image/export", {"schema": "studio.image-export-request/1", "owner_scope": "film_owner:scratch",
                                                "source": {"image_producer_job_id": self.job}})
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (409, "export_needs_project"))

    def test_refusals_are_finite(self) -> None:
        r = self.export(color_profile="display_p3")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "profile_unavailable"))
        self.assertIn("Display P3", r.json()["error"]["message"])
        for over in ({"format": "jpeg", "bit_depth": 16}, {"format": "png", "quality": 80}, {"format": "jpeg", "quality": 0},
                     {"format": "png", "lossless": True}, {"size": {"mode": "percent", "value": 900}}, {"metadata": "yes"}):
            with self.subTest(**{k: str(v) for k, v in over.items()}):
                self.assertEqual(self.export(**over).status_code, 422)
        r = self.export(source={"image_producer_job_id": "imgjob_" + "0" * 32})
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (404, "picture_unknown"))
        opts = self.call("GET", "/image/export/options").json()
        self.assertEqual([f["id"] for f in opts["formats"]], ["png", "jpeg", "webp", "tiff"])
        self.assertEqual(opts["color_profiles"][1]["available"], False)

    def test_restore_by_drop_reads_the_recipe(self) -> None:
        ans = self.export(format="jpeg").json()
        data = self.written(ans)
        r = self.call("POST", "/image/recipe/read", {"schema": "studio.image-recipe-read/1", "data_b64": base64.b64encode(data).decode()})
        self.assertEqual(r.status_code, 200, r.text)
        got = r.json()
        self.assertEqual((got["found"], got["format"], got["where"]), (True, "jpeg", "xmp"))
        self.assertEqual(got["recipe"], ans["recipe"])
        self.assertEqual(got["recipe"]["apply"]["route"], "/projects/image-producer/submit")
        by_path = self.call("POST", "/image/recipe/read", {"schema": "studio.image-recipe-read/1", "path": str(self.project_dir / ans["file"]),
                                                           "approved_roots": [str(self.project_dir)]}).json()
        self.assertEqual(by_path["recipe"], ans["recipe"])
        plain = self.call("POST", "/image/recipe/read", {"schema": "studio.image-recipe-read/1", "data_b64": base64.b64encode(self.png).decode()}).json()
        self.assertEqual((plain["found"], plain["reason"]), (False, "no_recipe"))
        outside = self.call("POST", "/image/recipe/read", {"schema": "studio.image-recipe-read/1", "path": str(self.project_dir / ans["file"]),
                                                           "approved_roots": [str(self.home)]})
        self.assertEqual((outside.status_code, outside.json()["error"]["code"]), (422, "path_refused"))
        junk = self.call("POST", "/image/recipe/read", {"schema": "studio.image-recipe-read/1", "data_b64": base64.b64encode(b"not a picture").decode()}).json()
        self.assertEqual(junk["reason"], "not_a_picture")


class RecipeOfDerivedPictures(unittest.TestCase):
    def test_an_upscaled_picture_names_its_parent_and_settings(self) -> None:
        api = load_repository_plugin_api()
        package = api._image_contract_module().__package__
        up = importlib.import_module(package + ".image_upscale")
        exporter = importlib.import_module(package + ".image_export")
        sha = "c" * 64
        snap = up.build_snapshot({"schema": up.SCHEMA, "source_job_id": "imgjob_" + "1" * 32, "source_sha256": sha, "source_size": [1024, 1024],
                                  "image": up.upload_name(sha), "mode": "factor", "factor": 4, "long_edge": None, "tile_size": 512,
                                  "tile_overlap": 128, "color_correction": "lab", "model": up.MODEL_FILE, "vae": up.VAE_FILE}, 42, 4096, 4096,
                                 {"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
                                  "draft_generation": 0, "basis_content_sha256": "d" * 64},
                                 {"mode": "current", "owner_token": "tok", "expected_revision": 1})
        recipe = exporter.recipe_for({"request_snapshot": snap, "artifact": {"artifact_sha256": "e" * 64}})
        self.assertEqual((recipe["operation"], recipe["parent_sha256"], recipe["model"]), ("upscale", sha, up.MODEL_FILE))
        self.assertEqual(recipe["settings"]["factor"], 4)
        data = exporter.encode(_picture_png(64, 64), exporter.normalize({"format": "webp"}, (64, 64)), recipe)["data"]
        self.assertEqual(exporter.read_recipe(data)["recipe"], recipe)


class ExportAgentToolTests(unittest.TestCase):
    def test_the_agent_tools_name_the_routes(self) -> None:
        text = (repository_root() / "backend/film-suite/agent_tools.py").read_text(encoding="utf-8")
        for row in ('("continuo_image_export", "POST", "/image/export"', '("continuo_image_export_options", "GET", "/image/export/options"',
                    '("continuo_image_recipe_read", "POST", "/image/recipe/read"'):
            self.assertIn(row, text)


if __name__ == "__main__":
    unittest.main()
