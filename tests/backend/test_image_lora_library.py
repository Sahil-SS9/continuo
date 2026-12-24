"""WP7: the LoRA library.

Every LoRA ComfyUI lists (faked /object_info, never a real engine) plus the
builder catalog's; local metadata from sidecars, the safetensors header and a
preview picture; an on-demand Civitai lookup by SHA256 through an injected fake
fetcher (never civitai.com).  Caches live in plugin-data, never beside the
user's files.  A submit naming a non-catalog LoRA is admitted only when the
name is an exact member of the live list.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name

SCHEMA = "studio.image-producer-operation/1"
CATALOG_LORA = "krea2/krea2-style-a.safetensors"
CATALOG_OPTION = {"axis": "lora", "axis_label": "LoRA", "key": "style_a", "label": "Style A", "text": "style a look",
                  "group": "Krea 2 Turbo", "strength": 0.8, "file": CATALOG_LORA}
# A second catalog LoRA whose file is not installed (the list still offers it, as not installed).
MISSING_OPTION = {**CATALOG_OPTION, "key": "style_b", "label": "Style B", "text": "style b look",
                  "file": "krea2/krea2-style-b.safetensors"}
NEW_LORA = "styles/ink_wash_v2.safetensors"
BARE_LORA = "plain_header.safetensors"


def _png(color=(200, 30, 30), size=(64, 48)) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def _safetensors(meta: dict[str, str]) -> bytes:
    header = json.dumps({"__metadata__": meta, "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\0\0\0\0"


class FakeCivitai:
    def __init__(self) -> None:
        self.json_calls: list[str] = []
        self.byte_calls: list[str] = []
        self.status = 200
        self.fail = False
        self.version_description = "<p>Ink <b>wash</b> look.</p>"
        self.model_description = ""

    def fetch_json(self, url: str):
        self.json_calls.append(url)
        if self.fail:
            raise OSError("offline")
        if self.status != 200:
            return self.status, None
        if "/api/v1/models/" in url:
            return 200, {"id": 111, "description": self.model_description}
        return 200, {
            "id": 222, "modelId": 111, "name": "v2.0", "baseModel": "Flux.1 D", "trainedWords": ["inkwash style", "sumi-e"],
            "description": self.version_description, "model": {"name": "Ink Wash"},
            "images": [
                {"url": "https://image.civitai.com/x/abc/width=1024/1.jpeg", "type": "image", "width": 1024, "height": 1024, "meta": {"prompt": "a heron, inkwash style"}},
                {"url": "https://image.civitai.com/x/abc/width=1024/2.mp4", "type": "video"},
                {"url": "https://evil.example.com/3.jpeg", "type": "image"},
                {"url": "https://image.civitai.com/x/abc/width=1024/4.jpeg", "type": "image", "meta": {"prompt": "mountains"}},
            ],
        }

    def fetch_bytes(self, url: str):
        self.byte_calls.append(url)
        return _png((10, 120, 200), (300, 200))


class LoraLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.spec = importlib.import_module(own_name("film_suite_generation") + ".krea2_render_spec")
        cls.lib = cls.api._lora_library_module

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.models = base / "models"
        self.home = base / "home"
        loras = self.models / "loras"
        (loras / "krea2").mkdir(parents=True)
        (loras / "styles").mkdir(parents=True)
        (loras / CATALOG_LORA).write_bytes(_safetensors({}))
        new = loras / "styles" / "ink_wash_v2.safetensors"
        new.write_bytes(_safetensors({"ss_base_model_version": "sdxl_base_v1-0"}))
        (loras / "styles" / "ink_wash_v2.civitai.info").write_text(json.dumps({
            "id": 9, "modelId": 8, "baseModel": "Krea 2", "trainedWords": ["inkwash"], "model": {"name": "Ink Wash (local)"}}), encoding="utf-8")
        (loras / "styles" / "ink_wash_v2.preview.png").write_bytes(_png())
        (loras / BARE_LORA).write_bytes(_safetensors({"modelspec.trigger_phrase": "bare thing, moody", "modelspec.architecture": "flux-1-dev/lora"}))
        self.new_bytes = new.read_bytes()
        # The public builder catalog ships no presets: a synthetic one with a single catalog LoRA stands in for the
        # catalog the route (_image_lora_catalog) and the contract (krea2_render_spec.CATALOG) read.
        catalog_file = base / "krea2-builder-catalog.v1.json"
        catalog_file.write_text(json.dumps({"schema": "studio.krea2-builder-catalog/1", "version": 1, "axes": ["lora"],
                                            "options": [CATALOG_OPTION, MISSING_OPTION]}), encoding="utf-8")
        for target, name, value in ((self.spec, "CATALOG", catalog_file),
                                    (self.api, "_image_lora_catalog", lambda: {o["file"]: dict(o) for o in (CATALOG_OPTION, MISSING_OPTION)})):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        for target, name, value in ((self.spec, "MODEL_ROOT", self.models), (self.api, "_active_hermes_home", lambda: self.home)):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        self.api._IMAGE_LORA_CACHE.update(until=0.0, names=None)
        self.addCleanup(self.api._IMAGE_LORA_CACHE.update, until=0.0, names=None)
        self.api._IMAGE_LORA_LIBRARIES.clear()
        self.addCleanup(self.api._IMAGE_LORA_LIBRARIES.clear)
        self.civitai = FakeCivitai()
        real = self.lib.LoraLibrary

        def factory(root):
            return real(root, fetch_json=self.civitai.fetch_json, fetch_bytes=self.civitai.fetch_bytes, clock=lambda: 1_790_000_000)
        patch = mock.patch.object(self.lib, "LoraLibrary", factory)
        patch.start(); self.addCleanup(patch.stop)
        self.calls = 0
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    def engine(self, names=(CATALOG_LORA, NEW_LORA, BARE_LORA, "gone.safetensors"), windows=True):
        test = self
        listed = [n.replace("/", "\\") if windows else n for n in names]

        async def fake(client_self, class_type):
            test.calls += 1
            return {class_type: {"input": {"required": {"lora_name": [listed] if class_type == "LoraLoader" else ["COMBO", {"options": listed}]}}}}
        patch = mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", fake)
        patch.start(); self.addCleanup(patch.stop)

    def post(self, path, body):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t") as c:
                return await c.post(path, json=body)
        return asyncio.run(call())

    def loras(self, **extra):
        return self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras", **extra})

    def info(self, name, fetch=False):
        return self.post("/projects/image-producer/lora-info", {"schema": SCHEMA, "kind": "image_producer_lora_info", "name": name, "fetch": fetch})

    def test_list_has_every_engine_lora_with_local_metadata_and_the_catalog(self) -> None:
        self.engine()
        body = self.loras().json()
        self.assertEqual(body["state"], "ready")
        rows = {row["name"]: row for row in body["loras"]}
        self.assertNotIn("gone.safetensors", rows)  # listed but not a file: never offered
        self.assertTrue(rows[CATALOG_LORA]["known"] and rows[CATALOG_LORA]["key"] == "style_a")
        new = rows[NEW_LORA]
        self.assertEqual((new["known"], new["installed"], new["label"], new["base_model"], new["triggers"], new["has_preview"], new["civitai"], new["folder"]),
                         (False, True, "Ink Wash (local)", "Krea 2", ["inkwash"], True, "none", "styles"))
        bare = rows[BARE_LORA]
        self.assertEqual((bare["triggers"], bare["base_model"], bare["has_preview"]), (["bare thing", "moody"], "FLUX.1", False))
        # catalog rows first; a missing catalog file is still listed as not installed
        self.assertTrue(all(row["known"] for row in body["loras"][: sum(r["known"] for r in body["loras"])]))
        self.assertTrue(any(row["known"] and not row["installed"] for row in body["loras"]))
        n = self.calls
        self.loras(); self.assertEqual(self.calls, n)
        self.loras(refresh=True); self.assertEqual(self.calls, n + 2)

    def test_list_without_engine_still_offers_the_catalog_and_rejects_unknown_keys(self) -> None:
        async def down(client_self, class_type):
            raise self.api._comfy_client_module.ComfyClientError("down", reason_code="unreachable")
        with mock.patch.object(self.api._comfy_client_module.ComfyUIClient, "object_info", down):
            body = self.loras().json()
        self.assertEqual(body["state"], "unreachable")
        self.assertTrue(body["loras"] and all(row["known"] for row in body["loras"]))
        self.assertEqual(self.loras(path="C:/x").status_code, 422)

    def test_thumbs_come_from_the_sidecar_preview_and_only_for_listed_names(self) -> None:
        self.engine()
        body = self.post("/projects/image-producer/lora-thumbs", {"schema": SCHEMA, "kind": "image_producer_lora_thumbs",
                                                                  "names": [NEW_LORA, BARE_LORA, "../x.safetensors", "other/not_listed.safetensors"]}).json()
        self.assertEqual(set(body["thumbs"]), {NEW_LORA, BARE_LORA})
        self.assertTrue(body["thumbs"][NEW_LORA].startswith("data:image/webp;base64,"))
        self.assertIsNone(body["thumbs"][BARE_LORA])
        cache = self.home / "plugin-data" / "film-suite" / "lora-library"
        self.assertTrue(any(p.name.startswith("thumb-") for p in cache.iterdir()))
        # nothing written beside the user's files
        self.assertEqual(sorted(p.name for p in (self.models / "loras" / "styles").iterdir()),
                         ["ink_wash_v2.civitai.info", "ink_wash_v2.preview.png", "ink_wash_v2.safetensors"])

    def test_fetch_info_asks_civitai_once_by_sha256_and_caches_examples(self) -> None:
        self.engine()
        before = self.info(NEW_LORA).json()
        self.assertEqual((before["civitai"], before["examples"], self.civitai.json_calls), ("none", [], []))
        self.assertEqual(before["link"], "https://civitai.com/models/8?modelVersionId=9")
        after = self.info(NEW_LORA, fetch=True).json()
        digest = hashlib.sha256(self.new_bytes).hexdigest()
        self.assertEqual(self.civitai.json_calls, ["https://civitai.com/api/v1/model-versions/by-hash/" + digest])
        self.assertEqual((after["civitai"], after["base_model"], after["triggers"], after["model_name"], after["description"]),
                         ("found", "FLUX.1", ["inkwash style", "sumi-e"], "Ink Wash", "Ink wash look."))
        self.assertEqual(after["link"], "https://civitai.com/models/111?modelVersionId=222")
        self.assertEqual([e["prompt"] for e in after["examples"]], ["a heron, inkwash style", "mountains"])
        self.assertTrue(all(e["src"].startswith("data:image/webp;base64,") for e in after["examples"]))
        # small renditions only, from the allowlisted image host; video and foreign hosts skipped
        self.assertEqual(self.civitai.byte_calls, ["https://image.civitai.com/x/abc/width=640/1.jpeg", "https://image.civitai.com/x/abc/width=640/4.jpeg"])
        # A reread (new library object, same cache dir) needs no network and no rehash.
        self.api._IMAGE_LORA_LIBRARIES.clear()
        with mock.patch.object(hashlib, "sha256", side_effect=AssertionError("rehashed")):
            again = self.info(NEW_LORA).json()
        self.assertEqual((again["civitai"], len(again["examples"]), len(self.civitai.json_calls)), ("found", 2, 1))
        row = {r["name"]: r for r in self.loras().json()["loras"]}[NEW_LORA]
        self.assertEqual((row["civitai"], row["base_model"]), ("found", "FLUX.1"))
        # the version had a description: the model was not asked
        self.assertEqual(len(self.civitai.json_calls), 1)

    def test_an_empty_version_description_is_taken_from_the_model(self) -> None:
        self.engine()
        self.civitai.version_description = ""
        self.civitai.model_description = "<p>Ink Wash <i>Movie</i> Still</p>"
        after = self.info(NEW_LORA, fetch=True).json()
        self.assertEqual(self.civitai.json_calls[1:], ["https://civitai.com/api/v1/models/111"])
        self.assertEqual(after["description"], "Ink Wash Movie Still")

    def test_a_found_answer_from_before_v2_reads_as_not_asked_and_keeps_its_base(self) -> None:
        self.engine()
        self.info(NEW_LORA, fetch=True)
        digest = hashlib.sha256(self.new_bytes).hexdigest()
        cache = next(self.home.rglob(digest + ".json"))
        old = json.loads(cache.read_text(encoding="utf-8"))
        old.pop("v"); old["base_model"] = "minimax_h3"; old["examples"] = []
        cache.write_text(json.dumps(old), encoding="utf-8")
        self.api._IMAGE_LORA_LIBRARIES.clear()
        row = {r["name"]: r for r in self.loras().json()["loras"]}[NEW_LORA]
        self.assertEqual((row["civitai"], row["base_model"]), ("none", "MiniMax H3"))
        self.assertEqual(self.info(NEW_LORA, fetch=True).json()["civitai"], "found")

    def test_base_names_fold_into_one_family_label(self) -> None:
        fam = self.lib.base_family
        for raw in ("minimax_h3", "MiniMax-H3/lora", "minimax_h3_ref2va", "Comfy-Org/MiniMax-H3 minimax_h3_fl2va_bf16"):
            self.assertEqual(fam(raw), "MiniMax H3", raw)
        self.assertEqual([fam(v) for v in ("krea2", "krea2/lora", "Krea 2")], ["Krea 2"] * 3)
        self.assertEqual([fam(v) for v in ("qwen_image", "Qwen-Image/lora", "qwen_image_2", "Qwen 2.1")],
                         ["Qwen-Image", "Qwen-Image", "Qwen-Image 2.1", "Qwen-Image 2.1"])
        self.assertEqual([fam(v) for v in ("anima/lora", "anima-preview/lora", "Unknown", "", "odd_thing/lora")],
                         ["Anima", "Anima", "", "", "odd thing"])

    def test_a_newer_model_of_the_same_maker_is_never_folded_into_the_older_family(self) -> None:
        # w45-s13 item 1: "klein" alone named every Klein FLUX.2 Klein, so a FLUX.3 Klein LoRA was refused on FLUX.3 Klein.
        # One row per family: trainer metadata (ss_base_model_version, modelspec.architecture) and Civitai/HF baseModel.
        fam = self.lib.base_family
        rows = {
            "FLUX.3 Klein": ("flux3_klein_style.safetensors", "FLUX.3-Klein-lora", "flux-3-klein", "FLUX.3 [klein]",
                             "Flux.3 Klein", "flux3_image_klein_sd", "black-forest-labs/flux-3-image-klein"),
            "FLUX.2 Klein": ("Flux.2 Klein 9B", "Flux.2 Klein 9B-base", "FLUX.2 [klein]", "flux-2-klein-9b-kv",
                             "black-forest-labs/FLUX.2-klein-9B", "flux2_klein",
                             "klein", "Klein 9B"),  # bare Klein keeps today's meaning: the only Klein before FLUX.3
            "FLUX.2": ("Flux.2 D", "FLUX.2 [dev]", "flux2"),
            "FLUX.1": ("Flux.1 D", "Flux.1 S", "flux-1-dev/lora", "Flux.1 Krea", "flux1-krea-dev", "FLUX.1 Kontext",
                       "fluxlisimo_aura_v2-FLUX-Krea.safetensors"),  # FLUX.1 Krea [dev] is FLUX.1, not Krea 2
            "Krea 2": ("krea2", "Krea 2", "krea-community/Krea-2-Turbo", "urn:air:krea2:repository:huggingface:krea/Krea-2-Raw"),
            "Qwen-Image 2.1": ("qwen_image_2", "Qwen-Image 2.1", "Qwen 2.1", "p_qwen_image_2.1_8step_v0.1.safetensors"),
            "Qwen-Image": ("qwen_image", "Qwen-Image/lora", "Qwen", "Qwen-Image-Edit-2509"),
            "MiniMax H3": ("minimax_h3", "MiniMax-H3", "minimax-h3-fl2va", "mm-h3", "minimax"),  # H3: MiniMax's one LoRA model
            "Wan 2.2": ("Wan Video 2.2 I2V-A14B", "Wan Video 2.2 TI2V-5B", "wan2.2", "wan_2_2"),
            "Anima": ("anima", "anima/lora", "anima-preview/lora", "urn:air:anima:repository:huggingface:circlestone-labs/Anima-"),
            "Ideogram 4": ("ideogram4", "Ideogram 4"),
            "LTX Video": ("LTXV", "ltx-video-0.9"),
            "Hunyuan Video": ("Hunyuan Video", "hunyuan_video"),
        }
        for label, values in rows.items():
            for value in values:
                self.assertEqual(fam(value), label, value)
        # A newer or different model of the same maker is not an older family: it keeps its own name (unknown to the
        # admission check, which refuses it on every catalog model rather than load it on the wrong one).
        for value in ("FLUX.3 [dev]", "flux-4-klein", "Krea 1", "Qwen-Image 2.5", "Qwen-Image 3", "MiniMax Hailuo 02",
                      "Ideogram 5", "Wan Video 2.5", "LTX-2", "LTXV2", "Hunyuan Image 2.1", "HunyuanVideo 1.5",
                      "Animagine XL", "AnimateDiff", "swan lake", "ltx2-bntb_animation-style-12000.safetensors",
                      "ltx-2-19b-distilled-lora-384.safetensors"):
            self.assertNotIn(fam(value), ("FLUX.3 Klein", "FLUX.2 Klein", "FLUX.2", "FLUX.1", "Krea 2", "Qwen-Image 2.1",
                                          "Qwen-Image", "MiniMax H3", "Ideogram 4", "Wan 2.2", "Wan", "LTX Video",
                                          "Hunyuan Video", "Anima"), value)
        # The file-name fallback (no metadata) knows both Klein generations and does not read "animagine" as Anima.
        for name, label in (("flux3_klein_style.safetensors", "FLUX.3 Klein"), ("flux2-klein_ink.safetensors", "FLUX.2 Klein"),
                            ("animagine_xl_style.safetensors", "")):
            path = self.models / "loras" / name
            path.write_bytes(_safetensors({}))
            self.assertEqual(self.lib.local_info(path)["base_model"], label, name)

    def test_a_flux3_klein_lora_is_admitted_on_flux3_klein_and_refused_on_flux2_klein(self) -> None:
        run = importlib.import_module(self.api._image_contract_module().__package__ + ".image_workflow_run")
        lora = [{"file": "flux3_klein_style.safetensors", "strength": 1.0}]
        base_of = lambda name: self.lib.base_family(name)  # noqa: E731 - the name as its only metadata
        run.admit_loras("flux3-klein-sd-create-v1", "flux3_klein", lora, [lora[0]["file"]], base_of)
        with self.assertRaises(run.RunError) as other:
            run.admit_loras("flux2-klein-9b-t2i-v1", "flux2_klein", lora, [lora[0]["file"]], base_of)
        self.assertEqual(other.exception.code, "lora_family_mismatch")
        self.assertIn("FLUX.3 Klein LoRA", other.exception.message)

    def test_a_lora_without_base_metadata_takes_a_strong_family_word_from_its_name(self) -> None:
        path = self.models / "loras" / "minimax_h3_ref_lora_rank_256.safetensors"
        path.write_bytes(_safetensors({}))
        self.assertEqual(self.lib.local_info(path)["base_model"], "MiniMax H3")
        plain = self.models / "loras" / "vintage_tape.safetensors"
        plain.write_bytes(_safetensors({}))
        self.assertEqual(self.lib.local_info(plain)["base_model"], "")

    def test_redirects_are_followed_only_to_civitai_https_hosts(self) -> None:
        ok = self.lib._host_ok
        self.assertTrue(ok("https://blobs-b2.civitai.com/file/x.jpg", redirected=True))
        self.assertFalse(ok("https://blobs-b2.civitai.com/file/x.jpg"))  # never a first request
        for bad in ("http://blobs-b2.civitai.com/x", "https://civitai.com.evil.example/x", "https://evilcivitai.com/x",
                    "https://u@blobs-b2.civitai.com/x", "https://blobs-b2.civitai.com:8443/x"):
            self.assertFalse(ok(bad, redirected=True), bad)
        handler = self.lib._CivitaiRedirect()
        with self.assertRaises(self.lib.LoraLibraryError):
            handler.redirect_request(None, None, 301, "Moved", {}, "https://evil.example.com/x.jpg")

    def test_fetch_failures_are_quiet_and_not_cached_while_not_found_is(self) -> None:
        self.engine()
        self.civitai.fail = True
        body = self.info(BARE_LORA, fetch=True)
        self.assertEqual(body.status_code, 200)
        self.assertEqual(body.json()["fetch_error"]["code"], "civitai_unavailable")
        self.assertEqual(body.json()["civitai"], "none")
        self.civitai.fail = False
        self.civitai.status = 404
        self.assertEqual(self.info(BARE_LORA, fetch=True).json()["civitai"], "not_found")
        self.assertEqual(self.info(BARE_LORA).json()["civitai"], "not_found")

    def test_info_refuses_names_the_engine_does_not_list(self) -> None:
        self.engine(names=(CATALOG_LORA,))
        self.assertEqual(self.info(NEW_LORA).status_code, 404)
        self.assertEqual(self.info("../escape.safetensors").status_code, 404)
        self.assertEqual(self.post("/projects/image-producer/lora-info", {"schema": SCHEMA, "kind": "image_producer_lora_info", "name": "C:/x.safetensors"}).status_code, 422)
        self.assertEqual(self.civitai.json_calls, [])

    def test_submit_admission_requires_exact_live_membership_for_non_catalog_loras(self) -> None:
        self.engine()
        good = self.spec.default_spec_v2(1, 1024, 1024)
        self.assertIsNone(asyncio.run(self.api._image_lora_admit({**good, "loras": [{"file": CATALOG_LORA, "strength": 1}]})))
        self.assertEqual(self.calls, 0)  # catalog LoRAs never ask the engine
        self.assertIsNone(asyncio.run(self.api._image_lora_admit({**good, "loras": [{"file": NEW_LORA, "strength": 0.7}]})))
        for name in ("styles/not_listed.safetensors", "styles\\ink_wash_v2.safetensors", NEW_LORA.upper(), "../" + NEW_LORA):
            refused = asyncio.run(self.api._image_lora_admit({**good, "loras": [{"file": name, "strength": 1}]}))
            self.assertEqual(refused.status_code, 422, name)

    def test_contract_accepts_an_installed_custom_lora_and_refuses_paths(self) -> None:
        good = self.spec.default_spec_v2(1, 1024, 1024)
        files = {"diffusion_model": "krea2_turbo_int8_convrot.safetensors", "text_encoder": "qwen3vl_4b_fp8_scaled.safetensors", "vae": "qwen_image_vae.safetensors"}
        for folder, name in (("diffusion_models", files["diffusion_model"]), ("text_encoders", files["text_encoder"]), ("vae", files["vae"])):
            (self.models / folder).mkdir(parents=True, exist_ok=True)
            (self.models / folder / name).write_bytes(b"x")
        spec = {**good, "files": files, "loras": [{"file": NEW_LORA, "strength": 0.7}, {"file": BARE_LORA, "strength": 1}]}
        self.assertEqual([item["file"] for item in self.spec.validate_spec(spec)["loras"]], [NEW_LORA, BARE_LORA])
        for name in ("styles/missing.safetensors", "../loras/" + BARE_LORA, "C:/models/x.safetensors", "styles\\ink_wash_v2.safetensors",
                     "/abs.safetensors", "styles/./ink_wash_v2.safetensors", "styles/ink_wash_v2.civitai.info", "styles"):
            with self.assertRaises(ValueError, msg=name):
                self.spec.validate_spec({**spec, "loras": [{"file": name, "strength": 1}]})

    def test_safetensors_reader_is_bounded(self) -> None:
        path = self.models / "loras" / "huge.safetensors"
        path.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
        self.assertEqual(self.lib.safetensors_metadata(path), {})
        self.assertFalse(self.lib.name_ok("a/../b.safetensors"))
        self.assertFalse(self.lib.name_ok("a\\b.safetensors"))
        self.assertTrue(self.lib.name_ok("a b/c (1).safetensors"))


if __name__ == "__main__":
    unittest.main()
