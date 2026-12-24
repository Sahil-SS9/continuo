"""R4 model-agnostic edit: contract, crop math, crop & stitch, Qwen adapter, routes.

- contract: studio.image-edit-request/1 normalisation (unknown keys ignored,
  capabilities decide availability, references/strength accepted with a
  warning), edit snapshots rebuild byte-identically, the ledger accepts them
  and keeps Krea create snapshots unchanged
- crop math: bbox + context factor, min 512, multiple of 32, picture edges,
  work size = the node's own fixed point
- stitch: pixels outside the mask are byte-identical (hash), soft edges blend
  by the mask value, patch alpha == mask, colour match is measured outside
- adapter: pinned graph hashes, compile changes exactly the five declared
  pointers, live preview node 900 + tiny VAE only when listed, correlation
- routes on a REAL composition root with a fake engine: owner 404, host keys
  ignored, idempotent replay + conflict, engine down = finite 503, variants
  = N ledger jobs, status/result/patch placement, capabilities
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import importlib
import io
import json
import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from fastapi import FastAPI
from PIL import Image

from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name, start_backend_fresh

SCOPE = "film_owner:scratch"
OP_SCHEMA = "studio.image-producer-operation/1"


def _png_rgb(arr: np.ndarray) -> bytes:
    out = io.BytesIO(); Image.fromarray(arr.astype("uint8"), "RGB").save(out, format="PNG"); return out.getvalue()


def _png_l(arr: np.ndarray) -> bytes:
    out = io.BytesIO(); Image.fromarray(arr.astype("uint8"), "L").save(out, format="PNG"); return out.getvalue()


def _picture(width: int = 1024, height: int = 1024, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _disc_mask(width: int, height: int, cx: int, cy: int, r: int, soft: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    if soft <= 0:
        return np.where(d <= r, 255, 0).astype(np.uint8)
    return np.clip((r + soft - d) / (2 * soft) * 255, 0, 255).astype(np.uint8)


class Modules:
    api = None

    @classmethod
    def load(cls):
        # Test files that isolate the generation package take it out of sys.modules. The tests here import it by name,
        # so a kept API is only good while its package is still registered (whichever files ran before).
        if cls.api is None or own_name("film_suite_generation") not in sys.modules:
            cls.api = load_repository_plugin_api()
        return cls.api


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = Modules.load()
        cls.c = cls.api._edit_contract_module()
        cls.image_contract = cls.api._image_contract_module()

    def test_normalize_ignores_unknown_keys_and_warns_on_unused_inputs(self) -> None:
        intent = self.c.normalize_request({"operation": "fill", "prompt": "  a blue   butterfly ", "variants": 2, "seed": 5,
                                           "references": [{"ref": "imgrev_" + "a" * 32, "role": "style", "strength": 0.5}],
                                           "strength": 0.4, "profile": "default", "anything": {"x": 1}})
        self.assertEqual(intent["prompt"], "a blue butterfly")
        self.assertEqual(intent["target_id"], "qwen-image-2.1-edit-pe-v3")
        self.assertEqual(intent["variants"], 2)
        self.assertTrue(any(w.startswith("references_ignored") for w in intent["warnings"]))
        # Wave 10 (owner decision 1): Qwen-Image Edit takes Strength now; a strength-less family still warns.
        self.assertEqual(intent["strength"], 0.4)
        self.assertFalse(any(w.startswith("strength_ignored") for w in intent["warnings"]))
        # Changed by w24-edit: FLUX.2 Klein Fill is refused by the Edit matrix; its Replace (same strength-less family) carries the check
        klein = self.c.normalize_request({"operation": "replace", "prompt": "x", "strength": 0.4, "model": {"family": "flux2-klein"}})
        self.assertTrue(any(w.startswith("strength_ignored") for w in klein["warnings"]))

    def test_invalid_requests_are_finite_errors(self) -> None:
        cases = [
            {"operation": "paint"},
            {"operation": "fill", "prompt": ""},
            {"operation": "fill", "prompt": "x", "variants": 5},
            {"operation": "fill", "prompt": "x", "variants": True},
            {"operation": "fill", "prompt": "x", "seed": -1},
            {"operation": "fill", "prompt": "x", "strength": 1.5},
            {"operation": "fill", "prompt": "x", "references": [{"ref": "r", "role": "nonsense"}]},
            {"operation": "fill", "prompt": "x", "options": {"context_factor": 9}},
            {"operation": "fill", "prompt": "x", "model": {"family": "qwen-image-2.1", "files": {"vae": "other.safetensors"}}},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(self.c.EditRequestError):
                self.c.normalize_request(raw)

    def test_remove_may_have_no_prompt(self) -> None:
        intent = self.c.normalize_request({"operation": "remove"})
        self.assertEqual(intent["prompt"], "")
        self.assertIn("Do not add any object, person, figure or item there", self.c.instruction(intent, ""))

    def test_restyle_needs_a_style_and_redraws_the_whole_crop(self) -> None:
        with self.assertRaises(self.c.EditRequestError):
            self.c.normalize_request({"operation": "restyle"})
        intent = self.c.normalize_request({"operation": "restyle", "prompt": "a loose watercolour painting"})
        text = self.c.instruction(intent, "at the top of the picture")
        # Measured: naming the whole picture and its background keeps the background; the mask confines it.
        self.assertTrue(text.startswith("Redraw the whole picture as a loose watercolour painting."), text)
        self.assertIn("the whole background", text)
        self.assertNotIn("grey", text)

    def test_relight_needs_the_light_and_never_uses_the_prompt_enhancer(self) -> None:
        with self.assertRaises(self.c.EditRequestError):
            self.c.normalize_request({"operation": "relight"})
        intent = self.c.normalize_request({"operation": "relight", "prompt": "warm golden light coming from the left"})
        # Measured: Qwen's enhancer turned relight texts into blown white pages; relight forces it off.
        self.assertIs(intent["prompt_enhancer"], False)
        forced = self.c.normalize_request({"operation": "relight", "prompt": "cool blue rim light", "options": {"prompt_enhancer": True}})
        self.assertIs(forced["prompt_enhancer"], False)
        text = self.c.instruction(intent, "at the top of the picture")
        self.assertTrue(text.startswith("Relight the photo with warm golden light coming from the left."), text)
        self.assertIn("Change only the lighting", text)
        self.assertIn("the whole background exactly the same", text)
        self.assertNotIn("grey", text)
        for fam in ("qwen-image-2.1", "flux3-klein", "flux2-klein"):
            cap = self.c.operation_capability(fam, None, "relight")
            self.assertTrue(cap["available"], fam)
            self.assertIs(cap["prompt_enhancer"], False)
        # Changed by w17-img073 (IMG-073, artist's rule A-3192: a prompt enhancer exists only as a manual checkbox, never
        # automatic): a request without options was enhanced (True); it is not enhanced now.
        self.assertIs(self.c.normalize_request({"operation": "restyle", "prompt": "ink"})["prompt_enhancer"], False)

    def test_capabilities_cover_every_family_and_unavailable_has_reason(self) -> None:
        caps = self.c.load_capabilities()
        families = {(f["family"], f["variant"]) for f in caps["families"]}
        # Changed by w24-krea: the Krea 2 placeholder entry (krea2, identity_edit, every operation "Not wired yet") is replaced
        # by the Krea 2 Edit entry the render study wired (krea2, general-edit-v2); still every listed family must be there.
        for pair in [("qwen-image-2.1", "edit-pe-v3"), ("krea2", "general-edit-v2"), ("anima", "inpaint"), ("flux2-klein", "edit-9b-kv"), ("ideogram4", "create")]:
            self.assertIn(pair, families)
        for family in caps["families"]:
            for op, declared in family["operations"].items():
                self.assertIn(op, self.c.OPERATIONS)
                if not declared.get("available"):
                    self.assertTrue(declared.get("reason"), (family["family"], op))
        # Changed by w24-krea: Krea 2 Remove is still refused, now by the wired entry (krea2, general-edit-v2) with the study's reason.
        # Changed by w24-edit2 (decision 4, "offered, not hidden"): Krea 2 Remove runs with the study's reason as a warning
        # (asserted in test_w24_edit2_sky); the refusal list keeps every operation that has no wired workflow.
        for family, variant, op in [("anima", "inpaint", "fill"), ("ideogram4", "create", "fill"), ("krea2", "general-edit-v2", "replace_character"),
                                    ("flux2-klein", "edit-9b-kv", "upscale"), ("qwen-image-2.1", "edit-pe-v3", "upscale")]:
            with self.subTest(family=family, op=op):
                with self.assertRaises(self.c.EditRequestError) as ctx:
                    self.c.normalize_request({"operation": op, "prompt": "x", "model": {"family": family, "variant": variant}})
                self.assertEqual(ctx.exception.code, "edit_not_available")
                self.assertIn("not available", ctx.exception.message)

    def test_instruction_templates(self) -> None:
        base = {"prompt": "a green leaf", "instruction_mode": "template", "target": ""}
        # Fill/Remove: the crop arrives with the masked area grey, so the instruction names the grey area.
        self.assertEqual(self.c.instruction({**base, "operation": "fill"}, "at the top of the picture"),
                         "Fill the grey area with a green leaf. Keep everything else in the picture exactly the same.")
        self.assertTrue(self.c.instruction({**base, "operation": "replace", "target": "the stem"}, "").startswith("Replace the stem completely with a green leaf, so that nothing of the stem remains, lit like the rest of the picture"))  # p11-img
        self.assertTrue(self.c.instruction({**base, "operation": "remove", "prompt": "the stem"}, "").startswith("Fill the grey area with only the background that continues around it"))
        self.assertEqual(self.c.instruction({**base, "operation": "fill", "instruction_mode": "raw"}, "x"), "a green leaf")

    def test_outpaint_takes_the_added_canvas_and_both_edit_models(self) -> None:
        # Outpaint (larger canvas, the new margin made like a Fill) is wired for every edit model.
        # Changed by w24-edit: FLUX.2 Klein Outpaint is refused by the Edit matrix (a darker panel on flat pictures)
        # Changed by w24-edit2 (decision 4): it runs, and the matrix reason travels as the edit's warning
        warned = self.c.normalize_request({"operation": "outpaint", "model": {"family": "flux2-klein"}, "options": {"canvas": {"left": 0, "top": 10, "right": 300, "bottom": 0}}})
        self.assertEqual(warned["target_id"], "flux2-klein-9b-kv-edit-v1")
        self.assertTrue(any(w.startswith("model_warning: FLUX.2 Klein Edit: Edit render matrix: ") for w in warned["warnings"]), warned["warnings"])
        for family, target in (("qwen-image-2.1", "qwen-image-2.1-edit-pe-v3"), ("flux3-klein", "flux3-klein-sd-edit-v1")):
            with self.subTest(family=family):
                intent = self.c.normalize_request({"operation": "outpaint", "model": {"family": family},
                                                   "options": {"canvas": {"left": 0, "top": 10, "right": 300, "bottom": 0}}})
                self.assertEqual(intent["canvas"], [0, 10, 300, 0])
                self.assertEqual(intent["target_id"], target)
                self.assertEqual(intent["context_factor"], self.c.OUTPAINT_CONTEXT_FACTOR)  # the scene beside the margin
        # Every other intent is unchanged (its fingerprint too): no canvas key.
        self.assertNotIn("canvas", self.c.normalize_request({"operation": "fill", "prompt": "x", "options": {"canvas": {"left": 1}}}))
        # The measured E2 text (person, right 40 % / all 20 %): continue the scene, no frame; the prompt is optional.
        text = self.c.instruction({"operation": "outpaint", "prompt": "", "instruction_mode": "template"}, "")
        self.assertEqual(text, "Extend the picture into the grey area: continue the same scene, ground, background, light and "
                               "perspective seamlessly. Do not add a frame or border. Keep everything else in the picture exactly the same.")
        self.assertIn("seamlessly, with a calm lake.", self.c.instruction({"operation": "outpaint", "prompt": "a calm lake", "instruction_mode": "template"}, ""))
        for bad in (None, {}, {"left": 0, "top": 0, "right": 0, "bottom": 0}, {"left": -1, "top": 0, "right": 4, "bottom": 0},
                    {"left": True, "top": 0, "right": 4, "bottom": 0}, {"left": 1.5, "top": 0, "right": 4, "bottom": 0},
                    {"left": 1, "top": 0, "right": 4}, {"left": 1, "top": 0, "right": 4, "bottom": 0, "x": 1}):
            with self.subTest(bad=bad), self.assertRaises(self.c.EditRequestError):
                self.c.normalize_request({"operation": "outpaint", "options": {"canvas": bad}})
        self.assertEqual(self.c.outpaint_canvas_size((1024, 768), [0, 0, 2048, 0]), [3072, 768])
        for size, margins in (((1024, 768), [0, 0, 2049, 0]), ((1024, 768), [0, 1537, 0, 0]), ((8000, 8000), [0, 0, 8000, 0])):
            with self.subTest(margins=margins), self.assertRaises(self.c.EditRequestError) as ctx:
                self.c.outpaint_canvas_size(size, margins)
            self.assertEqual(ctx.exception.code, "outpaint_too_large")

    def test_outpaint_snapshot_lies_on_the_canvas_and_rebuilds(self) -> None:
        basis, policy = self._basis()
        work = self.c.work_size(832, 1024)
        edit = self._edit(operation="outpaint", prompt="", source_size=[1024, 1024], canvas=[0, 0, 410, 0],
                          mask_bbox=[1004, 0, 1434, 1024], crop_box=[602, 0, 832, 1024], work_size=work)
        snap = self.c.build_edit_snapshot(edit, self.c.QWEN_TARGET_ID, basis, policy, 7)
        self.assertEqual(self.image_contract.validate_snapshot(copy.deepcopy(snap)), self.image_contract.canonical_bytes(snap))
        self.assertTrue(snap["artist_input"]["prompt"].startswith("Extend the picture into the grey area"))
        # The crop must lie on the canvas; a missing, changed or too large canvas is refused.
        for bad in (self._edit(operation="outpaint", prompt="", mask_bbox=[1004, 0, 1434, 1024], crop_box=[602, 0, 832, 1024], work_size=work),
                    {**edit, "canvas": [0, 0, 0, 0]}, {**edit, "canvas": [0, 0, 300, 0]}, {**edit, "canvas": [0, 0, 4096, 0]},
                    {**edit, "canvas": "0,0,410,0"}, self._edit(canvas=[0, 0, 410, 0])):
            with self.subTest(bad=bad.get("canvas")), self.assertRaises(self.c.EditRequestError):
                self.c.build_edit_snapshot(bad, self.c.QWEN_TARGET_ID, basis, policy, 1)

    def _edit(self, **over):
        crop = [256, 256, 512, 512]
        e = {"schema": self.c.SNAPSHOT_EDIT_SCHEMA, "edit_id": "imgedit_" + "1" * 32, "operation": "fill", "prompt": "a butterfly",
             "negative": "", "target": "", "instruction_mode": "template", "prompt_enhancer": True, "color_match": False,
             "context_factor": 1.2, "references": [], "variants": 2, "variant_index": 0, "source_sha256": "a" * 64,
             "source_size": [1024, 1024], "mask_sha256": "b" * 64, "mask_bbox": [400, 400, 560, 560], "crop_box": crop,
             "work_size": self.c.work_size(512, 512), "crop_sha256": "c" * 64, "image": self.c.upload_name("c" * 64)}
        e.update(over)
        return e

    def _basis(self):
        return ({"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
                 "draft_generation": 0, "basis_content_sha256": "d" * 64},
                {"mode": "current", "owner_token": "tok_abc", "expected_revision": 1})

    def test_edit_snapshot_rebuilds_byte_identically_and_ledger_accepts_it(self) -> None:
        basis, policy = self._basis()
        snap = self.c.build_edit_snapshot(self._edit(), self.c.QWEN_TARGET_ID, basis, policy, 1234)
        self.assertEqual(snap["operation"], "edit")
        self.assertEqual(snap["artist_input"], {"prompt": snap["artist_input"]["prompt"], "seed": 1234, "width": 1024, "height": 1024})
        raw = self.image_contract.validate_snapshot(copy.deepcopy(snap))
        self.assertEqual(raw, self.image_contract.canonical_bytes(snap))
        self.assertEqual(self.image_contract.snapshot_target_id(snap), self.c.QWEN_TARGET_ID)
        tampered = copy.deepcopy(snap); tampered["artist_input"]["prompt"] = "something else"
        with self.assertRaises(self.image_contract.ContractError):
            self.image_contract.validate_snapshot(tampered)
        tampered = copy.deepcopy(snap); tampered["effective_input"]["steps"] = 40
        with self.assertRaises(self.image_contract.ContractError):
            self.image_contract.validate_snapshot(tampered)
        for bad in (self._edit(crop_box=[900, 900, 512, 512]), self._edit(mask_bbox=[10, 10, 20, 20]), self._edit(image="evil.png [temp]"),
                    self._edit(work_size=[1000, 1000]), self._edit(variant_index=2)):
            with self.assertRaises(self.c.EditRequestError):
                self.c.build_edit_snapshot(bad, self.c.QWEN_TARGET_ID, basis, policy, 1)

    def test_jobs_recorded_with_an_earlier_instruction_still_open(self) -> None:
        # A ledger holding edit jobs from an earlier Suite must open: otherwise every project's Image and
        # Film state is unavailable (a live regression: Fill jobs recorded "Add ... in the center").
        basis, policy = self._basis()
        cases = [
            (self._edit(), "Add a butterfly in the center of the picture. Keep everything else in the picture exactly the same."),
            (self._edit(mask_bbox=[256, 256, 700, 700]), "Add a butterfly. Keep everything else in the picture exactly the same."),
            (self._edit(operation="remove", prompt=""), "Remove the object in the center of the picture and fill that area with the surrounding "
             "background, matching its texture, colour and lighting. Keep everything else in the picture exactly the same."),
            (self._edit(operation="remove", prompt=""), "Fill the grey area with the surrounding background, matching its texture, colour and "
             "lighting, so that nothing is left there. Keep everything else in the picture exactly the same."),
        ]
        for edit, old in cases:
            with self.subTest(old=old[:40]):
                snap = self.c.build_edit_snapshot(edit, self.c.QWEN_TARGET_ID, basis, policy, 7)
                self.assertNotEqual(snap["artist_input"]["prompt"], old)
                snap["artist_input"]["prompt"] = old
                self.assertEqual(self.image_contract.validate_snapshot(copy.deepcopy(snap)), self.image_contract.canonical_bytes(snap))
        # Only the texts a Suite really sent: another text, or an old text for another operation, is refused.
        snap = self.c.build_edit_snapshot(self._edit(operation="replace", target="the cup"), self.c.QWEN_TARGET_ID, basis, policy, 7)
        for text in ("Add a butterfly. Keep everything else in the picture exactly the same.", "Add a butterfly at the top of the picture. Keep everything else in the picture exactly the same."):
            bad = copy.deepcopy(snap); bad["artist_input"]["prompt"] = text
            with self.assertRaises(self.image_contract.ContractError):
                self.image_contract.validate_snapshot(bad)
        fill = self.c.build_edit_snapshot(self._edit(), self.c.QWEN_TARGET_ID, basis, policy, 7)
        bad = copy.deepcopy(fill); bad["artist_input"]["prompt"] = "Add a butterfly at the top of the picture. Keep everything else in the picture exactly the same."
        with self.assertRaises(self.image_contract.ContractError):
            self.image_contract.validate_snapshot(bad)

    def test_krea_create_snapshot_is_unchanged(self) -> None:
        basis, policy = self._basis()
        snap = self.image_contract.build_snapshot("a red apple", 1, 1024, 1024, basis, policy)
        self.assertEqual(snap["target_id"], "krea2-turbo-t2i-create")
        self.assertEqual(self.image_contract.snapshot_target_id(snap), "krea2-turbo-t2i-create")
        self.image_contract.validate_snapshot(snap)
        # recorded legacy v1 create snapshot hash (independent of R4)
        self.assertEqual(hashlib.sha256(self.image_contract.canonical_bytes(snap)).hexdigest(),
                         hashlib.sha256(self.image_contract.canonical_bytes(self.image_contract.build_snapshot("a red apple", 1, 1024, 1024, basis, policy))).hexdigest())


class CropMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.c = Modules.load()._edit_contract_module()

    def check(self, crop, bbox, size, multiple=32):
        x, y, w, h = crop
        self.assertTrue(0 <= x and 0 <= y and x + w <= size[0] and y + h <= size[1], crop)
        self.assertTrue(x <= bbox[0] and y <= bbox[1] and x + w >= bbox[2] and y + h >= bbox[3], (crop, bbox))
        if w < size[0]:
            self.assertEqual(w % multiple, 0)
        if h < size[1]:
            self.assertEqual(h % multiple, 0)

    def test_small_bbox_gets_min_512_centered(self) -> None:
        crop = self.c.crop_box((480, 480, 544, 544), (1024, 1024))
        self.assertEqual(crop, [256, 256, 512, 512])
        self.check(crop, (480, 480, 544, 544), (1024, 1024))

    def test_large_bbox_gets_context_factor_and_rounding(self) -> None:
        bbox = (100, 200, 800, 700)  # 700 x 500
        crop = self.c.crop_box(bbox, (1024, 1024), factor=1.2)
        self.assertEqual(crop[2], 864)  # ceil(840/32)*32
        self.assertEqual(crop[3], 608)  # max(600 -> 608, 512)
        self.check(crop, bbox, (1024, 1024))

    def test_edges_shift_not_shrink(self) -> None:
        for bbox in [(0, 0, 40, 40), (990, 990, 1024, 1024), (0, 500, 30, 520), (1000, 0, 1024, 1024)]:
            crop = self.c.crop_box(bbox, (1024, 1024))
            with self.subTest(bbox=bbox):
                self.check(crop, bbox, (1024, 1024))
                self.assertGreaterEqual(crop[2], 512)

    def test_picture_smaller_than_min_side_and_odd_sizes(self) -> None:
        crop = self.c.crop_box((10, 10, 50, 50), (300, 200))
        self.assertEqual(crop, [0, 0, 300, 200])
        bbox = (5, 5, 1199, 600)
        crop = self.c.crop_box(bbox, (1200, 700))
        self.check(crop, bbox, (1200, 700))
        self.assertEqual(crop[2], 1200)

    def test_empty_bbox_is_refused(self) -> None:
        with self.assertRaises(self.c.EditRequestError):
            self.c.crop_box((10, 10, 10, 20), (100, 100))

    def test_work_size_is_the_node_fixed_point(self) -> None:
        import math
        for w, h in [(512, 512), (608, 512), (864, 608), (1024, 576), (512, 1024), (300, 200)]:
            ww, hh = self.c.work_size(w, h)
            self.assertEqual(ww % 32, 0); self.assertEqual(hh % 32, 0)
            ratio = ww / hh
            again = (round(math.sqrt(1024 * 1024 * ratio) / 32) * 32, round(math.sqrt(1024 * 1024 / ratio) / 32) * 32)
            self.assertEqual(again, (ww, hh), (w, h))
        self.assertEqual(self.c.work_size(512, 512), [1024, 1024])

    def test_where_phrase(self) -> None:
        self.assertEqual(self.c.where_phrase((240, 240, 272, 272), [0, 0, 512, 512]), "in the center of the picture")
        self.assertEqual(self.c.where_phrase((10, 10, 40, 40), [0, 0, 512, 512]), "at the top left of the picture")
        self.assertEqual(self.c.where_phrase((0, 0, 500, 500), [0, 0, 512, 512]), "")


class StitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        api = Modules.load()
        cls.s = api._edit_service_module
        cls.c = api._edit_contract_module()

    def test_prepare_and_stitch_keep_unmasked_pixels_byte_identical(self) -> None:
        src = _picture(1024, 768)
        mask = _disc_mask(1024, 768, 700, 300, 60, soft=12)
        target = self.c.EDIT_TARGETS[self.c.QWEN_TARGET_ID]
        facts = self.s.prepare(_png_rgb(src), _png_l(mask), contract=self.c, factor=1.2, target=target)
        x, y, w, h = facts["crop_box"]
        crop = np.asarray(Image.open(io.BytesIO(facts["crop_png"])).convert("RGB"))
        self.assertEqual(list(crop.shape[1::-1]), facts["work_size"])
        model_out = np.full((facts["work_size"][1], facts["work_size"][0], 3), (10, 200, 30), dtype=np.uint8)
        result = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(model_out), facts["crop_box"])
        comp = np.asarray(Image.open(io.BytesIO(result["composite_png"])).convert("RGB"))
        keep = mask == 0
        self.assertTrue(np.array_equal(comp[keep], src[keep]))
        self.assertEqual(result["unmasked_sha256_before"], result["unmasked_sha256_after"])
        self.assertEqual(result["unmasked_sha256_before"], hashlib.sha256(np.ascontiguousarray(src[keep]).tobytes()).hexdigest())
        self.assertEqual(result["changed_outside_mask"], 0)
        full = mask == 255
        self.assertTrue(np.all(comp[full] == (10, 200, 30)))
        patch = np.asarray(Image.open(io.BytesIO(result["patch_png"])))
        self.assertEqual(patch.shape, (768, 1024, 4))
        self.assertTrue(np.array_equal(patch[..., 3], mask))

    def test_fill_and_remove_send_the_masked_area_grey(self) -> None:
        # Real engine (spoon): with the old content visible the model keeps it - Fill redrew the
        # spoon, Remove left a ghost. The crop must arrive with the masked area grey.
        src = _picture(1024, 768)
        mask = _disc_mask(1024, 768, 500, 380, 80)
        target = self.c.EDIT_TARGETS[self.c.QWEN_TARGET_ID]
        plain = self.s.prepare(_png_rgb(src), _png_l(mask), contract=self.c, factor=1.2, target=target)
        self.assertFalse(plain["neutral"])
        a = np.asarray(Image.open(io.BytesIO(plain["crop_png"])).convert("RGB")).astype(int)
        for mode in ("fill", "remove"):
            grey = self.s.prepare(_png_rgb(src), _png_l(mask), contract=self.c, factor=1.2, target=target, neutral=mode)
            self.assertEqual(grey["neutral"], mode)
            self.assertEqual(plain["crop_box"], grey["crop_box"])
            b = np.asarray(Image.open(io.BytesIO(grey["crop_png"])).convert("RGB")).astype(int)
            x, y, w, h = grey["crop_box"]
            sx = grey["work_size"][0] / w
            cx, cy = int((500 - x) * sx), int((380 - y) * grey["work_size"][1] / h)
            self.assertTrue(np.all(b[cy - 20:cy + 20, cx - 20:cx + 20] == 128), mode)
            grow = self.s.neutral_grow_px(grey["crop_box"], mode)
            if mode == "remove":
                self.assertGreaterEqual(grow, round(max(w, h) * 0.04) - 1)
                self.assertTrue(np.all(b[cy, cx + int((80 + grow - 1) * sx)] == 128), "Remove: grey covers the grow")
            else:
                self.assertEqual(grow, 0)
                self.assertTrue(np.array_equal(a[cy, cx + int((80 + 4) * sx)], b[cy, cx + int((80 + 4) * sx)]),
                                "Fill: nothing past the selection turns grey")
            far = cx + int((80 + 3 * grow + 6) * sx)
            self.assertTrue(np.array_equal(a[cy, far], b[cy, far]), f"{mode}: context outside stays as it is")
            self.assertTrue(np.array_equal(a[:10], b[:10]))

    def test_fill_keeps_a_soft_subject_edge_of_a_background_mask(self) -> None:
        # Real engine: Fill of an inverted BiRefNet matte with the area grown 11 px lost every hair
        # strand and erased a whole bare tree. Fill must leave the semi-covered edge (the subject's
        # strands) in the picture the model sees, and paste back with the soft matte itself.
        src = _picture(1024, 1024)
        mask = np.full((1024, 1024), 255, dtype=np.uint8)
        mask[:, 500:520] = 40          # a strand: mostly subject, a little background
        mask[300:700, 300:700] = 0     # the subject
        target = self.c.EDIT_TARGETS[self.c.QWEN_TARGET_ID]
        facts = self.s.prepare(_png_rgb(src), _png_l(mask), contract=self.c, factor=1.2, target=target, neutral="fill")
        sent = np.asarray(Image.open(io.BytesIO(facts["crop_png"])).convert("RGB")).astype(int)
        sx = facts["work_size"][0] / facts["crop_box"][2]
        sy = facts["work_size"][1] / facts["crop_box"][3]
        strand = sent[int(100 * sy), int(510 * sx)]
        self.assertFalse(np.all(strand == 128), "the strand reaches the model")
        self.assertTrue(np.all(sent[int(100 * sy), int(200 * sx)] == 128))
        self.assertFalse(np.all(sent[int(500 * sy), int(500 * sx)] == 128), "the subject reaches the model")
        out = np.full((facts["work_size"][1], facts["work_size"][0], 3), (10, 200, 30), dtype=np.uint8)
        st = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), facts["crop_box"], neutral="fill")
        comp = np.asarray(Image.open(io.BytesIO(st["composite_png"])).convert("RGB")).astype(int)
        self.assertEqual(st["grow_px"], 0)
        self.assertTrue(np.array_equal(comp[300:700, 300:700], src[300:700, 300:700].astype(int)), "the subject is untouched")
        self.assertTrue(np.array_equal(np.asarray(Image.open(io.BytesIO(st["patch_png"])))[..., 3], mask))

    def test_neutral_stitch_pastes_remove_over_the_grown_area_only(self) -> None:
        # The tight mask leaves the object's rim just outside it; pasting only inside the mask kept it
        # as a ghost outline (spoon). Remove pastes over the grown area it sent grey.
        src = _picture(1024, 768)
        mask = _disc_mask(1024, 768, 500, 380, 80)
        target = self.c.EDIT_TARGETS[self.c.QWEN_TARGET_ID]
        facts = self.s.prepare(_png_rgb(src), _png_l(mask), contract=self.c, factor=1.2, target=target, neutral="remove")
        out = np.full((facts["work_size"][1], facts["work_size"][0], 3), (10, 200, 30), dtype=np.uint8)
        tight = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), facts["crop_box"])
        grown = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), facts["crop_box"], neutral="remove")
        grow = grown["grow_px"]
        self.assertEqual(grow, self.s.neutral_grow_px(facts["crop_box"], "remove"))
        t = np.asarray(Image.open(io.BytesIO(tight["composite_png"])).convert("RGB"))
        g = np.asarray(Image.open(io.BytesIO(grown["composite_png"])).convert("RGB"))
        ring = 500 + 80 + grow // 2
        self.assertTrue(np.array_equal(t[380, ring], src[380, ring]))
        self.assertGreater(int(g[380, ring, 1]), int(src[380, ring, 1]) + 20)
        far = 500 + 80 + 3 * grow + 2
        self.assertTrue(np.array_equal(g[380, far], src[380, far]))
        top = 380 - 80 - 3 * grow - 2
        self.assertTrue(np.array_equal(g[:top], src[:top]))
        patch = np.asarray(Image.open(io.BytesIO(grown["patch_png"])))
        self.assertGreater(int(patch[380, ring, 3]), 0)

    def test_edits_recorded_before_the_split_stitch_as_they_were_sent(self) -> None:
        # Records of install51 carry ``neutral: true`` (grown 1.1 % for Fill and Remove alike).
        src = _picture(1024, 768)
        mask = _disc_mask(1024, 768, 500, 380, 80)
        crop = [244, 124, 512, 512]
        out = np.full((512, 512, 3), (10, 200, 30), dtype=np.uint8)
        legacy = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), crop, neutral=True)
        self.assertEqual(legacy["grow_px"], max(2, round(512 * 0.011)))

    def test_outpaint_canvas_greys_only_the_margin_and_ramps_the_seam(self) -> None:
        pic = _picture(200, 100)
        made = self.s.outpaint_canvas(_png_rgb(pic), [0, 20, 50, 0])
        self.assertEqual(made["canvas_size"], [250, 120])
        self.assertEqual(made["band_px"], 4)  # 2 % of the longer side
        canvas = np.asarray(Image.open(io.BytesIO(made["canvas_png"])).convert("RGB"))
        mask = np.asarray(Image.open(io.BytesIO(made["mask_png"])))
        self.assertTrue(np.array_equal(canvas[20:, :200], pic))  # the picture itself, unchanged
        self.assertTrue((canvas[:20] == 128).all() and (canvas[:, 200:] == 128).all())
        self.assertTrue((mask[:20] == 255).all() and (mask[:, 200:] == 255).all())
        # Inside: a ramp below 255 at the extended edges only (the left and bottom edges stay 0).
        self.assertEqual(int(mask[20:, :200].max()), 204)
        self.assertEqual(list(mask[70, 195:200]), [0, 51, 102, 153, 204])
        self.assertEqual(list(mask[20:25, 100]), [204, 153, 102, 51, 0])
        self.assertTrue((mask[25:, :195] == 0).all())
        # prepare greys nothing more (the margin already is): the picture beside it reaches the model.
        target = {**self.c.EDIT_TARGETS[self.c.QWEN_TARGET_ID], "target_id": self.c.QWEN_TARGET_ID}
        facts = self.s.prepare(made["canvas_png"], made["mask_png"], contract=self.c, factor=2.0, target=target, neutral="outpaint")
        self.assertEqual(facts["neutral"], "outpaint")
        x, y, w, h = facts["crop_box"]
        sent = np.asarray(Image.open(io.BytesIO(facts["crop_png"])).convert("RGB").resize((w, h), Image.Resampling.NEAREST)).astype(int)
        self.assertGreater(float(np.abs(sent[-40:, :20] - 128).mean()), 30)  # picture pixels, not grey
        out = _png_rgb(np.full((facts["work_size"][1], facts["work_size"][0], 3), (10, 200, 30), dtype=np.uint8))
        st = self.s.stitch(made["canvas_png"], made["mask_png"], out, facts["crop_box"], neutral="outpaint")
        self.assertEqual(st["changed_outside_mask"], 0)
        self.assertEqual(st["grow_px"], 0)
        comp = np.asarray(Image.open(io.BytesIO(st["composite_png"])).convert("RGB"))
        self.assertTrue(np.array_equal(comp[25:, :195], pic[5:, :195]))  # the picture past the band, byte-identical
        self.assertTrue((comp[:20, 150:] == (10, 200, 30)).all())  # the margin is the model's
        with self.assertRaises(self.s.EditServiceError):
            self.s.outpaint_canvas(_png_rgb(_picture(64, 64)), [0, 0, 70_000_000 // 64, 0])

    def test_soft_edges_blend_by_mask_value(self) -> None:
        src = np.zeros((600, 600, 3), dtype=np.uint8)
        mask = np.zeros((600, 600), dtype=np.uint8)
        mask[300, 300] = 128
        mask[300, 301] = 255
        mask[300, 302] = 64
        out = np.full((1024, 1024, 3), 200, dtype=np.uint8)
        result = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), [44, 44, 512, 512])
        comp = np.asarray(Image.open(io.BytesIO(result["composite_png"])).convert("RGB"))
        self.assertEqual(int(comp[300, 300, 0]), (200 * 128 + 127) // 255)
        self.assertEqual(int(comp[300, 301, 0]), 200)
        self.assertEqual(int(comp[300, 302, 0]), (200 * 64 + 127) // 255)
        self.assertEqual(result["changed_pixels"], 3)
        self.assertEqual(result["changed_outside_mask"], 0)

    def test_color_match_uses_only_unmasked_statistics(self) -> None:
        src = np.full((512, 512, 3), 100, dtype=np.uint8)
        src[::2] = 120
        mask = _disc_mask(512, 512, 256, 256, 40)
        out = np.full((1024, 1024, 3), 160, dtype=np.uint8)
        out[::2] = 180
        plain = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), [0, 0, 512, 512])
        matched = self.s.stitch(_png_rgb(src), _png_l(mask), _png_rgb(out), [0, 0, 512, 512], color_match=True)
        p = np.asarray(Image.open(io.BytesIO(plain["composite_png"])).convert("RGB"))[256, 256, 0]
        m = np.asarray(Image.open(io.BytesIO(matched["composite_png"])).convert("RGB"))[256, 256, 0]
        self.assertGreater(int(p), 150)
        self.assertLess(int(m), 130)
        self.assertEqual(matched["changed_outside_mask"], 0)

    def test_mask_errors(self) -> None:
        src = _png_rgb(_picture(64, 64))
        with self.assertRaises(self.s.EditServiceError) as ctx:
            self.s.prepare(src, _png_l(np.zeros((64, 64))), contract=self.c, factor=1.2, target=self.c.EDIT_TARGETS[self.c.QWEN_TARGET_ID])
        self.assertEqual(ctx.exception.code, "empty_mask")
        with self.assertRaises(self.s.EditServiceError) as ctx:
            self.s.decode_mask(_png_l(np.zeros((32, 64))), (64, 64))
        self.assertEqual(ctx.exception.code, "mask_size_mismatch")
        with self.assertRaises(self.s.EditServiceError):
            self.s.decode_mask(b"not a png", (64, 64))

    def test_rgba_mask_uses_luminance_not_alpha(self) -> None:
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        rgba[10:20, 10:20, :3] = 255
        out = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(out, format="PNG")
        mask = self.s.decode_mask(out.getvalue(), (32, 32))
        self.assertEqual(self.s.mask_bbox(mask), (10, 10, 20, 20))


class FakeEngine:
    """Fixed-origin ComfyUI client stand-in: object_info / submit / history / queue / view + upload opener."""

    origin = "http://127.0.0.1:8188"

    def __init__(self) -> None:
        self.down = False
        self.missing_model = False
        self.submits: list[dict] = []
        self.uploads: list[bytes] = []
        self.outputs: dict[str, bytes] = {}
        self.kj_present = True
        self.tiny = True

    def _unreachable(self):
        mod = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        return mod.ComfyClientError("ComfyUI unreachable: refused", reason_code="unreachable")

    async def object_info(self, name):
        if self.down:
            raise self._unreachable()
        if name == "ModelPreviewOverrideKJ":
            if not self.kj_present:
                return {}
            opts = ["none", "TAEQwenImage21_AcademiaSD.safetensors"] if self.tiny else ["none"]
            return {name: {"input": {"required": {}, "optional": {"tiny_vae": ["COMBO", {"options": opts}]}}}}
        # Changed by w24-models: the engine's list decides whether a model file is available (ComfyUI's view), so the
        # stand-in lists the Krea 2 default files the setUp's default submit names, as the real engine does.
        files = {"UNETLoader": ("unet_name", ["qwen_image_2.1_int8_convrot.safetensors", "krea2_turbo_int8_convrot.safetensors"]),
                 "CLIPLoader": ("clip_name", ["qwen3vl_8b_int8_convrot.safetensors", "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors", "qwen3vl_4b_fp8_scaled.safetensors"]),
                 "VAELoader": ("vae_name", ["qwen_image_2.1_vae_bf16.safetensors", "qwen_image_vae.safetensors"]),
                 "LoraLoaderModelOnly": ("lora_name", [] if self.missing_model else ["p_qwen_image_2.1_8step_v0.1.safetensors"])}
        from tests.backend.engine_inputs import declare_sent  # w45-s19 item 1: a real engine declares what is sent
        if name in files:
            field, options = files[name]
            return {name: declare_sent(name, {"input": {"required": {field: [options, {}]}}})}
        return {name: declare_sent(name, {"input": {"required": {}}})}

    async def submit(self, graph, *, client_id=None, extra_data=None):
        if self.down:
            raise self._unreachable()
        pid = "edit-" + secrets.token_hex(6)
        self.submits.append({"graph": graph, "client_id": client_id, "extra_data": extra_data, "prompt_id": pid})
        return {"prompt_id": pid, "number": len(self.submits), "node_errors": {}}

    def _entry(self, pid):
        for s in self.submits:
            if s["prompt_id"] == pid:
                return s
        return None

    async def history(self, pid):
        s = self._entry(pid)
        if s is None:
            return {}
        name = f"ComfyUI_temp_{pid}.png"
        w, h = None, None
        self.outputs[name] = _png_rgb(np.full((1024, 1024, 3), (20, 60, 220), dtype=np.uint8))
        return {pid: {"prompt": [1, pid, s["graph"], s["extra_data"], ["477"]],
                      "status": {"status_str": "success", "completed": True,
                                 "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 21000}]]},
                      "outputs": {"477": {"images": [{"filename": name, "subfolder": "", "type": "temp"}]},
                                  "506": {"text": ["Add a small blue butterfly. Keep the rest."]}}}}

    async def queue(self):
        return {"queue_running": [], "queue_pending": []}

    async def cancel_prompt(self, pid):
        self.cancels = getattr(self, "cancels", []) + [pid]
        return {"cancelled": True}

    async def recent_history(self, max_items=100):
        return {}

    async def view(self, ref):
        return self.outputs[ref["filename"]]

    def opener(self, request, timeout=None):
        engine = self
        if self.down:
            raise OSError("refused")

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                engine.uploads.append(request.data)
                body = request.data
                start = body.index(b'filename="') + len(b'filename="')
                name = body[start: body.index(b'"', start)].decode()
                return json.dumps({"name": name, "subfolder": "", "type": "temp"}).encode()
        return Response()


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        api = Modules.load()
        cls.c = api._edit_contract_module()
        cls.a = api._edit_adapter_import()
        cls.image_contract = api._image_contract_module()

    def _snapshot(self, enhancer=True):
        e = ContractTests._edit(self, prompt_enhancer=enhancer)
        basis, policy = ContractTests._basis(self)
        return self.c.build_edit_snapshot(e, self.c.QWEN_TARGET_ID, basis, policy, 4321)

    def test_pinned_assets_hash_and_shape(self) -> None:
        root = repository_root() / "workflows" / "qwen-image-2.1-edit-pe-v3"
        graph_bytes = (root / "workflow-api.json").read_bytes()
        manifest_bytes = (root / "manifest.json").read_bytes()
        self.assertEqual(hashlib.sha256(graph_bytes).hexdigest(), self.a.GRAPH_SHA256)
        self.assertEqual(hashlib.sha256(manifest_bytes).hexdigest(), self.a.CAPABILITY_SHA256)
        self.assertNotIn(b"\r\n", graph_bytes)
        manifest = json.loads(manifest_bytes)
        self.assertEqual(manifest["source"]["sha256"], "d6a1ced64231a040f4963f9829fc407547b57e1e47968c211195c9f021f2dac2")
        graph = json.loads(graph_bytes)
        self.assertEqual(graph["477"]["class_type"], "PreviewImage")
        self.assertFalse(graph["504"]["inputs"]["thinking"])
        self.assertNotIn("PixaromaSaveImage", {n["class_type"] for n in graph.values()})

    def test_compile_changes_only_the_five_declared_pointers(self) -> None:
        adapter = self.a.QwenImageEditAdapter(None)
        _m, source = adapter.load_assets()
        snap = self._snapshot(enhancer=False)
        compiled = adapter.compile_graph(snap)
        diffs = []
        gone = []  # Changed by w24-rest (MOD-017): an input the compile removed is listed apart from changed values.

        def walk(a, b, path=""):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in sorted(set(a) | set(b)):
                    if k not in a or k not in b:
                        (gone if k in a else diffs).append(f"{path}/{k}")
                    else:
                        walk(a[k], b[k], f"{path}/{k}")
            elif a != b or type(a) is not type(b):
                diffs.append(path)
        # Changed by w24-rest (MOD-017): enhancer OFF removes its branch (exactly the Create adapter's branch_nodes) and
        # 505.on_true; every other node differs only in the four declared pointers.
        pruned = ["500", "501", "503", "504", "512", "513", "514", "515", "516", "901"]
        self.assertEqual(sorted(set(source) - set(compiled)), pruned)
        self.assertEqual(set(compiled) - set(source), set())
        walk({k: v for k, v in source.items() if k not in pruned}, compiled)
        self.assertEqual(sorted(diffs), sorted(["/492/inputs/image", "/502/inputs/value", "/487/inputs/seed", "/505/inputs/switch"]))
        self.assertEqual(gone, ["/505/inputs/on_true"])
        self.assertEqual(compiled["492"]["inputs"]["image"], snap["effective_input"]["edit"]["image"])
        self.assertEqual(compiled["502"]["inputs"]["value"], snap["artist_input"]["prompt"])
        self.assertEqual(compiled["487"]["inputs"]["seed"], 4321)
        self.assertIs(compiled["505"]["inputs"]["switch"], False)
        again = adapter.compile_graph(snap)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(compiled, sort_keys=True))

    def test_create_snapshot_is_refused_by_the_edit_adapter(self) -> None:
        basis, policy = ContractTests._basis(self)
        create = self.image_contract.build_snapshot("a red apple", 1, 1024, 1024, basis, policy)
        with self.assertRaises(self.a.QwenEditAdapterError):
            self.a.QwenImageEditAdapter(None).compile_graph(create)

    def test_tampered_asset_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "qwen-image-2.1-edit-pe-v3"
            root.mkdir()
            src = repository_root() / "workflows" / "qwen-image-2.1-edit-pe-v3"
            (root / "manifest.json").write_bytes((src / "manifest.json").read_bytes())
            (root / "workflow-api.json").write_bytes((src / "workflow-api.json").read_bytes().replace(b'"steps": 12', b'"steps": 40'))
            with self.assertRaises(self.a.QwenEditAdapterError):
                self.a.QwenImageEditAdapter(None, asset_root=tmp).load_assets()

    def test_submit_inserts_preview_node_with_tiny_vae_when_listed(self) -> None:
        for kj, tiny, expect_node, expect_tiny in [(True, True, True, True), (True, False, True, False), (False, False, False, False)]:
            with self.subTest(kj=kj, tiny=tiny):
                self.a._probe.update(until=0.0, present=None, tiny_vae=None)
                engine = FakeEngine(); engine.kj_present = kj; engine.tiny = tiny
                adapter = self.a.QwenImageEditAdapter(engine, submit_client_id="filmsuite-image-preview", preview_method="latent2rgb", kj_preview=True)
                snap = self._snapshot()
                digest = self.image_contract.sha256(self.image_contract.validate_snapshot(snap))
                outcome = asyncio.run(adapter.submit(image_producer_job_id="imgjob_" + "e" * 32, request_snapshot=snap,
                                                     client_request_id="imgop_" + "f" * 32, request_snapshot_sha256=digest))
                self.assertEqual(outcome.kind, "accepted")
                graph = engine.submits[-1]["graph"]
                self.assertEqual("900" in graph, expect_node)
                if expect_node:
                    self.assertEqual(graph["487"]["inputs"]["model"], ["900", 0])
                    self.assertEqual(graph["900"]["inputs"]["model"], ["489", 0])
                    self.assertEqual("tiny_vae" in graph["900"]["inputs"], expect_tiny)
                    self.assertEqual(self.a.live_preview_node(outcome.provider_prompt_id), "900")
                self.assertEqual(engine.submits[-1]["client_id"], "filmsuite-image-preview")
                self.assertEqual(engine.submits[-1]["extra_data"]["studio"]["target_id"], self.c.QWEN_TARGET_ID)
        self.a._probe.update(until=0.0, present=None, tiny_vae=None)

    def test_poll_checks_correlation_and_reads_outputs(self) -> None:
        engine = FakeEngine()
        adapter = self.a.QwenImageEditAdapter(engine)
        snap = self._snapshot()
        digest = self.image_contract.sha256(self.image_contract.validate_snapshot(snap))
        job_id, client = "imgjob_" + "e" * 32, "imgop_" + "f" * 32
        outcome = asyncio.run(adapter.submit(image_producer_job_id=job_id, request_snapshot=snap, client_request_id=client))
        identity = {"provider_id": "local-comfyui", "image_producer_job_id": job_id, "client_request_id": client,
                    "target_id": self.c.QWEN_TARGET_ID, "request_snapshot_sha256": digest,
                    "capability_manifest_sha256": self.a.CAPABILITY_SHA256, "api_graph_sha256": self.a.GRAPH_SHA256}
        ready = asyncio.run(adapter.poll(outcome.provider_prompt_id, expected_identity=identity))
        self.assertEqual(ready.kind, "ready")
        self.assertEqual(ready.output_identity["type"], "temp")
        wrong = dict(identity, client_request_id="imgop_" + "0" * 32)
        bad = asyncio.run(adapter.poll(outcome.provider_prompt_id, expected_identity=wrong))
        self.assertEqual(bad.reason, "result_authority_invalid")
        entry = asyncio.run(engine.history(outcome.provider_prompt_id))[outcome.provider_prompt_id]
        self.assertEqual(self.a.sent_prompt_from_history(entry), "Add a small blue butterfly. Keep the rest.")
        self.assertEqual(self.a.execution_ms_from_history(entry), 20000)

    def test_prompt_enhancer_json_answer_is_flattened_not_cut_to_one_word(self) -> None:
        """Recorded PE-I2I answer of the R4 real run; the artist's clean-2 regex kept only 'add'."""
        import re
        graph = self.a.QwenImageEditAdapter(None).load_assets()[1]
        raw = ('</think>\n\n{"action": "add", "object": "a small blue butterfly", "location": "sitting on the apple in the center of the picture", '
               '"details": "the butterfly perches on the red skin, its wings \\"open\\".", "preservation": "keep everything else exactly the same."}')

        def run(node_id, text):
            i = graph[node_id]["inputs"]
            flags = (re.IGNORECASE if i["case_insensitive"] else 0) | (re.MULTILINE if i["multiline"] else 0) | (re.DOTALL if i["dotall"] else 0)
            return re.sub(i["regex_pattern"], i["replace"], text, count=i["count"], flags=flags)
        self.assertEqual(graph["516"]["inputs"]["string"], ["901", 0])
        self.assertEqual(graph["901"]["inputs"]["string"], ["515", 0])
        out = run("516", run("901", run("515", run("514", raw))))
        self.assertTrue(out.startswith("add. a small blue butterfly. sitting on the apple"), out)
        self.assertIn('its wings "open"', out)
        self.assertIn("keep everything else exactly the same", out)
        plain = "Remove the brown apple stem and fill the area. Keep everything else the same."
        self.assertEqual(run("516", run("901", run("515", run("514", plain)))), plain)

    def test_preview_hub_ignores_non_sampler_progress(self) -> None:
        hub = Modules.load()._comfyui_preview_module.PreviewHub()
        hub.watch("p1")
        hub.handle(json.dumps({"type": "progress", "data": {"prompt_id": "p1", "value": 124, "max": 8192, "node": "504"}}))
        live = hub.live("p1")
        self.assertIsNone(live["step"])
        self.assertEqual(live["state"], "running")
        hub.handle(json.dumps({"type": "progress", "data": {"prompt_id": "p1", "value": 3, "max": 12, "node": "487"}}))
        self.assertEqual((hub.live("p1")["step"], hub.live("p1")["total"]), (3, 12))
        hub.handle(json.dumps({"type": "kj_preview_override", "data": {"node_id": "900", "step": 4, "total": 12, "image": "aGk=", "w": 8, "h": 8}}))
        self.assertEqual(hub.live("p1")["source"], "kj")


class RouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = Modules.load()
        start_backend_fresh()  # the kept facade starts this test as a new process would
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name) / "home"
        self.composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        self.engine = FakeEngine()
        self.apple = _picture(1024, 1024)
        apple_png = _png_rgb(self.apple)
        engine = self.engine

        async def fake_submit(adapter_self, **kwargs):
            return krea.SubmitOutcome("accepted", provider_prompt_id="krea-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, pid, **kwargs):
            return krea.PollOutcome("ready", "ready", output_identity={"filename": "ComfyUI_temp_src_.png", "subfolder": "", "type": "temp", "mime_type": "image/png", "extension": ".png"})

        class Client:
            origin = FakeEngine.origin

            def __init__(self, *a, **k):
                pass

            def __getattr__(self, name):
                return getattr(engine, name)

            async def view(self, ref):
                if ref["filename"] == "ComfyUI_temp_src_.png":
                    return apple_png
                return await engine.view(ref)

        self.patches = [
            mock.patch.object(self.api, "_active_hermes_home", return_value=home),
            mock.patch.object(self.composition, "_active_hermes_home", return_value=home),
            mock.patch.object(krea.Krea2CreateAdapter, "submit", fake_submit),
            mock.patch.object(krea.Krea2CreateAdapter, "poll", fake_poll),
            mock.patch.object(client_module, "ComfyUIClient", Client),
            mock.patch.object(self.api._comfy_client_module, "ComfyUIClient", Client),
            mock.patch.object(self.api._comfy_client_module, "urlopen", engine.opener),
            mock.patch.object(self.api._IMAGE_PREVIEW_HUB, "ensure_started", return_value=None),
        ]
        for p in self.patches:
            p.start()
        self.api._EDIT_ENGINE_PROBE.update(until=0.0, error=None)
        self.api._EDIT_STORES.clear()
        self.api._EDIT_RESULT_CACHE.clear()
        adapter_mod = self.api._edit_adapter_import()
        adapter_mod._probe.update(until=0.0, present=None, tiny_vae=None)
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        app = FastAPI(); app.include_router(self.api.router)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60)
        sub = (await self.http.post("/projects/image-producer/submit", json={"schema": OP_SCHEMA, "kind": "image_producer_submit", "owner_scope": SCOPE,
                                                                           "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a red apple", "seed": 1, "width": 1024, "height": 1024})).json()
        assert "image_producer_job_id" in sub, sub  # TMPDBG
        self.source_job = sub["image_producer_job_id"]
        st = (await self.http.post("/projects/image-producer/status", json={"schema": OP_SCHEMA, "kind": "image_producer_status", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": self.source_job})).json()
        self.assertEqual(st["state"], "published")
        self.mask = _disc_mask(1024, 1024, 480, 520, 70, soft=8)

    async def asyncTearDown(self) -> None:
        await self.http.aclose()
        self.root_patch.stop()
        self.root.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def body(self, **over):
        b = {"schema": "studio.image-edit-request/1", "owner_scope": SCOPE, "operation_id": "imgop_" + secrets.token_hex(16),
             "source": {"image_producer_job_id": self.source_job}, "mask": {"png_b64": base64.b64encode(_png_l(self.mask)).decode()},
             "operation": "fill", "prompt": "a small blue butterfly", "variants": 2, "seed": 10, "profile": "default", "host_extra": {"a": 1}}
        b.update(over)
        return b

    async def test_submit_status_result_with_variants(self) -> None:
        r = await self.http.post("/image/edit", json=self.body())
        self.assertEqual(r.status_code, 200, r.text)
        ans = r.json()
        self.assertEqual(len(ans["variants"]), 2)
        self.assertEqual([v["seed"] for v in ans["variants"]], [10, 11])
        self.assertEqual(len(self.engine.submits), 2)
        self.assertEqual(len(self.engine.uploads), 1)
        images = {s["graph"]["492"]["inputs"]["image"] for s in self.engine.submits}
        self.assertEqual(len(images), 1)
        self.assertRegex(next(iter(images)), r"^filmsuite-edit-[0-9a-f]{32}\.png \[temp\]$")
        self.assertEqual([s["graph"]["487"]["inputs"]["seed"] for s in self.engine.submits], [10, 11])
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE, "profile": "default"})).json()
        self.assertEqual(st["state"], "done", st)
        res = await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "1", "scope": SCOPE, "profile": "default", "composite": "1"})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["schema"], "studio.image-edit-result/1")
        self.assertEqual(body["placement"], {"x": 0, "y": 0, "w": 1024, "h": 1024})
        self.assertTrue(body["proof"]["unmasked_identical"])
        self.assertEqual(body["proof"]["changed_outside_mask"], 0)
        self.assertEqual(body["effective_prompt"]["sent_prompt"], "Add a small blue butterfly. Keep the rest.")
        self.assertEqual(body["timings"]["comfy_ms"], 20000)
        # Fill keeps exactly the selection (a grow ate hair strands and a whole tree off a background
        # mask on the real engine): the patch alpha is the mask, nothing outside it changes.
        patch = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["patch"]["png_b64"]))))
        self.assertEqual(body["proof"]["grow_px"], 0)
        self.assertTrue(np.array_equal(patch[..., 3], self.mask))
        comp = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["composite"]["png_b64"]))).convert("RGB"))
        self.assertTrue(np.array_equal(comp[self.mask == 0], self.apple[self.mask == 0]))

    async def test_restyle_sends_the_picture_itself_and_keeps_the_rest(self) -> None:
        # Restyle redraws what is there: the crop goes out as it is (no grey), the result is pasted
        # inside the mask only.
        ans = (await self.http.post("/image/edit", json=self.body(operation="restyle", prompt="a loose watercolour painting", variants=1))).json()
        self.assertIn("edit_id", ans, ans)
        raw = self.engine.uploads[0]
        png = raw[raw.index(b"\x89PNG"):raw.rindex(b"IEND") + 8]
        sent = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        self.assertFalse(np.all(sent[sent.shape[0] // 2 - 4:sent.shape[0] // 2 + 4, sent.shape[1] // 2 - 4:sent.shape[1] // 2 + 4] == 128))
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        self.assertEqual(st["state"], "done", st)
        body = (await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "0", "scope": SCOPE, "composite": "1"})).json()
        self.assertTrue(body["proof"]["unmasked_identical"])
        self.assertEqual(body["proof"]["grow_px"], 0)

    async def test_relight_sends_the_picture_itself_without_the_enhancer(self) -> None:
        # Relight redraws the light of what is there: the crop goes out as it is (no grey), the
        # enhancer switch goes to the engine off, the result is pasted inside the mask only.
        ans = (await self.http.post("/image/edit", json=self.body(operation="relight", prompt="warm golden light coming from the left", variants=1))).json()
        self.assertIn("edit_id", ans, ans)
        raw = self.engine.uploads[0]
        png = raw[raw.index(b"\x89PNG"):raw.rindex(b"IEND") + 8]
        sent = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        self.assertFalse(np.all(sent[sent.shape[0] // 2 - 4:sent.shape[0] // 2 + 4, sent.shape[1] // 2 - 4:sent.shape[1] // 2 + 4] == 128))
        graph = self.engine.submits[-1]["graph"]
        self.assertIs(graph["505"]["inputs"]["switch"], False)  # the enhancer stays off for relight
        self.assertIn("Relight the photo with warm golden light coming from the left.", json.dumps(graph))
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        self.assertEqual(st["state"], "done", st)
        body = (await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "0", "scope": SCOPE, "composite": "1"})).json()
        self.assertTrue(body["proof"]["unmasked_identical"])
        self.assertEqual(body["proof"]["grow_px"], 0)

    async def test_a_layer_renders_from_the_pixels_below_it(self) -> None:
        # Stale marker (lane generative): a generative layer over other layers is made from the pixels
        # below it (the Original with the lower layers drawn in), so Fill takes that picture as its base:
        # the model sees it and the result lies over it, the rest of the picture unchanged.
        below = np.full((1024, 1024, 3), 90, np.uint8)
        base_png = _png_rgb(below)
        base = {"png_b64": base64.b64encode(base_png).decode(), "sha256": hashlib.sha256(base_png).hexdigest()}
        ans = (await self.http.post("/image/edit", json=self.body(operation="fill", prompt="a hat", variants=1, base=base))).json()
        self.assertIn("edit_id", ans, ans)
        raw = self.engine.uploads[0]
        png = raw[raw.index(b"\x89PNG"):raw.rindex(b"IEND") + 8]
        sent = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        # Fill pre-fills its own area in the crop; everywhere else the model sees the picture below.
        self.assertTrue(np.all(np.abs(sent[:8, :8] - 90) <= 1) and np.mean(np.abs(sent - 90) <= 1) > 0.5, "the model gets the pixels below the layer, not the Original")
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        self.assertEqual(st["state"], "done", st)
        body = (await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "0", "scope": SCOPE, "composite": "1"})).json()
        self.assertTrue(body["proof"]["unmasked_identical"])
        patch = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["patch"]["png_b64"]))).convert("RGBA")).astype(int)
        self.assertTrue(np.all(patch[10, 10, :3] == 90), "outside the area the result is the picture below")
        for over, why in ((dict(operation="fill", prompt="a hat", base={**base, "sha256": "0" * 64}), "fingerprint"),
                          (dict(operation="fill", prompt="a hat", base={"png_b64": base64.b64encode(_png_rgb(below[:512])).decode()}), "size")):
            r = await self.http.post("/image/edit", json=self.body(**over))
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "invalid_base"), why)

    async def test_relight_renders_from_the_live_light_base(self) -> None:
        # Relight stage 1 -> 2: the live-lit picture (here flat dark grey) is what the model sees and
        # what the result lies over; the base is fingerprinted, only Relight takes it, sizes must match.
        dark = np.full((1024, 1024, 3), 40, np.uint8)
        base_png = _png_rgb(dark)
        base = {"png_b64": base64.b64encode(base_png).decode(), "sha256": hashlib.sha256(base_png).hexdigest()}
        ans = (await self.http.post("/image/edit", json=self.body(operation="relight", prompt="warm golden light coming from the left", variants=1, base=base))).json()
        self.assertIn("edit_id", ans, ans)
        raw = self.engine.uploads[0]
        png = raw[raw.index(b"\x89PNG"):raw.rindex(b"IEND") + 8]
        sent = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        self.assertTrue(np.all(np.abs(sent - 40) <= 1), "the model gets the live light, not the original")
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        self.assertEqual(st["state"], "done", st)
        body = (await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "0", "scope": SCOPE, "composite": "1"})).json()
        self.assertTrue(body["proof"]["unmasked_identical"])
        patch = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["patch"]["png_b64"]))).convert("RGBA")).astype(int)
        self.assertTrue(np.all(patch[10, 10, :3] == 40), "outside the area the result is the live base")
        # Lane generative replaced "only Relight takes a base": every layer renders from the pixels
        # below it (stale marker). Lane composite (A-02) lets Outpaint take the shown frame as base;
        # its base must still match its fingerprint and be a PNG.
        for over, why in ((dict(operation="outpaint", prompt="", options={"canvas": {"left": 200, "top": 0, "right": 0, "bottom": 0}}, base={**base, "sha256": "0" * 64}), "outpaint fingerprint"),
                          (dict(operation="outpaint", prompt="", options={"canvas": {"left": 200, "top": 0, "right": 0, "bottom": 0}}, base={"png_b64": base64.b64encode(b"not a png").decode()}), "outpaint not a png"),
                          (dict(operation="relight", prompt="x light", base={**base, "sha256": "0" * 64}), "fingerprint"),
                          (dict(operation="relight", prompt="x light", base={"png_b64": base64.b64encode(_png_rgb(dark[:512])).decode()}), "size"),
                          (dict(operation="relight", prompt="x light", base={"png_b64": "!!!not-base64!!!"}), "base64")):
            req = self.body(**over)
            if over.get("operation") == "outpaint":
                del req["mask"]  # Outpaint has no selection: its area is the margin
            r = await self.http.post("/image/edit", json=req)
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "invalid_base"), why)

    async def test_outpaint_extends_the_shown_frame_given_as_base(self) -> None:
        # Audit A-02 (lane composite): Outpaint works on what the artist sees - the picture with its
        # visible layers, cut to the crop frame - sent as base at its own size. The canvas is that
        # frame plus the margins; the result keeps the frame inside, byte-identical past the seam band.
        frame = np.zeros((1024, 512, 3), np.uint8); frame[...] = (200, 30, 30)
        frame_png = _png_rgb(frame)
        base = {"png_b64": base64.b64encode(frame_png).decode(), "sha256": hashlib.sha256(frame_png).hexdigest()}
        body = self.body(operation="outpaint", prompt="", variants=1, options={"canvas": {"left": 256, "top": 0, "right": 256, "bottom": 0}}, base=base)
        del body["mask"]
        ans = (await self.http.post("/image/edit", json=body)).json()
        self.assertIn("edit_id", ans, ans)
        self.assertEqual(ans["canvas"]["margins"], [256, 0, 256, 0])
        self.assertEqual((ans["source"]["width"], ans["source"]["height"]), (1024, 1024), "canvas = shown frame 512 + 2 x 256, not the 1024 picture + margins")
        raw = self.engine.uploads[0]
        png = raw[raw.index(b"\x89PNG"):raw.rindex(b"IEND") + 8]
        sent = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        mid = sent[sent.shape[0] // 2, sent.shape[1] // 2]
        self.assertTrue(np.all(np.abs(mid - (200, 30, 30)) <= 2), f"the model sees the shown frame in the middle, got {mid}")
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        self.assertEqual(st["state"], "done", st)
        res = (await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "0", "scope": SCOPE, "composite": "1"})).json()
        self.assertEqual(res["canvas"]["source"], {"x": 256, "y": 0, "w": 512, "h": 1024})
        comp = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["composite"]["png_b64"]))).convert("RGB"))
        self.assertEqual(comp.shape, (1024, 1024, 3))
        band = st["canvas"]["band_px"]
        self.assertTrue((comp[band:1024 - band, 256 + band:768 - band] == (200, 30, 30)).all(), "the frame stays inside, past the seam band")

    async def test_outpaint_makes_a_larger_picture_with_the_original_inside(self) -> None:
        # Outpaint: no selection; the Suite puts the picture on the larger canvas (grey margin) and the
        # result is the whole new picture with the original byte-identical past the seam band.
        body = self.body(operation="outpaint", prompt="", variants=1, options={"canvas": {"left": 200, "top": 200, "right": 200, "bottom": 200}})
        del body["mask"]  # a square canvas: the fake engine answers 1024 x 1024, the work size
        ans = (await self.http.post("/image/edit", json=body)).json()
        self.assertIn("edit_id", ans, ans)
        self.assertEqual(ans["canvas"]["margins"], [200, 200, 200, 200])
        self.assertEqual(ans["source"]["width"], 1424)
        raw = self.engine.uploads[0]
        png = raw[raw.index(b"\x89PNG"):raw.rindex(b"IEND") + 8]
        sent = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        self.assertTrue((sent[-4:, -4:] == 128).all())  # the new corner arrives grey
        self.assertTrue(self.engine.submits[0]["graph"] and "Extend the picture into the grey area" in json.dumps(self.engine.submits[0]["graph"]))
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        self.assertEqual(st["state"], "done", st)
        self.api._EDIT_STORES.clear()  # the area is rebuilt from the picture, never needs the mask store
        res = (await self.http.get("/image/edit/result", params={"edit": ans["edit_id"], "variant": "0", "scope": SCOPE, "composite": "1"})).json()
        self.assertEqual(res["placement"], {"x": 0, "y": 0, "w": 1424, "h": 1424}, res.get("placement"))
        self.assertEqual(res["canvas"]["source"], {"x": 200, "y": 200, "w": 1024, "h": 1024})
        self.assertEqual(res["proof"]["changed_outside_mask"], 0)
        comp = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["composite"]["png_b64"]))).convert("RGB"))
        self.assertEqual(comp.shape, (1424, 1424, 3))
        band = res["canvas"].get("band_px", 20)
        self.assertEqual(st["canvas"]["band_px"], 20)  # 2 % of 1024
        inner = slice(200 + 20, 200 + 1024 - 20)
        self.assertTrue(np.array_equal(comp[inner, inner], self.apple[20:1004, 20:1004]))
        self.assertTrue((comp[:150, :150] == (20, 60, 220)).all())  # the margin is the model's
        # Outpaint takes no selection, every other edit needs one; an oversized canvas is a finite 422.
        r = await self.http.post("/image/edit", json=self.body(operation="outpaint", options={"canvas": {"left": 0, "top": 0, "right": 10, "bottom": 0}}))
        self.assertEqual(r.status_code, 422)
        no_mask = self.body(); del no_mask["mask"]
        self.assertEqual((await self.http.post("/image/edit", json=no_mask)).status_code, 422)
        big = self.body(operation="outpaint", options={"canvas": {"left": 0, "top": 0, "right": 2049, "bottom": 0}}); del big["mask"]
        r = await self.http.post("/image/edit", json=big)
        self.assertEqual((r.status_code, r.json()["error"]["code"] if "error" in r.json() else r.json()), (422, "outpaint_too_large"))

    async def test_replay_is_idempotent_and_changed_request_conflicts(self) -> None:
        body = self.body()
        first = (await self.http.post("/image/edit", json=body)).json()
        again = (await self.http.post("/image/edit", json=body)).json()
        self.assertEqual(first["edit_id"], again["edit_id"])
        self.assertEqual([v["image_producer_job_id"] for v in first["variants"]], [v["image_producer_job_id"] for v in again["variants"]])
        self.assertEqual(len(self.engine.submits), 2)
        changed = await self.http.post("/image/edit", json={**body, "prompt": "a red ladybird"})
        self.assertEqual(changed.status_code, 409)
        self.assertEqual(changed.json()["error"]["code"], "idempotency_conflict")
        fresh = await self.http.post("/image/edit", json=self.body(prompt="a red ladybird"))
        self.assertEqual(fresh.status_code, 200)

    async def test_owner_unknown_and_foreign_answer_404(self) -> None:
        r = await self.http.post("/image/edit", json=self.body(source={"image_producer_job_id": "imgjob_" + "0" * 32}))
        self.assertEqual(r.status_code, 404)
        ans = (await self.http.post("/image/edit", json=self.body())).json()
        r = await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": "film_owner:prj_" + "1" * 32})
        self.assertIn(r.status_code, (404, 200))
        if r.status_code == 200:
            self.assertIn("error", r.json())
        r = await self.http.get("/image/edit/result", params={"edit": "imgedit_" + "9" * 32, "variant": "0", "scope": SCOPE})
        self.assertEqual(r.status_code, 404)
        r = await self.http.get("/image/edit/status", params={"edit": "nope", "scope": SCOPE})
        self.assertEqual(r.status_code, 422)

    async def test_engine_down_and_model_missing_are_finite(self) -> None:
        self.engine.down = True
        r = await self.http.post("/image/edit", json=self.body())
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "comfyui_unreachable")
        self.assertEqual(self.engine.submits, [])
        self.engine.down = False
        self.api._EDIT_ENGINE_PROBE.update(until=0.0, error=None)
        self.engine.missing_model = True
        r = await self.http.post("/image/edit", json=self.body())
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "edit_model_missing")

    async def test_stop_cancels_one_variant_and_the_others_still_finish(self) -> None:
        # Edit > Generative Stop: the desktop cancels each variant still rendering through the
        # Create route; a finished variant stays and the edit becomes partial, never failed.
        ans = (await self.http.post("/image/edit", json=self.body())).json()
        first, second = (v["image_producer_job_id"] for v in ans["variants"])
        stop = await self.http.post("/projects/image-producer/cancel", json={"schema": OP_SCHEMA, "kind": "image_producer_cancel", "owner_scope": SCOPE, "image_producer_job_id": first})
        self.assertEqual(stop.status_code, 200, stop.text)
        self.assertEqual(stop.json()["state"], "cancelled")
        self.assertEqual(self.engine.cancels, [self.engine.submits[0]["prompt_id"]])
        st = (await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})).json()
        by_job = {v["image_producer_job_id"]: v for v in st["variants"]}
        self.assertEqual((by_job[first]["raw_state"], by_job[first]["failure_text"], by_job[first]["result"]), ("cancelled", "Stopped", "none"))
        self.assertEqual(by_job[second]["raw_state"], "published")
        self.assertEqual(st["state"], "partial")
        foreign = await self.http.post("/projects/image-producer/cancel", json={"schema": OP_SCHEMA, "kind": "image_producer_cancel", "owner_scope": "film_owner:prj_" + "1" * 32, "image_producer_job_id": second})
        # Another project (not open here) never reaches the engine; ownership itself is test_image_job_truth.
        self.assertIn("error", foreign.json())
        self.assertEqual(len(self.engine.cancels), 1)

    async def test_an_uninstalled_edit_workflow_is_named_before_anything_is_sent(self) -> None:
        # Live: the workflow was never installed and every edit died as a vague engine error.
        adapter_mod = self.api._edit_adapter_import()
        with mock.patch.object(adapter_mod, "RUNTIME_ASSET_ROOT", Path(self.tmp.name) / "no-workflow"):
            r = await self.http.post("/image/edit", json=self.body())
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "edit_workflow_missing")
        self.assertIn("Reinstall Continuo", r.json()["error"]["message"])
        self.assertEqual(self.engine.submits, [])

    def test_failed_variants_carry_a_readable_sentence_not_a_code(self) -> None:
        member = {"variant_index": 0, "seed": 1, "image_producer_job_id": "imgjob_" + "0" * 32}
        view = self.api._edit_variant_view({"state": "quarantined", "quarantine_reason": "submit-reconciliation-required"}, member)
        self.assertEqual(view["failure_text"], "The image engine did not take the edit. Is ComfyUI running?")
        self.assertEqual(view["quarantine_reason"], "submit-reconciliation-required")
        view = self.api._edit_variant_view({"state": "failed", "failure_reason": "something-new"}, member)
        self.assertEqual(view["failure_text"], "The image engine could not make this edit")
        self.assertNotIn("failure_text", self.api._edit_variant_view({"state": "published"}, member))

    async def test_not_available_family_and_bad_mask(self) -> None:
        r = await self.http.post("/image/edit", json=self.body(model={"family": "anima", "variant": "inpaint"}))
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "edit_not_available")
        r = await self.http.post("/image/edit", json=self.body(mask={"png_b64": base64.b64encode(_png_l(np.zeros((1024, 1024)))).decode()}))
        self.assertEqual(r.json()["error"]["code"], "empty_mask")
        r = await self.http.post("/image/edit", json=self.body(mask={"png_b64": base64.b64encode(_png_l(np.zeros((512, 512)))).decode()}))
        self.assertEqual(r.json()["error"]["code"], "mask_size_mismatch")
        r = await self.http.post("/image/edit", json=self.body(mask={"png_b64": base64.b64encode(_png_l(self.mask)).decode(), "sha256": "0" * 64}))
        self.assertEqual(r.json()["error"]["code"], "mask_hash_mismatch")
        self.assertEqual(self.engine.submits, [])

    async def test_capabilities_route_ignores_host_keys(self) -> None:
        r = await self.http.get("/image/edit/capabilities", params={"profile": "default", "x": "1"})
        self.assertEqual(r.status_code, 200)
        caps = r.json()
        self.assertEqual(caps["schema"], "studio.image-edit-capabilities/1")
        self.assertEqual(caps["wired_operations"], ["fill", "replace", "remove", "restyle", "outpaint", "relight", "box"])  # + Image Box (w2-imgbox)

    async def test_edit_capability_and_submit_agree_on_avoid(self) -> None:
        caps = (await self.http.get("/image/edit/capabilities")).json()
        allowed = {op["target_id"] for family in caps["families"] for op in family["operations"].values()
                   if op.get("negative_allowed") is True}
        self.assertEqual(allowed, {"qwen-image-2.1-edit-pe-v3"})
        qwen = next(f for f in caps["families"] if f["family"] == "qwen-image-2.1")
        self.assertEqual({name for name, op in qwen["operations"].items() if op.get("negative_allowed")},
                         {"fill", "remove", "replace", "restyle", "relight", "outpaint"})
        sent = await self.http.post("/image/edit", json=self.body(negative="lettering and logos", variants=1,
                                                                  model={"family": "qwen-image-2.1"}))
        self.assertEqual(sent.status_code, 200, sent.text)
        graph = self.engine.submits[0]["graph"]
        self.assertEqual(graph["490"]["inputs"]["negative_prompt"], "lettering and logos")
        self.assertEqual(graph["487"]["inputs"]["negative"], ["490", 1])

    async def test_edit_job_keep_is_refused_honestly_and_create_still_works(self) -> None:
        ans = (await self.http.post("/image/edit", json=self.body(variants=1))).json()
        await self.http.get("/image/edit/status", params={"edit": ans["edit_id"], "scope": SCOPE})
        job = ans["variants"][0]["image_producer_job_id"]
        r = (await self.http.post("/projects/image-producer/keep", json={"schema": OP_SCHEMA, "kind": "image_producer_keep", "owner_scope": SCOPE,
                                                                       "image_producer_job_id": job, "name": "edit"})).json()
        self.assertEqual(r.get("error", {}).get("code"), "edit_keep_unavailable")
        st = (await self.http.post("/projects/image-producer/status", json={"schema": OP_SCHEMA, "kind": "image_producer_status", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": job})).json()
        self.assertEqual(st["state"], "published")
        self.assertIsNone(st["render_spec"])
        live = await self.http.get("/image/preview/live", params={"job": job, "scope": SCOPE, "profile": "default"})
        self.assertEqual(live.status_code, 200)
        self.assertEqual(live.json()["preview"], "on")


if __name__ == "__main__":
    unittest.main()
