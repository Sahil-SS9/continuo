"""Wave 10 lane img, item 1: one Strength for generative edits (charter image, owner decision 1).

100 % = new content (Fill/Remove pre-filled neutral), below 100 % = the model changes what is there.
Only Qwen-Image Edit takes it (KSampler 487 denoise on a VAEEncode of the input crop, p10-imgb);
FLUX.2 / FLUX.3 Klein have no denoise input and say so.  At 100 % the compiled graph is byte-identical
to the graph before Strength existed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import unittest

from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name


class Modules:
    api = None

    @classmethod
    def load(cls):
        if cls.api is None or own_name("film_suite_generation") not in sys.modules:  # taken out by another file's isolation
            cls.api = load_repository_plugin_api()
        return cls.api


def _edit(c, **over):
    e = {"schema": c.SNAPSHOT_EDIT_SCHEMA, "edit_id": "imgedit_" + "1" * 32, "operation": "fill", "prompt": "a red boat",
         "negative": "", "target": "", "instruction_mode": "template", "prompt_enhancer": True, "color_match": False,
         "context_factor": 1.2, "references": [], "variants": 2, "variant_index": 0, "source_sha256": "a" * 64,
         "source_size": [1024, 1024], "mask_sha256": "b" * 64, "mask_bbox": [400, 400, 560, 560], "crop_box": [256, 256, 512, 512],
         "work_size": c.work_size(512, 512), "crop_sha256": "c" * 64, "image": c.upload_name("c" * 64)}
    e.update(over)
    return e


BASIS = ({"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
          "draft_generation": 0, "basis_content_sha256": "d" * 64},
         {"mode": "current", "owner_token": "tok_abc", "expected_revision": 1})


class StrengthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        api = Modules.load()
        cls.c = api._edit_contract_module()
        cls.a = api._edit_adapter_import()
        cls.ic = api._image_contract_module()

    def _snap(self, **over):
        return self.c.build_edit_snapshot(_edit(self.c, **over), self.c.QWEN_TARGET_ID, *BASIS, 4321)

    def test_capability_per_family_and_operation(self) -> None:
        cap = self.c.operation_capability
        for op in ("fill", "replace", "remove", "restyle"):
            with self.subTest(op=op):
                self.assertIs(cap("qwen-image-2.1", None, op)["strength"], True)
        # Relight keeps its own path, Outpaint and Box regenerate their area.
        self.assertIs(cap("qwen-image-2.1", None, "relight")["strength"], False)
        self.assertIs(cap("qwen-image-2.1", None, "outpaint")["strength"], False)
        # Changed by w24-edit2 (IMG-130, decision 3): Restyle Strength on every model (a measured start table each);
        # their area edits stay without it.
        for family in ("flux3-klein", "flux2-klein"):
            for op in ("fill", "replace", "remove"):
                with self.subTest(family=family, op=op):
                    self.assertIs(cap(family, None, op)["strength"], False)
            self.assertIs(cap(family, None, "restyle")["strength"], True)

    def test_full_strength_is_the_request_without_strength(self) -> None:
        plain = self.c.normalize_request({"operation": "fill", "prompt": "a red boat"})
        full = self.c.normalize_request({"operation": "fill", "prompt": "a red boat", "strength": 1.0})
        self.assertEqual(plain, full)
        self.assertNotIn("strength", full)
        self.assertEqual(full["warnings"], [])

    def test_graph_bytes_at_full_strength_are_unchanged(self) -> None:
        adapter = self.a.QwenImageEditAdapter(None)
        _m, pinned = adapter.load_assets()
        compiled = adapter.compile_graph(self._snap())
        expected = copy.deepcopy(pinned)
        snap = self._snap()
        expected["492"]["inputs"]["image"] = snap["effective_input"]["edit"]["image"]
        expected["502"]["inputs"]["value"] = snap["artist_input"]["prompt"]
        expected["490"]["inputs"]["negative_prompt"] = ""
        expected["487"]["inputs"]["seed"] = 4321
        expected["505"]["inputs"]["switch"] = True
        expected["504"]["inputs"]["sampling_mode.seed"] = 4321  # p13-img (IMG-130): the enhancer samples with the run's seed
        # p11-imgb: with the enhancer on, 505.on_true goes through the enhancer guard (RegexMatch 911 on the
        # cleaned text 516, ComfySwitchNode 912: 516 when it matches, else the plain instruction 502)
        expected["505"]["inputs"]["on_true"] = ["912", 0]
        expected["911"] = {"class_type": "RegexMatch", "inputs": {"string": ["516", 0], "regex_pattern": self.a.ENHANCER_GUARD_PATTERN,
                                                                  "case_insensitive": True, "multiline": False, "dotall": True}}
        expected["912"] = {"class_type": "ComfySwitchNode", "inputs": {"switch": ["911", 0], "on_true": ["516", 0], "on_false": ["502", 0]}}
        self.assertEqual(json.dumps(compiled, sort_keys=True).encode(), json.dumps(expected, sort_keys=True).encode())
        self.assertEqual(compiled["487"]["inputs"]["denoise"], 1)
        self.assertEqual(snap["effective_input"]["denoise"], 1)
        self.assertNotIn("strength", snap["effective_input"]["edit"])

    def test_strength_below_full_sets_denoise_and_the_input_latent(self) -> None:
        intent = self.c.normalize_request({"operation": "replace", "prompt": "a sail boat", "strength": 0.6})
        self.assertEqual(intent["strength"], 0.6)
        self.assertEqual(intent["warnings"], [])
        snap = self._snap(operation="replace", prompt="a sail boat", strength=0.6)
        self.assertEqual(snap["effective_input"]["denoise"], 0.6)
        self.assertEqual(self.ic.validate_snapshot(copy.deepcopy(snap)), self.ic.canonical_bytes(snap))
        adapter = self.a.QwenImageEditAdapter(None)
        _m, pinned = adapter.load_assets()
        compiled = adapter.compile_graph(snap)
        self.assertEqual(self.a.STRENGTH_POINTERS, {"denoise": "/487/inputs/denoise", "latent": "/487/inputs/latent_image"})
        self.assertEqual(compiled["487"]["inputs"]["denoise"], 0.6)
        # p10-imgb: 490[2] (behind switch 488) is TextEncodeQwenImage21's EMPTY latent (torch.zeros), so the
        # sampler denoises a VAEEncode of the input crop (LoadImage 492, VAE 484) added at compile time.
        enc = self.a.STRENGTH_ENCODE_NODE_ID
        self.assertNotIn(enc, pinned)
        self.assertEqual(compiled[enc], {"class_type": "VAEEncode", "inputs": {"pixels": ["492", 0], "vae": ["484", 0]}})
        self.assertEqual(compiled["487"]["inputs"]["latent_image"], [enc, 0])
        self.assertEqual(compiled["488"], pinned["488"])
        self.assertEqual(sorted(set(compiled) - set(pinned)), sorted([enc, "911", "912"]))  # + the enhancer guard (p11-imgb)
        changed = sorted(k for k in pinned if json.dumps(pinned[k], sort_keys=True) != json.dumps(compiled[k], sort_keys=True))
        self.assertEqual(changed, ["487", "492", "502", "504", "505"])  # 505: switch is the pinned value, on_true -> guard 912
        self.assertEqual(compiled["504"]["inputs"], {**pinned["504"]["inputs"], "sampling_mode.seed": 4321})  # p13-img: run seed
        self.assertEqual(compiled["505"]["inputs"], {**pinned["505"]["inputs"], "on_true": ["912", 0]})
        # a tampered strength is refused by the ledger rebuild
        bad = copy.deepcopy(snap); bad["effective_input"]["denoise"] = 0.9
        with self.assertRaises(self.ic.ContractError):
            self.ic.validate_snapshot(bad)

    def test_below_full_fill_and_remove_keep_the_area_instead_of_grey(self) -> None:
        for op in ("fill", "remove"):
            with self.subTest(op=op):
                full = self.c.normalize_request({"operation": op, "prompt": "a red boat"})
                keep = self.c.normalize_request({"operation": op, "prompt": "a red boat", "strength": 0.6})
                self.assertEqual(self.c.neutral_for(full), op)
                self.assertIs(self.c.neutral_for(keep), False)
                self.assertNotIn("grey", self.c.instruction({**keep, "crop_box": [0, 0, 1, 1]}, "at the left of the picture"))
                self.assertIn("grey", self.c.instruction(full, ""))

    def test_strength_refused_outside_zero_to_one(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5", float("nan")):
            with self.subTest(bad=bad), self.assertRaises(self.c.EditRequestError) as ctx:
                self.c.normalize_request({"operation": "fill", "prompt": "x", "strength": bad})
            self.assertEqual(ctx.exception.code, "invalid_edit_request")
        for bad in (1.0, 1.2, -0.5, True):
            with self.subTest(snapshot=bad), self.assertRaises(self.c.EditRequestError):
                self._snap(strength=bad)

    def test_strength_less_family_says_why_and_keeps_its_snapshot(self) -> None:
        for family, label in (("flux2-klein", "FLUX.2 Klein Edit"), ("flux3-klein", "FLUX.3 Klein Edit")):
            with self.subTest(family=family):
                intent = self.c.normalize_request({"operation": "fill", "prompt": "x", "strength": 0.6, "model": {"family": family}})
                self.assertNotIn("strength", intent)
                self.assertIn(f"strength_ignored: {label} always replaces the area", intent["warnings"])
        with self.assertRaises(self.c.EditRequestError):
            self.c.build_edit_snapshot(_edit(self.c, strength=0.6), self.c.KLEIN2_TARGET_ID, *BASIS, 1)
        # Relight on Qwen keeps its own path: the strength is reported as ignored, never sent.
        relight = self.c.normalize_request({"operation": "relight", "prompt": "warm light", "strength": 0.5})
        self.assertNotIn("strength", relight)
        self.assertIn("strength_ignored: Qwen-Image 2.1 Edit always replaces the area", relight["warnings"])

    def test_manifest_documents_the_strength_pointers_unchanged(self) -> None:
        root = repository_root() / "workflows" / "qwen-image-2.1-edit-pe-v3"
        manifest = json.loads((root / "manifest.json").read_bytes())
        # The pinned manifest keeps its hash (every recorded edit job names it); its fixed assertions pin the
        # values the strength pointers start from.
        self.assertEqual(hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(), self.a.CAPABILITY_SHA256)
        self.assertEqual(manifest["fixed_assertions"]["/487/inputs/denoise"], 1)
        self.assertIs(manifest["fixed_assertions"]["/488/inputs/switch"], False)

class BridgeStrengthTests(unittest.TestCase):
    """Hermes: generate_edit {strength} is validated like the route (0..1, not for relight)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = Modules.load().image_bridge

    def test_generate_edit_strength(self) -> None:
        ok = self.bridge.validate_action_payload("generate_edit", {"operation": "fill", "prompt": "a red boat", "strength": 0.6, "variants": 2, "mask": 3})
        self.assertEqual(ok["strength"], 0.6)
        self.assertNotIn("strength", self.bridge.validate_action_payload("generate_edit", {"operation": "fill", "prompt": "a red boat"}))
        for bad in ({"operation": "fill", "prompt": "x", "strength": 1.5}, {"operation": "fill", "prompt": "x", "strength": -0.1},
                    {"operation": "fill", "prompt": "x", "strength": True}, {"operation": "fill", "prompt": "x", "strength": "0.5"},
                    {"operation": "relight", "prompt": "warm light", "strength": 0.5}):
            with self.subTest(bad=bad), self.assertRaises(Exception) as ctx:
                self.bridge.validate_action_payload("generate_edit", bad)
            self.assertIn("strength", str(ctx.exception))

class BridgeStateTests(unittest.TestCase):
    """Item 3 (bench finding): the pane's published state with Strength was refused by the store, so Hermes saw
    'No Image pane has reported state' after the first Generative render; the shape is accepted now."""

    def test_state_with_strength_is_stored(self) -> None:
        import tempfile
        from pathlib import Path
        from tests.backend.test_image_bridge import snapshot
        bridge = Modules.load().image_bridge
        light = {"exposure": 0.4, "contrast": 25, "highlights": -50, "shadows": 40, "whites": 15, "blacks": -20}
        gen = {"layers": [{"id": 1, "operation": "replace", "prompt": "a boat", "strength": 0.6, "model": "qwen-image-2.1",
                           "variants": 1, "variant": 0, "on": True, "ready": True}], "job": None,
               "model": "flux2-klein", "models": ["qwen-image-2.1", "flux2-klein"], "area": "selection", "operation": "fill",
               "strength": {"value": 1, "takes": False, "why": "FLUX.2 Klein Edit always replaces the area"}}
        with tempfile.TemporaryDirectory() as tmp:
            store = bridge.ImageBridgeStore(Path(tmp))
            state = snapshot(develop={"light": light, "neutral": False, "mode": "generate", "generative": gen})
            store.write_snapshot("win_" + "a" * 32, state)
        for bad in ({"value": 1.5, "takes": True}, {"value": 0.5}, {"value": 0.5, "takes": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                bridge._validate_state(snapshot(develop={"light": light, "neutral": False, "mode": "generate", "generative": {**gen, "strength": bad}}))


if __name__ == "__main__":
    unittest.main()
