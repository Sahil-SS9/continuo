from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.backend.helpers import load_repository_plugin_api, start_backend_fresh


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = REPOSITORY_ROOT / "backend" / "film-suite" / "dashboard" / "image_bridge.py"
AGENT_PATH = REPOSITORY_ROOT / "backend" / "film-suite" / "__init__.py"
CATALOG_PATH = REPOSITORY_ROOT / "backend" / "film-suite" / "dashboard" / "image_builder" / "krea2-builder-catalog.v1.json"
JOB = "imgjob_" + "a" * 32
JOB2 = "imgjob_" + "b" * 32
REV = "imgrev_" + "c" * 32
LORA = "krea2/example_style_v1.safetensors"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spec(**overrides):
    value = {
        "profile": "turbo", "steps": 8, "cfg": 1, "sampler": "euler", "scheduler": "simple",
        "negative": "", "seed": 42, "width": 1024, "height": 1024, "batch_size": 1,
        "loras": [{"file": LORA, "strength": 0.8}],
    }
    value.update(overrides)
    return value


def snapshot(**overrides):
    state = {
        "schema": "studio.image-ui-state/1",
        "context_key": "no-project",
        "owner_scope": "film_owner:scratch",
        "surface_visible": True,
        "catalog_ready": True,
        "mode": "builder",
        "selections": {
            "character": {"key": "character_a", "label": "Character A"},
            "shot": {"key": "medium", "label": "Medium"},
            "outfit": {"key": "free", "label": "Free"},
            "scene": {"key": "scene_a", "label": "Szene A"},
            "style": {"key": "photoreal", "label": "Photoreal"},
            "lora": [{"key": "example_style", "label": "Example Style", "file": LORA, "strength": 0.8, "effective_strength": 0.8}],
        },
        "intent": "A thoughtful portrait",
        "prompt": {"text": "A slender young woman ... A thoughtful portrait", "words": 7, "omitted": [{"axis": "outfit", "option": "Free", "reason": "nothing added"}], "warnings": [], "manual_differs": False},
        "render_spec": spec(),
        "busy": False,
        "generate_enabled": True,
        "issue": "",
        "job": {"job_id": JOB, "state": "running", "elapsed_seconds": 3.0, "error": None},
        "result": None,
        "vary": {"running": False, "stopping": False, "variable": {"id": "cfg", "label": "CFG"}, "values": [1, 2], "cells": []},
        "kept": [{"revision_id": REV, "label": "Apple", "saved_at": "2026-09-23T15:00:00Z", "job_id": JOB2}],
    }
    state.update(overrides)
    return state


def ack(**overrides):
    value = {"ok": True, "reason_code": None, "message": None, "applied": {"selected": "example_style"}, "revision": 2, "context_key": "no-project"}
    value.update(overrides)
    return value


GOOD_LIGHT = {"tone": "cool blue", "from": "from behind", "x": -0.3, "y": 0.3, "behind": True, "strength": 1, "softness": 0.15, "contrast": 2.2, "fill": 0.2, "live": True, "shape": "ready"}

class ImageBridgeStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _load("artist_agent_studio_image_bridge_test", BRIDGE_PATH)

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = self.bridge.ImageBridgeStore(Path(self.tmp.name))
        self.window = "win_" + "1" * 32

    def test_snapshot_is_revisioned_and_elapsed_ticks_do_not_bump_revision(self) -> None:
        first = self.store.write_snapshot(self.window, snapshot())
        tick = self.store.write_snapshot(self.window, snapshot(job={**snapshot()["job"], "elapsed_seconds": 9.0}))
        changed = self.store.write_snapshot(self.window, snapshot(intent="Another intent"))
        self.assertEqual((first["revision"], tick["revision"], changed["revision"]), (1, 1, 2))
        rows = self.store.list_snapshots()
        self.assertEqual(rows[0]["state"]["intent"], "Another intent")
        self.assertNotIn(self.tmp.name, json.dumps(rows))

    def test_rejects_unknown_fields_paths_and_bad_values(self) -> None:
        bad = [
            snapshot(private_path="x"),
            snapshot(mode="auto"),
            snapshot(owner_scope="film_owner:../x"),
            snapshot(issue="C:\\Users\\artist\\secret.png"),
            snapshot(issue="see /Users/artist/x"),
            snapshot(render_spec=spec(batch_size=2)),
            snapshot(render_spec=spec(loras=[{"file": "C:/models/x.safetensors", "strength": 1}])),
            snapshot(job={"job_id": "job_1", "state": "running", "elapsed_seconds": 1, "error": None}),
            snapshot(kept=[{"revision_id": REV, "label": "x", "saved_at": "t", "job_id": JOB}] * 21),
            snapshot(vary={"running": False, "stopping": False, "variable": None, "values": [], "cells": [
                {"label": "a", "value": 1, "state": "exploded", "job_id": None, "kept_as": None, "message": None}]}),
            snapshot(render_spec={**spec(), "extra": 1}),
            snapshot(prompt={"text": "x", "words": float("nan"), "omitted": [], "warnings": [], "manual_differs": False}),
        ]
        for state in bad:
            with self.subTest(state=json.dumps(state, default=str)[:120]):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.write_snapshot(self.window, state)

    def test_panel_state_is_optional_and_strict(self) -> None:
        size = {"format": "16:9", "width": 1360, "height": 768, "mp": 1, "batch": 1, "aspect_lock": False}
        for state in (snapshot(panel={"seed_mode": "random"}), snapshot(panel={"seed_mode": "fixed", "size": size}), snapshot(panel={"seed_mode": "decrement", "size": {**size, "format": "custom", "mp": 0.98}})):
            self.store.write_snapshot(self.window, state)
        for bad in ({"seed_mode": "often"}, {"seed_mode": "fixed", "extra": 1}, {"seed_mode": "fixed", "size": {**size, "format": "wide"}},
                    {"seed_mode": "fixed", "size": {**size, "aspect_lock": "yes"}}, {"seed_mode": "fixed", "size": {k: v for k, v in size.items() if k != "mp"}}, {}):
            with self.subTest(panel=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.write_snapshot(self.window, snapshot(panel=bad))

    def test_panel_actions_return_only_the_fields_given(self) -> None:
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_seed_mode", {"mode": "random"}), {"mode": "random"})
        self.assertEqual(v("set_size", {"mp": 2}), {"mp": 2.0})
        self.assertEqual(v("set_size", {"format": "custom", "width": 1000}), {"format": "custom", "width": 1000})

    def test_develop_state_is_optional_and_strict(self) -> None:
        light = {"exposure": 0.4, "contrast": 25, "highlights": -50, "shadows": 40, "whitess": 15, "blacks": -20}
        good_light = {**{k: v for k, v in light.items() if k != "whitess"}, "whites": 15}
        good_color = {"temp": 25, "tint": -10, "vibrance": 30, "saturation": -15}
        good_fx = {"texture": 10, "clarity": -20, "dehaze": 30, "vignette": -40, "vigMidpoint": 50, "vigFeather": 50,
                   "vigRoundness": 0, "vigHighlights": 0, "grain": 25, "grainSize": 25, "grainRoughness": 50}
        good_grading = {**{f"{r}{f}": v for r in ("shadows", "midtones", "highlights", "global") for f, v in (("Sat", 20), ("Hue", 200), ("Lum", -10))},
                        "blending": 50, "balance": 0}
        good_curve = {"highlights": 20, "lights": 10, "darks": -10, "shadows": -20, "splitShadows": 25, "splitMid": 50,
                      "splitHighlights": 75, "refineSaturation": 100}
        for state in (snapshot(develop={"light": good_light, "color": good_color, "effects": good_fx, "neutral": False}),
                      snapshot(develop={"light": good_light, "effects": {**good_fx, "vigMidpoint": 0, "grain": 100}, "neutral": False}),
                      snapshot(develop={"light": good_light, "curve": {**good_curve, "splitShadows": 10, "refineSaturation": 0}, "neutral": False}),
                      snapshot(develop={"light": good_light, "curve": {**good_curve, "master": [[0, 0], [0.5, 0.6], [1, 1]], "blue": []}, "neutral": False}),
                      snapshot(develop={"light": good_light, "grading": {**good_grading, "globalHue": 360, "balance": -100}, "neutral": False}),
                      snapshot(develop={"light": good_light, "mixer": {f"{b}{f}": -100 if f == "Sat" else 0 for b in ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta") for f in ("Hue", "Sat", "Lum")}, "neutral": False}),
                      snapshot(develop={"light": good_light, "detail": {"sharpen": 150, "sharpenMasking": 0, "nrLuminance": 0, "nrDetail": 50, "nrColor": 0, "nrColorDetail": 50, "nrColorSmoothness": 50}, "neutral": False}),
                      snapshot(), snapshot(develop=None), snapshot(develop={"light": good_light, "neutral": False}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "masks"}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [], "job": None}}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [], "job": None, "area": "all"}}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [], "job": None, "area": 3}}),
                      # The pane reports the edit model and the offered families (live: rejected, the agent lost Generative).
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "grass", "model": "flux3-klein", "variants": 1, "variant": 0, "on": True, "ready": True}], "job": None, "model": "qwen-image-2.1", "models": ["qwen-image-2.1", "flux3-klein"], "area": "selection"}}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [], "job": None, "model": "", "models": []}}),
                      # Relight: the live light as the pane shows it.
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [], "job": None, "operation": "relight", "light": GOOD_LIGHT}}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "generate", "generative": {"layers": [], "job": None, "operation": "fill"}}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "crop", "crop": {"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.5, "px": {"x": 60, "y": 80, "w": 300, "h": 200}}}),
                      snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True}, {**{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True}, "id": 2, "operation": "replace", "target": "the cup", "variants": 1, "variant": 0}],
                                                                                          "job": {"state": "running", "text": "Generating…"}}}),
                      snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 2, "operation": "remove_background", "prompt": "", "variants": 1, "variant": 0, "on": True, "ready": True, "mask": {"invert": True, "feather": 250, "density": 0}}], "job": None}}),
                      snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True, "stale": True}], "job": None}}),
                      snapshot(develop={"light": good_light, "neutral": False, "before": True}),
                      # Outpaint (Edit > Crop): margins, the running job, the variants of the larger picture.
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "crop", "outpaint": {"margins": [0, 0, 400, 0], "job": {"state": "loading", "text": "Loading the result…"}}}),
                      snapshot(develop={"light": good_light, "neutral": False, "mode": "crop", "outpaint": {"margins": [0, 0, 400, 0], "job": None, "result": {"width": 1424, "height": 1024, "variants": [0, 2], "variant": 2}, "accept_failed": "The image engine did not answer in time"}}),
            snapshot(develop={"light": good_light, "neutral": False, "mode": "crop", "outpaint": {"margins": [0, 0, 400, 0], "job": None, "result": {"width": 1424, "height": 1024, "variants": [0, 2], "variant": 2, "shown": True}}}),
                      snapshot(develop={"light": good_light, "neutral": False, "off": ["light", "detail"]}),
                      snapshot(develop={"light": good_light, "neutral": False, "white_balance": {"mode": "custom", "picking": True}}),
                      snapshot(develop={"light": good_light, "neutral": False, "white_balance": {"mode": "daylight", "picking": False}}),
                      snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": ["Warm look", "Cool"], "current": "Cool", "copied": True}}),
                      snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "current": None, "copied": False}}),
                      snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "current": None, "copied": True, "clipboard": ["light", "effects"]}}),
                      snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": ["Warm"], "current": None, "copied": False, "preview": "Warm"}}),
                      snapshot(develop={"light": good_light, "neutral": False, "clipping": {"shadows": True, "highlights": False}}),
                      snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 1, "name": "Mask 1", "on": True, "invert": False, "amount": 100, "refine": 0, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")}, "components": [{"kind": "radial", "op": "add", "invert": False, "c": [0.5, 0.5], "rx": 0.2, "ry": 0.2, "angle": 0, "feather": 50}]}], "mask_selected": 1}),
                      snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 3, "name": "Mask 3", "on": True, "invert": False, "amount": 100, "refine": 0, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")},
                                                                                   "components": [{"kind": "brush", "op": "add", "invert": False, "strokes": [{"points": [[0.1, 0.2], [0.3, 0.2]], "size": 10, "feather": 50, "flow": 100, "density": 100, "mode": "erase"}]},
                                                                                                  {"kind": "depth", "op": "intersect", "invert": False, "range": [0, 0.5], "smooth": 20, "status": "failed", "reason": "Image engine off"}]}], "mask_selected": 3, "mask_component": 1, "mask_pins": False,
                                                    "mask_overlay": {"show": True, "mode": "bw", "colour": "cyan", "opacity": 70}}),
                      snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 2, "name": "Mask 2", "on": True, "invert": False, "amount": 100, "refine": 30, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")}, "components": [{"kind": "subject", "op": "add", "invert": False, "grow": 0, "edge": 0, "status": "found"}, {"kind": "object", "op": "subtract", "invert": False, "grow": 0, "edge": -20, "points": [{"x": 0.5, "y": 0.5, "label": 1}], "status": "finding"}, {"kind": "words", "op": "add", "invert": False, "grow": 0, "edge": 0, "text": "a dog", "status": "failed", "reason": "Nothing found for these words."}]}], "mask_selected": 2}),
                      snapshot(develop={"light": good_light, "neutral": False, "histogram": {"mean": 118.4, "shadows_clipped": 0, "highlights_clipped": 2.5}}),
                      snapshot(develop={"light": good_light, "color": good_color, "neutral": False}),
                      snapshot(develop={"light": good_light, "color": {**good_color, "temp": -100, "tint": 100}, "neutral": False})):
            self.store.write_snapshot(self.window, state)
        row = self.store.list_snapshots(self.window)[0]
        self.assertEqual(row["state"]["develop"]["color"], {**good_color, "temp": -100, "tint": 100})
        bad = [
            snapshot(develop={"light": light, "neutral": False}),
            snapshot(develop={"light": {**good_light, "exposure": 6}, "neutral": False}),
            snapshot(develop={"light": good_light}),
            snapshot(develop={"light": good_light, "neutral": "no"}),
            snapshot(develop={"light": good_light, "neutral": False, "before": 1}),
            snapshot(develop={"light": good_light, "neutral": False, "outpaint": {"margins": [0, 0, 400], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "outpaint": {"margins": [0, 0, -4, 0], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "outpaint": {"margins": [0, 0, 4, 0], "job": {"state": "done", "text": ""}}}),
            snapshot(develop={"light": good_light, "neutral": False, "outpaint": {"margins": [0, 0, 4, 0], "job": None, "result": {"width": 10, "height": 10, "variants": [0], "variant": 1}}}),
            snapshot(develop={"light": good_light, "neutral": False, "outpaint": {"margins": [0, 0, 4, 0], "job": None, "path": "C:/x"}}),
            snapshot(develop={"light": good_light, "neutral": False, "outpaint": {"margins": [0, 0, 4, 0], "job": None, "result": {"width": 10, "height": 10, "variants": [0], "variant": 0, "shown": "yes"}}}),
            snapshot(develop={"light": good_light, "neutral": False, "off": ["masks"]}),
            snapshot(develop={"light": good_light, "neutral": False, "clipping": {"shadows": True}}),
            snapshot(develop={"light": good_light, "neutral": False, "masks": [{"components": [{"kind": "radial", "c": [0.5, 0.5], "rx": 0.2, "ry": 0.2}]}]}),
            snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 1, "name": "Mask 1", "on": True, "invert": False, "amount": 100, "refine": 0, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")}, "components": [{"kind": "radial", "op": "add", "invert": False, "c": [0.5, 0.5], "rx": 0.2, "ry": 0.2, "angle": 0, "feather": 50}]}], "mask_selected": 0}),
            snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 2, "name": "Mask 2", "on": True, "invert": False, "amount": 100, "refine": 0, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")}, "components": [{"kind": "subject", "op": "add", "invert": False, "grow": 0, "edge": 0}]}], "mask_selected": 2}),
            snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 2, "name": "Mask 2", "on": True, "invert": False, "amount": 100, "refine": 0, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")}, "components": [{"kind": "subject", "op": "add", "invert": False, "grow": 0, "edge": 0, "status": "done"}]}], "mask_selected": 2}),
            snapshot(develop={"light": good_light, "neutral": False, "masks": [{"id": 2, "name": "Mask 2", "on": True, "invert": False, "amount": 100, "refine": 0, "local": {k: 0 for k in ("temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture", "clarity", "dehaze", "hue", "saturation")}, "components": [{"kind": "subject", "op": "add", "invert": False, "grow": 0, "edge": 0, "status": "found", "seg": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}], "mask_selected": 2}),
            snapshot(develop={"light": good_light, "neutral": False, "clipping": {"shadows": 1, "highlights": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "white_balance": {"mode": "tungsten", "picking": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "white_balance": {"mode": "auto"}}),
            snapshot(develop={"light": good_light, "neutral": False, "white_balance": {"mode": "auto", "picking": "no"}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": "Warm", "current": None, "copied": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": ["x" * 41], "current": None, "copied": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": ["a"] * 61, "current": None, "copied": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "current": "", "copied": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "copied": False}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "current": None, "copied": True, "clipboard": []}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "current": None, "copied": True, "clipboard": ["light", "light"]}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": [], "current": None, "copied": True, "clipboard": ["masks"]}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": ["Warm"], "current": None, "copied": False, "preview": ""}}),
            snapshot(develop={"light": good_light, "neutral": False, "presets": {"names": ["Warm"], "current": None, "copied": False, "preview": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "off": ["detail", "light"]}),
            snapshot(develop={"light": good_light, "neutral": False, "off": "light"}),
            snapshot(develop={"light": good_light, "neutral": False, "histogram": {"mean": 300, "shadows_clipped": 0, "highlights_clipped": 0}}),
            snapshot(develop={"light": good_light, "neutral": False, "histogram": {"mean": 10, "shadows_clipped": 0}}),
            snapshot(develop={"light": good_light, "neutral": False, "histogram": {"mean": 10, "shadows_clipped": 0, "highlights_clipped": 101}}),
            snapshot(develop={"light": good_light, "neutral": False, "path": "C:/x"}),
            snapshot(develop={"light": good_light, "neutral": False, "mode": "rotate"}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": []}}),
            snapshot(develop={"light": good_light, "neutral": False, "crop": {"x": 0.8, "y": 0, "w": 0.5, "h": 0.5}}),
            snapshot(develop={"light": good_light, "neutral": False, "crop": {"x": 0, "y": 0, "w": 1}}),
            snapshot(develop={"light": good_light, "neutral": False, "crop": {"x": 0, "y": 0, "w": 1, "h": 1, "px": {"x": 0, "y": 0, "w": 0, "h": 1}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{**{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True}, "variant": 2}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{**{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True}, "operation": "outpaint"}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{**{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True}, "edit": "imgedit_x"}], "job": None}}),
            # stale is a boolean (the input below the layer changed).
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True, "stale": 1}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True, "stale": "yes"}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True, "stale": None}], "job": None}}),
            # A Remove background layer carries exactly its mask; other layers never do.
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 2, "operation": "remove_background", "prompt": "", "variants": 1, "variant": 0, "on": True, "ready": True, "mask": {"invert": False, "feather": 0, "density": 100, "x": 1}}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 2, "operation": "remove_background", "prompt": "", "variants": 1, "variant": 0, "on": True, "ready": True, "mask": {"invert": False, "feather": 251, "density": 100}}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 2, "operation": "remove_background", "prompt": "", "variants": 1, "variant": 0, "on": True, "ready": True, "mask": {"invert": False, "feather": 0, "density": -1}}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 2, "operation": "remove_background", "prompt": "", "variants": 1, "variant": 0, "on": True, "ready": True, "mask": {"invert": 0, "feather": 0, "density": 100}}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 2, "operation": "remove_background", "prompt": "", "variants": 1, "variant": 0, "on": True, "ready": True}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "a green apple", "variants": 2, "variant": 1, "on": True, "ready": True, "mask": {"invert": False, "feather": 0, "density": 100}}], "job": None}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": {"state": "done", "text": ""}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "area": "everything"}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "operation": "outpaint"}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "light": {**GOOD_LIGHT, "tone": "red"}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "light": {**GOOD_LIGHT, "x": 2}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "light": {**GOOD_LIGHT, "shape": "C:/x"}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "light": {**GOOD_LIGHT, "contrast": 9}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "light": {k: v for k, v in GOOD_LIGHT.items() if k != "live"}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "light": {**GOOD_LIGHT, "path": "x"}}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "model": "C:/models/x"}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "models": ["qwen-image-2.1", "qwen-image-2.1"]}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [], "job": None, "models": "qwen-image-2.1"}}),
            snapshot(develop={"light": good_light, "neutral": False, "generative": {"layers": [{"id": 1, "operation": "fill", "prompt": "x", "model": "Qwen Image", "variants": 1, "variant": 0, "on": True, "ready": True}], "job": None}}),
            snapshot(develop={"light": good_light, "color": {**good_color, "temp": 101}, "neutral": False}),
            snapshot(develop={"light": good_light, "color": {**good_color, "tint": -150}, "neutral": False}),
            snapshot(develop={"light": good_light, "color": {k: v for k, v in good_color.items() if k != "saturation"}, "neutral": False}),
            snapshot(develop={"light": good_light, "color": {**good_color, "hue": 0}, "neutral": False}),
            snapshot(develop={"light": good_light, "color": {**good_color, "vibrance": True}, "neutral": False}),
            snapshot(develop={"light": good_light, "color": None, "neutral": False}),
            snapshot(develop={"color": good_color, "neutral": False}),
            snapshot(develop={"light": good_light, "effects": {**good_fx, "grain": -1}, "neutral": False}),
            snapshot(develop={"light": good_light, "effects": {**good_fx, "vigMidpoint": 101}, "neutral": False}),
            snapshot(develop={"light": good_light, "effects": {k: v for k, v in good_fx.items() if k != "dehaze"}, "neutral": False}),
            snapshot(develop={"light": good_light, "effects": {**good_fx, "sharpen": 10}, "neutral": False}),
            snapshot(develop={"light": good_light, "curve": {**good_curve, "splitShadows": 5}, "neutral": False}),
            snapshot(develop={"light": good_light, "curve": {**good_curve, "splitHighlights": 95}, "neutral": False}),
            snapshot(develop={"light": good_light, "curve": {k: v for k, v in good_curve.items() if k != "darks"}, "neutral": False}),
            snapshot(develop={"light": good_light, "curve": {**good_curve, "master": [[0, 0], [1.2, 1]]}, "neutral": False}),
            snapshot(develop={"light": good_light, "curve": {**good_curve, "luma": []}, "neutral": False}),
            snapshot(develop={"light": good_light, "grading": {**good_grading, "shadowsHue": 361}, "neutral": False}),
            snapshot(develop={"light": good_light, "detail": {"sharpen": 151, "sharpenMasking": 0, "nrLuminance": 0, "nrDetail": 50, "nrColor": 0, "nrColorDetail": 50, "nrColorSmoothness": 50}, "neutral": False}),
            snapshot(develop={"light": good_light, "detail": {"sharpen": 40}, "neutral": False}),
            snapshot(develop={"light": good_light, "detail": {"sharpen": 40, "sharpenMasking": 0, "nrLuminance": 0, "nrDetail": 50, "nrColor": 0, "nrColorDetail": 50, "nrColorSmoothness": 50, "sharpenRadius": 1}, "neutral": False}),
            snapshot(develop={"light": good_light, "grading": {**good_grading, "midtonesSat": -1}, "neutral": False}),
            snapshot(develop={"light": good_light, "grading": {k: v for k, v in good_grading.items() if k != "blending"}, "neutral": False}),
            snapshot(develop={"light": good_light, "grading": {**good_grading, "shadows": {"hue": 0}}, "neutral": False}),
        ]
        for state in bad:
            with self.subTest(develop=state["develop"]):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.write_snapshot(self.window, state)

    def test_develop_history_is_bounded_and_strict(self) -> None:
        light = {"exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0, "whites": 0, "blacks": 0}
        steps = [{"label": "Open", "kind": "selection"}, {"label": "Exposure", "kind": "develop"}]

        def dev(**history):
            return snapshot(develop={"light": light, "neutral": True, "history": {"at": 1, "first": 0, "steps": steps, **history}})

        for state in (dev(), dev(at=0), dev(first=40, at=41), dev(steps=[{"label": "", "kind": "selection"}], at=0)):
            self.store.write_snapshot(self.window, state)
        row = self.store.list_snapshots(self.window)[0]
        self.assertEqual(row["state"]["develop"]["history"]["at"], 0)
        for state in (
            dev(at=2), dev(at=-1), dev(first=5, at=4), dev(steps=[]),
            dev(steps=[{"label": "x", "kind": "mask"}]), dev(steps=[{"label": "x" * 81, "kind": "develop"}]),
            dev(steps=[{"label": "x", "kind": "develop", "path": "C:/x"}]),
            dev(steps=[{"label": "s", "kind": "selection"}] * 62, at=0),
            dev(extra=1),
        ):
            with self.subTest(history=json.dumps(state["develop"]["history"])[:100]):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.write_snapshot(self.window, state)

    def test_view_is_stored_only_for_a_pending_view_action(self) -> None:
        jpeg = "data:image/jpeg;base64," + "QUJD" * 10
        record = self.store.enqueue_action(self.window, "view_edit", {"edge": 512})
        self.store.put_view(self.window, record["action_id"], jpeg, 512, 300)
        self.assertEqual(self.store.consume_view(self.window, record["action_id"])["data_url"], jpeg)
        self.assertIsNone(self.store.consume_view(self.window, record["action_id"]))
        late = self.store.enqueue_action(self.window, "view_edit", {})
        self.store.put_view(self.window, late["action_id"], jpeg, 512, 300)
        self.store.withdraw_action(self.window, late["action_id"])
        self.assertIsNone(self.store.consume_view(self.window, late["action_id"]))
        other = self.store.enqueue_action(self.window, "set_seed", {"seed": 1})
        bad = [
            (other["action_id"], jpeg, 512, 300),
            ("act_" + "0" * 32, jpeg, 512, 300),
        ]
        fresh = self.store.enqueue_action(self.window, "view_edit", {})
        bad += [
            (fresh["action_id"], "data:image/png;base64,QUJD", 512, 300),
            (fresh["action_id"], "data:image/jpeg;base64,QU JD", 512, 300),
            (fresh["action_id"], "data:image/jpeg;base64," + "A" * self.bridge.VIEW_MAX_CHARS, 512, 300),
            (fresh["action_id"], jpeg, 0, 300),
            (fresh["action_id"], jpeg, 512, 4096),
            (fresh["action_id"], jpeg, True, 300),
        ]
        for action_id, data_url, width, height in bad:
            with self.subTest(data_url=data_url[:40], width=width):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.put_view(self.window, action_id, data_url, width, height)

    def test_set_develop_returns_only_the_groups_it_was_given(self) -> None:
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_develop", {"light": {"exposure": 1}}), {"light": {"exposure": 1.0}})
        self.assertEqual(v("set_develop", {"color": {"temp": -20, "vibrance": 40}}), {"color": {"temp": -20.0, "vibrance": 40.0}})
        self.assertEqual(v("set_develop", {"color": {"tint": 5}, "light": {"shadows": 10}}), {"light": {"shadows": 10.0}, "color": {"tint": 5.0}})
        self.assertEqual(v("set_develop", {"effects": {"clarity": 30, "grainSize": 80}}), {"effects": {"clarity": 30.0, "grainSize": 80.0}})
        self.assertEqual(v("set_develop", {"curve": {"lights": -30, "splitMid": 60}}), {"curve": {"lights": -30.0, "splitMid": 60.0}})
        self.assertEqual(v("set_develop", {"curve": {"master": [[0, 0], [0.25, 0.2], [1, 1]], "red": []}}),
                         {"curve": {"master": [[0.0, 0.0], [0.25, 0.2], [1.0, 1.0]], "red": []}})
        self.assertEqual(v("set_develop", {"grading": {"shadowsSat": 40, "shadowsHue": 200}}), {"grading": {"shadowsSat": 40.0, "shadowsHue": 200.0}})
        self.assertEqual(v("set_develop", {"detail": {"sharpen": 60}}), {"detail": {"sharpen": 60.0}})
        self.assertEqual(v("set_develop", {"mixer": {"orangeSat": -20, "blueLum": 100}}), {"mixer": {"orangeSat": -20.0, "blueLum": 100.0}})
        self.assertEqual(v("set_develop_white_balance", {"x": 1, "y": 0}), {"x": 1.0, "y": 0.0})
        self.assertEqual(v("set_develop_white_balance", {"mode": "auto"}), {"mode": "auto"})
        self.assertEqual(v("set_develop_white_balance", {"picking": False}), {"picking": False})
        self.assertEqual(v("set_develop_preset", {"op": "apply", "name": "Warm look"}), {"op": "apply", "name": "Warm look"})
        self.assertEqual(v("set_develop_preset", {"op": "copy"}), {"op": "copy"})
        self.assertEqual(v("targeted_adjust", {"group": "curve", "x": 0.25, "y": 1, "amount": -40, "channel": "red"}), {"group": "curve", "x": 0.25, "y": 1.0, "amount": -40.0, "channel": "red"})
        self.assertEqual(v("targeted_adjust", {"group": "curve", "x": 0, "y": 0.5, "amount": 30}), {"group": "curve", "x": 0.0, "y": 0.5, "amount": 30.0})
        self.assertEqual(v("targeted_adjust", {"group": "mixer", "x": 0.5, "y": 0.2, "amount": 60, "property": "saturation"}), {"group": "mixer", "x": 0.5, "y": 0.2, "amount": 60.0, "property": "saturation"})
        self.assertEqual(v("set_develop_preset", {"op": "preview", "name": "Warm look"}), {"op": "preview", "name": "Warm look"})
        self.assertEqual(v("set_develop_preset", {"op": "preview_end"}), {"op": "preview_end"})
        self.assertEqual(v("set_develop_preset", {"op": "export"}), {"op": "export"})
        self.assertEqual(v("set_develop_preset", {"op": "export", "names": ["Warm", "Cool"]}), {"op": "export", "names": ["Warm", "Cool"]})
        self.assertEqual(v("set_develop_preset", {"op": "import", "file": "{\"schema\": 1}"}), {"op": "import", "file": "{\"schema\": 1}"})
        self.assertEqual(v("set_develop_preset", {"op": "copy", "groups": ["effects", "light"]}), {"op": "copy", "groups": ["light", "effects"]})

    def test_set_edit_crop_takes_angle_straighten_rotate_and_flip(self) -> None:
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_edit_crop", {"angle": -3.25}), {"angle": -3.25})
        self.assertEqual(v("set_edit_crop", {"rotate": "right", "flip": "horizontal"}), {"rotate": "right", "flip": "horizontal"})
        self.assertEqual(v("set_edit_crop", {"straighten": {"x0": 0.1, "y0": 0.5, "x1": 0.9, "y1": 0.45}}), {"straighten": {"x0": 0.1, "y0": 0.5, "x1": 0.9, "y1": 0.45}})
        self.assertEqual(v("set_edit_crop", {"crop": None, "angle": 0}), {"crop": None, "angle": 0.0})
        self.assertEqual(v("set_edit_crop", {"size": {"w": 320, "h": 240}}), {"size": {"w": 320, "h": 240}})
        for bad in ({"size": {"w": 0, "h": 10}}, {"size": {"w": 10.5, "h": 10}}, {"size": {"w": 10}}, {"size": {"w": 10, "h": 10, "x": 1}}, {"size": "320x240"}):
            with self.subTest(size=bad), self.assertRaises(self.bridge.ImageBridgeValidationError):
                v("set_edit_crop", bad)
        for bad in ({}, {"angle": 45.5}, {"angle": "2"}, {"rotate": "up"}, {"rotate": 90}, {"flip": "both"}, {"straighten": {"x0": 0.2, "y0": 0.2, "x1": 0.2, "y1": 0.2}},
                    {"straighten": {"x0": 0, "y0": 0, "x1": 1.5, "y1": 0}}, {"straighten": {"x0": 0, "y0": 0, "x1": 1}}, {"zoom": 2}):
            with self.subTest(bad=bad), self.assertRaises(self.bridge.ImageBridgeValidationError):
                v("set_edit_crop", bad)
        good = {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8, "angle": 4.5, "rot": 1, "flip": True, "px": {"x": 40, "y": 60, "w": 320, "h": 480}}
        self.bridge._crop(good, "develop.crop", state=True)
        for bad in ({**good, "angle": 46}, {**good, "rot": 4}, {**good, "flip": 1}, {**good, "turn": 1}):
            with self.subTest(state=bad), self.assertRaises(self.bridge.ImageBridgeValidationError):
                self.bridge._crop(bad, "develop.crop", state=True)
        self.assertEqual(v("auto_tone", {}), {})
        self.assertEqual(v("auto_tone", {"sliders": ["whites", "exposure"]}), {"sliders": ["exposure", "whites"]})

    def test_action_payload_validation_is_strict(self) -> None:
        good = [
            ("select_tile", {"axis": "style", "key": "example_style"}),
            ("clear_axis", {"axis": "lora"}),
            ("set_intent", {"text": ""}),
            ("set_manual_prompt", {"text": "hand written"}),
            ("set_mode", {"mode": "manual"}),
            ("set_sampling", {"profile": "raw", "steps": 40, "cfg": 3.5, "negative": "blurry"}),
            ("set_lora_strength", {"file": LORA, "strength": 1.2}),
            ("set_seed", {"seed": 7}),
            ("set_seed_mode", {"mode": "increment"}),
            ("set_size", {"format": "16:9", "mp": 1.5}),
            ("set_size", {"width": 1344, "height": 768, "aspect_lock": True}),
            ("set_size", {"swap": True, "batch": 4}),
            ("generate", {}),
            ("keep", {"name": "Pear"}),
            ("keep", {"name": "Pear", "job_id": JOB}),
            ("vary", {"variable": "cfg", "values": [1, 2, 3.5]}),
            ("vary", {"variable": "axis:style", "values": ["pixel", "example_style"]}),
            ("vary", {"variable": "lora:example_style", "values": [0.5, 1]}),
            ("vary_stop", {}),
            ("restore", {"revision_id": REV}),
            ("open_result", {"job_id": JOB}),
            ("start_fresh", {}),
            ("set_develop", {"light": {"exposure": 0.5}}),
            ("set_develop", {"light": {"exposure": -5, "contrast": 100, "highlights": -100, "shadows": 40, "whites": 0, "blacks": -20}}),
            ("set_develop", {"color": {"temp": 60}}),
            ("set_develop", {"color": {"temp": -100, "tint": 100, "vibrance": -100, "saturation": 100}}),
            ("set_develop", {"light": {"exposure": 0.3}, "color": {"saturation": -15}}),
            ("set_develop", {"effects": {"texture": -100, "dehaze": 100, "vignette": -100, "vigRoundness": 100, "grain": 100}}),
            ("reset_develop", {}),
            ("reset_develop", {"group": "curve"}),
            ("set_develop_before", {"on": True}),
            ("set_develop_before", {"on": False}),
            ("set_develop_group", {"group": "detail", "on": False}),
            ("set_develop_group", {"group": "light", "on": True}),
            ("set_develop_clipping", {"highlights": True}),
            ("set_develop_clipping", {"shadows": False, "highlights": False}),
            ("set_develop_white_balance", {"mode": "as_shot"}),
            ("set_develop_white_balance", {"mode": "auto"}),
            ("set_develop_white_balance", {"mode": "daylight"}),
            ("set_develop_white_balance", {"mode": "cloudy"}),
            ("set_develop_white_balance", {"mode": "shade"}),
            ("set_develop_white_balance", {"mode": "flash"}),
            ("set_develop_white_balance", {"x": 0, "y": 1}),
            ("set_develop_white_balance", {"x": 0.2, "y": 0.3, "w": 0.5, "h": 0.7}),
            ("set_develop_white_balance", {"picking": True}),
            ("auto_tone", {}),
            ("auto_tone", {"sliders": ["shadows"]}),
            ("set_develop_preset", {"op": "copy"}),
            ("set_develop_preset", {"op": "paste"}),
            ("set_develop_preset", {"op": "save", "name": "Warm look"}),
            ("set_develop_preset", {"op": "apply", "name": "x" * 40}),
            ("set_develop_preset", {"op": "delete", "name": "Cool"}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": 0.5, "amount": 255}),
            ("targeted_adjust", {"group": "curve", "x": 1, "y": 0, "amount": -255, "channel": "blue"}),
            ("targeted_adjust", {"group": "mixer", "x": 0.4, "y": 0.6, "amount": -12.5}),
            ("targeted_adjust", {"group": "mixer", "x": 0.4, "y": 0.6, "amount": 10, "property": "luminance"}),
            ("set_develop_preset", {"op": "copy", "groups": ["light", "color", "mixer", "grading", "curve", "detail", "effects"]}),
            ("set_develop_masks", {"masks": []}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "radial", "c": [0.5, 0.4], "rx": 0.2, "ry": 0.3}], "local": {"exposure": 0.5}}]}),
            ("set_develop_masks", {"masks": [{"id": 3, "name": "Sky", "on": True, "invert": False, "amount": 150, "local": {"temp": -20, "dehaze": 30},
                                              "components": [{"kind": "linear", "a": [0.5, -0.1], "b": [0.5, 0.6]}, {"kind": "radial", "op": "subtract", "invert": True, "c": [0.2, 0.2], "rx": 0.1, "ry": 0.1, "angle": 30, "feather": 80}]}]}),
            ("set_develop_masks", {"masks": [{"refine": 40, "components": [{"kind": "subject", "grow": 40, "edge": -30}, {"kind": "sky", "op": "subtract"}, {"kind": "background", "invert": True}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "points": [{"x": 0.5, "y": 0.4}, {"x": 0.6, "y": 0.4, "label": 0}]}, {"kind": "object", "op": "intersect", "box": [0.1, 0.1, 0.5, 0.5], "edge": 100}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "words", "text": "the red car"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2], [0.4, 0.2]], "size": 20, "feather": 50, "flow": 60, "density": 80, "mode": "add"}, {"points": [[0.2, 0.2]], "mode": "erase"}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "radial", "c": [0.5, 0.5], "rx": 0.2, "ry": 0.2}, {"kind": "brush", "op": "subtract", "strokes": []}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "luminance"}, {"kind": "luminance", "op": "intersect", "range": [0.2, 0.4], "smooth": 0}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "color", "samples": [{"x": 0.1, "y": 0.2}, {"x": 0.3, "y": 0.3, "w": 0.2, "h": 0.1}], "refine": 80}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "depth"}, {"kind": "depth", "op": "subtract", "range": [0.8, 1], "smooth": 40}]}]}),
            ("set_develop_masks", {"select": {"id": 2, "component": 1}}),
            ("set_develop_masks", {"pins": False}),
            ("set_develop_masks", {"overlay": {"mode": "bw", "colour": "cyan", "opacity": 70}}),
            ("set_develop_masks", {"overlay": {"show": False}}),
            ("set_develop_masks", {"masks": [], "select": {"id": 1}, "pins": True}),
            ("set_edit_mode", {"mode": "adjust"}),
            ("set_edit_mode", {"mode": "generate"}),
            ("set_edit_mode", {"mode": "crop"}),
            ("set_edit_crop", {"crop": {"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.5}}),
            ("set_edit_crop", {"crop": None}),
            ("generate_edit", {"operation": "fill", "prompt": "green grass"}),
            ("generate_edit", {"operation": "replace", "prompt": "a glass of wine", "target": "the cup", "variants": 4, "seed": 7}),
            ("generate_edit", {"operation": "remove"}),
            ("generate_edit", {"operation": "fill", "prompt": "a beach at dusk", "mask": 2}),
            ("generate_edit", {"operation": "restyle", "prompt": "a loose watercolour painting", "mask": "all"}),
            ("generate_edit", {"operation": "relight", "prompt": "warm golden light coming from the left", "mask": "all", "model": "flux2-klein"}),
            ("generate_edit", {"operation": "remove", "model": "flux3-klein"}),
            ("generate_edit", {"operation": "fill", "prompt": "grass", "model": "flux2-klein"}),
            ("generate_edit", {"operation": "fill", "prompt": "grass", "model": "qwen-image-2.1"}),
            ("generate_edit", {"operation": "relight", "mask": "all"}),
            ("generate_edit", {"operation": "relight", "mask": "all", "live": False, "prompt": "cool blue light coming from behind"}),
            ("set_edit_light", {"tone": "cool blue", "from": "from behind"}),
            ("set_edit_light", {"x": -0.4, "y": 0.6, "behind": True, "strength": 1.4, "softness": 0.3, "contrast": 2.5, "fill": 0.1, "live": True}),
            ("set_edit_light", {"x": 1, "y": -1}),
            ("stop_edit", {}),
            ("accept_edit", {}),
            ("accept_edit", {"name": "Darker"}),
            ("outpaint_edit", {}),
            ("outpaint_edit", {"right": 400}),
            ("outpaint_edit", {"left": 200, "top": 0, "right": 200, "bottom": 100, "prompt": "more of the beach", "variants": 4, "seed": 3, "model": "flux3-klein"}),
            ("outpaint_edit", {"bottom": 50, "prompt": ""}),
            ("accept_outpaint", {}),
            ("accept_outpaint", {"variant": 2, "name": "Wider"}),
            ("discard_outpaint", {}),
            ("set_edit_layer", {"layer": 1, "variant": 3}),
            ("set_edit_layer", {"layer": 2, "on": False, "delete": True}),
            # Remove background (lane generative): the layer mask and its properties.
            ("remove_background", {}),
            ("set_layer_mask", {"layer": 1, "invert": True}),
            ("set_layer_mask", {"layer": 3, "feather": 250, "density": 0}),
            # Stale marker: Regenerate a generative layer from the pixels below it now.
            ("regenerate_layer", {"layer": 2}),
            ("set_edit_mode", {"mode": "masks"}),
            ("edit_undo", {}),
            ("edit_redo", {}),
            ("edit_history_jump", {"at": 0}),
            ("edit_history_jump", {"at": 60}),
            ("view_edit", {}),
            ("view_edit", {"edge": 256}),
            ("view_edit", {"edge": 2048}),
        ]
        for action, payload in good:
            with self.subTest(action=action, payload=payload):
                self.bridge.validate_action_payload(action, payload)
        bad = [
            ("run_comfy", {}),
            ("select_tile", {"axis": "mood", "key": "x"}),
            ("select_tile", {"axis": "style", "key": "Example!"}),
            ("select_tile", {"axis": "style", "key": "x", "extra": 1}),
            ("set_sampling", {}),
            ("set_sampling", {"steps": 0}),
            ("set_sampling", {"steps": 8.5}),
            ("set_sampling", {"cfg": float("inf")}),
            ("set_sampling", {"width": 512}),
            ("set_lora_strength", {"file": LORA, "strength": 3}),
            ("set_seed", {"seed": -1}),
            ("set_seed", {"seed": True}),
            ("set_seed_mode", {"mode": "sometimes"}),
            ("set_seed_mode", {}),
            ("set_size", {}),
            ("set_size", {"format": "wide"}),
            ("set_size", {"mp": 0}),
            ("set_size", {"mp": 99}),
            ("set_size", {"width": 8.5}),
            ("set_size", {"swap": 1}),
            ("set_size", {"depth": 3}),
            ("generate", {"prompt": "sneaky"}),
            ("keep", {"name": "   "}),
            ("vary", {"variable": "cfg", "values": [1]}),
            ("vary", {"variable": "cfg", "values": [1, 2, 3, 4, 5]}),
            ("vary", {"variable": "cfg", "values": [1, 1]}),
            ("vary", {"variable": "width", "values": [1, 2]}),
            ("vary", {"variable": "steps", "values": [1.5, 2]}),
            ("restore", {"revision_id": "rev_1"}),
            ("open_result", {"job_id": "C:/x"}),
            ("set_mode", {"mode": "auto"}),
            ("vary_stop", {"now": True}),
            ("stop_edit", {"now": True}),
            ("accept_edit", {"name": "  "}),
            ("accept_edit", {"name": "x" * 161}),
            ("accept_edit", {"now": True}),
            ("outpaint_edit", {"right": -1}),
            ("outpaint_edit", {"right": 1.5}),
            ("outpaint_edit", {"right": True}),
            ("outpaint_edit", {"right": 40_000}),
            ("outpaint_edit", {"variants": 5}),
            ("outpaint_edit", {"model": "Qwen Image"}),
            ("outpaint_edit", {"canvas": [0, 0, 10, 0]}),
            ("outpaint_edit", {"prompt": "x" * 401}),
            ("accept_outpaint", {"variant": 4}),
            ("accept_outpaint", {"name": " "}),
            ("accept_outpaint", {"now": True}),
            ("discard_outpaint", {"variant": 0}),
            ("set_develop", {}),
            ("set_develop", {"light": {}}),
            ("set_develop", {"light": {"exposure": 5.5}}),
            ("set_develop", {"light": {"contrast": -101}}),
            ("set_develop", {"light": {"saturation": 10}}),
            ("set_develop", {"light": {"exposure": True}}),
            ("set_develop", {"light": {"exposure": float("nan")}}),
            ("set_develop", {"light": {"exposure": 1}, "mask": "m1"}),
            ("set_develop", {"color": {}}),
            ("set_develop", {"color": {"temp": 6500}}),
            ("set_develop", {"color": {"tint": -101}}),
            ("set_develop", {"color": {"vibrance": float("inf")}}),
            ("set_develop", {"color": {"saturation": False}}),
            ("set_develop", {"color": {"exposure": 1}}),
            ("set_develop", {"color": {"hue": 10}}),
            ("set_develop", {"color": "warm"}),
            ("set_develop", {"light": {"exposure": 1}, "color": {}}),
            ("set_develop", {"effects": {}}),
            ("set_develop", {"effects": {"grain": -5}}),
            ("set_develop", {"effects": {"vigFeather": 120}}),
            ("set_develop", {"effects": {"sharpen": 20}}),
            ("set_develop", {"effects": {"clarity": "max"}}),
            ("set_develop", {"curve": {}}),
            ("set_develop", {"curve": {"splitMid": 10}}),
            ("set_develop", {"curve": {"refineSaturation": 101}}),
            ("set_develop", {"curve": {"master": [[0, 0, 1]]}}),
            ("set_develop", {"curve": {"master": [[0, -0.1], [1, 1]]}}),
            ("set_develop", {"curve": {"master": [[i / 16, i / 16] for i in range(17)]}}),
            ("set_develop", {"curve": {"master": "s-curve"}}),
            ("set_develop", {"curve": {"luma": [[0, 0], [1, 1]]}}),
            ("set_develop", {"grading": {}}),
            ("set_develop", {"mixer": {"redHue": 101}}),
            ("set_develop", {"mixer": {"cyanSat": 10}}),
            ("set_develop", {"mixer": {"red": {"hue": 10}}}),
            ("set_develop", {"detail": {"sharpen": -1}}),
            ("set_develop", {"detail": {"sharpenMasking": 101}}),
            ("set_develop", {"detail": {"nrColorSmoothness": -1}}),
            ("set_develop", {"detail": {"radius": 1}}),
            ("set_develop", {"grading": {"globalHue": 400}}),
            ("set_develop", {"grading": {"blending": -1}}),
            ("set_develop", {"grading": {"shadows": {"sat": 20}}}),
            ("reset_develop", {"light": {}}),
            ("reset_develop", {"group": "masks"}),
            ("reset_develop", {"group": "light", "x": 1}),
            ("set_develop_before", {}),
            ("set_develop_group", {"group": "masks", "on": False}),
            ("set_develop_group", {"group": "light"}),
            ("set_develop_group", {"group": "light", "on": 0}),
            ("set_develop_clipping", {}),
            ("set_develop_clipping", {"midtones": True}),
            ("set_develop_clipping", {"shadows": "yes"}),
            ("set_develop_white_balance", {}),
            ("set_develop_white_balance", {"mode": "custom"}),
            ("set_develop_white_balance", {"mode": "tungsten"}),
            ("set_develop_white_balance", {"mode": "Daylight"}),
            ("set_develop_white_balance", {"mode": "auto", "x": 0.5, "y": 0.5}),
            ("set_develop_white_balance", {"x": 0.5}),
            ("set_develop_white_balance", {"x": 1.5, "y": 0.5}),
            ("set_develop_white_balance", {"x": 0.5, "y": 0.5, "w": 0.2}),
            ("set_develop_white_balance", {"x": 0.9, "y": 0.5, "w": 0.2, "h": 0.1}),
            ("set_develop_white_balance", {"x": 0.5, "y": 0.5, "w": 0, "h": 0.1}),
            ("set_develop_white_balance", {"x": True, "y": 0.5}),
            ("set_develop_white_balance", {"picking": 1}),
            ("set_develop_white_balance", {"temp": 10}),
            ("auto_tone", {"sliders": []}),
            ("auto_tone", {"sliders": "exposure"}),
            ("auto_tone", {"sliders": ["gamma"]}),
            ("auto_tone", {"sliders": ["exposure", "exposure"]}),
            ("auto_tone", {"sliders": [1]}),
            ("auto_tone", {"mode": "auto"}),
            ("set_develop_preset", {}),
            ("set_develop_preset", {"op": "rename", "name": "a"}),
            ("set_develop_preset", {"op": "copy", "name": "a"}),
            ("set_develop_preset", {"op": "save"}),
            ("set_develop_preset", {"op": "apply", "name": ""}),
            ("set_develop_preset", {"op": "apply", "name": "   "}),
            ("set_develop_preset", {"op": "apply", "name": " Warm"}),
            ("set_develop_preset", {"op": "apply", "name": "a  b"}),
            ("set_develop_preset", {"op": "save", "name": "x" * 41}),
            ("set_develop_preset", {"op": "save", "name": 3}),
            ("set_develop_preset", {"op": "save", "name": "a", "groups": ["light"]}),
            ("targeted_adjust", {}),
            ("targeted_adjust", {"group": "light", "x": 0.5, "y": 0.5, "amount": 10}),
            ("targeted_adjust", {"group": "curve", "x": 1.2, "y": 0.5, "amount": 10}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": -0.1, "amount": 10}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": 0.5, "amount": 256}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": 0.5, "amount": True}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": 0.5}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": 0.5, "amount": 10, "channel": "luma"}),
            ("targeted_adjust", {"group": "curve", "x": 0.5, "y": 0.5, "amount": 10, "property": "hue"}),
            ("targeted_adjust", {"group": "mixer", "x": 0.5, "y": 0.5, "amount": 10, "channel": "red"}),
            ("targeted_adjust", {"group": "mixer", "x": 0.5, "y": 0.5, "amount": 10, "property": "sat"}),
            ("targeted_adjust", {"group": "grading", "x": 0.5, "y": 0.5, "amount": 10}),
            ("set_develop_preset", {"op": "copy", "groups": []}),
            ("set_develop_preset", {"op": "copy", "groups": ["light", "light"]}),
            ("set_develop_preset", {"op": "copy", "groups": ["masks"]}),
            ("set_develop_preset", {"op": "copy", "groups": "light"}),
            ("set_develop_preset", {"op": "paste", "groups": ["light"]}),
            ("set_develop_preset", {"op": "preview"}),
            ("set_develop_preset", {"op": "import"}),
            ("set_develop_preset", {"op": "import", "file": ""}),
            ("set_develop_preset", {"op": "import", "file": "x" * 524_289}),
            ("set_develop_preset", {"op": "import", "file": 3}),
            ("set_develop_preset", {"op": "import", "file": "{}", "name": "a"}),
            ("set_develop_preset", {"op": "export", "names": []}),
            ("set_develop_preset", {"op": "export", "names": ["a", "a"]}),
            ("set_develop_preset", {"op": "export", "names": "a"}),
            ("set_develop_preset", {"op": "export", "name": "a"}),
            ("set_develop_preset", {"op": "apply", "name": "a", "file": "{}"}),
            ("set_develop_preset", {"op": "copy", "names": ["a"]}),
            ("set_develop_preset", {"op": "preview", "name": ""}),
            ("set_develop_preset", {"op": "preview_end", "name": "Warm"}),
            ("set_develop_preset", {"op": "preview", "name": "Warm", "groups": ["light"]}),
            ("set_develop_masks", {}),
            ("set_edit_mode", {"mode": "rotate"}),
            ("set_edit_crop", {}),
            ("set_edit_crop", {"crop": {"x": 0.8, "y": 0, "w": 0.5, "h": 0.5}}),
            ("set_edit_crop", {"crop": {"x": 0, "y": 0, "w": 0.001, "h": 0.5}}),
            ("set_edit_crop", {"crop": {"x": 0, "y": 0, "w": 1, "h": 1, "px": {}}}),
            ("generate_edit", {}),
            ("generate_edit", {"operation": "outpaint", "prompt": "x"}),
            ("generate_edit", {"operation": "fill"}),
            ("generate_edit", {"operation": "fill", "live": True}),
            ("generate_edit", {"operation": "relight", "live": "yes"}),
            ("set_edit_light", {}),
            ("set_edit_light", {"tone": "red"}),
            ("set_edit_light", {"from": "left"}),
            ("set_edit_light", {"x": 1.5}),
            ("set_edit_light", {"strength": 3}),
            ("set_edit_light", {"contrast": 0.2}),
            ("set_edit_light", {"behind": 1}),
            ("set_edit_light", {"color": "red"}),
            ("generate_edit", {"operation": "relight", "prompt": "  "}),
            ("generate_edit", {"operation": "remove", "model": "krea9"}),  # Changed by w24-krea: krea2 (Krea 2 Edit) is a model now; an unknown family is still refused
            ("generate_edit", {"operation": "remove", "model": {"family": "flux3-klein"}}),
            ("generate_edit", {"operation": "fill", "prompt": "  "}),
            ("generate_edit", {"operation": "remove", "variants": 5}),
            ("generate_edit", {"operation": "remove", "mask": "x"}),
            ("generate_edit", {"operation": "remove", "mask": 0}),
            ("generate_edit", {"operation": "restyle"}),
            ("generate_edit", {"operation": "restyle", "prompt": "ink", "mask": "every"}),
            ("set_edit_layer", {"layer": 1}),
            ("set_edit_layer", {"layer": 0, "on": True}),
            ("set_edit_layer", {"layer": 1, "variant": 4}),
            ("remove_background", {"mask": 1}),
            ("regenerate_layer", {}),
            ("regenerate_layer", {"layer": 0}),
            ("regenerate_layer", {"layer": "2"}),
            ("regenerate_layer", {"layer": 2, "seed": 3}),
            ("set_layer_mask", {"layer": 1}),
            ("set_layer_mask", {"invert": True}),
            ("set_layer_mask", {"layer": 1, "feather": 251}),
            ("set_layer_mask", {"layer": 1, "density": 101}),
            ("set_layer_mask", {"layer": 1, "density": -1}),
            ("set_layer_mask", {"layer": 1, "invert": "yes"}),
            ("set_layer_mask", {"layer": 0, "invert": True}),
            ("set_develop_masks", {"masks": {}}),
            ("set_develop_masks", {"masks": [{}]}),
            ("set_develop_masks", {"masks": [{"components": []}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "radial", "c": [0.5, 0.5], "rx": 0.2}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "radial", "c": [0.5, 0.5], "rx": 0, "ry": 0.2}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "linear", "a": [0.5, 3], "b": [0.5, 0.5]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "linear", "a": [0, 0], "b": [1, 1], "op": "xor"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "linear", "a": [0, 0], "b": [1, 1]}], "local": {"exposure": 5}}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "linear", "a": [0, 0], "b": [1, 1]}], "local": {"vignette": 5}}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "linear", "a": [0, 0], "b": [1, 1]}], "amount": 201}]}),
            ("set_develop_masks", {"masks": [{"id": 2, "components": [{"kind": "linear", "a": [0, 0], "b": [1, 1]}]}, {"id": 2, "components": [{"kind": "linear", "a": [0, 0], "b": [1, 1]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "linear", "a": [0, 0], "b": [1, 1]}]}] * 9}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "subject", "seg": "a" * 64}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "subject", "status": "found"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "sky", "edge": 101}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "sky", "grow": -101}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "subject"}], "refine": -1}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "points": [], "box": [0, 0, 1, 1]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "points": []}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "points": [{"x": 0.5, "y": 0.5, "label": 0}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "points": [{"x": 1.5, "y": 0.5}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "points": [{"x": 0.5, "y": 0.5}] * 17}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "box": [0.8, 0, 0.5, 0.5]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "object", "box": [0, 0, 0.001, 0.5]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "words", "text": "   "}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "words", "text": "x" * 121}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "words"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush"}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": []}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "luminance", "range": [0.6, 0.4]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "luminance", "range": [0.2, 1.2]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "luminance", "range": [0.2]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "luminance", "smooth": 101}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "luminance", "strokes": []}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "color", "samples": []}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "depth", "range": [0.5, 0.2]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "depth", "status": "ready"}]}]}),
            ("set_develop_masks", {"select": {"id": 0}}),
            ("set_develop_masks", {"select": {"id": 1, "component": 8}}),
            ("set_develop_masks", {"select": {"component": 1}}),
            ("set_develop_masks", {"pins": "yes"}),
            ("set_develop_masks", {"overlay": {}}),
            ("set_develop_masks", {"overlay": {"mode": "sepia"}}),
            ("set_develop_masks", {"overlay": {"colour": "orange"}}),
            ("set_develop_masks", {"overlay": {"opacity": 101}}),
            ("set_develop_masks", {"overlay": {"blend": "multiply"}}),
            ("set_develop_masks", {"masks": [], "show": True}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "depth", "samples": []}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "color", "samples": [{"x": 0.1, "y": 0.2}] * 6}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "color", "samples": [{"x": 0.9, "y": 0.2, "w": 0.2}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "color", "samples": [{"x": 0.1}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "color", "samples": [{"x": 0.1, "y": 0.1}], "refine": -1}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2]], "size": 0}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2]], "flow": 101}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2]], "mode": "paint"}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[2, 0.2]]}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2]], "pressure": [1]}]}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2]]}] * 101}]}]}),
            ("set_develop_masks", {"masks": [{"components": [{"kind": "brush", "strokes": [{"points": [[0.1, 0.2]] * 1001}]}]}]}),
            ("set_develop_before", {"on": 1}),
            ("set_edit_mode", {}),
            ("set_edit_mode", {"mode": "Adjust"}),
            ("edit_undo", {"steps": 2}),
            ("edit_history_jump", {}),
            ("edit_history_jump", {"at": -1}),
            ("edit_history_jump", {"at": 1.5}),
            ("edit_history_jump", {"at": True}),
            ("view_edit", {"edge": 255}),
            ("view_edit", {"edge": 4096}),
            ("view_edit", {"edge": 512, "format": "png"}),
        ]
        for action, payload in bad:
            with self.subTest(action=action, payload=payload):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.bridge.validate_action_payload(action, payload)

    def test_relight_stage_1b_lights(self) -> None:
        """Up to three lights: light 1..3 addresses one, add / remove / on, and the state lists every light."""
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_edit_light", {"add": True}), {"add": True})
        self.assertEqual(v("set_edit_light", {"light": 2, "remove": True}), {"light": 2, "remove": True})
        self.assertEqual(v("set_edit_light", {"light": 3, "on": False, "strength": 0.5}), {"light": 3, "on": False, "strength": 0.5})
        for bad in ({"light": 4}, {"light": 0}, {"light": 1.5}, {"add": False}, {"remove": 1}, {"add": True, "remove": True},
                    {"add": True, "light": 2}, {"remove": True, "tone": "cool blue"}, {"on": "yes"}):
            with self.subTest(payload=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    v("set_edit_light", bad)
        row = {k: GOOD_LIGHT[k] for k in ("tone", "from", "x", "y", "behind", "strength", "softness")}
        good = {**GOOD_LIGHT, "on": True, "selected": 2, "lights": [{**row, "on": True}, {**row, "tone": "neutral white", "on": False}]}
        neutral = {"exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0, "whites": 0, "blacks": 0}
        state = lambda light: snapshot(develop={"light": neutral, "neutral": True, "mode": "generate", "generative": {"layers": [], "job": None, "operation": "relight", "light": light}})
        self.store.write_snapshot(self.window, state(good))
        self.assertEqual(self.store.list_snapshots(self.window)[0]["state"]["develop"]["generative"]["light"]["lights"][1]["on"], False)
        for bad in ({**good, "lights": []}, {**good, "lights": [{**row, "on": True}] * 4}, {**good, "selected": 3},
                    {**good, "lights": [{**row, "on": True, "contrast": 2}]}, {**good, "lights": [{**row}]},
                    {k: x for k, x in good.items() if k != "selected"}, {**good, "lights": [{**row, "tone": "red", "on": True}]}):
            with self.subTest(light=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.write_snapshot(self.window, state(bad))

    def test_relight_free_light_colour(self) -> None:
        """A light's colour: one of tone (preset), color (#rrggbb) or kelvin (1700..12000); the state says tone custom."""
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_edit_light", {"light": 2, "color": "#FFA040"}), {"light": 2, "color": "#ffa040"})
        self.assertEqual(v("set_edit_light", {"kelvin": 3200}), {"kelvin": 3200})
        for bad in ({"color": "red"}, {"color": "#ffa04"}, {"color": "C:/x"}, {"kelvin": 1000}, {"kelvin": 20000}, {"kelvin": 3200.5},
                    {"kelvin": 3200, "color": "#ffffff"}, {"tone": "cool blue", "kelvin": 3200}):
            with self.subTest(payload=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    v("set_edit_light", bad)
        row = {k: GOOD_LIGHT[k] for k in ("from", "x", "y", "behind", "strength", "softness")}
        good = {**GOOD_LIGHT, "tone": "custom", "color": "#ffb46b", "kelvin": 3200, "on": True, "selected": 1,
                "lights": [{**row, "tone": "custom", "color": "#ffb46b", "kelvin": 3200, "on": True}, {**row, "tone": "cool blue", "color": "#c1dbff", "kelvin": None, "on": True}]}
        neutral = {"exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0, "whites": 0, "blacks": 0}
        state = lambda light: snapshot(develop={"light": neutral, "neutral": True, "mode": "generate", "generative": {"layers": [], "job": None, "operation": "relight", "light": light}})
        self.store.write_snapshot(self.window, state(good))
        for bad in ({**good, "color": "orange"}, {**good, "kelvin": 900}, {**good, "lights": [{**good["lights"][0], "color": "#12"}]}, {**good, "tone": "amber"}):
            with self.subTest(light=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.write_snapshot(self.window, state(bad))

    def test_relight_shadows_from_depth(self) -> None:
        """Shadows: a scene control 0..1 in set_edit_light and the state (optional there: earlier snapshots stay valid)."""
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_edit_light", {"shadows": 0.8}), {"shadows": 0.8})
        self.assertEqual(v("set_edit_light", {"shadows": 0, "light": 2, "softness": 0.6}), {"shadows": 0, "light": 2, "softness": 0.6})
        for bad in ({"shadows": -0.1}, {"shadows": 1.5}, {"shadows": "dark"}, {"shadows": True}):
            with self.subTest(payload=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    v("set_edit_light", bad)
        neutral = {"exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0, "whites": 0, "blacks": 0}
        state = lambda light: snapshot(develop={"light": neutral, "neutral": True, "mode": "generate", "generative": {"layers": [], "job": None, "operation": "relight", "light": light}})
        self.store.write_snapshot(self.window, state({**GOOD_LIGHT, "shadows": 0.6}))
        self.store.write_snapshot(self.window, state(dict(GOOD_LIGHT)))
        with self.assertRaises(self.bridge.ImageBridgeValidationError):
            self.store.write_snapshot(self.window, state({**GOOD_LIGHT, "shadows": 2}))

    def test_relight_background_share(self) -> None:
        """Background: the light's share on the background, a scene control 0..1 (optional in the state)."""
        v = self.bridge.validate_action_payload
        self.assertEqual(v("set_edit_light", {"background": 0}), {"background": 0})
        self.assertEqual(v("set_edit_light", {"background": 0.35, "shadows": 0.6}), {"background": 0.35, "shadows": 0.6})
        for bad in ({"background": -0.01}, {"background": 1.01}, {"background": "half"}, {"background": None}):
            with self.subTest(payload=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    v("set_edit_light", bad)
        neutral = {"exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0, "whites": 0, "blacks": 0}
        state = lambda light: snapshot(develop={"light": neutral, "neutral": True, "mode": "generate", "generative": {"layers": [], "job": None, "operation": "relight", "light": light}})
        self.store.write_snapshot(self.window, state({**GOOD_LIGHT, "shadows": 0.6, "background": 0.25}))
        with self.assertRaises(self.bridge.ImageBridgeValidationError):
            self.store.write_snapshot(self.window, state({**GOOD_LIGHT, "background": 3}))

    def test_action_is_pending_until_ack_then_consumable_once(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        action = self.store.enqueue_action(self.window, "select_tile", {"axis": "lora", "key": "example_style"}, 1, "no-project")
        pending = self.store.pending_actions(self.window, since=action["created_at"] - 0.01)
        self.assertEqual([row["action_id"] for row in pending], [action["action_id"]])
        self.assertIsNone(self.store.consume_ack(self.window, action["action_id"]))
        stored = self.store.ack_action(self.window, action["action_id"], ack())
        self.assertEqual(self.store.pending_actions(self.window), [])
        self.assertEqual(self.store.consume_ack(self.window, action["action_id"]), stored)
        self.assertIsNone(self.store.consume_ack(self.window, action["action_id"]))

    def test_expired_actions_are_dropped_and_since_filters_older(self) -> None:
        now = [100.0]
        store = self.bridge.ImageBridgeStore(Path(self.tmp.name), clock=lambda: now[0])
        old = store.enqueue_action(self.window, "generate", {})
        now[0] = 105.0
        newer = store.enqueue_action(self.window, "vary_stop", {})
        self.assertEqual([r["action_id"] for r in store.pending_actions(self.window, since=104.0)], [newer["action_id"]])
        now[0] = 112.0
        self.assertEqual([r["action_id"] for r in store.pending_actions(self.window)], [newer["action_id"]])
        self.assertFalse(store._pending_path(self.window, old["action_id"]).exists())

    def test_withdraw_prevents_late_application(self) -> None:
        action = self.store.enqueue_action(self.window, "generate", {})
        self.assertTrue(self.store.withdraw_action(self.window, action["action_id"]))
        self.assertEqual(self.store.pending_actions(self.window), [])
        self.assertFalse(self.store.withdraw_action(self.window, action["action_id"]))

    def test_stale_snapshot_is_not_connected(self) -> None:
        store = self.bridge.ImageBridgeStore(Path(self.tmp.name), clock=lambda: 100.0)
        store.write_snapshot(self.window, snapshot())
        store.clock = lambda: 120.0
        row = store.list_snapshots(max_age_seconds=10)[0]
        self.assertEqual((row["freshness"], row["connected"], row["age_seconds"]), ("stale", False, 20.0))

    def test_ack_validation(self) -> None:
        action = self.store.enqueue_action(self.window, "generate", {})
        for bad in (ack(extra=1), ack(ok="yes"), ack(reason_code="Bad Code"), ack(message="x" * 241),
                    ack(applied={"file": "C:\\Users\\artist\\x.png"}), ack(revision=-1)):
            with self.subTest(ack=bad):
                with self.assertRaises(self.bridge.ImageBridgeValidationError):
                    self.store.ack_action(self.window, action["action_id"], bad)
        self.assertEqual(len(self.store.pending_actions(self.window)), 1)

    def test_corrupt_files_are_skipped_not_fatal(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        other = self.store.state_dir / ("win_" + "2" * 32 + ".json")
        other.write_text("{not json", encoding="utf-8")
        self.assertEqual(len(self.store.list_snapshots()), 1)


class ImageBridgeRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = self.api.image_bridge.ImageBridgeStore(Path(self.tmp.name))
        patcher = mock.patch.object(self.api, "_image_bridge_store", return_value=self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_http_routes_round_trip_and_reject_invalid(self) -> None:
        import httpx
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(self.api.router)
        window = "win_" + "6" * 32

        async def exercise():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                posted = await client.post("/image/bridge/state", json={"window_id": window, "state": snapshot()})
                empty = await client.post("/image/bridge/actions", json={"window_id": window, "since": 0})
                action = self.store.enqueue_action(window, "set_seed", {"seed": 9}, 1, "no-project")
                listed = await client.post("/image/bridge/actions", json={"window_id": window, "since": 0})
                acked = await client.post("/image/bridge/ack", json={"window_id": window, "action_id": action["action_id"], "ack": ack()})
                invalid_state = await client.post("/image/bridge/state", json={"window_id": window, "state": {"path": "C:/x"}})
                invalid_model = await client.post("/image/bridge/actions", json={"window_id": "win_bad", "since": 0})
                invalid_ack = await client.post("/image/bridge/ack", json={"window_id": window, "action_id": action["action_id"], "ack": {"ok": True}})
            return posted, empty, listed, acked, invalid_state, invalid_model, invalid_ack, action

        posted, empty, listed, acked, invalid_state, invalid_model, invalid_ack, action = asyncio.run(exercise())
        self.assertEqual(posted.json()["revision"], 1)
        self.assertEqual(empty.json(), {"ok": True, "actions": []})
        self.assertEqual(listed.json()["actions"][0]["action_id"], action["action_id"])
        self.assertEqual(acked.json()["action_id"], action["action_id"])
        self.assertEqual(self.store.consume_ack(window, action["action_id"])["applied"], {"selected": "example_style"})
        self.assertEqual(invalid_state.json()["reason_code"], "invalid_image_bridge_request")
        self.assertEqual(invalid_model.status_code, 422)
        self.assertEqual(invalid_model.json()["reason_code"], "invalid_image_bridge_request")
        self.assertEqual(invalid_ack.json()["reason_code"], "invalid_image_bridge_request")

    def test_music_bridge_routes_unchanged(self) -> None:
        paths = {route.path for route in self.api.router.routes}
        self.assertTrue({"/music/bridge/state", "/music/bridge/actions", "/music/bridge/ack",
                         "/image/bridge/state", "/image/bridge/actions", "/image/bridge/ack"} <= paths)


class ImageAgentToolTests(unittest.TestCase):
    """Handlers are called directly against a temporary HERMES_HOME."""

    @classmethod
    def setUpClass(cls) -> None:
        load_repository_plugin_api()  # puts hermes-agent (hermes_constants) on sys.path
        cls.agent = _load("artist_agent_studio_image_agent_test", AGENT_PATH)

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"HERMES_HOME": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        start_backend_fresh()
        self.window = "win_" + "9" * 32
        self.store = self.agent._image_bridge_store()
        self.assertEqual(self.store.root, Path(self.tmp.name) / "plugins" / "film-suite" / "image-bridge")

    def call(self, handler, args):
        return json.loads(handler(args))

    def renderer(self, reply):
        """A stand-in pane: polls once like the renderer, applies, acks."""
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                for action in self.store.pending_actions(self.window):
                    self.store.ack_action(self.window, action["action_id"], reply(action))
                time.sleep(0.02)

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(1)))

    def test_register_puts_image_tools_in_their_own_toolset(self) -> None:
        seen = {}

        class Ctx:
            def register_tool(self, **kwargs):
                seen[kwargs["name"]] = kwargs

        self.agent.register(Ctx())
        image = {name: reg for name, reg in seen.items() if reg["toolset"] == "continuo_image"}
        self.assertEqual(set(image), {"continuo_image_state", "continuo_image_catalog", "continuo_image_action"})
        self.assertEqual({reg["toolset"] for reg in image.values()}, {"continuo_image"})
        self.assertEqual({reg["toolset"] for name, reg in seen.items() if name.startswith("continuo_music")}, {"continuo_music", "continuo"})
        # Added route tools are separate, not replacements for the pane bridge.
        self.assertIn("continuo_image_submit", seen)
        self.assertEqual(seen["continuo_image_submit"]["toolset"], "continuo")
        self.assertTrue(seen["continuo_image_submit"]["is_async"])
        self.assertEqual(set(image["continuo_image_action"]["schema"]["parameters"]["properties"]["action"]["enum"]), set(self.agent.image_bridge.ALLOWED_ACTIONS))
        self.assertTrue(all(reg["check_fn"]() for reg in image.values()))

    def test_state_tool_reports_no_pane_then_fresh_then_stale(self) -> None:
        empty = self.call(self.agent._handle_image_state, {})
        self.assertTrue(empty["ok"])
        self.assertEqual(empty["count"], 0)
        self.assertIn("Open the Image workbench pane", empty["note"])
        self.store.write_snapshot(self.window, snapshot())
        fresh = self.call(self.agent._handle_image_state, {})
        self.assertTrue(fresh["has_fresh_window"])
        state = fresh["windows"][0]["state"]
        self.assertEqual(state["selections"]["lora"][0]["key"], "example_style")
        self.assertEqual(state["render_spec"]["steps"], 8)
        self.assertEqual(state["kept"][0]["revision_id"], REV)
        self.assertNotIn(self.tmp.name.replace("\\", "/"), json.dumps(fresh).replace("\\\\", "/"))
        record = json.loads((self.store.state_dir / f"{self.window}.json").read_text(encoding="utf-8"))
        record["observed_at"] -= 30
        (self.store.state_dir / f"{self.window}.json").write_text(json.dumps(record), encoding="utf-8")
        stale = self.call(self.agent._handle_image_state, {"max_age_seconds": 5})
        self.assertFalse(stale["has_fresh_window"])
        # HER-048: a window that stopped reporting is not listed (only live windows).
        self.assertEqual(stale["windows"], [])

    def test_hidden_pane_with_a_15_s_heartbeat_stays_connected_for_the_agent(self) -> None:
        # Weg A1: in event mode a hidden pane beats every 15 s; the agent tools
        # must still see it as connected (default freshness 20 s).
        self.store.write_snapshot(self.window, snapshot())
        path = self.store.state_dir / f"{self.window}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["observed_at"] -= 15
        path.write_text(json.dumps(record), encoding="utf-8")
        state = self.call(self.agent._handle_image_state, {})
        self.assertTrue(state["has_fresh_window"])
        target, problem = self.agent._pick_image_window(self.store, None)
        self.assertIsNone(problem)
        self.assertEqual(target["window_id"], self.window)
        record["observed_at"] -= 10
        path.write_text(json.dumps(record), encoding="utf-8")
        target, problem = self.agent._pick_image_window(self.store, None)
        self.assertEqual(problem["reason_code"], "image_window_unavailable")

    def test_catalog_tool_on_the_public_catalog_lists_nothing(self) -> None:
        everything = self.call(self.agent._handle_image_catalog, {})
        self.assertEqual(everything["count"], len(json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["options"]))
        self.assertEqual(everything["count"], 0)
        self.assertIn("er_sde", everything["sampling"]["samplers"])

    def test_catalog_tool_lists_options_by_axis_and_query(self) -> None:
        from tests.backend.helpers import BUILDER_CATALOG_NAME, private_builder_catalog_or_skip

        catalog, folder = private_builder_catalog_or_skip()
        patcher = mock.patch.object(self.agent, "_IMAGE_CATALOG_PATH", folder / BUILDER_CATALOG_NAME)
        patcher.start()
        self.addCleanup(patcher.stop)
        everything = self.call(self.agent._handle_image_catalog, {})
        self.assertEqual(everything["count"], len(catalog["options"]))
        self.assertIn("er_sde", everything["sampling"]["samplers"])
        loras = self.call(self.agent._handle_image_catalog, {"axis": "lora"})
        self.assertTrue(all(row["axis"] == "lora" for row in loras["options"]))
        # The first LoRA preset of the overlay catalog, read by its role (the preset names are private).
        first_key = next(o["key"] for o in catalog["options"] if o.get("axis") == "lora" and o.get("file"))
        picked = [row for row in loras["options"] if row["key"] == first_key]
        self.assertEqual(len(picked), 1)
        self.assertTrue(picked[0]["lora"]["file"].endswith(".safetensors"))
        self.assertIsInstance(picked[0]["lora"]["default_strength"], float)
        self.assertTrue(picked[0]["has_tile"])
        query = self.call(self.agent._handle_image_catalog, {"query": "nous girl"})
        self.assertTrue(query["count"] >= 2 and all("nous" in (row["label"] + row["group"]).lower() for row in query["options"]))
        self.assertTrue(any(row["written_for_nous_girl"] for row in self.call(self.agent._handle_image_catalog, {"axis": "shot"})["options"]))
        self.assertFalse(self.call(self.agent._handle_image_catalog, {"axis": "mood"})["ok"])
        self.assertNotIn("text", json.dumps(everything["options"][0]).replace("adds_text", ""))

    def test_catalog_tool_reports_the_limits_the_renderer_enforces(self) -> None:
        # The agent read "LoRA max 4", "batch_max 1" and a fixed 1024x1024 while the
        # renderer takes 32 LoRAs, batch 1-8 and any size in bounds (parity review).
        spec_path = Path(self.agent.__file__).with_name("dashboard") / "generation" / "krea2_render_spec.py"
        spec = importlib.util.spec_from_file_location("limits_krea2_render_spec", spec_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sampling = self.call(self.agent._handle_image_catalog, {})["sampling"]
        self.assertEqual(sampling["lora_max"], module.LORA_MAX)
        self.assertEqual(sampling["batch"], {"min": module.V2_BATCH_MIN, "max": module.V2_BATCH_MAX})
        self.assertEqual(sampling["size"], {"min_px": module.V2_SIZE_MIN, "max_px": module.V2_SIZE_MAX,
                                            "step": module.V2_SIZE_STEP, "max_pixels": module.V2_MAX_PIXELS})
        self.assertNotIn("batch_max", sampling)
        notes = " ".join(self.call(self.agent._handle_image_catalog, {})["notes"])
        self.assertNotIn("max 4", notes)
        self.assertIn(f"max {module.LORA_MAX}", notes)

    def test_action_without_a_pane_is_refused(self) -> None:
        result = self.call(self.agent._handle_image_action, {"action": "generate"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason_code"], "image_window_unavailable")

    def test_action_is_ambiguous_with_two_panes(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        self.store.write_snapshot("win_" + "8" * 32, snapshot())
        result = self.call(self.agent._handle_image_action, {"action": "generate"})
        self.assertEqual(result["reason_code"], "image_window_ambiguous")
        self.assertEqual(len(result["windows"]), 2)

    def test_action_returns_renderer_ack(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        seen = []

        def reply(action):
            seen.append(action)
            return ack(applied={"job_id": JOB}, revision=3)

        self.renderer(reply)
        result = self.call(self.agent._handle_image_action, {"action": "generate", "payload": {}})
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "acknowledged")
        self.assertEqual(result["applied"], {"job_id": JOB})
        self.assertIn("poll continuo_image_state", result["follow_up"])
        self.assertEqual(seen[0]["expected_revision"], 1)
        self.assertEqual(seen[0]["context_key"], "no-project")

    def test_action_rejection_is_reported_as_not_ok(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        self.renderer(lambda action: ack(ok=False, reason_code="image_busy", message="A generation is already running.", applied=None))
        result = self.call(self.agent._handle_image_action, {"action": "generate"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason_code"], "image_busy")
        self.assertIsNone(result["follow_up"])

    def test_view_edit_returns_the_picture_as_an_image(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        jpeg = "data:image/jpeg;base64," + "QUJD" * 10

        def reply(action):
            self.store.put_view(self.window, action["action_id"], jpeg, 640, 480)
            return ack(applied={"width": 640, "height": 480, "rendered": True}, revision=2)

        self.renderer(reply)
        scratch = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(scratch, ignore_errors=True))
        import hermes_constants
        with mock.patch.object(hermes_constants, "get_scratch_dir", return_value=Path(scratch)):
            raw = self.agent._handle_image_action({"action": "view_edit", "payload": {"edge": 640}})
        self.assertIsInstance(raw, dict)
        self.assertIs(raw["_multimodal"], True)
        text, image = raw["content"]
        self.assertEqual(image, {"type": "image_url", "image_url": {"url": jpeg}})
        summary = json.loads(text["text"])
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["applied"]["width"], 640)
        self.assertNotIn("base64", raw["text_summary"])
        # Text-only tool routes: the same JPEG bytes as a scratch file, named in the summary.
        view_path = Path(summary["view_path"])
        self.assertEqual(view_path.parent, Path(scratch) / "film-suite-views")
        self.assertEqual(view_path.read_bytes(), b"ABC" * 10)
        self.assertEqual(json.loads(raw["text_summary"])["view_path"], str(view_path))
        self.assertFalse((self.store.action_dir / self.window / "views").exists() and any((self.store.action_dir / self.window / "views").iterdir()))

    def test_view_edit_without_a_picture_is_not_ok(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        self.renderer(lambda action: ack(applied={"width": 640, "height": 480}, revision=2))
        result = self.call(self.agent._handle_image_action, {"action": "view_edit"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason_code"], "image_view_missing")

    def test_invalid_payload_never_reaches_the_queue(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        result = self.call(self.agent._handle_image_action, {"action": "set_sampling", "payload": {"width": 2048}})
        self.assertFalse(result["ok"])
        # Changed by w19-g7hermes (HER-052): the refusal names the payload spec from image_bridge.ACTION_PAYLOADS.
        self.assertIn("set_sampling payload is invalid: set_sampling {profile?: turbo|raw, steps?: 1-100", result["error"])
        self.assertFalse((self.store.action_dir / self.window / "pending").exists())

    def test_unacknowledged_action_is_withdrawn(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        with mock.patch.object(self.agent.time, "monotonic", side_effect=[0.0, 0.0, 100.0]):
            result = self.call(self.agent._handle_image_action, {"action": "set_seed", "payload": {"seed": 1}})
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "withdrawn")
        self.assertEqual(result["reason_code"], "image_renderer_no_ack")
        self.assertEqual(self.store.pending_actions(self.window), [])
        self.assertEqual(result["message"], (
            "The pending entry was withdrawn. The Image action may already have run or could still run. "
            "Do not retry automatically. Check continuo_image_state and continuo_jobs_list before any retry."
        ))

        # An ack can arrive after the last miss but before withdrawal. A retry could queue another job.
        def acknowledge_during_sleep(_delay):
            action, = self.store.pending_actions(self.window)
            self.store.ack_action(self.window, action["action_id"], ack(applied={"job_id": "job_1"}))

        with mock.patch.object(self.agent.time, "monotonic", side_effect=[0.0, 0.0, 100.0]), \
                mock.patch.object(self.agent.time, "sleep", side_effect=acknowledge_during_sleep):
            result = self.call(self.agent._handle_image_action, {"action": "generate"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["reason_code"], "image_renderer_no_ack")
        self.assertEqual(result["message"], (
            "No confirmation was received in time. The Image action may already have run or could still run. "
            "Do not retry automatically. Check continuo_image_state and continuo_jobs_list before any retry."
        ))
        self.assertTrue(self.store.consume_ack(self.window, result["action_id"])["ok"])


class ImageBridgeSelectionTests(unittest.TestCase):
    """Lane selection (A-11): set_edit_selection, set_edit_tool, refine_edit_selection and state.edit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _load("artist_agent_studio_image_bridge_selection_test", BRIDGE_PATH)

    def test_selection_actions_are_allowed_and_canonical(self) -> None:
        v = self.bridge.validate_action_payload
        for action in ("set_edit_selection", "set_edit_tool", "refine_edit_selection"):
            self.assertIn(action, self.bridge.ALLOWED_ACTIONS)
        for op in ("all", "none", "invert", "grow", "shrink", "feather", "border", "smooth"):
            self.assertEqual(v("set_edit_selection", {"op": op}), {"op": op})
        self.assertEqual(v("set_edit_selection", {"op": "grow", "px": 500}), {"op": "grow", "px": 500})
        self.assertEqual(v("set_edit_selection", {"op": "feather", "px": 1}), {"op": "feather", "px": 1})
        self.assertEqual(v("set_edit_selection", {"op": "smooth", "px": 100}), {"op": "smooth", "px": 100})
        for tool in ("move", "hand", "rect", "lasso", "object", "brush", "eraser"):
            self.assertEqual(v("set_edit_tool", {"tool": tool}), {"tool": tool})
        self.assertEqual(v("refine_edit_selection", {}), {})
        self.assertEqual(v("refine_edit_selection", {"radius": 12, "smart": True, "smooth": 3, "feather": 2, "contrast": 40, "shift": -20, "output": "png", "apply": False}),
                         {"radius": 12, "smart": True, "smooth": 3, "feather": 2, "contrast": 40, "shift": -20, "output": "png", "apply": False})
        self.assertEqual(v("refine_edit_selection", {"cancel": True}), {"cancel": True})

    def test_selection_actions_refuse_unknown_ops_and_out_of_range_px(self) -> None:
        bad = [
            ("set_edit_selection", {}),
            ("set_edit_selection", {"op": "expand"}),
            ("set_edit_selection", {"op": "rotate"}),  # Changed by w23-img: transform is an op now (Hermes Transform selection); still an unknown op
            ("set_edit_selection", {"op": "grow", "px": 0}),
            ("set_edit_selection", {"op": "grow", "px": 501}),
            ("set_edit_selection", {"op": "feather", "px": 251}),
            ("set_edit_selection", {"op": "border", "px": 201}),
            ("set_edit_selection", {"op": "smooth", "px": 101}),
            ("set_edit_selection", {"op": "grow", "px": 2.5}),
            ("set_edit_selection", {"op": "grow", "px": True}),
            ("set_edit_selection", {"op": "all", "px": 4}),
            ("set_edit_selection", {"op": "invert", "px": 4}),
            ("set_edit_selection", {"op": "grow", "mode": "add"}),
            ("set_edit_tool", {}),
            ("set_edit_tool", {"tool": "crop"}),
            ("set_edit_tool", {"tool": "type"}),
            ("set_edit_tool", {"tool": "rect", "mode": "masks"}),
            ("refine_edit_selection", {"radius": 251}),
            ("refine_edit_selection", {"radius": -1}),
            ("refine_edit_selection", {"shift": -101}),
            ("refine_edit_selection", {"contrast": 101}),
            ("refine_edit_selection", {"feather": 1.5}),
            ("refine_edit_selection", {"smart": "yes"}),
            ("refine_edit_selection", {"output": "layer"}),
            ("refine_edit_selection", {"cancel": False}),
            ("refine_edit_selection", {"cancel": True, "radius": 4}),
            ("refine_edit_selection", {"view": "overlay"}),
        ]
        for action, payload in bad:
            with self.subTest(action=action, payload=payload), self.assertRaises(self.bridge.ImageBridgeValidationError):
                self.bridge.validate_action_payload(action, payload)

    def test_state_edit_selection_is_optional_and_bounded(self) -> None:
        validate = self.bridge._validate_state
        self.assertNotIn("edit", validate(snapshot()))
        good = {"selection": {"has": True, "bounds": {"x": 205, "y": 110, "w": 191, "h": 181}, "area_px": 27124, "feathered": False, "tool": "lasso", "refining": False, "mask_crc32": 4023233417}}
        self.assertEqual(validate(snapshot(edit=good))["edit"], good)
        none = {"selection": {"has": False, "bounds": None, "area_px": 0, "feathered": False, "tool": "move"}}
        self.assertEqual(validate(snapshot(edit=none))["edit"], none)
        for sel in (
            {"has": "yes", "bounds": None, "area_px": 0, "feathered": False, "tool": "move"},
            {"has": True, "bounds": {"x": 0, "y": 0, "w": 0, "h": 4}, "area_px": 1, "feathered": False, "tool": "rect"},
            {"has": True, "bounds": {"x": -1, "y": 0, "w": 4, "h": 4}, "area_px": 1, "feathered": False, "tool": "rect"},
            {"has": True, "bounds": {"x": 0, "y": 0, "w": 4}, "area_px": 1, "feathered": False, "tool": "rect"},
            {"has": True, "bounds": None, "area_px": -3, "feathered": False, "tool": "rect"},
            {"has": True, "bounds": None, "area_px": 3, "feathered": False, "tool": "crop"},
            {"has": True, "bounds": None, "area_px": 3, "feathered": 1, "tool": "rect"},
            {"has": True, "bounds": None, "area_px": 3, "feathered": False, "tool": "rect", "path": "C:/x"},
        ):
            with self.subTest(sel=sel), self.assertRaises(self.bridge.ImageBridgeValidationError):
                validate(snapshot(edit={"selection": sel}))

    def test_agent_tool_documents_the_selection_actions(self) -> None:
        text = AGENT_PATH.read_text(encoding="utf-8")
        # Changed by w23-img: + reselect, quick_mask, transform, save, load and the wand tool (IMG-007, Photoshop Select menu)
        self.assertIn("set_edit_selection {op: all|none|invert|grow|shrink|feather|border|smooth|reselect|quick_mask|transform|save|load, px?", text)
        self.assertIn("set_edit_tool {tool: move|hand|rect|lasso|object|brush|eraser|box|wand}", text)  # w3-image: + the Box tool (E19)
        self.assertIn("set_edit_boxes {boxes?: [{id?, intent add|change|move|keep|remove", text)
        self.assertIn("refine_edit_selection {radius? 0..250, smart?, smooth? 0..100, feather? 0..250, contrast? 0..100, shift? -100..100, output? selection|png, apply?", text)


class ImageBridgeSelectionAgentTests(unittest.TestCase):
    """Selection actions without a picture in Edit are refused before they reach the pane."""

    setUpClass = ImageAgentToolTests.__dict__["setUpClass"]
    setUp = ImageAgentToolTests.setUp
    call = ImageAgentToolTests.call
    renderer = ImageAgentToolTests.renderer

    def test_selection_action_without_an_edit_picture_is_refused_and_never_queued(self) -> None:
        self.store.write_snapshot(self.window, snapshot())
        for action, payload in (("set_edit_selection", {"op": "all"}), ("refine_edit_selection", {"radius": 4})):
            with self.subTest(action=action):
                result = self.call(self.agent._handle_image_action, {"action": action, "payload": payload})
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason_code"], "image_no_edit_picture")
                self.assertFalse((self.store.action_dir / self.window / "pending").exists() and any((self.store.action_dir / self.window / "pending").iterdir()))

    def test_selection_action_with_an_edit_picture_reaches_the_pane(self) -> None:
        edit = {"selection": {"has": False, "bounds": None, "area_px": 0, "feathered": False, "tool": "move"}}
        self.store.write_snapshot(self.window, snapshot(edit=edit))
        seen = []

        def reply(action):
            seen.append((action["action"], action["payload"]))
            return ack(applied={"op": "all", "area_px": 240000}, revision=2)

        self.renderer(reply)
        result = self.call(self.agent._handle_image_action, {"action": "set_edit_selection", "payload": {"op": "all"}})
        self.assertTrue(result["ok"])
        self.assertEqual(seen, [("set_edit_selection", {"op": "all"})])
        bad = self.call(self.agent._handle_image_action, {"action": "set_edit_selection", "payload": {"op": "grow", "px": 9999}})
        self.assertFalse(bad["ok"])
        self.assertIn("set_edit_selection px", bad["error"])


if __name__ == "__main__":
    unittest.main()
