"""Lane w45-s1 item 4 (HER-100): continuo_image_submit on a fresh project; never contacts ComfyUI.

Seen: a ``studio.krea2-render-spec/1`` (turbo, 8 steps, cfg 1.0, euler/simple, 1248x1664, batch 4) on an open project
with no kept pictures answered 422 invalid_project. A fresh project must take a submit, and a spec it cannot take is
refused by name (never as an invalid project).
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

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_agent_route_tools import load_tools

SCHEMA = "studio.image-producer-operation/1"


class FreshProjectSubmitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.home = base / "hermes-home"
        local = base / "localappdata"
        local.mkdir()
        patch = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(local)})
        patch.start(); self.addCleanup(patch.stop)
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=self.home)
            patch.start(); self.addCleanup(patch.stop)
        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        recent = self.api.studio_core.RecentProjectStore(hermes_home=self.home)
        self.project_dir = base / "Harbour"
        self.project_dir.mkdir()
        created = recent.create_project(self.project_dir, name="Harbour", approved_roots=[str(self.project_dir)])
        self.project_id = created["project"]["project_id"]
        self.scope = f"film_owner:{self.project_id}"
        patch = mock.patch.object(self.api, "_recent_project_store_factory", return_value=recent)
        patch.start(); self.addCleanup(patch.stop)
        # no engine: the admission checks that ask ComfyUI answer "present"; the coordinator never reaches it here
        for name in ("_image_model_missing", "_image_model_files_admit", "_image_lora_admit"):
            async def none(*_a, **_k):
                return None
            patch = mock.patch.object(self.api, name, none)
            patch.start(); self.addCleanup(patch.stop)
        self.handlers = load_tools().handlers_for(self.api)

    def call(self, name: str, **args):
        return json.loads(asyncio.run(self.handlers[name](args)))

    def submit(self, spec):
        return self.call("continuo_image_submit", schema=SCHEMA, kind="image_producer_submit", owner_scope=self.scope,
                         operation_id="imgop_" + secrets.token_hex(16), prompt="A harbour at dusk", seed=7,
                         width=spec["width"], height=spec["height"], render_spec=spec)

    def spec_v1(self, batch: int):
        return {"schema": "studio.krea2-render-spec/1", "profile": "turbo", "steps": 8, "cfg": 1.0, "sampler": "euler",
                "scheduler": "simple", "seed": 7, "width": 1248, "height": 1664, "batch_size": batch, "negative": "", "loras": []}

    def test_a_fresh_project_takes_a_v1_spec_of_one_picture(self) -> None:
        out = self.submit(self.spec_v1(1))
        code = ((out.get("data") or {}).get("error") or {}).get("code")
        self.assertNotEqual(code, "invalid_project", out)
        self.assertTrue((out.get("data") or {}).get("image_producer_job_id"), out)

    def test_a_v1_spec_with_a_batch_is_refused_by_name_never_as_an_invalid_project(self) -> None:
        out = self.submit(self.spec_v1(4))
        error = (out.get("data") or {}).get("error") or {}
        self.assertNotEqual(error.get("code"), "invalid_project", out)
        if not (out.get("data") or {}).get("image_producer_job_id"):
            self.assertEqual(error.get("code"), "invalid_render_spec", out)
            self.assertIn("batch_size", error.get("message", ""), out)
            self.assertIn("studio.krea2-render-spec/2", json.dumps(error), out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
