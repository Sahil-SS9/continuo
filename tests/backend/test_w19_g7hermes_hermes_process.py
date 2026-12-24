"""Lane w19-g7hermes item 6 (HER-046): continuo_use_in_shoot and jobs_list work from Hermes' own process.

Measured on the bench (install 124, base 576677d1), the installed agent_tools.py in its own process after
continuo_project_open_recent of the Harbour Demo: continuo_use_in_shoot -> image_film_unavailable,
continuo_jobs_list -> sources.image "unavailable". Cause: every process has its own composition root and its own
cache of opened projects; a project-scope Image route only reaches a project the root of THIS process opened, and in
Hermes' process nothing opened it (open-recent through the agent opens the bundle in the backend that answers it,
which for a CLI-only call is a fresh facade per call chain).

Here: a real composition root, a project that is in the recent list but was never opened in that root (exactly
Hermes' process), and the agent handlers Hermes calls. A Hermes call opens the scope's project the way
/projects/open-recent does; a page call still reaches only a project the app opened (unchanged, fails closed).
"""
from __future__ import annotations

import asyncio
import hashlib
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
from tests.backend.test_image_picture_route import _png

SCHEMA = "studio.image-producer-operation/1"


class HermesProcessImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _png(96, 64)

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
        # Hermes' process: a root of its own that never saw the project opened.
        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        recent = self.api.studio_core.RecentProjectStore(hermes_home=self.home)
        self.project_dir = base / "Harbour"
        self.project_dir.mkdir()
        created = recent.create_project(self.project_dir, name="Harbour", approved_roots=[str(self.project_dir)])
        (self.project_dir / "pictures").mkdir()
        self.picture = self.project_dir / "pictures" / "still.png"
        self.picture.write_bytes(self.png)
        self.project_id = created["project"]["project_id"]
        self.scope = f"film_owner:{self.project_id}"
        patch = mock.patch.object(self.api, "_recent_project_store_factory", return_value=recent)
        patch.start(); self.addCleanup(patch.stop)
        self.handlers = load_tools().handlers_for(self.api)

    def call(self, name: str, **args):
        return json.loads(asyncio.run(self.handlers[name](args)))

    def imported(self) -> str:
        out = self.call("continuo_image_import", schema="studio.image-import-request/1", owner_scope=self.scope,
                        operation_id="imgop_" + secrets.token_hex(16), path=str(self.picture),
                        approved_roots=[str(self.project_dir)], project_ref={"project_id": self.project_id})
        self.assertTrue(out["ok"], out)
        return out["data"]["image_producer_job_id"]

    def test_use_in_shoot_from_hermes_process_stages_the_picture(self) -> None:
        job_id = self.imported()
        out = self.call("continuo_use_in_shoot", schema=SCHEMA, kind="image_producer_stage_opening_frame",
                        owner_scope=self.scope, image_producer_job_id=job_id)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["kind"], "image_producer_opening_frame_result")
        self.assertEqual((out["data"]["width"], out["data"]["height"]), (96, 64))
        staged = Path(out["data"]["path"])
        self.assertTrue(staged.is_file(), out)
        self.assertEqual(staged.name, f"{out['data']['sha256']}.png", "content-addressed, the published picture's hash")
        self.assertEqual(hashlib.sha256(staged.read_bytes()).hexdigest(), out["data"]["sha256"])

    def test_jobs_list_from_hermes_process_lists_image_jobs(self) -> None:
        job_id = self.imported()
        out = self.call("continuo_jobs_list", schema="studio.jobs-list/1", owner_scope=self.scope)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["sources"]["image"], "ok", out)

    def test_page_call_still_reaches_only_an_opened_project(self) -> None:
        # No agent marker: the page's own backend opened its projects itself; nothing is opened on its behalf.
        self.assertEqual(self.api._film_caller(), "artist")
        with self.assertRaises(self.api._ImageFilmCompositionError):
            self.api._image_operations_handoff(self.api._image_producer_root(self.scope), self.scope)

    def test_an_unknown_project_is_refused_not_opened(self) -> None:
        token = self.api._FILM_CALLER.set("hermes")
        self.addCleanup(self.api._FILM_CALLER.reset, token)
        with self.assertRaises(self.api._ImageFilmCompositionError):
            self.api._image_producer_root("film_owner:prj_" + "0" * 32)
