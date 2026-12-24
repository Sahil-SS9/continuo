"""A finished picture becomes a Shoot opening frame - on a REAL root.

Shoot's opening frame is a local file path (``args.input_image``) that the
backend confines to approved roots plus the prepared cache.  The renderer only
ever sees picture BYTES, never paths, so one route stages a published picture
into a dedicated folder of the prepared cache and answers with that path.

Real composition root, real job ledger, real ingestor and publication; only
the provider is faked (as in ``test_image_picture_route``).
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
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


class OpeningFrameRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _png(1024, 1024)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.home = base / "hermes-home"
        # The prepared cache lives under LOCALAPPDATA; point it into the test dir.
        self.local = base / "localappdata"
        self.local.mkdir()
        patch = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.local)})
        patch.start(); self.addCleanup(patch.stop)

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
                "filename": "ComfyUI_temp_00001_.png", "subfolder": "", "type": "temp",
                "mime_type": "image/png", "extension": ".png"})

        async def fake_view(client_self, output_ref):
            return type(test).png

        for target, name, value in (
            (adapter_module.Krea2CreateAdapter, "submit", fake_submit),
            (adapter_module.Krea2CreateAdapter, "poll", fake_poll),
            (client_module.ComfyUIClient, "view", fake_view),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)

        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        project_dir = base / "project"; project_dir.mkdir()
        created = self.root._project_store.create_project(project_dir, "Other")
        self.project_id = created["project"]["project_id"]
        self.root.open_project(project_dir, expected_project_id=self.project_id)

        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    # ------------------------------------------------------------------ helpers
    def post(self, route: str, **body):
        async def call():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as client:
                return await client.post(f"/projects/image-producer/{route}", json={"schema": SCHEMA, **body})
        return asyncio.run(call())

    def generate(self, scope: str = SCRATCH) -> str:
        body = self.post("submit", kind="image_producer_submit", owner_scope=scope,
                         operation_id="imgop_" + secrets.token_hex(16),
                         prompt="a red apple", seed=42, width=1024, height=1024).json()
        self.assertNotIn("error", body, body)
        return body["image_producer_job_id"]

    def published(self, scope: str = SCRATCH) -> str:
        job_id = self.generate(scope)
        status = self.post("status", kind="image_producer_status", owner_scope=scope,
                           image_producer_job_id=job_id).json()
        self.assertEqual(status.get("picture"), "available", status)
        return job_id

    def stage(self, job_id: str, scope: str = SCRATCH):
        return self.post("stage-opening-frame", kind="image_producer_stage_opening_frame",
                         owner_scope=scope, image_producer_job_id=job_id)

    def frames_dir(self) -> Path:
        return self.api.prepared_cache_dir() / "opening-frames"

    def staged_files(self) -> list[Path]:
        folder = self.frames_dir()
        return sorted(folder.iterdir()) if folder.is_dir() else []

    # ------------------------------------------------------------------ the path
    def test_a_published_picture_is_staged_and_the_path_is_confined(self) -> None:
        job_id = self.published()
        response = self.stage(job_id)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertNotIn("error", body, body)
        digest = hashlib.sha256(self.png).hexdigest()
        self.assertEqual(body["kind"], "image_producer_opening_frame_result")
        self.assertEqual(body["image_producer_job_id"], job_id)
        self.assertEqual((body["sha256"], body["width"], body["height"]), (digest, 1024, 1024))
        path = Path(body["path"])
        self.assertEqual(path.name, f"{digest}.png", "the staged name is content-addressed")
        self.assertEqual(path.read_bytes(), self.png, "Shoot must get exactly the published bytes")
        # Inside the prepared cache: Shoot's own confinement accepts it with no new root.
        cache = self.api.prepared_cache_dir().resolve()
        self.assertEqual(os.path.commonpath([str(path.resolve()), str(cache)]), str(cache))
        self.assertEqual(self.api._confined_local_path(str(path), []), path.resolve())
        self.assertNotIn("data_base64", body, "the route hands a path, not the picture again")

    def test_staging_twice_returns_the_same_file_without_rewriting_it(self) -> None:
        job_id = self.published()
        first = self.stage(job_id).json()
        path = Path(first["path"])
        before = path.stat()
        second = self.stage(job_id).json()
        self.assertEqual(second, first)
        after = path.stat()
        self.assertEqual((before.st_mtime_ns, before.st_size), (after.st_mtime_ns, after.st_size),
                         "a second call must not rewrite the staged file")
        self.assertEqual(self.staged_files(), [path], "no temp files or duplicates are left behind")

    def test_two_runs_with_the_same_picture_share_one_staged_file(self) -> None:
        a, b = self.published(), self.published()
        pa, pb = self.stage(a).json()["path"], self.stage(b).json()["path"]
        self.assertEqual(pa, pb)
        self.assertEqual(len(self.staged_files()), 1)

    # ------------------------------------------------------------------ the fence
    def test_another_scope_is_answered_like_an_unknown_job(self) -> None:
        job_id = self.published()  # scratch
        response = self.stage(job_id, scope="film_owner:" + self.project_id)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "job_unknown")
        self.assertNotIn("path", response.json())
        self.assertEqual(self.staged_files(), [], "a foreign scope must not cause a write")

    def test_an_unknown_job_is_unknown(self) -> None:
        response = self.stage("imgjob_" + "0" * 32)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "job_unknown")
        self.assertEqual(self.staged_files(), [])

    def test_a_run_that_is_not_home_yet_is_not_ready(self) -> None:
        job_id = self.generate()  # submitted, never polled
        body = self.stage(job_id).json()
        self.assertEqual(body["error"]["code"], "picture_not_ready")
        self.assertEqual(self.staged_files(), [])

    def test_bytes_that_do_not_match_the_published_hash_are_refused(self) -> None:
        job_id = self.published()
        reader_type = type(self.root_reader())
        original = reader_type.read_published_job

        def tampered(reader_self, image_producer_job_id):
            data, artifact = original(reader_self, image_producer_job_id)
            return data[:-1] + bytes([data[-1] ^ 0xFF]), artifact

        with mock.patch.object(reader_type, "read_published_job", tampered):
            body = self.stage(job_id).json()
        self.assertIn("error", body, body)
        self.assertNotIn("path", body)
        self.assertEqual(self.staged_files(), [], "a mismatching picture must not be staged")

    def test_a_foreign_file_under_the_staged_name_is_never_used_or_overwritten(self) -> None:
        job_id = self.published()
        digest = hashlib.sha256(self.png).hexdigest()
        self.frames_dir().mkdir(parents=True, exist_ok=True)
        squatter = self.frames_dir() / f"{digest}.png"
        squatter.write_bytes(b"not the picture")
        body = self.stage(job_id).json()
        self.assertIn("error", body, body)
        self.assertNotIn("path", body)
        self.assertEqual(squatter.read_bytes(), b"not the picture", "write-once: never overwrite")

    def test_extra_fields_are_rejected(self) -> None:
        job_id = self.published()
        response = self.post("stage-opening-frame", kind="image_producer_stage_opening_frame",
                             owner_scope=SCRATCH, image_producer_job_id=job_id, path="C:/x.png")
        self.assertIn(response.status_code, (400, 422), response.text)
        self.assertEqual(self.staged_files(), [])

    # ------------------------------------------------------------------ util
    def root_reader(self):
        handoff = self.api._image_operations_handoff(self.api._image_producer_root(SCRATCH), SCRATCH)
        return handoff.result_services()[1]


if __name__ == "__main__":
    unittest.main()
