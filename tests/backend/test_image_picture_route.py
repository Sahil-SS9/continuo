"""A finished run's picture reaches the pane - on a REAL root, through the routes.

Before this, `ready` was the end: the picture stayed in ComfyUI's temp output,
nothing fetched it, and the pane could only say "Ready".  These tests drive
submit -> status -> picture with a real composition root, a real job ledger,
a real ingestor and real content-addressed publication.  Only the provider
is replaced: the adapter reports a finished run and `/view` returns a PNG.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import secrets
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw += bytes((y % 256, 40, 90)) * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


class PictureRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _png(1024, 1024)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.home = base / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=self.home)
            patch.start(); self.addCleanup(patch.stop)

        # --- provider stand-in: the adapter reports a finished run, /view returns our PNG
        self.views = 0
        test = self

        async def fake_submit(adapter_self, **kwargs):
            return adapter_module.SubmitOutcome("accepted", provider_prompt_id="prompt-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            return adapter_module.PollOutcome("ready", "ready", output_identity={
                "filename": "ComfyUI_temp_00001_.png", "subfolder": "", "type": "temp",
                "mime_type": "image/png", "extension": ".png"})

        async def fake_view(client_self, output_ref):
            test.views += 1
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

    def post(self, path: str, **body):
        async def call():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as client:
                return await client.post(f"/projects/image-producer/{path}", json={"schema": SCHEMA, **body})
        return asyncio.run(call())

    def generate(self, scope: str = SCRATCH) -> str:
        body = self.post("submit", kind="image_producer_submit", owner_scope=scope,
                         operation_id="imgop_" + secrets.token_hex(16),
                         prompt="a red apple", seed=42, width=1024, height=1024).json()
        self.assertNotIn("error", body, body)
        return body["image_producer_job_id"]

    def status(self, job_id: str, scope: str = SCRATCH):
        return self.post("status", kind="image_producer_status", owner_scope=scope, image_producer_job_id=job_id)

    def picture(self, job_id: str, scope: str = SCRATCH):
        return self.post("picture", kind="image_producer_picture", owner_scope=scope, image_producer_job_id=job_id)

    # ------------------------------------------------------------------ the path

    def test_a_finished_run_brings_its_picture_home_and_the_pane_can_show_it(self) -> None:
        job_id = self.generate()
        status = self.status(job_id).json()
        self.assertEqual(status.get("picture"), "available", status)
        body = self.picture(job_id).json()
        self.assertNotIn("error", body, body)
        data = base64.b64decode(body["data_base64"])
        self.assertEqual(data, self.png, "the pane must get exactly the bytes ComfyUI produced")
        self.assertEqual((body["width"], body["height"], body["mime_type"]), (1024, 1024, "image/png"))
        self.assertEqual(body["sha256"], hashlib.sha256(self.png).hexdigest())

    def test_the_picture_is_fetched_from_comfyui_once(self) -> None:
        job_id = self.generate()
        for _ in range(3):
            self.status(job_id)
            self.picture(job_id)
        self.assertEqual(self.views, 1, "a published run must be read from the plugin, not re-fetched")

    def test_the_picture_survives_comfyui_forgetting_it(self) -> None:
        """ComfyUI clears its temp output; the kept copy must not depend on it."""
        job_id = self.generate()
        self.status(job_id)
        type(self).png, original = b"", self.png  # ComfyUI would now return nothing
        try:
            body = self.picture(job_id).json()
        finally:
            type(self).png = original
        self.assertEqual(base64.b64decode(body["data_base64"]), original)

    def test_a_published_run_can_still_be_kept(self) -> None:
        job_id = self.generate()
        self.status(job_id)
        kept = self.post("keep", kind="image_producer_keep", owner_scope=SCRATCH,
                         image_producer_job_id=job_id, name="Apple").json()
        self.assertNotIn("error", kept, kept)
        self.assertEqual(kept["name"], "Apple")

    # ------------------------------------------------------------------ keeping
    def keep(self, job_id: str, name: str, scope: str = SCRATCH):
        return self.post("keep", kind="image_producer_keep", owner_scope=scope,
                         image_producer_job_id=job_id, name=name)

    def contexts(self, scope: str = SCRATCH) -> list:
        body = self.post("contexts", kind="image_producer_contexts", owner_scope=scope).json()
        self.assertNotIn("error", body, body)
        rows = []
        for context in body["contexts"]:
            for work in context["works"]:
                for revision in work["saved_revisions"]:
                    rows.append({"title": work["title"], **revision})
        return rows

    def test_keep_binds_the_picture_prompt_and_seed(self) -> None:
        job_id = self.generate()
        self.status(job_id)
        kept = self.keep(job_id, "Apple").json()
        self.assertNotIn("error", kept, kept)
        [row] = [r for r in self.contexts() if r["revision_id"] == kept["revision_id"]]
        self.assertEqual(row["title"], "Apple")
        self.assertEqual(row["image_producer_job_id"], job_id, "the kept revision must point at its picture")
        self.assertEqual((row["prompt"], row["seed"], row["width"]), ("a red apple", 42, 1024))
        body = self.picture(row["image_producer_job_id"]).json()
        self.assertEqual(base64.b64decode(body["data_base64"]), self.png)
        state = self.root._image_store.load(kept["context_id"])
        [work] = [w for w in state["state"]["works"] if w["work_id"] == kept["work_id"]]
        [revision] = work["saved_revisions"]
        self.assertIsNotNone(revision["selected_artifact"])
        self.assertEqual(revision["material_ids"], [revision["selected_artifact"]])

    def test_two_kept_pictures_keep_their_own_names(self) -> None:
        first, second = self.generate(), self.generate()
        self.status(first); self.status(second)
        self.keep(first, "Apple")
        self.keep(second, "Pear")
        titles = sorted(r["title"] for r in self.contexts())
        self.assertEqual(titles, ["Apple", "Pear"], "naming one kept picture must not rename another")

    def test_keeping_twice_does_not_duplicate(self) -> None:
        job_id = self.generate()
        self.status(job_id)
        a = self.keep(job_id, "Apple").json()
        b = self.keep(job_id, "Apple").json()
        self.assertEqual(a["revision_id"], b["revision_id"])
        self.assertEqual(len(self.contexts()), 1)

    def test_a_run_whose_picture_is_not_home_cannot_be_kept_yet(self) -> None:
        """Finished in ComfyUI, but the fetch failed: a name alone is not a kept image."""
        async def failing_view(client_self, output_ref):
            raise OSError("comfyui temp output already cleared")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        with mock.patch.object(client_module.ComfyUIClient, "view", failing_view):
            job_id = self.generate()
            status = self.status(job_id).json()
        self.assertEqual((status["state"], status.get("picture")), ("ready", "unavailable"), status)
        body = self.keep(job_id, "Apple").json()
        self.assertEqual(body["error"]["code"], "picture_not_ready")
        self.assertEqual(self.contexts(), [])

    def test_an_unfinished_run_cannot_be_kept(self) -> None:
        job_id = self.generate()  # never polled: still queued in the ledger
        body = self.keep(job_id, "Apple").json()
        self.assertIn("error", body)
        self.assertEqual(self.contexts(), [])

    def test_another_scope_cannot_keep_a_run(self) -> None:
        job_id = self.generate()
        self.status(job_id)
        response = self.keep(job_id, "Stolen", scope="film_owner:" + self.project_id)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.contexts(), [])
        self.assertEqual(self.contexts("film_owner:" + self.project_id), [])

    def test_continuing_from_a_kept_picture_adds_a_revision_to_the_same_work(self) -> None:
        first = self.generate()
        self.status(first)
        kept = self.keep(first, "Apple").json()
        body = self.post("submit", kind="image_producer_submit", owner_scope=SCRATCH,
                         operation_id="imgop_" + secrets.token_hex(16), prompt="a green apple",
                         seed=7, width=1024, height=1024, context_id=kept["context_id"],
                         work_id=kept["work_id"], revision_id=kept["revision_id"]).json()
        self.assertNotIn("error", body, body)
        self.status(body["image_producer_job_id"])
        again = self.keep(body["image_producer_job_id"], "Apple v2").json()
        self.assertNotIn("error", again, again)
        self.assertEqual(again["work_id"], kept["work_id"])
        rows = [r for r in self.contexts() if r["title"] == "Apple v2"]
        self.assertEqual(len(rows), 2)
        [child] = [r for r in rows if r["revision_id"] == again["revision_id"]]
        self.assertEqual(child["parent_revision_id"], kept["revision_id"])
        self.assertEqual((child["prompt"], child["seed"]), ("a green apple", 7))

    # ------------------------------------------------------------------ the fence

    def test_another_scope_cannot_see_the_picture(self) -> None:
        job_id = self.generate()  # scratch
        self.status(job_id)
        response = self.picture(job_id, scope="film_owner:" + self.project_id)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "job_unknown")
        self.assertNotIn("data_base64", response.text)

    def test_a_run_that_is_not_home_yet_has_no_picture(self) -> None:
        job_id = self.generate()  # submitted, never polled
        body = self.picture(job_id).json()
        self.assertEqual(body["error"]["code"], "picture_not_ready")

    def test_a_picture_that_fails_validation_is_not_published(self) -> None:
        type(self).png, original = b"\x89PNG\r\n\x1a\nnot really", self.png
        try:
            job_id = self.generate()
            status = self.status(job_id).json()
        finally:
            type(self).png = original
        self.assertNotEqual(status.get("picture"), "available", status)
        self.assertEqual(self.picture(job_id).json()["error"]["code"], "picture_not_ready")


if __name__ == "__main__":
    unittest.main()
