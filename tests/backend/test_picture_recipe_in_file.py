"""A picture Continuo makes says inside the file how it was made.

The engine writes PNG text chunks when it creates a picture: ``prompt`` (its own API graph) and every entry of
``extra_data.extra_pnginfo``. The Suite sends its recipe there, so the file is complete from the start and no
stored file is ever rewritten. ComfyUI's own editor opens the ``prompt`` chunk; no ``workflow`` chunk is made up.

The engine here is a stand-in that writes PNG text the way ComfyUI's save nodes do (``json.dumps`` per key).
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests.backend import test_image_export as export_tests
from tests.backend.helpers import own_name

KEY = "studio.image-recipe"
PROMPT = "a lighthouse, café — Grün"


def _engine_png(graph: dict, extra_data: dict) -> bytes:
    """A small picture with the text chunks ComfyUI's save nodes write."""
    info = PngInfo()
    info.add_text("prompt", json.dumps(graph))
    for key, value in (extra_data.get("extra_pnginfo") or {}).items():
        info.add_text(key, json.dumps(value))
    out = io.BytesIO()
    with Image.open(io.BytesIO(export_tests._picture_png(640, 480))) as picture:
        picture.save(out, "PNG", pnginfo=info)
    return out.getvalue()


def _texts(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as picture:
        picture.load()
        return dict(picture.text)


def _pixels(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as picture:
        return picture.convert("RGB").tobytes()


class PictureRecipeInFileTests(unittest.TestCase):
    call = export_tests.ExportRouteTests.call

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = export_tests.load_repository_plugin_api()

    def setUp(self) -> None:
        self.posted: list[dict] = []
        test = self
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")

        async def fake_request(client_self, method, path, *, body=None, **kwargs):
            if method == "POST" and path == "/prompt":
                test.posted.append(body)
                return {"prompt_id": f"prompt-{len(test.posted)}", "node_errors": {}}
            return {}

        # The export test's project and picture, with its submit left real: only the engine's HTTP is replaced.
        adapter = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter").Krea2CreateAdapter
        real_submit = adapter.submit
        real_patch = mock.patch.object
        original_setup = export_tests.ExportRouteTests.setUp

        def keep_submit(target, name, value=mock.DEFAULT, *args, **kwargs):
            if target is adapter and name == "submit":
                value = real_submit
            if name == "view":
                async def value(client_self, output_ref):  # noqa: F811 - the stand-in engine's file
                    return _engine_png(test.posted[-1]["prompt"], test.posted[-1]["extra_data"])
            return real_patch(target, name, value, *args, **kwargs)

        for target, name, value in ((client_module.ComfyUIClient, "_request", fake_request),
                                    (client_module, "engine_graph", lambda graph, origin: graph)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(export_tests.mock.patch, "object", keep_submit):
            original_setup(self)

    def generate(self) -> str:
        body = self.call("POST", "/projects/image-producer/submit", {
            "schema": export_tests.SCHEMA, "kind": "image_producer_submit", "owner_scope": self.scope,
            "operation_id": "imgop_" + "a" * 32, "prompt": PROMPT, "seed": 42, "width": 640, "height": 480}).json()
        self.assertNotIn("error", body, body)
        status = self.call("POST", "/projects/image-producer/status", {
            "schema": export_tests.SCHEMA, "kind": "image_producer_status", "owner_scope": self.scope,
            "image_producer_job_id": body["image_producer_job_id"]}).json()
        self.assertEqual(status["state"], "published", status)
        return body["image_producer_job_id"]

    def stored(self) -> tuple[bytes, dict]:
        reader = self.api._image_operations_handoff(self.root, self.scope).result_services()[1]
        return reader.read_published_job(self.job)

    def export(self, **options) -> bytes:
        answer = self.call("POST", "/image/export", {
            "schema": "studio.image-export-request/1", "owner_scope": self.scope,
            "source": {"image_producer_job_id": self.job}, **options}).json()
        self.assertNotIn("error", answer, answer)
        return (self.project_dir / answer["file"]).read_bytes()

    def test_submit_carries_the_recipe_and_no_invented_workflow(self) -> None:
        sent = self.posted[-1]["extra_data"]["extra_pnginfo"]
        self.assertEqual(set(sent), {KEY})
        recipe = sent[KEY]
        self.assertEqual((recipe["schema"], recipe["prompt"], recipe["seed"]), ("studio.image-recipe/1", PROMPT, 42))
        self.assertNotIn("picture_sha256", recipe)  # a file cannot name its own hash
        text = json.dumps(recipe, ensure_ascii=False)
        for private in (str(self.project_dir), str(self.home), str(Path.home()), "127.0.0.1", "film_owner:", "imgjob_"):
            self.assertNotIn(private, text)

    def test_stored_and_kept_file_are_the_engine_file_and_its_hash_stays_true(self) -> None:
        data, artifact = self.stored()
        self.assertEqual(hashlib.sha256(data).hexdigest(), artifact["artifact_sha256"])
        texts = _texts(data)
        self.assertEqual(json.loads(texts[KEY])["prompt"], PROMPT)
        self.assertIn("prompt", texts)
        name = self.api._image_keep_to_output(self.scope, self.job, data)
        kept = next(self.project_dir.rglob(name)).read_bytes()
        self.assertEqual(kept, data)
        read = importlib.import_module(own_name("film_suite_generation") + ".image_export").read_recipe(kept)
        self.assertEqual(read["recipe"]["prompt"], PROMPT)

    def test_png_export_keeps_the_graph_and_the_pixels(self) -> None:
        data, _artifact = self.stored()
        out = self.export()
        texts = _texts(out)
        self.assertEqual(texts["prompt"], _texts(data)["prompt"])
        self.assertEqual(json.loads(texts[KEY])["prompt"], PROMPT)
        self.assertEqual(_pixels(out), _pixels(data))

    def test_export_without_metadata_has_neither(self) -> None:
        texts = _texts(self.export(metadata=False))
        self.assertNotIn("prompt", texts)
        self.assertNotIn(KEY, texts)


class SendingTests(unittest.TestCase):
    def setUp(self) -> None:
        export_tests.load_repository_plugin_api()
        self.client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        self.endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        self.exporter = importlib.import_module(own_name("film_suite_generation") + ".image_export")

    def test_only_a_submit_inside_the_scope_carries_the_text(self) -> None:
        posted: list[dict] = []

        async def fake_request(client_self, method, path, *, body=None, **kwargs):
            posted.append(body)
            return {"prompt_id": "p"}

        owned = {"studio": {"kind": "x"}}

        async def run() -> None:
            client = self.client_module.ComfyUIClient()
            with self.endpoint.picture_text({KEY: {"prompt": PROMPT}}):
                await client.submit({}, extra_data=owned)
            await client.submit({}, extra_data=owned)

        with mock.patch.object(self.client_module.ComfyUIClient, "_request", fake_request), \
                mock.patch.object(self.client_module, "engine_graph", lambda graph, origin: graph):
            asyncio.run(run())
        self.assertEqual(posted[0]["extra_data"], {**owned, "extra_pnginfo": {KEY: {"prompt": PROMPT}}})
        self.assertEqual(posted[1]["extra_data"], {"studio": {"kind": "x"}})

    def test_a_composed_picture_leaves_the_free_form_note_out(self) -> None:
        # What the page attaches to a composed picture is open-ended, so it is not copied into a file that travels.
        job = {"request_snapshot": {"operation": "compose", "target_id": "filmsuite-compose-v1",
                                    "artist_input": {"width": 8, "height": 8},
                                    "effective_input": {"compose": {"kind": "accept", "recipe": {"note": "anything"}}}}}
        self.assertEqual(self.exporter.engine_text(job)[KEY]["settings"], {"kind": "accept"})

    def test_a_recipe_that_cannot_be_built_never_stops_a_run(self) -> None:
        self.assertEqual(self.exporter.engine_text({"request_snapshot": {"effective_input": 3}}), {})


if __name__ == "__main__":
    unittest.main()
