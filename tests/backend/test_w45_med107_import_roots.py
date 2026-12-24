"""Lane w45-s1 item 5 (MED-107): importing a picture needs no repeated folder list, and naming a folder never approves it.

Runs the mounted import route on a REAL composition root and a real project (RecentProjectStore), as Hermes and as the
artist's page:
- security first: Hermes naming a folder the artist never approved in ``approved_roots`` (with or without a project,
  with or without the project's own folders next to it) is refused ``folder_not_approved`` and writes nothing;
- ``project_ref`` alone admits ``<project>/media`` and every folder the artist approved for the project;
- ``project_ref`` alone still refuses a file outside the project's folders, by name.
"""
from __future__ import annotations

import importlib
import io
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from fastapi import FastAPI
from PIL import Image

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.test_image_edit import SCOPE, Modules
from tests.backend.helpers import own_name

ROUTE = "/projects/image-producer/import"


def _png() -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.random.default_rng(3).integers(0, 256, size=(24, 40, 3), dtype=np.uint8), "RGB").save(out, format="PNG")
    return out.getvalue()


class ImportRootsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = Modules.load()
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.loose = base / "loose"; self.loose.mkdir()
        approve_for_test(self, self.api, self.loose)  # the Loose-work list holds only this folder
        self.home = base / "home"; self.home.mkdir()
        self.project = base / "proj"; self.project.mkdir()
        self.sound = base / "stage" / "sound"; self.sound.mkdir(parents=True)  # approved for the project on the page
        self.outside = base / "outside"; self.outside.mkdir()  # never approved anywhere
        self.recent = self.api.studio_core.RecentProjectStore(hermes_home=self.home)
        created = self.recent.create_project(self.project, "Harbour", approved_roots=[str(self.sound)])
        self.pid = created["project"]["project_id"]
        (self.project / "media").mkdir(exist_ok=True)
        self.composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        self.patches = [mock.patch.object(self.api, "_active_hermes_home", return_value=self.home),
                        mock.patch.object(self.composition, "_active_hermes_home", return_value=self.home),
                        mock.patch.object(self.api, "_recent_project_store_factory", return_value=self.recent),
                        mock.patch.object(self.api, "_project_store_factory", return_value=self.recent.project_store)]
        for p in self.patches:
            p.start()
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        app = FastAPI(); app.include_router(self.api.router)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60)
        self.png = _png()

    async def asyncTearDown(self) -> None:
        await self.http.aclose()
        self.root_patch.stop()
        self.root.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def ref(self) -> dict:
        return {"project_id": self.pid, "directory": str(self.project)}

    async def post(self, path: Path, *, caller: str | None, roots: list[str], project: bool = True):
        body = {"schema": "studio.image-import-request/1", "owner_scope": SCOPE, "operation_id": "imgop_" + secrets.token_hex(16),
                "path": str(path), "approved_roots": roots, **({"project_ref": self.ref()} if project else {})}
        token = self.api._FILM_CALLER.set(caller)
        try:
            return await self.http.post(ROUTE, json=body)
        finally:
            self.api._FILM_CALLER.reset(token)

    def put(self, folder: Path, name: str = "frame.png") -> Path:
        path = folder / name
        path.write_bytes(self.png)
        return path

    def assert_refused_not_approved(self, response) -> None:
        self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual(response.json()["reason_code"], "folder_not_approved", response.text)

    # --- security: naming a folder never approves it -------------------------------------------------------------
    async def test_hermes_naming_an_unapproved_folder_with_a_project_is_refused(self) -> None:
        path = self.put(self.outside)
        self.assert_refused_not_approved(await self.post(path, caller="hermes", roots=[str(self.outside)]))
        self.assert_refused_not_approved(await self.post(path, caller="hermes", roots=[str(self.sound), str(self.outside)]))
        self.assert_refused_not_approved(await self.post(path, caller="hermes", roots=[str(self.project / "media"), str(self.outside)]))

    async def test_hermes_naming_an_unapproved_folder_without_a_project_is_refused(self) -> None:
        path = self.put(self.outside)
        self.assert_refused_not_approved(await self.post(path, caller="hermes", roots=[str(self.outside)], project=False))

    async def test_hermes_naming_a_parent_of_an_approved_folder_is_refused(self) -> None:
        path = self.put(self.outside)
        self.assert_refused_not_approved(await self.post(path, caller="hermes", roots=[str(self.outside.parent)]))

    async def test_artist_page_naming_an_unapproved_folder_does_not_read_it(self) -> None:
        path = self.put(self.outside)
        response = await self.post(path, caller=None, roots=[str(self.outside)])
        self.assertIn(response.status_code, (403, 422), response.text)
        self.assertNotEqual(response.json().get("state"), "published", response.text)

    # --- project_ref alone is enough -----------------------------------------------------------------------------
    async def test_project_ref_alone_admits_the_project_media_folder(self) -> None:
        for caller in ("hermes", None):
            path = self.put(self.project / "media", f"media-{caller}.png")
            response = await self.post(path, caller=caller, roots=[])
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["state"], "published", response.text)

    async def test_project_ref_alone_admits_a_folder_the_artist_approved(self) -> None:
        path = self.put(self.sound)
        response = await self.post(path, caller="hermes", roots=[])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["state"], "published", response.text)

    async def test_project_ref_alone_refuses_a_file_outside_the_project_by_name(self) -> None:
        path = self.put(self.outside)
        for caller in ("hermes", None):
            self.assert_refused_not_approved(await self.post(path, caller=caller, roots=[]))

    async def test_without_project_and_without_roots_the_loose_work_folders_count(self) -> None:
        path = self.put(self.loose)
        response = await self.post(path, caller="hermes", roots=[], project=False)
        self.assertEqual(response.status_code, 200, response.text)
        outside = self.put(self.outside, "o.png")
        self.assert_refused_not_approved(await self.post(outside, caller="hermes", roots=[], project=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
