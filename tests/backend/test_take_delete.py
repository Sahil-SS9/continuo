"""Delete a take (Video take strip and Media: right click > Delete...).

- POST /takes/delete/plan names the take's own files (the take file by its recorded sha256, the recipe by its job id,
  the H3 context by the take it pairs with), only inside the project's output folder and never through a link, where
  the take is used, and what stops a delete (running, used in a cut, a changed or misplaced file). It changes nothing.
- POST /takes/delete moves them to the trash of their computer itself (the take file first; when it cannot, nothing
  changes), then records the take as removed. It refuses an agent call (Hermes asks through the page, where the artist
  decides), and a second call is harmless.
- The ledger row stays as it was. Every reader leaves a removed take out: the Jobs list, the Media feed, the take
  resolver behind Cut and posters, comparisons, the H3 lineage; POST /takes/removed names it for the Video page.
- An unreadable mark removes nothing and never blocks another take.
- A folder that cannot be reached is never taken for "the file is gone".
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, start_backend_fresh

PROJECT_ID = "prj_" + "a" * 32
SCOPE = "film_owner:" + PROJECT_ID
TAKE = "studio:" + "1" * 32
OTHER = "studio:" + "2" * 32
NEVER_READ = ["Footage of other projects that is not in a cut.", "Projects that are not in Recent."]


def _row(take_id: str, path: Path | None, *, state: str = "ready", sha256: str | None = None, prompt: str = "Harbour crane at dusk",
         project_id: str | None = PROJECT_ID, args: dict | None = None) -> SimpleNamespace:
    request = {"args": {"prompt": prompt, **(args or {})}, "project_id": project_id}
    return SimpleNamespace(
        studio_job_id=take_id, client_request_id="c-" + take_id[-6:], provider_id="comfyui-local", target_id="minimax-h3-t2v",
        provider_job_id=None, connection_id="local-loopback", request_json=json.dumps(request), request_hash="0" * 64,
        project_id=project_id, row_contract=3, destination_identity=None, published_identity=None,
        frozen_destination=str(path.parent) if path else None, requested_basename=path.name if path else "take.mp4", state=state,
        created_at=1_000.0, updated_at=1_000.0, queued_at=None, running_at=None, completed_at=1_010.0 if state == "ready" else None,
        reason_code=None, provider_output_identity_json=None, publication_state="published" if path else "none",
        publication_lease_owner=None, publication_lease_token=None, publication_lease_expires_at=None,
        published_path=str(path) if path else None, source_media_sha256=sha256, published_file_sha256=sha256,
        stamp_state="none", stamp_attempt_count=0, request=request, is_terminal=state in ("ready", "failed", "cancelled"))


class _Ledger:
    """The ledger reads the service uses: one row by id and the newest rows of a project."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, SimpleNamespace] = {}

    def get_record(self, studio_job_id: str):
        if studio_job_id not in self.rows:
            raise self.not_found()
        return self.rows[studio_job_id]

    def get_job(self, studio_job_id: str):
        return self.get_record(studio_job_id)

    def list_recent(self, *, project_id, limit=50):
        return [row for row in self.rows.values() if row.project_id == project_id][:limit]

    def all_records(self):
        """Every row of every scope (a stand-in ledger has no SQL connection)."""
        return list(self.rows.values())


class _Recents:
    """The recent-projects registry: project id, name and folder of each known project."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    def _read_entries(self):
        return list(self.entries), None


class _ProjectStore:
    def __init__(self) -> None:
        self.chains: list[dict] = []

    def list_chains(self, directory, *, project_id):
        return self.chains

    def read_place_jobs(self, directory, *, project_id):  # 1.3.0's store: the place jobs of takes per place (none here)
        return {"revision": 0, "jobs": []}


class _Reviews:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def records(self, project_id):
        return self.rows


class TakeDeleteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "Harbour film"
        self.output = self.project / "output"
        self.output.mkdir(parents=True)
        self.trash = self.root / "trash"
        self.moved: list[str] = []
        self.refuse: dict[str, tuple[str, str]] = {}
        self.trash.mkdir()
        self.ledger = _Ledger(self.root / "plugin-data" / "generation-jobs.sqlite3")
        self.ledger.path.parent.mkdir(parents=True)
        self.ledger.not_found = self.api._comfy_job_store_module.JobNotFoundError
        self.timeline = {"timelines": [{"id": "tl-1", "name": "Main cut", "tracks": [{"id": "v1", "items": []}]}]}
        self.store = _ProjectStore()
        self.reviews = _Reviews()
        self.recents = _Recents()
        self.other_cuts: dict[str, dict] = {}
        patches = [
            mock.patch.object(self.api, "_comfy_store", return_value=self.ledger),
            mock.patch.object(self.api, "_recent_directory", return_value=str(self.project)),
            mock.patch.object(self.api, "_project_output_dir", side_effect=lambda directory, project_id, create=False: Path(directory) / "output"),
            mock.patch.object(self.api, "_project_store_factory", return_value=self.store),
            mock.patch.object(self.api, "_timeline_current", side_effect=lambda store, directory, project_id: (1, self.timeline if project_id == PROJECT_ID else self.other_cut(project_id))),
            mock.patch.object(self.api, "_recent_project_store_factory", return_value=self.recents),
            mock.patch.object(self.api, "_vq_read", return_value=[]),
            # The trash of the computer, as studio_core/os_trash.py moves to it (tests/backend/test_os_trash.py).
            mock.patch.object(self.api, "_take_trash", side_effect=self.fake_trash),
            mock.patch.object(self.api, "_review_store", return_value=self.reviews),
            mock.patch.object(self.api, "_h3_facts_root", return_value=self.root / "facts"),
            mock.patch.dict(os.environ, {"HERMES_HOME": str(self.root / "hermes-home"), "LOCALAPPDATA": str(self.root / "la")}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        start_backend_fresh()
        self.take = self.output / "harbour_0001.mp4"
        self.take.write_bytes(b"take one picture bytes")
        digest = hashlib.sha256(self.take.read_bytes()).hexdigest()
        (self.output / "harbour_0001.flux3.json").write_text(json.dumps({"schema": "studio.recipe/1", "job_id": TAKE}), encoding="utf-8")
        self.ledger.rows[TAKE] = _row(TAKE, self.take, sha256=digest)

    def other_cut(self, project_id: str) -> dict:
        cut = self.other_cuts.get(project_id)
        if isinstance(cut, Exception):
            raise cut
        return cut or {"timelines": [], "slots": []}

    def post(self, path: str, body: dict, *, hermes: bool = False) -> dict:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                return await client.post(path, json=body)

        token = self.api._FILM_CALLER.set("hermes") if hermes else None
        try:
            response = asyncio.run(call())
        finally:
            if token is not None:
                self.api._FILM_CALLER.reset(token)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def plan(self, take_id: str = TAKE) -> dict:
        return self.post("/takes/delete/plan", {"owner_scope": SCOPE, "take_id": take_id})

    def fake_trash(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        if path.name in self.refuse:
            raise self.api._os_trash.TrashRefused(*self.refuse[path.name])
        self.moved.append(path.name)
        shutil.move(str(path), str(self.trash / path.name))

    def to_trash(self, *names: str) -> None:
        for name in names:
            shutil.move(str(self.output / name), str(self.trash / name))

    def test_plan_names_the_takes_own_files_and_changes_nothing(self) -> None:
        (self.output / "harbour_0002.flux3.json").write_text(json.dumps({"job_id": OTHER}), encoding="utf-8")
        before = sorted(os.listdir(self.output))
        plan = self.plan()
        self.assertTrue(plan["ok"], plan)
        self.assertIsNone(plan["blocked"])
        self.assertEqual([(f["name"], f["role"], f["present"]) for f in plan["files"]],
                         [("harbour_0001.mp4", "take", True), ("harbour_0001.flux3.json", "recipe", True)])
        self.assertEqual(plan["files"][0]["bytes"], len(b"take one picture bytes"))
        self.assertEqual(Path(plan["folder"]), self.output)
        self.assertEqual(plan["used"]["cuts"], [])
        # What the check never reads is said every time.
        self.assertEqual(plan["used"]["unchecked"], NEVER_READ)
        self.assertEqual(sorted(os.listdir(self.output)), before)
        self.assertFalse((self.ledger.path.parent / "take-removals").exists())

    def test_another_takes_recipe_and_continuation_data_under_the_companion_names_are_never_offered_or_moved(self) -> None:
        mctx = self.api._h3_mctx_module
        context = mctx.sidecar_path(self.take)

        def write_context(self_id: str) -> None:
            header = json.dumps({"__metadata__": {"format": mctx.FORMAT, "self_id": self_id}}).encode("utf-8")
            context.write_bytes(struct.pack("<Q", len(header)) + header)

        # The take's own companions are offered (the recipe names its job id, the context pairs with its bytes) ...
        write_context(hashlib.sha256(self.take.read_bytes()).hexdigest())
        self.assertEqual([f["role"] for f in self.plan()["files"]], ["take", "recipe", "context"])
        # ... another take's are not, under the same names next to the take file.
        recipe = self.output / "harbour_0001.flux3.json"
        recipe.write_text(json.dumps({"schema": "studio.recipe/1", "job_id": OTHER}), encoding="utf-8")
        write_context(hashlib.sha256(b"another take's picture bytes").hexdigest())
        plan = self.plan()
        self.assertIsNone(plan["blocked"])
        self.assertEqual([(f["name"], f["role"]) for f in plan["files"]], [("harbour_0001.mp4", "take")])
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["trashed"], self.moved), (True, ["harbour_0001.mp4"], ["harbour_0001.mp4"]), answer)
        self.assertEqual((json.loads(recipe.read_text(encoding="utf-8"))["job_id"], context.exists()), (OTHER, True))

    def test_delete_moves_the_take_file_first_then_its_recipe_then_records_it(self) -> None:
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["trashed"], answer["left"]), (True, ["harbour_0001.mp4", "harbour_0001.flux3.json"], []), answer)
        self.assertEqual(self.moved, ["harbour_0001.mp4", "harbour_0001.flux3.json"])
        self.assertEqual(sorted(os.listdir(self.trash)), ["harbour_0001.flux3.json", "harbour_0001.mp4"])
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [TAKE])

    def test_when_the_take_file_cannot_go_to_a_trash_nothing_changes(self) -> None:
        self.refuse["harbour_0001.mp4"] = ("no_recycle_bin", "Windows cannot put this file in the Recycle Bin.")
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["reason_code"], answer["message"]), (False, "no_recycle_bin", "Windows cannot put this file in the Recycle Bin."))
        self.assertEqual((self.moved, self.take.exists(), (self.output / "harbour_0001.flux3.json").exists()), ([], True, True))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_a_take_file_windows_removed_without_the_recycle_bin_is_said_in_the_answer(self) -> None:
        # os_trash.py raises deleted_not_recycled when Windows erased the file instead: it is gone, the take is deleted,
        # and the answer carries the sentence the confirmation shows.
        def erase(path: Path) -> None:
            if path.name == "harbour_0001.mp4":
                path.unlink()
                raise self.api._os_trash.TrashRefused("deleted_not_recycled", "Windows removed the file without putting it in the Recycle Bin.")
            self.fake_trash(path)

        with mock.patch.object(self.api, "_take_trash", side_effect=erase):
            answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["trashed"], answer["notes"]),
                         (True, ["harbour_0001.mp4", "harbour_0001.flux3.json"], ["harbour_0001.mp4: Windows removed the file without putting it in the Recycle Bin."]), answer)
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [TAKE])

    def test_a_companion_that_cannot_go_to_a_trash_is_left_and_named(self) -> None:
        self.refuse["harbour_0001.flux3.json"] = ("file_in_use", "The file is in use by another program.")
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["trashed"], answer["left"]), (True, ["harbour_0001.mp4"], ["harbour_0001.flux3.json"]))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [TAKE])

    def test_trashed_take_is_recorded_removed_and_every_reader_leaves_it_out(self) -> None:
        self.ledger.rows[OTHER] = _row(OTHER, None, state="failed", prompt="Gulls over the quay")
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["removed"], answer["left"]), (True, True, []), answer)
        again = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((again["ok"], again["removed"]), (True, True))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [TAKE])
        self.assertEqual(self.plan()["reason_code"], "take_removed")
        # The ledger row is untouched; the readers leave the take out by id.
        self.assertIs(self.ledger.rows[TAKE].state, "ready")
        with mock.patch.object(self.api, "_job_refusals_for_scope", return_value=[]):
            listed = [job["job_id"] for job in self.api._video_jobs_for_scope(PROJECT_ID, 50)]
        self.assertEqual(listed, [OTHER])
        with mock.patch.object(self.api, "_take_delete_base_video_media",
                               return_value=[{"item_id": TAKE, "kind": "video"}, {"item_id": OTHER, "kind": "video"}]):
            self.assertEqual([item["item_id"] for item in self.api._video_media_for_scope(PROJECT_ID, 50)], [OTHER])
        with mock.patch.object(self.api, "_take_delete_base_shoot_take", return_value=self.ledger.rows[TAKE]):
            with self.assertRaises(self.api._comfy_job_store_module.JobNotFoundError):
                self.api._shoot_take(TAKE, PROJECT_ID)
            with self.assertRaises(self.api._comfy_job_store_module.JobNotFoundError):
                self.api._shoot_take(TAKE)
        with self.assertRaises(self.api._review_module().ReviewError) as caught:
            self.api._review_take_file(SimpleNamespace(id=TAKE, path=None), PROJECT_ID, [])
        self.assertEqual(caught.exception.code, "take_removed")
        # The mark is one file beside the ledger, in the scope's folder.
        marks = list((self.ledger.path.parent / "take-removals" / PROJECT_ID).iterdir())
        self.assertEqual(len(marks), 1)
        mark = json.loads(marks[0].read_text(encoding="utf-8"))
        self.assertEqual((mark["take_id"], mark["owner_scope"], mark["by"], mark["trashed"]),
                         (TAKE, SCOPE, "artist", ["harbour_0001.mp4", "harbour_0001.flux3.json"]))

    def test_a_removed_take_is_no_source_for_an_upscale_a_finish_or_a_scene_analysis(self) -> None:
        # Its file may be back from the trash: the readers that make new work from a take, or read its file, ask the same
        # question before the ledger row (a direct agent call of upscale or finish included).
        self.assertTrue(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})["ok"])
        shutil.copy(self.trash / "harbour_0001.mp4", self.take)  # the artist puts the file back from the trash
        found = ("row", Path("take.mp4"))
        project = SimpleNamespace(project_id=PROJECT_ID)
        readers = [
            ("_vsr_source", lambda take: self.api._vsr_source(take, PROJECT_ID), self.api._vsr_module.VideoUpscaleError),
            ("_h3f_source", lambda take: self.api._h3f_source(SimpleNamespace(project_id=PROJECT_ID), {"take": take}), self.api._h3f_module.H3FinishError),
            ("_scene_file", lambda take: self.api._scene_file(project, take, None, None), self.api._SceneError),
        ]
        for name, read, refusal in readers:
            with self.subTest(name), mock.patch.object(self.api, "_take_delete_base_" + name.lstrip("_"), return_value=found) as base:
                with self.assertRaises(refusal) as caught:
                    read(TAKE)
                self.assertEqual((getattr(caught.exception, "reason_code", None) or caught.exception.code, base.call_count), ("take_removed", 0))
                self.assertIs(read(OTHER), found)  # a take that is not removed reaches the reader

    def test_a_removed_take_gets_no_settings_file_from_recipe_stamp(self) -> None:
        # Its file may be back from the trash: /recipe/stamp refuses before it reads the take or its folder, as the
        # upscale, finish and scene sources do. A take that is not removed reaches the stamp.
        self.assertTrue(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})["ok"])
        shutil.copy(self.trash / "harbour_0001.mp4", self.take)
        self.ledger.rows[OTHER] = _row(OTHER, None)
        reached = self.api.RecipeError("the stamp was reached")
        with mock.patch.object(self.api, "_v4_take_file", side_effect=reached) as stamp:
            for take_id, answer, calls in ((TAKE, {"error": "That take was deleted", "reason_code": "take_removed"}, 0),
                                           (OTHER, {"error": "Recipe stamping failed: the stamp was reached"}, 1)):
                with self.subTest(take_id):
                    stamp.reset_mock()
                    body = {"path": str(self.take), "recipe": {"prompt": "Harbour crane at dusk"}, "approved_roots": [str(self.project)],
                            "job_id": take_id}
                    self.assertEqual((self.post("/recipe/stamp", body), stamp.call_count), (answer, calls))

    def stamp_body(self, take_id: str) -> dict:
        return {"path": str(self.take), "recipe": {"prompt": "Harbour crane at dusk"}, "approved_roots": [str(self.project)],
                "job_id": take_id}

    def test_recipe_stamp_finds_a_removed_contract3_take_by_the_project_in_its_request(self) -> None:
        # A Contract-3 row keeps project_id empty (the ledger refuses one there); its project is in the frozen request.
        self.ledger.rows[TAKE].project_id = None
        self.assertTrue(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})["ok"])
        shutil.copy(self.trash / "harbour_0001.mp4", self.take)
        with mock.patch.object(self.api, "_v4_take_file", side_effect=self.api.RecipeError("the stamp was reached")) as stamp:
            self.assertEqual((self.post("/recipe/stamp", self.stamp_body(TAKE)), stamp.call_count),
                             ({"error": "That take was deleted", "reason_code": "take_removed"}, 0))

    def test_recipe_stamp_takes_a_studio_job_without_a_row_for_no_removed_take(self) -> None:
        # Without a row a studio job was never deleted here (a delete refuses it): it reaches the stamp, which goes on
        # as for any job it finds no row for.
        never = "studio:" + "3" * 32
        with mock.patch.object(self.api, "_v4_take_file", side_effect=self.api.RecipeError("the stamp was reached")) as stamp:
            self.assertEqual((self.post("/recipe/stamp", self.stamp_body(never)), stamp.call_count),
                             ({"error": "Recipe stamping failed: the stamp was reached"}, 1))

    def test_recipe_stamp_with_a_ledger_that_cannot_be_read_refuses_without_calling_a_take_deleted(self) -> None:
        # Whether the take was deleted cannot be read there: the stamp's own read of the ledger refuses with its sentence.
        with mock.patch.object(self.ledger, "get_record", side_effect=sqlite3.DatabaseError("database disk image is malformed")):
            self.assertEqual(self.post("/recipe/stamp", self.stamp_body(TAKE)),
                             {"error": "Recipe stamping failed: local media or generation ledger is unavailable."})

    def test_an_interrupted_delete_finishes_with_the_files_left(self) -> None:
        self.to_trash("harbour_0001.mp4")
        plan = self.plan()
        self.assertEqual([(f["name"], f["present"]) for f in plan["files"]], [("harbour_0001.mp4", False), ("harbour_0001.flux3.json", True)])
        self.assertIsNone(plan["blocked"])
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertTrue(answer["ok"], answer)
        self.assertEqual((answer["trashed"], answer["left"], self.moved), (["harbour_0001.flux3.json"], [], ["harbour_0001.flux3.json"]))

    def test_a_take_used_in_a_cut_is_refused_with_the_cut_named(self) -> None:
        self.timeline["timelines"][0]["tracks"][0]["items"] = [
            {"type": "clip", "id": "c1", "source": {"kind": "take", "ref": TAKE}},
            {"type": "clip", "id": "c2", "source": {"kind": "take", "ref": TAKE}},
        ]
        plan = self.plan()
        self.assertEqual(plan["blocked"]["reason_code"], "take_in_cut")
        self.assertEqual(plan["used"]["cuts"], [{"name": "Main cut", "clips": 2}])
        self.to_trash("harbour_0001.mp4")
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["reason_code"]), (False, "take_in_cut"))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_unreadable_cuts_refuse_instead_of_deleting_blind(self) -> None:
        with mock.patch.object(self.api, "_timeline_current", side_effect=OSError("locked")):
            self.assertEqual(self.plan()["blocked"]["reason_code"], "cuts_unreadable")

    def test_a_running_take_is_refused_until_it_is_stopped(self) -> None:
        self.ledger.rows[OTHER] = _row(OTHER, None, state="running")
        plan = self.plan(OTHER)
        self.assertEqual((plan["ok"], plan["state"], plan["blocked"]["reason_code"]), (True, "running", "take_running"))
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": OTHER})
        self.assertEqual(answer["reason_code"], "take_running")

    def test_a_take_still_rendering_from_it_is_refused(self) -> None:
        self.ledger.rows[OTHER] = _row(OTHER, None, state="queued", args={"source_job": TAKE})
        self.assertEqual(self.plan()["blocked"]["reason_code"], "take_in_use")

    def test_comparisons_references_and_chains_are_named_but_do_not_stop_it(self) -> None:
        self.reviews.rows = [{"kind": "comparison", "a": {"id": TAKE}, "b": {"id": OTHER}},
                             {"kind": "decision", "take_ids": [TAKE, OTHER], "chosen": OTHER}]
        (self.project / "state").mkdir()
        (self.project / "state" / "references.json").write_text(json.dumps(
            {"schema": "studio.references/1", "revision": 1, "references": [{"name": "FERRY", "key": "ferry", "items": [{"id": TAKE, "kind": "video"}]}]}),
            encoding="utf-8")
        self.store.chains = [{"chain": {"label": "Quay chain", "takes": [{"studio_job_id": TAKE}]}}]
        used = self.plan()["used"]
        self.assertEqual((used["comparisons"], used["decided"], used["references"], used["chains"]), (1, 1, ["FERRY"], ["Quay chain"]))
        self.assertIsNone(self.plan()["blocked"])

    def test_a_file_outside_the_output_folder_changed_or_linked_is_never_offered(self) -> None:
        elsewhere = self.project / "footage" / "harbour_0001.mp4"
        elsewhere.parent.mkdir()
        elsewhere.write_bytes(b"take one picture bytes")
        self.ledger.rows[TAKE] = _row(TAKE, elsewhere, sha256=hashlib.sha256(elsewhere.read_bytes()).hexdigest())
        plan = self.plan()
        self.assertEqual((plan["blocked"]["reason_code"], plan["files"]), ("file_outside_output", []))
        self.ledger.rows[TAKE] = _row(TAKE, self.take, sha256="f" * 64)
        self.assertEqual(self.plan()["blocked"]["reason_code"], "file_changed")
        if hasattr(os, "symlink"):
            link = self.output / "linked.mp4"
            try:
                os.symlink(elsewhere, link)
            except OSError:
                return
            self.ledger.rows[TAKE] = _row(TAKE, link, sha256=hashlib.sha256(elsewhere.read_bytes()).hexdigest())
            self.assertIn(self.plan()["blocked"]["reason_code"], ("file_link", "file_outside_output"))

    def test_another_scopes_take_or_one_without_a_record_is_not_found(self) -> None:
        answer = self.post("/takes/delete/plan", {"owner_scope": "film_owner:scratch", "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["reason_code"]), (False, "take_not_found"))
        # A take the ledger here does not hold (a copied project): no files are vouched for, nothing is recorded.
        self.assertEqual(self.plan("studio:" + "9" * 32)["reason_code"], "take_not_found")
        self.assertEqual(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": "studio:" + "9" * 32})["reason_code"], "take_not_found")
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_hermes_cannot_delete_a_take(self) -> None:
        self.to_trash("harbour_0001.mp4")
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE}, hermes=True)
        self.assertEqual((answer["ok"], answer["reason_code"]), (False, "artist_decision"))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_a_failed_take_the_page_never_sent_is_removed_without_files(self) -> None:
        local = "local-1765900000000-abc123"
        plan = self.plan(local)
        self.assertEqual((plan["ok"], plan["state"], plan["files"], plan["blocked"]), (True, "failed", [], None))
        self.assertTrue(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": local})["ok"])
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [local])

    def test_an_unreadable_mark_removes_nothing_and_blocks_no_other_take(self) -> None:
        self.ledger.rows[OTHER] = _row(OTHER, None, state="failed")
        self.assertTrue(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": OTHER})["ok"])
        bad = self.api._take_removal_file(SCOPE, TAKE)
        bad.write_text("{not json", encoding="utf-8")
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [OTHER])
        self.assertFalse(self.api._take_removed(TAKE, SCOPE))
        self.assertTrue(self.plan()["ok"])

    def test_a_folder_that_cannot_be_reached_is_never_taken_for_a_deleted_file(self) -> None:
        offline = self.root / "offline-drive" / "output"
        self.ledger.rows[TAKE] = _row(TAKE, offline / "harbour_0001.mp4", sha256="a" * 64)
        with mock.patch.object(self.api, "_project_output_dir", return_value=offline):
            plan = self.plan()
            self.assertEqual((plan["blocked"]["reason_code"], plan["files"]), ("folder_unavailable", []))
            answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual(answer["reason_code"], "folder_unavailable")
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_the_same_bytes_as_footage_in_a_cut_count_as_used(self) -> None:
        digest = hashlib.sha256(self.take.read_bytes()).hexdigest()
        self.timeline["timelines"][0]["tracks"][0]["items"] = [{"type": "clip", "id": "c1", "source": {"kind": "media", "ref": "file:" + digest}}]
        plan = self.plan()
        self.assertEqual((plan["blocked"]["reason_code"], plan["used"]["cuts"]), ("take_in_cut", [{"name": "Main cut", "clips": 1}]))

    def test_a_link_above_the_project_folder_is_fine(self) -> None:
        linked = self.root / "linked-home"
        try:
            os.symlink(self.root, linked, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("no symbolic links here")
        via = linked / "Harbour film" / "output" / "harbour_0001.mp4"
        self.ledger.rows[TAKE] = _row(TAKE, via, sha256=hashlib.sha256(self.take.read_bytes()).hexdigest())
        with mock.patch.object(self.api, "_recent_directory", return_value=str(linked / "Harbour film")):
            plan = self.plan()
        self.assertIsNone(plan["blocked"], plan)
        self.assertEqual([f["role"] for f in plan["files"]], ["take", "recipe"])

    def test_hand_made_marks_never_break_the_lists(self) -> None:
        folder = self.api._take_removal_file(SCOPE, TAKE).parent
        folder.mkdir(parents=True)
        (folder / ("d" * 64 + ".json")).write_text("[" * 100_000, encoding="utf-8")
        (folder / ("e" * 64 + ".json")).write_text(json.dumps({"schema": "studio.take-removal/1", "take_id": "\ud800", "owner_scope": SCOPE}), encoding="utf-8")
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])
        with mock.patch.object(self.api, "_take_delete_base_video_media", return_value=[{"item_id": TAKE, "kind": "video"}]):
            self.assertEqual([item["item_id"] for item in self.api._video_media_for_scope(PROJECT_ID, 50)], [TAKE])
        # A ledger that cannot name its folder (a stand-in without a path) removes nothing either.
        with mock.patch.object(self.api, "_comfy_store", return_value=object()):
            self.assertEqual(self.api._takes_removed(SCOPE), set())
            self.assertFalse(self.api._take_removed(TAKE, SCOPE))

    # --- Reused paths, places in Cut, races with the trash, work in flight ------------------------------------------

    def test_a_newer_take_at_the_same_path_gets_its_file_kept_and_only_the_record_is_finished(self) -> None:
        # An earlier run moved the take's files to the trash and stopped before the record; a newer take then got the
        # same name and the same bytes (fixed seed). Its files are never offered; Delete again only records the take.
        digest = hashlib.sha256(self.take.read_bytes()).hexdigest()
        self.to_trash("harbour_0001.mp4", "harbour_0001.flux3.json")
        self.take.write_bytes(b"take one picture bytes")
        newer = _row(OTHER, self.take, sha256=digest)
        newer.created_at = 2_000.0
        self.ledger.rows[OTHER] = newer
        plan = self.plan()
        self.assertEqual((plan["blocked"], plan["files"], plan["path_reused"]), (None, [], True))
        answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertTrue(answer["ok"], answer)
        self.assertTrue(self.take.exists())
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [TAKE])

    def test_another_record_naming_the_same_file_blocks_the_delete(self) -> None:
        # Another, older take of any scope whose record names this very file (the way the file system compares names).
        digest = hashlib.sha256(self.take.read_bytes()).hexdigest()
        other = _row(OTHER, self.output / "HARBOUR_0001.MP4", sha256=digest, project_id=None)
        other.created_at = 500.0
        self.ledger.rows[OTHER] = other
        with mock.patch.object(self.api.os.path, "normcase", side_effect=lambda value: str(value).lower()):
            plan = self.plan()
        self.assertEqual((plan["blocked"]["reason_code"], plan["files"]), ("file_shared", []))
        self.assertEqual(plan["blocked"]["message"], "Another take's record names the same file.")
        # A deleted take's record does not count.
        self.api._take_removal_write("film_owner:scratch", OTHER, [], [])
        with mock.patch.object(self.api.os.path, "normcase", side_effect=lambda value: str(value).lower()):
            self.assertIsNone(self.plan()["blocked"])

    def test_a_take_selected_at_a_shots_place_in_cut_is_refused(self) -> None:
        self.timeline["slots"] = [{"id": "s1", "name": "Shot 1", "shot_id": "sh1", "takes": [OTHER, TAKE], "selected": TAKE}]
        plan = self.plan()
        self.assertEqual((plan["blocked"]["reason_code"], plan["used"]["slots"], plan["used"]["alternatives"]), ("take_in_cut", ["Shot 1"], []))

    def test_a_take_that_is_only_an_alternative_is_deleted_and_can_no_longer_be_swapped_in(self) -> None:
        # A place with several takes: only an alternative may go; it stays listed there as
        # deleted and can no longer be selected (Swap take, by hand and by Hermes, through the same route).
        self.timeline["slots"] = [{"id": "s1", "name": "Shot 1", "shot_id": "sh1", "takes": [TAKE, OTHER], "selected": OTHER}]
        plan = self.plan()
        self.assertIsNone(plan["blocked"])
        self.assertEqual((plan["used"]["slots"], plan["used"]["alternatives"]), ([], ["Shot 1"]))
        self.assertTrue(self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})["ok"])
        swap = [{"op": "swap_take", "clip": "c1", "ref": TAKE, "media_info": {"frames": 48, "width": 1280, "height": 704, "has_audio": False}}]
        with self.assertRaises(self.api.studio_core.ProjectError) as caught:
            self.api._timeline_enrich(swap, PROJECT_ID, self.timeline)
        self.assertEqual((caught.exception.code, getattr(caught.exception, "op_index", None)), ("source_offline", 0))
        self.assertIn("deleted", str(caught.exception))
        # Another take of the place still swaps in.
        with mock.patch.object(self.api, "_take_delete_base_timeline_enrich", side_effect=lambda ops, *a, **k: ops):
            self.assertEqual(self.api._timeline_enrich([{**swap[0], "ref": OTHER}], PROJECT_ID, self.timeline)[0]["ref"], OTHER)

    def test_the_cut_check_passes_every_further_argument_through(self) -> None:
        # 1.3.0's _timeline_enrich takes a fourth argument (reserved); the check in front of it passes on whatever comes.
        ops = [{"op": "swap_take", "clip": "c1", "ref": OTHER}]
        base = mock.Mock(side_effect=lambda ops, *a, **k: ops)
        with mock.patch.object(self.api, "_take_delete_base_timeline_enrich", base):
            self.assertIs(self.api._timeline_enrich(ops, PROJECT_ID, self.timeline, {"slots": ["s1"]}), ops)
            self.assertIs(self.api._timeline_enrich(ops, PROJECT_ID, self.timeline, reserved={"slots": ["s1"]}), ops)
        self.assertEqual(base.call_args_list, [mock.call(ops, PROJECT_ID, self.timeline, {"slots": ["s1"]}),
                                               mock.call(ops, PROJECT_ID, self.timeline, reserved={"slots": ["s1"]})])

    def test_a_delete_that_finished_between_the_plan_and_the_move_answers_already_deleted(self) -> None:
        # Another delete of the same take (another backend process on the same ledger) moved its files and recorded it
        # after this call planned: the mark is read again before refusing, and the answer is that the take is deleted.
        real_plan = self.api._take_delete_plan

        def plan_then_other_delete(request):
            answer = real_plan(request)
            self.to_trash("harbour_0001.mp4", "harbour_0001.flux3.json")
            self.api._take_removal_write(SCOPE, TAKE, ["harbour_0001.mp4", "harbour_0001.flux3.json"], [])
            return answer

        with mock.patch.object(self.api, "_take_delete_plan", side_effect=plan_then_other_delete):
            answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["removed"], answer.get("already"), answer["trashed"]), (True, True, True, []), answer)
        self.assertEqual(self.moved, [])

    def test_a_second_delete_of_the_same_take_at_the_same_time_answers_already_deleted(self) -> None:
        # The artist's Delete and Hermes' request for the same take at once. The second waits for the first, then finds
        # the take recorded. Without that it would plan while the first still runs, find the file gone at the move and
        # refuse with "The take's file changed": the events below let it try exactly that, and wait at most a second
        # each when it cannot.
        real_plan = self.api._take_delete_plan
        second_planned, first_moved, second_answered = threading.Event(), threading.Event(), threading.Event()
        plans: list[int] = []

        def plan(request):
            answer = real_plan(request)
            plans.append(threading.get_ident())
            if len(plans) == 2:
                second_planned.set()
                first_moved.wait(5)
            return answer

        def trash(path: Path) -> None:
            if path.name == "harbour_0001.mp4":
                second_planned.wait(1.0)  # the second delete plans before the first moves the file, if it can
                self.fake_trash(path)
                first_moved.set()
            else:
                second_answered.wait(1.0)  # the first records the take only after the second answered, if it can
                self.fake_trash(path)

        answers: dict[str, dict] = {}

        def delete(name: str) -> None:
            try:
                answers[name] = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
            finally:
                if name == "second":
                    second_answered.set()

        with mock.patch.object(self.api, "_take_delete_plan", side_effect=plan), mock.patch.object(self.api, "_take_trash", side_effect=trash):
            first = threading.Thread(target=delete, args=("first",))
            first.start()
            while not plans and first.is_alive():
                time.sleep(0.01)
            second = threading.Thread(target=delete, args=("second",))
            second.start()
            first.join(30)
            second.join(30)
        self.assertEqual((answers["first"]["ok"], answers["first"]["trashed"]), (True, ["harbour_0001.mp4", "harbour_0001.flux3.json"]), answers)
        self.assertEqual((answers["second"]["ok"], answers["second"].get("reason_code"), answers["second"].get("already")), (True, None, True), answers)
        self.assertEqual(self.moved, ["harbour_0001.mp4", "harbour_0001.flux3.json"])
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [TAKE])

    def test_a_take_file_replaced_after_the_plan_is_never_moved(self) -> None:
        # The file under the take's name is replaced between the plan and the move (another program writes a new file of
        # the same size there): the check right before the move refuses, nothing moves, nothing is recorded.
        real_plan = self.api._take_delete_plan

        def plan_then_replace(request):
            answer = real_plan(request)
            fresh = self.output / "replacement.tmp"
            fresh.write_bytes(b"other picture bytes!!!")
            os.replace(fresh, self.take)
            return answer

        with mock.patch.object(self.api, "_take_delete_plan", side_effect=plan_then_replace):
            answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["reason_code"]), (False, "file_changed"), answer)
        self.assertEqual((self.moved, self.take.read_bytes()), ([], b"other picture bytes!!!"))
        self.assertTrue((self.output / "harbour_0001.flux3.json").exists())
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_a_take_file_replaced_with_the_same_size_and_time_is_never_moved(self) -> None:
        # As shutil.copy2 or robocopy leave a copy: another file of the same size with the old modification time. Only
        # the file id (device and number) tells it from the one the plan measured.
        real_plan = self.api._take_delete_plan

        def plan_then_replace(request):
            answer = real_plan(request)
            before = os.stat(self.take)
            fresh = self.output / "replacement.tmp"
            fresh.write_bytes(b"other picture bytes!!!")
            os.replace(fresh, self.take)
            os.utime(self.take, ns=(before.st_atime_ns, before.st_mtime_ns))
            after = os.stat(self.take)
            self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))
            self.assertNotEqual((after.st_dev, after.st_ino), (before.st_dev, before.st_ino))
            return answer

        with mock.patch.object(self.api, "_take_delete_plan", side_effect=plan_then_replace):
            answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["reason_code"]), (False, "file_changed"), answer)
        self.assertEqual((self.moved, self.take.read_bytes()), ([], b"other picture bytes!!!"))
        self.assertTrue((self.output / "harbour_0001.flux3.json").exists())
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_a_trash_that_reports_not_found_while_the_take_file_is_there_changes_nothing(self) -> None:
        # Something the trash needed was missing (FileNotFoundError), but the take file is still in its folder: refused,
        # its companions stay, nothing is recorded.
        def missing(path: Path) -> None:
            raise FileNotFoundError(2, "No such file or directory", str(self.root / "Trash" / "files"))

        with mock.patch.object(self.api, "_take_trash", side_effect=missing):
            answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
        self.assertEqual((answer["ok"], answer["reason_code"]), (False, "not_moved"), answer)
        self.assertEqual((self.take.exists(), (self.output / "harbour_0001.flux3.json").exists()), (True, True))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_work_in_flight_that_cannot_be_read_refuses_instead_of_deleting_blind(self) -> None:
        # The video line, or the ledger's takes still submitting, waiting or running (the ledger's other reads work).
        real_ledger = self.api._take_delete_ledger

        def ledger(where, params, keep, **named):
            if "request_json" in named.get("fields", ()):
                raise OSError("database is locked")
            return real_ledger(where, params, keep, **named)

        for broken, fails in (("_vq_read", OSError("database is locked")), ("_take_delete_ledger", ledger)):
            with self.subTest(broken), mock.patch.object(self.api, broken, side_effect=fails):
                self.assertEqual(self.plan()["blocked"], {"reason_code": "work_unreadable", "message": "The takes in flight cannot be read."})
                answer = self.post("/takes/delete", {"owner_scope": SCOPE, "take_id": TAKE})
                self.assertEqual((answer["ok"], answer["reason_code"]), (False, "work_unreadable"))
        self.assertEqual((self.moved, self.take.exists()), ([], True))
        self.assertEqual(self.post("/takes/removed", {"owner_scope": SCOPE})["take_ids"], [])

    def test_a_continuation_naming_the_file_by_path_counts_while_it_runs(self) -> None:
        self.ledger.rows[OTHER] = _row(OTHER, None, state="running", args={"source": {"path": str(self.take)}})
        self.assertEqual(self.plan()["blocked"]["reason_code"], "take_in_use")

    def test_a_running_take_beyond_the_recent_window_is_seen(self) -> None:
        self.ledger.rows[OTHER] = _row(OTHER, None, state="queued", project_id="prj_" + "b" * 32, args={"source_job": TAKE})
        with mock.patch.object(self.ledger, "list_recent", return_value=[]):
            self.assertEqual(self.plan()["blocked"]["reason_code"], "take_in_use")

    def test_a_take_waiting_in_the_video_line_counts(self) -> None:
        line = [{"studio_job_id": OTHER, "state": "waiting", "request_json": json.dumps({"args": {"prepend_from": str(self.take)}})}]
        with mock.patch.object(self.api, "_vq_read", return_value=line):
            self.assertEqual(self.plan()["blocked"]["reason_code"], "take_in_use")

    def test_loose_work_footage_in_a_known_projects_cut_counts_and_unread_projects_are_named(self) -> None:
        downloads = self.root / "Downloads"
        downloads.mkdir()
        video = downloads / "video.mp4"
        video.write_bytes(b"loose take bytes")
        digest = hashlib.sha256(video.read_bytes()).hexdigest()
        self.ledger.rows[OTHER] = _row(OTHER, video, sha256=digest, project_id=None)
        other_project = "prj_" + "c" * 32
        self.recents.entries = [{"project_id": other_project, "name": "Ferry film", "directory": str(self.root / "Ferry film")},
                                {"project_id": "prj_" + "d" * 32, "name": "Locked film", "directory": str(self.root / "Locked film")}]
        self.other_cuts[other_project] = {"timelines": [{"id": "t", "name": "Rough cut", "tracks": [{"id": "v1", "items": [
            {"type": "clip", "id": "c1", "source": {"kind": "media", "ref": "file:" + digest}}]}]}], "slots": []}
        self.other_cuts["prj_" + "d" * 32] = OSError("locked")
        plan = self.post("/takes/delete/plan", {"owner_scope": "film_owner:scratch", "take_id": OTHER})
        self.assertEqual(plan["blocked"]["reason_code"], "take_in_cut")
        self.assertEqual(plan["used"]["cuts"], [{"name": "Ferry film › Rough cut", "clips": 1}])
        self.assertEqual(plan["used"]["unchecked"], ["The cuts of 1 project could not be read.", *NEVER_READ])


class TakeDeleteContract4Tests(unittest.TestCase):
    """A Contract-4 take names its file only in its private record: the plan reads it from there, also once the file is
    already in the trash (an interrupted delete), through the real PrivateOperations."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def test_the_record_names_the_published_file_without_reading_it(self) -> None:
        from tests.backend.test_r128_fresh_profile_key import _ready_take

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        output = base / "output"
        output.mkdir()
        ops = self.api.PrivateOperations(hermes_home=base / "hermes-home")
        row = _ready_take(ops, output, client="cr-delete", studio="studio:" + "c" * 32, data=b"contract four take")
        row.state, row.row_contract = "ready", 4
        digest = hashlib.sha256(b"contract four take").hexdigest()
        with mock.patch.object(self.api, "_private_ops", return_value=ops):
            self.assertEqual(self.api._take_delete_main(row), (output / "take.mp4", digest, len(b"contract four take")))
            (output / "take.mp4").rename(base / "take-in-trash.mp4")
            self.assertEqual(self.api._take_delete_main(row), (output / "take.mp4", digest, len(b"contract four take")))
            with self.assertRaises(self.api.PrivateOperationError):
                ops.saved_path_for_receipt(ops.load_for_job(row))  # the verifying read refuses a missing file

    def test_a_newer_contract_4_take_at_the_same_path_is_found_by_its_record(self) -> None:
        from tests.backend.test_r128_fresh_profile_key import _ready_take

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        output = base / "output"
        output.mkdir()
        ops = self.api.PrivateOperations(hermes_home=base / "hermes-home")
        first = _ready_take(ops, output, client="cr-first", studio="studio:" + "c" * 32, data=b"same bytes")
        (output / "take.mp4").rename(base / "in-trash.mp4")  # an interrupted delete moved it; the name is free again
        second = _ready_take(ops, output, client="cr-second", studio="studio:" + "d" * 32, data=b"same bytes")
        rows = {}
        for row, at in ((first, 1_000.0), (second, 2_000.0)):
            row.state, row.row_contract, row.created_at, row.published_path, row.request = "ready", 4, at, None, {}
            rows[row.studio_job_id] = row
        ledger = SimpleNamespace(path=base / "ledger" / "generation-jobs.sqlite3", all_records=lambda: list(rows.values()),
                                 get_record=lambda job_id: rows[job_id])
        with mock.patch.object(self.api, "_private_ops", return_value=ops), mock.patch.object(self.api, "_comfy_store", return_value=ledger):
            owners = self.api._take_delete_path_owners(first.studio_job_id, output / "take.mp4")
        self.assertEqual([(row.studio_job_id, known) for row, known in owners], [(second.studio_job_id, True)])


if __name__ == "__main__":
    unittest.main()
