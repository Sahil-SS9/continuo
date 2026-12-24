"""WP1 job truth: the backend, not the pane, owns an image job's state.

Ghost jobs: a ledger row left ``running`` because the pane that submitted it
stopped polling (reload, project switch, network error).  The Jobs list now
reconciles the scope's own unfinished rows through the coordinator, sweeps
every one of them on the first list after the backend starts, stamps ledger
times (migration-safe for old rows) and exposes Stop as
``POST /projects/image-producer/cancel``.  Real root, real ledger; only the
provider adapter is faked.
"""
from __future__ import annotations

import asyncio
import importlib
import secrets
import contextlib
import sqlite3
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


class JobTruthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _png(1024, 1024)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        home = base / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        self.adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        self.client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=home)
            patch.start(); self.addCleanup(patch.stop)

        self.submits = 0
        self.polls: list[str] = []
        self.cancels: list[str] = []
        self.poll_kind: dict[str, str] = {}
        self.default_kind = "running"
        self.cancel_answer: object = {"cancelled": True}
        test = self

        async def fake_submit(adapter_self, **kwargs):
            test.submits += 1
            return test.adapter_module.SubmitOutcome("accepted", provider_prompt_id="prompt-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            test.polls.append(provider_prompt_id)
            kind = test.poll_kind.get(provider_prompt_id, test.default_kind)
            if kind == "missing":
                return test.adapter_module.PollOutcome("missing", "missing", reason="job_lost")
            if kind == "running":
                return test.adapter_module.PollOutcome("running", "running")
            if kind == "transport":
                return test.adapter_module.PollOutcome("transport_error", "missing", reason="unreachable")
            return test.adapter_module.PollOutcome("ready", "ready", output_identity={
                "filename": "ComfyUI_temp_" + provider_prompt_id[-6:] + "_.png", "subfolder": "", "type": "temp",
                "mime_type": "image/png", "extension": ".png"})

        async def fake_view(client_self, output_ref):
            return type(test).png

        async def fake_cancel_prompt(client_self, prompt_id):
            test.cancels.append(prompt_id)
            if isinstance(test.cancel_answer, Exception):
                raise test.cancel_answer
            return test.cancel_answer

        async def fake_interrupt(client_self, prompt_id):
            test.cancels.append("interrupt:" + prompt_id)
            return {"cancelled": True}

        for target, name, value in (
            (self.adapter_module.Krea2CreateAdapter, "submit", fake_submit),
            (self.adapter_module.Krea2CreateAdapter, "poll", fake_poll),
            (self.client_module.ComfyUIClient, "view", fake_view),
            (self.client_module.ComfyUIClient, "cancel_prompt", fake_cancel_prompt),
            (self.client_module.ComfyUIClient, "interrupt_prompt", fake_interrupt),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)

        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        project_dir = base / "project"; project_dir.mkdir()
        created = self.root._project_store.create_project(project_dir, "Owner")
        self.project_id = created["project"]["project_id"]
        self.scope = "film_owner:" + self.project_id
        self.root.open_project(project_dir, expected_project_id=self.project_id)
        patch = mock.patch.object(self.api, "_video_jobs_for_scope", return_value=[])
        patch.start(); self.addCleanup(patch.stop)
        self.now = [1_000.0]
        for name, value in (
            ("_READY_COLLECT_LAST_TRY", {}), ("_RECONCILE_LAST_TRY", {}), ("_RECONCILE_SWEPT_SCOPES", set()),
            ("_ready_collect_clock", lambda: self.now[0]),
        ):
            patch = mock.patch.object(self.api, name, value)
            patch.start(); self.addCleanup(patch.stop)
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    # ------------------------------------------------------------------ helpers
    def post(self, path: str, body: dict):
        async def call():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as client:
                return await client.post(path, json=body)
        return asyncio.run(call())

    def handoff(self, scope: str):
        return self.api._image_operations_handoff(self.root, scope)

    def ghost(self, scope: str | None = None, prompt: str = "a red apple") -> tuple[str, str]:
        """A run ComfyUI accepted and the pane stopped following while running."""
        scope = scope or self.scope
        body = self.post("/projects/image-producer/submit", {
            "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": scope,
            "operation_id": "imgop_" + secrets.token_hex(16), "prompt": prompt,
            "seed": 42, "width": 1024, "height": 1024}).json()
        self.assertNotIn("error", body, body)
        job_id = body["image_producer_job_id"]
        coordinator = self.handoff(scope).producer_coordinator()
        self.default_kind = "running"
        job = asyncio.run(coordinator.status(job_id))
        self.assertEqual(job["state"], "running")
        return job_id, job["provider"]["prompt_id"]

    def ledger(self, job_id: str, scope: str | None = None) -> dict:
        return self.handoff(scope or self.scope).producer_jobs().get_job(job_id)

    def listed(self, scope: str | None = None) -> dict:
        payload = self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": scope or self.scope}).json()
        self.assertEqual(payload["sources"]["image"], "ok", payload)
        return {row["job_id"]: row for row in payload["jobs"] if row["module"] == "image"}

    def cancel(self, job_id: str, scope: str | None = None):
        return self.post("/projects/image-producer/cancel", {
            "schema": SCHEMA, "kind": "image_producer_cancel", "owner_scope": scope or self.scope,
            "image_producer_job_id": job_id})

    # ------------------------------------------------------------------ J1 ghost jobs
    def test_ghost_running_row_finished_in_comfyui_leaves_running_after_one_list(self) -> None:
        job_id, prompt = self.ghost()
        self.poll_kind[prompt] = "ready"
        rows = self.listed()
        self.assertEqual(rows[job_id]["state"], "done", rows[job_id])
        self.assertIn(self.ledger(job_id)["state"], {"ready", "published"})
        self.assertEqual(self.submits, 1, "reconciling must never submit")

    def test_ghost_row_comfyui_forgot_ends_job_lost(self) -> None:
        job_id, prompt = self.ghost()
        self.poll_kind[prompt] = "missing"
        rows = self.listed()
        job = self.ledger(job_id)
        self.assertEqual((job["state"], job["quarantine_reason"]), ("quarantined", "job_lost"))
        self.assertEqual(rows[job_id]["state"], "failed")
        self.assertEqual(rows[job_id]["error"], "job_lost")

    def test_unreachable_comfyui_keeps_the_row_running(self) -> None:
        job_id, prompt = self.ghost()
        self.poll_kind[prompt] = "transport"
        rows = self.listed()
        self.assertEqual(rows[job_id]["state"], "running", "a transport failure is not proof the run is gone")

    def test_startup_sweep_then_bounded_and_throttled_per_call(self) -> None:
        ids = [self.ghost(prompt=f"apple {n}") for n in range(13)]
        self.polls.clear()
        self.listed()  # first list after start: the sweep reaches all of them
        self.assertEqual(sorted(self.polls), sorted(prompt for _job, prompt in ids))
        self.polls.clear()
        self.listed()  # immediately again: throttled
        self.assertEqual(self.polls, [])
        self.now[0] += self.api._RECONCILE_RETRY_SECONDS + 1
        self.listed()
        self.assertEqual(len(self.polls), self.api._RECONCILE_PER_CALL, "after the sweep each call is bounded")

    def test_reconcile_never_touches_another_scope(self) -> None:
        foreign, prompt = self.ghost(SCRATCH, "scratch apple")
        self.poll_kind[prompt] = "missing"
        self.polls.clear()
        self.listed()
        self.assertEqual(self.polls, [])
        self.assertEqual(self.ledger(foreign, SCRATCH)["state"], "running")

    # ------------------------------------------------------------------ J2 timestamps
    def test_rows_carry_created_submitted_and_updated_times(self) -> None:
        job_id, prompt = self.ghost()
        row = self.listed()[job_id]
        self.assertIsInstance(row["created_at"], float)
        self.assertIsInstance(row["started_at"], float)
        self.assertIsNone(row["finished_at"])
        self.poll_kind[prompt] = "missing"
        self.now[0] += 60
        row = self.listed()[job_id]
        self.assertIsInstance(row["finished_at"], float)
        self.assertGreaterEqual(row["finished_at"], row["created_at"])

    def test_time_columns_migrate_onto_an_existing_ledger_without_touching_rows(self) -> None:
        store_module = importlib.import_module(own_name("film_suite_generation") + ".image_job_store")
        contract = importlib.import_module(own_name("film_suite_generation") + ".image_contract")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "ledger.sqlite3"
            store = store_module.ImageProducerJobStore(path)
            basis = {"context_id": "imgctx_" + "1" * 32, "work_id": "imgwork_" + "2" * 32,
                     "basis_kind": "saved_revision", "revision_id": "imgrev_" + "3" * 32,
                     "draft_generation": None, "basis_content_sha256": "9" * 64}
            snapshot = contract.build_snapshot("old row", 7, 16, 16, basis,
                                               {"mode": "current", "owner_token": "t", "expected_revision": 0})
            job, _ = store.accept("old-key", snapshot, client_request_id="old-key")
            # Make it look like a ledger written before the columns existed.
            with contextlib.closing(sqlite3.connect(path)) as connection:
                for name in ("created_at", "submitted_at", "updated_at"):
                    connection.execute(f"ALTER TABLE image_producer_jobs DROP COLUMN {name}")
                connection.commit()
                before = connection.execute("SELECT job_json, state FROM image_producer_jobs").fetchall()
                version = connection.execute("PRAGMA user_version").fetchone()[0]
            reopened = store_module.ImageProducerJobStore(path)
            with contextlib.closing(sqlite3.connect(path)) as connection:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(image_producer_jobs)")}
                after = connection.execute("SELECT job_json, state FROM image_producer_jobs").fetchall()
                self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], version)
            self.assertTrue({"created_at", "submitted_at", "updated_at"} <= columns)
            self.assertEqual(before, after, "the validated envelope stays byte-identical")
            self.assertEqual(reopened.get_job(job["image_producer_job_id"])["state"], "accepted")
            self.assertEqual(reopened.job_times([job["image_producer_job_id"]])[job["image_producer_job_id"]],
                             {"created_at": None, "submitted_at": None, "updated_at": None})
            reopened.mark_submitting(job["image_producer_job_id"])
            stamped = reopened.job_times([job["image_producer_job_id"]])[job["image_producer_job_id"]]
            self.assertIsNone(stamped["created_at"], "an old row's creation time is unknown, never guessed")
            self.assertIsInstance(stamped["updated_at"], float)
            store_module.ImageProducerJobStore(path).close()  # a third open is a no-op
            reopened.close(); store.close()

    # ------------------------------------------------------------------ G4 Stop
    def test_cancel_route_stops_the_owned_prompt(self) -> None:
        job_id, prompt = self.ghost()
        response = self.cancel(job_id)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["state"], "cancelled")
        self.assertEqual(response.json()["kind"], "image_producer_cancel_result")
        self.assertEqual(self.cancels, [prompt])
        self.assertEqual(self.ledger(job_id)["state"], "cancelled")
        self.assertEqual(self.listed()[job_id]["state"], "cancelled")

    def test_cancel_falls_back_to_interrupt_on_a_comfyui_without_jobs_api(self) -> None:
        job_id, prompt = self.ghost()
        self.cancel_answer = self.client_module.ComfyClientError("ComfyUI HTTP 404", reason_code="unreachable", http_status=404)
        response = self.cancel(job_id).json()
        self.assertEqual(response["state"], "cancelled")
        self.assertEqual(self.cancels, [prompt, "interrupt:" + prompt])

    def test_cancel_unreachable_leaves_the_job_and_finished_job_unchanged(self) -> None:
        job_id, prompt = self.ghost()
        self.cancel_answer = self.client_module.ComfyClientError("down", reason_code="unreachable")
        self.assertEqual(self.cancel(job_id).json()["state"], "running")
        self.poll_kind[prompt] = "missing"
        self.listed()
        self.cancels.clear()
        self.assertEqual(self.cancel(job_id).json()["state"], "quarantined")
        self.assertEqual(self.cancels, [], "a finished job is never sent to ComfyUI")

    def test_cancel_of_another_scope_or_unknown_job_is_job_unknown(self) -> None:
        foreign, _prompt = self.ghost(SCRATCH, "scratch apple")
        for job_id in (foreign, "imgjob_" + "0" * 32):
            response = self.cancel(job_id)
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["error"]["code"], "job_unknown")
        self.assertEqual(self.ledger(foreign, SCRATCH)["state"], "running")
        self.assertEqual(self.cancels, [])

    def test_cancel_rejects_malformed_bodies(self) -> None:
        for bad in (
            {"schema": SCHEMA, "kind": "image_producer_status", "owner_scope": self.scope, "image_producer_job_id": "imgjob_" + "0" * 32},
            {"schema": SCHEMA, "kind": "image_producer_cancel", "owner_scope": self.scope, "image_producer_job_id": "x"},
            {"schema": SCHEMA, "kind": "image_producer_cancel", "owner_scope": self.scope, "image_producer_job_id": "imgjob_" + "0" * 32, "prompt_id": "p"},
        ):
            self.assertIn(self.post("/projects/image-producer/cancel", bad).status_code, (400, 422))

    def test_agent_tool_maps_to_the_cancel_route(self) -> None:
        import importlib.util
        from tests.backend.helpers import repository_root
        spec = importlib.util.spec_from_file_location("job_truth_agent_tools", repository_root() / "backend/film-suite/agent_tools.py")
        tools = importlib.util.module_from_spec(spec); spec.loader.exec_module(tools)
        entry = next(item for item in tools.ROUTE_TOOLS if item[0] == "continuo_image_cancel")
        self.assertEqual(entry[1:3], ("POST", "/projects/image-producer/cancel"))
        schema = tools.schemas_for(self.api)["continuo_image_cancel"]["parameters"]
        self.assertEqual(set(schema["properties"]), {"schema", "kind", "owner_scope", "image_producer_job_id"})
        docs = (repository_root() / "docs/references/AGENT-TOOLS.md").read_text(encoding="utf-8")
        self.assertIn("`continuo_image_cancel` | POST | `/projects/image-producer/cancel`", docs)


if __name__ == "__main__":
    unittest.main()
