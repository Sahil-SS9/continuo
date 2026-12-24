"""Lane w45-s9 item 1: the jobs of an agent's edit through the page are by Hermes; never contacts ComfyUI.

Seen (w45-s7 report): ``generate_edit``, ``outpaint_edit``, ``regenerate_layer``, ``run_edit_boxes`` and ``run_command``
ack with ``applied.started`` and no job id; the pane submits ``/image/edit`` (or a Generate) afterwards, so none of
those jobs was noted as Hermes', not even the first. Now the tool writes the same bounded, expiring grant s7 built for
Vary when it enqueues such an action (the number of jobs from the payload, or the state it was sent against), the pane
names the action on the submits it causes (``bridge_action_id``), and the route notes Hermes only against the grant.

Per action the same security rule as s7: a submit naming an action no tool started stays the artist's; a grant covers
only its number of jobs; an expired grant grants nothing; a malformed id is refused before the ledger; a grant only
ever notes Hermes (a job the artist sent first under a used-up grant stays the artist's).
"""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.backend import test_image_bridge as bridge_tests
from tests.backend.helpers import start_backend_fresh
from tests.backend import test_image_edit as support
from tests.backend.exact_ops_fixture import carry, pane_operation

ACTIONS = {
    # action: (payload, state overrides, jobs the grant covers)
    "generate_edit": ({"operation": "fill", "prompt": "a hat", "variants": 2}, {}, 2),
    "outpaint_edit": ({"left": 64, "variants": 3}, {}, 3),
    "run_edit_boxes": ({"variants": 1}, {}, 1),
    "regenerate_layer": ({"layer": 2}, {"develop": {
        "light": {"exposure": 0.4, "contrast": 25, "highlights": -50, "shadows": 40, "whites": 15, "blacks": -20}, "neutral": False,
        "generative": {"job": None, "layers": [
            {"id": 1, "operation": "fill", "prompt": "a hat", "variants": 4, "variant": 0, "on": True, "ready": True},
            {"id": 2, "operation": "fill", "prompt": "a hat", "variants": 2, "variant": 0, "on": True, "ready": True}]}}}, 2),
    "run_command": ({"id": "generate"}, {}, 1),
}


class BridgeJobAuthorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        records = tempfile.TemporaryDirectory()
        self.addCleanup(records.cleanup)
        # Its own Hermes home too: the Image bridge store lives there, and a pane snapshot left in the session's
        # home made every later bridge test in the same process see two Image panes (image_window_ambiguous).
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": records.name, "HERMES_HOME": home.name})
        env.start()
        self.addCleanup(env.stop)
        start_backend_fresh()
        self.addCleanup(start_backend_fresh)  # other files use the kept backend; bound to this home it refuses them
        self.scene = support.RouteTests()  # /image/edit on a real composition root with a fake engine
        await self.scene.asyncSetUp()
        self.api = self.scene.api
        self.agent = bridge_tests._load("w45_s9_image_agent", bridge_tests.AGENT_PATH)
        self.store = self.agent._image_bridge_store()
        self.window = "win_" + "8" * 32

    async def asyncTearDown(self) -> None:
        await self.scene.asyncTearDown()

    # -- the Hermes tool hands an action to a stand-in pane, which acks it (started, no job id) -------------------
    def tool(self, action: str, ok: bool = True) -> str:
        payload, state, _jobs = ACTIONS[action]
        self.store.write_snapshot(self.window, bridge_tests.snapshot(**state))
        seen: list[str] = []
        stop = threading.Event()
        answer = bridge_tests.ack(applied={"started": True}) if ok else bridge_tests.ack(ok=False, reason_code="image_edit_not_ready", message="No area selected", applied=None)

        def pane():
            while not stop.is_set():
                for row in self.store.pending_actions(self.window):
                    seen.append(row["action_id"])
                    carry(self, row)  # w47-r2: the pane knows the ids only from the action it sees
                    self.store.ack_action(self.window, row["action_id"], answer)
                time.sleep(0.02)

        thread = threading.Thread(target=pane, daemon=True)
        thread.start()
        try:
            out = json.loads(self.agent._handle_image_action({"action": action, "payload": payload}))
        finally:
            stop.set()
            thread.join(1)
        self.assertEqual(out["ok"], ok, out)
        return seen[-1]

    # -- the page submits the jobs the action causes -----------------------------------------------------------------
    async def edit(self, action_id: str | None, variants: int, **over) -> list[str]:
        body = self.scene.body(variants=variants, **over)
        if "operation_id" not in over:  # w47-q4 item 1: as the real pane, the id the action carried
            body["operation_id"] = pane_operation(self, action_id, "edit")
        if action_id is not None:
            body["bridge_action_id"] = action_id
        response = await self.scene.http.post("/image/edit", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return [v["image_producer_job_id"] for v in response.json()["variants"]]

    async def generate(self, action_id: str | None) -> list[str]:
        body = {"schema": support.OP_SCHEMA, "kind": "image_producer_submit", "owner_scope": support.SCOPE,
                "operation_id": pane_operation(self, action_id, "submit"),  # w47-q4 item 1: as the real pane, the id the action carried
                "prompt": "a red apple", "seed": 3, "width": 1024, "height": 1024}
        if action_id is not None:
            body["bridge_action_id"] = action_id
        response = await self.scene.http.post("/projects/image-producer/submit", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return [response.json()["image_producer_job_id"]]

    async def submit(self, action: str, action_id: str | None, jobs: int) -> list[str]:
        if action == "run_command":
            made: list[str] = []
            for _ in range(jobs):
                made += await self.generate(action_id)
            return made
        return await self.edit(action_id, jobs)

    def authors(self, ids: list[str]) -> list[str]:
        rows = [{"job_id": i} for i in ids]
        self.api._job_authors_apply(rows)
        return [row["by"] for row in rows]

    # -- per action ----------------------------------------------------------------------------------------------
    def test_the_number_of_jobs_is_derived_per_action(self) -> None:
        for action, (payload, state, jobs) in ACTIONS.items():
            self.assertEqual(self.agent._granted_jobs(action, payload, bridge_tests.snapshot(**state)), jobs, action)
        self.assertEqual(self.agent._granted_jobs("generate_edit", {"operation": "remove"}, {}), 4, "no variants given: the pane's most")
        self.assertEqual(self.agent._granted_jobs("run_edit_boxes", {}, {"edit": {"boxes": {"variants": 3}}}), 3, "the Box panel's own count")
        self.assertEqual(self.agent._granted_jobs("regenerate_layer", {"layer": 9}, {}), 4, "an unknown layer: the pane's most")
        for action, payload in (("run_command", {"id": "styles"}), ("set_edit_boxes", {}), ("generate", {}), ("accept_outpaint", {})):
            self.assertEqual(self.agent._granted_jobs(action, payload, {}), 0, action)

    async def test_every_job_of_an_agent_action_is_by_hermes(self) -> None:
        for action, (_payload, _state, jobs) in ACTIONS.items():
            with self.subTest(action=action):
                ids = await self.submit(action, self.tool(action), jobs)
                self.assertEqual(self.authors(ids), ["hermes"] * jobs)

    async def test_a_grant_covers_only_its_number_of_jobs(self) -> None:
        for action, (_payload, _state, jobs) in ACTIONS.items():
            with self.subTest(action=action):
                action_id = self.tool(action)
                ids = await self.submit(action, action_id, jobs)
                extra = await self.submit(action, action_id, 1)  # one more under a used-up grant
                self.assertEqual(self.authors(ids + extra), ["hermes"] * jobs + ["artist"])

    async def test_a_submit_naming_an_action_no_tool_started_stays_the_artists(self) -> None:
        for action in ACTIONS:
            with self.subTest(action=action):
                ids = await self.submit(action, "act_" + secrets.token_hex(16), 1)
                self.assertEqual(self.authors(ids), ["artist"])

    async def test_a_plain_page_edit_stays_the_artists(self) -> None:
        self.assertEqual(self.authors(await self.edit(None, 2)), ["artist", "artist"])

    async def test_an_expired_grant_grants_nothing(self) -> None:
        for action in ACTIONS:
            with self.subTest(action=action):
                action_id = self.tool(action)
                with mock.patch.object(self.api.time, "time", return_value=time.time() + 2 * 3600):
                    ids = await self.submit(action, action_id, 1)
                self.assertEqual(self.authors(ids), ["artist"])

    async def test_a_refused_action_leaves_no_grant(self) -> None:
        for action in ACTIONS:
            with self.subTest(action=action):
                action_id = self.tool(action, ok=False)
                self.assertEqual(self.authors(await self.submit(action, action_id, 1)), ["artist"])

    async def test_a_malformed_action_id_is_refused_before_the_ledger(self) -> None:
        submits = len(self.scene.engine.submits)
        for bad in ("../act", "act_" + "G" * 32, "act_" + "a" * 31, 7):
            body = {**self.scene.body(variants=1), "bridge_action_id": bad}
            self.assertEqual((await self.scene.http.post("/image/edit", json=body)).status_code, 422, bad)
        self.assertEqual(len(self.scene.engine.submits), submits)
        self.assertEqual(self.api._edit_store().get(self.api._edit_contract_module().edit_id_for(support.SCOPE, "imgop_" + "0" * 32)), None)

    async def test_a_grant_never_makes_a_job_the_artists_and_never_takes_over_the_artists_job(self) -> None:
        artist = await self.edit(None, 1)
        action_id = self.tool("generate_edit")
        ids = await self.edit(action_id, 2)
        self.assertEqual(self.authors(artist + ids), ["artist", "hermes", "hermes"])
        connection = sqlite3.connect(str(self.api._job_authors_path()))
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM job_authors WHERE by = 'artist' AND job_id IN (SELECT job_id FROM vary_grant_jobs)").fetchone()[0], 0)
        finally:
            connection.close()

    async def test_a_grant_row_the_previous_code_wrote_grants_nothing_now(self) -> None:
        # Changed by w47-r2 item 2 (cold review H2): a 1.1.x grant was bound by first use (it marked whatever the page
        # sent first, here ["hermes", "artist"]); it expires at the upgrade, so its operations are the artist's.
        action_id = "act_" + secrets.token_hex(16)
        path: Path = self.api._job_authors_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path))
        try:
            with connection:  # exactly w45-s7's _grant_hermes_vary statements
                connection.execute("CREATE TABLE IF NOT EXISTS vary_grants (action_id TEXT PRIMARY KEY, cells INTEGER NOT NULL, expires REAL NOT NULL)")
                connection.execute("INSERT OR REPLACE INTO vary_grants (action_id, cells, expires) VALUES (?, ?, ?)", (action_id, 1, time.time() + 3600))
        finally:
            connection.close()
        self.assertEqual(self.authors(await self.edit(action_id, 2)), ["artist", "artist"])


if __name__ == "__main__":
    unittest.main()
