"""Lane w45-s7 item 1 (HER-101): every cell of a Vary the Hermes tool started is by Hermes; never contacts ComfyUI.

Seen: the page acks an agent Vary once cell 1 is accepted and submits cells 2..N afterwards; the tool noted only the
acked ``first_job_id``, so cells 2..N read "by artist" in Media and Jobs. Now the tool, when it hands a ``vary`` action
to the pane, records a grant (action id, number of cells, expiry) in the job-authors table; the pane sends that action id
with each cell's submit (``bridge_action_id``), and the submit route notes the cell as Hermes' only against that grant:
at most one job per value, only for a ``vary`` action the tool itself enqueued. A page submit that names any other id
(made up, a generate action, a grant already used up) stays the artist's; the field can never make a job the artist's.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.backend import test_image_bridge as bridge_tests
from tests.backend.helpers import start_backend_fresh
from tests.backend import test_image_routes as route_tests
from tests.backend.exact_ops_fixture import carry, pane_operation

_Submit = route_tests.ImageProducerSubmitRouteTests  # used below; removed from the module so it is not collected twice


def job(n: int) -> str:
    return "imgjob_" + format(n, "x").rjust(32, "0")


class VaryAuthorTests(unittest.TestCase):
    setUpClass = classmethod(route_tests.ImageRouteTests.setUpClass.__func__)
    run_async = route_tests.ImageRouteTests.run_async
    _resolve_project_directory = route_tests.ImageRouteTests._resolve_project_directory
    _post = _Submit._post
    _payload = _Submit._payload

    def setUp(self) -> None:
        records = tempfile.TemporaryDirectory()
        self.addCleanup(records.cleanup)
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": records.name, "HERMES_HOME": home.name})
        env.start()
        self.addCleanup(env.stop)
        start_backend_fresh()
        route_tests.ImageRouteTests.setUp(self)  # after it: the fresh start drops an earlier image root
        self.agent = bridge_tests._load("w45_s7_image_agent", bridge_tests.AGENT_PATH)
        self.store = self.agent._image_bridge_store()
        self.window = "win_" + "9" * 32
        self.ops = 0

    # -- the Hermes tool hands an action to a stand-in pane, which acks it ------------------------------------
    def tool(self, action: str, payload: dict, applied: dict) -> tuple[dict, str]:
        # w45-s20 item 1: a grant is bound to the owner the action was sent against; the pane's cells are submitted
        # under the same owner (vary-max-cells.js call: owner_scope: ownerScope), so the Vary is sent against it too.
        self.store.write_snapshot(self.window, bridge_tests.snapshot(owner_scope="film_owner:" + route_tests._PROJECT_ID))
        seen: list[str] = []
        stop = threading.Event()

        def pane():
            while not stop.is_set():
                for row in self.store.pending_actions(self.window):
                    seen.append(row["action_id"])
                    carry(self, row)  # w47-r2: the pane knows the ids only from the action it sees
                    self.store.ack_action(self.window, row["action_id"], bridge_tests.ack(applied=applied))
                time.sleep(0.02)

        thread = threading.Thread(target=pane, daemon=True)
        thread.start()
        try:
            out = json.loads(self.agent._handle_image_action({"action": action, "payload": payload}))
        finally:
            stop.set()
            thread.join(1)
        self.assertTrue(out["ok"], out)
        return out, seen[-1]

    def vary(self, values=(2, 6)) -> str:
        _out, action_id = self.tool("vary", {"variable": "cfg", "values": list(values)},
                                    {"variable": "cfg", "values": list(values), "first_job_id": job(1)})
        return action_id

    # -- the page submits one cell ---------------------------------------------------------------------------
    def cell(self, job_id: str, action_id: str | None, *, op: str | None = None) -> dict:
        self.project.coordinator.result = {**self.project.coordinator.result, "image_producer_job_id": job_id}
        self.ops += 1
        body = self._payload(operation_id=op or pane_operation(self, action_id, "submit"))  # w47-q4 item 1: as the real pane, the id the action carried
        if action_id is not None:
            body["bridge_action_id"] = action_id
        response = self._post(body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def authors(self, *ids: str) -> list[str]:
        rows = [{"job_id": i} for i in ids]
        self.api._job_authors_apply(rows)
        return [row["by"] for row in rows]

    # -- tests -----------------------------------------------------------------------------------------------
    def test_every_cell_of_a_vary_hermes_started_is_by_hermes(self) -> None:
        action_id = self.vary((2, 6, 9))
        for n in (1, 2, 3):
            self.cell(job(n), action_id)
        self.assertEqual(self.authors(job(1), job(2), job(3)), ["hermes"] * 3)
        media = [{"item_id": job(n)} for n in (1, 2, 3)]
        self.api._job_authors_tag(media)
        self.assertEqual([m["by"] for m in media], ["hermes"] * 3)

    def test_a_vary_grant_covers_only_its_cells(self) -> None:
        action_id = self.vary((2, 6))
        self.cell(job(1), action_id)
        self.cell(job(2), action_id)
        self.cell(job(3), action_id)  # a third submit under a two-value Vary
        self.assertEqual(self.authors(job(1), job(2), job(3)), ["hermes", "hermes", "artist"])

    def test_a_replayed_cell_does_not_use_up_a_cell(self) -> None:
        action_id = self.vary((2, 6))
        op = pane_operation(self, action_id, "submit")  # w47-q4: the cell's own id
        self.cell(job(2), action_id, op=op)
        self.cell(job(2), action_id, op=op)  # the same submit again (a retried request)
        self.cell(job(3), action_id)
        self.assertEqual(self.authors(job(2), job(3)), ["hermes", "hermes"])

    def test_a_plain_page_submit_stays_the_artists(self) -> None:
        self.cell(job(4), None)
        self.assertEqual(self.authors(job(4)), ["artist"])

    def test_a_page_submit_naming_an_action_no_tool_started_stays_the_artists(self) -> None:
        self.cell(job(5), "act_" + "5" * 32)
        self.assertEqual(self.authors(job(5)), ["artist"])

    def test_a_generate_action_grants_no_later_submit(self) -> None:
        _out, action_id = self.tool("generate", {}, {"job_id": job(6), "state": "queued"})
        self.cell(job(7), action_id)
        self.assertEqual(self.authors(job(6), job(7)), ["hermes", "artist"])

    def test_an_expired_grant_grants_nothing(self) -> None:
        action_id = self.vary((2, 6))
        with mock.patch.object(self.api.time, "time", return_value=time.time() + 2 * 3600):
            self.cell(job(8), action_id)
        self.assertEqual(self.authors(job(8)), ["artist"])

    def test_a_malformed_action_id_is_refused_before_the_ledger(self) -> None:
        body = {**self._payload(), "bridge_action_id": "../act"}
        self.assertEqual(self._post(body).status_code, 422)
        self.assertEqual(self.project.coordinator.submits, [])


del _Submit


if __name__ == "__main__":
    unittest.main()
