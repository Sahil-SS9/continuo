"""Lane p12-cut item 4 (CUT-006, part of GEM-056): the render queue survives a restart.

Reference: DaVinci Resolve's Render Queue keeps each job with its settings and range [RV-RQ]; filmcraft's queue
snapshots the project and the resolved settings per item [FC-A:696-700]. Every export job is written to the project
(``state/export-queue.json``, atomic) with its request, settings and final state; a new process reads it back. A job
that was waiting or running when the app closed is ``failed`` with ``app_closed`` and can be rendered again from its
stored request; Clear finished removes the finished ones from disk too.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from tests.backend.test_timeline_export_route import _call, _finish, env  # noqa: F401


def _jobs_module(env):
    import sys
    env["api"]._timeline_export_package()
    return sys.modules[env["api"]._TIMELINE_EXPORT_PACKAGE_NAME + ".export_jobs"]


def test_a_new_queue_object_lists_the_jobs_of_the_last_one_with_their_settings(env, tmp_path):
    module = _jobs_module(env)
    store = tmp_path / "state" / "export-queue.json"
    first = module.ExportJobs()
    first.restore("prj_a", store)
    gate = threading.Event()
    done = first.start("k1", "fcpxml", lambda p, c: {"files": {}}, label="Cut 1 · fcpxml", project_id="prj_a",
                       request={"kind": "fcpxml", "range": {"in_frame": 0, "out_frame": 48}}, settings={"kind": "fcpxml", "range": {"in_frame": 0, "out_frame": 48}})
    first.get(done["job_id"]) and first._jobs[done["job_id"]].finished.wait(10)
    running = first.start("k2", "film", lambda p, c: (gate.wait(10), {})[1], label="Cut 1 · film · review", project_id="prj_a",
                          request={"kind": "film", "quality": "review"}, settings={"kind": "film", "quality": "review", "range": None})
    on_disk = json.loads(store.read_text(encoding="utf-8"))
    assert [j["number"] for j in on_disk["jobs"]] == [1, 2], on_disk
    # Simulated restart: a new queue object (the old process is gone), the same project file.
    second = module.ExportJobs()
    second.restore("prj_a", store)
    rows = second.queue("prj_a")
    assert [(r["number"], r["state"], r["label"]) for r in rows] == [(1, "done", "Cut 1 · fcpxml"), (2, "failed", "Cut 1 · film · review")], rows
    assert rows[0]["settings"] == {"kind": "fcpxml", "range": {"in_frame": 0, "out_frame": 48}}
    assert rows[1]["error"]["code"] == "app_closed" and rows[1]["error"]["message"] == "App closed while rendering", rows[1]
    assert second.request_of(running["job_id"]) == {"kind": "film", "quality": "review"}
    # A new job continues the numbers; Clear finished removes the finished ones from disk.
    third = second.start("k3", "edl", lambda p, c: {}, label="Cut 1 · edl", project_id="prj_a", request={"kind": "edl"}, settings={"kind": "edl"})
    assert third["number"] == 3
    second._jobs[third["job_id"]].finished.wait(10)
    second.clear_finished("prj_a")
    assert json.loads(store.read_text(encoding="utf-8"))["jobs"] == []
    gate.set()


def test_the_route_queue_survives_a_restart_and_renders_a_job_again(env):
    body = {**env["body"], "kind": "edl"}
    started = _call(env, "continuo_timeline_export", body)["data"]
    done = _finish(env, started)
    assert done["state"] == "done", done
    # Simulated app restart: the process-wide queue object is gone.
    env["api"]._TIMELINE_EXPORT_STATE.pop("jobs", None)
    ref = {"project_id": env["project_id"]}
    listed = _call(env, "continuo_timeline_export_queue", {"project_ref": ref})["data"]
    row = next(r for r in listed["jobs"] if r["job_id"] == done["job_id"])
    assert row["state"] == "done" and row["settings"]["kind"] == "edl", row
    assert str(env["directory"]) not in json.dumps(listed)  # the answer stays path-free
    again = _call(env, "continuo_timeline_export_queue", {"project_ref": ref, "action": "again", "job_id": done["job_id"]})["data"]
    assert "error" not in again, again
    new = next(r for r in again["jobs"] if r["job_id"] == again["again"])
    assert new["number"] > row["number"] and new["settings"]["kind"] == "edl", again
    assert (Path(env["directory"]) / "state" / "export-queue.json").is_file()
