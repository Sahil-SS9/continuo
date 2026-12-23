"""Timeline export item 3: /projects/timeline/export (+status, cancel) and the agent tools."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from unittest import mock

import pytest

from tests.backend.fixtures.timeline_export import support
from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api, repository_root

FFMPEG = ffmpeg_path()
FFPROBE = FFMPEG.with_name("ffprobe.exe" if FFMPEG.suffix.lower() == ".exe" else "ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason="ffmpeg is required")


def load_tools():
    path = repository_root() / "backend" / "film-suite" / "agent_tools.py"
    spec = importlib.util.spec_from_file_location("test_timeline_export_agent_tools", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    api = load_repository_plugin_api()
    root = tmp_path_factory.mktemp("tlx-route")
    media = root / "approved"
    sources = support.make_sources(FFMPEG, media)
    music_sha = hashlib.sha256(sources["music"].read_bytes()).hexdigest()
    store = api.studio_core.RecentProjectStore(hermes_home=root / "home")
    directory = root / "project"
    directory.mkdir()
    created = store.create_project(directory, name="Export project", approved_roots=[str(media)])
    project_id = created["project"]["project_id"]
    document = support.fixture_document(music_sha=music_sha)
    document["project_id"] = project_id
    body = {
        "schema": "studio.timeline-export-request/1",
        "project_ref": {"project_id": project_id},
        "kind": "fcpxml",
        "document": document,
        "sources": {ref: str(path) for ref, path in sources.items() if ref != "music"},
        "music": {music_sha: str(sources["music"])},
        "wait_ms": 20000,
    }
    patches = [
        mock.patch.object(api, "_recent_project_store_factory", return_value=store),
        mock.patch.object(api, "_project_store_factory", return_value=store.project_store),
        mock.patch.object(api, "FFMPEG_PATH", FFMPEG),
        mock.patch.object(api, "FFPROBE_PATH", FFPROBE),
    ]
    for patch in patches:
        patch.start()
    yield {"api": api, "root": root, "directory": directory, "body": body, "sources": sources, "project_id": project_id,
           "tools": load_tools(), "media": media}
    for patch in patches:
        patch.stop()


def _call(env, name, body):
    return json.loads(asyncio.run(env["tools"].handlers_for(env["api"])[name](body)))


def _finish(env, state):
    for _ in range(30):
        if state["state"] not in {"waiting", "running"}:
            return state
        state = _call(env, "continuo_timeline_export_status", {"job_id": state["job_id"], "wait_ms": 20000})["data"]
    raise AssertionError("export did not finish")


def test_route_and_tools_are_mounted_once_with_real_schemas(env):
    api, tools = env["api"], env["tools"]
    paths = [(m, r.path) for r in api.router.routes for m in r.methods if r.path.startswith("/projects/timeline/export")]
    # Deliver (lane w2-cutdel) adds check before render and the render queue.
    assert sorted(paths) == [("POST", "/projects/timeline/export"), ("POST", "/projects/timeline/export/cancel"), ("POST", "/projects/timeline/export/check"),
                             ("POST", "/projects/timeline/export/queue"), ("POST", "/projects/timeline/export/reveal"), ("POST", "/projects/timeline/export/status")]
    rows = {name: path for name, _m, path, _d in tools.ROUTE_TOOLS if path.startswith("/projects/timeline/export")}
    assert rows == {"continuo_timeline_export": "/projects/timeline/export",
                    "continuo_timeline_export_status": "/projects/timeline/export/status",
                    "continuo_timeline_export_reveal": "/projects/timeline/export/reveal",
                    "continuo_timeline_export_cancel": "/projects/timeline/export/cancel",
                    "continuo_timeline_export_check": "/projects/timeline/export/check",
                    "continuo_timeline_export_queue": "/projects/timeline/export/queue"}
    schema = tools.schemas_for(api)["continuo_timeline_export"]["parameters"]
    # document is optional: without it the stored cut is exported (test_export_stored_cut.py).
    assert set(schema["required"]) == {"schema", "project_ref", "kind"} and "document" in schema["properties"]
    assert schema["properties"]["kind"]["enum"] == ["film", "fcpxml", "fcp7", "edl", "otio"]


def test_agent_fcpxml_export_writes_a_verified_package_under_the_project_exports_folder(env):
    result = _call(env, "continuo_timeline_export", env["body"])
    assert result["ok"] is True, result
    state = _finish(env, result["data"])
    assert state["schema"] == "studio.timeline-export-job/1" and state["state"] == "done", state
    done = state["result"]
    assert re.fullmatch(r"output/Export-project_deliver_free_[1-9]\d*_\d{8}-\d{6}", done["folder"]), done["folder"]  # p5d-frm: Deliver default = the project output folder; p7-cut item 4 (PRJ-015): named by the project rule (page deliver)
    folder = env["directory"] / done["folder"]
    assert (folder / "manifest.json").is_file() and (folder / done["files"]["fcpxml"]).is_file()
    assert done["verification"] == {"ok": True, "storyline_clips": 4, "music_clips": 1, "moving_media_checked": 3}
    assert done["media_files"] == 4  # 3 moving remuxes + the still copy (t3-1b c)
    assert str(env["directory"]) not in json.dumps(state) and env["directory"].as_posix() not in json.dumps(state)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["project_id"] == env["project_id"] and manifest["kind"] == "fcpxml"
    env["agent_folder"] = folder


def test_agent_result_equals_ui_route_result(env):
    """P12: the tool is the UI's HTTP route; same request -> the same package content."""
    api = env["api"]
    body = dict(env["body"], kind="edl")
    direct = asyncio.run(api.projects_timeline_export(api.TimelineExportRequest.model_validate(body)))
    direct = _finish(env, direct)
    agent = _finish(env, _call(env, "continuo_timeline_export", body)["data"])
    assert direct["state"] == agent["state"] == "done"
    a = env["directory"] / direct["result"]["folder"]
    b = env["directory"] / agent["result"]["folder"]
    assert a != b
    assert (a / direct["result"]["files"]["edl"]).read_bytes().replace(a.name.encode(), b"X") == \
           (b / agent["result"]["files"]["edl"]).read_bytes().replace(b.name.encode(), b"X")


def test_film_export_job_reports_frames(env):
    body = dict(env["body"], kind="film")
    state = _finish(env, _call(env, "continuo_timeline_export", body)["data"])
    assert state["state"] == "done", state
    folder = env["directory"] / state["result"]["folder"]
    film = folder / state["result"]["files"]["film"]
    assert support.submodule("resolver").count_frames(FFPROBE, film) == 92 == state["result"]["total_frames"]
    # Lane w24-rest (CUT-006): the card's size = the package's own files on disk (no media copies).
    own = [folder / name for key, name in state["result"]["files"].items()]
    assert state["result"]["bytes"] == sum(p.stat().st_size for p in own) and state["result"]["bytes"] >= film.stat().st_size > 0


def test_source_outside_approved_roots_is_refused(env, tmp_path):
    stray = tmp_path / "stray.mp4"
    stray.write_bytes(env["sources"]["take_a24"].read_bytes())
    body = json.loads(json.dumps(env["body"]))
    body["sources"]["take_a24"] = str(stray)
    result = _call(env, "continuo_timeline_export", body)
    assert result["ok"] is False
    assert result["data"]["error"]["code"] == "source_outside_roots"


def test_offline_and_invalid_timelines_answer_finite_errors(env):
    body = json.loads(json.dumps(env["body"]))
    del body["sources"]["take_b48"]
    result = _call(env, "continuo_timeline_export", body)
    assert result["ok"] is False and result["data"]["error"] == {
        "code": "source_offline", "message": "Offline: 1 picture clip.", "details": {"items": ["c_b1"]}}  # lane p10-vid (CUT-113): the check's words
    body = json.loads(json.dumps(env["body"]))
    body["document"]["state"]["timelines"][0]["tracks"][0]["items"][0]["duration_frames"] = 0
    result = _call(env, "continuo_timeline_export", body)
    assert result["data"]["error"]["code"] == "invalid_timeline"
    body = json.loads(json.dumps(env["body"]))
    body["document"]["project_id"] = "prj_" + "f" * 32
    assert _call(env, "continuo_timeline_export", body)["data"]["error"]["code"] == "project_scope_mismatch"
    body = dict(env["body"], kind="aaf")
    assert _call(env, "continuo_timeline_export", body)["ok"] is False


def test_music_file_must_match_the_pinned_sha(env, tmp_path):
    other = env["media"] / "other-music.wav"
    support.run(FFMPEG, "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000", "-t", "6", "-ac", "2", str(other))
    body = json.loads(json.dumps(env["body"]))
    sha = next(iter(body["music"]))
    body["music"] = {sha: str(other)}
    result = _call(env, "continuo_timeline_export", body)
    assert result["data"]["error"]["code"] == "source_offline" and result["data"]["error"]["details"] == {"items": ["M1"]}


def test_cancel_stops_the_job_and_leaves_nothing(env):
    body = dict(env["body"], kind="film", quality="lossless", wait_ms=0)
    body["document"] = json.loads(json.dumps(env["body"]["document"]))
    body["document"]["state"]["timelines"][0]["name"] = "Cancel me"
    started = _call(env, "continuo_timeline_export", body)["data"]
    cancelled = _call(env, "continuo_timeline_export_cancel", {"job_id": started["job_id"]})
    assert cancelled["data"]["job_id"] == started["job_id"]
    final = _finish(env, cancelled["data"])
    assert final["state"] == "cancelled", final
    assert final["error"]["code"] == "cancelled"
    assert not list((env["directory"] / "exports" / "timeline").glob("Cancel-me-*"))
    assert not list((env["directory"] / "exports" / "timeline").glob(".Cancel-me-*"))


def test_same_request_while_running_returns_the_same_job():
    """Dedup is deterministic: the work blocks until released, so both calls see it running."""
    import threading
    jobs_module = support.submodule("export_jobs")
    jobs = jobs_module.ExportJobs()
    release = threading.Event()

    def work(progress, should_cancel):
        release.wait(10)
        return {"ok": True}

    first = jobs.start("key-a", "edl", work)
    second = jobs.start("key-a", "edl", work)
    other = jobs.start("key-b", "edl", work)
    assert first["job_id"] == second["job_id"] != other["job_id"]
    release.set()
    done = asyncio.run(jobs.wait(first["job_id"], 10000))
    assert done["state"] == "done" and done["result"] == {"ok": True}
    assert asyncio.run(jobs.wait(other["job_id"], 10000))["state"] == "done"
    again = jobs.start("key-a", "edl", work)
    assert again["job_id"] != first["job_id"]  # a finished job is never reused
    asyncio.run(jobs.wait(again["job_id"], 10000))


def test_one_export_at_a_time_and_cancel_while_waiting():
    import threading
    jobs = support.submodule("export_jobs").ExportJobs()
    release = threading.Event()
    jobs.start("a", "film", lambda p, c: (release.wait(10), {"n": 1})[1])
    waiting = jobs.start("b", "film", lambda p, c: {"n": 2})
    assert waiting["state"] == "waiting"
    assert jobs.cancel(waiting["job_id"])["job_id"] == waiting["job_id"]
    release.set()
    final = asyncio.run(jobs.wait(waiting["job_id"], 10000))
    assert final["state"] == "cancelled" and final["error"]["code"] == "cancelled"


def test_unknown_job_is_404_like_other_jobs(env):
    result = _call(env, "continuo_timeline_export_status", {"job_id": "tlexp_" + "0" * 32})
    assert result["ok"] is False and result["http_status"] == 404
    assert result["data"]["error"]["code"] == "job_unknown"
    bad = _call(env, "continuo_timeline_export_status", {"job_id": "nope"})
    assert bad["ok"] is False


@pytest.mark.parametrize("kind", ["fcpxml", "fcp7", "otio", "edl"])
def test_every_interchange_kind_reports_done_with_one_verification_summary(env, kind):
    """X1: otio and fcp7 packages were complete on disk but the job said failed (KeyError primary_spine_clips)."""
    body = json.loads(json.dumps(env["body"]))
    body["kind"] = kind
    body["document"]["state"]["timelines"][0]["name"] = f"Summary {kind}"
    state = _finish(env, _call(env, "continuo_timeline_export", body)["data"])
    assert state["state"] == "done", state
    done = state["result"]
    assert re.fullmatch(r"output/Export-project_deliver_free_[1-9]\d*_\d{8}-\d{6}", done["folder"]), done["folder"]  # p5d-frm: Deliver default = the output folder; p7-cut item 4 (PRJ-015): named by the project rule, not the timeline name
    if kind == "edl":
        assert done["verification"] is None
        return
    expected_moving = {"fcpxml": 3, "fcp7": 4, "otio": None}[kind]
    assert done["verification"] == {"ok": True, "storyline_clips": 4, "music_clips": 1, "moving_media_checked": expected_moving}
    again = _call(env, "continuo_timeline_export_status", {"job_id": state["job_id"]})["data"]
    assert again["state"] == "done" and again["result"]["verification"] == done["verification"]
    manifest = json.loads((env["directory"] / done["folder"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification"]["summary"] == done["verification"]


def test_verification_summary_maps_each_verifier_report():
    summary = support.submodule("export_package").verification_summary
    assert summary("fcpxml", {"ok": True, "primary_spine_clips": 4, "music_clips": 1, "moving_assets_checked": 3}) == \
        {"ok": True, "storyline_clips": 4, "music_clips": 1, "moving_media_checked": 3}
    assert summary("fcp7", {"ok": False, "storyline_clips": 2, "music_clips": 0, "moving_files_checked": 5}) == \
        {"ok": False, "storyline_clips": 2, "music_clips": 0, "moving_media_checked": 5}
    assert summary("otio", {"ok": True, "storyline_clips": 4, "music_clips": 1, "tracks": {}}) == \
        {"ok": True, "storyline_clips": 4, "music_clips": 1, "moving_media_checked": None}
    assert summary("edl", None) is None
    assert summary("otio", {"ok": False, "failures": ["parse: x"]}) == \
        {"ok": False, "storyline_clips": None, "music_clips": None, "moving_media_checked": None}
