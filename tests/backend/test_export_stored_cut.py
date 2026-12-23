"""Check and export of the stored cut: ``document`` is optional for /projects/timeline/export and export/check.

Without it the server reads the project's saved cut once (the reader of /projects/timeline/read) and names the revision
and timeline it worked on. With it, requests and answers are unchanged.
"""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api
from tests.backend.test_agent_route_tools import load_tools

FFMPEG = ffmpeg_path()
FFPROBE = FFMPEG.with_name("ffprobe.exe" if FFMPEG.suffix.lower() == ".exe" else "ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason="ffmpeg is required")
CHECK, EXPORT = "continuo_timeline_export_check", "continuo_timeline_export"
SCHEMA = "studio.timeline-export-request/1"


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


@pytest.fixture(scope="module")
def clip_file(tmp_path_factory):
    import subprocess

    path = tmp_path_factory.mktemp("stored-cut-footage") / "clip.mp4"
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x352:r=24",
                    "-frames:v", "48", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                   check=True, timeout=300)
    return path


@pytest.fixture
def env(api, tmp_path, clip_file, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    store = api.studio_core.RecentProjectStore(hermes_home=tmp_path / "home")
    handlers = load_tools().handlers_for(api)
    patches = [mock.patch.object(api, "_recent_project_store_factory", return_value=store),
               mock.patch.object(api, "_project_store_factory", return_value=store.project_store),
               mock.patch.object(api, "FFMPEG_PATH", FFMPEG), mock.patch.object(api, "FFPROBE_PATH", FFPROBE)]
    for patch in patches:
        patch.start()

    def project(name: str):
        directory = tmp_path / name
        directory.mkdir()
        created = store.create_project(directory, name=name, approved_roots=[str(clip_file.parent)])
        return directory, {"project_id": created["project"]["project_id"]}

    def call(name, **args):
        return json.loads(asyncio.run(handlers[name](args)))

    directory, ref = project("Stored cut")
    yield SimpleNamespace(api=api, ref=ref, call=call, directory=directory, project=project, store=store.project_store,
                          clip=clip_file, tmp=tmp_path)
    for patch in patches:
        patch.stop()


def read(env):
    return env.call("continuo_timeline_read", project_ref=env.ref)["data"]


def append(env, label="shot"):
    added = env.call("continuo_timeline_footage_add", project_ref=env.ref, paths=[str(env.clip)])["data"]["footage"][0]
    out = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=read(env)["revision"],
                   ops=[{"op": "append", "clip": {"source": {"kind": "media", "ref": added["ref"]}, "label": label}, "track": "V1"}])
    assert out["ok"], out
    return out["data"]["revision"]


def sent(env):
    """The document as the Deliver page sends it."""
    current = read(env)
    return {"project_id": env.ref["project_id"], "revision": current["revision"], "state": current["state"]}


def export(env, **extra):
    return env.call(EXPORT, **{"schema": SCHEMA, "project_ref": env.ref, "kind": "fcpxml", "wait_ms": 20000, **extra})


def finish(env, out):
    state = out["data"]
    for _ in range(30):
        if state["state"] not in {"waiting", "running"}:
            assert state["state"] == "done", state
            return state
        state = env.call("continuo_timeline_export_status", job_id=state["job_id"], wait_ms=20000)["data"]
    raise AssertionError("export did not finish")


def queue(env, **extra):
    return env.call("continuo_timeline_export_queue", project_ref=env.ref, **extra)["data"]


def reads(env):
    return mock.patch.object(env.store, "read_timeline", wraps=env.store.read_timeline)


def stable(data):
    return {key: value for key, value in data.items() if key not in {"package_stamp", "package_name"}}


def test_document_is_optional_and_expected_revision_is_offered(env):
    schemas = load_tools().schemas_for(env.api)
    for name in (CHECK, EXPORT):
        parameters = schemas[name]["parameters"]
        assert "document" in parameters["properties"] and "document" not in parameters["required"]
        assert "expected_revision" in parameters["properties"] and "expected_revision" not in parameters["required"]


def test_check_reads_the_stored_cut_once_and_names_revision_and_timeline(env):
    revision = append(env)
    with_document = env.call(CHECK, project_ref=env.ref, document=sent(env))
    with reads(env) as reader:
        stored = env.call(CHECK, project_ref=env.ref)
    assert reader.call_count == 1
    assert stored["ok"] is True, stored
    data = dict(stored["data"])
    assert (data.pop("revision"), data.pop("timeline_id")) == (revision, read(env)["state"]["active"])
    assert stable(data) == stable(with_document["data"])
    assert "revision" not in with_document["data"] and "timeline_id" not in with_document["data"]


def test_export_of_the_stored_cut_is_the_job_the_page_request_makes(env):
    revision = append(env)
    document = sent(env)
    env.api._timeline_export_package()
    jobs = env.api._timeline_export_jobs()
    with mock.patch.object(jobs, "start", wraps=jobs.start) as start:
        with reads(env) as reader:
            stored = export(env)
        assert stored["ok"] is True, stored
        assert reader.call_count == 1
        finish(env, stored)
        page = export(env, document=document)
    assert (stored["data"]["revision"], stored["data"]["timeline_id"]) == (revision, document["state"]["active"])
    assert "revision" not in page["data"]
    ours, theirs = start.call_args_list
    # Same job key and same stored request: the server's read is byte for byte what the page sends.
    assert ours.args[0] == theirs.args[0] and ours.kwargs["request"] == theirs.kwargs["request"]
    assert str(env.directory) not in json.dumps(stored) and env.directory.as_posix() not in json.dumps(stored)


def test_render_again_keeps_the_exported_snapshot_after_the_cut_changed(env):
    append(env)
    first = finish(env, export(env, expected_revision=read(env)["revision"]))
    append(env, "second")
    again = queue(env, action="again", job_id=first["job_id"])
    assert "error" not in again and again["again"], again
    state = finish(env, {"data": env.call("continuo_timeline_export_status", job_id=again["again"], wait_ms=20000)["data"]})
    assert state["result"]["total_frames"] == first["result"]["total_frames"] == 48


def test_another_revision_is_refused_and_nothing_starts(env):
    revision = append(env)
    checked = env.call(CHECK, project_ref=env.ref)["data"]["revision"]
    assert checked == revision
    changed = append(env, "second")
    for name, extra in ((CHECK, {}), (CHECK, {"document": sent(env)}), (EXPORT, {}), (EXPORT, {"document": sent(env)})):
        args = {"project_ref": env.ref, "expected_revision": checked, **extra}
        out = export(env, **args) if name == EXPORT else env.call(name, **args)
        assert out["ok"] is False, out
        error = out["data"]["error"]
        assert error["code"] == "timeline_conflict" and error["retryable"] is True
        assert error["message"] == f"the timeline is at revision {changed}" and error["next"]
    assert queue(env)["jobs"] == []
    later = export(env)
    assert later["data"]["revision"] == changed and finish(env, later)["result"]["total_frames"] == 96


def test_several_timelines_default_to_the_active_one(env):
    revision = append(env)
    state = read(env)["state"]
    other = copy.deepcopy(state["timelines"][0])
    other["id"], other["name"] = "tl_other", "Other cut"
    other["tracks"][0]["items"] = other["tracks"][0]["items"] * 1
    other["tracks"][0]["items"][0]["id"] = "c_other"
    second = copy.deepcopy(other["tracks"][0]["items"][0])
    second["id"] = "c_other_2"
    other["tracks"][0]["items"].append(second)
    state["timelines"].append(other)
    written = env.call("continuo_timeline_write", project_ref=env.ref, expected_revision=revision, state=state)
    assert written["ok"], written
    active = read(env)["state"]["active"]
    assert env.call(CHECK, project_ref=env.ref)["data"]["timeline_id"] == active != "tl_other"
    assert env.call(CHECK, project_ref=env.ref, timeline_id="tl_other")["data"]["timeline_id"] == "tl_other"
    out = export(env, timeline_id="tl_other")
    assert out["data"]["timeline_id"] == "tl_other" and finish(env, out)["result"]["total_frames"] == 96
    missing = env.call(CHECK, project_ref=env.ref, timeline_id="tl_nope")
    assert missing["ok"] is False and missing["data"]["error"]["code"] == "timeline_not_found"


def test_a_project_without_a_cut_is_named(env):
    for out in (env.call(CHECK, project_ref=env.ref), export(env), env.call(CHECK, project_ref=env.ref, expected_revision=0)):
        assert out["ok"] is False
        assert out["data"]["error"] == {"code": "no_cut", "message": "The project has no cut yet.", "retryable": False,
                                        "next": "No stored cut."}
    stale = env.call(CHECK, project_ref=env.ref, expected_revision=3)
    assert stale["data"]["error"]["code"] == "timeline_conflict"
    assert stale["data"]["error"]["message"] == "the timeline is at revision 0"
    assert queue(env)["jobs"] == []


def test_unknown_and_unreachable_projects_are_refused_as_with_a_document(env):
    append(env)
    other_directory, _other = env.project("Other project")
    unknown = {"project_id": "prj_" + "0" * 32}
    # A directory that holds another project than the named one.
    foreign = {**env.ref, "directory": str(other_directory)}
    for ref in (unknown, foreign):
        document = {"project_id": ref["project_id"], "state": read(env)["state"]}
        for name in (CHECK, EXPORT):
            extra = {"schema": SCHEMA, "kind": "fcpxml"} if name == EXPORT else {}
            expected = env.call(name, project_ref=ref, document=document, **extra)
            assert expected["ok"] is False
            with reads(env) as reader:
                out = env.call(name, project_ref=ref, **extra)
                stale = env.call(name, project_ref=ref, expected_revision=99, **extra)
            assert out["data"] == stale["data"] == expected["data"]
            assert reader.call_count == 0


def test_a_damaged_cut_file_is_a_named_refusal_without_a_path(env):
    append(env)
    (env.directory / "state" / "timeline.json").write_text("{", encoding="utf-8")
    for out in (env.call(CHECK, project_ref=env.ref), export(env)):
        assert out["ok"] is False and out["data"]["error"]["code"] in {"invalid_timeline", "timeline_unavailable"}, out
        assert str(env.directory) not in json.dumps(out) and env.directory.as_posix() not in json.dumps(out)
