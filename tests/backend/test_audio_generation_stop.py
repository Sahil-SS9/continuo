"""Stop one audio take through its real worker and one of two stand-in engines."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from tests.backend.helpers import load_repository_plugin_api, start_backend_fresh
from tests.backend.test_agent_route_tools import load_tools
from tests.backend.test_job_stays_on_its_engine import engines  # noqa: F401


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


@pytest.mark.parametrize("family", ["music", "voice"])
@pytest.mark.parametrize("when", ["waiting", "sending", "queued", "running", "collecting", "finished", "away"])
def test_stop_only_the_owned_take(api, engines, monkeypatch, tmp_path, family, when):
    a, b = engines("first"), engines("other")
    a.remove_cancelled = True
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    start_backend_fresh()
    project = api.studio_core.RecentProjectStore(hermes_home=tmp_path / "home")
    directory = tmp_path / "project"
    directory.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    pid = project.create_project(directory, name="Audio", approved_roots=[str(output)])["project"]["project_id"]
    ref = {"project_id": pid}
    jobs = api._comfy_job_store_module.JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(api, "_comfy_store", lambda: jobs)
    monkeypatch.setattr(api, "_recent_project_store_factory", lambda: project)
    monkeypatch.setattr(api, "_project_store_factory", lambda: project.project_store)
    monkeypatch.setattr(api, "_project_output_dir", lambda *a, **k: output)
    monkeypatch.setattr(api, "_image_preview_hub", lambda: None)
    monkeypatch.setattr(api, "_job_authors_note", lambda *a: None)
    monkeypatch.setattr(api, "_job_cause_note", lambda *a: None)
    monkeypatch.setattr(api, "write_recipe_sidecar", lambda *a, **k: None)
    tombstones = []
    monkeypatch.setattr(api, "_vq_ended_keep", lambda origin, prompt: tombstones.append((origin, prompt)))
    if family == "music":
        monkeypatch.setattr(api, "_music_gen_loudness", lambda p: {})
        monkeypatch.setattr(api._music_gen_runner, "measure_samples", lambda *a: {
            "sample_rate": 44100, "channels": 2, "seconds": 2.0, "samples": 88200})
        monkeypatch.setattr(api._music_gen_runner, "POLL_SECONDS", 0.01)
        runner = api._music_gen_runner
        target = api._music_gen_targets.load_target("sa3-small-music-v1")
        node = target["manifest"]["graphs"]["music"]["output"]["node_id"] if "music" in target["manifest"]["graphs"] else next(iter(target["manifest"]["graphs"].values()))["output"]["node_id"]
        wake = api._music_gen_wake_worker
        threads = api._MUSIC_GEN_THREADS
        if when == "waiting":
            monkeypatch.setattr(api, "_music_gen_wake_worker", lambda: None)
        def generate():
            ans = api._music_gen_generate(api.MusicGenGenerateRequest(project_ref=ref, target_id="sa3-small-music-v1", values={"prompt": "quiet", "length": 2}))
            return ans["takes"][0]["take_id"]
        def stop(tid):
            return api._music_gen_stop(api.ProjectReference(**ref), tid)
        def listed(tid):
            return api._music_gen_takes(api.MusicGenTakesRequest(project_ref=ref, take_ids=[tid]))["takes"][0]
    else:
        api._voice_store_module.update(api._voice_state_dir(), pid, lambda body: body["lines"].append(
            {"id": "line_000000000001", "character": "Narrator", "text": "Hello", "direction": ""}))
        monkeypatch.setattr(api, "_voice_measure", lambda p: {"seconds": 2.0})
        runner = api._voice_runner_module
        monkeypatch.setattr(runner, "POLL_SECONDS", 0.01)
        wake = api._voice_wake_worker
        threads = api._VOICE_THREADS
        if when == "waiting":
            monkeypatch.setattr(api, "_voice_wake_worker", lambda: None)
        target = api._voice_targets_module.load_target("drama3-clone-v1")
        node = target["manifest"]["output"]["node_id"]
        monkeypatch.setattr(api, "_voice_plan", lambda req: {
            "project_id": pid, "roots": [str(output)], "output": str(output), "target": target,
            "directory": str(directory), "project_name": "Audio", "line": {"id": "line_000000000001", "character": "Narrator", "text": "Hello"},
            "voice": {"name": "Narrator", "words": None, "description": None}, "text": "Hello", "warnings": [], "clip_wav": None, "seeds": [1]})
        # The real target uses a clip; graph details are orthogonal to the worker's stop behavior.
        monkeypatch.setattr(api._voice_targets_module, "compile_graph", lambda *a, **k: {"1": {"class_type": "Test", "inputs": {}}})
        def generate():
            ans = api._voice_generate(api.VoiceGenerateRequest(project_ref=ref, line_id="line_000000000001", target_id="drama3-clone-v1"))
            return ans["planned"][0]["request_id"]
        def stop(tid):
            return api._voice_stop(api.ProjectReference(**ref), tid)
        def listed(tid):
            return api._voice_takes(api.VoiceTakesRequest(project_ref=ref))["takes"][0]

    arrived, release, requesting = Event(), Event(), Event()
    a.state = "done" if when in ("collecting", "finished") else ("queued" if when == "queued" else "running")
    a.outputs = {node: {"audio": [{"filename": "sound.flac", "type": "temp"}]}}
    foreign = {"prompt": {"foreign": True}}
    b.prompts["foreign-b"] = foreign
    watch = ("POST", "/prompt") if when == "sending" else ("GET", "/history/first-1")
    if when == "collecting":
        watch = ("GET", "/view?filename=sound.flac&subfolder=&type=temp")
    if family == "music":
        a.state = "done"  # Music waits for an idle engine before submitting.

    def on_request(method, path):
        if a.prompts and when not in ("collecting", "finished"):
            a.state = "queued" if when == "queued" else "running"
        if (method, path) == watch and not arrived.is_set() and when != "finished":
            arrived.set()
            assert release.wait(5)

    a.on_request = on_request
    with ThreadPoolExecutor(max_workers=1) as pool:
        tid = generate()
        try:
            if when == "finished":
                threads[0].join(5)
                assert not threads[0].is_alive() and listed(tid)["state"] == "ready"
            elif when != "waiting":
                assert arrived.wait(5), a.requests
            a.prompts["foreign-a"] = foreign
            if when == "running":
                job = next(row for row in api._video_jobs_for_scope_before_line(pid, 20) if row.get("audio_stop"))
                assert job["audio_stop"] == {"family": family, "take_id": tid if family == "music" else job["job_id"]}
            if when == "away":
                a.offline = True
            monkeypatch.setenv("FILM_SUITE_COMFY_URL", b.origin)
            api._comfy_endpoint_module.forget()
            def request_stop():
                requesting.set()
                return stop(tid)
            if when == "waiting":
                route = "/music/gen/stop" if family == "music" else "/voice/stop"
                tool = "continuo_music_gen_stop" if family == "music" else "continuo_voice_stop"
                other = tmp_path / "other-project"
                other.mkdir()
                foreign_id = project.create_project(other, name="Other")["project"]["project_id"]
                app = FastAPI()
                app.include_router(api.router)
                with TestClient(app) as client:
                    response = client.post(route, json={"project_ref": {"project_id": foreign_id}, "take_id": tid})
                    assert response.status_code == 422 and response.json()["error"]["code"] == "take_unknown", response.text
                    response = client.post(route, json={"project_ref": ref, "take_id": tid, "prompt_id": "foreign-a"})
                    assert response.status_code == 422 and "detail" in response.json(), response.text
                    response = client.post(route, json={"project_ref": ref, "take_id": tid})
                    assert response.status_code == 200 and response.json()["state"] == "cancelled", response.text
                handler = load_tools().handlers_for(api)[tool]
                result = json.loads(asyncio.run(handler({"project_ref": ref, "take_id": tid})))
                assert result["ok"] and result["data"] == response.json(), result
            future = pool.submit(request_stop)
            assert requesting.wait(5)
            if when == "sending":
                # Wait until Stop is registered; only then let /prompt supply its ID.
                queue = api._MUSIC_GEN_QUEUE if family == "music" else api._VOICE_QUEUE
                assert queue[0]["stop"].requested.wait(5)
                a.state = "running"
                a.prompts.pop("foreign-a")  # The stand-in allocates its reply ID from prompt count.
            else:
                answer = future.result(timeout=5)
                assert answer["state"] == ("ready" if when == "finished" else "cancelled")
            release.set()
            answer = future.result(timeout=5)
            if when == "sending":
                a.prompts["foreign-a"] = foreign
            if when == "waiting":
                wake()
            threads[0].join(5)
            assert not threads[0].is_alive()
            listed_take = listed(tid)
            if when == "finished":
                assert answer["state"] == "ready" and listed_take["state"] == "ready"
                assert len(list(output.rglob("*.flac"))) == 1
            else:
                assert answer["state"] == "cancelled" and listed_take["state"] == "cancelled"
                assert stop(tid)["state"] == "cancelled"
                assert not list(output.rglob("*.flac")) and not list(output.rglob("*.tmp"))
                assert all(row.state == "cancelled" and not row.published_path for row in jobs.list_recent(project_id=pid, limit=20))
            expected = [] if when in ("waiting", "finished", "collecting") else ["/api/jobs/first-1/cancel"]
            assert [p for p in a.paths("POST") if p != "/prompt"] == ([] if when == "away" else expected)
            assert b.requests == []
            if when == "waiting":
                assert a.requests == []
            if when == "away":
                assert ("GET", "/system_stats") in a.requests
            assert a.prompts["foreign-a"] == foreign and b.prompts == {"foreign-b": foreign}
            if when in ("sending", "queued", "running"):
                assert "first-1" not in a.prompts
            if when == "away":
                assert answer["engine_stopped"] is False and tombstones == [(a.origin, "first-1")]
        finally:
            release.set()
            for thread in threads:
                thread.join(5)
