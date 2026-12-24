"""Lane w36-audio item 1: a song on a Cut music lane is analysed once, in the background, by its content id.

The Cut knows the song only as file:<sha256> (no path). /music/analyse/start takes track_sha256 + project_ref: the file
is the project's own file of that content (the footage index), and the existing analysis job runs on it. One start per
file: a second start while it runs, after it finished or after it failed answers that same job (never a second run,
never a retry loop). The Audio page's Analyse (by path) is unchanged.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import threading
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api

_FFMPEG = os.environ.get("FFMPEG_PATH") or shutil.which("ffmpeg") or "C:/ffmpeg/bin/ffmpeg.exe"


@pytest.fixture(scope="module")
def _api():
    return load_repository_plugin_api()


def _tone(path, hz=220):
    subprocess.run([_FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='0.5*sin(2*PI*{hz}*t)':s=22050:d=3",
                    "-ac", "1", str(path)], check=True, capture_output=True, timeout=60)


@pytest.fixture()
def env(_api, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    home = tmp_path / "home"
    home.mkdir()
    recent = _api.studio_core.RecentProjectStore(hermes_home=home)
    started: list[tuple] = []
    fake_thread = mock.Mock()
    fake_thread.start_new_thread = lambda fn, args: started.append(args[1:])  # args[0]: the job, run in the profile
    patches = [
        mock.patch.object(_api, "_recent_project_store_factory", return_value=recent),
        mock.patch.object(_api, "_project_store_factory", return_value=recent.project_store),
        mock.patch.object(_api, "_image_film_root", return_value=mock.Mock()),
        mock.patch.object(_api, "_thread", fake_thread),
        mock.patch.dict(_api._MUSIC_JOBS, clear=True),
    ]
    if hasattr(_api, "_MUSIC_SONG_STARTS"):  # absent before this lane: the red run then fails on behaviour, not here
        patches.append(mock.patch.dict(_api._MUSIC_SONG_STARTS, clear=True))
    for p in patches:
        p.start()
    sound = tmp_path / "sound"
    sound.mkdir()
    _tone(sound / "pad.wav")
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    created = asyncio.run(_api.projects_create(_api.ProjectCreateRequest(directory=str(project_dir), name="Sample film")))
    project = created["project"]
    ref = _api.ProjectReference(project_id=project["project_id"])
    meta = asyncio.run(_api.projects_metadata(_api.ProjectMetadataRequest(
        project_ref=ref, expected_revision=project["revision"], name="Sample film", approved_roots=[str(sound)])))
    assert meta.get("revision"), meta
    sha = hashlib.sha256((sound / "pad.wav").read_bytes()).hexdigest()
    yield {"api": _api, "ref": ref, "sha": sha, "sound": sound, "started": started}
    for p in patches:
        p.stop()


def _start(api, **body):
    return asyncio.run(api.music_analyse_start(api.MusicAnalyseStartRequest(engine="librosa", **body)))


def test_a_placed_song_is_analysed_once_by_its_content(env):
    api, ref, sha = env["api"], env["ref"], env["sha"]
    first = _start(api, track_sha256=sha, project_ref=ref)
    assert first.get("ok") is True and first["status"] == "running" and first["track_sha256"] == sha, first
    # the job runs on the project's own file of that content
    assert len(env["started"]) == 1 and str(env["started"][0][1]).endswith("pad.wav")
    again = _start(api, track_sha256=sha, project_ref=ref)
    assert again["job_id"] == first["job_id"] and len(env["started"]) == 1, again
    # finished: answered again, no new run
    api._MUSIC_JOBS[first["job_id"]].update(status="done", result={"engine": "librosa"})
    done = _start(api, track_sha256=sha, project_ref=ref)
    assert done["job_id"] == first["job_id"] and done["status"] == "done" and len(env["started"]) == 1, done
    # failed: the failure is answered (the calm reason), never a retry loop
    api._MUSIC_JOBS[first["job_id"]].update(status="error", error="That track could not be analysed.")
    failed = _start(api, track_sha256=sha, project_ref=ref)
    assert failed["status"] == "error" and failed["error"] == "That track could not be analysed." and len(env["started"]) == 1, failed


def test_concurrent_starts_of_one_song_start_one_job(env):
    api, ref, sha = env["api"], env["ref"], env["sha"]
    answers: list[dict] = []
    barrier = threading.Barrier(6)

    def go():
        barrier.wait()
        answers.append(_start(api, track_sha256=sha, project_ref=ref))

    threads = [threading.Thread(target=go) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(answers) == 6 and all(a.get("ok") is True for a in answers), answers
    assert len({a["job_id"] for a in answers}) == 1 and len(env["started"]) == 1


def test_a_song_the_project_does_not_hold_is_refused_and_the_page_analyse_is_unchanged(env):
    api, ref, sha = env["api"], env["ref"], env["sha"]
    missing = _start(api, track_sha256="0" * 64, project_ref=ref)
    assert missing.get("ok") is not True and not env["started"], missing
    no_project = _start(api, track_sha256=sha)
    assert no_project.get("ok") is not True and not env["started"], no_project
    # The Audio page's Analyse (by path) still starts its own run on request.
    by_path = _start(api, path=str(env["sound"] / "pad.wav"), project_ref=ref)
    assert by_path.get("ok") is True and len(env["started"]) == 1, by_path
