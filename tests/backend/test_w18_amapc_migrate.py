"""Lane w18-amapc item 1 (AUD-139): a song map stored before the recognizer (install 121: no words_transcriber, words
"No lyrics") gets its transcribed words on open, by a words-only cache migration the READ starts (Logic / Pro Tools
convert an older project on open; nobody re-records). The stored map is song B's map exactly as install 121
wrote it (fixtures/song_map/song-b-install121.json; it holds no words), re-keyed to the test's engine and file.
The read answers the stored map at once with a words job (stage "words"); a second read joins it; when done the read
answers the words; sections, drums, melody stay as stored; no song engine run; a failure is stored and not retried; no
stored vocal stem -> no job (never a ComfyUI run from a read), the words track names why.  The recognizer is mocked.
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from tests.backend.test_song_map import _by_id, _install_fake, api, env  # noqa: F401 - fixtures
from tests.backend.test_w18_amap_words import SUNG
from tests.backend.helpers import own_name

FIXTURE = Path(__file__).parent / "fixtures" / "song_map" / "song-b-install121.json"
TID = "faster-whisper-1.2.1/large-v3/cpu-int8"


@pytest.fixture
def old(api, env):  # noqa: F811
    """The install-121 map stored for env.song under the installed (fake) engine, and a gate on the recognizer."""
    _install_fake(env.edir)
    sm = sys.modules[own_name("film_suite_song_map")]
    _rec, engine_sha = sm.locate()
    digest = sm.sha256_file(env.song)
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert "words_transcriber" not in data and _by_id(data)["words"]["status"] == "no_lyrics"
    data["track_sha256"], data["engine_sha256"] = digest, engine_sha
    target = sm.cache_path(api._song_map_cache_dir(), digest, engine_sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data), encoding="utf-8")
    stems = api._audio_stems_dir(digest, "vocals_rest")
    stems.mkdir(parents=True, exist_ok=True)
    (stems / "result.json").write_text(json.dumps({"stems": [{"id": "vocals"}, {"id": "rest"}]}), encoding="utf-8")
    for name in ("vocals.flac", "rest.flac"):
        shutil.copyfile(env.song, stems / name)
    gate = threading.Event()
    state = {"calls": [], "answer": SUNG, "gate": gate, "target": target, "data": data, "stems": stems}

    def hear(path):
        state["calls"].append(path)
        gate.wait(10)
        if isinstance(state["answer"], Exception):
            raise state["answer"]
        return state["answer"]
    with mock.patch.object(sm, "transcriber_id", return_value=TID), mock.patch.object(sm, "transcribe_vocals", side_effect=hear), \
            mock.patch.object(sm, "sung_spans", side_effect=lambda path: []):
        yield state
    gate.set()


def _read(env):  # noqa: F811
    out = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])
    assert out["ok"], out
    return out["data"]


def _until_done(env):  # noqa: F811
    for _ in range(400):
        data = _read(env)
        if not data["job"]:
            return data
        time.sleep(0.025)
    raise AssertionError("the words job never ended")


def test_read_of_an_old_map_starts_one_words_job_and_then_answers_the_words(env, old):  # noqa: F811
    first = _read(env)
    assert _by_id(first["map"])["words"]["status"] == "no_lyrics"        # the stored map, at once
    job = first["job"]
    assert job and job["status"] == "running" and job["kind"] == "words" and job["stage"] in {"stems", "words"}, job
    second = _read(env)                                                    # a second read joins the same job
    assert second["job"]["job_id"] == job["job_id"]
    status = env.call("continuo_song_map_status", job_id=job["job_id"])["data"]
    assert status["status"] == "running" and 0 < status["progress"] < 1
    old["gate"].set()
    done = _until_done(env)
    words = _by_id(done["map"])["words"]
    assert words["status"] == "ready" and words["source"] == "transcribed"
    # the fixture's real melody adds regions without text where it is sung and no line covers it (owner decision 3)
    assert [ln["text"] for ln in words["lines"] if ln["text"]] == ["I walk home when I hear them fall down", "La da la"]
    assert old["calls"] == [str(old["stems"] / "vocals.flac")]             # the stored vocal stem, once
    assert env.runs() == []                                                 # no song engine run
    for tid in ("sections", "kick", "snare", "hat", "melody"):            # measured tracks stay as stored
        assert _by_id(done["map"])[tid]["data"] == _by_id(old["data"])[tid]["data"], tid
    stored = json.loads(old["target"].read_text(encoding="utf-8"))
    assert stored["words_transcriber"] == f"{TID}/" + sys.modules[own_name("film_suite_song_map")].LINES_RULE
    again = _read(env)                                                      # migrated once: no further job
    assert again["job"] is None and len(old["calls"]) == 1


def test_a_failed_migration_is_stored_and_not_retried_on_every_read(env, old):  # noqa: F811
    old["answer"] = RuntimeError("recognizer crashed")
    old["gate"].set()
    first = _read(env)
    assert first["job"] and first["job"]["kind"] == "words"
    done = _until_done(env)
    assert _by_id(done["map"])["words"]["status"] == "no_lyrics"
    for _ in range(3):
        assert _read(env)["job"] is None
    assert len(old["calls"]) == 1
    stored = json.loads(old["target"].read_text(encoding="utf-8"))
    assert stored["words_migration"]["key"].startswith(TID) and stored["words_migration"]["error"]


def test_no_stored_vocal_stem_starts_nothing_and_names_why(env, old):  # noqa: F811
    shutil.rmtree(old["stems"])
    out = _read(env)
    words = _by_id(out["map"])["words"]
    assert out["job"] is None and old["calls"] == [] and env.runs() == []
    assert words["status"] == "no_lyrics" and words["reason"] == "no_stored_vocal_stem"
    assert words["reason_text"] == "Made before word recognition · no stored vocal stem"


def test_a_page_read_and_the_agent_read_get_the_same_job(api, env, old):  # noqa: F811
    page = api._song_map_read_sync(str(env.song), [str(env.folder)])
    agent = _read(env)
    assert page["job"]["job_id"] == agent["job"]["job_id"] and page["job"]["kind"] == "words"
    old["gate"].set()
    _until_done(env)
