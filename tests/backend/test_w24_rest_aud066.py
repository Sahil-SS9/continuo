"""Lane w24-rest AUD-066: a song without lyrics gets a local lyrics DRAFT from its vocal stem, shown for correction.

Reference: Logic / Premiere "transcribe" a draft the editor corrects. The recognizer (faster-whisper large-v3, the one
Words/AUD-135 uses; mocked here: no copyrighted audio) hears the vocal stem; its lines become the Interpretation's lyrics
with source "transcription_draft" (the store the Audio inspector and continuo_music_interpretation_read/_write share).
The artist (or Hermes) corrects a line: source "artist", and the next map aligns the corrected text (words only; the
other tracks stay) so the Words lane shows the corrected words on time. Nothing sung -> no draft, "No vocals"; an
existing lyrics text is never overwritten. Red on 306caf0a (no draft was ever written).
"""
from __future__ import annotations

import hashlib
from unittest import mock

import pytest

from tests.backend.helpers import start_backend_fresh
from tests.backend.test_song_map import _by_id, _install_fake, api, env  # noqa: F401 - fixtures
from tests.backend.test_w18_amap_words import SILENT, SUNG, asr  # noqa: F401 - fixture


_REAL: list = []


@pytest.fixture(autouse=True)
def _keep_real(api):  # noqa: F811 - autouse runs before env patches the lyrics read
    if not _REAL:
        _REAL.append(api._song_map_lyrics)
    yield


@pytest.fixture
def real_lyrics(api, env, tmp_path, monkeypatch):  # noqa: F811
    """The env fixture stubs the lyrics read; here the song map reads (and writes) the real scratch Interpretation, in
    this test's own profile home (the scratch store lives in the profile, the map cache in LOCALAPPDATA)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    start_backend_fresh()
    with mock.patch.object(api, "_song_map_lyrics", side_effect=_REAL[0]):
        yield


def _interp(env, sha):  # noqa: F811
    return env.call("continuo_music_interpretation_read", track_sha256=sha)["data"]


def _sha(env):  # noqa: F811
    return hashlib.sha256(env.song.read_bytes()).hexdigest()


def test_no_lyrics_writes_a_transcription_draft_hermes_reads(env, asr, real_lyrics):  # noqa: F811
    _install_fake(env.edir)
    words = _by_id(env.run_map())["words"]
    assert words["source"] == "transcribed"
    got = _interp(env, _sha(env))
    lyrics = got["interpretation"]["lyrics"]
    assert lyrics["source"] == "transcription_draft"
    assert lyrics["original_text"] == "I walk home when I hear them fall down\nLa da la"
    assert lyrics["language"] == "en"


def test_a_corrected_line_is_aligned_and_the_words_lane_shows_it(env, asr, real_lyrics):  # noqa: F811
    _install_fake(env.edir)
    first = env.run_map()
    sha = _sha(env)
    got = _interp(env, sha)
    body = {k: got["interpretation"][k] for k in ("tempo", "meter", "downbeat", "sections", "lyrics")}
    text = "I walk home when I hear them fall down\nDa la la"          # the artist corrects line 2
    body["lyrics"] = {**body["lyrics"], "original_text": text, "source": "artist",
                      "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    wrote = env.call("continuo_music_interpretation_write", track_sha256=sha, expected_revision=got["revision"], value=body)
    assert wrote["ok"], wrote
    again = env.run_map()
    words = _by_id(again)["words"]
    assert words["source"] == "lyrics"
    assert [ln["text"] for ln in words["lines"]] == ["I walk home when I hear them fall down", "Da la la"]
    assert words["lines"][1]["t"] > words["lines"][0]["t"]
    assert env.runs()[-1]["tasks"] == ["words"]                       # only the words were aligned again
    assert _by_id(again)["kick"] == _by_id(first)["kick"]               # the other tracks stay as measured
    read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    assert [ln["text"] for ln in _by_id(read["map"])["words"]["lines"]] == ["I walk home when I hear them fall down", "Da la la"]


def test_nothing_sung_writes_no_draft(env, asr, real_lyrics):  # noqa: F811
    _install_fake(env.edir)
    asr["answer"] = SILENT
    assert _by_id(env.run_map())["words"]["status"] == "no_vocals"
    assert _interp(env, _sha(env))["interpretation"] is None


def test_existing_lyrics_are_never_overwritten(env, asr, real_lyrics):  # noqa: F811
    _install_fake(env.edir)
    env.run_map()
    sha = _sha(env)
    got = _interp(env, sha)
    rev = got["revision"]
    env.run_map()                                                        # cached; nothing new
    assert _interp(env, sha)["revision"] == rev
