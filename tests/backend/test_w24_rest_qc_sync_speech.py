"""w24-rest Deliver QC (b): the scene engine's mouth offset is a finding only when it measured SPEECH with confidence.
Every Sample film render showed "Sound late by 8 frames (333 ms) (scene engine, on the mouth)" while ffprobe gives both
streams at 0.000 and the film has no dialogue: on music the engine answers offset_only (its z is unusable on songs,
sync_eval.py MUSIC_LOW_ENERGY_MAX) and that offset was used. Music / foreign / low-z / no mouth -> the file start
decides (no finding). Reference: Resolve / PluralEyes sync by waveform only where there is a match with confidence."""
from __future__ import annotations

import sys
import types
from unittest import mock

import pytest

from tests.backend.test_timeline_qc import FFMPEG, FFPROBE, _make, env  # noqa: F401
from tests.backend.helpers import own_name


def _engine(sync: dict):
    module = types.ModuleType(own_name("film_suite_scene_engine"))
    module.locate = lambda: object()
    module.run = lambda path, parts=(): {"ok": True, "parts": {"sync": sync}}
    return module


def _qc_module(api):
    return api._qc_module()


SPEECH = {"available": True, "offset_frames": 8, "offset_z": 3.1, "material": "speech", "offset_only": False, "foreign": False}


@pytest.mark.parametrize("case", ["music", "foreign", "low_z", "no_face"])
def test_no_speech_evidence_no_av_offset(env, case):  # noqa: F811
    sync = {
        "music": {**SPEECH, "material": "music", "offset_only": True, "offset_only_reason": "music", "foreign": None, "offset_z": 1.7},
        "foreign": {**SPEECH, "offset_only": True, "offset_only_reason": "foreign", "foreign": True, "offset_z": 2.0},
        "low_z": {**SPEECH, "offset_z": 1.2, "foreign": None},
        "no_face": {"available": False},
    }[case]
    qc = _qc_module(env["api"])
    with mock.patch.dict(sys.modules, {own_name("film_suite_scene_engine"): _engine(sync)}):
        out = qc.check_file(env["files"]["clean"], ffmpeg=FFMPEG, ffprobe=FFPROBE)
    assert [f for f in out["findings"] if f["code"] == "av_offset"] == [], out["findings"]
    assert out["offset"]["frames"] == 0


def test_speech_with_confidence_still_reports(env):  # noqa: F811
    qc = _qc_module(env["api"])
    with mock.patch.dict(sys.modules, {own_name("film_suite_scene_engine"): _engine(SPEECH)}):
        out = qc.check_file(env["files"]["clean"], ffmpeg=FFMPEG, ffprobe=FFPROBE)
    found = [f for f in out["findings"] if f["code"] == "av_offset"]
    assert len(found) == 1 and found[0]["source"] == "scene_engine" and found[0]["frames"] == 8
