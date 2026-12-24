"""Lane w18-amapb item 1 (owner decision 1): lyric lines from the recognized words.

A line starts after sentence-ending punctuation or after a sung pause >= 0.6 s where a clause ends, never in the middle
of a sentence; a line over 8 s splits at its longest pause between two clauses. The word lists are the recognizer's
real words and times for song B (faster-whisper large-v3 on the vocal stem, bench w18-amap): words and times
only, no audio. On dce1c42a the lines read "... beside" / "you?" and "... every" / "night?" (a line started with the
tail of the previous sentence) and the route answered those lines.
"""
from __future__ import annotations

import importlib.util
import sys
from unittest import mock

from tests.backend.test_song_map import SONG_MAP, _by_id, _install_fake, api, env  # noqa: F401 - fixtures
from tests.backend.helpers import own_name

# song B, one list per recognizer segment: (word, start s, end s).
SONG_B = [
    [('I', 8.34, 8.76), ('walk', 8.76, 9.3), ('home', 9.3, 9.88), ('when', 9.88, 10.34), ('I', 10.34, 10.94), ('hear', 10.94, 11.5), ('them', 11.5, 11.96), ('fall', 11.96, 12.44), ('down,', 12.44, 13.04), ('la', 13.44, 14.52), ('da', 15.6, 15.92), ('la,', 15.92, 16.24), ('when', 16.6, 17.24), ('them', 17.24, 17.74), ('wave,', 17.74, 18.24), ('la,', 18.44, 18.78), ('la,', 18.96, 19.32), ('outside', 19.44, 20.32), ('still', 20.32, 21.04), ('turns,', 21.04, 21.64), ('lanterns,', 23.23, 24.31), ('how', 24.55, 25.71), ('was', 25.71, 26.51), ('I', 26.51, 26.71), ('so', 26.71, 27.25), ('slow', 27.25, 27.71), ('when', 27.71, 28.93), ("I'm", 28.93, 29.53), ('behind', 29.53, 29.93), ('them?', 29.93, 31.45)],
    [("It's", 31.45, 32.95), ('just', 33.3, 33.76), ('weather', 33.76, 34.44), ('and', 34.44, 35.06), ('that', 35.06, 35.32), ('is', 35.32, 35.76), ('all', 35.76, 36.22)],
    [('How', 36.22, 37.38), ('should', 37.38, 37.72), ('I', 37.72, 37.98), ('sing', 37.98, 38.52), ('the', 38.52, 39.24), ('tune', 39.24, 39.6), ('I', 39.6, 39.92), ('do?', 39.92, 40.38)],
    [("It's", 41.32, 41.82), ('just', 41.82, 42.24), ('weather', 42.24, 42.92), ('and', 42.92, 43.6), ('that', 43.6, 43.88), ('is', 43.88, 44.32), ('all', 44.32, 44.8)],
    [('But', 44.8, 46.04), ("it's", 46.04, 46.48), ('so', 46.48, 46.66), ('long', 46.66, 47.24), ('keeping', 47.24, 48.7), ('them', 48.7, 49.06)],
    [('Is', 49.98, 50.96), ('it', 51.28, 51.84), ('time', 51.84, 52.42), ('that', 52.42, 52.84), ('them', 52.84, 53.38), ('and', 53.38, 53.92), ('I', 53.92, 54.42), ('should', 54.42, 54.96), ('wait', 54.96, 55.58), ('each', 55.58, 56.88), ('noon?', 58.29, 58.71)],
    [('Still', 58.71, 59.69), ('the', 59.69, 60.23), ('sound', 60.23, 60.83), ('of', 60.83, 61.43), ('them', 61.43, 61.83), ('keeps', 61.83, 62.53), ('morning', 62.53, 63.19), ('warm', 63.19, 63.93)],
    [('So', 63.93, 65.37), ('warm', 66.65, 67.09)],
    [("Haven't", 67.09, 68.73), ('I', 68.73, 69.17), ('the', 69.17, 69.73), ('time', 69.73, 70.15)],
    [('To', 70.15, 71.33), ('fix', 71.33, 71.73), ('it', 71.73, 72.21), ('up,', 72.21, 72.63), ('friend', 72.65, 73.05)],
    [("It's", 73.05, 74.41), ('just', 75.78, 76.18), ('weather', 76.18, 76.86), ('and', 76.86, 77.52), ('that', 77.52, 77.82), ('is', 77.82, 78.24), ('all', 78.24, 78.74)],
    [('How', 78.74, 79.88), ('should', 79.88, 80.18), ('I', 80.18, 80.44), ('sing', 80.44, 80.98), ('the', 80.98, 81.68), ('tune', 81.68, 82.02), ('I', 82.02, 82.32), ('do', 82.32, 82.78)],
    [("It's", 82.78, 84.26), ('just', 84.26, 84.68), ('weather', 84.68, 85.34), ('and', 85.34, 86.0), ('that', 86.0, 86.28), ('is', 86.28, 86.68), ('all', 86.68, 87.2)],
    [('But', 87.2, 88.44), ("it's", 88.44, 88.8), ('so', 88.8, 89.08), ('long', 89.08, 89.82)],
    [('Keeping', 89.82, 91.36), ('them,', 91.36, 91.64), ('yes', 91.98, 92.92), ("it's", 92.92, 93.38), ('so', 93.38, 93.58), ('long', 93.58, 94.18)],
    [('Keeping', 94.76, 95.6), ('them,', 95.6, 95.9), ('keeping', 96.34, 97.62), ('them', 97.62, 98.0)],
]

# Sung stretches of song B's vocal stem (sung_spans on the bench stem, 30 dB under its peak, pauses < 0.6 s bridged).
STEM_SPANS = [(8.7, 13.8), (15.55, 22.35), (24.1, 32.3), (33.1, 55.95), (58.1, 64.45), (66.2, 73.9), (75.6, 103.8)]

LINES = ['I walk home when I hear them fall down,', 'la da la,', 'when them wave, la, la, outside still turns,', 'lanterns,', "how was I so slow when I'm behind them?", "It's just weather and that is all", 'How should I sing the tune I do?', "It's just weather and that is all", "But it's so long keeping them", 'Is it time that them and I should wait each noon?', 'Still the sound of them keeps morning warm', 'So warm', "Haven't I the time", 'To fix it up, friend', "It's just weather and that is all", 'How should I sing the tune I do', "It's just weather and that is all", "But it's so long", "Keeping them, yes it's so long", 'Keeping them, keeping them']


def _segments():
    return [{"text": " ".join(w for w, _a, _b in seg), "start": seg[0][1], "end": seg[-1][2],
             "words": [{"w": w, "start": a, "end": b, "p": 0.9} for w, a, b in seg]} for seg in SONG_B]


def _module():
    spec = importlib.util.spec_from_file_location("song_map_amapb", SONG_MAP)
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    return sm


def _lines(sm):
    # The renderer-facing rule per recognizer segment (sung_lines exists on the base too, so the red is an assertion).
    return [ln for seg in _segments() for ln in sm.sung_lines(seg["words"])]


def test_no_line_starts_with_the_tail_of_the_previous_sentence():
    lines = _lines(_module())
    texts = [ln["text"] for ln in lines]
    assert "them?" not in texts and "noon?" not in texts                       # the two defects of dce1c42a
    assert "how was I so slow when I'm behind them?" in texts
    assert "Is it time that them and I should wait each noon?" in texts     # 8.7 s, one sentence: never split
    for prev, ln in zip(lines, lines[1:]):
        first = ln["text"].split()[0]
        # A line that starts lower-case follows a clause end (, ; :) or a sentence end, never a word inside a clause.
        if first[0].islower():
            assert prev["text"].endswith((",", ";", ":", ".", "?", "!")), (prev["text"], ln["text"])


def test_lines_break_at_sentence_ends_and_pauses_of_at_least_0_6_s():
    lines = _lines(_module())
    assert [ln["text"] for ln in lines] == LINES
    assert lines[0] == {"text": "I walk home when I hear them fall down,", "start": 8.34, "end": 13.04}
    words = [w for seg in SONG_B for w in seg]
    assert " ".join(ln["text"] for ln in lines) == " ".join(w for w, _a, _b in words)   # nothing lost or doubled
    starts = {round(ln["start"], 2) for ln in lines}
    for k in range(1, len(words)):
        w0, w1 = words[k - 1], words[k]
        if w0[0].endswith((".", "?", "!")):
            assert round(w1[1], 2) in starts, w1                                      # a sentence end always ends a line
    # Over 8 s only where no clause boundary is inside (the sentence stays whole).
    for ln in lines:
        if ln["end"] - ln["start"] > 8.0:
            assert not any(t in ln["text"][:-1] for t in ",;:.?!"), ln


def test_a_line_over_8_s_splits_at_its_longest_pause_between_clauses():
    sm = _module()
    ws = [("Over", 0.0, 0.5), ("the", 0.5, 1.0), ("water,", 1.0, 2.0), ("slow", 2.3, 3.0), ("and", 3.0, 3.5), ("low,", 3.5, 4.5),
          ("every", 4.9, 5.5), ("wave", 5.5, 6.0), ("a", 6.0, 6.3), ("word", 6.3, 7.5), ("I", 7.5, 8.0), ("said", 8.0, 9.0)]
    lines = sm.sung_lines([{"w": w, "start": a, "end": b} for w, a, b in ws])
    assert [ln["text"] for ln in lines] == ["Over the water, slow and low,", "every wave a word I said"]


def test_the_route_answers_the_lyric_lines(env):  # noqa: F811
    sm = sys.modules[own_name("film_suite_song_map")]
    answer = {"version": "1.2.1", "model": "large-v3", "vad": "silero-vad-v6", "speech_s": 83.6, "duration_s": 116.5,
              "language": "en", "segments": _segments()}
    with mock.patch.object(sm, "transcriber_id", side_effect=lambda: "faster-whisper-1.2.1/large-v3/cpu-int8"), \
         mock.patch.object(sm, "sung_spans", side_effect=lambda path: STEM_SPANS), \
         mock.patch.object(sm, "voiced_spans", side_effect=lambda melody: []), \
         mock.patch.object(sm, "transcribe_vocals", side_effect=lambda path: answer):
        _install_fake(env.edir)
        env.run_map()
        read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    lines = _by_id(read["map"])["words"]["lines"]
    # Every sung line: the recognized lines, then the sung tail 98.0-103.8 s the recognizer heard no word in (decision 3).
    assert [ln["text"] for ln in lines] == LINES + [""]
    assert set(lines[0]) == {"t", "end", "bar", "text"} and (lines[-1]["t"], lines[-1]["end"]) == (98.0, 103.8)


def test_a_map_with_lines_of_the_older_rule_gets_its_words_redone_without_an_engine_run(env, tmp_path):  # noqa: F811
    import json
    sm = sys.modules[own_name("film_suite_song_map")]
    answer = {"version": "1.2.1", "model": "large-v3", "vad": "silero-vad-v6", "speech_s": 83.6, "duration_s": 116.5,
              "language": "en", "segments": _segments()}
    calls = []
    with mock.patch.object(sm, "transcriber_id", side_effect=lambda: "faster-whisper-1.2.1/large-v3/cpu-int8"), \
         mock.patch.object(sm, "sung_spans", side_effect=lambda path: STEM_SPANS), \
         mock.patch.object(sm, "voiced_spans", side_effect=lambda melody: []), \
         mock.patch.object(sm, "transcribe_vocals", side_effect=lambda path: (calls.append(path), answer)[1]):
        _install_fake(env.edir)
        first = env.run_map()
        assert first["words_transcriber"] == "faster-whisper-1.2.1/large-v3/cpu-int8/lines-5"  # Changed by w18-amapd D4: lines-5 (was lines-4)  # Changed by w18-amapc item 4: lines-4
        # Make the stored map look like one written by dce1c42a: key without the line rule, its old lines.
        (cache,) = list((tmp_path / "la").rglob("song-map/*.json"))
        stored = json.loads(cache.read_text(encoding="utf-8"))
        stored["words_transcriber"] = "faster-whisper-1.2.1/large-v3/cpu-int8"
        for t in stored["tracks"]:
            if t["id"] == "words":
                t["lines"] = [{"t": 29.93, "end": 31.45, "bar": 1, "text": "them?"}]
        cache.write_text(json.dumps(stored), encoding="utf-8")
        again = env.run_map()
    assert len(env.runs()) == 1 and len(calls) == 2                    # the words redone, no second engine run
    assert [ln["text"] for ln in _by_id(again)["words"]["lines"]] == LINES + [""]


def test_a_sung_stretch_the_recognizer_missed_is_a_line_without_text():
    sm = _module()
    lines = [{"text": "Keeping them, keeping them", "start": 94.76, "end": 98.0}, {"text": "a", "start": 10.0, "end": 12.0}]
    # Stem sung 9.5-12.4 (covered but for 0.5 s at each side: no extra line) and 94.6-103.8 (98.0-103.8 unheard).
    extra = sm.unrecognized_sung([(9.5, 12.4), (94.6, 103.8)], lines)
    assert extra == [{"text": "", "start": 98.0, "end": 103.8}]


def test_sung_spans_read_the_vocal_stem(tmp_path):
    import numpy as np
    import soundfile as sf
    sm = _module()
    sr = 16000
    t = np.arange(int(6 * sr)) / sr
    x = np.zeros_like(t)
    x[(t >= 1.0) & (t < 2.0)] = 0.3 * np.sin(2 * np.pi * 220 * t[(t >= 1.0) & (t < 2.0)])
    x[(t >= 2.3) & (t < 3.0)] = 0.3 * np.sin(2 * np.pi * 220 * t[(t >= 2.3) & (t < 3.0)])   # 0.3 s breath: one stretch
    x[(t >= 4.0) & (t < 5.0)] = 0.001 * np.sin(2 * np.pi * 220 * t[(t >= 4.0) & (t < 5.0)])  # bleed, 50 dB down
    sf.write(str(tmp_path / "v.wav"), x.astype(np.float32), sr)
    assert sm.sung_spans(str(tmp_path / "v.wav")) == [(1.0, 3.0)]
    assert sm.sung_spans(str(tmp_path / "missing.wav")) == []


def test_the_melody_hears_the_last_sung_phrase_so_it_gets_a_region():
    sm = _module()
    # song B: the recognizer's words end 98.0 s, the stem is loud to 103.8 s, the melody track hears a sung
    # pitch until ~113.5 s (the outro "keeping them"s; song engine outro 1:37.7-1:53.5).
    hop = 0.5
    f0 = [0.0] * int(116 / hop)
    for a, b in [(94.5, 98.2), (98.2, 103.9), (104.4, 107.6), (108.0, 113.5)]:
        for i in range(int(a / hop), int(b / hop)):
            f0[i] = 220.0
    clock = type("C", (), {"bar": staticmethod(lambda t: round(t / 2, 4))})()
    words = {"id": "words", "status": "ready", "source": "transcribed",
             "lines": [{"t": 94.76, "end": 98.0, "bar": 1, "text": "Keeping them, keeping them"}, {"t": 98.0, "end": 103.8, "bar": 1, "text": ""}]}
    out = sm.with_sung_lines({"tracks": [words, {"id": "melody", "data": {"hop_s": hop, "f0_hz": f0}}]}, clock)
    lines = out["tracks"][0]["lines"]
    assert lines[-1]["text"] == "" and lines[-1]["t"] == 103.8 and lines[-1]["end"] >= 110.0       # last region ends >= 1:50
    assert [ln["t"] for ln in lines] == sorted(ln["t"] for ln in lines)
    lyrics = dict(words, source="lyrics", lines=list(words["lines"]))                           # pasted lyrics: untouched
    assert sm.with_sung_lines({"tracks": [lyrics, {"id": "melody", "data": {"hop_s": hop, "f0_hz": f0}}]}, clock)["tracks"][0]["lines"] == words["lines"]


def test_the_stored_map_read_by_the_page_and_hermes_carries_the_sung_tail(env):  # noqa: F811
    sm = sys.modules[own_name("film_suite_song_map")]
    answer = {"version": "1.2.1", "model": "large-v3", "vad": "silero-vad-v6", "speech_s": 83.6, "duration_s": 116.5,
              "language": "en", "segments": _segments()}
    with mock.patch.object(sm, "transcriber_id", side_effect=lambda: "faster-whisper-1.2.1/large-v3/cpu-int8"), \
         mock.patch.object(sm, "sung_spans", side_effect=lambda path: STEM_SPANS), \
         mock.patch.object(sm, "voiced_spans", side_effect=lambda melody: [(94.5, 113.5)]), \
         mock.patch.object(sm, "transcribe_vocals", side_effect=lambda path: answer):
        _install_fake(env.edir)
        env.run_map()
        read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    lines = _by_id(read["map"])["words"]["lines"]
    assert [ln["text"] for ln in lines] == LINES + ["", ""] and lines[-1]["end"] >= 110.0   # last region ends >= 1:50
