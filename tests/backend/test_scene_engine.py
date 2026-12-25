"""Scene-analysis engine (lane w6-scene items 2-3): launcher with a fake runner (no torch), the map contract
studio.scene-map/1, and - with the installed engine - the real proofs on gt g4 (cuts), g5 (speakers) and the
no-download proof for OmniShotCut. Real-engine tests skip when the engine or the media are absent;
REQUIRE_ENGINE=1 turns every skip into a failure.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "backend" / "film-suite" / "dashboard" / "scene_core"
L = Path(os.environ.get("FILM_SUITE_REAL_LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "hermes"
GT = Path(os.environ.get("FILM_SUITE_SCENE_GT") or "scene-ground-truth-not-set")  # the bench ground truth (not in the repository)
REAL_ENGINE = Path(os.environ.get("FILM_SUITE_SCENE_REAL_ENGINE", str(L / "film-suite/engines/scene-analysis")))
REQUIRE = os.environ.get("REQUIRE_ENGINE") == "1"


def _engine():
    path = CORE / "scene_engine.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("film_suite_scene_engine_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAKE_RUNNER = r'''
import json, sys
req = json.loads(sys.stdin.read())
if req.get("video_path", "").endswith("fail.mp4"):
    sys.stderr.write("boom"); sys.exit(3)
print("noise line")
print(json.dumps({"schema": "studio.scene-runner-result/1", "ok": True, "device": req["device"], "timing": {"cuts": 0.1},
  "parts": {"cuts": {"fps": 24.0, "n_frames": 48, "events": [{"kind": "hard", "label": "Hard_Cut", "start_frame": 12, "end_frame": 12},
                                                            {"kind": "dissolve", "label": "Dissolve", "start_frame": 30, "end_frame": 41}]},
            "speakers": {"count": 2, "turns": [{"speaker": "0", "start_s": 0.0, "end_s": 1.0}, {"speaker": "1", "start_s": 1.0, "end_s": 2.0}]},
            "sync": {"available": True, "offset_frames": 2, "offset_only": False, "material": "speech", "foreign": False,
                     "drift": {"measurable": True, "frames": 3.1, "slope_frames_per_s": 1.55, "found": True},
                     "frozen": [{"start_frame": 6, "end_frame": 18}], "face_rate": 1.0},
            "motion": {"fps": 24.0, "energy": [0.0] * 48}}, "errors": {}, "parts_requested": req["parts"]}))
'''


class FakeEngine(unittest.TestCase):
    def setUp(self):
        self.mod = _engine()
        self.assertIsNotNone(self.mod, "no scene_core/scene_engine.py")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        os.environ["FILM_SUITE_SCENE_ENGINE_DIR"] = str(self.dir)

    def tearDown(self):
        os.environ.pop("FILM_SUITE_SCENE_ENGINE_DIR", None)
        self.tmp.cleanup()

    def install_fake(self):
        (self.dir / "runner.py").write_text(FAKE_RUNNER, encoding="utf-8")
        (self.dir / "engine.json").write_text(json.dumps({"schema": "studio.scene-engine/1", "python": sys.executable,
                                                          "runner": str(self.dir / "runner.py"), "weights": {}, "versions": {"torch": "fake"}}), encoding="utf-8")

    def test_absent_engine_is_named_not_installed(self):
        self.assertIsNone(self.mod.locate())
        self.assertEqual(self.mod.run("x.mp4", device="cpu"), {"ok": False, "reason": "not_installed"})
        m = self.mod.not_installed_map({"media_id": "file:ab"})
        self.assertEqual(m["engine"]["state"], "not_installed")
        self.assertEqual(m["engine"]["label"], "Not installed")
        self.assertIsNone(m["sync"])

    def test_job_record_and_map(self):
        self.install_fake()
        out = self.mod.run("take.mp4", device="cpu")
        self.assertTrue(out["ok"], out)
        job = out["job"]
        for key in ("wall_s", "exit_code", "nvidia_smi_before_mb", "nvidia_smi_after_mb", "device", "requested_device"):
            self.assertIn(key, job)
        self.assertEqual(job["exit_code"], 0)
        m = self.mod.build_map(out, source={"take_id": "x"})
        self.assertEqual(m["schema"], "studio.scene-map/1")
        self.assertEqual(m["clock"], {"fps": 24.0, "frames": 48, "seconds": 2.0})
        self.assertEqual(m["cuts"][0], {"kind": "hard", "at_frame": 12, "at_s": 0.5})
        self.assertEqual(m["cuts"][1]["kind"], "dissolve")
        self.assertEqual(m["cuts"][1]["range"], {"start": {"frame": 30, "s": 1.25}, "end": {"frame": 41, "s": 1.7083}})
        self.assertEqual(m["speakers"]["count"], 2)
        self.assertEqual(m["speakers"]["turns"][1]["start"], {"frame": 24, "s": 1.0})
        s = m["sync"]
        self.assertEqual((s["offset_frames"], s["offset_ms"], s["text"]), (2, 83, "+2 f \u00b7 83 ms"))
        self.assertEqual(s["drift"]["frames"], 3.1)
        self.assertEqual(s["frozen"], [{"start": {"frame": 6, "s": 0.25}, "end": {"frame": 18, "s": 0.75}}])
        self.assertEqual(len(m["motion"]["per_frame"]), 48)

    def test_failing_runner_is_named(self):
        self.install_fake()
        out = self.mod.run("fail.mp4", device="cpu")
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "runner_failed")
        self.assertEqual(out["job"]["exit_code"], 3)
        self.assertIn("boom", out["job"]["stderr_tail"])

    def test_sync_text_short_form(self):
        self.assertEqual(self.mod.sync_text(2, 24), "+2 f \u00b7 83 ms")
        self.assertEqual(self.mod.sync_text(0, 25), "0 f \u00b7 0 ms")
        self.assertEqual(self.mod.sync_text(-1, 24), "\u22121 f \u00b7 42 ms")
        self.assertNotIn(".0", self.mod.sync_text(4, 25))

    def test_offset_only_hides_drift_and_frozen(self):
        out = {"parts": {"sync": {"available": True, "offset_frames": 11, "offset_only": True, "offset_only_reason": "music",
                                  "drift": None, "frozen": [], "foreign": None}}, "errors": {}}
        s = self.mod.build_map(out, source={}, fps=24.0, n_frames=100)["sync"]
        self.assertTrue(s["offset_only"])
        self.assertIsNone(s["drift"])
        self.assertIsNone(s["foreign"])
        self.assertEqual(s["frozen"], [])

    def test_device_rule(self):
        os.environ.pop("FILM_SUITE_SCENE_DEVICE", None)
        gpu = "mps" if sys.platform == "darwin" else "cuda"
        self.assertEqual(self.mod.choose_device("empty"), gpu)
        self.assertEqual(self.mod.choose_device("busy"), "cpu")
        # ComfyUI not running: nothing else holds the GPU (the song map has the same rule).
        self.assertEqual(self.mod.choose_device("unreachable"), gpu)


class SoundOnThePictureClock(unittest.TestCase):
    """The runner's sound starts with the first picture whatever the file's two start times are, so a frame and the
    sound under it keep the same index. PyAV lives in the engine only: a stand-in container speaks its protocol."""
    RATE = 48000

    def sound(self, *, picture_start, sound_start, video=True):
        spec = importlib.util.spec_from_file_location("scene_runner_t", CORE / "scene_runner.py")
        runner = importlib.util.module_from_spec(spec)
        with mock.patch.dict(os.environ):  # the runner sets the engine's offline switches when it is loaded
            spec.loader.exec_module(runner)
        tone = np.arange(1, 4801, dtype=np.float32) / 4800

        def frame(first):
            block = tone[first:first + 1200]
            time = None if sound_start is None else sound_start + first / self.RATE
            return types.SimpleNamespace(time=time, to_ndarray=lambda: block.reshape(1, -1))

        pictures = [types.SimpleNamespace(time=picture_start)] if video else []
        container = types.SimpleNamespace(
            streams=types.SimpleNamespace(audio=[object()], video=pictures), close=lambda: None,
            decode=lambda audio=None, video=None: iter(pictures) if audio is None else (frame(first) for first in range(0, 4800, 1200)))
        held = []

        def resample(block):  # like the real one it answers late: nothing for the first frame, the rest at the end
            ready = held[:]
            held[:] = [] if block is None else [block]
            return ready
        av = types.SimpleNamespace(open=lambda path: container, AudioResampler=lambda **_: types.SimpleNamespace(resample=resample))
        with mock.patch.dict(sys.modules, {"av": av}):
            return runner._audio("take.mp4", sr=self.RATE), tone

    def test_sound_that_starts_later_than_the_picture_gets_silence_in_front(self):
        got, tone = self.sound(picture_start=0.0, sound_start=5 / 24)
        np.testing.assert_array_equal(got, np.concatenate([np.zeros(10000, np.float32), tone]))
        self.assertEqual(got.dtype, np.float32)

    def test_sound_that_starts_before_the_picture_is_cut_to_it(self):
        got, tone = self.sound(picture_start=0.05, sound_start=0.0)
        np.testing.assert_array_equal(got, tone[2400:])

    def test_a_sound_that_ends_before_the_first_picture_is_no_sound(self):
        self.assertIsNone(self.sound(picture_start=0.5, sound_start=0.0)[0])

    def test_silence_in_front_does_not_turn_music_into_speech(self):
        spec = importlib.util.spec_from_file_location("sync_eval_t", CORE / "sync_eval.py")
        sync_eval = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sync_eval)
        music = 0.2 * np.sin(np.arange(3 * 16000) * 2 * np.pi * 220 / 16000)
        speech = music * (np.arange(music.size) // 4000 % 4 != 3)                 # a pause in every second
        for sound, is_music in ((music, True), (speech, False), (np.zeros(3 * 16000), True)):
            self.assertIs(sync_eval.music_like(sound, 16000)[0], is_music)
            self.assertEqual(sync_eval.music_like(np.pad(sound, (8000, 0)), 16000), sync_eval.music_like(sound, 16000))
        self.assertFalse(sync_eval.music_like(np.zeros(0), 16000)[0])

    def test_equal_starts_no_picture_and_unknown_times_leave_the_sound_alone(self):
        for case in ({"picture_start": 1.0, "sound_start": 1.0}, {"picture_start": 0.0, "sound_start": 0.2, "video": False},
                     {"picture_start": None, "sound_start": 0.2}, {"picture_start": 0.0, "sound_start": None}):
            with self.subTest(case):
                got, tone = self.sound(**case)
                np.testing.assert_array_equal(got, tone)


def _real():
    rec = REAL_ENGINE / "engine.json"
    if not rec.is_file() or not (GT / "g4" / "truth.json").is_file():
        if REQUIRE:
            raise AssertionError(f"engine or media missing ({rec})")
        raise unittest.SkipTest("scene engine not installed here")
    return json.loads(rec.read_text(encoding="utf-8"))


def _run_real(record, video, parts, device="cpu", env=None):
    req = {"schema": "studio.scene-runner-request/1", "video_path": str(video), "device": device, "parts": parts,
           "weights": record["weights"], "weights_sha256": record["weights_sha256"], "comfy_root": record["comfy_root"]}
    out = subprocess.run([record["python"], record["runner"]], input=json.dumps(req), capture_output=True, text=True, encoding="utf-8",
                         timeout=1800, env={**os.environ, **(env or {})})
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _der(ref, hyp, step=0.01):
    """DER, collar 0, overlap kept: (miss + false alarm + confusion) / reference speech, optimal 1:1 speaker map."""
    from scipy.optimize import linear_sum_assignment
    end = max([s["end"] for s in ref] + [t["end_s"] for t in hyp])
    n = int(np.ceil(end / step)) + 1
    rs = sorted({s["speaker"] for s in ref}); hs = sorted({t["speaker"] for t in hyp})
    R = np.zeros((len(rs), n), bool); H = np.zeros((len(hs), n), bool)
    for s in ref:
        R[rs.index(s["speaker"]), int(round(s["start"] / step)):int(round(s["end"] / step))] = True
    for t in hyp:
        H[hs.index(t["speaker"]), int(round(t["start_s"] / step)):int(round(t["end_s"] / step))] = True
    ov = np.array([[np.sum(R[i] & H[j]) for j in range(len(hs))] for i in range(len(rs))]) if hs else np.zeros((len(rs), 0))
    ri, ci = linear_sum_assignment(-ov) if hs else ([], [])
    nr, nh = R.sum(0), H.sum(0)
    total = nr.sum()
    matched = np.zeros(n)
    for i, j in zip(ri, ci):
        matched += R[i] & H[j]
    err = np.sum(np.maximum(nr, nh) - matched)
    return float(err / total)


class RealEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = _real()
        cls.truth4 = json.loads((GT / "g4" / "truth.json").read_text(encoding="utf-8"))

    def test_g4_cuts(self):
        out = _run_real(self.record, GT / "g4" / "edit.mp4", ["cuts"])
        self.assertEqual(out["errors"], {})
        ev = out["parts"]["cuts"]["events"]
        hard = [e["start_frame"] for e in ev if e["kind"] == "hard"]
        dis = [[e["start_frame"], e["end_frame"]] for e in ev if e["kind"] == "dissolve"]
        print("g4 edit:", {"hard": hard, "dissolves": dis, "device": out["device"], "timing": out["timing"]})
        self.assertEqual(sorted(hard), self.truth4["edit"]["hard_cuts"])
        self.assertEqual(sorted(dis), self.truth4["edit"]["dissolves"])
        fl = _run_real(self.record, GT / "g4" / "flicker.mp4", ["cuts"])
        print("g4 flicker:", fl["parts"]["cuts"]["events"])
        self.assertEqual(fl["parts"]["cuts"]["events"], [])

    def test_g5_speakers_der(self):
        truth = json.loads((GT / "g5" / "truth.json").read_text(encoding="utf-8"))
        for name in ("dialogue", "dialogue_music"):
            req_video = GT / "g5" / f"{name}.wav"
            req = {"schema": "studio.scene-runner-request/1", "video_path": str(req_video), "audio_path": str(req_video), "device": "cpu",
                   "parts": ["speakers"], "weights": self.record["weights"], "weights_sha256": self.record["weights_sha256"], "comfy_root": ""}
            p = subprocess.run([self.record["python"], self.record["runner"]], input=json.dumps(req), capture_output=True, text=True, encoding="utf-8", timeout=1800)
            out = json.loads(p.stdout.strip().splitlines()[-1])
            self.assertEqual(out["errors"], {}, out["errors"])
            sp = out["parts"]["speakers"]
            der = _der(truth["segments"], sp["turns"])
            print(f"g5 {name}: DER {der:.3f} speakers {sp['count']} (true 4) timing {out['timing']}")
            self.assertLessEqual(der, 0.31 if name == "dialogue" else 0.33)

    def test_no_download_on_cuts(self):
        """OmniShotCut on a clean torch home with the network blocked: it runs and no file appears anywhere."""
        with tempfile.TemporaryDirectory() as home:
            hub = Path(home) / "torch"
            env = {"TORCH_HOME": str(hub), "HF_HOME": str(Path(home) / "hf"), "XDG_CACHE_HOME": str(Path(home) / "xdg"),
                   "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""}
            user_hub = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
            before = sorted(p.name for p in user_hub.glob("*")) if user_hub.is_dir() else []
            out = _run_real(self.record, GT / "g4" / "flicker.mp4", ["cuts"], env=env)
            self.assertEqual(out["errors"], {})
            created = [str(p) for p in Path(home).rglob("*") if p.is_file()]
            self.assertEqual(created, [], created)
            after = sorted(p.name for p in user_hub.glob("*")) if user_hub.is_dir() else []
            self.assertEqual(before, after)

    def test_weights_checked_against_candidates(self):
        table = json.loads((L / "film-suite/engines/candidates/candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(self.record["weights_sha256"]["syncnet"], table["syncnet-v2"]["files"]["auxiliary/syncnet_v2.model"]["sha256"])
        self.assertEqual(self.record["weights_sha256"]["omnishotcut"], table["omnishotcut"]["files"]["OmniShotCut_ckpt.pth"]["sha256"])
        self.assertEqual(self.record["weights_sha256"]["nemotron_model"], table["nemotron-3-diarization"]["files"]["model.safetensors"]["sha256"])
        vendored = Path(self.record["runner"]).parent / "vendor" / "sync_eval.py"
        self.assertEqual(hashlib.sha256(vendored.read_bytes()).hexdigest(), hashlib.sha256((CORE / "sync_eval.py").read_bytes()).hexdigest(),
                         "the engine's sync_eval is not the backend's")


if __name__ == "__main__":
    unittest.main()
