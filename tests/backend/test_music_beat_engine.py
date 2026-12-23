"""fs-beat S1/S2: Beat This! engine runner, honest tempo/meter status, librosa fallback.

Failing-first: on the base (6f3152c) ``music_core/beat_engine.py`` does not exist,
``analyze()`` records no ``engine``, the librosa path calls every tempo ``fixed`` and
a 0.5 phase-fold score ``fixed`` meter.  The fake runner below speaks the real
subprocess protocol (JSON on stdin/stdout, one process per job), so the launcher,
the device choice and the job record are exercised without torch.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
DASH = ROOT / "backend" / "film-suite" / "dashboard"
FIX = Path(__file__).resolve().parent / "fixtures" / "music_beat"
SR = 22050


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _importer():
    """music_core as a package (import_v6 imports .contracts), like test_music_v6_import."""
    name = "fs_beat_music_core"
    if f"{name}.import_v6" in sys.modules:
        return sys.modules[f"{name}.import_v6"]
    pkg_spec = importlib.util.spec_from_file_location(name, DASH / "music_core" / "__init__.py", submodule_search_locations=[str(DASH / "music_core")])
    pkg = importlib.util.module_from_spec(pkg_spec)
    sys.modules[name] = pkg
    pkg_spec.loader.exec_module(pkg)
    spec = importlib.util.spec_from_file_location(f"{name}.import_v6", DASH / "music_core" / "import_v6.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{name}.import_v6"] = module
    spec.loader.exec_module(module)
    return module


def _clicks(times: list[float], duration: float, accents: set[int] | None = None) -> np.ndarray:
    rng = np.random.RandomState(3)
    y = np.zeros(int(duration * SR), dtype=np.float32)
    n = int(0.02 * SR)
    shape = rng.uniform(-1, 1, n).astype(np.float32) * np.exp(-np.linspace(0, 25, n)).astype(np.float32)
    for i, t in enumerate(times):
        s = int(t * SR)
        e = min(s + n, len(y))
        if e > s:
            y[s:e] += shape[: e - s] * (2.4 if accents and i in accents else 1.0)
    return 0.8 * y / (np.max(np.abs(y)) + 1e-9)


def _ramp_times(bpm0: float, bpm1: float, duration: float) -> list[float]:
    times, t = [], 0.5
    while t < duration - 0.3:
        times.append(t)
        bpm = bpm0 + (bpm1 - bpm0) * t / duration
        t += 60.0 / bpm
    return times


def _grid(bpm: float, duration: float, start: float = 0.5) -> list[float]:
    return list(np.arange(start, duration - 0.3, 60.0 / bpm))


class _EngineEnv:
    """An engine dir whose python is this interpreter and whose runner is the fake."""

    def __init__(self, tmp: Path, *, runner: Path | None = None, present: bool = True):
        self.dir = tmp / "engine"
        self.dir.mkdir(parents=True, exist_ok=True)
        if present:
            (self.dir / "engine.json").write_text(json.dumps({
                "schema": "studio.beat-engine/1",
                "python": sys.executable,
                "runner": str(runner or FIX / "fake_runner.py"),
                "checkpoint": str(self.dir / "final0.ckpt"),
                "checkpoint_sha256": "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331",
                "versions": {"beat_this": "1.1.0", "torch": "fake"},
            }), encoding="utf-8")


class BeatEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="fs_beat_"))
        cls.env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(cls.tmp / "la")})
        cls.env.start()
        cls.ma = _load("fs_beat_music_analysis", DASH / "music_analysis.py")
        # The module analyze() really calls; absent on the base (no Beat This! engine).
        cls.engine = getattr(cls.ma, "_beat_engine", None)
        cls.steady = cls.tmp / "steady_120.wav"
        sf.write(str(cls.steady), _clicks(_grid(120, 30), 30), SR)
        cls.ramp = cls.tmp / "ramp_90_140.wav"
        sf.write(str(cls.ramp), _clicks(_ramp_times(90, 140, 60), 60), SR)
        synth = _load("fs_beat_synth_w", FIX / "synth.py")
        y, _b, _d = synth.items()["s34_96"]  # drum-kit waltz: kick on 1, snare on 2 and 3
        cls.waltz = cls.tmp / "waltz_96.wav"
        sf.write(str(cls.waltz), y, synth.SR)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.stop()

    def _need_engine(self) -> None:
        self.assertIsNotNone(self.engine, "music_analysis has no Beat This! engine (_beat_engine)")

    def _with_engine(self, **kw):
        tmp = Path(tempfile.mkdtemp(dir=self.tmp))
        env = _EngineEnv(tmp, **kw)
        return mock.patch.dict(os.environ, {"FILM_SUITE_BEAT_ENGINE_DIR": str(env.dir)})

    # ---- S1: engine selection and record ----
    def test_engine_recorded(self) -> None:
        self._need_engine()
        with self._with_engine(), mock.patch.object(self.engine, "comfy_queue_state", return_value="empty"):
            result = self.ma.analyze(self.steady)
        self.assertTrue("engine" in result, "analysis payload records no engine")
        engine = result["engine"]
        self.assertEqual(engine["id"], "beat_this")
        self.assertEqual(engine["decoder"], "minimal")
        self.assertEqual(engine["checkpoint"], "final0")
        self.assertEqual(engine["versions"]["beat_this"], "1.1.0")
        self.assertIn(engine["job"]["device"], {"cuda", "cpu"})
        self.assertAlmostEqual(result["tempo_global"]["bpm"], 120.0, delta=0.5)
        self.assertEqual(result["tempo_global"]["status"], "fixed")
        self.assertEqual(result["meter"]["value"], 4)
        self.assertEqual(result["meter"]["status"], "fixed")
        self.assertGreater(len(result["downbeats"]), 10)
        evidence, _w, _a = _importer().import_v6(result)
        fam = evidence["families"]
        self.assertTrue(all(c["method"] == "beat_this_final0_median_ibi" for c in fam["tempo"]["candidates"]))
        self.assertEqual({e["method"] for e in fam["beats"]["events"]}, {"beat_this_final0_minimal"})
        self.assertEqual({e["method"] for e in fam["downbeats"]["events"]}, {"beat_this_final0_minimal"})
        self.assertTrue(all(c["method"] == "beat_this_downbeat_fold" for c in fam["meter"]["candidates"]))

    def test_cpu_fallback_when_runner_absent(self) -> None:
        with self._with_engine(present=False):
            result = self.ma.analyze(self.steady)
        self.assertTrue("engine" in result, "analysis payload records no engine")
        self.assertEqual(result["engine"]["id"], "librosa_v6")
        self.assertEqual(result["engine"]["fallback_reason"], "not_installed")
        self.assertGreater(len(result["beats"]), 20)
        evidence, _w, _a = _importer().import_v6(result)
        self.assertTrue(all(c["method"] == "legacy_v6_global_tempo" for c in evidence["families"]["tempo"]["candidates"]))

    def test_runner_failure_falls_back_and_says_why(self) -> None:
        with self._with_engine(runner=FIX / "failing_runner.py"):
            result = self.ma.analyze(self.steady)
        self.assertTrue("engine" in result, "analysis payload records no engine")
        self.assertEqual(result["engine"]["id"], "librosa_v6")
        self.assertEqual(result["engine"]["fallback_reason"], "runner_failed")
        self.assertGreater(len(result["beats"]), 20)

    def test_gpu_release_record_holds_nvidia_smi_before_and_after(self) -> None:
        self._need_engine()
        with self._with_engine(), mock.patch.object(self.engine, "comfy_queue_state", return_value="empty"), \
                mock.patch.object(self.engine, "gpu_memory_used_mb", side_effect=[4100, 4096]):
            result = self.ma.analyze(self.steady)
        job = result["engine"]["job"]
        self.assertEqual(job["nvidia_smi_before_mb"], 4100)
        self.assertEqual(job["nvidia_smi_after_mb"], 4096)
        self.assertEqual(job["exit_code"], 0)
        self.assertTrue(job["process_exited"])
        self.assertEqual(job["requested_device"], "cuda")

    def test_busy_comfy_queue_runs_on_cpu(self) -> None:
        self._need_engine()
        with self._with_engine(), mock.patch.object(self.engine, "comfy_queue_state", return_value="busy"):
            result = self.ma.analyze(self.steady)
        job = result["engine"]["job"]
        self.assertEqual(job["requested_device"], "cpu")
        self.assertEqual(job["device"], "cpu")
        self.assertEqual(job["queue"], "busy")

    def test_cache_is_not_mixed_across_engines(self) -> None:
        with self._with_engine(present=False):
            first = self.ma.analyze_cached(self.steady)
        self.assertTrue("engine" in first, "analysis payload records no engine")
        self.assertEqual(first["engine"]["id"], "librosa_v6")
        self._need_engine()
        with self._with_engine(), mock.patch.object(self.engine, "comfy_queue_state", return_value="empty"):
            second = self.ma.analyze_cached(self.steady)
        self.assertEqual(second["engine"]["id"], "beat_this")

    def test_old_cache_entry_without_engine_is_rerun(self) -> None:
        cached = self.ma.analyze_cached(self.steady)
        self.assertTrue("engine" in cached, "analysis payload records no engine")
        cached.pop("engine")
        digest = self.ma._sha256_file(self.steady)
        (self.ma._cache_dir() / f"{digest}.json").write_text(json.dumps(cached), encoding="utf-8")
        again = self.ma.analyze_cached(self.steady)
        self.assertIn("engine", again)

    # ---- S2: honest status on the Beat This! path (derivation from runner output) ----
    def _derive(self, times: list[float], *, down_every: int = 4, down_prob: float = 0.95, mid: float = 0.02, beat: float = 0.98):
        times = np.asarray(times)
        n = len(times)
        dp = np.array([down_prob if i % down_every == 0 else 0.03 for i in range(n)])
        downs = [float(t) for i, t in enumerate(times) if i % down_every == 0]
        self._need_engine()
        out = {"beats": times.tolist(), "downbeats": downs, "beat_prob": [beat] * n, "mid_prob": [mid] * (n - 1), "down_prob": dp.tolist()}
        return self.engine.derive(out, duration=float(times[-1] + 1.0))

    def test_derive_steady_is_fixed(self) -> None:
        d = self._derive(_grid(120, 60))
        self.assertEqual(d["tempo"]["status"], "fixed")
        self.assertAlmostEqual(d["tempo"]["bpm"], 120.0, delta=0.1)
        self.assertEqual((d["meter"]["value"], d["meter"]["status"]), (4, "fixed"))

    def test_derive_ramp_is_variable(self) -> None:
        d = self._derive(_ramp_times(90, 140, 60))
        self.assertEqual(d["tempo"]["status"], "variable")
        self.assertGreater(d["tempo"]["local_iqr_pct"], 4.0)
        self.assertTrue(d["tempo"]["curve"])

    def test_derive_double_time_rival_is_ambiguous(self) -> None:
        d = self._derive(_grid(120, 60), mid=0.7)
        self.assertEqual(d["tempo"]["status"], "ambiguous")
        self.assertEqual(d["tempo"]["reason"], "double_time_rival")

    def test_derive_waltz_meter_three(self) -> None:
        d = self._derive(_grid(150, 60), down_every=3)
        self.assertEqual((d["meter"]["value"], d["meter"]["status"]), (3, "fixed"))

    def test_derive_flat_downbeats_meter_ambiguous_with_candidate(self) -> None:
        d = self._derive(_grid(120, 60), down_prob=0.05)
        self.assertEqual(d["meter"]["status"], "ambiguous")
        self.assertIsNone(d["meter"]["value"])
        self.assertIn(d["meter"]["candidate"], {3, 4})

    def test_calibration_constants_carry_their_numbers(self) -> None:
        path = DASH / "music_core" / "beat_calibration.py"
        self.assertTrue(path.is_file(), "no calibrated constants file music_core/beat_calibration.py")
        cal = _load("fs_beat_cal", path)
        self.assertEqual(cal.TEMPO_VARIABLE_IQR_PCT, 4.0)
        self.assertEqual(cal.METER_FOLD_MARGIN_MIN, 0.05)
        self.assertEqual(cal.METER_BAR_AGREEMENT_MIN, 0.6)
        self.assertIsNone(cal.FALLBACK_METER_FIXED_MIN_CONFIDENCE)
        self.assertIn("GTZAN", cal.CALIBRATION["beat_this"]["dataset"])
        self.assertIn("Ballroom", cal.CALIBRATION["librosa_v6"]["dataset"])

    # ---- S2: honest status on the librosa fallback ----
    def test_fallback_ramp_is_variable(self) -> None:
        with self._with_engine(present=False):
            result = self.ma.analyze(self.ramp)
        self.assertEqual(result["tempo_global"]["status"], "variable")

    def test_fallback_waltz_is_never_a_wrong_fixed_meter(self) -> None:
        with self._with_engine(present=False):
            result = self.ma.analyze(self.waltz)
        meter = result["meter"]
        self.assertFalse(meter["status"] == "fixed" and meter["value"] != 3, meter)

    def test_fallback_meter_never_fixed_outside_2346_or_below_calibration(self) -> None:
        self.assertTrue(hasattr(self.ma, "_fallback_meter_status"), "fallback meter status has no calibrated rule")
        for value, conf in ((5, 0.95), (7, 0.99), (4, 0.75), (3, 0.9)):
            status, kept = self.ma._fallback_meter_status(value, conf)
            self.assertEqual(status, "ambiguous", (value, conf))
            self.assertEqual(kept, value)

    def test_fallback_steady_click_is_fixed_tempo(self) -> None:
        with self._with_engine(present=False):
            result = self.ma.analyze(self.steady)
        self.assertEqual(result["tempo_global"]["status"], "fixed")
        self.assertAlmostEqual(result["tempo_global"]["bpm"], 120.0, delta=1.0)


class BeatEngineQualityTests(unittest.TestCase):
    """Quality bar of S1 on synthetic music with exact labels (generated, licence-free).

    Runs the INSTALLED engine (scripts/install-beat-engine.py).  When the engine is not
    installed the test skips, unless FILM_SUITE_REQUIRE_BEAT_ENGINE=1 makes that a failure.
    """

    def test_beat_and_downbeat_f_on_synthetic(self) -> None:
        path = DASH / "music_core" / "beat_engine.py"
        self.assertTrue(path.is_file(), "no Beat This! engine launcher music_core/beat_engine.py")
        engine = _load("fs_beat_engine_q", path)
        # w45-s8: the session's records base is its own temp (conftest), so the installed engine is named explicitly:
        # the override if set, else the machine's engines folder the conftest read from the starting environment.
        if not os.environ.get("FILM_SUITE_BEAT_ENGINE_DIR"):
            installed = str(Path(os.environ["FILM_SUITE_TEST_MACHINE_ENGINES"]) / "beat-this")
            patch = mock.patch.dict(os.environ, {"FILM_SUITE_BEAT_ENGINE_DIR": installed})
            patch.start()
            self.addCleanup(patch.stop)
        if engine.locate() is None:
            if os.environ.get("FILM_SUITE_REQUIRE_BEAT_ENGINE") == "1":
                self.fail("beat engine is not installed")
            self.skipTest("beat engine not installed (scripts/install-beat-engine.py)")
        synth = _load("fs_beat_synth", FIX / "synth.py")
        tmp = Path(tempfile.mkdtemp(prefix="fs_beat_q_"))
        fs, dfs = [], []
        for name, (y, beats, downs) in synth.items().items():
            p = tmp / f"{name}.wav"
            sf.write(str(p), y, synth.SR)
            out = engine.run(p, device="cpu")
            self.assertTrue(out["ok"], out)
            fs.append(synth.f_measure(beats, out["beats"]))
            dfs.append(synth.f_measure(downs, out["downbeats"]))
        self.assertGreaterEqual(float(np.mean(fs)), 0.85, fs)
        self.assertGreaterEqual(float(np.mean(dfs)), 0.70, dfs)


if __name__ == "__main__":
    unittest.main()


class BeatEngineGpuTurnTests(unittest.TestCase):
    def test_queue_is_read_after_waiting_for_the_engine_lock(self):
        """A second analysis waits for the first; work queued on ComfyUI meanwhile keeps it off the GPU."""
        engine = _load("fs_beat_engine_turn", DASH / "music_core" / "beat_engine.py")
        queue = ["empty"]

        class BusyWhenTurnComes:
            def __init__(self, *_a, **_k):
                pass

            def __enter__(self):
                queue[0] = "busy"

            def __exit__(self, *_exc):
                return None

        record = {"python": sys.executable, "runner": "runner.py", "checkpoint": "model.ckpt"}
        asked: list[str] = []

        def fake_run(_command, *, input, **_kwargs):
            asked.append(json.loads(input)["device"])
            return mock.Mock(returncode=1, stdout="", stderr="")

        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(engine, "locate", return_value=record), \
             mock.patch.object(engine, "_Lock", BusyWhenTurnComes), \
             mock.patch.object(engine, "comfy_queue_state", lambda: queue[0]), \
             mock.patch.object(engine, "gpu_memory_used_mb", return_value=1), \
             mock.patch.object(engine.local_data, "is_macos", return_value=False), \
             mock.patch.object(engine.subprocess, "run", fake_run):
            os.environ.pop("FILM_SUITE_BEAT_DEVICE", None)
            job = engine.run("song.wav")["job"]
        self.assertEqual((asked, job["queue"], job["requested_device"]), (["cpu"], "busy", "cpu"))
