from __future__ import annotations

import builtins
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch


_ROOT = Path(__file__).resolve().parents[2]
_PATH = _ROOT / "backend" / "film-suite" / "dashboard" / "music_core" / "contracts.py"
_SPEC = importlib.util.spec_from_file_location("music_contracts_under_test", _PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"cannot load {_PATH}")
_contracts = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_contracts)

_RESOLVER_PACKAGE_NAME = "music_contracts_resolver_probe"
_PACKAGE_SPEC = importlib.util.spec_from_file_location(
    _RESOLVER_PACKAGE_NAME,
    _ROOT / "backend" / "film-suite" / "dashboard" / "music_core" / "__init__.py",
    submodule_search_locations=[str(_ROOT / "backend" / "film-suite" / "dashboard" / "music_core")],
)
if _PACKAGE_SPEC is None or _PACKAGE_SPEC.loader is None:
    raise RuntimeError("cannot load music-core package")
_PACKAGE = importlib.util.module_from_spec(_PACKAGE_SPEC)
sys.modules[_RESOLVER_PACKAGE_NAME] = _PACKAGE
_PACKAGE_SPEC.loader.exec_module(_PACKAGE)
_RESOLVER_SPEC = importlib.util.spec_from_file_location(
    f"{_RESOLVER_PACKAGE_NAME}.resolver",
    _ROOT / "backend" / "film-suite" / "dashboard" / "music_core" / "resolver.py",
)
if _RESOLVER_SPEC is None or _RESOLVER_SPEC.loader is None:
    raise RuntimeError("cannot load music resolver")
_resolver = importlib.util.module_from_spec(_RESOLVER_SPEC)
sys.modules[_RESOLVER_SPEC.name] = _resolver
_RESOLVER_SPEC.loader.exec_module(_resolver)
_import_v6 = importlib.import_module(f"{_RESOLVER_PACKAGE_NAME}.import_v6")
ResolverMusicContractError = sys.modules[f"{_RESOLVER_PACKAGE_NAME}.contracts"].MusicContractError

MusicContractError = _contracts.MusicContractError
build_interpretation = _contracts.build_interpretation
canonical_json_bytes = _contracts.canonical_json_bytes
compute_evidence_id = _contracts.compute_evidence_id
compute_map_id = _contracts.compute_map_id
compute_waveform_id = _contracts.compute_waveform_id
default_interpretation_body = _contracts.default_interpretation_body
validate_evidence = _contracts.validate_evidence
validate_interpretation = _contracts.validate_interpretation
validate_interpretation_body = _contracts.validate_interpretation_body
validate_music_map = _contracts.validate_music_map
validate_waveform = _contracts.validate_waveform


_SHA = "a" * 64


def _sha(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _catalog() -> dict:
    value = {
        "match": None,
        "recording_id": None,
        "title": None,
        "catalog_snapshot_hash": "",
        "tempo": None,
        "meter": None,
        "structure": None,
        "citations": [],
    }
    body = dict(value)
    body.pop("catalog_snapshot_hash")
    value["catalog_snapshot_hash"] = _sha(body)
    return value


def _waveform() -> dict:
    value = {
        "schema": "studio.music-waveform/1",
        "track_sha256": _SHA,
        "waveform_id": "",
        "requested_bucket_rate_hz": 200,
        "estimated_effective_bucket_rate_hz": 1.0,
        "estimated_bucket_span_seconds": 1.0,
        "bucket_count": 4,
        "duration_seconds": 4.0,
        "buckets": [[-0.2, 0.3], [-0.1, 0.2], [0.0, 0.4], [-0.4, 0.1]],
    }
    value["waveform_id"] = compute_waveform_id(value)
    return value


def _candidate(family: str, body: dict) -> dict:
    value = dict(body)
    value["candidate_id"] = ""
    value["candidate_id"] = f"{family}.{_sha({key: value[key] for key in value if key != 'candidate_id'})}"
    return value


def _evidence() -> dict:
    parameters = {
        "target_sample_rate_hz": 22050,
        "main_hop_samples": 512,
        "tempo_refinement_hop_samples": 128,
        "waveform_requested_bucket_rate_hz": 200,
        "minimum_probe_seconds": 3.0,
    }
    value = {
        "schema": "studio.music-evidence/1",
        "track_sha256": _SHA,
        "evidence_id": "",
        "importer": {"id": "studio.music-v6-import", "version": "1"},
        "analyzer": {
            "id": "legacy-music-v6",
            "version": "unrecorded",
            "parameter_hash": _sha(parameters),
            "parameters": parameters,
            "runtime": {"status": "unrecorded_legacy"},
            "decoded_audio": {
                "duration_seconds": 4.0,
                "sample_rate_hz": 22050,
                "channels": 1,
                "stream_selector": "legacy_default_audio_stream",
            },
        },
        "waveform": {
            "waveform_id": _waveform()["waveform_id"],
            "requested_bucket_rate_hz": 200,
            "estimated_effective_bucket_rate_hz": 1.0,
            "estimated_bucket_span_seconds": 1.0,
            "bucket_count": 4,
            "encoding": "minmax-f32-json/1",
        },
        "families": {
            "tempo": {
                "status": "unavailable",
                "raw_curve": [],
                "candidates": [],
                "legacy_selected": {"bpm": None, "status": "none", "source": "signal", "confidence": None},
                "legacy_curve_status": "unavailable",
                "legacy_normalized_curve_source": "legacy_hybrid",
                "legacy_normalized_curve": [],
                "legacy_diagnostics": {"triplet_bpm": None, "octave_margin": None, "octave_ambiguous": None, "alt_bpm": None},
            },
            "beats": {"status": "unavailable", "events": []},
            "meter": {
                "status": "unavailable", "candidates": [],
                "legacy_selected": {"beats_per_bar": None, "status": "none", "assumed": False, "source": "signal", "confidence": None},
                "regions": [],
            },
            "downbeats": {"status": "unavailable", "events": [], "family_confidence": None, "dependencies": []},
            "sections": {"status": "unavailable", "candidates": []},
            "accents": {"status": "unavailable", "events": []},
            "energy": {"status": "unavailable", "samples": [], "requested_sample_rate_hz": 20, "hop_samples": 1102, "estimated_effective_sample_rate_hz": 20.009074, "source": "signal", "method": "legacy_v6_energy"},
            "tonality": {"status": "unavailable", "candidates": []},
            "brightness": {"status": "unavailable", "hz": None, "normalized": None, "source": "signal", "method": "legacy_v6_brightness"},
            "catalog_facts": _catalog(),
            "lyrics_alignment_candidates": [],
        },
        "migration": {"source_schema": "flux3.music/6", "normalized_source_sha256": _SHA, "legacy_identified_recording": None, "loss_flags": []},
    }
    value["evidence_id"] = compute_evidence_id(value)
    return value


def _evidence_with_timing_events(beats: list[float], downbeats: list[float] | None = None) -> dict:
    value = _evidence()
    value["families"]["beats"] = {
        "status": "available",
        "events": [
            {"event_id": f"beat.{index:06d}", "time_seconds": time, "source": "signal", "method": "test", "confidence": None}
            for index, time in enumerate(beats, 1)
        ],
    }
    if downbeats is not None:
        value["families"]["downbeats"] = {
            "status": "available",
            "events": [
                {"event_id": f"downbeat.{index:06d}", "time_seconds": time, "source": "signal", "method": "test", "confidence": None}
                for index, time in enumerate(downbeats, 1)
            ],
            "family_confidence": None,
            "dependencies": [],
        }
    value["evidence_id"] = compute_evidence_id(value)
    return value


def _evidence_with_exact_catalog_tempo(status: str, bpm: int | float | None = None) -> dict:
    evidence = _evidence()
    candidate = _candidate("tempo", {
        "bpm": 120.0,
        "relation": "detected",
        "source": "signal",
        "method": "test",
        "confidence": 0.8,
        "selected_for_grid": True,
    })
    catalog = _catalog()
    catalog.update({
        "match": "sha256",
        "recording_id": "recording.catalog.fixture",
        "title": "Catalog Fixture",
        "tempo": {"status": status, "bpm": bpm, "candidates": []},
        "meter": {"status": "fixed", "value": 4},
        "citations": [{"kind": "recording_metadata", "url": "https://example.invalid/catalog-fixture"}],
    })
    catalog_body = dict(catalog)
    catalog_body.pop("catalog_snapshot_hash")
    catalog["catalog_snapshot_hash"] = _sha(catalog_body)
    evidence["families"]["catalog_facts"] = catalog
    evidence["families"]["tempo"]["status"] = "available"
    evidence["families"]["tempo"]["candidates"] = [candidate]
    evidence["evidence_id"] = compute_evidence_id(evidence)
    return evidence


def _resolved_mixed_map() -> dict:
    evidence = _evidence_with_timing_events([0, 1, 2, 3, 4], [0])
    body = default_interpretation_body()
    body["meter"].update({
        "mode": "mixed",
        "regions": [
            {"region_id": "meter.first", "start_seconds": 0, "end_seconds": 2, "numerator": 2, "denominator": 4, "confirmed_by_artist": True},
            {"region_id": "meter.second", "start_seconds": 2, "end_seconds": 4, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
        ],
    })
    return _resolver.resolve_music_map(evidence, body)


def _resolved_mixed_anchor_after_preamble_map() -> dict:
    evidence = _evidence_with_timing_events([0, 1, 2, 3, 4], [2])
    body = default_interpretation_body()
    body["meter"].update({
        "mode": "mixed",
        "regions": [
            {"region_id": "meter.pre", "start_seconds": 0, "end_seconds": 1, "numerator": 2, "denominator": 4, "confirmed_by_artist": True},
            {"region_id": "meter.anchor", "start_seconds": 1, "end_seconds": 3, "numerator": 2, "denominator": 4, "confirmed_by_artist": True},
            {"region_id": "meter.later", "start_seconds": 3, "end_seconds": 4, "numerator": 2, "denominator": 4, "confirmed_by_artist": True},
        ],
    })
    return _resolver.resolve_music_map(evidence, body)


def _resolved_mixed_invalid_then_valid_map() -> dict:
    evidence = _evidence_with_timing_events([0, 1, 2, 3, 4], [0])
    body = default_interpretation_body()
    body["meter"].update({
        "mode": "mixed",
        "regions": [
            {"region_id": "meter.invalid", "start_seconds": 0, "end_seconds": 2, "numerator": 3, "denominator": 8, "confirmed_by_artist": True},
            {"region_id": "meter.valid", "start_seconds": 2, "end_seconds": 4, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
        ],
    })
    return _resolver.resolve_music_map(evidence, body)


def _resolved_fixed_map() -> dict:
    evidence = _evidence_with_timing_events([0, 1, 2, 3, 4], [0])
    body = default_interpretation_body()
    body["meter"].update({"mode": "fixed", "numerator": 4, "denominator": 4})
    return _resolver.resolve_music_map(evidence, body)


def _resolved_fixed_ordinal_map() -> dict:
    evidence = _evidence_with_timing_events([0, 1, 2, 3, 4], [0])
    body = default_interpretation_body()
    body["meter"].update({"mode": "fixed", "numerator": 1, "denominator": 4})
    return _resolver.resolve_music_map(evidence, body)


def _resolved_offset_fixed_map() -> dict:
    evidence = _evidence_with_timing_events([0.25, 1.25, 2.25, 3.25], [0.2500005])
    body = default_interpretation_body()
    body["meter"].update({"mode": "fixed", "numerator": 1, "denominator": 4})
    return _resolver.resolve_music_map(evidence, body)


def _resolved_offset_bpb_map() -> dict:
    evidence = _evidence_with_timing_events([0.25, 1.25, 2.25, 3.25], [0.2500005])
    evidence["families"]["meter"] = {
        "status": "available",
        "candidates": [_candidate("meter", {
            "beats_per_bar": 1,
            "label": "1/4",
            "source": "signal",
            "method": "test",
            "confidence": 0.8,
        })],
        "legacy_selected": {"beats_per_bar": None, "status": "none", "assumed": False, "source": "signal", "confidence": None},
        "regions": [],
    }
    evidence["evidence_id"] = compute_evidence_id(evidence)
    return _resolver.resolve_music_map(evidence, default_interpretation_body())


def _resolved_catalog_meter_map(status: str) -> dict:
    timed = _evidence_with_timing_events([0, 1, 2, 3, 4], [0])
    evidence = _evidence_with_exact_catalog_tempo("fixed", 120.0)
    evidence["families"]["beats"] = copy.deepcopy(timed["families"]["beats"])
    evidence["families"]["downbeats"] = copy.deepcopy(timed["families"]["downbeats"])
    catalog = evidence["families"]["catalog_facts"]
    catalog["meter"] = {"status": status, "value": 4 if status == "fixed" else None}
    catalog_body = dict(catalog)
    catalog_body.pop("catalog_snapshot_hash")
    catalog["catalog_snapshot_hash"] = _sha(catalog_body)
    evidence["evidence_id"] = compute_evidence_id(evidence)
    return _resolver.resolve_music_map(evidence, default_interpretation_body())


def _resolved_signal_meter_map(status: str, *, candidate: bool = False) -> dict:
    evidence = _evidence_with_timing_events([0, 1, 2, 3, 4], [0])
    if candidate:
        evidence["families"]["meter"] = {
            "status": "available",
            "candidates": [_candidate("meter", {
                "beats_per_bar": 3,
                "label": "3/4",
                "source": "signal",
                "method": "test",
                "confidence": 0.8,
            })],
            "legacy_selected": {"beats_per_bar": None, "status": "none", "assumed": False, "source": "signal", "confidence": None},
            "regions": [],
        }
    else:
        evidence["families"]["meter"]["status"] = status
        evidence["families"]["meter"]["candidates"] = []
    evidence["evidence_id"] = compute_evidence_id(evidence)
    return _resolver.resolve_music_map(evidence, default_interpretation_body())


def _large_time_regular_grid_fixture() -> tuple[dict, dict, dict]:
    duration = 8388610.0
    anchor = 8388608.0
    authored_region_start = 8388609.001001

    waveform = _waveform()
    waveform["duration_seconds"] = duration
    waveform["estimated_effective_bucket_rate_hz"] = round(waveform["bucket_count"] / duration, 6)
    waveform["estimated_bucket_span_seconds"] = round(duration / waveform["bucket_count"], 6)
    waveform["waveform_id"] = compute_waveform_id(waveform)

    evidence = _evidence()
    evidence["analyzer"]["decoded_audio"]["duration_seconds"] = duration
    evidence["waveform"].update({
        "waveform_id": waveform["waveform_id"],
        "estimated_effective_bucket_rate_hz": waveform["estimated_effective_bucket_rate_hz"],
        "estimated_bucket_span_seconds": waveform["estimated_bucket_span_seconds"],
    })
    evidence["families"]["beats"] = {
        "status": "available",
        "events": [
            {"event_id": "beat.000001", "time_seconds": anchor, "source": "signal", "method": "test", "confidence": None},
            {"event_id": "beat.000002", "time_seconds": authored_region_start, "source": "signal", "method": "test", "confidence": None},
        ],
    }
    evidence["families"]["downbeats"] = {
        "status": "available",
        "events": [{"event_id": "downbeat.000001", "time_seconds": anchor, "source": "signal", "method": "test", "confidence": None}],
        "family_confidence": None,
        "dependencies": [],
    }
    evidence["families"]["energy"].update({
        "status": "available",
        "samples": [
            {"time_seconds": anchor, "value": 0.5},
            {"time_seconds": duration, "value": 0.25},
        ],
    })
    evidence["evidence_id"] = compute_evidence_id(evidence)

    body = default_interpretation_body()
    body["tempo"].update({"mode": "fixed", "bpm": 59.94, "grid_source": "regular_grid"})
    body["downbeat"].update({"mode": "anchor", "anchor_seconds": anchor})
    body["meter"].update({
        "mode": "mixed",
        "regions": [{
            "region_id": "meter.large",
            "start_seconds": authored_region_start,
            "end_seconds": duration,
            "numerator": 4,
            "denominator": 4,
            "confirmed_by_artist": True,
        }],
    })
    return evidence, body, waveform


def _resolved_near_boundary_map() -> dict:
    payload = json.loads((
        _ROOT / "tests" / "fixtures" / "music-v6" / "minimal-signal.json"
    ).read_text(encoding="utf-8"))
    evidence = _import_v6.import_v6(payload)[0]
    body = default_interpretation_body()
    body["tempo"].update({
        "mode": "fixed",
        "bpm": 120.0,
        "beat_unit": "quarter",
        "grid_source": "regular_grid",
    })
    body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.5108})
    body["meter"].update({"mode": "mixed", "confirmed_by_artist": True})
    body["meter"]["regions"] = [
        {
            "region_id": "anchor",
            "start_seconds": 0.0,
            "end_seconds": 3.0,
            "numerator": 3,
            "denominator": 4,
            "confirmed_by_artist": True,
        },
        {
            "region_id": "later",
            "start_seconds": 4.0108008,
            "end_seconds": 9.0,
            "numerator": 4,
            "denominator": 4,
            "confirmed_by_artist": True,
        },
    ]
    persisted = build_interpretation(
        track_sha256=evidence["track_sha256"],
        scope={"kind": "scratch"},
        revision=1,
        updated_at="2026-08-28T00:00:00Z",
        value=body,
    )
    # The resolver itself validates before returning.  Bypass only that final
    # call so this test can exercise the public validator independently.
    with patch.object(_resolver, "_validate_music_map", lambda value: value):
        return _resolver.resolve_music_map(evidence, persisted)


def _map() -> dict:
    value = {
        "schema": "studio.music-map/1", "track_sha256": _SHA, "map_id": "", "evidence_id": _SHA,
        "interpretation": {"scope": {"kind": "scratch"}, "revision": 1},
        "resolver": {"id": "studio.music-map-resolver", "version": "1"}, "duration_seconds": 4.0,
        "tempo": {"status": "unavailable", "bpm": None, "beat_unit": "quarter", "grid_source": "inherit", "confidence": None, "source_refs": []},
        "beats": [], "meter": {"status": "unavailable", "beats_per_bar": None, "numerator": None, "denominator": None, "regions": [], "confidence": None, "source_refs": []},
        "downbeats": [], "bars": [], "sections": [], "accents": [],
        "energy": {"requested_sample_rate_hz": 20, "hop_samples": 1102, "estimated_effective_sample_rate_hz": 20.009074, "samples": [], "source_refs": []},
        "lyrics": None, "warnings": [],
    }
    value["map_id"] = compute_map_id(value)
    return value


class MusicContractTests(unittest.TestCase):
    def assertInvalid(self, fn, *args, **kwargs) -> None:
        with self.assertRaises(MusicContractError):
            fn(*args, **kwargs)

    def test_public_canonical_json_detaches_hostile_json_containers_without_raw_hooks(self) -> None:
        class EvilList(list):
            def __len__(self):
                raise RuntimeError("hostile list length")

            def __iter__(self):
                raise RuntimeError("hostile list iterator")

        class EvilDict(dict):
            def __len__(self):
                raise RuntimeError("hostile dict length")

            def items(self):
                raise RuntimeError("hostile dict items")

        class EvilString(str):
            def __str__(self):
                raise RuntimeError("hostile string conversion")

            def encode(self, *args, **kwargs):
                raise RuntimeError("hostile string encoding")

        class EvilInt(int):
            def __repr__(self):
                raise RuntimeError("hostile integer representation")

        class EvilFloat(float):
            def __float__(self):
                raise RuntimeError("hostile float conversion")

            def __repr__(self):
                raise RuntimeError("hostile float representation")

        cases = (
            (EvilList([1]), b"[1]"),
            (EvilDict({"text": EvilString("歌曲")}), '{"text":"歌曲"}'.encode("utf-8")),
            (EvilInt(7), b"7"),
            (EvilFloat(1.5), b"1.5"),
        )
        for value, expected in cases:
            with self.subTest(value_type=type(value).__name__):
                try:
                    observed = canonical_json_bytes(value)
                except MusicContractError:
                    continue
                except Exception as exc:  # pragma: no cover - documents the public boundary
                    self.fail(f"raw hostile hook escaped: {type(exc).__name__}: {exc}")
                self.assertEqual(observed, expected)

    def test_public_artifact_ids_detach_hostile_mapping_without_deepcopy_hooks(self) -> None:
        class EvilDict(dict):
            def __deepcopy__(self, memo):
                raise RuntimeError("hostile deepcopy")

        cases = (
            (compute_evidence_id, _evidence()),
            (compute_waveform_id, _waveform()),
            (compute_map_id, _map()),
        )
        for compute_id, artifact in cases:
            with self.subTest(compute_id=compute_id.__name__):
                expected = compute_id(artifact)
                hostile = EvilDict(artifact)
                try:
                    observed = compute_id(hostile)
                except MusicContractError:
                    self.fail("valid hostile mapping was rejected")
                except Exception as exc:  # pragma: no cover - documents the public boundary
                    self.fail(f"raw hostile hook escaped: {type(exc).__name__}: {exc}")
                self.assertEqual(observed, expected)

    def test_build_interpretation_detaches_hostile_scope_before_validation(self) -> None:
        class EvilScope(dict):
            def __iter__(self):
                raise RuntimeError("hostile scope iterator")

        body = default_interpretation_body()
        cases = (
            (EvilScope({"kind": "scratch"}), {"kind": "scratch"}),
            (EvilScope({"kind": "project", "project_id": "prj_" + "b" * 32}), {"kind": "project", "project_id": "prj_" + "b" * 32}),
        )
        for hostile_scope, expected_scope in cases:
            with self.subTest(scope=expected_scope["kind"]):
                built = build_interpretation(
                    track_sha256=_SHA,
                    scope=hostile_scope,
                    revision=1,
                    updated_at="2026-08-28T00:00:00Z",
                    value=body,
                )
                self.assertIs(type(built["scope"]), dict)
                self.assertEqual(built["scope"], expected_scope)
                self.assertTrue(dict.__eq__(hostile_scope, expected_scope))

        with self.assertRaises(MusicContractError):
            build_interpretation(
                track_sha256=_SHA,
                scope=EvilScope({"kind": "default"}),
                revision=1,
                updated_at="2026-08-28T00:00:00Z",
                value=body,
            )

        ordinary_scope = {"kind": "project", "project_id": "prj_" + "c" * 32}
        body_bytes = canonical_json_bytes(body)
        scope_bytes = canonical_json_bytes(ordinary_scope)
        built = build_interpretation(
            track_sha256=_SHA,
            scope=ordinary_scope,
            revision=2,
            updated_at="2026-08-28T00:00:00Z",
            value=body,
        )
        self.assertEqual(canonical_json_bytes(built["scope"]), scope_bytes)
        self.assertEqual(canonical_json_bytes(body), body_bytes)
        self.assertEqual(ordinary_scope, {"kind": "project", "project_id": "prj_" + "c" * 32})
        self.assertEqual(body, default_interpretation_body())

    def test_v1_mixed_region_overlap_rejects_large_integer_boundaries_without_float_rounding(self) -> None:
        n = 2**54
        body = default_interpretation_body()
        body["meter"].update({
            "mode": "mixed",
            "confirmed_by_artist": True,
            "regions": [
                {"region_id": "before", "start_seconds": n - 1, "end_seconds": n + 1, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
                {"region_id": "after", "start_seconds": n, "end_seconds": n + 2, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
            ],
        })

        with self.assertRaises(MusicContractError) as caught:
            validate_interpretation_body(body)
        self.assertIn("regions must be ordered and non-overlapping", str(caught.exception))

    def test_v1_mixed_bar_end_must_remain_inside_its_meter_region(self) -> None:
        value = _resolved_mixed_map()
        value["resolver"]["version"] = "1"
        value["bars"] = value["bars"][:1]
        value["meter"]["regions"][0]["end_seconds"] = 2
        value["bars"][0]["end_seconds"] = 3
        value["map_id"] = compute_map_id(value)

        with self.assertRaises(MusicContractError) as caught:
            validate_music_map(value)
        self.assertIn("fully contained in its meter region", str(caught.exception))

    def test_v1_bar_ids_must_start_at_the_first_chronological_ordinal(self) -> None:
        value = _resolved_mixed_map()
        value["resolver"]["version"] = "1"
        value["bars"][0]["bar_id"] = "bar.000002"
        value["map_id"] = compute_map_id(value)

        with self.assertRaises(MusicContractError) as caught:
            validate_music_map(value)
        self.assertIn("chronological bar ordinal", str(caught.exception))

    def test_v1_beat_ids_must_start_at_the_first_chronological_ordinal(self) -> None:
        value = _resolved_mixed_map()
        value["resolver"]["version"] = "1"
        value["beats"][0]["event_id"] = "beat.000002"
        value["map_id"] = compute_map_id(value)

        with self.assertRaises(MusicContractError) as caught:
            validate_music_map(value)
        self.assertIn("chronological ordinal", str(caught.exception))

    def test_waveform_bucket_count_must_equal_the_number_of_bucket_rows(self) -> None:
        value = _waveform()
        self.assertEqual(len(value["buckets"]), 4)
        value.update({
            "bucket_count": 5,
            "estimated_effective_bucket_rate_hz": 1.25,
            "estimated_bucket_span_seconds": 0.8,
        })
        value["waveform_id"] = compute_waveform_id(value)

        with self.assertRaises(MusicContractError) as caught:
            validate_waveform(value)
        self.assertIn("length must equal bucket_count", str(caught.exception))

    def test_neutral_catalog_snapshot_hash_must_match_its_content(self) -> None:
        value = _evidence()
        value["families"]["catalog_facts"]["catalog_snapshot_hash"] = "b" * 64
        value["evidence_id"] = compute_evidence_id(value)

        with self.assertRaises(MusicContractError) as caught:
            validate_evidence(value)
        self.assertIn("does not match catalog facts content", str(caught.exception))

    def test_evidence_id_must_be_recomputed_from_the_complete_valid_artifact(self) -> None:
        value = _evidence()
        value["evidence_id"] = "b" * 64

        with self.assertRaises(MusicContractError) as caught:
            validate_evidence(value)
        self.assertIn("does not match complete artifact content", str(caught.exception))

    def test_map_id_must_be_recomputed_from_the_complete_valid_artifact(self) -> None:
        value = _map()
        value["map_id"] = "b" * 64

        with self.assertRaises(MusicContractError) as caught:
            validate_music_map(value)
        self.assertIn("does not match complete artifact content", str(caught.exception))

    def test_schema_literals_and_exact_object_keys(self) -> None:
        body = default_interpretation_body()
        self.assertEqual(set(body), {"tempo", "meter", "downbeat", "sections", "lyrics"})
        self.assertEqual(canonical_json_bytes({"é": "歌曲"}), '{"é":"歌曲"}'.encode("utf-8"))
        self.assertEqual(validate_evidence(_evidence())["schema"], "studio.music-evidence/1")
        self.assertEqual(validate_waveform(_waveform())["schema"], "studio.music-waveform/1")
        self.assertEqual(validate_music_map(_map())["schema"], "studio.music-map/1")

    def test_map_resolver_version_compatibility_and_schema(self) -> None:
        version_one = _map()
        version_two = copy.deepcopy(version_one)
        version_two["resolver"]["version"] = "2"
        version_two["map_id"] = compute_map_id(version_two)
        version_three = copy.deepcopy(version_two)
        version_three["resolver"]["version"] = "3"
        version_three["map_id"] = compute_map_id(version_three)

        accepted_one = validate_music_map(version_one)
        accepted_two = validate_music_map(version_two)
        self.assertEqual(accepted_one["resolver"]["version"], "1")
        self.assertEqual(accepted_two["resolver"]["version"], "2")
        self.assertEqual(accepted_two["schema"], "studio.music-map/1")
        self.assertInvalid(validate_music_map, version_three)

    def test_map_meter_beats_per_bar_matches_fixed_numerator_and_mixed_catalog_is_null(self) -> None:
        fixed = _map()
        fixed["meter"] = {
            "status": "fixed",
            "beats_per_bar": 4,
            "numerator": 4,
            "denominator": 4,
            "regions": [],
            "confidence": 1.0,
            "source_refs": ["interpretation:meter.denominator", "interpretation:meter.mode", "interpretation:meter.numerator"],
        }
        fixed["map_id"] = compute_map_id(fixed)
        self.assertEqual(validate_music_map(fixed)["meter"], fixed["meter"])

        for beats_per_bar in (3, None):
            with self.subTest(fixed_beats_per_bar=beats_per_bar):
                altered = copy.deepcopy(fixed)
                altered["meter"]["beats_per_bar"] = beats_per_bar
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

        mixed = _map()
        mixed["meter"] = {
            "status": "mixed",
            "beats_per_bar": None,
            "numerator": None,
            "denominator": None,
            "regions": [],
            "confidence": None,
            "source_refs": ["catalog:catalog_snapshot_hash", "catalog:meter"],
        }
        mixed["map_id"] = compute_map_id(mixed)
        self.assertEqual(validate_music_map(mixed)["meter"], mixed["meter"])

        altered_mixed = copy.deepcopy(mixed)
        altered_mixed["meter"]["beats_per_bar"] = 4
        altered_mixed["map_id"] = compute_map_id(altered_mixed)
        self.assertInvalid(validate_music_map, altered_mixed)

    def test_resolved_mixed_meter_regions_are_unique_ordered_and_nonoverlapping(self) -> None:
        valid = _resolved_mixed_map()
        self.assertEqual(valid["resolver"]["version"], "2")
        self.assertEqual(len(valid["meter"]["regions"]), 2)
        self.assertEqual(validate_music_map(valid)["meter"], valid["meter"])

        duplicate_id = copy.deepcopy(valid)
        duplicate_id["meter"]["regions"][1]["region_id"] = duplicate_id["meter"]["regions"][0]["region_id"]
        duplicate_id["map_id"] = compute_map_id(duplicate_id)
        self.assertInvalid(validate_music_map, duplicate_id)

        overlap = copy.deepcopy(valid)
        overlap["meter"]["regions"][1]["start_seconds"] = 1
        overlap["meter"]["regions"][1]["end_seconds"] = 3
        overlap["map_id"] = compute_map_id(overlap)
        self.assertInvalid(validate_music_map, overlap)

        out_of_order = copy.deepcopy(valid)
        out_of_order["meter"]["regions"][0]["start_seconds"] = 2
        out_of_order["meter"]["regions"][0]["end_seconds"] = 3
        out_of_order["meter"]["regions"][1]["start_seconds"] = 0
        out_of_order["meter"]["regions"][1]["end_seconds"] = 2
        out_of_order["map_id"] = compute_map_id(out_of_order)
        self.assertInvalid(validate_music_map, out_of_order)

    def test_resolved_bars_require_region_linkage_containment_and_exact_provenance(self) -> None:
        valid = _resolved_mixed_map()
        self.assertEqual(
            valid["bars"][0]["source_refs"],
            ["interpretation:meter.region.meter.first", "map:downbeat.000001", "map:meter", "map:tempo"],
        )
        self.assertEqual(
            valid["bars"][1]["source_refs"],
            ["interpretation:meter.region.meter.second", "map:meter", "map:tempo"],
        )

        mutations = []
        unknown_region = copy.deepcopy(valid)
        unknown_region["bars"][0]["meter_region_id"] = "meter.unknown"
        mutations.append(("unknown region", unknown_region))

        wrong_region = copy.deepcopy(valid)
        wrong_region["bars"][0]["meter_region_id"] = "meter.second"
        mutations.append(("wrong known region", wrong_region))

        outside_region = copy.deepcopy(valid)
        outside_region["bars"][0]["end_seconds"] = 3
        mutations.append(("bar outside region", outside_region))

        missing_region_ref = copy.deepcopy(valid)
        missing_region_ref["bars"][0]["source_refs"].remove("interpretation:meter.region.meter.first")
        mutations.append(("missing region ref", missing_region_ref))

        extra_downbeat_ref = copy.deepcopy(valid)
        extra_downbeat_ref["bars"][1]["source_refs"].append("map:downbeat.000001")
        extra_downbeat_ref["bars"][1]["source_refs"].sort()
        mutations.append(("extra later downbeat ref", extra_downbeat_ref))

        wrong_region_ref = copy.deepcopy(valid)
        wrong_region_ref["bars"][0]["source_refs"].remove("interpretation:meter.region.meter.first")
        wrong_region_ref["bars"][0]["source_refs"].append("interpretation:meter.region.meter.second")
        wrong_region_ref["bars"][0]["source_refs"].sort()
        mutations.append(("wrong region ref", wrong_region_ref))

        for name, altered in mutations:
            with self.subTest(name=name):
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

        fixed = _resolved_fixed_map()
        self.assertTrue(fixed["bars"])
        self.assertTrue(all(row["meter_region_id"] is None for row in fixed["bars"]))
        self.assertTrue(all(
            row["source_refs"] == ["map:downbeat.000001", "map:meter", "map:tempo"]
            for row in fixed["bars"]
        ))
        altered_fixed = copy.deepcopy(fixed)
        altered_fixed["bars"][0]["meter_region_id"] = "meter.first"
        altered_fixed["map_id"] = compute_map_id(altered_fixed)
        self.assertInvalid(validate_music_map, altered_fixed)

    def test_resolver_meter_statuses_require_exact_semantic_provenance(self) -> None:
        cases = [
            ("artist fixed", _resolved_fixed_map(), [
                "interpretation:meter.denominator", "interpretation:meter.mode", "interpretation:meter.numerator",
            ]),
            ("artist mixed", _resolved_mixed_map(), [
                "interpretation:meter.mode", "interpretation:meter.region.meter.first", "interpretation:meter.region.meter.second",
            ]),
            ("catalog fixed", _resolved_catalog_meter_map("fixed"), ["catalog:catalog_snapshot_hash", "catalog:meter"]),
            ("catalog mixed", _resolved_catalog_meter_map("mixed"), ["catalog:catalog_snapshot_hash", "catalog:meter"]),
            ("catalog ambiguous", _resolved_catalog_meter_map("ambiguous"), ["catalog:catalog_snapshot_hash", "catalog:meter"]),
            ("catalog none", _resolved_catalog_meter_map("none"), ["catalog:catalog_snapshot_hash", "catalog:meter"]),
            ("signal beats_per_bar_only", _resolved_signal_meter_map("available", candidate=True), None),
            ("signal ambiguous", _resolved_signal_meter_map("ambiguous"), []),
            ("signal unavailable", _resolved_signal_meter_map("unavailable"), []),
        ]
        for name, resolved, expected_refs in cases:
            with self.subTest(name=name):
                self.assertEqual(validate_music_map(resolved), resolved)
                if expected_refs is not None:
                    self.assertEqual(resolved["meter"]["source_refs"], expected_refs)
                if resolved["meter"]["status"] == "beats_per_bar_only":
                    self.assertTrue(
                        resolved["meter"]["source_refs"] == ["catalog:catalog_snapshot_hash", "catalog:meter"]
                        or (
                            len(resolved["meter"]["source_refs"]) == 1
                            and resolved["meter"]["source_refs"][0].startswith("evidence:meter.")
                        )
                    )
                if resolved["meter"]["status"] == "mixed" and resolved["meter"]["regions"]:
                    self.assertEqual(
                        [region["source_refs"] for region in resolved["meter"]["regions"]],
                        [["interpretation:meter.region.meter.first"], ["interpretation:meter.region.meter.second"]],
                    )

        altered_fixed = copy.deepcopy(_resolved_fixed_map())
        altered_fixed["meter"]["source_refs"] = ["catalog:meter"]
        altered_fixed["map_id"] = compute_map_id(altered_fixed)
        self.assertInvalid(validate_music_map, altered_fixed)

        altered_mixed = copy.deepcopy(_resolved_mixed_map())
        altered_mixed["meter"]["regions"][0]["source_refs"] = ["catalog:meter"]
        altered_mixed["map_id"] = compute_map_id(altered_mixed)
        self.assertInvalid(validate_music_map, altered_mixed)

    def test_public_validator_accepts_real_resolver_near_boundary_map(self) -> None:
        result = _resolved_near_boundary_map()

        self.assertEqual(result["meter"]["regions"][1]["start_seconds"], 4.0108008)
        self.assertEqual(result["bars"][2]["start_seconds"], 4.0108)
        self.assertEqual(validate_music_map(result), result)

    def test_public_validator_rejects_near_boundary_nonbeat_start(self) -> None:
        altered = _resolved_near_boundary_map()
        altered["bars"][2]["start_seconds"] = 4.0108001
        altered["map_id"] = compute_map_id(altered)

        self.assertInvalid(validate_music_map, altered)

    def test_map_bar_numbers_are_consecutive_global_ordinals(self) -> None:
        valid = _resolved_fixed_ordinal_map()
        self.assertEqual([row["number"] for row in validate_music_map(valid)["bars"]], [1, 2, 3, 4])

        for numbers in ([9, 2, 3, 4], [1, 3, 3, 4], [1, 2, 2, 4]):
            with self.subTest(numbers=numbers):
                altered = copy.deepcopy(valid)
                for row, number in zip(altered["bars"], numbers):
                    row["number"] = number
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

    def test_v2_neutral_meter_statuses_reject_injected_bars(self) -> None:
        for status, source_refs in (("ambiguous", []), ("none", ["interpretation:meter.mode"]), ("unavailable", [])):
            with self.subTest(status=status):
                altered = _map()
                altered["resolver"]["version"] = "2"
                altered["meter"].update({"status": status, "source_refs": source_refs})
                altered["bars"] = [{
                    "bar_id": "bar.000001", "number": 1, "start_seconds": 0, "end_seconds": 1,
                    "meter_region_id": None, "source_refs": [],
                }]
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

    def test_v1_bars_retain_structural_compatibility(self) -> None:
        legacy = _map()
        legacy["bars"] = [
            {"bar_id": "bar.000001", "number": 1, "start_seconds": 0, "end_seconds": 1, "meter_region_id": None, "source_refs": []},
            {"bar_id": "bar.000002", "number": 2, "start_seconds": 1, "end_seconds": 4, "meter_region_id": None, "source_refs": []},
        ]
        legacy["map_id"] = compute_map_id(legacy)
        self.assertEqual(validate_music_map(legacy), legacy)

    def test_v2_mixed_bars_require_global_downbeat_and_reference(self) -> None:
        altered = _resolved_mixed_map()
        altered["downbeats"] = []
        altered["bars"][0]["source_refs"].remove("map:downbeat.000001")
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_mixed_bars_reject_positive_bar_in_pre_anchor_region(self) -> None:
        altered = _resolved_mixed_anchor_after_preamble_map()
        altered["bars"][0].update({
            "start_seconds": 0, "end_seconds": 1, "meter_region_id": "meter.pre",
            "source_refs": ["interpretation:meter.region.meter.pre", "map:meter", "map:tempo"],
        })
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_mixed_bars_require_anchor_region_containment(self) -> None:
        altered = _resolved_mixed_map()
        altered["downbeats"][0]["time_seconds"] = 4
        altered["bars"][0]["source_refs"].remove("map:downbeat.000001")
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_mixed_bar_start_and_end_must_match_expected_projection(self) -> None:
        altered = _resolved_mixed_map()
        altered["bars"][1].update({"start_seconds": 2.5, "end_seconds": 3.5})
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_mixed_later_bar_must_begin_at_region_phase_beat(self) -> None:
        altered = _resolved_mixed_map()
        altered["bars"][1].update({"start_seconds": 3, "end_seconds": 4})
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_fixed_and_bpb_first_bar_uses_exact_matched_beat_projection(self) -> None:
        for name, valid in (("fixed", _resolved_offset_fixed_map()), ("beats_per_bar_only", _resolved_offset_bpb_map())):
            with self.subTest(name=name):
                self.assertEqual(valid["bars"][0]["start_seconds"], 0.25)
                self.assertEqual(valid["bars"][0]["end_seconds"], 1.25)
                self.assertEqual(validate_music_map(valid), valid)
                altered = copy.deepcopy(valid)
                altered["bars"][0].update({"start_seconds": 0, "end_seconds": 1})
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

    def test_v2_bar_count_must_match_complete_fixed_projection(self) -> None:
        altered = _resolved_fixed_ordinal_map()
        altered["bars"].pop()
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_mixed_invalid_region_withholds_only_that_region(self) -> None:
        resolved = _resolved_mixed_invalid_then_valid_map()
        self.assertEqual([row["meter_region_id"] for row in resolved["bars"]], ["meter.valid"])
        self.assertEqual([row["number"] for row in resolved["bars"]], [1])
        self.assertEqual(resolved["warnings"], [{"code": "bar_math_withheld", "source_refs": ["map:meter", "map:tempo"]}, {"code": "catalog_snapshot_absent", "source_refs": ["catalog:catalog_snapshot_hash"]}])
        self.assertEqual(validate_music_map(resolved), resolved)

    def test_v2_mixed_bar_count_rejects_missing_or_extra_projection_rows(self) -> None:
        missing = _resolved_mixed_map()
        missing["bars"].pop()
        missing["map_id"] = compute_map_id(missing)
        self.assertInvalid(validate_music_map, missing)

        extra = _resolved_mixed_map()
        extra["bars"].append({
            "bar_id": "bar.000003", "number": 3, "start_seconds": 4, "end_seconds": 4,
            "meter_region_id": "meter.second", "source_refs": ["interpretation:meter.region.meter.second", "map:meter", "map:tempo"],
        })
        extra["map_id"] = compute_map_id(extra)
        self.assertInvalid(validate_music_map, extra)

    def test_v2_bars_reject_zero_length_exclusive_region_or_track_end(self) -> None:
        mixed = _resolved_mixed_map()
        mixed["bars"][1].update({"start_seconds": 4, "end_seconds": 4})
        mixed["map_id"] = compute_map_id(mixed)
        self.assertInvalid(validate_music_map, mixed)

        fixed = _resolved_fixed_ordinal_map()
        fixed["bars"][-1].update({"start_seconds": 4, "end_seconds": 4})
        fixed["map_id"] = compute_map_id(fixed)
        self.assertInvalid(validate_music_map, fixed)

    def test_v2_bar_projection_preserves_duration_authority_for_equal_values(self) -> None:
        valid = _resolved_fixed_ordinal_map()
        self.assertIs(type(valid["duration_seconds"]), float)
        self.assertIs(type(valid["bars"][-1]["end_seconds"]), float)
        self.assertEqual(canonical_json_bytes(valid["bars"][-1]["end_seconds"]), canonical_json_bytes(valid["duration_seconds"]))
        self.assertEqual(validate_music_map(valid), valid)

        altered = copy.deepcopy(valid)
        altered["bars"][-1]["end_seconds"] = 4
        altered["map_id"] = compute_map_id(altered)
        self.assertInvalid(validate_music_map, altered)

    def test_v2_bar_projection_requires_authoritative_json_number_bytes(self) -> None:
        fixed = _resolved_fixed_ordinal_map()
        self.assertEqual(canonical_json_bytes(fixed["bars"][0]["start_seconds"]), b"0")
        self.assertEqual(canonical_json_bytes(fixed["beats"][0]["time_seconds"]), b"0")
        self.assertEqual(canonical_json_bytes(fixed["bars"][0]["end_seconds"]), b"1")
        self.assertEqual(canonical_json_bytes(fixed["beats"][1]["time_seconds"]), b"1")
        self.assertEqual(canonical_json_bytes(fixed["bars"][-1]["end_seconds"]), b"4.0")
        self.assertEqual(canonical_json_bytes(fixed["duration_seconds"]), b"4.0")

        mutations = [
            ("beat-derived start", 0, "start_seconds", 0.0),
            ("beat-derived non-final end", 0, "end_seconds", 1.0),
            ("duration clamp", -1, "end_seconds", 4),
        ]
        for name, index, field, value in mutations:
            with self.subTest(name=name):
                altered = copy.deepcopy(fixed)
                altered["bars"][index][field] = value
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

        mixed = _resolved_mixed_anchor_after_preamble_map()
        self.assertEqual(
            canonical_json_bytes(mixed["bars"][0]["end_seconds"]),
            canonical_json_bytes(mixed["meter"]["regions"][1]["end_seconds"]),
        )
        altered_mixed = copy.deepcopy(mixed)
        altered_mixed["bars"][0]["end_seconds"] = 3.0
        altered_mixed["map_id"] = compute_map_id(altered_mixed)
        self.assertInvalid(validate_music_map, altered_mixed)

    def test_music_timing_projection_is_canonical_and_identity_independent(self) -> None:
        keys = ["track_sha256", "evidence_id", "resolver", "duration_seconds", "tempo", "beats", "meter", "downbeats", "bars", "warnings"]
        base = _map()
        base["resolver"]["version"] = "2"
        base["map_id"] = compute_map_id(base)
        validated = validate_music_map(base)
        original = copy.deepcopy(validated)
        projection = _contracts.music_timing_projection(validated)
        self.assertEqual(list(projection), keys)
        self.assertEqual(canonical_json_bytes(projection), canonical_json_bytes({key: validated[key] for key in keys}))
        for excluded in ("schema", "draft_fingerprint", "map_id", "interpretation", "sections", "accents", "energy", "lyrics"):
            self.assertNotIn(excluded, projection)
        projection["tempo"]["status"] = "mutated"
        self.assertEqual(validated, original)

        preview = {key: validated[key] for key in keys}
        preview.update({"schema": "studio.music-map-preview/1", "draft_fingerprint": _SHA})
        self.assertEqual(canonical_json_bytes(_contracts.music_timing_projection(preview)), canonical_json_bytes({key: validated[key] for key in keys}))

        resolved_again = validate_music_map(copy.deepcopy(base))
        base_projection_bytes = canonical_json_bytes(_contracts.music_timing_projection(validated))
        self.assertEqual(resolved_again["map_id"], validated["map_id"])
        self.assertEqual(canonical_json_bytes(_contracts.music_timing_projection(resolved_again)), base_projection_bytes)
        revision_two = copy.deepcopy(validated)
        revision_two["interpretation"]["revision"] += 1
        revision_two["map_id"] = compute_map_id(revision_two)
        revision_two = validate_music_map(revision_two)
        self.assertNotEqual(revision_two["map_id"], validated["map_id"])
        self.assertEqual(canonical_json_bytes(_contracts.music_timing_projection(revision_two)), base_projection_bytes)

        for field, value in (("track_sha256", "b" * 64), ("evidence_id", "c" * 64), ("duration_seconds", 5.0)):
            changed = copy.deepcopy(validated)
            changed[field] = value
            changed["map_id"] = compute_map_id(changed)
            changed = validate_music_map(changed)
            with self.subTest(field=field):
                self.assertNotEqual(canonical_json_bytes(_contracts.music_timing_projection(changed)), base_projection_bytes)

    def test_unknown_keys_rejected_at_every_object_boundary(self) -> None:
        cases = [
            (validate_evidence, _evidence(), "unexpected"),
            (validate_waveform, _waveform(), "unexpected"),
            (validate_music_map, _map(), "unexpected"),
            (validate_interpretation_body, default_interpretation_body(), "unexpected"),
        ]
        for function, value, key in cases:
            with self.subTest(function=function.__name__):
                value[key] = True
                self.assertInvalid(function, value)
        value = _evidence()
        value["analyzer"]["decoded_audio"]["unexpected"] = 1
        self.assertInvalid(validate_evidence, value)
        value = _map()
        value["tempo"]["unexpected"] = 1
        self.assertInvalid(validate_music_map, value)

    def test_hash_text_requires_lowercase_sha256(self) -> None:
        for function, key, value in ((validate_evidence, "track_sha256", _evidence()), (validate_waveform, "track_sha256", _waveform()), (validate_music_map, "track_sha256", _map())):
            value[key] = _SHA.upper()
            with self.subTest(function=function.__name__):
                self.assertInvalid(function, value)
        body = default_interpretation_body()
        body["lyrics"] = {"original_text": "x", "language": None, "source": "artist", "text_sha256": _SHA.upper(), "lines": [], "words": []}
        self.assertInvalid(validate_interpretation_body, body)

    def test_booleans_are_not_numbers(self) -> None:
        waveform = _waveform()
        waveform["duration_seconds"] = True
        self.assertInvalid(validate_waveform, waveform)
        body = default_interpretation_body()
        body["tempo"]["bpm"] = True
        body["tempo"]["mode"] = "fixed"
        self.assertInvalid(validate_interpretation_body, body)
        evidence = _evidence()
        evidence["analyzer"]["decoded_audio"]["channels"] = True
        self.assertInvalid(validate_evidence, evidence)

    def test_nonfinite_numbers_are_rejected(self) -> None:
        for number in (math.nan, math.inf, -math.inf):
            self.assertInvalid(canonical_json_bytes, {"number": number})
            waveform = _waveform()
            waveform["estimated_bucket_span_seconds"] = number
            self.assertInvalid(validate_waveform, waveform)

    def test_plain_numbers_keep_the_projection_and_value_of_their_json_text(self) -> None:
        """Plain numbers are not written out and parsed back; what comes out must be what that round trip gives."""
        class Count(int):
            pass

        class Level(float):
            pass

        numbers = [0, 1, -1, 2**63, -(2**64), 2**64 + 1, 10**400, 0.0, -0.0, 0.1, 1 / 3, 1e16, 1e-7, 5e-324, 1.7976931348623157e308, Count(7), Level(0.25)]
        for number in numbers:
            with self.subTest(number=repr(number)[:40]):
                text = int.__repr__(number) if isinstance(number, int) else float.__repr__(number)
                projection, normalized = _contracts._numeric_projection_and_value(number, "$")
                self.assertEqual(projection.as_tuple(), Decimal(text).as_tuple())
                for value in (normalized, _contracts._detached([number])[0]):
                    self.assertIs(type(value), type(json.loads(text)))
                    self.assertEqual(repr(value), repr(json.loads(text)))

    def test_numbers_that_are_no_json_value_are_still_refused(self) -> None:
        for name, number in (("nan", math.nan), ("inf", math.inf), ("-inf", -math.inf), ("int of 5001 digits", 10**5000)):
            for read in (_contracts._detached, lambda value: _contracts._number(value, "$")):
                with self.subTest(number=name), self.assertRaisesRegex(_contracts.MusicContractError, "must be a valid finite JSON number"):
                    read(number)

    def test_a_waveform_of_plain_numbers_is_checked_without_parsing_them_back(self) -> None:
        count, duration = 2000, 10.0
        waveform = {"schema": "studio.music-waveform/1", "track_sha256": "a" * 64, "waveform_id": "", "requested_bucket_rate_hz": 200,
                    "estimated_effective_bucket_rate_hz": 200.0, "estimated_bucket_span_seconds": 0.005, "bucket_count": count,
                    "duration_seconds": duration, "buckets": [[-index / count, index / count] for index in range(count)]}
        with patch.object(_contracts.json, "loads", wraps=json.loads) as parse:
            waveform["waveform_id"] = _contracts.compute_waveform_id(waveform)
            self.assertEqual(_contracts.validate_waveform(waveform), waveform)
        self.assertEqual(parse.call_count, 0)

    def test_depth_list_string_and_artifact_byte_limits(self) -> None:
        nested: object = 1
        for _ in range(12):
            nested = [nested]
        self.assertInvalid(canonical_json_bytes, nested)
        self.assertInvalid(canonical_json_bytes, [0] * 2_000_001)
        self.assertInvalid(canonical_json_bytes, "x" * (1024 * 1024 + 1))
        body = default_interpretation_body()
        body["sections"] = [{"section_id": "section.x", "start_seconds": 0, "end_seconds": 1, "label": "A", "status": "artist_draft"}]
        self.assertEqual(validate_interpretation_body(body)["sections"][0]["label"], "A")

    def test_time_ranges_are_ordered_and_bounded(self) -> None:
        waveform = _waveform()
        waveform["buckets"] = [[0, 1]] * 4
        waveform["duration_seconds"] = 4
        waveform["estimated_effective_bucket_rate_hz"] = 1
        waveform["estimated_bucket_span_seconds"] = 1
        waveform["waveform_id"] = compute_waveform_id(waveform)
        self.assertInvalid(validate_waveform, {**waveform, "duration_seconds": -1})
        body = default_interpretation_body()
        body["sections"] = [{"section_id": "section.x", "start_seconds": 2, "end_seconds": 1, "label": "bad", "status": "artist_draft"}]
        self.assertInvalid(validate_interpretation_body, body, duration_seconds=4)
        body["sections"][0]["start_seconds"] = 0
        body["sections"][0]["end_seconds"] = 5
        self.assertInvalid(validate_interpretation_body, body, duration_seconds=4)

    def test_waveform_shape_count_and_estimate_equations(self) -> None:
        value = _waveform()
        self.assertEqual(validate_waveform(value)["bucket_count"], 4)
        bad = copy.deepcopy(value)
        bad["bucket_count"] = 3
        bad["waveform_id"] = compute_waveform_id(bad)
        self.assertInvalid(validate_waveform, bad)
        bad = copy.deepcopy(value)
        bad["estimated_effective_bucket_rate_hz"] = 2
        bad["waveform_id"] = compute_waveform_id(bad)
        self.assertInvalid(validate_waveform, bad)
        bad = copy.deepcopy(value)
        bad["buckets"][0] = [0.5, -0.5]
        bad["waveform_id"] = compute_waveform_id(bad)
        self.assertInvalid(validate_waveform, bad)

    def test_waveform_accepts_historical_python_round_from_canonical_duration(self) -> None:
        value = _waveform()
        value.update({
            "estimated_effective_bucket_rate_hz": round(1 / 640.0, 6),
            "estimated_bucket_span_seconds": round(640.0 / 1, 6),
            "bucket_count": 1,
            "duration_seconds": 640.0,
            "buckets": [[-0.2, 0.3]],
        })
        value["waveform_id"] = compute_waveform_id(value)
        self.assertEqual(validate_waveform(value), value)

        class HostileDuration(float):
            def __new__(cls, stored_value: float):
                return super().__new__(cls, stored_value)

            def __float__(self) -> float:
                raise AssertionError("waveform validation must not coerce duration via __float__")

            def __reduce_ex__(self, protocol: int):
                return type(self), (float.__float__(self),)

        hostile = copy.deepcopy(value)
        hostile["duration_seconds"] = HostileDuration(640.0)
        self.assertEqual(canonical_json_bytes(hostile["duration_seconds"]), b"640.0")
        hostile["waveform_id"] = compute_waveform_id(hostile)
        normalized = validate_waveform(hostile)
        self.assertEqual(normalized["estimated_effective_bucket_rate_hz"], 0.001563)
        self.assertEqual(normalized["estimated_bucket_span_seconds"], 640.0)

    def test_interpretation_scope_and_default_rules(self) -> None:
        body = default_interpretation_body()
        self.assertEqual(validate_interpretation_body(body), body)
        built = build_interpretation(track_sha256=_SHA, scope={"kind": "scratch"}, revision=1, updated_at="2026-08-28T00:00:00Z", value=body)
        self.assertEqual(validate_interpretation(built), built)
        project = copy.deepcopy(built)
        project["scope"] = {"kind": "project", "project_id": "prj_" + "b" * 32}
        self.assertEqual(validate_interpretation(project)["scope"]["kind"], "project")
        project["scope"] = {"kind": "scratch", "project_id": "prj_" + "b" * 32}
        self.assertInvalid(validate_interpretation, project)

    def test_artist_body_cannot_set_envelope_fields(self) -> None:
        body = default_interpretation_body()
        for field in ("schema", "track_sha256", "scope", "revision", "updated_at"):
            candidate = copy.deepcopy(body)
            candidate[field] = 1
            self.assertInvalid(validate_interpretation_body, candidate)

    def test_tempo_mode_combinations(self) -> None:
        for mode in ("inherit", "variable", "no_pulse"):
            body = default_interpretation_body()
            body["tempo"]["mode"] = mode
            if mode == "no_pulse":
                body["tempo"]["grid_source"] = "inherit"
            self.assertEqual(validate_interpretation_body(body)["tempo"]["mode"], mode)
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120.0})
        self.assertEqual(validate_interpretation_body(body)["tempo"]["bpm"], 120.0)
        for bad in (
            {"mode": "fixed", "bpm": None, "selected_candidate_id": None},
            {"mode": "inherit", "bpm": 120, "selected_candidate_id": None},
            {"mode": "no_pulse", "bpm": None, "selected_candidate_id": None, "grid_source": "regular_grid"},
        ):
            candidate = default_interpretation_body()
            candidate["tempo"].update(bad)
            self.assertInvalid(validate_interpretation_body, candidate)

    def test_selected_tempo_candidate_combinations(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "variable", "selected_candidate_id": "tempo." + _SHA})
        self.assertEqual(validate_interpretation_body(body)["tempo"]["selected_candidate_id"], "tempo." + _SHA)
        body["tempo"]["mode"] = "fixed"
        body["tempo"]["bpm"] = 120
        self.assertInvalid(validate_interpretation_body, body)
        body = default_interpretation_body()
        body["tempo"].update({"mode": "no_pulse", "selected_candidate_id": "tempo." + _SHA})
        self.assertInvalid(validate_interpretation_body, body)

    def test_meter_mode_combinations(self) -> None:
        body = default_interpretation_body()
        body["meter"].update({"mode": "fixed", "numerator": 4, "denominator": 4})
        self.assertEqual(validate_interpretation_body(body)["meter"]["mode"], "fixed")
        body = default_interpretation_body()
        body["meter"].update({"mode": "mixed", "regions": [{"region_id": "r1", "start_seconds": 0, "end_seconds": 2, "numerator": 3, "denominator": 4, "confirmed_by_artist": True}]})
        self.assertEqual(validate_interpretation_body(body, duration_seconds=4)["meter"]["regions"][0]["region_id"], "r1")
        body["meter"]["numerator"] = 4
        self.assertInvalid(validate_interpretation_body, body)

    def test_mixed_meter_region_ids_are_unique(self) -> None:
        body = default_interpretation_body()
        body["meter"].update({
            "mode": "mixed",
            "regions": [
                {"region_id": "meter.same", "start_seconds": 0, "end_seconds": 2, "numerator": 3, "denominator": 4, "confirmed_by_artist": True},
                {"region_id": "meter.same", "start_seconds": 2, "end_seconds": 4, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
            ],
        })

        self.assertInvalid(validate_interpretation_body, body, duration_seconds=4)

    def test_mixed_meter_region_rejects_exact_reversed_large_integer_bounds(self) -> None:
        n = 2**54
        body = default_interpretation_body()
        body["meter"].update({
            "mode": "mixed",
            "regions": [{
                "region_id": "meter.large",
                "start_seconds": n + 1,
                "end_seconds": n,
                "numerator": 4,
                "denominator": 4,
                "confirmed_by_artist": True,
            }],
        })

        with self.assertRaises(MusicContractError) as caught:
            validate_interpretation_body(body, duration_seconds=n + 4)
        self.assertIn("start_seconds must be <= end_seconds", str(caught.exception))

    def test_interpretation_accepts_exact_timeline_tolerance_and_large_integer_endpoint(self) -> None:
        body = default_interpretation_body()
        body["sections"] = [
            {"section_id": "section.first", "start_seconds": 0, "end_seconds": 1, "label": "A", "status": "artist_draft"},
            {"section_id": "section.second", "start_seconds": 0.999999, "end_seconds": 2, "label": "B", "status": "artist_draft"},
        ]

        normalized = validate_interpretation_body(body, duration_seconds=2)

        self.assertEqual(
            [(row["start_seconds"], row["end_seconds"]) for row in normalized["sections"]],
            [(0, 1), (0.999999, 2)],
        )

        n = 2**54
        large_body = default_interpretation_body()
        large_body["sections"] = [{
            "section_id": "section.large",
            "start_seconds": n,
            "end_seconds": n + 1,
            "label": "Tail",
            "status": "artist_confirmed",
        }]

        large_normalized = validate_interpretation_body(large_body, duration_seconds=n + 1)

        section = large_normalized["sections"][0]
        self.assertIs(type(section["start_seconds"]), int)
        self.assertIs(type(section["end_seconds"]), int)
        self.assertEqual((section["start_seconds"], section["end_seconds"]), (n, n + 1))

    def test_downbeat_anchor_combinations(self) -> None:
        body = default_interpretation_body()
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.5})
        self.assertEqual(validate_interpretation_body(body, duration_seconds=4)["downbeat"]["anchor_seconds"], 0.5)
        for mode in ("inherit", "none"):
            body = default_interpretation_body()
            body["downbeat"].update({"mode": mode, "anchor_seconds": 0.5})
            self.assertInvalid(validate_interpretation_body, body, duration_seconds=4)

    def test_section_ids_text_overlap_and_no_lock_field(self) -> None:
        body = default_interpretation_body()
        body["sections"] = [
            {"section_id": "section.a", "start_seconds": 0, "end_seconds": 2, "label": "A", "status": "artist_draft"},
            {"section_id": "section.b", "start_seconds": 2, "end_seconds": 4, "label": "B", "status": "artist_confirmed"},
        ]
        self.assertEqual(len(validate_interpretation_body(body, duration_seconds=4)["sections"]), 2)
        bad = copy.deepcopy(body)
        bad["sections"][1]["start_seconds"] = 1
        self.assertInvalid(validate_interpretation_body, bad, duration_seconds=4)
        bad = copy.deepcopy(body)
        bad["sections"][0]["lock"] = True
        self.assertInvalid(validate_interpretation_body, bad, duration_seconds=4)

    def test_lyrics_text_hash_and_empty_phase2_alignment_rows(self) -> None:
        body = default_interpretation_body()
        text = "Héllo\nworld"
        body["lyrics"] = {"original_text": text, "language": "en", "source": "artist", "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "lines": [], "words": []}
        self.assertEqual(validate_interpretation_body(body)["lyrics"]["original_text"], text)
        bad = copy.deepcopy(body)
        bad["lyrics"]["lines"] = [{"line": 1}]
        self.assertInvalid(validate_interpretation_body, bad)
        bad = copy.deepcopy(body)
        bad["lyrics"]["text_sha256"] = _SHA
        self.assertInvalid(validate_interpretation_body, bad)

    def test_canonical_json_preserves_unicode_and_whitespace(self) -> None:
        value = {"z": "a  b\n", "é": "歌曲", "a": [1, True, None]}
        self.assertEqual(canonical_json_bytes(value), '{"a":[1,true,null],"z":"a  b\\n","é":"歌曲"}'.encode())
        self.assertNotEqual(canonical_json_bytes({"x": "a b"}), canonical_json_bytes({"x": "ab"}))

    def test_candidate_ids_hash_content_and_dedupe_exact_rows(self) -> None:
        value = _evidence()
        row = _candidate("tempo", {"bpm": 120.0, "relation": "detected", "source": "signal", "method": "legacy_v6_global_tempo", "confidence": 0.8, "selected_for_grid": True})
        value["families"]["tempo"]["candidates"] = [row, copy.deepcopy(row)]
        id_value = copy.deepcopy(value)
        id_value["families"]["tempo"]["candidates"] = [row]
        value["evidence_id"] = compute_evidence_id(id_value)
        output = validate_evidence(value)
        self.assertEqual(len(output["families"]["tempo"]["candidates"]), 1)
        expected = "tempo." + _sha({key: row[key] for key in row if key != "candidate_id"})
        self.assertEqual(output["families"]["tempo"]["candidates"][0]["candidate_id"], expected)
        bad = copy.deepcopy(value)
        bad["families"]["tempo"]["candidates"][0]["bpm"] = 121
        bad["evidence_id"] = compute_evidence_id(bad)
        self.assertInvalid(validate_evidence, bad)

    def test_event_ids_sort_duplicates_deterministically(self) -> None:
        value = _evidence()
        value["families"]["beats"] = {"status": "available", "events": [
            {"event_id": "beat.000002", "time_seconds": 1.0, "source": "signal", "method": "m", "confidence": None},
            {"event_id": "beat.000001", "time_seconds": 0.5, "source": "signal", "method": "m", "confidence": None},
            {"event_id": "beat.000003", "time_seconds": 0.5, "source": "signal", "method": "m", "confidence": None},
        ]}
        id_value = copy.deepcopy(value)
        id_value["families"]["beats"]["events"] = sorted(id_value["families"]["beats"]["events"], key=lambda row: row["time_seconds"])
        for ordinal, event in enumerate(id_value["families"]["beats"]["events"], 1):
            event["event_id"] = f"beat.{ordinal:06d}"
        value["evidence_id"] = compute_evidence_id(id_value)
        output = validate_evidence(value)
        events = output["families"]["beats"]["events"]
        self.assertEqual([event["event_id"] for event in events], ["beat.000001", "beat.000002", "beat.000003"])
        self.assertEqual([event["time_seconds"] for event in events], [0.5, 0.5, 1.0])

    def test_event_normalization_uses_canonical_accent_strength_and_salience_order(self) -> None:
        class FloatWithDifferentFloat(float):
            def __new__(cls, stored_value: float, float_value: float):
                instance = super().__new__(cls, stored_value)
                instance._float_value = float_value
                return instance

            def __float__(self) -> float:
                return self._float_value

            def __reduce_ex__(self, protocol: int):
                return type(self), (float.__float__(self), self._float_value)

        cases = (
            (
                "strength",
                FloatWithDifferentFloat(0.7, 0.9), 0.8, 0.5, 0.5,
                [(0.7, 0.5), (0.8, 0.5)],
            ),
            (
                "salience",
                0.7, 0.7, FloatWithDifferentFloat(0.2, 0.9), 0.8,
                [(0.7, 0.2), (0.7, 0.8)],
            ),
        )
        for discriminator, first_strength, second_strength, first_salience, second_salience, expected in cases:
            with self.subTest(discriminator=discriminator):
                value = _evidence()
                value["families"]["accents"] = {
                    "status": "available",
                    "events": [
                        {"event_id": "accent.000001", "time_seconds": 1.0, "source": "signal", "method": "canonical_accent", "confidence": None, "strength": first_strength, "salience": first_salience},
                        {"event_id": "accent.000002", "time_seconds": 1.0, "source": "signal", "method": "canonical_accent", "confidence": None, "strength": second_strength, "salience": second_salience},
                    ],
                }
                value["evidence_id"] = compute_evidence_id(value)

                normalized = validate_evidence(value)
                events = normalized["families"]["accents"]["events"]
                self.assertEqual([(row["strength"], row["salience"]) for row in events], expected)

    def test_event_normalization_orders_large_integer_json_times_exactly(self) -> None:
        value = _evidence()
        n = 2**54
        duration = n + 4
        value["analyzer"]["decoded_audio"]["duration_seconds"] = duration
        bucket_count = value["waveform"]["bucket_count"]
        value["waveform"]["estimated_effective_bucket_rate_hz"] = round(bucket_count / float(duration), 6)
        value["waveform"]["estimated_bucket_span_seconds"] = round(float(duration) / bucket_count, 6)

        def event(event_id: str, time_seconds: int) -> dict:
            return {
                "event_id": event_id,
                "time_seconds": time_seconds,
                "source": "signal",
                "method": "large_integer_regression",
                "confidence": None,
            }

        value["families"]["beats"] = {
            "status": "available",
            "events": [
                event("beat.000001", n + 1),
                event("beat.000002", n),
                event("beat.000003", n + 4),
            ],
        }
        expected = copy.deepcopy(value)
        expected["families"]["beats"]["events"] = [
            event("beat.000001", n),
            event("beat.000002", n + 1),
            event("beat.000003", n + 4),
        ]
        value["evidence_id"] = compute_evidence_id(expected)

        normalized = validate_evidence(value)

        self.assertEqual(
            [row["time_seconds"] for row in normalized["families"]["beats"]["events"]],
            [n, n + 1, n + 4],
        )
        self.assertEqual(
            [row["event_id"] for row in normalized["families"]["beats"]["events"]],
            ["beat.000001", "beat.000002", "beat.000003"],
        )
        self.assertTrue(all(type(row["time_seconds"]) is int for row in normalized["families"]["beats"]["events"]))

    def test_evidence_accepts_exact_integer_duration_boundary_events(self) -> None:
        value = _evidence()
        n = 2**54
        duration = n + 1
        value["analyzer"]["decoded_audio"]["duration_seconds"] = duration
        bucket_count = value["waveform"]["bucket_count"]
        value["waveform"]["estimated_effective_bucket_rate_hz"] = round(bucket_count / float(duration), 6)
        value["waveform"]["estimated_bucket_span_seconds"] = round(float(duration) / bucket_count, 6)
        value["families"]["beats"] = {"status": "available", "events": [{
            "event_id": "beat.000001", "time_seconds": duration,
            "source": "signal", "method": "large_integer_boundary", "confidence": None,
        }]}
        value["families"]["downbeats"] = {
            "status": "available", "events": [{
                "event_id": "downbeat.000001", "time_seconds": duration,
                "source": "signal", "method": "large_integer_boundary", "confidence": None,
            }], "family_confidence": None, "dependencies": [],
        }
        value["evidence_id"] = compute_evidence_id(value)

        normalized = validate_evidence(value)

        self.assertIs(type(normalized["analyzer"]["decoded_audio"]["duration_seconds"]), int)
        self.assertEqual(normalized["analyzer"]["decoded_audio"]["duration_seconds"], duration)
        self.assertIs(type(normalized["families"]["beats"]["events"][0]["time_seconds"]), int)
        self.assertEqual(normalized["families"]["beats"]["events"][0]["time_seconds"], duration)
        self.assertIs(type(normalized["families"]["downbeats"]["events"][0]["time_seconds"]), int)
        self.assertEqual(normalized["families"]["downbeats"]["events"][0]["time_seconds"], duration)

    def test_evidence_accepts_integer_section_endpoint_at_exact_duration(self) -> None:
        value = _evidence()
        n = 2**54
        duration = n + 1
        value["analyzer"]["decoded_audio"]["duration_seconds"] = duration
        bucket_count = value["waveform"]["bucket_count"]
        value["waveform"]["estimated_effective_bucket_rate_hz"] = round(bucket_count / float(duration), 6)
        value["waveform"]["estimated_bucket_span_seconds"] = round(float(duration) / bucket_count, 6)
        value["families"]["sections"] = {
            "status": "available",
            "candidates": [_candidate("section", {
                "start_seconds": n,
                "end_seconds": n + 1,
                "label": "Tail",
                "source": "signal",
                "method": "integer_section_endpoint",
                "confidence": None,
            })],
        }
        value["evidence_id"] = compute_evidence_id(value)

        normalized = validate_evidence(value)

        candidate = normalized["families"]["sections"]["candidates"][0]
        self.assertEqual(normalized["evidence_id"], compute_evidence_id(normalized))
        self.assertIs(type(candidate["start_seconds"]), int)
        self.assertIs(type(candidate["end_seconds"]), int)
        self.assertEqual((candidate["start_seconds"], candidate["end_seconds"]), (n, n + 1))

    def test_map_rejects_large_integer_event_order_collision(self) -> None:
        n = 2**54
        event_map = _map()
        event_map["duration_seconds"] = n + 4
        event_map["beats"] = [
            {"event_id": "beat.000001", "time_seconds": n + 1, "source_refs": []},
            {"event_id": "beat.000002", "time_seconds": n, "source_refs": []},
        ]
        event_map["map_id"] = compute_map_id(event_map)
        with self.assertRaises(MusicContractError) as event_error:
            validate_music_map(event_map)
        self.assertIn("rows must be ordered by time_seconds", str(event_error.exception))

        accepted_events = copy.deepcopy(event_map)
        accepted_events["beats"] = [
            {"event_id": "beat.000001", "time_seconds": n, "source_refs": []},
            {"event_id": "beat.000002", "time_seconds": n + 1, "source_refs": []},
        ]
        accepted_events["map_id"] = compute_map_id(accepted_events)
        normalized_events = validate_music_map(accepted_events)
        self.assertTrue(all(type(row["time_seconds"]) is int for row in normalized_events["beats"]))

    def test_map_rejects_large_integer_bar_overlap(self) -> None:
        n = 2**54
        bar_map = _map()
        bar_map["duration_seconds"] = n + 4
        bar_map["bars"] = [
            {"bar_id": "bar.000001", "number": 1, "start_seconds": n, "end_seconds": n + 1, "meter_region_id": None, "source_refs": []},
            {"bar_id": "bar.000002", "number": 2, "start_seconds": n, "end_seconds": n + 4, "meter_region_id": None, "source_refs": []},
        ]
        bar_map["map_id"] = compute_map_id(bar_map)
        with self.assertRaises(MusicContractError) as bar_error:
            validate_music_map(bar_map)
        self.assertIn("bars must be ordered and non-overlapping", str(bar_error.exception))

    def test_recomputable_hashes_match_artifact_content(self) -> None:
        for function, validator, value, field in ((compute_evidence_id, validate_evidence, _evidence(), "evidence_id"), (compute_waveform_id, validate_waveform, _waveform(), "waveform_id"), (compute_map_id, validate_music_map, _map(), "map_id")):
            normalized = validator(value)
            with self.subTest(field=field):
                self.assertEqual(normalized[field], function(normalized))

    def test_operational_fields_do_not_change_evidence_or_map_identity(self) -> None:
        evidence = _evidence()
        map_value = _map()
        self.assertEqual(compute_evidence_id({**evidence, "evidence_id": "0" * 64}), compute_evidence_id(evidence))
        self.assertEqual(compute_map_id({**map_value, "map_id": "0" * 64}), compute_map_id(map_value))
        self.assertNotIn("source_path", validate_evidence(evidence))
        self.assertNotIn("updated_at", validate_music_map(map_value))

    def test_interpretation_envelope_owns_scope_revision_and_time(self) -> None:
        built = build_interpretation(track_sha256=_SHA, scope={"kind": "project", "project_id": "prj_" + "c" * 32}, revision=3, updated_at="2026-08-28T00:00:00Z", value=default_interpretation_body())
        self.assertEqual(built["revision"], 3)
        self.assertEqual(built["scope"]["kind"], "project")
        self.assertInvalid(build_interpretation, track_sha256=_SHA, scope={"kind": "scratch"}, revision=0, updated_at="2026-08-28T00:00:00Z", value=default_interpretation_body())
        bad = copy.deepcopy(built)
        bad["updated_at"] = "2026-08-28T00:00:00+00:00"
        self.assertInvalid(validate_interpretation, bad)

    def test_tonality_strict_shape(self) -> None:
        value = _evidence()
        row = _candidate("tonality", {"key": "C#", "mode": "minor", "confidence": 0.7, "source": "signal", "method": "legacy_v6_key_mode", "planning_constraint": False})
        value["families"]["tonality"] = {"status": "available", "candidates": [row]}
        value["evidence_id"] = compute_evidence_id(value)
        self.assertEqual(validate_evidence(value)["families"]["tonality"]["candidates"][0]["key"], "C#")
        bad = copy.deepcopy(value)
        bad["families"]["tonality"]["candidates"][0]["planning_constraint"] = True
        bad["evidence_id"] = compute_evidence_id(bad)
        self.assertInvalid(validate_evidence, bad)

    def test_brightness_strict_shape(self) -> None:
        value = _evidence()
        value["families"]["brightness"] = {"status": "available", "hz": 2200.0, "normalized": 0.4, "source": "signal", "method": "legacy_v6_brightness"}
        value["evidence_id"] = compute_evidence_id(value)
        self.assertEqual(validate_evidence(value)["families"]["brightness"]["hz"], 2200.0)
        bad = copy.deepcopy(value)
        bad["families"]["brightness"]["normalized"] = 2
        bad["evidence_id"] = compute_evidence_id(bad)
        self.assertInvalid(validate_evidence, bad)

    def test_warning_codes_and_source_refs_are_valid(self) -> None:
        value = _map()
        value["warnings"] = [
            {"code": "catalog_snapshot_absent", "source_refs": ["catalog:catalog_snapshot_hash"]},
            {"code": "selected_candidate_missing", "source_refs": ["interpretation:tempo.selected_candidate_id"]},
            {"code": "selected_candidate_missing", "source_refs": ["interpretation:tempo.selected_candidate_id"]},
        ]
        id_value = copy.deepcopy(value)
        id_value["warnings"] = [value["warnings"][1], value["warnings"][0]]
        value["map_id"] = compute_map_id(id_value)
        output = validate_music_map(value)
        self.assertEqual([row["code"] for row in output["warnings"]], ["selected_candidate_missing", "catalog_snapshot_absent"])
        bad = copy.deepcopy(value)
        bad["warnings"][0]["source_refs"] = ["/private/path"]
        bad["map_id"] = compute_map_id(bad)
        self.assertInvalid(validate_music_map, bad)
        # Every warning code must be constructible/validatable with its exact
        # sorted refs. A code whose stored expectation is unsorted becomes
        # silently un-emittable (regression: bar_math_withheld once could never
        # validate because its expected refs were stored unsorted).
        all_codes = {
            "selected_candidate_missing": ["interpretation:tempo.selected_candidate_id"],
            "regular_grid_anchor_missing": ["interpretation:tempo.grid_source"],
            "bar_math_withheld": ["map:meter", "map:tempo"],
            "legacy_evidence_loss": ["evidence:migration.loss_flags"],
            "catalog_snapshot_absent": ["catalog:catalog_snapshot_hash"],
        }
        for code, refs in all_codes.items():
            with self.subTest(code=code):
                self.assertEqual(refs, sorted(set(refs)), "expected refs must be sorted-unique")
                one = _map()
                one["warnings"] = [{"code": code, "source_refs": refs}]
                one["map_id"] = compute_map_id(one)
                out = validate_music_map(one)
                self.assertEqual(out["warnings"], [{"code": code, "source_refs": refs}])

    def test_v2_bar_math_withheld_warning_exactly_matches_resolver_projection(self) -> None:
        expected_warning = {"code": "bar_math_withheld", "source_refs": ["map:meter", "map:tempo"]}

        def fixed_body(*, beat_unit: str = "quarter", numerator: int = 4, denominator: int = 4) -> dict:
            body = default_interpretation_body()
            body["tempo"].update({"mode": "fixed", "bpm": 120, "beat_unit": beat_unit, "grid_source": "detected_beats"})
            body["meter"].update({"mode": "fixed", "numerator": numerator, "denominator": denominator})
            return body

        def assert_withheld(name: str, evidence: dict, body: dict, *, bars_expected: bool = False) -> None:
            with self.subTest(name=name):
                resolved = _resolver.resolve_music_map(evidence, body)
                self.assertEqual(
                    [row for row in resolved["warnings"] if row["code"] == "bar_math_withheld"],
                    [expected_warning],
                )
                if bars_expected:
                    self.assertTrue(resolved["bars"])
                    self.assertEqual(
                        [row["number"] for row in resolved["bars"]],
                        list(range(1, len(resolved["bars"]) + 1)),
                    )
                else:
                    self.assertEqual(resolved["bars"], [])
                self.assertEqual(validate_music_map(resolved), resolved)

                missing = copy.deepcopy(resolved)
                missing["warnings"] = [row for row in missing["warnings"] if row["code"] != "bar_math_withheld"]
                missing["map_id"] = compute_map_id(missing)
                self.assertInvalid(validate_music_map, missing)

        assert_withheld(
            "missing phase match",
            _evidence_with_timing_events([0, 1, 2], [0.5]),
            fixed_body(),
        )

        missing_beats = _evidence_with_timing_events([0, 1, 2], [0])
        missing_beats["families"]["beats"] = {"status": "unavailable", "events": []}
        missing_beats["evidence_id"] = compute_evidence_id(missing_beats)
        assert_withheld("missing effective beats", missing_beats, fixed_body())

        assert_withheld(
            "non-integral fixed pulse count",
            _evidence_with_timing_events([0, 1, 2], [0]),
            fixed_body(beat_unit="dotted_quarter", numerator=1, denominator=4),
        )

        mixed_invalid = _resolved_mixed_invalid_then_valid_map()
        self.assertEqual(
            [row for row in mixed_invalid["warnings"] if row["code"] == "bar_math_withheld"],
            [expected_warning],
        )
        self.assertTrue(mixed_invalid["bars"])
        self.assertEqual(validate_music_map(mixed_invalid), mixed_invalid)
        missing_mixed_warning = copy.deepcopy(mixed_invalid)
        missing_mixed_warning["warnings"] = [row for row in missing_mixed_warning["warnings"] if row["code"] != "bar_math_withheld"]
        missing_mixed_warning["map_id"] = compute_map_id(missing_mixed_warning)
        self.assertInvalid(validate_music_map, missing_mixed_warning)

        mixed_no_phase_body = fixed_body()
        mixed_no_phase_body["meter"].update({
            "mode": "mixed", "numerator": None, "denominator": None,
            "regions": [
                {"region_id": "anchor", "start_seconds": 0, "end_seconds": 1, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
                {"region_id": "no-phase", "start_seconds": 1.5, "end_seconds": 2.5, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
                {"region_id": "later", "start_seconds": 3, "end_seconds": 4, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
            ],
        })
        assert_withheld(
            "mixed missing region phase with later valid bars",
            _evidence_with_timing_events([0, 1, 2, 3, 4], [0]),
            mixed_no_phase_body,
            bars_expected=True,
        )

        valid = _resolved_fixed_map()
        self.assertEqual([row for row in valid["warnings"] if row["code"] == "bar_math_withheld"], [])
        injected = copy.deepcopy(valid)
        injected["warnings"].append(expected_warning)
        injected["map_id"] = compute_map_id(injected)
        self.assertInvalid(validate_music_map, injected)

        no_pulse_body = default_interpretation_body()
        no_pulse_body["tempo"].update({"mode": "no_pulse", "grid_source": "inherit"})
        no_pulse = _resolver.resolve_music_map(_evidence_with_timing_events([0, 1, 2], [0]), no_pulse_body)
        neutral = _resolver.resolve_music_map(_evidence_with_timing_events([0, 1, 2], [0]), default_interpretation_body())
        for name, resolved in (("no pulse", no_pulse), ("neutral meter", neutral)):
            with self.subTest(name=name):
                self.assertEqual([row for row in resolved["warnings"] if row["code"] == "bar_math_withheld"], [])
                self.assertEqual(resolved["bars"], [])
                self.assertEqual(validate_music_map(resolved), resolved)
                altered = copy.deepcopy(resolved)
                altered["warnings"].append(expected_warning)
                altered["map_id"] = compute_map_id(altered)
                self.assertInvalid(validate_music_map, altered)

    def test_contract_functions_do_not_mutate_inputs(self) -> None:
        evidence = _evidence()
        waveform = _waveform()
        map_value = _map()
        body = default_interpretation_body()
        snapshots = [copy.deepcopy(item) for item in (evidence, waveform, map_value, body)]
        validate_evidence(evidence)
        validate_waveform(waveform)
        validate_music_map(map_value)
        validate_interpretation_body(body)
        build_interpretation(track_sha256=_SHA, scope={"kind": "scratch"}, revision=1, updated_at="2026-08-28T00:00:00Z", value=body)
        self.assertEqual([evidence, waveform, map_value, body], snapshots)
        self.assertEqual(json.loads(canonical_json_bytes(evidence)), evidence)

    def test_evidence_aware_interpretation_validates_linkage_and_is_detached(self) -> None:
        evidence = _evidence()
        body = default_interpretation_body()
        evidence_before = copy.deepcopy(evidence)
        body_before = copy.deepcopy(body)

        normalized = _contracts.validate_interpretation_against_evidence(body, evidence, _SHA)

        self.assertEqual(normalized, body)
        self.assertEqual(evidence, evidence_before)
        self.assertEqual(body, body_before)
        normalized["tempo"]["mode"] = "variable"
        self.assertEqual(body, body_before)

    def test_evidence_aware_fixed_tempo_requires_explicit_grid_source(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120})

        self.assertInvalid(_contracts.validate_interpretation_against_evidence, body, _evidence(), _SHA)

    def test_evidence_aware_fixed_grid_requires_usable_beats_or_anchor(self) -> None:
        detected_body = default_interpretation_body()
        detected_body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "detected_beats"})
        self.assertInvalid(_contracts.validate_interpretation_against_evidence, detected_body, _evidence(), _SHA)

        regular_body = default_interpretation_body()
        regular_body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "regular_grid"})
        self.assertInvalid(_contracts.validate_interpretation_against_evidence, regular_body, _evidence(), _SHA)

        none_downbeat_body = default_interpretation_body()
        none_downbeat_body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "regular_grid"})
        none_downbeat_body["downbeat"]["mode"] = "none"
        none_downbeat_body["meter"]["mode"] = "none"
        none_downbeat_evidence = _evidence_with_timing_events([0.0, 0.5], [0.0])
        self.assertInvalid(
            _contracts.validate_interpretation_against_evidence,
            none_downbeat_body,
            none_downbeat_evidence,
            _SHA,
        )

        candidate = _candidate("tempo", {
            "bpm": 120.0,
            "relation": "detected",
            "source": "signal",
            "method": "test",
            "confidence": 0.8,
            "selected_for_grid": True,
        })
        candidate_evidence = _evidence()
        candidate_evidence["families"]["tempo"]["status"] = "available"
        candidate_evidence["families"]["tempo"]["candidates"] = [candidate]
        candidate_evidence["evidence_id"] = compute_evidence_id(candidate_evidence)
        inherited_regular = default_interpretation_body()
        inherited_regular["tempo"]["grid_source"] = "regular_grid"
        inherited_regular["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.25})
        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(inherited_regular, candidate_evidence, _SHA),
            inherited_regular,
        )

    def test_evidence_aware_regular_grid_accepts_selected_signal_candidate_when_family_unavailable(self) -> None:
        candidate = _candidate("tempo", {
            "bpm": 120.0,
            "relation": "detected",
            "source": "signal",
            "method": "test",
            "confidence": 0.8,
            "selected_for_grid": True,
        })
        evidence = _evidence()
        evidence["families"]["tempo"]["status"] = "unavailable"
        evidence["families"]["tempo"]["candidates"] = [candidate]
        evidence["evidence_id"] = compute_evidence_id(evidence)

        validated_evidence = validate_evidence(evidence)
        self.assertEqual(validated_evidence["families"]["tempo"]["status"], "unavailable")
        self.assertEqual(validated_evidence["families"]["tempo"]["candidates"][0]["bpm"], 120.0)

        body = default_interpretation_body()
        body["tempo"]["grid_source"] = "regular_grid"
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.25})

        resolved = _resolver.resolve_music_map(evidence, body)
        self.assertEqual(resolved["tempo"]["status"], "fixed")
        self.assertEqual(resolved["tempo"]["bpm"], 120.0)
        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(body, evidence, _SHA),
            body,
        )

    def test_evidence_aware_regular_grid_rejects_signal_fallback_after_exact_catalog_neutral_tempo(self) -> None:
        body = default_interpretation_body()
        body["tempo"]["grid_source"] = "regular_grid"
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0})
        body["meter"]["mode"] = "none"

        for status in ("ambiguous", "none"):
            with self.subTest(catalog_tempo_status=status):
                evidence = _evidence_with_exact_catalog_tempo(status)
                resolved = _resolver.resolve_music_map(evidence, body)
                expected_status = "unavailable" if status == "none" else status
                self.assertEqual(resolved["tempo"]["status"], expected_status)
                self.assertIsNone(resolved["tempo"]["bpm"])
                self.assertEqual(resolved["beats"], [])
                with self.assertRaises(MusicContractError):
                    _contracts.validate_interpretation_against_evidence(body, evidence, _SHA)

    def test_evidence_aware_regular_grid_rejects_out_of_range_catalog_fixed_tempo_without_signal_fallback(self) -> None:
        body = default_interpretation_body()
        body["tempo"]["grid_source"] = "regular_grid"
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0})
        body["meter"]["mode"] = "none"

        for bpm, expected_bound in ((401, "must be <= 400"), (19, "must be >= 20")):
            with self.subTest(catalog_tempo_bpm=bpm):
                evidence = _evidence_with_exact_catalog_tempo("fixed", bpm)
                with self.assertRaises(ResolverMusicContractError) as resolver_error:
                    _resolver.resolve_music_map(evidence, body)
                self.assertIn("$.families.catalog_facts.tempo.bpm", str(resolver_error.exception))
                self.assertIn(expected_bound, str(resolver_error.exception))
                with self.assertRaises(MusicContractError):
                    _contracts.validate_interpretation_against_evidence(body, evidence, _SHA)

    def test_evidence_aware_ambiguous_nonempty_timing_families_are_usable(self) -> None:
        detected_body = default_interpretation_body()
        detected_body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "detected_beats"})
        detected_body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.0})
        detected_evidence = _evidence_with_timing_events([0.0, 1.0], [0.0])
        detected_evidence["families"]["beats"]["status"] = "ambiguous"
        detected_evidence["evidence_id"] = compute_evidence_id(detected_evidence)

        resolved_detected = _resolver.resolve_music_map(detected_evidence, detected_body)
        self.assertEqual(resolved_detected["tempo"]["grid_source"], "detected_beats")
        self.assertEqual([row["time_seconds"] for row in resolved_detected["beats"]], [0.0, 1.0])
        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(detected_body, detected_evidence, _SHA),
            detected_body,
        )
        unavailable_detected = copy.deepcopy(detected_evidence)
        unavailable_detected["families"]["beats"] = {"status": "unavailable", "events": []}
        unavailable_detected["evidence_id"] = compute_evidence_id(unavailable_detected)
        with self.assertRaises(MusicContractError):
            _contracts.validate_interpretation_against_evidence(detected_body, unavailable_detected, _SHA)

        candidate = _candidate("tempo", {
            "bpm": 120.0,
            "relation": "detected",
            "source": "signal",
            "method": "test",
            "confidence": 0.8,
            "selected_for_grid": True,
        })
        inherited_evidence = _evidence()
        inherited_evidence["families"]["tempo"].update({"status": "available", "candidates": [candidate]})
        inherited_evidence["families"]["downbeats"] = {
            "status": "ambiguous",
            "events": [{"event_id": "downbeat.000001", "time_seconds": 0.0, "source": "signal", "method": "test", "confidence": None}],
            "family_confidence": None,
            "dependencies": [],
        }
        inherited_evidence["evidence_id"] = compute_evidence_id(inherited_evidence)
        inherited_body = default_interpretation_body()
        inherited_body["tempo"]["grid_source"] = "regular_grid"
        inherited_body["meter"]["mode"] = "none"

        resolved_inherited = _resolver.resolve_music_map(inherited_evidence, inherited_body)
        self.assertEqual(resolved_inherited["tempo"]["bpm"], 120.0)
        self.assertEqual(resolved_inherited["downbeats"][0]["time_seconds"], 0.0)
        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(inherited_body, inherited_evidence, _SHA),
            inherited_body,
        )
        unavailable_inherited = copy.deepcopy(inherited_evidence)
        unavailable_inherited["families"]["downbeats"] = {
            "status": "unavailable", "events": [], "family_confidence": None, "dependencies": [],
        }
        unavailable_inherited["evidence_id"] = compute_evidence_id(unavailable_inherited)
        with self.assertRaises(MusicContractError):
            _contracts.validate_interpretation_against_evidence(inherited_body, unavailable_inherited, _SHA)

    def test_evidence_and_waveform_accept_large_finite_decimal_duration(self) -> None:
        duration = 2**1024
        span = 2**1022
        waveform = _waveform()
        waveform.update({
            "duration_seconds": duration,
            "estimated_effective_bucket_rate_hz": 0,
            "estimated_bucket_span_seconds": span,
        })
        waveform["waveform_id"] = compute_waveform_id(waveform)

        evidence = _evidence()
        evidence["analyzer"]["decoded_audio"]["duration_seconds"] = duration
        evidence["waveform"].update({
            "waveform_id": waveform["waveform_id"],
            "estimated_effective_bucket_rate_hz": 0,
            "estimated_bucket_span_seconds": span,
        })
        evidence["evidence_id"] = compute_evidence_id(evidence)

        self.assertEqual(validate_waveform(waveform), waveform)
        normalized = validate_evidence(evidence)
        self.assertIs(type(normalized["analyzer"]["decoded_audio"]["duration_seconds"]), int)
        self.assertEqual(normalized["analyzer"]["decoded_audio"]["duration_seconds"], duration)
        self.assertEqual(normalized["waveform"]["estimated_effective_bucket_rate_hz"], 0)
        self.assertEqual(normalized["waveform"]["estimated_bucket_span_seconds"], span)

    def test_string_subclass_normalization_is_unhashable_and_adversarial_safe(self) -> None:
        class HostileUnhashableString(str):
            __hash__ = None

            def __str__(self):
                raise AssertionError("overridden __str__ must not be used")

            def encode(self, *args, **kwargs):
                raise AssertionError("overridden encode must not be used")

        body = default_interpretation_body()
        body["tempo"]["mode"] = HostileUnhashableString("inherit")
        before = copy.deepcopy(body)

        normalized = validate_interpretation_body(body)
        self.assertIs(type(normalized["tempo"]["mode"]), str)
        self.assertEqual(normalized["tempo"]["mode"], "inherit")
        self.assertIs(type(body["tempo"]["mode"]), HostileUnhashableString)
        self.assertEqual(body, before)

        linked = _contracts.validate_interpretation_against_evidence(body, _evidence(), _SHA)
        self.assertIs(type(linked["tempo"]["mode"]), str)
        self.assertEqual(linked["tempo"]["mode"], "inherit")
        self.assertEqual(body, before)

    def test_evidence_aware_rejects_track_mismatch(self) -> None:
        with self.assertRaises(MusicContractError) as caught:
            _contracts.validate_interpretation_against_evidence(default_interpretation_body(), _evidence(), "b" * 64)
        self.assertIn("does not match Evidence track_sha256", str(caught.exception))

    def test_evidence_aware_explicit_selected_candidate_outranks_ambiguous_catalog(self) -> None:
        evidence = _evidence_with_exact_catalog_tempo("ambiguous")
        selected_id = evidence["families"]["tempo"]["candidates"][0]["candidate_id"]
        body = default_interpretation_body()
        body["tempo"].update({"selected_candidate_id": selected_id, "grid_source": "regular_grid"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0})
        body["meter"]["mode"] = "none"

        resolved = _resolver.resolve_music_map(evidence, body)
        self.assertEqual(resolved["tempo"]["status"], "fixed")
        self.assertEqual(resolved["tempo"]["bpm"], 120.0)
        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(body, evidence, _SHA),
            body,
        )

    def test_evidence_aware_selected_candidate_missing_has_stable_error_type(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "variable", "selected_candidate_id": "tempo." + _SHA})

        with self.assertRaises(MusicContractError) as caught:
            _contracts.validate_interpretation_against_evidence(body, _evidence(), _SHA)
        self.assertIsInstance(caught.exception, _contracts.MusicCandidateMissingError)

    def test_evidence_aware_authored_ranges_use_decoded_duration_bound(self) -> None:
        body = default_interpretation_body()
        body["sections"] = [{
            "section_id": "section.too-long",
            "start_seconds": 3,
            "end_seconds": 4.000002,
            "label": "Tail",
            "status": "artist_draft",
        }]

        self.assertInvalid(_contracts.validate_interpretation_against_evidence, body, _evidence(), _SHA)

    def test_evidence_aware_detected_anchor_requires_exactly_one_beat_match(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "detected_beats"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.5})
        self.assertInvalid(
            _contracts.validate_interpretation_against_evidence,
            body,
            _evidence_with_timing_events([0.0, 1.0]),
            _SHA,
        )

        body["downbeat"]["anchor_seconds"] = 1.0
        self.assertInvalid(
            _contracts.validate_interpretation_against_evidence,
            body,
            _evidence_with_timing_events([0.0, 1.0, 1.0000005]),
            _SHA,
        )

    def test_evidence_aware_regular_mixed_boundaries_use_one_global_phase(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "regular_grid"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.25})
        body["meter"].update({
            "mode": "mixed",
            "regions": [
                {"region_id": "meter.first", "start_seconds": 0.25, "end_seconds": 1.0, "numerator": 3, "denominator": 4, "confirmed_by_artist": True},
                {"region_id": "meter.second", "start_seconds": 1.0, "end_seconds": 2.0, "numerator": 4, "denominator": 4, "confirmed_by_artist": True},
            ],
        })

        self.assertInvalid(_contracts.validate_interpretation_against_evidence, body, _evidence(), _SHA)

    def test_evidence_aware_regular_grid_rejects_tolerance_only_mixed_boundary(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "regular_grid"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0})
        body["meter"].update({
            "mode": "mixed",
            "regions": [{
                "region_id": "meter.first",
                "start_seconds": 0.000001,
                "end_seconds": 2,
                "numerator": 4,
                "denominator": 4,
                "confirmed_by_artist": True,
            }],
        })

        with self.assertRaises(MusicContractError) as caught:
            _contracts.validate_interpretation_against_evidence(body, _evidence(), _SHA)
        self.assertIn("must lie on the global regular grid", str(caught.exception))

    def test_evidence_aware_regular_grid_matches_resolver_published_large_time_boundary(self) -> None:
        evidence, body, waveform = _large_time_regular_grid_fixture()
        self.assertEqual(validate_waveform(waveform), waveform)
        validated_evidence = validate_evidence(evidence)
        self.assertEqual(validated_evidence["analyzer"]["decoded_audio"]["duration_seconds"], 8388610.0)
        self.assertEqual(validated_evidence["families"]["energy"]["samples"][-1]["time_seconds"], 8388610.0)

        # A complete public resolve would enumerate 8,380,221 regular beats for
        # this deliberately large duration. Keep the resolver's real projection
        # path, but bound enumeration to k=0 and k=1 for this cardinality-safe
        # public-number identity probe.
        original_range = getattr(_resolver, "range", None)
        original_cap = _resolver._MAX_REGULAR_GRID_EVENTS
        _resolver.range = lambda _first, _last: builtins.range(0, 2)
        _resolver._MAX_REGULAR_GRID_EVENTS = _resolver._regular_grid_cardinality(
            body["downbeat"]["anchor_seconds"],
            validated_evidence["analyzer"]["decoded_audio"]["duration_seconds"],
            body["tempo"]["bpm"],
        )
        try:
            resolver_beats = _resolver._regular_beats(
                body["downbeat"]["anchor_seconds"],
                validated_evidence["analyzer"]["decoded_audio"]["duration_seconds"],
                body["tempo"]["bpm"],
                body["tempo"]["beat_unit"],
                ["test:resolver"],
            )
        finally:
            if original_range is None:
                del _resolver.range
            else:
                _resolver.range = original_range
            _resolver._MAX_REGULAR_GRID_EVENTS = original_cap

        self.assertEqual([row["time_seconds"] for row in resolver_beats], [8388608.0, 8388609.001001])
        self.assertEqual(canonical_json_bytes(resolver_beats[1]["time_seconds"]), b"8388609.001001")

        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(body, evidence, _SHA),
            body,
        )


    def test_evidence_aware_regular_grid_accepts_large_exact_phase_and_mixed_boundary(self) -> None:
        duration = 2**200 + 1
        phase = 2**200
        evidence = _evidence()
        evidence["analyzer"]["decoded_audio"]["duration_seconds"] = duration
        evidence["waveform"].update({
            "estimated_effective_bucket_rate_hz": 0,
            "estimated_bucket_span_seconds": float(2**198),
        })
        evidence["evidence_id"] = compute_evidence_id(evidence)

        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "regular_grid"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": phase})
        body["meter"].update({
            "mode": "mixed",
            "regions": [{
                "region_id": "meter.large",
                "start_seconds": phase,
                "end_seconds": duration,
                "numerator": 4,
                "denominator": 4,
                "confirmed_by_artist": True,
            }],
        })

        normalized_evidence = validate_evidence(evidence)
        self.assertEqual(normalized_evidence["analyzer"]["decoded_audio"]["duration_seconds"], duration)
        self.assertEqual(
            _contracts.validate_interpretation_against_evidence(body, evidence, _SHA),
            body,
        )

    def test_evidence_aware_meter_grouping_requires_integral_pulse_count(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120, "beat_unit": "dotted_quarter", "grid_source": "detected_beats"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 0.0})
        body["meter"].update({"mode": "fixed", "numerator": 1, "denominator": 4})

        self.assertInvalid(
            _contracts.validate_interpretation_against_evidence,
            body,
            _evidence_with_timing_events([0.0, 0.5, 1.0]),
            _SHA,
        )

    def test_evidence_aware_no_pulse_does_not_require_bar_math(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "no_pulse", "grid_source": "inherit"})
        body["meter"].update({"mode": "fixed", "numerator": 1, "denominator": 4})

        normalized = _contracts.validate_interpretation_against_evidence(
            body,
            _evidence_with_timing_events([0.0, 0.5, 1.0]),
            _SHA,
        )
        self.assertEqual(normalized, body)

    def test_numeric_subclasses_are_validated_and_normalized_without_hostile_hooks(self) -> None:
        class HostileFloat(float):
            def __new__(cls, stored_value: float):
                return super().__new__(cls, stored_value)

            def __float__(self) -> float:
                raise AssertionError("numeric validation must not call __float__")

            def __lt__(self, other):
                raise AssertionError("numeric validation must not compare through the subclass")

            def __le__(self, other):
                raise AssertionError("numeric validation must not compare through the subclass")

            def __gt__(self, other):
                raise AssertionError("numeric validation must not compare through the subclass")

            def __ge__(self, other):
                raise AssertionError("numeric validation must not compare through the subclass")

            def __eq__(self, other):
                raise AssertionError("numeric validation must not compare through the subclass")

            def __reduce_ex__(self, protocol: int):
                return type(self), (float.__float__(self),)

        class HostileInt(int):
            def __int__(self) -> int:
                raise AssertionError("numeric validation must not call __int__")

            def __lt__(self, other):
                raise AssertionError("integer validation must not compare through the subclass")

            def __le__(self, other):
                raise AssertionError("integer validation must not compare through the subclass")

            def __gt__(self, other):
                raise AssertionError("integer validation must not compare through the subclass")

            def __ge__(self, other):
                raise AssertionError("integer validation must not compare through the subclass")

            def __eq__(self, other):
                raise AssertionError("integer validation must not compare through the subclass")

            def __reduce_ex__(self, protocol: int):
                return type(self), (int.__int__(self),)

        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": HostileFloat(120.0)})
        before = canonical_json_bytes(body)

        normalized = validate_interpretation_body(body)

        self.assertIs(type(normalized["tempo"]["bpm"]), float)
        self.assertEqual(canonical_json_bytes(normalized["tempo"]["bpm"]), b"120.0")
        self.assertEqual(canonical_json_bytes(body), before)

        built = build_interpretation(
            track_sha256=_SHA,
            scope={"kind": "scratch"},
            revision=HostileInt(1),
            updated_at="2026-08-28T00:00:00Z",
            value=default_interpretation_body(),
        )
        self.assertIs(type(built["revision"]), int)
        self.assertEqual(built["revision"], 1)

    def test_catalog_tempo_rejects_hash_valid_non_array_candidates(self) -> None:
        evidence = _evidence_with_exact_catalog_tempo("fixed", 120.0)
        catalog = evidence["families"]["catalog_facts"]
        catalog["tempo"]["candidates"] = "not-a-list"
        catalog_body = dict(catalog)
        catalog_body.pop("catalog_snapshot_hash")
        catalog["catalog_snapshot_hash"] = _sha(catalog_body)
        evidence["evidence_id"] = compute_evidence_id(evidence)

        self.assertInvalid(validate_evidence, evidence)

    def test_tiny_waveform_duration_returns_contract_error_not_decimal_exception(self) -> None:
        waveform = _waveform()
        waveform.update({
            "duration_seconds": 1e-320,
            "estimated_effective_bucket_rate_hz": 1.0,
            "estimated_bucket_span_seconds": 1.0,
        })
        waveform["waveform_id"] = compute_waveform_id(waveform)
        evidence = _evidence()
        evidence["analyzer"]["decoded_audio"]["duration_seconds"] = 1e-320
        evidence["waveform"]["estimated_effective_bucket_rate_hz"] = 1.0
        evidence["waveform"]["estimated_bucket_span_seconds"] = 1.0
        evidence["evidence_id"] = compute_evidence_id(evidence)

        for validator, value in ((validate_waveform, waveform), (validate_evidence, evidence)):
            with self.subTest(validator=validator.__name__):
                with self.assertRaises(MusicContractError) as caught:
                    validator(value)
                self.assertNotIn("InvalidOperation", str(caught.exception))

    def test_detected_anchor_accepts_inclusive_exact_time_tolerance(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "detected_beats"})
        body["downbeat"].update({"mode": "anchor", "anchor_seconds": 1.0})
        body["meter"].update({"mode": "fixed", "numerator": 4, "denominator": 4})
        evidence = _evidence_with_timing_events([1.000001], [1.000001])

        normalized = _contracts.validate_interpretation_against_evidence(body, evidence, _SHA)

        self.assertEqual(normalized["downbeat"]["anchor_seconds"], 1.0)

    def test_unavailable_timing_families_cannot_authorize_nonempty_events(self) -> None:
        detected_body = default_interpretation_body()
        detected_body["tempo"].update({"mode": "fixed", "bpm": 120, "grid_source": "detected_beats"})
        detected_body["downbeat"].update({"mode": "anchor", "anchor_seconds": 1.0})
        detected_body["meter"].update({"mode": "fixed", "numerator": 4, "denominator": 4})
        detected_evidence = _evidence_with_timing_events([1.0], [1.0])
        detected_evidence["families"]["beats"]["status"] = "unavailable"
        detected_evidence["evidence_id"] = compute_evidence_id(detected_evidence)
        self.assertEqual(len(validate_evidence(detected_evidence)["families"]["beats"]["events"]), 1)
        self.assertInvalid(
            _contracts.validate_interpretation_against_evidence,
            detected_body,
            detected_evidence,
            _SHA,
        )

        candidate = _candidate("tempo", {
            "bpm": 120.0,
            "relation": "detected",
            "source": "signal",
            "method": "test",
            "confidence": 0.8,
            "selected_for_grid": True,
        })
        inherited_evidence = _evidence()
        inherited_evidence["families"]["tempo"].update({"status": "available", "candidates": [candidate]})
        inherited_evidence["families"]["downbeats"] = {
            "status": "unavailable",
            "events": [{"event_id": "downbeat.000001", "time_seconds": 0.25, "source": "signal", "method": "test", "confidence": None}],
            "family_confidence": None,
            "dependencies": [],
        }
        inherited_evidence["evidence_id"] = compute_evidence_id(inherited_evidence)
        inherited_body = default_interpretation_body()
        inherited_body["tempo"]["grid_source"] = "regular_grid"
        inherited_body["meter"]["mode"] = "none"
        self.assertEqual(len(validate_evidence(inherited_evidence)["families"]["downbeats"]["events"]), 1)
        self.assertInvalid(
            _contracts.validate_interpretation_against_evidence,
            inherited_body,
            inherited_evidence,
            _SHA,
        )

    def test_no_pulse_skips_nonintegral_dotted_quarter_bar_math(self) -> None:
        body = default_interpretation_body()
        body["tempo"].update({"mode": "no_pulse", "beat_unit": "dotted_quarter", "grid_source": "inherit"})
        body["meter"].update({"mode": "fixed", "numerator": 4, "denominator": 4})

        normalized = _contracts.validate_interpretation_against_evidence(
            body,
            _evidence_with_timing_events([0.0, 0.5, 1.0]),
            _SHA,
        )

        self.assertEqual(normalized, body)

    def test_evidence_aware_body_rejects_provider_and_operational_fields(self) -> None:
        mutations = [
            ("provider_name", lambda value: value.update({"provider": "comfyui"})),
            ("catalog_search", lambda value: value["meter"].update({"catalog_search": "song"})),
            ("path", lambda value: value["downbeat"].update({"path": "C:/audio/song.wav"})),
            ("url", lambda value: value.update({"sections": [{"section_id": "section.url", "start_seconds": 0, "end_seconds": 1, "label": "A", "status": "artist_draft", "url": "https://example.invalid"}]})),
            ("stem", lambda value: value["tempo"].update({"stem": "vocals"})),
            ("generation_policy", lambda value: value.update({"generation_policy": {"model": "x"}})),
        ]
        for name, mutate in mutations:
            with self.subTest(name=name):
                candidate = default_interpretation_body()
                mutate(candidate)
                self.assertInvalid(_contracts.validate_interpretation_against_evidence, candidate, _evidence(), _SHA)
        normalized = _contracts.validate_interpretation_against_evidence(default_interpretation_body(), _evidence(), _SHA)
        self.assertEqual(set(normalized), {"tempo", "meter", "downbeat", "sections", "lyrics"})
        self.assertNotIn("provider", canonical_json_bytes(normalized).decode("utf-8"))
        self.assertNotIn("generation_policy", canonical_json_bytes(normalized).decode("utf-8"))

    def test_public_boundaries_normalize_hostile_scalars_without_hooks(self) -> None:
        class HostileSelectedCandidate(str):
            __hash__ = None

            def __str__(self):
                raise AssertionError("overridden __str__ must not be used")

            def encode(self, *args, **kwargs):
                raise AssertionError("overridden encode must not be used")

            def __eq__(self, other):
                raise AssertionError("selected candidate comparison must not use the subclass")

        candidate = _candidate("tempo", {
            "bpm": 120.0,
            "relation": "detected",
            "source": "signal",
            "method": "hostile_scalar",
            "confidence": 0.8,
            "selected_for_grid": True,
        })
        evidence = _evidence()
        evidence["families"]["tempo"].update({"status": "available", "candidates": [candidate]})
        evidence["evidence_id"] = compute_evidence_id(evidence)
        body = default_interpretation_body()
        body["tempo"].update({"mode": "variable", "selected_candidate_id": HostileSelectedCandidate(candidate["candidate_id"])})
        body_bytes = canonical_json_bytes(body)

        normalized_body = validate_interpretation_body(body)
        self.assertIs(type(normalized_body["tempo"]["selected_candidate_id"]), str)
        self.assertEqual(normalized_body["tempo"]["selected_candidate_id"], candidate["candidate_id"])
        linked = _contracts.validate_interpretation_against_evidence(body, evidence, _SHA)
        self.assertIs(type(linked["tempo"]["selected_candidate_id"]), str)
        self.assertEqual(linked["tempo"]["selected_candidate_id"], candidate["candidate_id"])
        self.assertEqual(canonical_json_bytes(body), body_bytes)

        class HostileDuration(float):
            def __new__(cls, stored_value: float):
                return super().__new__(cls, stored_value)

            def __float__(self):
                raise AssertionError("overridden __float__ must not be used")

            def __reduce_ex__(self, protocol: int):
                raise AssertionError("overridden __reduce_ex__ must not be used")

        waveform = _waveform()
        waveform["duration_seconds"] = HostileDuration(4.0)
        waveform_bytes = canonical_json_bytes(waveform)
        normalized_waveform = validate_waveform(waveform)
        self.assertIs(type(normalized_waveform["duration_seconds"]), float)
        self.assertEqual(normalized_waveform["duration_seconds"], 4.0)
        normalized_waveform["buckets"][0][0] = -0.1
        self.assertEqual(waveform["buckets"][0][0], -0.2)
        self.assertEqual(canonical_json_bytes(waveform), waveform_bytes)

    def test_catalog_null_match_requires_the_exact_neutral_projection(self) -> None:
        evidence = _evidence()
        catalog = evidence["families"]["catalog_facts"]
        catalog.update({
            "recording_id": "recording.populated",
            "title": "Populated",
            "tempo": {"status": "fixed", "bpm": 120.0, "candidates": []},
            "citations": [{"kind": "recording_metadata", "url": "https://example.invalid/catalog"}],
        })
        catalog_body = dict(catalog)
        catalog_body.pop("catalog_snapshot_hash")
        catalog["catalog_snapshot_hash"] = _sha(catalog_body)
        evidence["evidence_id"] = compute_evidence_id(evidence)

        self.assertInvalid(validate_evidence, evidence)

    def test_catalog_sha256_match_requires_all_exact_row_fields_but_allows_empty_citations(self) -> None:
        evidence = _evidence()
        catalog = evidence["families"]["catalog_facts"]
        catalog.update({
            "match": "sha256",
            "recording_id": "recording.complete",
            "title": "Complete",
            "tempo": {"status": "fixed", "bpm": 120.0, "candidates": []},
            "meter": {"status": "fixed", "value": 4},
            "citations": [],
        })
        catalog_body = dict(catalog)
        catalog_body.pop("catalog_snapshot_hash")
        catalog["catalog_snapshot_hash"] = _sha(catalog_body)
        evidence["evidence_id"] = compute_evidence_id(evidence)
        self.assertEqual(validate_evidence(evidence)["families"]["catalog_facts"]["citations"], [])

        for field in ("recording_id", "title", "tempo", "meter"):
            with self.subTest(field=field):
                invalid = copy.deepcopy(evidence)
                invalid["families"]["catalog_facts"][field] = None
                invalid_catalog = invalid["families"]["catalog_facts"]
                invalid_body = dict(invalid_catalog)
                invalid_body.pop("catalog_snapshot_hash")
                invalid_catalog["catalog_snapshot_hash"] = _sha(invalid_body)
                invalid["evidence_id"] = compute_evidence_id(invalid)
                self.assertInvalid(validate_evidence, invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
