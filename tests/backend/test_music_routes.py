from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name


_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE = _ROOT / "tests" / "fixtures" / "music-v6" / "minimal-signal.json"
_SHA = "a" * 64
_CATALOG_SHA = "76f4f2925e2c4cc9c22c829162d8738d3bb523c1a60e01d8c528bc50a77604e6"


class MusicRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.contracts = importlib.import_module(f"{cls.api._MUSIC_CORE_PACKAGE_NAME}.contracts")

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "hermes-home"
        self.home.mkdir()
        self.localappdata = self.root / "localappdata"
        self.active_home_patch = mock.patch.object(self.api, "_active_hermes_home", return_value=self.home)
        self.active_home_patch.start()
        self.addCleanup(self.active_home_patch.stop)

    def _app(self) -> FastAPI:
        app = FastAPI()
        app.include_router(self.api.router)
        return app

    async def _request(self, method: str, path: str, payload: object) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, json=payload)

    def _http(self, method: str, path: str, payload: object) -> httpx.Response:
        return asyncio.run(self._request(method, path, payload))

    def _cache_dir(self) -> Path:
        return self.localappdata / "hermes" / "film-suite" / "analysis"

    def _write_cache(self, track_sha256: str = _SHA, *, source_path: str = "C:/must-not-open.wav") -> dict:
        payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        payload["source_sha256"] = track_sha256
        payload["source_path"] = source_path
        cache_dir = self._cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{track_sha256}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return payload

    def _import(self, track_sha256: str = _SHA) -> httpx.Response:
        return self._http(
            "POST",
            "/music/evidence/import-v6",
            {"track_sha256": track_sha256},
        )

    def _body(self) -> dict:
        return self.contracts.default_interpretation_body()

    def _create_project(self, name: str = "Project") -> tuple[str, Path]:
        directory = self.root / name.lower()
        directory.mkdir()
        recent = self.api.studio_core.RecentProjectStore(hermes_home=self.home)
        result = recent.create_project(directory, name)
        return result["project"]["project_id"], directory

    def test_neutral_route_request_models_reject_unknown_fields_with_http_422(self) -> None:
        response = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": _SHA, "evidence_id": _SHA, "unexpected": True},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("ok", response.json())

    def test_music_project_reference_rejects_directory_with_http_422(self) -> None:
        response = self._http(
            "POST",
            "/music/interpretation/read",
            {
                "track_sha256": _SHA,
                "project_ref": {"project_id": "prj_" + "b" * 32, "directory": "C:/private"},
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("ok", response.json())

    def test_import_v6_reads_hash_only_cache_publishes_pair_and_never_analyzes(self) -> None:
        payload = self._write_cache(source_path=str(self.root / "source-never-opened.wav"))
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            with mock.patch.object(self.api, "_load_music_analysis", side_effect=AssertionError("analysis called")):
                response = self._import()
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            set(body),
            {"ok", "track_sha256", "evidence_id", "waveform_id", "evidence_schema", "waveform_schema", "published"},
        )
        self.assertTrue(body["ok"])
        self.assertEqual(body["track_sha256"], _SHA)
        self.assertEqual(body["evidence_schema"], "studio.music-evidence/1")
        self.assertEqual(body["waveform_schema"], "studio.music-waveform/1")
        self.assertEqual(body["published"], {"evidence": True, "waveform": True})
        self.assertNotIn('"source_path"', json.dumps(body))
        self.assertNotIn(str(self.root), json.dumps(body))
        read = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": _SHA, "evidence_id": body["evidence_id"]},
        )
        self.assertEqual(read.status_code, 200)
        self.assertEqual(read.json()["evidence"]["track_sha256"], payload["source_sha256"])
        # No path leak: the neutral evidence must not carry a source_path FIELD
        # or the private root. The migration loss flag "source_path_removed" is
        # the contract-mandated marker that the path WAS stripped, not a leak,
        # so match the field form '"source_path":' rather than the bare substring.
        read_text = json.dumps(read.json())
        self.assertNotIn('"source_path"', read_text)
        self.assertNotIn(str(self.root), read_text)

    def test_missing_cache_root_or_file_returns_missing_without_creating_or_touching(self) -> None:
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            response = self._import()
        self.assertEqual(
            response.json(),
            {"ok": False, "reason_code": "music_evidence_missing", "message": "Music evidence is unavailable. Song not analysed."},
        )
        self.assertFalse(self._cache_dir().exists())

        self._cache_dir().mkdir(parents=True)
        before_mtime = self._cache_dir().stat().st_mtime_ns
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            response = self._import()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reason_code"], "music_evidence_missing")
        self.assertEqual(self._cache_dir().stat().st_mtime_ns, before_mtime)
        self.assertEqual(list(self._cache_dir().iterdir()), [])

    def test_cache_source_hash_mismatch_is_invalid_music_evidence(self) -> None:
        payload = self._write_cache()
        payload["source_sha256"] = "b" * 64
        (self._cache_dir() / f"{_SHA}.json").write_text(json.dumps(payload), encoding="utf-8")
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            response = self._import()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"ok": False, "reason_code": "invalid_music_evidence", "message": "Music evidence is invalid."},
        )

    def test_malformed_owned_catalog_is_invalid_evidence_not_absent(self) -> None:
        self._write_cache()
        catalog = self.root / "malformed-catalog.json"
        catalog.write_text('{"schema":"future"}', encoding="utf-8")
        with mock.patch.object(self.api, "_music_owned_catalog_path", return_value=catalog, create=True):
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
                response = self._import()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reason_code"], "invalid_music_evidence")

    def test_exact_sha_owned_catalog_enriches_imported_evidence(self) -> None:
        self._write_cache(_CATALOG_SHA)
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            response = self._import(_CATALOG_SHA)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        read = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": _CATALOG_SHA, "evidence_id": response.json()["evidence_id"]},
        )
        self.assertEqual(read.status_code, 200)
        evidence = read.json()["evidence"]
        self.assertEqual(evidence["families"]["catalog_facts"]["match"], "sha256")
        self.assertEqual(evidence["families"]["catalog_facts"]["recording_id"], "von-dutch-ag-cook-remix")

    def test_a_local_known_recording_enriches_imported_evidence(self) -> None:
        # Release guard (BCK-250): a user's own mix is not shipped; the machine's local file of the same shape adds it.
        local_sha = "d" * 64
        self._write_cache(local_sha)
        shipped = json.loads((Path(self.api.__file__).with_name("known-recordings.v1.json")).read_text(encoding="utf-8"))
        row = dict(shipped["recordings"][_CATALOG_SHA], id="my-own-mix", title="My own mix")
        local = self.localappdata / "hermes" / "film-suite" / "known-recordings.local.json"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps({"schema": "flux3.known-recordings/1", "description": "this machine only",
                                     "recordings": {local_sha: row}}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            response = self._import(local_sha)
        self.assertTrue(response.json()["ok"], response.json())
        read = self._http("POST", "/music/evidence/read",
                          {"track_sha256": local_sha, "evidence_id": response.json()["evidence_id"]})
        facts = read.json()["evidence"]["families"]["catalog_facts"]
        self.assertEqual((facts["match"], facts["recording_id"]), ("sha256", "my-own-mix"))

    def test_evidence_read_uses_exact_identity_and_rejects_track_mismatch(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        valid = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]},
        )
        self.assertEqual(valid.status_code, 200)
        self.assertTrue(valid.json()["ok"])
        self.assertEqual(valid.json()["evidence"]["evidence_id"], imported["evidence_id"])
        mismatched = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": "b" * 64, "evidence_id": imported["evidence_id"]},
        )
        self.assertEqual(mismatched.status_code, 200)
        self.assertEqual(mismatched.json()["reason_code"], "invalid_music_evidence")
        missing = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": _SHA, "evidence_id": "c" * 64},
        )
        self.assertEqual(missing.status_code, 200)
        self.assertEqual(missing.json()["reason_code"], "music_evidence_missing")

    def test_valid_evidence_with_missing_or_invalid_store_layout_is_unavailable(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        payload = {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]}
        music_root = self.home / "film-suite" / "music"
        waveform_dir = music_root / "waveform"
        waveform_file = waveform_dir / f"{imported['waveform_id']}.json"
        waveform_file.unlink()
        waveform_dir.rmdir()

        missing_layout = self._http("POST", "/music/evidence/read", payload)
        self.assertEqual(missing_layout.status_code, 200)
        self.assertEqual(
            missing_layout.json(),
            {"ok": False, "reason_code": "music_state_unavailable", "message": "Music state is unavailable."},
        )

        waveform_dir.write_bytes(b"not-a-directory")
        invalid_layout = self._http("POST", "/music/evidence/read", payload)
        self.assertEqual(invalid_layout.status_code, 200)
        self.assertEqual(
            invalid_layout.json(),
            {"ok": False, "reason_code": "music_state_unavailable", "message": "Music state is unavailable."},
        )

    def test_public_evidence_routes_distinguish_absent_root_from_existing_invalid_root(self) -> None:
        missing_cases = (
            ("/music/waveform", {"track_sha256": _SHA, "evidence_id": _SHA}),
            ("/music/map/resolve", {"track_sha256": _SHA, "evidence_id": _SHA}),
            ("/music/map/preview", {"track_sha256": _SHA, "evidence_id": _SHA, "value": self._body()}),
        )
        missing = {
            "ok": False,
            "reason_code": "music_evidence_missing",
            "message": "Music evidence is unavailable. Song not analysed.",
        }
        for path, payload in missing_cases:
            with self.subTest(root="absent", path=path):
                response = self._http("POST", path, payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), missing)

        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        root = self.home / "film-suite" / "music"
        backup = root.with_name("music-backup")
        root.rename(backup)
        root.write_bytes(b"not-a-private-directory")
        unavailable = {
            "ok": False,
            "reason_code": "music_state_unavailable",
            "message": "Music state is unavailable.",
        }
        try:
            invalid_cases = (
                ("/music/waveform", {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]}),
                ("/music/map/resolve", {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]}),
                ("/music/map/preview", {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()}),
            )
            for path, payload in invalid_cases:
                with self.subTest(root="existing-file", path=path):
                    response = self._http("POST", path, payload)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), unavailable)
        finally:
            root.unlink()
            backup.rename(root)

    def test_waveform_is_selected_from_evidence_and_caller_cannot_supply_an_id(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        response = self._http(
            "POST",
            "/music/waveform",
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        waveform = response.json()["waveform"]
        self.assertEqual(waveform["waveform_id"], imported["waveform_id"])
        self.assertEqual(waveform["track_sha256"], _SHA)
        self.assertNotIn('"source_path"', json.dumps(response.json()))
        selected = self._http(
            "POST",
            "/music/waveform",
            {
                "track_sha256": _SHA,
                "evidence_id": imported["evidence_id"],
                "waveform_id": "d" * 64,
            },
        )
        self.assertEqual(selected.status_code, 422)

    def test_missing_interpretation_read_is_no_write_and_returns_exact_empty_success(self) -> None:
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            response = self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"ok": True, "exists": False, "revision": 0, "interpretation": None})
        music_root = self.home / "film-suite" / "music"
        self.assertFalse(music_root.exists())

    def test_omitted_evidence_id_preserves_phase2_write_path(self) -> None:
        self.assertIn("evidence_id", self.api.MusicInterpretationWriteRequest.model_fields)
        with (
            mock.patch.object(self.api._music_core_module("evidence_store").EvidenceStore, "read_evidence", side_effect=AssertionError("evidence read")),
            mock.patch.object(self.api._music_core_module("contracts"), "validate_interpretation_against_evidence", side_effect=AssertionError("evidence validation")),
        ):
            response = self._http(
                "PUT",
                "/music/interpretation",
                {"track_sha256": _SHA, "expected_revision": 0, "value": self._body()},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["ok"], True)
        self.assertEqual(response.json()["revision"], 1)
        self.assertEqual(response.json()["interpretation"]["scope"], {"kind": "scratch"})

    def test_explicit_null_evidence_id_is_http_422(self) -> None:
        response = self._http(
            "PUT",
            "/music/interpretation",
            {
                "track_sha256": _SHA,
                "evidence_id": None,
                "expected_revision": 0,
                "value": self._body(),
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json(),
            {
                "ok": False,
                "reason_code": "invalid_music_request",
                "message": "Music request is invalid.",
            },
        )

    def test_write_validation_is_finite_neutral_and_path_free(self) -> None:
        leaked_path = "C:/Users/artist/private/project"
        raw_prose = "raw backend prose"
        response = self._http(
            "PUT",
            "/music/interpretation",
            {
                "track_sha256": _SHA,
                "project_ref": {
                    "project_id": "prj_" + "b" * 32,
                    "directory": leaked_path,
                    "backend_detail": raw_prose,
                },
                "expected_revision": 0,
                "value": self._body(),
                "backend_detail": raw_prose,
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json(),
            {
                "ok": False,
                "reason_code": "invalid_music_request",
                "message": "Music request is invalid.",
            },
        )
        self.assertNotIn("input", response.text)
        self.assertNotIn("path", response.text)
        self.assertNotIn(leaked_path, response.text)
        self.assertNotIn(raw_prose, response.text)

    def test_evidence_aware_write_reads_exact_evidence_and_validates_relations(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence = self.api._music_store_context()[1].read_evidence(imported["evidence_id"])
        evidence_store_module = self.api._music_core_module("evidence_store")
        contracts = self.api._music_core_module("contracts")
        self.api._music_core_module("resolver")
        body = self._body()
        with (
            mock.patch.object(
                evidence_store_module.EvidenceStore,
                "read_evidence",
                autospec=True,
                return_value=evidence,
            ) as read_evidence,
            mock.patch.object(
                contracts,
                "validate_interpretation_against_evidence",
                wraps=contracts.validate_interpretation_against_evidence,
            ) as validate,
        ):
            response = self._http(
                "PUT",
                "/music/interpretation",
                {
                    "track_sha256": _SHA,
                    "evidence_id": imported["evidence_id"],
                    "expected_revision": 0,
                    "value": body,
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        read_evidence.assert_called_once_with(mock.ANY, imported["evidence_id"])
        validate.assert_called_once_with(body, evidence, _SHA)

    def test_evidence_write_passes_one_canonical_body_to_preview_and_cas(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence_store_module = self.api._music_core_module("evidence_store")
        scratch_store_module = self.api._music_core_module("scratch_store")
        resolver = self.api._music_core_module("resolver")
        evidence = self.api._music_store_context()[1].read_evidence(imported["evidence_id"])
        body = self._body()
        cas_values: list[dict] = []
        original_write = scratch_store_module.ScratchStore.write

        def capture_write(store, track_sha256, expected_revision, value):
            cas_values.append(value)
            return original_write(store, track_sha256, expected_revision, value)

        with (
            mock.patch.object(evidence_store_module.EvidenceStore, "read_evidence", autospec=True, return_value=evidence),
            mock.patch.object(resolver, "preview_music_map", return_value={"schema": "studio.music-map-preview/1"}) as preview,
            mock.patch.object(scratch_store_module.ScratchStore, "write", autospec=True, side_effect=capture_write) as cas,
        ):
            response = self._http(
                "PUT",
                "/music/interpretation",
                {
                    "track_sha256": _SHA,
                    "evidence_id": imported["evidence_id"],
                    "expected_revision": 0,
                    "value": body,
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        preview.assert_called_once()
        cas.assert_called_once()
        preview_body = preview.call_args.args[1]
        self.assertEqual(len(cas_values), 1)
        self.assertEqual(
            self.api._music_core_module("contracts").canonical_json_bytes(preview_body),
            self.api._music_core_module("contracts").canonical_json_bytes(cas_values[0]),
        )

    def test_invalid_evidence_relation_performs_no_scratch_or_project_write(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        project_id, _directory = self._create_project("Relation")
        invalid = self._body()
        invalid["tempo"] = {
            "mode": "fixed",
            "selected_candidate_id": None,
            "bpm": 120,
            "beat_unit": "quarter",
            "grid_source": "regular_grid",
            "confirmed_by_artist": False,
        }
        invalid["meter"] = {
            "mode": "mixed",
            "numerator": None,
            "denominator": None,
            "regions": [
                {
                    "region_id": "region.invalid",
                    "start_seconds": 0.1,
                    "end_seconds": 1.1,
                    "numerator": 4,
                    "denominator": 4,
                    "confirmed_by_artist": True,
                }
            ],
            "confirmed_by_artist": True,
        }
        invalid["downbeat"] = {"mode": "anchor", "anchor_seconds": 0.0, "confirmed_by_artist": True}
        payloads = (
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "expected_revision": 0, "value": invalid},
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "project_ref": {"project_id": project_id}, "expected_revision": 0, "value": invalid},
        )
        scratch_store_module = self.api._music_core_module("scratch_store")
        with (
            mock.patch.object(scratch_store_module.ScratchStore, "__init__", side_effect=AssertionError("scratch constructed")),
            mock.patch.object(scratch_store_module.ScratchStore, "write", autospec=True) as scratch_write,
            mock.patch.object(self.api.studio_core.ProjectStore, "write_music_interpretation", autospec=True) as project_write,
        ):
            for payload in payloads:
                response = self._http("PUT", "/music/interpretation", payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["reason_code"], "invalid_music_interpretation")
        scratch_write.assert_not_called()
        project_write.assert_not_called()

    def test_valid_evidence_writes_use_one_cas_per_domain_and_preserve_complete_body(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence = self.api._music_store_context()[1].read_evidence(imported["evidence_id"])
        duration = evidence["analyzer"]["decoded_audio"]["duration_seconds"]
        anchor = evidence["families"]["beats"]["events"][0]["time_seconds"]
        self.assertLess(anchor + 1.0, duration)
        loaded = self._body()
        loaded["tempo"] = {
            "mode": "fixed",
            "selected_candidate_id": None,
            "bpm": 120,
            "beat_unit": "quarter",
            "grid_source": "regular_grid",
            "confirmed_by_artist": False,
        }
        loaded["meter"] = {
            "mode": "mixed",
            "numerator": None,
            "denominator": None,
            "regions": [
                {
                    "region_id": "region.loaded",
                    "start_seconds": anchor,
                    "end_seconds": anchor + 1.0,
                    "numerator": 4,
                    "denominator": 4,
                    "confirmed_by_artist": True,
                }
            ],
            "confirmed_by_artist": True,
        }
        loaded["downbeat"] = {"mode": "anchor", "anchor_seconds": anchor, "confirmed_by_artist": True}
        loaded["sections"] = [{
            "section_id": "section.loaded",
            "start_seconds": anchor,
            "end_seconds": anchor + 1.0,
            "label": "verse",
            "status": "artist_confirmed",
        }]
        lyrics_text = "loaded lyrics"
        loaded["lyrics"] = {
            "original_text": lyrics_text,
            "language": "en",
            "source": "artist",
            "text_sha256": hashlib.sha256(lyrics_text.encode("utf-8")).hexdigest(),
            "lines": [],
            "words": [],
        }
        edited = json.loads(json.dumps(loaded))
        edited["tempo"]["confirmed_by_artist"] = True
        project_id, _directory = self._create_project("Complete")
        payloads = (
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "expected_revision": 0, "value": edited},
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "project_ref": {"project_id": project_id}, "expected_revision": 0, "value": edited},
        )
        scratch_module = self.api._music_core_module("scratch_store")
        scratch_values: list[dict] = []
        project_values: list[dict] = []
        original_scratch_write = scratch_module.ScratchStore.write
        original_project_write = self.api.studio_core.ProjectStore.write_music_interpretation

        def capture_scratch(store, track_sha256, expected_revision, value):
            scratch_values.append(value)
            return original_scratch_write(store, track_sha256, expected_revision, value)

        def capture_project(store, directory, **kwargs):
            project_values.append(kwargs["value"])
            return original_project_write(store, directory, **kwargs)

        with (
            mock.patch.object(scratch_module.ScratchStore, "write", autospec=True, side_effect=capture_scratch) as scratch_cas,
            mock.patch.object(self.api.studio_core.ProjectStore, "write_music_interpretation", autospec=True, side_effect=capture_project) as project_cas,
        ):
            scratch_response = self._http("PUT", "/music/interpretation", payloads[0])
            project_response = self._http("PUT", "/music/interpretation", payloads[1])
        canonical_json_bytes = self.api._music_core_module("contracts").canonical_json_bytes
        for response in (scratch_response, project_response):
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["ok"])
            self.assertEqual(response.json()["revision"], 1)
            interpretation = response.json()["interpretation"]
            self.assertEqual(canonical_json_bytes(interpretation["sections"]), canonical_json_bytes(edited["sections"]))
            self.assertEqual(canonical_json_bytes(interpretation["lyrics"]), canonical_json_bytes(edited["lyrics"]))
            self.assertEqual(canonical_json_bytes(interpretation["meter"]["regions"]), canonical_json_bytes(edited["meter"]["regions"]))
        scratch_cas.assert_called_once()
        project_cas.assert_called_once()
        self.assertEqual([canonical_json_bytes(value) for value in scratch_values], [canonical_json_bytes(edited)])
        self.assertEqual([canonical_json_bytes(value) for value in project_values], [canonical_json_bytes(edited)])
        scratch_read = self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA})
        project_read = self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA, "project_ref": {"project_id": project_id}})
        self.assertEqual(scratch_read.json()["revision"], 1)
        self.assertEqual(project_read.json()["revision"], 1)
        self.assertEqual(scratch_read.json()["interpretation"]["sections"], edited["sections"])
        self.assertEqual(project_read.json()["interpretation"]["lyrics"], edited["lyrics"])
        self.assertEqual(project_read.json()["interpretation"]["meter"]["regions"], edited["meter"]["regions"])

    def test_evidence_aware_cas_conflicts_are_finite_and_single_winner_in_both_domains(self) -> None:
        self._write_cache(_SHA)
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import(_SHA).json()
        project_id, _directory = self._create_project("Cas")
        project_ref = {"project_id": project_id}
        base = self._body()
        stale = self._body()
        stale["tempo"]["confirmed_by_artist"] = True
        for ref in (None, project_ref):
            payload = {
                "track_sha256": _SHA,
                "evidence_id": imported["evidence_id"],
                "expected_revision": 0,
                "value": base,
            }
            if ref is not None:
                payload["project_ref"] = ref
            first = self._http("PUT", "/music/interpretation", payload)
            self.assertTrue(first.json()["ok"])
            stale_payload = {
                **payload,
                "value": stale,
                "expected_revision": 0,
            }
            conflict = self._http("PUT", "/music/interpretation", stale_payload)
            self.assertEqual(conflict.status_code, 200)
            self.assertEqual(
                conflict.json(),
                {"ok": False, "reason_code": "music_conflict", "message": "Music interpretation changed elsewhere."},
            )
            read_payload = {"track_sha256": _SHA}
            if ref is not None:
                read_payload["project_ref"] = ref
            read = self._http("POST", "/music/interpretation/read", read_payload)
            self.assertEqual(read.json()["revision"], 1)
            self.assertEqual(read.json()["interpretation"], first.json()["interpretation"])

        second_sha = "b" * 64
        self._write_cache(second_sha)
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported_second = self._import(second_sha).json()

        async def run_pair(project: bool) -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=self._app())
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                payload = {
                    "track_sha256": second_sha,
                    "evidence_id": imported_second["evidence_id"],
                    "expected_revision": 0,
                    "value": self._body(),
                }
                if project:
                    payload["project_ref"] = project_ref
                return list(
                    await asyncio.gather(
                        client.put("/music/interpretation", json=payload),
                        client.put("/music/interpretation", json=payload),
                    )
                )

        for project in (False, True):
            results = asyncio.run(run_pair(project))
            self.assertEqual([response.status_code for response in results], [200, 200])
            bodies = [response.json() for response in results]
            self.assertEqual(sum(body.get("ok") is True for body in bodies), 1)
            self.assertEqual(sum(body.get("reason_code") == "music_conflict" for body in bodies), 1)

    def test_post_save_resolve_reuses_exact_success_snapshot_not_newest_evidence(self) -> None:
        self._write_cache(_SHA)
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            first_import = self._import(_SHA).json()
        project_id, _directory = self._create_project("Snapshot")
        project_ref = {"project_id": project_id}
        saved_payload = {
            "track_sha256": _SHA,
            "evidence_id": first_import["evidence_id"],
            "project_ref": project_ref,
            "expected_revision": 0,
            "value": self._body(),
        }
        saved = self._http("PUT", "/music/interpretation", saved_payload)
        self.assertTrue(saved.json()["ok"])
        saved_snapshot = {
            "track_sha256": saved_payload["track_sha256"],
            "evidence_id": saved_payload["evidence_id"],
            "project_ref": saved_payload["project_ref"],
        }

        other_sha = "c" * 64
        self._write_cache(other_sha)
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            newest_import = self._import(other_sha).json()
        self.assertNotEqual(newest_import["evidence_id"], saved_snapshot["evidence_id"])
        evidence = self.api._music_store_context()[1].read_evidence(saved_snapshot["evidence_id"])
        evidence_store_module = self.api._music_core_module("evidence_store")
        with mock.patch.object(
            evidence_store_module.EvidenceStore,
            "read_evidence",
            autospec=True,
            return_value=evidence,
        ) as read_evidence:
            resolved = self._http("POST", "/music/map/resolve", saved_snapshot)
        self.assertEqual(resolved.status_code, 200)
        self.assertTrue(resolved.json()["ok"])
        read_evidence.assert_called_once_with(mock.ANY, saved_snapshot["evidence_id"])
        self.assertNotEqual(read_evidence.call_args.args[1], newest_import["evidence_id"])

    def test_evidence_aware_write_maps_missing_candidate_to_exact_neutral_error(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        body = self._body()
        body["tempo"]["selected_candidate_id"] = "tempo.missing"
        response = self._http(
            "PUT",
            "/music/interpretation",
            {
                "track_sha256": _SHA,
                "evidence_id": imported["evidence_id"],
                "expected_revision": 0,
                "value": body,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "ok": False,
                "reason_code": "music_candidate_missing",
                "message": "Selected music candidate is unavailable in the current evidence.",
            },
        )

    def test_evidence_aware_missing_evidence_is_neutral_missing(self) -> None:
        response = self._http(
            "PUT",
            "/music/interpretation",
            {
                "track_sha256": _SHA,
                "evidence_id": _SHA,
                "expected_revision": 0,
                "value": self._body(),
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "ok": False,
                "reason_code": "music_evidence_missing",
                "message": "Music evidence is unavailable. Song not analysed.",
            },
        )

    def test_scratch_interpretation_read_write_is_full_replacement_and_backend_owned(self) -> None:
        body = self._body()
        write = self._http(
            "PUT",
            "/music/interpretation",
            {"track_sha256": _SHA, "expected_revision": 0, "value": body},
        )
        self.assertEqual(write.status_code, 200)
        result = write.json()
        self.assertEqual(result["ok"], True)
        self.assertEqual(result["exists"], True)
        self.assertEqual(result["revision"], 1)
        self.assertEqual(result["interpretation"]["scope"], {"kind": "scratch"})
        self.assertEqual(result["interpretation"]["track_sha256"], _SHA)
        self.assertNotIn('"source_path"', json.dumps(result))
        updated = self._body()
        updated["tempo"]["confirmed_by_artist"] = True
        second = self._http(
            "PUT",
            "/music/interpretation",
            {"track_sha256": _SHA, "expected_revision": 1, "value": updated},
        )
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["interpretation"]["tempo"]["confirmed_by_artist"])
        read = self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA})
        self.assertEqual(read.json(), {"ok": True, "exists": True, "revision": 2, "interpretation": second.json()["interpretation"]})

        caller_envelope = self._body()
        caller_envelope["schema"] = "studio.music-interpretation/1"
        rejected = self._http(
            "PUT",
            "/music/interpretation",
            {"track_sha256": "b" * 64, "expected_revision": 0, "value": caller_envelope},
        )
        self.assertEqual(rejected.status_code, 200)
        # HER-TXT-2 (w28 6bfd4823): the refusal names the caller's unknown key ('schema') and the body keys.
        self.assertEqual(rejected.json(), {"ok": False, "reason_code": "invalid_music_interpretation", "message": "Music interpretation is invalid (unknown: schema); value is the body only: tempo, meter, downbeat, sections, lyrics."})

    def test_project_id_only_interpretation_read_write_and_stale_cas_are_scope_isolated(self) -> None:
        project_id, directory = self._create_project("First")
        ref = {"project_id": project_id}
        value = self._body()
        value["meter"]["confirmed_by_artist"] = True
        write = self._http(
            "PUT",
            "/music/interpretation",
            {"track_sha256": _SHA, "project_ref": ref, "expected_revision": 0, "value": value},
        )
        self.assertEqual(write.status_code, 200)
        interpretation = write.json()["interpretation"]
        self.assertEqual(interpretation["scope"], {"kind": "project", "project_id": project_id})
        self.assertNotIn(str(directory), json.dumps(write.json()))
        read = self._http(
            "POST",
            "/music/interpretation/read",
            {"track_sha256": _SHA, "project_ref": ref},
        )
        self.assertEqual(read.status_code, 200)
        self.assertEqual(read.json()["interpretation"], interpretation)
        stale_value = self._body()
        stale = self._http(
            "PUT",
            "/music/interpretation",
            {"track_sha256": _SHA, "project_ref": ref, "expected_revision": 0, "value": stale_value},
        )
        self.assertEqual(stale.status_code, 200)
        self.assertEqual(stale.json(), {"ok": False, "reason_code": "music_conflict", "message": "Music interpretation changed elsewhere."})
        self.assertEqual(self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA, "project_ref": ref}).json()["revision"], 1)

    def test_invalid_hashes_and_non_strict_types_are_http_422(self) -> None:
        expected = {
            "ok": False,
            "reason_code": "invalid_music_request",
            "message": "Music request is invalid.",
        }
        cases = [
            {"track_sha256": "A" * 64},
            {"track_sha256": 1},
            {"track_sha256": "a" * 63},
            {"track_sha256": _SHA, "expected_revision": True, "value": self._body()},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                path = "/music/interpretation" if "expected_revision" in payload else "/music/interpretation/read"
                response = self._http("PUT" if "expected_revision" in payload else "POST", path, payload)
                self.assertEqual(response.status_code, 422)
                if path == "/music/interpretation":
                    self.assertEqual(response.json(), expected)
                else:
                    self.assertNotIn("ok", response.json())

    def test_map_resolve_is_deterministic_and_reads_evidence_without_persisting(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        payload = {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]}
        first = self._http("POST", "/music/map/resolve", payload)
        second = self._http("POST", "/music/map/resolve", payload)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(first.json()["ok"])
        self.assertEqual(first.json(), second.json())
        self.assertEqual(first.json()["map"]["schema"], "studio.music-map/1")
        self.assertNotIn('"source_path"', json.dumps(first.json()))

    def test_preview_request_requires_exact_non_null_fields(self) -> None:
        value = self._body()
        expected = {
            "ok": False,
            "reason_code": "invalid_music_request",
            "message": "Music request is invalid.",
        }
        cases = [
            {"track_sha256": _SHA, "evidence_id": _SHA, "value": value, "unexpected": True},
            {"track_sha256": _SHA, "evidence_id": _SHA},
            {"track_sha256": _SHA, "evidence_id": None, "value": value},
            {"track_sha256": _SHA, "evidence_id": _SHA, "value": None},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                response = self._http("POST", "/music/map/preview", payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json(), expected)

    def test_preview_http_422_is_finite_neutral_and_does_not_change_other_routes(self) -> None:
        leaked_path = str(self.root / "private" / "backend-secret.json")
        expected = {
            "ok": False,
            "reason_code": "invalid_music_request",
            "message": "Music request is invalid.",
        }
        cases = [
            {"track_sha256": _SHA, "evidence_id": _SHA, "value": self._body(), "unexpected": leaked_path},
            {"track_sha256": _SHA, "evidence_id": None, "value": self._body(), "backend_detail": "raw backend prose"},
            {"track_sha256": _SHA, "evidence_id": _SHA, "value": None, "backend_detail": leaked_path},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                response = self._http("POST", "/music/map/preview", payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json(), expected)
                self.assertNotIn(leaked_path, response.text)
                self.assertNotIn("raw backend prose", response.text)
                self.assertNotIn("detail", response.json())

        unrelated = self._http(
            "POST",
            "/music/evidence/read",
            {"track_sha256": _SHA, "evidence_id": _SHA, "unexpected": leaked_path},
        )
        self.assertEqual(unrelated.status_code, 422)
        self.assertIn("detail", unrelated.json())

    def test_preview_reads_exact_evidence_id_and_rejects_track_mismatch(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence_store_module = self.api._music_core_module("evidence_store")
        evidence = self.api._music_store_context()[1].read_evidence(imported["evidence_id"])
        with mock.patch.object(
            evidence_store_module.EvidenceStore,
            "read_evidence",
            autospec=True,
            return_value=evidence,
        ) as read_evidence:
            response = self._http(
                "POST",
                "/music/map/preview",
                {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()},
            )
        self.assertEqual(response.status_code, 200)
        read_evidence.assert_called_once()
        self.assertEqual(read_evidence.call_args.args[1], imported["evidence_id"])

        mismatched = self._http(
            "POST",
            "/music/map/preview",
            {"track_sha256": "b" * 64, "evidence_id": imported["evidence_id"], "value": self._body()},
        )
        self.assertEqual(mismatched.status_code, 200)
        self.assertEqual(mismatched.json()["reason_code"], "invalid_music_evidence")

    def test_preview_calls_shared_relational_validator_and_pure_preview_helper(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence = self.api._music_store_context()[1].read_evidence(imported["evidence_id"])
        contracts = self.api._music_core_module("contracts")
        resolver = self.api._music_core_module("resolver")
        body = self._body()
        with (
            mock.patch.object(
                contracts,
                "validate_interpretation_against_evidence",
                wraps=contracts.validate_interpretation_against_evidence,
            ) as validate,
            mock.patch.object(
                resolver,
                "preview_music_map",
                return_value={"schema": "studio.music-map-preview/1"},
            ) as preview,
        ):
            response = self._http(
                "POST",
                "/music/map/preview",
                {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": body},
            )
        self.assertEqual(response.status_code, 200)
        validate.assert_called_once_with(body, evidence, _SHA)
        preview.assert_called_once_with(evidence, body)

    def test_preview_success_has_exact_finite_bounded_envelope(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        response = self._http(
            "POST",
            "/music/map/preview",
            {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {"ok", "preview"})
        self.assertTrue(body["ok"])
        preview = body["preview"]
        self.assertEqual(
            set(preview),
            {
                "schema", "track_sha256", "evidence_id", "draft_fingerprint", "resolver",
                "duration_seconds", "tempo", "beats", "meter", "downbeats", "bars", "warnings",
            },
        )
        self.assertEqual(preview["schema"], "studio.music-map-preview/1")
        self.assertEqual(preview["track_sha256"], _SHA)
        self.assertEqual(preview["evidence_id"], imported["evidence_id"])
        self.assertEqual(preview["resolver"], {"id": "studio.music-map-resolver", "version": "2"})
        encoded = json.dumps(preview, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertLessEqual(len(encoded), 64 * 1024 * 1024)
        self.assertNotIn('"source_path"', encoded.decode("utf-8"))

    def test_preview_maps_candidate_invalid_evidence_and_response_cap_to_exact_neutral_errors(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        payload = {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()}
        candidate_body = self._body()
        candidate_body["tempo"]["selected_candidate_id"] = "tempo.missing"
        candidate = self._http(
            "POST",
            "/music/map/preview",
            {**payload, "value": candidate_body},
        )
        self.assertEqual(
            candidate.json(),
            {
                "ok": False,
                "reason_code": "music_candidate_missing",
                "message": "Selected music candidate is unavailable in the current evidence.",
            },
        )

        invalid_body = self._body()
        del invalid_body["tempo"]
        invalid_interpretation = self._http(
            "POST",
            "/music/map/preview",
            {**payload, "value": invalid_body},
        )
        self.assertEqual(
            invalid_interpretation.json(),
            {"ok": False, "reason_code": "invalid_music_interpretation", "message": "Music interpretation is invalid."},
        )

        evidence_path = self.home / "film-suite" / "music" / "evidence" / f"{imported['evidence_id']}.json"
        original_evidence = evidence_path.read_bytes()
        evidence_path.write_bytes(b"not-json")
        invalid_evidence = self._http("POST", "/music/map/preview", payload)
        self.assertEqual(
            invalid_evidence.json(),
            {"ok": False, "reason_code": "invalid_music_evidence", "message": "Music evidence is invalid."},
        )
        evidence_path.write_bytes(original_evidence)

        resolver = self.api._music_core_module("resolver")
        with mock.patch.object(
            resolver,
            "preview_music_map",
            return_value={"oversized": "x" * (64 * 1024 * 1024 + 1)},
        ):
            capped = self._http(
                "POST",
                "/music/map/preview",
                {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()},
            )
        self.assertEqual(
            capped.json(),
            {"ok": False, "reason_code": "invalid_music_interpretation", "message": "Music interpretation is invalid."},
        )

    def test_preview_caps_full_success_envelope_not_inner_preview_only(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        payload = {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()}
        contracts = self.api._music_core_module("contracts")
        bounded_preview = {
            "oversized": ["x" * 33] * 608_828 + ["x" * 32] * (1_900_000 - 608_828),
        }
        self.assertEqual(len(contracts.canonical_json_bytes(bounded_preview)), 67_108_843)
        envelope = {"ok": True, "preview": bounded_preview}
        self.assertEqual(len(contracts.canonical_json_bytes(envelope)), 67_108_865)
        resolver = self.api._music_core_module("resolver")
        with mock.patch.object(resolver, "preview_music_map", return_value=bounded_preview):
            response = self._http("POST", "/music/map/preview", payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"ok": False, "reason_code": "invalid_music_interpretation", "message": "Music interpretation is invalid."},
        )

    def _snapshot_state(self) -> tuple:
        snapshot: list[tuple] = []
        for base in (self.home, self.localappdata):
            if not base.exists():
                snapshot.append(("absent", str(base)))
                continue
            for current, directories, files in os.walk(base):
                current_path = Path(current)
                snapshot.append(("dir", str(current_path.relative_to(self.root))))
                for name in sorted(directories):
                    directory = current_path / name
                    if directory.is_symlink():
                        snapshot.append(("symlink-dir", str(directory.relative_to(self.root)), os.readlink(directory)))
                for name in sorted(files):
                    path = current_path / name
                    relative = str(path.relative_to(self.root))
                    if path.is_symlink():
                        snapshot.append(("symlink-file", relative, os.readlink(path)))
                    else:
                        info = path.stat()
                        snapshot.append(("file", relative, info.st_mode, info.st_size, info.st_mtime_ns, path.read_bytes()))
        return tuple(snapshot)

    def test_preview_all_outcomes_are_strictly_read_only_and_path_free(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        payload = {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()}
        resolver = self.api._music_core_module("resolver")
        with (
            mock.patch.object(self.api, "_music_read_interpretation", side_effect=AssertionError("interpretation read")),
            mock.patch.object(self.api, "_music_write_interpretation", side_effect=AssertionError("interpretation write")),
            mock.patch.object(self.api, "_load_music_analysis", side_effect=AssertionError("analysis")),
            mock.patch.object(resolver, "resolve_music_map", side_effect=AssertionError("resolver v1")),
            mock.patch.object(self.api, "_project_store_factory", side_effect=AssertionError("project store")),
        ):
            before_success = self._snapshot_state()
            success = self._http("POST", "/music/map/preview", payload)
            after_success = self._snapshot_state()
            self.assertTrue(success.json()["ok"])
            self.assertEqual(after_success, before_success)
            self.assertNotIn(str(self.root), json.dumps(success.json()))

            invalid = self._body()
            del invalid["tempo"]
            before_validation = self._snapshot_state()
            validation_failure = self._http(
                "POST",
                "/music/map/preview",
                {**payload, "value": invalid},
            )
            after_validation = self._snapshot_state()
            self.assertEqual(validation_failure.json()["reason_code"], "invalid_music_interpretation")
            self.assertEqual(after_validation, before_validation)

            before_missing = self._snapshot_state()
            missing = self._http(
                "POST",
                "/music/map/preview",
                {"track_sha256": _SHA, "evidence_id": "c" * 64, "value": self._body()},
            )
            after_missing = self._snapshot_state()
            self.assertEqual(missing.json()["reason_code"], "music_evidence_missing")
            self.assertEqual(after_missing, before_missing)

            with mock.patch.object(resolver, "preview_music_map", side_effect=RuntimeError(str(self.root / "secret"))):
                before_internal = self._snapshot_state()
                internal = self._http("POST", "/music/map/preview", payload)
                after_internal = self._snapshot_state()
            self.assertEqual(
                internal.json(),
                {"ok": False, "reason_code": "music_state_unavailable", "message": "Music state is unavailable."},
            )
            self.assertEqual(after_internal, before_internal)
            self.assertNotIn(str(self.root), json.dumps(internal.json()))

    def test_preview_unexpected_evidence_error_collapses_to_stable_neutral_response(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence_store_module = self.api._music_core_module("evidence_store")
        raw_message = f"backend failed at {self.root / 'private' / 'evidence.json'}"
        with mock.patch.object(
            evidence_store_module.EvidenceStore,
            "read_evidence",
            autospec=True,
            side_effect=RuntimeError(raw_message),
        ):
            response = self._http(
                "POST",
                "/music/map/preview",
                {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"ok": False, "reason_code": "music_state_unavailable", "message": "Music state is unavailable."},
        )
        self.assertNotIn(raw_message, response.text)
        self.assertNotIn(str(self.root), response.text)

    def test_public_evidence_routes_neutralize_hostile_evidence_error_codes(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        evidence_store_module = self.api._music_core_module("evidence_store")
        raw_message = f"backend failed at {self.root / 'private' / 'evidence.json'}"

        class HostileCodeError(RuntimeError):
            @property
            def code(self):
                raise RuntimeError(raw_message)

        class UnhashableString(str):
            def __hash__(self):
                raise RuntimeError(raw_message)

        def with_code(code):
            error = RuntimeError(raw_message)
            error.code = code
            return error

        expected_messages = {
            "music_evidence_missing": "Music evidence is unavailable. Song not analysed.",
            "invalid_music_evidence": "Music evidence is invalid.",
            "music_state_unavailable": "Music state is unavailable.",
        }
        cases = (
            ("absent", lambda: RuntimeError(raw_message), "music_state_unavailable"),
            ("unhashable-list", lambda: with_code(["artifact_not_found"]), "music_state_unavailable"),
            ("unhashable-dict", lambda: with_code({"code": "artifact_not_found"}), "music_state_unavailable"),
            ("unhashable-string-subclass", lambda: with_code(UnhashableString("artifact_not_found")), "music_state_unavailable"),
            ("non-string", lambda: with_code(1), "music_state_unavailable"),
            ("hostile-property", lambda: HostileCodeError(raw_message), "music_state_unavailable"),
            ("unknown-string", lambda: with_code("unrecognized"), "music_state_unavailable"),
            ("artifact-not-found", lambda: with_code("artifact_not_found"), "music_evidence_missing"),
            ("private-node-invalid", lambda: with_code("private_node_invalid"), "music_state_unavailable"),
            ("invalid-artifact", lambda: with_code("invalid_artifact"), "invalid_music_evidence"),
            ("relation-mismatch", lambda: with_code("relation_mismatch"), "invalid_music_evidence"),
            ("artifact-corrupt", lambda: with_code("artifact_corrupt"), "invalid_music_evidence"),
            ("artifact-collision", lambda: with_code("artifact_collision"), "invalid_music_evidence"),
        )
        for path, payload in (
            ("/music/waveform", {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]}),
            ("/music/map/resolve", {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]}),
            ("/music/map/preview", {"track_sha256": _SHA, "evidence_id": imported["evidence_id"], "value": self._body()}),
        ):
            for label, factory, expected_code in cases:
                with self.subTest(path=path, case=label):
                    with mock.patch.object(
                        evidence_store_module.EvidenceStore,
                        "read_evidence",
                        autospec=True,
                        side_effect=factory(),
                    ):
                        response = self._http("POST", path, payload)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.json(),
                        {"ok": False, "reason_code": expected_code, "message": expected_messages[expected_code]},
                    )
                    self.assertNotIn(raw_message, response.text)
                    self.assertNotIn(str(self.root), response.text)

    def test_public_interpretation_routes_neutralize_hostile_interpretation_error_codes(self) -> None:
        self._write_cache()
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.localappdata)}, clear=False):
            imported = self._import().json()
        raw_message = f"backend failed at {self.root / 'private' / 'interpretation.json'}"

        class HostileCodeError(RuntimeError):
            @property
            def code(self):
                raise RuntimeError(raw_message)

        class UnhashableString(str):
            def __hash__(self):
                raise RuntimeError(raw_message)

        def with_code(code):
            error = RuntimeError(raw_message)
            error.code = code
            return error

        expected_messages = {
            "invalid_music_interpretation": "Music interpretation is invalid.",
            "music_conflict": "Music interpretation changed elsewhere.",
            "music_scope_mismatch": "Music interpretation belongs to another context.",
            "invalid_music_request": "Music request is invalid.",
            "music_state_unavailable": "Music state is unavailable.",
        }
        cases = (
            ("absent", lambda: RuntimeError(raw_message), "music_state_unavailable"),
            ("unhashable-list", lambda: with_code(["invalid_body"]), "music_state_unavailable"),
            ("unhashable-dict", lambda: with_code({}), "music_state_unavailable"),
            ("unhashable-string-subclass", lambda: with_code(UnhashableString("invalid_body")), "music_state_unavailable"),
            ("non-string", lambda: with_code(1), "music_state_unavailable"),
            ("hostile-property", lambda: HostileCodeError(raw_message), "music_state_unavailable"),
            ("unknown-string", lambda: with_code("unrecognized"), "music_state_unavailable"),
            ("invalid-interpretation", lambda: with_code("invalid_music_interpretation"), "invalid_music_interpretation"),
            ("invalid-body", lambda: with_code("invalid_body"), "invalid_music_interpretation"),
            ("scratch-corrupt", lambda: with_code("scratch_corrupt"), "invalid_music_interpretation"),
            ("music-conflict", lambda: with_code("music_conflict"), "music_conflict"),
            ("scratch-conflict", lambda: with_code("scratch_conflict"), "music_conflict"),
            ("scope-mismatch", lambda: with_code("music_scope_mismatch"), "music_scope_mismatch"),
            ("invalid-request", lambda: with_code("invalid_music_request"), "invalid_music_request"),
        )
        routes = (
            (
                "read",
                "/music/interpretation/read",
                {"track_sha256": _SHA},
                "_music_read_interpretation",
            ),
            (
                "write",
                "/music/interpretation",
                {"track_sha256": _SHA, "expected_revision": 0, "value": self._body()},
                "_music_write_interpretation",
            ),
            (
                "resolve",
                "/music/map/resolve",
                {"track_sha256": _SHA, "evidence_id": imported["evidence_id"]},
                "_music_read_interpretation",
            ),
        )
        for route_name, path, payload, helper_name in routes:
            for label, factory, expected_code in cases:
                with self.subTest(route=route_name, case=label):
                    with mock.patch.object(self.api, helper_name, side_effect=factory()):
                        response = self._http("POST" if route_name != "write" else "PUT", path, payload)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.json(),
                        {
                            "ok": False,
                            "reason_code": expected_code,
                            "message": expected_messages[expected_code],
                        },
                    )
                    self.assertNotIn(raw_message, response.text)
                    self.assertNotIn(str(self.root), response.text)

    def test_neutral_domain_errors_are_type_c_envelopes_and_state_failures_are_finite(self) -> None:
        expected = {
            "invalid_music_request": "Music request is invalid.",
            "music_evidence_missing": "Music evidence is unavailable. Song not analysed.",
            "invalid_music_evidence": "Music evidence is invalid.",
            "invalid_music_interpretation": "Music interpretation is invalid.",
            "music_conflict": "Music interpretation changed elsewhere.",
            "music_scope_mismatch": "Music interpretation belongs to another context.",
            "music_state_unavailable": "Music state is unavailable.",
        }
        missing = self._http("POST", "/music/evidence/read", {"track_sha256": _SHA, "evidence_id": _SHA})
        self.assertEqual(missing.status_code, 200)
        self.assertEqual(missing.json(), {"ok": False, "reason_code": "music_state_unavailable", "message": expected["music_state_unavailable"]})
        with mock.patch.object(self.api, "_music_read_interpretation", side_effect=RuntimeError("private path leak")):
            unavailable = self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA})
        self.assertEqual(unavailable.status_code, 200)
        self.assertEqual(unavailable.json(), {"ok": False, "reason_code": "music_state_unavailable", "message": expected["music_state_unavailable"]})
        self.assertNotIn("error", unavailable.json())

        project_error = self.api.studio_core.ProjectError("music_scope_mismatch", "private directory")
        with mock.patch.object(self.api, "_music_read_interpretation", side_effect=project_error):
            scoped = self._http("POST", "/music/interpretation/read", {"track_sha256": _SHA})
        self.assertEqual(scoped.status_code, 200)
        self.assertEqual(scoped.json(), {"ok": False, "reason_code": "music_scope_mismatch", "message": expected["music_scope_mismatch"]})

    def test_old_suggested_routes_are_absent_and_neutral_routes_survive_reload(self) -> None:
        self.assertEqual(self._http("GET", "/music/interpretation", {}).status_code, 405)
        self.assertEqual(self._http("POST", "/music/resolve", {}).status_code, 404)
        routes = {(route.path, tuple(sorted(route.methods or ()))) for route in self.api.router.routes}
        for route in (
            ("/music/evidence/import-v6", ("POST",)),
            ("/music/evidence/read", ("POST",)),
            ("/music/interpretation/read", ("POST",)),
            ("/music/interpretation", ("PUT",)),
            ("/music/map/resolve", ("POST",)),
            ("/music/waveform", ("POST",)),
        ):
            self.assertIn(route, routes)
        self.assertNotIn(("/music/interpretation", ("GET",)), routes)
        self.assertNotIn(("/music/resolve", ("POST",)), routes)

    def test_preview_top_level_synthetic_loader_imports_and_reloads_route(self) -> None:
        module_name = "task6_synthetic_preview_plugin_api"
        path = _ROOT / "backend" / "film-suite" / "dashboard" / "plugin_api.py"
        synthetic_prefixes = {
            module_name,
            own_name("film_suite_generation"),
            own_name("film_suite_studio_core"),
            own_name("film_suite_music_core"),
        }
        previous_modules = {
            name: module
            for name, module in sys.modules.items()
            if name in synthetic_prefixes or any(name.startswith(f"{prefix}.") for prefix in synthetic_prefixes)
        }
        original_sys_path = tuple(sys.path)

        def clear_synthetic_modules() -> None:
            for name in list(sys.modules):
                if name in synthetic_prefixes or any(name.startswith(f"{prefix}.") for prefix in synthetic_prefixes):
                    sys.modules.pop(name, None)

        def load() -> object:
            clear_synthetic_modules()
            spec = importlib.util.spec_from_file_location(module_name, path)
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module

        try:
            first = load()
            second = load()
            for module in (first, second):
                preview_routes = [
                    route for route in module.router.routes if route.path == "/music/map/preview"
                ]
                self.assertEqual(len(preview_routes), 1)
                self.assertIn("POST", preview_routes[0].methods or ())
                write_routes = [
                    route for route in module.router.routes if route.path == "/music/interpretation"
                ]
                self.assertEqual(len(write_routes), 1)
                self.assertEqual(write_routes[0].methods, {"PUT"})
                self.assertIs(type(write_routes[0]), module.MusicValidationRoute)
                routes = {(route.path, tuple(sorted(route.methods or ()))) for route in module.router.routes}
                self.assertIn(("/music/map/preview", ("POST",)), routes)
                self.assertEqual(
                    set(module.MusicMapPreviewRequest.model_fields),
                    {"track_sha256", "evidence_id", "value"},
                )
                music_package = sys.modules[module._MUSIC_CORE_PACKAGE_NAME]
                self.assertEqual(
                    list(music_package.__spec__.submodule_search_locations),
                    [str(path.parent / "music_core")],
                )
            self.assertIsNot(first, second)
            self.assertNotIn(str(path.parent), sys.path)
            self.assertEqual(tuple(sys.path), original_sys_path)
        finally:
            clear_synthetic_modules()
            sys.modules.update(previous_modules)

    def test_concurrent_scratch_writes_with_same_revision_have_one_winner(self) -> None:
        body = self._body()

        async def run_writes() -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=self._app())
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return list(
                    await asyncio.gather(
                        client.put("/music/interpretation", json={"track_sha256": _SHA, "expected_revision": 0, "value": body}),
                        client.put("/music/interpretation", json={"track_sha256": _SHA, "expected_revision": 0, "value": body}),
                    )
                )

        results = asyncio.run(run_writes())
        self.assertEqual([response.status_code for response in results], [200, 200])
        bodies = [response.json() for response in results]
        self.assertEqual(sum(body.get("ok") is True for body in bodies), 1)
        self.assertEqual(sum(body.get("reason_code") == "music_conflict" for body in bodies), 1)
