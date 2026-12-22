"""Route tests for the GMI Cloud (Wan 3.0) provider.

Real ledger (JobStore), real private operations, real path boundary and the
real bounded download/publication path; only GMI's HTTP side is a fake
(``httpx.MockTransport``).  No test makes a network call.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.helpers import load_repository_plugin_api
from tests.backend.test_p5_vid_local_only import offer_paid_targets
from tests.backend.test_gmi_cloud_provider import BASE, KEY, STORAGE, FakeGmi, LogCapture, png_bytes, webp_bytes


def run(coro):
    return asyncio.run(coro)


VIDEO_URL = f"{STORAGE}/results/take.mp4"
VIDEO_BYTES = b"\x00\x00\x00\x20ftypisom" + bytes(range(256)) * 400  # > 64 KiB


class GmiRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        approve_for_test(self, self.api, self.temp.name)  # lane p5-prj: the artist approved the test folder
        root = Path(self.temp.name)
        self.hermes = root / "hermes"
        self.hermes.mkdir()
        self.media = root / "media"
        self.media.mkdir()
        self.out = root / "out"
        self.out.mkdir()
        api = self.api
        self.patches = [
            mock.patch.object(api, "_active_hermes_home", return_value=self.hermes),
            mock.patch.object(api, "_gmi_api_key", return_value=KEY),
            offer_paid_targets(api),  # lane p5-vid: kept GMI provider logic, on a test-only registry
        ]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        api._comfy_job_store = api._comfy_job_store_module.JobStore(root / "jobs.sqlite3")
        self.addCleanup(self._reset)
        api._private_operations = api.PrivateOperations(hermes_home=self.hermes, identity_key=b"k" * 32)
        api._private_operations_store_marker = api._comfy_store().path
        self.fake = FakeGmi()
        self.fake.on("GET", VIDEO_URL, httpx.Response(200, content=VIDEO_BYTES, headers={"Content-Length": str(len(VIDEO_BYTES))}))
        factory_patch = mock.patch.object(api, "_gmi_http_factory", new=self.fake.factory)
        factory_patch.start()
        self.addCleanup(factory_patch.stop)
        api._GMI_IN_FLIGHT.clear()
        api._GMI_REASON_TEXT.clear()
        self.logs = LogCapture()
        self.root_logger = logging.getLogger()
        self.root_logger.addHandler(self.logs)
        self.addCleanup(self.root_logger.removeHandler, self.logs)
        gmi_logger = logging.getLogger("film_suite.gmi")
        self._old_level = gmi_logger.level
        gmi_logger.setLevel(logging.DEBUG)
        self.addCleanup(gmi_logger.setLevel, self._old_level)
        self.receipts: list = []
        self.addCleanup(api._vq_stop)

    def _reset(self) -> None:
        self.api._comfy_job_store.close()
        self.api._comfy_job_store = None
        self.api._private_operations = None
        self.api._private_operations_store_marker = None

    def tearDown(self) -> None:
        # The key must never surface anywhere the artist or a log can see.
        visible = json.dumps(self.receipts, default=str) + "\n".join(self.logs.lines)
        self.assertNotIn(KEY, visible)
        self.assertNotIn(KEY, self._ledger_text())
        for path in self.hermes.rglob("*"):
            if path.is_file():
                self.assertNotIn(KEY.encode(), path.read_bytes(), str(path))

    # -- helpers ----------------------------------------------------------------

    def _ledger_text(self) -> str:
        store = self.api._comfy_job_store
        if store is None:
            return ""
        connection = sqlite3.connect(store.path)
        try:
            rows = connection.execute("SELECT * FROM studio_jobs").fetchall()
        finally:
            connection.close()
        return json.dumps([list(row) for row in rows], default=str)

    def _rows(self) -> list[sqlite3.Row]:
        connection = sqlite3.connect(self.api._comfy_job_store.path)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute("SELECT * FROM studio_jobs").fetchall()
        finally:
            connection.close()

    def _file(self, name: str, data: bytes) -> str:
        path = self.media / name
        path.write_bytes(data)
        return str(path)

    def _request(self, args: dict, client_request_id: str = "gmi-1", **overrides):
        body = dict(
            schema="studio.generation-request/1",
            provider_id="gmi-cloud",
            target_id="wan3-video",
            args=args,
            client_request_id=client_request_id,
            save_to=str(self.out),
            requested_basename="take.mp4",
            approved_roots=[str(self.media), str(self.out)],
        )
        body.update(overrides)
        return self.api.SubmitRequest(**body)

    def _submit(self, args: dict, client_request_id: str = "gmi-1", **overrides) -> dict:
        receipt = run(self.api.submit(self._request(args, client_request_id, **overrides)))
        self.receipts.append(receipt)
        return receipt

    def _poll(self, studio_id: str) -> dict:
        receipt = run(self.api.poll(self.api.PollRequest(id=studio_id, expected_project_id=None)))
        self.receipts.append(receipt)
        return receipt

    def _calls(self, method: str, suffix: str) -> list[httpx.Request]:
        return [r for r in self.fake.requests if r.method == method and str(r.url).endswith(suffix)]

    def _accept(self, request_id: str = "req-1") -> None:
        self.fake.on("POST", "/requests", httpx.Response(200, json={"request_id": request_id, "model": "wan3.0-video", "status": "queued"}))

    # -- submit -------------------------------------------------------------------

    def _project(self) -> dict:
        directory = Path(self.temp.name) / "project"
        directory.mkdir()
        recent = self.api.studio_core.RecentProjectStore(hermes_home=self.hermes)
        patcher = mock.patch.object(self.api, "_recent_project_store_factory", return_value=recent)
        patcher.start()
        self.addCleanup(patcher.stop)
        created = recent.create_project(directory, "Wan test", approved_roots=[str(self.media), str(self.out)])
        return created["project"]


    def test_project_empty_destination_is_the_project_output_folder(self) -> None:
        # Maintainer review, spec change (Project decision 2, p5d-frm): a project's empty destination is its output folder
        # (<project>/output, made on first write) with the project naming rule, no longer a refusal before the ledger.
        project = self._project()
        self._accept()
        receipt = self._submit(
            {"prompt": "a slow push in"},
            project_id=project["project_id"],
            project_ref={"project_id": project["project_id"]},
            save_to="", requested_basename="",
        )
        self.assertEqual(receipt["details"]["status"], "queued")
        row = self._rows()[0]
        self.assertEqual(row["project_id"], project["project_id"])
        self.assertRegex(row["requested_basename"], r"^Wan-test_video_free_1_\d{8}-\d{6}\.mp4$")  # p6-name (Project decision 10): {project}_{page}_{scene}_{take}_{date}, first take = 1
        self.assertEqual(len(self._calls("POST", "/requests")), 1)
        self._status(httpx.Response(200, json={"status": "success", "outcome": {"media_urls": [{"id": "0", "url": VIDEO_URL}]}}))
        ready = run(self.api.poll(self.api.PollRequest(id=receipt["details"]["id"], expected_project_id=project["project_id"])))
        self.receipts.append(ready)
        self.assertEqual(Path(ready["details"]["saved_path"]).parent.resolve(), (Path(self.temp.name) / "project" / "output").resolve(), ready)

    def test_destination_errors_share_finite_messages_with_comfy_and_hide_unknown_text(self) -> None:
        project = self._project()
        # Maintainer review (p5d-frm): an empty destination is no longer a destination error in a project; a file name that is
        # not an MP4 name still is, refused before the engine with the same finite message for Comfy (was: empty -> No output folder).
        request = self._request(
            {"prompt": "p"}, project_id=project["project_id"],
            project_ref={"project_id": project["project_id"]}, save_to="", requested_basename="shot.mov",
        )
        comfy = request.model_copy(update={"provider_id": "comfyui-local", "target_id": "minimax-h3-t2v"})
        result = run(self.api.submit(comfy))
        self.receipts.append(result)
        self.assertEqual(result["error"], "Generation submission failed: File name not a valid MP4 name")
        # lane p12-shl (BCK-023): each destination literal names its own refusal code; the text is the code's.
        for diagnostic, code in self.api._V4_DESTINATION_CODES.items():
            with self.subTest(diagnostic=diagnostic):
                mapped = self.api._v4_exception(ValueError(diagnostic), prefix="Generation submission failed")
                message = self.api.generation.contract.public_reason(code)
                self.assertEqual(mapped, {"error": "Generation submission failed: " + message, "reason_code": code})
        private = ValueError(f"broken private input at {self.hermes} using {KEY}")
        with mock.patch.object(self.api, "_v4_destination", side_effect=private):
            result = self._submit({"prompt": "p"})
        self.assertEqual(result["error"], "Generation submission failed: Some settings are missing or not valid")  # p12-shl
        self.assertNotIn(str(self.hermes), "\n".join(self.logs.lines))
        self.assertEqual(self.fake.requests, [])
        self.assertEqual(self._rows(), [])

    def test_project_explicit_destination_submits_with_project_ownership(self) -> None:
        project = self._project()
        self._accept()
        receipt = self._submit(
            {"prompt": "a slow push in"},
            project_id=project["project_id"],
            project_ref={"project_id": project["project_id"]},
        )
        self.assertEqual(receipt["details"]["status"], "queued")
        self.assertEqual(self._rows()[0]["project_id"], project["project_id"])
        self.assertEqual(len(self._calls("POST", "/requests")), 1)

    def test_projectless_blank_destination_uses_existing_default(self) -> None:
        self._accept()
        with mock.patch.object(self.api.Path, "home", return_value=Path(self.temp.name)):
            downloads = Path(self.temp.name) / "Downloads"
            downloads.mkdir()
            receipt = self._submit({"prompt": "p"}, save_to="", requested_basename="", approved_roots=[])
        self.assertEqual(receipt["details"]["status"], "queued")
        row = self._rows()[0]
        self.assertEqual(row["requested_basename"], "video.mp4")
        self.assertIsNone(row["project_id"])
        self._status(httpx.Response(200, json={"status": "success", "outcome": {"media_urls": [{"id": "0", "url": VIDEO_URL}]}}))
        ready = self._poll(receipt["details"]["id"])
        self.assertEqual(Path(ready["details"]["saved_path"]).parent, downloads)

    def _staged(self) -> Path:
        prepared = self.hermes / "film-suite" / "prepared"
        staged = prepared / "opening-frames"
        staged.mkdir(parents=True)
        patcher = mock.patch.object(self.api, "prepared_cache_dir", return_value=prepared)
        patcher.start()
        self.addCleanup(patcher.stop)
        return staged

    def test_backend_staged_opening_frame_uploads_as_reference_and_retries_once(self) -> None:
        staged = self._staged()
        picture = staged / "opening.png"
        picture.write_bytes(png_bytes())
        self._accept()
        args = {"prompt": "artist prompt", "reference_images": [str(picture)]}
        receipt = self._submit(args)
        self.assertEqual(receipt["details"]["status"], "queued", receipt)
        retry = self._submit(args)
        self.assertEqual(retry["details"]["id"], receipt["details"]["id"])
        self.assertEqual(len(self._calls("POST", "/upload-url")), 1)
        self.assertEqual(len(self._calls("POST", "/requests")), 1)
        put, = [r for r in self.fake.requests if r.method == "PUT"]
        self.assertEqual(put.content, png_bytes())
        payload = json.loads(self._calls("POST", "/requests")[0].content)["payload"]
        self.assertEqual(payload["reference_image"], [f"{STORAGE}/up-1"])
        self.assertNotIn(str(picture), self._ledger_text())
        # The staged authority is independent of artist-approved media roots.
        no_roots = self._request(args, "staged-no-roots", approved_roots=[], save_to="", requested_basename="")
        identity_args, boundary, leases = self.api._gmi_prepare_media(no_roots, pin=True)
        try:
            self.assertRegex(identity_args["reference_images"][0], r"^[0-9a-f]{64}$")
            self.assertEqual(boundary.consume_pinned_media(leases[0][2], max_bytes=10 * 1024 * 1024), png_bytes())
        finally:
            for _field, _index, lease in leases:
                boundary.abort_pinned_media(lease)

    def test_project_staged_picture_submits_without_approving_private_cache(self) -> None:
        project = self._project()
        staged = self._staged()
        picture = staged / "project-reference.png"
        picture.write_bytes(png_bytes())
        self._accept()
        receipt = self._submit(
            {"prompt": "artist prompt", "reference_images": [str(picture)]},
            project_id=project["project_id"], project_ref={"project_id": project["project_id"]},
        )
        self.assertEqual(receipt["details"]["status"], "queued", receipt)
        self.assertEqual(self._rows()[0]["project_id"], project["project_id"])
        self.assertEqual(len(self._calls("POST", "/upload-url")), 1)
        self.assertNotIn(str(staged), self._request({}).approved_roots)

    def test_staged_exception_never_accepts_private_sibling_or_nested_paths(self) -> None:
        staged = self._staged()
        paths = [
            self.hermes / "private.png",
            staged.parent / "sibling.png",
            staged.parent / "opening-frames-other" / "picture.png",
            staged / "nested" / "picture.png",
        ]
        for index, path in enumerate(paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes())
            with self.subTest(path=path):
                receipt = self._submit({"prompt": "p", "reference_images": [str(path)]}, f"private-{index}")
                self.assertEqual(receipt["reason_code"], "invalid_request")
                self.assertNotIn(str(path), json.dumps(receipt))
        self.assertEqual(self.fake.requests, [])
        self.assertEqual(self._rows(), [])

    def test_submit_uploads_local_media_and_sends_only_public_urls(self) -> None:
        self._accept()
        first = self._file("opening.png", png_bytes())
        ref = self._file("ref.webp", webp_bytes())
        sound = self._file("sound.wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"w" * 64)
        receipt = self._submit(
            {
                "prompt": "a slow push in",
                "first_frame": first,
                "reference_images": [ref, "https://example.org/remote.png"],
                "audio": sound,
                "duration_seconds": 5,
                "resolution": "720P",
                "ratio": "adaptive",
                "prompt_extend": False,
            }
        )
        details = receipt["details"]
        self.assertEqual(details["status"], "queued")
        self.assertEqual(details["provider_id"], "gmi-cloud")
        self.assertEqual(details["target_id"], "wan3-video")
        self.assertEqual(details["provider_job_id"], "req-1")
        self.assertEqual(details["row_contract"], 4)
        self.assertIsNone(receipt["reason_code"])
        self.assertIsNone(receipt["reason_text"])
        self.assertRegex(details["id"], r"^studio:[0-9a-f]{32}$")

        uploads = self._calls("POST", "/upload-url")
        self.assertEqual([json.loads(r.content)["file_type"] for r in uploads], ["png", "png", "wav"])
        puts = [r for r in self.fake.requests if r.method == "PUT"]
        self.assertEqual([r.headers["Content-Type"] for r in puts], ["image/png", "image/png", "audio/wav"])
        self.assertTrue(all("Authorization" not in r.headers for r in puts))
        self.assertTrue(puts[1].content.startswith(b"\x89PNG"))  # WebP converted

        (submit,) = self._calls("POST", "/requests")
        body = json.loads(submit.content)
        self.assertEqual(body["model"], "wan3.0-video")
        self.assertEqual(
            body["payload"],
            {
                "prompt": "a slow push in",
                "first_frame": f"{STORAGE}/up-1",
                "reference_image": [f"{STORAGE}/up-2", "https://example.org/remote.png"],
                "audio_url": f"{STORAGE}/up-3",
                "resolution": "720P",
                "ratio": "adaptive",
                "duration": 5,
                "prompt_extend": False,
                "watermark": False,
            },
        )
        ledger = self._ledger_text()
        for secret in (first, ref, sound, str(self.media), "storage.googleapis.com/gmi-video-assests-prod/up-"):
            self.assertNotIn(secret.replace("\\", "\\\\"), ledger)
            self.assertNotIn(secret, json.dumps(receipt))
        request_json = json.loads(self._rows()[0]["request_json"])
        self.assertRegex(request_json["args"]["first_frame"], r"^[0-9a-f]{64}$")
        self.assertEqual(request_json["args"]["reference_images"][1], "https://example.org/remote.png")

    def test_exact_retry_never_uploads_or_submits_twice(self) -> None:
        self._accept()
        first = self._file("opening.png", png_bytes())
        args = {"prompt": "p", "first_frame": first}
        one = self._submit(args)
        two = self._submit(args)
        self.assertEqual(one["details"]["id"], two["details"]["id"])
        self.assertEqual(len(self._calls("POST", "/requests")), 1)
        self.assertEqual(len(self._calls("POST", "/upload-url")), 1)
        changed = self._submit({"prompt": "other", "first_frame": first})
        self.assertEqual(changed["reason_code"], "invalid_request")
        self.assertEqual(len(self._calls("POST", "/requests")), 1)

    def test_lost_submit_response_is_submission_unknown_and_never_resent(self) -> None:
        self.fake.on("POST", "/requests", httpx.ReadTimeout("lost"))
        receipt = self._submit({"prompt": "p"})
        self.assertEqual(receipt["details"]["status"], "failed")
        self.assertEqual(receipt["reason_code"], "submission_unknown")
        again = self._submit({"prompt": "p"})
        self.assertEqual(again["details"]["id"], receipt["details"]["id"])
        self.assertEqual(len(self._calls("POST", "/requests")), 1)

    def test_interrupted_submit_row_becomes_submission_unknown_on_retry_and_poll(self) -> None:
        original = self.fake.handler

        def handler(request):
            if request.method == "POST" and str(request.url).endswith("/requests"):
                self.fake.requests.append(request)
                raise asyncio.CancelledError()
            return original(request)

        self.fake.handler = handler
        with self.assertRaises(asyncio.CancelledError):
            run(self.api.submit(self._request({"prompt": "p"}, "gmi-cut")))
        (row,) = self._rows()
        self.assertEqual(row["state"], "submitting")
        self.assertIsNone(row["provider_job_id"])
        polled = self._poll(row["studio_job_id"])
        self.assertEqual((polled["details"]["status"], polled["reason_code"]), ("failed", "submission_unknown"))
        retry = self._submit({"prompt": "p"}, "gmi-cut")
        self.assertEqual(retry["reason_code"], "submission_unknown")
        self.assertEqual(len(self._calls("POST", "/requests")), 1)

    def test_credit_gate_402_is_finite_and_not_retried(self) -> None:
        self.fake.on(
            "POST",
            "/requests",
            httpx.Response(402, json={"error": "Insufficient credits. Please add more credits to your account."}),
        )
        receipt = self._submit({"prompt": "p"})
        self.assertEqual(receipt["details"]["status"], "failed")
        self.assertEqual(receipt["reason_code"], "provider_refused")
        self.assertEqual(receipt["reason_detail"], "credit_required")
        self.assertEqual(receipt["reason_text"], "GMI Cloud needs credit on the account")
        again = self._submit({"prompt": "p"})
        self.assertEqual(again["reason_text"], "GMI Cloud needs credit on the account")
        self.assertEqual(len(self._calls("POST", "/requests")), 1)

    def test_validation_fails_before_any_network_call_or_ledger_row(self) -> None:
        pic = self._file("a.png", png_bytes())
        clip = self._file("clip.mp4", VIDEO_BYTES)
        outside = Path(self.temp.name) / "outside.png"
        outside.write_bytes(png_bytes())
        cases = [
            ({"prompt": "  "}, "empty"),
            ({"prompt": "p", "reference_images": [pic] * 11}, "media_count"),
            ({"prompt": "p", "reference_videos": [clip] * 6}, "media_count"),
            ({"prompt": "p", "duration_seconds": 31}, "duration"),
            ({"prompt": "p", "resolution": "2K"}, "resolution"),
            ({"prompt": "p", "first_frame": "http://plain.example/a.png"}, "media_value"),
            ({"prompt": "p", "model": "wan3.0-video-prime"}, "unknown_arg"),
            ({"prompt": "p", "input_video": clip, "duration_seconds": 10}, "clip_length"),
        ]
        with mock.patch.object(self.api, "_gmi_clip_seconds", return_value=25.0):
            for index, (args, problem) in enumerate(cases):
                with self.subTest(problem=problem):
                    receipt = self._submit(args, f"bad-{index}")
                    self.assertEqual(receipt["reason_code"], "invalid_request")
                    self.assertEqual(receipt["problem"], problem)
                    self.assertIn(self.api._gmi_module.PROBLEMS[problem], receipt["error"])
            no_root = self._submit({"prompt": "p", "first_frame": str(outside)}, "bad-root")
            self.assertEqual(no_root["reason_code"], "invalid_request")
            no_roots = self._submit({"prompt": "p", "first_frame": pic}, "bad-no-roots", approved_roots=[], save_to="", requested_basename="")
            self.assertIn(no_roots.get("problem"), (None, "local_root"))
            self.assertEqual(no_roots["reason_code"], "invalid_request")
        self.assertEqual(self.fake.requests, [])
        self.assertEqual(self._rows(), [])

    def test_clip_within_thirty_seconds_is_accepted(self) -> None:
        self._accept()
        clip = self._file("clip.mp4", VIDEO_BYTES)
        with mock.patch.object(self.api, "_gmi_clip_seconds", return_value=20.0):
            receipt = self._submit({"prompt": "extend", "input_video": clip, "duration_seconds": 10})
        self.assertEqual(receipt["details"]["status"], "queued")
        (put,) = [r for r in self.fake.requests if r.method == "PUT"]
        self.assertEqual(put.headers["Content-Type"], "video/mp4")
        payload = json.loads(self._calls("POST", "/requests")[0].content)["payload"]
        self.assertEqual(payload["video"], f"{STORAGE}/up-1")

    def test_missing_key_refuses_before_ledger_or_network(self) -> None:
        with mock.patch.object(self.api, "_gmi_api_key", return_value=None):
            receipt = self._submit({"prompt": "p"})
        self.assertEqual(receipt["reason_code"], "auth_required")
        self.assertEqual(self.fake.requests, [])
        self.assertEqual(self._rows(), [])

    def test_admission_allows_two_active_takes(self) -> None:
        self.fake.on(
            "POST",
            "/requests",
            httpx.Response(200, json={"request_id": "req-a"}),
            httpx.Response(200, json={"request_id": "req-b"}),
        )
        self.assertEqual(self._submit({"prompt": "a"}, "a")["details"]["status"], "queued")
        self.assertEqual(self._submit({"prompt": "b"}, "b")["details"]["status"], "queued")
        third = self._submit({"prompt": "c"}, "c")
        self.assertEqual(third["reason_code"], "provider_busy")
        self.assertEqual(len(self._calls("POST", "/requests")), 2)

    # -- poll ------------------------------------------------------------------------

    def _submitted(self) -> str:
        self._accept()
        return self._submit({"prompt": "p"})["details"]["id"]

    def _status(self, payload) -> None:
        self.fake.routes[("GET", "/requests/req-1")] = [payload]

    def test_poll_maps_queued_processing_success_with_publication(self) -> None:
        studio_id = self._submitted()
        self._status(httpx.Response(200, json={"status": "queued"}))
        self.assertEqual(self._poll(studio_id)["details"]["status"], "queued")
        self._status(httpx.Response(200, json={"status": "processing"}))
        running = self._poll(studio_id)
        self.assertEqual(running["details"]["status"], "running")
        self.assertIsNotNone(running["details"]["running_at"])
        self._status(httpx.Response(503, text="busy"))
        self.assertEqual(self._poll(studio_id)["details"]["status"], "running")
        self._status(
            httpx.Response(
                200,
                json={
                    "status": "success",
                    "outcome": {
                        "media_urls": [{"id": "0", "url": VIDEO_URL}],
                        "thumbnail_image_url": f"{STORAGE}/results/t.jpg",
                        "processing_time_seconds": 186,
                        "queueing_time_seconds": 0,
                    },
                },
            )
        )
        ready = self._poll(studio_id)
        self.assertEqual(ready["details"]["status"], "ready")
        saved = Path(ready["details"]["saved_path"])
        self.assertEqual(saved.parent, self.out)
        self.assertEqual(saved.read_bytes(), VIDEO_BYTES)
        self.assertEqual(self._poll(studio_id)["details"]["status"], "ready")
        downloads = [r for r in self.fake.requests if r.method == "GET" and str(r.url) == VIDEO_URL]
        self.assertEqual(len(downloads), 1)
        self.assertNotIn("Authorization", downloads[0].headers)
        self.assertNotIn(VIDEO_URL, json.dumps(ready))

    def test_poll_failed_and_cancelled(self) -> None:
        studio_id = self._submitted()
        self._status(
            httpx.Response(200, json={"status": "failed", "error": f"Input broke at {STORAGE}/x.png for {KEY}"})
        )
        failed = self._poll(studio_id)
        self.assertEqual((failed["details"]["status"], failed["reason_code"]), ("failed", "execution_failed"))
        self.assertIn("Input broke", failed["reason_text"])
        self.assertNotIn("storage.googleapis.com", failed["reason_text"])

        self.fake.routes.pop(("POST", "/requests"))
        self.fake.on("POST", "/requests", httpx.Response(200, json={"request_id": "req-2"}))
        second = self._submit({"prompt": "q"}, "gmi-2")["details"]["id"]
        self.fake.routes[("GET", "/requests/req-2")] = [httpx.Response(200, json={"status": "cancelled"})]
        cancelled = self._poll(second)
        self.assertEqual((cancelled["details"]["status"], cancelled["reason_code"]), ("cancelled", "cancelled"))

    def test_download_only_from_the_allowed_storage_host(self) -> None:
        studio_id = self._submitted()
        evil = "https://evil.example/take.mp4"
        self._status(httpx.Response(200, json={"status": "success", "outcome": {"media_urls": [{"id": "0", "url": evil}]}}))
        receipt = self._poll(studio_id)
        self.assertEqual((receipt["details"]["status"], receipt["reason_code"]), ("failed", "output_invalid"))
        self.assertFalse([r for r in self.fake.requests if "evil.example" in str(r.url)])
        with self.assertRaises(ValueError):
            run(self.api._v4_deliver_ready(object(), object(), evil, "gmi-cloud"))

    # -- cancel / health -------------------------------------------------------------

    def test_cancel_is_unsupported(self) -> None:
        studio_id = self._submitted()
        result = run(self.api.cancel(self.api.CancelRequest(id=studio_id, expected_project_id=None)))
        self.receipts.append(result)
        self.assertEqual(result["reason_code"], "cancel_unsupported")
        self.assertEqual(self._rows()[0]["state"], "queued")

    def test_health_ready_and_missing_key(self) -> None:
        self.fake.on("GET", "/models/wan3.0-video", httpx.Response(200, json={"model": "wan3.0-video", "status": "active"}))
        request = self.api.GenerationHealthRequest(provider_id="gmi-cloud", target_id="wan3-video")
        ready = run(self.api.generation_health(request))
        self.receipts.append(ready)
        self.assertEqual(ready["state"], "ready_static")
        self.assertIsNone(ready["reason_code"])
        self.assertFalse(ready["inference_tested"])
        self.assertTrue(all(ready["checks"].values()))
        self.assertEqual([(r.method, str(r.url)) for r in self.fake.requests], [("GET", BASE + "/models/wan3.0-video")])
        with mock.patch.object(self.api, "_gmi_api_key", return_value=None):
            missing = run(self.api.generation_health(request))
        self.receipts.append(missing)
        self.assertEqual((missing["state"], missing["reason_code"]), ("misconfigured", "auth_required"))
        self.assertFalse(any(missing["checks"].values()))
        self.assertEqual(len(self.fake.requests), 1)
        self.fake.routes.clear()
        self.fake.on("GET", "/models/wan3.0-video", httpx.ConnectError("down"))
        down = run(self.api.generation_health(request))
        self.receipts.append(down)
        self.assertEqual((down["state"], down["reason_code"]), ("unreachable", "unreachable"))

    def test_catalog_route_lists_gmi_without_key_material(self) -> None:
        catalog = run(self.api.generation_catalog())
        self.receipts.append(catalog)
        provider = catalog["providers"][-1]
        self.assertEqual((provider["id"], provider["label"]), ("gmi-cloud", "GMI Cloud"))
        self.assertEqual(provider["targets"][0]["id"], "wan3-video")

    def test_key_is_never_visible_after_a_full_take(self) -> None:
        studio_id = self._submitted()
        self._status(httpx.Response(200, json={"status": "success", "outcome": {"media_urls": [{"id": "0", "url": VIDEO_URL}]}}))
        self.assertEqual(self._poll(studio_id)["details"]["status"], "ready")
        authorized = [r for r in self.fake.requests if "Authorization" in r.headers]
        self.assertTrue(authorized)
        self.assertTrue(all(str(r.url).startswith(BASE) for r in authorized))
        # tearDown asserts receipts, logs, ledger and private records are key-free.


if __name__ == "__main__":
    unittest.main()
