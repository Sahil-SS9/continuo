"""Release 1.2.8: a fresh profile keeps its first takes when the image side enrolls its receipt key.

Found in the 1.2.7 acceptance: on a profile where the image side never ran, the video side signs its private take
records (``v4-private/records``) with the bare profile key ``path-identity.key``. The first call that opens the image
root (``continuo_jobs_list``, opening a project) ran the receipt-key enrollment, which saw a key without an enrollment
and without image contexts, judged it inert, deleted it and bootstrapped a new one. Every take made before that call was
then unreadable (``private record is unavailable``), so finish and upscale answered "The take's file cannot be read".

Here, through the real ``PrivateOperations`` and the real enrollment: a key that already signs this profile's own take
records is enrolled as it is; a bare key that signs nothing (planted, or left from before enrollment) is still never
adopted - that refusal is pinned in test_receipt_key_enrollment.py and once more below with records of another key.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api, repository_root, own_name
from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.test_agent_route_tools import load_tools

TARGET = "minimax-h3-frames-v1"


def _enrollment():
    # The module the plugin itself uses (loaded with the plugin API), never a second copy.
    return importlib.import_module(own_name("film_suite_studio_core") + ".image_core.receipt_key_enrollment")


def _key_path(home: Path) -> Path:
    return home / "plugin-data" / "film-suite" / "path-identity.key"


def _deliver(ops, prepared_handle, row, data: bytes):
    """The backend's own delivery path for one take: partial, publish, signed ready record."""
    delivery = ops.open_delivery(prepared_handle)
    sink = ops.open_sink(delivery)
    sink.write(data)
    sink.flush_and_close()
    sink.worker_finished()
    digest = sink.digest()
    ops.mark_downloaded(delivery, digest)
    return ops.publish_or_adopt(delivery, digest)


def _ready_take(ops, output: Path, *, client: str, studio: str, data: bytes) -> SimpleNamespace:
    prepared = ops.prepare(studio_job_id=studio, client_request_id=client, provider_id="comfyui-local", target_id=TARGET,
                           project_id=None, destination=output, requested_basename="take.mp4", request_hash="d" * 64)
    row = SimpleNamespace(studio_job_id=studio, client_request_id=client, provider_id="comfyui-local", target_id=TARGET,
                          project_id=None, destination_identity=prepared.destination_identity,
                          requested_basename="take.mp4", request_hash="d" * 64)
    handle = ops.mark_ledgered(prepared, row)
    published = _deliver(ops, handle, row, data)
    ops.finalize_ready_receipt(handle, published, row)
    return row


class EnrollmentKeepsTheKeyThatSignsTakesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.enrollment = _enrollment()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.home = self.base / "hermes-home"
        self.output = self.base / "output"
        self.output.mkdir()

    def test_a_take_signed_before_the_first_enrollment_stays_readable(self) -> None:
        ops = self.api.PrivateOperations(hermes_home=self.home)  # the video side makes the profile key, as a first take does
        key_before = _key_path(self.home).read_bytes()
        row = _ready_take(ops, self.output, client="cr-first", studio="studio:" + "a" * 32, data=b"first take bytes")

        result = self.enrollment.ReceiptKeyEnrollment.open(self.home)  # the image side's first use

        self.assertEqual(_key_path(self.home).read_bytes(), key_before, "the key that signs the takes must stay")
        self.assertEqual(result.key, key_before)
        self.assertEqual(result.evidence.receipt_key_fingerprint, hashlib.sha256(key_before).hexdigest())
        record = self.home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        self.assertEqual(json.loads(record.read_text(encoding="utf-8"))["enrollment_id"], result.evidence.enrollment_id)
        # The next process reads the take through the real private operations.
        fresh = self.api.PrivateOperations(hermes_home=self.home)
        self.assertEqual(Path(fresh.saved_path_for_receipt(fresh.load_for_job(row))), self.output / "take.mp4")
        # From now on every open is load-only and answers the same enrollment.
        self.assertEqual(self.enrollment.ReceiptKeyEnrollment.open(self.home), result)

    def test_records_signed_by_another_key_do_not_keep_a_bare_key(self) -> None:
        # Take records exist, but none is signed by the bare key: the key guards nothing, it is retired as before.
        other = self.api.PrivateOperations(hermes_home=self.home, identity_key=b"o" * 32)
        _ready_take(other, self.output, client="cr-other", studio="studio:" + "b" * 32, data=b"other key take")
        bare = self.enrollment.path_boundary.profile_identity_key(hermes_home=self.home)

        result = self.enrollment.ReceiptKeyEnrollment.open(self.home)

        self.assertNotEqual(result.key, bare, "a key that signs nothing must never be adopted as-is")
        self.assertEqual(_key_path(self.home).read_bytes(), result.key)

    def test_a_record_named_for_the_key_but_not_signed_by_it_is_no_proof(self) -> None:
        # A planted key with a forged record beside it: the name is the key's HMAC, the mac is not. Still retired.
        ops = self.api.PrivateOperations(hermes_home=self.home)
        bare = _key_path(self.home).read_bytes()
        _ready_take(ops, self.output, client="cr-forged", studio="studio:" + "d" * 32, data=b"forged")
        record = next((self.home / "plugin-data" / "film-suite" / "v4-private" / "records").glob("*.json"))
        payload = json.loads(record.read_text(encoding="utf-8"))
        payload["mac"] = "0" * 64
        record.write_text(json.dumps(payload), encoding="utf-8")

        result = self.enrollment.ReceiptKeyEnrollment.open(self.home)

        self.assertNotEqual(result.key, bare)


class FreshProfileTakeAfterJobsListTests(unittest.TestCase):
    """A take made on a fresh profile, then ONE continuo_jobs_list (opens the image root), then finish and upscale."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def setUp(self) -> None:
        import tests.backend.test_comfyui_provider as provider_tests

        api = self.api
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.home = base / "hermes-home"
        self.root = base / "approved"
        self.out = self.root / "out"
        self.out.mkdir(parents=True)
        approve_for_test(self, api, str(self.root))
        local = base / "localappdata"
        local.mkdir()
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(local)})
        env.start()
        self.addCleanup(env.stop)
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        self.patch(api, "_active_hermes_home", return_value=self.home)
        self.patch(composition, "_active_hermes_home", return_value=self.home)
        # No image root was ever opened in this process; the jobs list opens it.
        self.patch(api, "_IMAGE_FILM_ROOT", new=None)
        self.addCleanup(lambda: api._IMAGE_FILM_ROOT is not None and api._IMAGE_FILM_ROOT.close())
        # The ledger where the plugin keeps it, so the private records live where they live in production.
        self.store = api._comfy_job_store_module.JobStore(self.home / "plugin-data" / "film-suite" / "generation-jobs.sqlite3")
        api._comfy_job_store = self.store
        self.addCleanup(setattr, api, "_comfy_job_store", None)
        self.addCleanup(setattr, api, "_private_operations", None)
        self.addCleanup(setattr, api, "_private_operations_store_marker", None)
        api._private_operations = None
        api._private_operations_store_marker = None
        # No engine: a fake ComfyUI client records what would leave; uploads are recorded, never sent.
        self.client = provider_tests.LifecycleFakeClient()
        self.patch(api._comfy_client_module, "ComfyUIClient", return_value=self.client)

        async def ready(**kwargs):
            manifest = kwargs["manifest"]
            return api.generation.StaticHealth(provider_id="comfyui-local", target_id=manifest["id"], state="ready_static",
                                               checks={n: True for n in api.generation.contract.STATIC_HEALTH_CHECKS},
                                               inference_tested=False)

        self.patch(api, "_comfy_static_health", side_effect=ready)
        self.patch(api, "_h3_facts_root", return_value=base / "facts")
        api._h3x_upload = lambda data, name: f"studio-h3/staged/{name}"
        self.addCleanup(setattr, api, "_h3x_upload", None)
        api._h3x_release = lambda paths: list(paths)
        self.addCleanup(setattr, api, "_h3x_release", None)
        self.patch(api._vsr_module, "upload_temp", side_effect=lambda data, name, **_kw: name)

        async def ram():
            return 64 * 1024 ** 3

        self.patch(api, "_vsr_ram_free", side_effect=ram)
        self.handlers = load_tools().handlers_for(api)
        self.addCleanup(api._vq_stop)

    def _clip_bytes(self) -> bytes:
        clip = self.root / "source.mp4"
        subprocess.run([str(ffmpeg_path()), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=960x544:r=24",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-frames:v", "24", "-shortest", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)], check=True, timeout=120)
        data = clip.read_bytes()
        clip.unlink()
        return data

    def _first_take(self) -> str:
        """A finished local H3 take made by the backend's own private operations, before any image call."""
        api, store = self.api, self.store
        job = "studio:" + "c" * 32
        request_json = json.dumps({"schema": "studio.generation-request/1", "client_request_id": "cr-first-take",
                                   "provider_id": "comfyui-local", "target_id": TARGET, "args": {"prompt": "a kite"},
                                   "approved_roots": []}, sort_keys=True, separators=(",", ":"))
        request_hash = hashlib.sha256(request_json.encode()).hexdigest()
        ops = api._private_ops()
        prepared = ops.prepare(studio_job_id=job, client_request_id="cr-first-take", provider_id="comfyui-local",
                               target_id=TARGET, project_id=None, destination=self.out, requested_basename="take.mp4",
                               request_hash=request_hash)
        row = store.create_or_get_v4(studio_job_id=job, client_request_id="cr-first-take", provider_id="comfyui-local",
                                     target_id=TARGET, project_id=None, request_json=request_json, request_hash=request_hash,
                                     destination_identity=prepared.destination_identity, requested_basename="take.mp4")
        handle = ops.mark_ledgered(prepared, row)
        store.bind_provider_job(studio_job_id=job, provider_job_id="prompt-1", expected_project_id=None)
        data = self._clip_bytes()
        published = _deliver(ops, handle, row, data)
        updated = store.complete_v4_delivery(studio_job_id=job, expected_project_id=None,
                                             published_identity=published.published_identity,
                                             output_sha256=published.output_sha256, output_bytes=published.output_bytes)
        ops.finalize_ready_receipt(handle, published, updated)
        # The take's continuation sidecar, as the engine writes it beside the mp4.
        meta = {"format": "mctx_v1", "self_id": hashlib.sha256(data).hexdigest(), "parent_id": "", "relation": "", "pins": "[]",
                "delivered_frames": "24", "raw_frames": "24", "pinned_head_frames": "0", "pinned_tail_frames": "0",
                "parent_join_frame": "0", "width": "960", "height": "544", "fps": "24"}
        body = json.dumps({"__metadata__": meta, "video": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (self.out / "take.mctx.safetensors").write_bytes(struct.pack("<Q", len(body)) + body + b"\x00" * 4)
        return job

    def test_jobs_list_keeps_the_take_readable_and_finish_and_upscale_pass_the_record_step(self) -> None:
        api = self.api
        job = self._first_take()
        key_before = _key_path(self.home).read_bytes()
        self.assertFalse((self.home / "film-suite" / "receipt-key" / "enrollment-v1.json").exists(), "a fresh profile")

        out = json.loads(asyncio.run(self.handlers["continuo_jobs_list"]({"schema": "studio.jobs-list/1",
                                                                          "owner_scope": "film_owner:scratch"})))

        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["sources"]["image"], "ok", out)
        listed = [j for j in out["data"]["jobs"] if j.get("job_id") == job]
        self.assertEqual([(j["module"], j["state"]) for j in listed], [("shoot", "done")], out)
        self.assertTrue((self.home / "film-suite" / "receipt-key" / "enrollment-v1.json").exists(), "the image side enrolled")
        self.assertEqual(_key_path(self.home).read_bytes(), key_before, "enrollment kept the key that signs the take")

        # The next process (a restart, or Hermes' own): a new private-operations service from the key on disk.
        api._private_operations = None
        api._private_operations_store_marker = None
        row = api._read_ledger_row(job)
        ops = api._private_ops()
        self.assertEqual(Path(ops.saved_path_for_receipt(ops.load_for_job(row))), self.out / "take.mp4")

        finish = asyncio.run(api.h3_take_finish(api.H3TakeFinishRequest(
            client_request_id="cr-finish", studio_job_id=job, save_to=str(self.out), requested_basename="finished.mp4",
            approved_roots=[str(self.root)], upscale=True)))
        self.assertIn("details", finish, finish)
        upscale = asyncio.run(api.video_take_upscale(api.VideoUpscaleRequest(
            client_request_id="cr-upscale", studio_job_id=job, save_to=str(self.out), requested_basename="up.mp4",
            approved_roots=[str(self.root)])))
        self.assertIn("details", upscale, upscale)
        # The finish went to the (fake) engine; the upscale read its source and waits in the local video line behind it
        # (one engine job at a time). Both passed the record step that answered "The take's file cannot be read".
        self.assertEqual(len(self.client.submit_bodies), 1)
        self.assertEqual((upscale["details"]["target_id"], upscale["details"]["status"], upscale["details"]["position"]),
                         ("relayvsr-video-upscale-v1", "waiting", 1), upscale)


def _change_time(path: Path) -> int:
    """NTFS change time, the value Hermes' file watcher sees; Python's stat does not carry it on Windows."""
    import ctypes
    import msvcrt

    info = (ctypes.c_longlong * 5)()  # FILE_BASIC_INFO: creation, access, write, change, attributes
    with path.open("rb") as handle:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileInformationByHandleEx.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        if not kernel32.GetFileInformationByHandleEx(msvcrt.get_osfhandle(handle.fileno()), 0, info, ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
    return info[3]


# What the page asks for while it opens, then the click on Sample film, against the real routes of a process of its own.
_FIRST_OPEN = """
import json, sys
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.backend.helpers import load_repository_plugin_api
app = FastAPI()
app.include_router(load_repository_plugin_api().router)
client = TestClient(app)
answers = {
    "recent": client.get("/projects/recent"),
    "feed": client.post("/media/feed", json={"schema": "studio.media-feed/1", "owner_scope": "film_owner:scratch"}),
    "sample": client.post("/projects/sample/open", json={"parent": sys.argv[1]}),
}
print("ANSWERS " + json.dumps({name: [answer.status_code, answer.json()] for name, answer in answers.items()}))
"""


@unittest.skipUnless(os.name == "nt", "Windows passes a folder's rights on to every file below it")
class FirstOpenLeavesTheHomeAloneTests(unittest.TestCase):
    """Continuo makes its private folders in a fresh Hermes home and touches no file of anybody else in it.

    Hermes loads a plugin again as soon as its plugin.js changes, the change time alone is enough. When the first page
    call made the whole home private file by file, the page was loaded again under the artist's first click: Sample film
    was copied and never opened. Each way in gets a home of its own, because the first one settles the rights for all.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.home = self.base / "hermes-home"
        self.others = [self.home / "desktop-plugins" / "film-suite" / "plugin.js", self.home / "cache" / "a.bin",
                       self.home / "plugin-data" / "another-plugin" / "keep.bin"]
        for file in self.others:
            file.parent.mkdir(parents=True)
            file.write_bytes(b"keep")
        self.before = [_change_time(file) for file in self.others]

    def assert_private_and_untouched(self) -> None:
        boundary = _enrollment().path_boundary
        for folder in (self.home, self.home / "plugin-data", self.home / "plugin-data" / "film-suite"):
            self.assertTrue(boundary._verify_private_windows_acl(folder), f"{folder.name} is private")
        changed = [file.relative_to(self.home).as_posix() for file, was in zip(self.others, self.before) if _change_time(file) != was]
        self.assertEqual(changed, [], "files that are not Continuo's were rewritten")

    def test_the_identity_key(self) -> None:
        load_repository_plugin_api()
        _enrollment().path_boundary.profile_identity_key(self.home)
        self.assert_private_and_untouched()

    def test_the_receipt_key_enrollment(self) -> None:
        load_repository_plugin_api()
        _enrollment().ReceiptKeyEnrollment.open(self.home)
        self.assert_private_and_untouched()

    def test_the_recent_projects(self) -> None:
        load_repository_plugin_api()
        store = importlib.import_module(own_name("film_suite_studio_core") + ".project_store").RecentProjectStore(self.home)
        store.plugin_data_dir.mkdir(parents=True, exist_ok=True)
        store._ensure_private_space()
        self.assert_private_and_untouched()

    def test_the_page_opens_and_sample_film_is_clicked(self) -> None:
        env = {**os.environ, "HERMES_HOME": str(self.home), "LOCALAPPDATA": str(self.base / "local"),
               "FFMPEG_PATH": str(ffmpeg_path()), "FILM_SUITE_COMFY_NO_PROBE": "1", "PYTHONIOENCODING": "utf-8"}
        (self.base / "local").mkdir()
        run = subprocess.run([sys.executable, "-c", _FIRST_OPEN, str(self.base / "films")], cwd=repository_root(), env=env,
                             capture_output=True, text=True, encoding="utf-8", timeout=180)
        line = next((text for text in run.stdout.splitlines() if text.startswith("ANSWERS ")), None)
        self.assertIsNotNone(line, run.stdout[-2000:] + run.stderr[-2000:])
        answers = json.loads(line[len("ANSWERS "):])
        self.assertEqual([status for status, _body in answers.values()], [200, 200, 200], answers)
        self.assertEqual(answers["feed"][1]["sources"]["image"], "ok", answers["feed"])
        self.assertNotIn("error", answers["sample"][1], answers["sample"])
        load_repository_plugin_api()
        self.assert_private_and_untouched()


if __name__ == "__main__":
    unittest.main()
