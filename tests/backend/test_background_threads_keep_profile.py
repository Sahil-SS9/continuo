"""Work a request hands to a thread of its own stays in the request's Hermes profile. Desktop serves a named profile
through a task override; a thread without it reads the process's own home, and the backend that is open for the named
profile refuses that (409 backend_profile_mismatch)."""
from __future__ import annotations

import ast
import asyncio
import threading
from pathlib import Path

import pytest

from tests.backend.helpers import load_repository_plugin_api


@pytest.fixture
def named_profile(tmp_path, monkeypatch):
    """A facade bound to a named profile while the process's own home is another one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "process"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    api = load_repository_plugin_api()
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = tmp_path / "named"
    home.mkdir()
    token = set_hermes_home_override(str(home))
    try:
        api._require_backend_profile()
        yield api, home.resolve()
    finally:
        reset_hermes_home_override(token)


def test_a_preview_drawn_on_the_preview_thread_keeps_the_profile(named_profile, monkeypatch):
    api, home = named_profile
    seen = []
    monkeypatch.setattr(api, "_thumb_known", lambda *a: "a" * 64)
    monkeypatch.setattr(api, "_thumb_picture_jpeg", lambda *a: seen.append(api._require_backend_profile()) or b"jpeg")
    _key, render, _check = api._thumb_take_source("film_owner:scratch", "imgjob_" + "a" * 32, 320)
    answer = []
    worker = threading.Thread(target=lambda: answer.append(render()))  # as the thumbnail cache draws it
    worker.start()
    worker.join(30)
    assert answer == [b"jpeg"] and seen == [home]


def test_a_place_job_finished_off_the_loop_keeps_the_profile(named_profile, monkeypatch):
    api, home = named_profile
    seen = []
    monkeypatch.setattr(api, "_timeline_place_jobs_published",
                        lambda *a: seen.append(api._require_backend_profile()))

    async def publish() -> None:
        api._timeline_place_jobs_after_image([("imgjob_" + "a" * 32, "ready", "published")], "film_owner:project")
        await asyncio.gather(*api._TIMELINE_PLACE_JOB_PENDING)

    asyncio.run(publish())
    assert seen == [home]


def test_a_request_starts_its_background_work_in_its_profile(named_profile):
    api, home = named_profile
    seen, ended = [], threading.Event()

    def work(first, second) -> None:
        try:
            seen.append((first, second, api._require_backend_profile(), api._active_hermes_home().resolve()))
        finally:
            ended.set()

    api._profile_thread(work, ("a", "b"))
    assert ended.wait(30) and seen == [("a", "b", home, home)]


def test_a_subscription_picture_is_asked_for_in_the_profile(named_profile, monkeypatch):
    api, home = named_profile
    provider = __import__("importlib").import_module(api._GENERATION_PACKAGE_NAME + ".paid.subscription_image_provider")
    runtime = object.__new__(provider.SubscriptionImageRuntime)
    target = next(iter(provider.TARGETS))
    runtime.jobs = type("Jobs", (), {"get_job": staticmethod(lambda _id: {
        "request_snapshot_sha256": "s", "provider": {"client_request_id": "c"}})})()
    runtime.runs, runtime.tasks, seen = {}, {}, []
    monkeypatch.setattr(runtime, "_load", lambda _id: None, raising=False)
    monkeypatch.setattr(runtime, "_run", lambda *_a: seen.append(api._active_hermes_home().resolve()), raising=False)

    async def submit() -> None:
        answer = await runtime.submit(image_producer_job_id="imgjob_" + "a" * 32, request_snapshot={"target_id": target},
                                      client_request_id="c", request_snapshot_sha256="s")
        assert answer["kind"] == "accepted"
        await asyncio.gather(*runtime.tasks.values())

    asyncio.run(submit())
    assert seen == [home]


# Threads that read nothing of a profile: the work is handed over complete, or carries its own context.
_WITHOUT_PROFILE = {
    "generation/comfyui_preview.py": "runs its reader in a context it copied",
    "generation/model_fetch.py": "one HTTP request",
    "generation/style_boards.py": "draws thumbnails from given files",
    "routes/generation/model_sources_1.py": "hashes one given file",
    "routes/generation/video_line_worker_1.py": "file reads of a step that has the context",
    "studio_core/os_trash.py": "moves given files",
    "thumb_cache/__init__.py": "draws with a render function that carries the context",
    "timeline_export/ffmpeg_run.py": "reads the pipes of one ffmpeg",
}


def test_every_background_start_keeps_the_profile_or_is_listed():
    root = Path(__file__).resolve().parents[2] / "backend" / "film-suite"
    starts = {"Thread", "Timer", "ThreadPoolExecutor", "start_new_thread", "run_in_executor"}
    bare = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = getattr(getattr(node, "func", None), "attr", getattr(getattr(node, "func", None), "id", None))
            if isinstance(node, ast.Call) and name in starts:
                words = ast.unparse(node)
                if "_profile_context()" not in words and "copy_context()" not in words:
                    bare.add(path.relative_to(root).as_posix().removeprefix("dashboard/"))
    assert bare == set(_WITHOUT_PROFILE)
