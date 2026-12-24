"""Work a request hands to a thread of its own stays in the request's Hermes profile. Desktop serves a named profile
through a task override; a thread without it reads the process's own home, and the backend that is open for the named
profile refuses that (409 backend_profile_mismatch)."""
from __future__ import annotations

import asyncio
import threading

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
