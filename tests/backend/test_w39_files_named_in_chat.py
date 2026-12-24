"""Lane w39-skill item 7 (tester report): a file the artist names in chat.

Fact under test (no code change): a project's own ``<project>/media`` folder is one of its approved folders as soon as
it exists (``routes/projects/settings_1.py`` ``_manifest_roots_of`` / ``_timeline_footage_roots`` /
``_project_media_existing``; ``routes/shared/paths_1.py`` ``_request_roots_narrowed``). So a picture, a video and a
sound file that the agent COPIES there with its own file tools are listed by ``continuo_media_list`` and accepted by
``continuo_image_import``, ``continuo_timeline_footage_add``, ``continuo_timeline_audio_add`` and
``continuo_music_open`` as Hermes, with no folder approval. The same file left where it was (a folder the artist did
not approve) stays refused: the folder rule is unchanged. The skill text names both rules.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import shutil
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name
from tests.backend.test_agent_route_tools import load_tools


@pytest.fixture
def env(tmp_path):
    api = load_repository_plugin_api()
    ffmpeg = str(api.FFMPEG_PATH)
    home = tmp_path / "home"
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    downloads = tmp_path / "Downloads"  # the artist's own folder, never approved
    downloads.mkdir()
    Image.fromarray(np.full((96, 160, 3), 120, np.uint8)).save(downloads / "harbour still.png")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=24",
                    "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(downloads / "phone clip.mp4")],
                   check=True, capture_output=True, timeout=120)
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=f=440:sample_rate=44100:d=3", "-ac", "1", str(downloads / "room tone.wav")],
                   check=True, capture_output=True, timeout=120)
    directory = tmp_path / "project"
    directory.mkdir()
    patches = [mock.patch.object(api, "_active_hermes_home", return_value=home),
               mock.patch.object(composition, "_active_hermes_home", return_value=home)]
    for p in patches:
        p.start()
    root = composition.ImageFilmCompositionRoot.open()
    store = api.studio_core.RecentProjectStore(hermes_home=home)
    created = store.create_project(directory, name="Harbour")  # a new project: no approved folder at all
    pid = created["project"]["project_id"]
    assert created["project"].get("approved_roots", []) == []
    root.open_project(directory, expected_project_id=pid)
    more = [mock.patch.object(api, "_IMAGE_FILM_ROOT", root),
            mock.patch.object(api, "_recent_project_store_factory", return_value=store),
            mock.patch.object(api, "_project_store_factory", return_value=store.project_store)]
    for p in more:
        p.start()
    handlers = load_tools().handlers_for(api)  # the agent's own dispatch: the caller is "hermes"

    def call(tool, /, **args):
        return json.loads(asyncio.run(handlers[tool](args)))

    yield {"api": api, "call": call, "pid": pid, "directory": directory, "downloads": downloads}
    for p in reversed(more):
        p.stop()
    root.close()
    for p in reversed(patches):
        p.stop()


def _media(env) -> Path:
    folder = env["directory"] / "media"
    folder.mkdir(exist_ok=True)
    return folder


def test_files_left_in_an_unapproved_folder_stay_refused(env):
    ref = {"project_id": env["pid"]}
    d = env["downloads"]
    image = env["call"]("continuo_image_import", schema="studio.image-import-request/1", owner_scope=f"film_owner:{env['pid']}",
                        operation_id="imgop_" + "1" * 32, path=str(d / "harbour still.png"), approved_roots=[str(d)], project_ref=ref)
    assert image["ok"] is False and image["data"]["reason_code"] == "folder_not_approved", image
    footage = env["call"]("continuo_timeline_footage_add", project_ref=ref, paths=[str(d / "phone clip.mp4")])
    assert footage["data"]["footage"] == [] and footage["data"]["errors"][0]["code"] == "outside_roots", footage
    audio = env["call"]("continuo_timeline_audio_add", project_ref=ref, paths=[str(d / "room tone.wav")])
    assert audio["data"]["audio"] == [] and audio["data"]["errors"][0]["code"] == "outside_roots", audio
    song = env["call"]("continuo_music_open", path=str(d / "room tone.wav"), project_ref=ref)
    assert song["ok"] is False and song["data"]["reason_code"] == "folder_not_approved", song
    listed = env["call"]("continuo_media_list", project_ref=ref)
    assert not {a["name"] for a in listed["data"].get("assets", [])} & {"harbour still.png", "phone clip.mp4", "room tone.wav"}

def test_files_copied_into_the_project_media_folder_are_accepted_without_approval(env):
    ref = {"project_id": env["pid"]}
    media = _media(env)
    for name in ("harbour still.png", "phone clip.mp4", "room tone.wav"):
        shutil.copy2(env["downloads"] / name, media / name)

    listed = env["call"]("continuo_media_list", project_ref=ref)
    assert listed["ok"] is True, listed
    names = {asset["name"] for asset in listed["data"]["assets"]}
    assert {"harbour still.png", "phone clip.mp4", "room tone.wav"} <= names, names

    image = env["call"]("continuo_image_import", schema="studio.image-import-request/1", owner_scope=f"film_owner:{env['pid']}",
                        operation_id="imgop_" + "2" * 32, path=str(media / "harbour still.png"),
                        approved_roots=[str(media)], project_ref=ref)
    assert image["ok"] is True and image["data"]["image_producer_job_id"].startswith("imgjob_"), image

    footage = env["call"]("continuo_timeline_footage_add", project_ref=ref,
                          paths=[str(media / "phone clip.mp4"), str(media / "harbour still.png")])
    assert footage["ok"] is True, footage
    refs = json.dumps(footage["data"])
    assert refs.count('"ref": "file:') >= 2 and str(media) not in refs, footage

    audio = env["call"]("continuo_timeline_audio_add", project_ref=ref, paths=[str(media / "room tone.wav")])
    assert audio["ok"] is True and '"ref": "file:' in json.dumps(audio["data"]), audio

    song = env["call"]("continuo_music_open", path=str(media / "room tone.wav"), project_ref=ref)
    assert song["ok"] is True and song["data"].get("track_sha256"), song


def test_the_skill_text_names_the_file_rule_and_keeps_the_folder_rule():
    text = (repository_root() / "backend" / "film-suite" / "skills" / "continuo" / "SKILL.md").read_text(encoding="utf-8")
    consent = text[text.index("## Consent"):]
    assert "Never approve a folder" in consent  # the folder rule stays
    assert "media" in consent and "copy" in consent.lower()  # the file rule: copy into <project>/media
    assert "never ask the artist to move" in consent.lower()
    assert "never pick a file the artist did not name" in consent.lower()
    assert "never copy a whole folder" in consent.lower()
    tools = {name: d for name, _m, _p, d in load_tools().ROUTE_TOOLS}
    assert "approve folders" in tools["continuo_image_import"] and "media" in tools["continuo_image_import"]
