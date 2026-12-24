"""VID-217: the shot chain accepts a guide clip from the project's own media/ and output/ folders.

A new project has no approved folders. Its media/ (imports, the Previz blockout clip) and output/ (takes) are
folders of the project for every reader, so the chain's guide check, the stored-guide read (still pull, measure),
the support body and the submit body all use them. A clip outside those folders is still refused.
"""
from __future__ import annotations

import asyncio
import importlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_agent_route_tools import load_tools
from tests.backend.test_chain_document import REF, STEP_ARGS, grey_clip


@pytest.fixture
def bare(tmp_path):
    """A project made with no approved folder at all, its media/ holding a 130-frame clip."""
    api = load_repository_plugin_api()
    home = tmp_path / "home"
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    directory = tmp_path / "project"
    directory.mkdir()
    patches = [mock.patch.object(api, "_active_hermes_home", return_value=home),
               mock.patch.object(composition, "_active_hermes_home", return_value=home)]
    for p in patches:
        p.start()
    root = composition.ImageFilmCompositionRoot.open()
    holder = SimpleNamespace(store=api.studio_core.RecentProjectStore(hermes_home=home))
    created = holder.store.create_project(directory, name="Bare", approved_roots=[])
    pid = created["project"]["project_id"]
    assert holder.store.project_store.read_project(directory, expected_project_id=pid)["approved_roots"] == []
    root.open_project(directory, expected_project_id=pid)
    more = [mock.patch.object(api, "_IMAGE_FILM_ROOT", root),
            mock.patch.object(api, "_recent_project_store_factory", side_effect=lambda: holder.store),
            mock.patch.object(api, "_project_store_factory", side_effect=lambda: holder.store.project_store)]
    for p in more:
        p.start()
    handlers = load_tools().handlers_for(api)

    def raw(tool, /, **args):
        args.setdefault("project_ref", {"project_id": pid})
        return json.loads(asyncio.run(handlers[tool](args)))

    media = directory / "media"
    media.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    yield SimpleNamespace(api=api, pid=pid, raw=raw, directory=directory, media=media, outside=outside,
                          clip=grey_clip(media / "blockout.mp4", 130), stray=grey_clip(outside / "stray.mp4", 130))
    for p in reversed(more):
        p.stop()
    root.close()
    for p in reversed(patches):
        p.stop()


def _apply(bare, ops, chain_id=None, revision=0):
    return bare.raw("continuo_chain_apply", chain_id=chain_id, expected_revision=revision, by="hermes", ops=ops)


def test_a_guide_in_the_projects_media_folder_is_accepted_without_approved_folders(bare):
    out = _apply(bare, [{"op": "create", "label": "Blockout"},
                        {"op": "set_guide", "path": str(bare.clip), "approved_roots": []},
                        {"op": "add_mark", "frame": 0, "label": "Start"},
                        {"op": "set_step", "target_id": REF, "args": STEP_ARGS}])
    assert out["ok"], out
    chain = out["data"]["chain"]
    assert chain["guide"]["frames"] == 130 and chain["marks"][0]["picture"]["path"]
    plan = bare.raw("continuo_chain_plan", chain_id=chain["chain_id"])
    assert plan["ok"], plan
    support = plan["data"]["support"]
    assert not any("no approved folders" in r for r in support["reasons"]), support
    assert support["supported"] is True, support
    roots = plan["data"]["submit_args"]["approved_roots"]
    assert str(bare.media) in roots and str(bare.directory / "output") in roots, roots
    assert plan["data"]["submit_args"]["args"]["control_video"] == str(bare.clip)


def test_measure_reads_the_stored_guide_from_media(bare):
    chain = _apply(bare, [{"op": "create", "label": "Measure"},
                          {"op": "set_guide", "path": str(bare.clip), "approved_roots": []}])
    assert chain["ok"], chain
    cid = chain["data"]["chain"]["chain_id"]
    store = bare.api._project_store_factory()
    bare.api._chain_record_take(store, str(bare.directory), bare.pid, cid, "studio:w49-take-01", by="artist")
    measured = []

    def fake_measure(file):
        measured.append(str(file))
        return {"zoom": 1.0, "tx": 0.0, "ty": 0.0, "rot_deg": 0.0, "inliers": 1.0}

    flow = SimpleNamespace(result=lambda guide, shot: {"schema": "studio.camera-flow/1", "guide": guide, "take": shot})
    with mock.patch.object(bare.api, "_camera_measure", side_effect=fake_measure), \
            mock.patch.object(bare.api, "_camera_flow", return_value=flow), \
            mock.patch.object(bare.api, "_camera_take_file", return_value=bare.clip):
        out = bare.raw("continuo_chain_measure", chain_id=cid, studio_job_id="studio:w49-take-01")
    assert out["ok"], out
    assert measured[0] == str(bare.clip)


def test_a_clip_outside_media_and_output_is_still_refused(bare):
    for roots in ([], [str(bare.outside)]):  # a sent folder only narrows; it never adds a folder
        out = _apply(bare, [{"op": "create", "label": "Stray"},
                            {"op": "set_guide", "path": str(bare.stray), "approved_roots": roots}])
        assert out["ok"] is False and out["data"]["error"]["code"] == "guide_unreadable", out
