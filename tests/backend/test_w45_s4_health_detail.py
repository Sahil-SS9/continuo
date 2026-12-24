"""Lane w45-s4 item 5: ``/generation/health`` state ``unverified_runtime`` names which version is not listed and what is.

Seen by the release run (w45-s3 finding 4): an engine whose ``/system_stats`` lacked the frontend or templates version
answered only ``unverified_runtime`` (reason_code, no detail); the run flagged it as a refusal without cause. Never
contacts ComfyUI (a stand-in client answers ``/system_stats`` and ``/features``).
"""
from __future__ import annotations

import asyncio
import importlib
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api, own_name


class Stats:
    def __init__(self, system):
        self.system = system

    async def system_stats(self):
        return {"system": dict(self.system)}

    async def features(self):
        return {}

    async def object_info(self, name):  # never reached: the runtime stage answers first
        raise AssertionError("no class is asked on an unverified runtime")


@pytest.fixture
def api():
    return load_repository_plugin_api()


def health(api, client, target_id="minimax-h3-t2v"):
    with mock.patch.object(api._comfy_client_module, "ComfyUIClient", return_value=client):
        return asyncio.run(api.generation_health(api.GenerationHealthRequest(provider_id="comfyui-local", target_id=target_id)))


def test_unreported_versions_are_named_with_what_is_listed(api):
    out = health(api, Stats({"comfyui_version": "0.45.0"}))
    assert out["state"] == "unverified_runtime", out
    facts = out["runtime_facts"]
    assert facts["reported"] == {"comfyui_version": "0.45.0"}
    assert facts["not_reported"] == ["required_frontend_version", "installed_templates_version", "required_templates_version"]
    assert facts["listed"]["frontend_versions"], "what is listed for the model is named"
    reason = out["reason"]
    assert reason.startswith("ComfyUI 0.45.0 reports no frontend version, no installed templates version, no required templates version")
    assert "listed for minimax-h3-t2v: frontend " in reason


def test_an_unlisted_version_on_an_exact_policy_is_named(api):
    policy = importlib.import_module(own_name("film_suite_generation") + ".runtime_policy")
    manifest = {"id": "x-target", "runtime_compatibility": {"policy": policy.EXACT_TESTED, "comfyui_versions": ["0.41.0"],
                                                            "frontend_versions": ["1.28.6"], "workflow_templates_versions": ["0.1.95"]}}
    stats = {"system": {"comfyui_version": "0.45.0", "required_frontend_version": "1.28.6",
                        "installed_templates_version": "0.1.95", "required_templates_version": "0.1.95"}}
    facts, sentence = policy.unverified_facts(manifest, stats)
    assert facts["unlisted"] == ["comfyui_version"]
    assert sentence == "ComfyUI 0.45.0 is not listed for x-target (listed: ComfyUI 0.41.0)"


def test_video_targets_answer_after_the_generation_package_was_unloaded(api):
    """The base's GenerationCatalogHealthRouteTests failed with ModuleNotFoundError film_suite_generation: the image
    readiness import of /generation/health ran before the video registry and needed the package loaded."""
    import sys
    for name in [n for n in sys.modules if n == own_name("film_suite_generation") or n.startswith(own_name("film_suite_generation") + ".")]:
        sys.modules.pop(name)
    out = health(api, Stats({"comfyui_version": "0.45.0"}))
    assert out["state"] == "unverified_runtime" and out.get("reason"), out
