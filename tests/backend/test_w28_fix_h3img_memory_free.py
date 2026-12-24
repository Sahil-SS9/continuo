"""w28-fix item 3 (P2 IMG-220): P-H3-Image when memory is tight.

Maintainer window: the first Generate failed in ComfyUI with ``SamplerCustomAdvanced RuntimeError
hostbuf_file_reader_read failed`` (the model prefetch) while the GPU still held the previous model (26 GB) and RAM was
10/62 GB free; after ``POST /free`` the same click worked; Image showed only "execution_failed".
- The prefetch failure is named ``out_of_memory`` (comfy_failure.py), never ``execution_failed``.
- Before a P-H3-Image run, when the GPU already holds another model, ComfyUI is freed through the one existing helper
  (timeline_export/rife_comfy.free_when_idle: /free only while ComfyUI's queue is empty, the artist's work is never
  touched). Video has no free-before-run helper of its own; Deliver's RIFE pass owns this one.
No real ComfyUI is contacted: the helper is replaced and the engine is the shared offline scene.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
from unittest import mock

from tests.backend.helpers import repository_root, own_name

GEN = repository_root() / "backend/film-suite/dashboard/generation"
GB = 1024 ** 3


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_prefetch_failure_is_out_of_memory():
    failure = _load("w28_fix_comfy_failure", GEN / "comfy_failure.py")
    entry = {"status": {"status_str": "error", "messages": [["execution_error", {
        "node_type": "SamplerCustomAdvanced", "exception_type": "RuntimeError",
        "exception_message": "hostbuf_file_reader_read failed: 5"}]]}}
    assert failure.failure_reason(entry) == "out_of_memory"


def test_free_first_only_when_another_model_holds_the_gpu():
    adapter = _load("w28_fix_h3img_adapter2", GEN / "p_h3_image_workflow_adapter.py")
    held = {"system": {"ram_free": 10 * GB}, "devices": [{"vram_total": 32 * GB, "vram_free": 6 * GB}]}
    idle = {"system": {"ram_free": 50 * GB}, "devices": [{"vram_total": 32 * GB, "vram_free": 31 * GB}]}
    assert adapter.free_first(held) is True
    assert adapter.free_first(idle) is False
    assert adapter.free_first(None) is False and adapter.free_first({}) is False


def _submit(stats):
    from tests.backend import test_image_edit as support

    async def run():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            client = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")

            async def machine(self):
                return stats
            api = scene.api
            api._timeline_export_package()
            rife = importlib.import_module(api._TIMELINE_EXPORT_PACKAGE_NAME + ".rife_comfy")
            freed = mock.Mock(return_value=True)
            with mock.patch.object(client.ComfyUIClient, "system_stats", machine, create=True), mock.patch.object(rife, "free_when_idle", freed):
                body = {"schema": "studio.image-workflow-request/1", "owner_scope": "film_owner:scratch",
                        "operation_id": "imgop_" + "e" * 32, "target_id": "p-h3-image-lora-t2i-v1", "prompt": "A red boat.",
                        "controls": {}, "references": []}
                answer = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            return answer, freed.call_count
        finally:
            await scene.asyncTearDown()
    return asyncio.run(run())


def test_submit_frees_comfyui_first_when_the_gpu_holds_another_model():
    _answer, calls = _submit({"system": {"ram_free": 10 * GB}, "devices": [{"vram_total": 32 * GB, "vram_free": 6 * GB}]})
    assert calls == 1


def test_submit_leaves_comfyui_alone_when_the_gpu_is_free():
    _answer, calls = _submit({"system": {"ram_free": 50 * GB}, "devices": [{"vram_total": 32 * GB, "vram_free": 31 * GB}]})
    assert calls == 0
