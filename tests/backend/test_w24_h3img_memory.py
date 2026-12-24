"""w24-h3img item 4: P-H3-Image refuses by name before queueing when the machine cannot hold it.

Reference: the video upscaler's memory guard (video_upscale.check_memory, refused before the ledger with
``vsr_memory``). Measured on an RTX 5090: 4, 8, 12 and 16 MP all rendered, nvidia-smi peak 29.6-29.8 GB.
"""
import asyncio
import importlib.util
import pytest

from tests.backend.helpers import repository_root, own_name

GEN = repository_root() / "backend/film-suite/dashboard/generation"
GB = 1024 ** 3


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("w24_h3img_mem", GEN / "p_h3_image_workflow_adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stats(vram_gb, ram_free_gb):
    return {"system": {"ram_free": int(ram_free_gb * GB)}, "devices": [{"vram_total": int(vram_gb * GB), "vram_free": 0}]}


def test_the_measured_5090_fits_at_every_size(mod):
    for mp in (1.0, 4.0, 8.0, 16.0):
        mod.check_memory(stats(31.84, 18.3), mp)  # the artist's machine (34190458880 B; 18.3 GB RAM free)
        mod.check_memory(stats(31.84, 0.0), mp)   # weights 29.1 GB + 2.5 GB working set fit its graphics memory alone


def test_a_smaller_machine_is_refused_by_name(mod):
    with pytest.raises(mod.MemoryRefusal) as caught:
        mod.check_memory(stats(24.0, 6.0), 8.0)
    assert caught.value.reason_code == "p_h3_memory"
    text = str(caught.value)
    assert text.startswith("P-H3-Image at 8 MP needs 31.6 GB")
    assert "24.0 GB graphics memory" in text and "2.0 GB free" in text
    mod.check_memory(stats(24.0, 12.0), 8.0)  # the same card with RAM to stream into fits


def test_unreadable_stats_never_refuse(mod):
    for value in (None, {}, {"system": {}}, {"devices": [], "system": {"ram_free": 1}}):
        mod.check_memory(value, 8.0)


def test_workflow_submit_refuses_before_the_ledger():
    """Through the real route on the shared offline scene (test_image_edit.RouteTests): a 16 GB card is refused by name."""
    from unittest import mock

    from tests.backend import test_image_edit as support

    async def run():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            client = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")

            async def small_machine(self):
                return stats(16.0, 4.0)

            with mock.patch.object(client.ComfyUIClient, "system_stats", small_machine, create=True):
                body = {"schema": "studio.image-workflow-request/1", "owner_scope": "film_owner:scratch",
                        "operation_id": "imgop_" + "a" * 32, "target_id": "p-h3-image-lora-t2i-v1", "prompt": "A red boat.",
                        "controls": {"megapixels": 8.0}, "references": []}
                answer = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            return answer, list(scene.engine.submits)
        finally:
            await scene.asyncTearDown()

    answer, submits = asyncio.run(run())
    assert answer.status_code == 409, answer.text
    error = answer.json()["error"]
    assert error["code"] == "p_h3_memory" and error["message"].startswith("P-H3-Image at 8 MP needs")
    assert submits == []
