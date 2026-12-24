"""GPT Image through Hermes' openai-codex image provider (lane w6-gptimage). Fakes only: no test calls the real provider."""
import asyncio
import importlib
import io
import json
from pathlib import Path
from unittest import mock

import pytest
from PIL import Image

from tests.backend import test_image_edit as support
from tests.backend.helpers import repository_root, own_name

GEN = repository_root() / "backend/film-suite/dashboard/generation"
CREATE, EDIT = "gpt-image-2-create-v1", "gpt-image-2-edit-v1"


def _png(width, height, colour=(200, 40, 40)):
    out = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(out, format="PNG")
    return out.getvalue()


class FakeCodex:
    """Stands in for Hermes' registered ``openai-codex`` provider (same name, same generate() contract)."""

    name = "openai-codex"

    def __init__(self, tmp, *, available=True, error=None, size=None):
        self.tmp, self.available, self.error, self.size = Path(tmp), available, error, size
        self.calls = []

    def is_available(self):
        return self.available

    def generate(self, prompt, aspect_ratio="landscape", *, image_url=None, reference_image_urls=None, **kwargs):
        import os
        self.calls.append({"prompt": prompt, "aspect_ratio": aspect_ratio, "image_url": image_url, "refs": reference_image_urls,
                           "model": kwargs.get("model"), "env_model": os.environ.get("OPENAI_IMAGE_MODEL")})
        if not self.available:
            return {"success": False, "image": None, "error": "No Codex/ChatGPT OAuth credentials available.", "error_type": "auth_required"}
        if self.error:
            return {"success": False, "image": None, "error": self.error, "error_type": "api_error"}
        w, h = self.size or {"square": (1024, 1024), "landscape": (1536, 1024), "portrait": (1024, 1536)}[aspect_ratio]
        path = self.tmp / f"codex-{len(self.calls)}.png"
        path.write_bytes(_png(w, h))
        return {"success": True, "image": str(path), "model": kwargs.get("model"), "provider": "openai-codex",
                "size": f"{w}x{h}", "reported_size": f"{w}x{h}", "quality": "medium", "input_image_count": int(bool(image_url)) + len(reference_image_urls or [])}


def _module():
    support.Modules.load()
    return importlib.import_module(own_name("film_suite_generation") + ".paid.subscription_image_provider")


def body(target=CREATE, refs=None, controls=None, op="a"):
    return {"schema": "studio.image-workflow-request/1", "owner_scope": support.SCOPE, "operation_id": "imgop_" + op * 32,
            "target_id": target, "prompt": "A lighthouse at dusk, oil on linen.", "controls": controls or {"quality": "medium"},
            "references": refs or []}


async def _scene(action, fake):
    scene = support.RouteTests()
    await scene.asyncSetUp()
    try:
        module = importlib.import_module(own_name("film_suite_generation") + ".paid.subscription_image_provider")
        with mock.patch.object(module, "provider_resolver", lambda: fake):
            await action(scene, module)
    finally:
        await scene.asyncTearDown()


async def _settle(scene, job_id):
    coordinator = scene.root.scratch_operations().producer_coordinator()
    jobs = scene.root.scratch_operations().producer_jobs()
    runtime = coordinator.adapter.routes[jobs.get_job(job_id)["provider"]["target_id"]]
    task = runtime.tasks.get(job_id)
    if task is not None:
        await task
    status = (await scene.http.post("/projects/image-producer/status", json={"schema": support.OP_SCHEMA, "kind": "image_producer_status",
                                                                            "owner_scope": support.SCOPE, "image_producer_job_id": job_id})).json()
    # studio.recipe/1 of the take, from its ledger row and the run record (the status route itself is frozen).
    module = importlib.import_module(own_name("film_suite_generation") + ".paid.subscription_image_provider")
    status["recipe"] = module.recipe(jobs.get_job(job_id), runtime.record(job_id))
    return status


# --- catalog ------------------------------------------------------------------------------------------

def test_catalog_entry_is_its_own_provider_group_and_never_default():
    mc = importlib.import_module(own_name("film_suite_generation") + ".model_catalog") if _module() else None
    catalog = mc.load_catalog()
    family = next(f for f in catalog["families"] if f["id"] == "gpt_image")
    assert family["label"] == "GPT Image" and family["kind"] == "image"
    assert family["provider_group"] == {"id": "chatgpt-codex", "label": "ChatGPT (Codex)", "billing": "subscription"}
    assert [v["id"] for v in family["variants"]] == ["create", "edit"]
    assert catalog["families"][0]["id"] == "krea2"  # never the default family
    assert mc.IMAGE_WORKFLOW_ADAPTERS["gpt_image"] == "paid.subscription_image_provider"  # Changed by w20-cat: in generation/paid/
    raw = (GEN / "model_catalog.v1.json").read_bytes()
    assert b"\r\n" not in raw
    # append only: the catalog before this lane is a byte prefix (up to its closing family)
    # the catalog as committed at aa0b4a10, kept as a fixture so the check holds in any history (private file names
    # neutralised the same way as in the live catalog)
    old = (repository_root() / "tests" / "backend" / "fixtures" / "model_catalog" / "model_catalog.aa0b4a10.json").read_bytes()
    # Changed by w17-img073 (IMG-073, artist's rule A-3192: a prompt enhancer/upsampler is a manual checkbox, off by
    # default): that lane rewrote exactly these old bytes in place (enhancer defaults, their labels/notes and the
    # re-derived manifest pins); everything else before this lane's family is still a byte prefix.
    for before, after in (
        ("0b0da45ed26e73e8541e600b20a997f13819c5225af476056495a124d4aaa502", "53ed535bf242deee77418254bc6a1b8688b557a966db62be80b1f0ab97958029"),
        ("882de8a9922ad4faf68633cb777834e1c1e19cb00106b818438c9eeeb07dada3", "b30fb97c6b65ee3315b7b144e4a6740be0975f2093866ce20df1807960eb3e09"),
        ("32ae8f2ae133e51c80d30509d4d96e57b5173586d29125da3fe269abfb0706c0", "e72ab2ae18cc4ce58f69014a87a26f98730e36452930c02fbb50a07a150df333"),
        ("{\"id\": \"prompt_enhancer\", \"label\": \"Enhance prompt\", \"kind\": \"boolean\", \"default\": true}", "{\"id\": \"prompt_enhancer\", \"label\": \"Enhance prompt\", \"kind\": \"boolean\", \"default\": false}"),
        ("{\"id\": \"prompt_upsampler\", \"label\": \"Prompt upsampler\", \"kind\": \"boolean\", \"default\": true}", "{\"id\": \"prompt_upsampler\", \"label\": \"Enhance prompt\", \"kind\": \"boolean\", \"default\": false}"),
        ("BFL prompt upsampler as a manual switch (on by default)", "BFL prompt upsampler as a manual switch (off by default)"),
        ("Prompt upsampler is a manual switch, on by default (BFL: trained on upsampled captions)", "Prompt upsampler is a manual checkbox, off by default (artist's rule IMG-073; BFL: trained on upsampled captions)"),
        # Changed by w41-img-a (each pair names its item; strike an item = drop its pair): in-place corrections.
        # F2 "Official Turbo" applicable.
        ('"values": {"cfg": 0.0, "mu": 1.15}, "source": "Inventory 1 Krea 2 Turbo: official Turbo CFG 0, mu 1.15 (Krea 2 notes 1-3)"',
         '"values": {"cfg": 1.0}, "source": "Krea cfg 0 = ComfyUI 1.0; mu 1.15 is ComfyUI\'s fixed Krea 2 shift"'),
        # F1 Raw source in ComfyUI terms + the added "Raw, official" preset.
        ('"source": "Inventory 1 Krea 2 Raw: official ~52 steps, CFG 3.5 (Krea 2 notes 1)"}\n',
         '"source": "ComfyUI CFG 3.5 = Krea 2.5 (Krea\'s sampler uses cond + g*(cond - uncond), ComfyUI uncond + s*(cond - uncond)); the house Raw recipe, kept"},\n'
         '            {"id": "raw_official", "label": "Raw, official", "values": {"steps": 52, "cfg": 4.5}, "source": "Krea 3.5 = ComfyUI 4.5: Krea 2 README Raw recipe --steps 52 --cfg 3.5 in Krea\'s CFG (kohya musubi-tuner docs/krea2.md: guidance_scale = guidance + 1)"}\n'),
        # F15/F16 the legacy v1 row says so.
        ('"notes": ["Trained 384-768 px; at most 2 MP; negative prompt empty."]',
         '"notes": ["Legacy v1.2 LoRA, kept for reference; Identity Edit V2 is the wired edit.", "Trained 384-768 px; at most 2 MP; negative prompt empty."]'),
        # F3 Removals (Raw) selects the Raw model.
        ('"values": {"steps": 20, "cfg": 3.0, "ref_boost": 4.0, "grounding_px": 768}',
         '"values": {"model": "krea2_raw_int8_convrot.safetensors", "steps": 20, "cfg": 3.0, "ref_boost": 4.0, "grounding_px": 768}'),
        # F4 Anima official negative: re-derived pins (old pair in workflow_pin_history.v1.json).
        ('"manifest_sha256": "af497492a81939fe90eeba38e86d4d7034784ca74ee4124d5c9f50eccf5a7235", "api_sha256": "ee308c511359d4ebd8c2f707a76a44de4953436845a9dbf3c75f505d0ac359b6"',
         '"manifest_sha256": "49d9a76d0c3d0ae171bc4e6a043e3a98cbb9625a50a6ff837e87041f0a81fdb9", "api_sha256": "77ec130d7b43d228e34dd7bbb4f383fb6f456c66837f42d06a5319c021d8ae79"'),
        # Catalog notes F21, F22, F23, F24, F25 (F27 is in the gpt_image family, after this prefix).
        ('"Prompt enhancer is on by default in the artist workflow; its prompt is shown and stored."',
         '"Prompt enhancer is off by default; opt in per job; never for Relight."'),
        ('"Per-step guidance schedule (45x7 + 3x3) is not expressed."',
         '"Approximated by CFGOverride from 70 %: 3 low-CFG steps at 20, 7 at 48 (official 2 and 3)."'),
        ('"Official negative prompt is prefilled and editable."',
         '"Defect tags from the MOSS user guide are prefilled (the SFT card\'s default is empty)."'),
        ("(3-10 s best; over 20 s the pack trims to 15 s)",
         "(3-10 s best; over 20 s the pack trims to 15 s when no words are given; with words the whole clip is used (slower, worse))"),
        ('"label": "Fish Audio defaults"', '"label": "Space defaults (node)"'),
        # Changed by the release guard (BCK-250): the two voice sources lose their dated note (same packs, same graphs).
        ('"source": "Saganaki22/ComfyUI-OmniVoice-TTS 0.4.7 live 21.10.; workflows/omnivoice-clone-v1, omnivoice-design-v1"',
         '"source": "Saganaki22/ComfyUI-OmniVoice-TTS 0.4.7, read live; workflows/omnivoice-clone-v1, omnivoice-design-v1"'),
        ('"source": "PedroMarinhoDev/ComfyUI-Drama3 live 21.10.; workflows/drama3-clone-v1"',
         '"source": "PedroMarinhoDev/ComfyUI-Drama3, read live; workflows/drama3-clone-v1"'),
        # MiniMax H3 stages: the options Continuo does not offer are named.
        ('"notes": ["Shared target 1.5 MP, multiple of 32; optional LMS sharpening."]',
         '"notes": ["Shared target 1.5 MP, multiple of 32.", "Not offered by Continuo: Ref2V upscale and LMS sharpening."]'),
        ('"notes": ["needs_padding_fix", "The H3 workbench graph 0.6',
         '"notes": ["needs_padding_fix", "Not offered by Continuo: Time 2x/3x and de-rope.", "The H3 workbench graph 0.6'),
        ('"notes": ["Delivered audio is never replaced by the temporal pass."]',
         '"notes": ["Delivered audio is never replaced by the temporal pass.", "Not offered by Continuo: audio refine."]'),
    ):
        expected = 2 if "prompt_enhancer" in before else 1
        assert old.count(before.encode()) == expected, before
        old = old.replace(before.encode(), after.encode())
    assert raw.startswith(old[: -len(b"    }\n  ]\n}\n")])


def test_catalog_pins_match_the_provider_module():
    module = _module()
    mc = importlib.import_module(own_name("film_suite_generation") + ".model_catalog")
    family = next(f for f in mc.load_catalog()["families"] if f["id"] == "gpt_image")
    for variant in family["variants"]:
        wf = variant["workflow"]
        target = wf["descriptor"]["target_id"]
        assert wf["manifest_sha256"] == module.MANIFEST_SHA256[target]
        assert wf["api_sha256"] == module.API_SHA256[target]
        assert wf["descriptor"] == module.MANIFESTS[target]["descriptor"]
        assert variant["files"] == {} and variant["required_classes"] == []
    # Only the sizes the provider returns are offered.
    fmt = next(c for c in family["variants"][0]["workflow"]["descriptor"]["controls"] if c["id"] == "aspect_ratio")
    assert fmt["options"] == ["Landscape 1536×1024"] and fmt["default"] == "Landscape 1536×1024"  # the size it really returned
    assert module.SIZES == {"square": (1024, 1024), "landscape": (1536, 1024), "portrait": (1024, 1536)}


@pytest.mark.parametrize("connected", [True, False])
def test_not_connected_row_stays_visible_with_its_reason(connected, tmp_path):
    module = _module()
    mc = importlib.import_module(own_name("film_suite_generation") + ".model_catalog")
    fake = FakeCodex(tmp_path, available=connected)
    with mock.patch.object(module, "provider_resolver", lambda: fake):
        public = mc.public_catalog(mc.load_catalog(), {}, None, "now", subscription=module.connection_state())
    family = next(f for f in public["families"] if f["id"] == "gpt_image")
    assert family["provider_group"] == {"id": "chatgpt-codex", "label": "ChatGPT (Codex)", "billing": "subscription", "connected": connected}
    for variant in family["variants"]:
        assert variant["evidence"]["availability"] == ("runnable" if connected else "unavailable")
        assert variant["evidence"]["reason"] == ("Connected" if connected else "Not connected")
        assert variant["workflow"]["availability"] == variant["evidence"]["availability"]
        assert bool(variant["suite_targets"]) is connected
        assert variant["workflow"]["run"]["batch"] == {"min": 1, "max": 1, "seed": "none"}
        assert variant["workflow"]["run"]["loras"]["available"] is False
    assert fake.calls == []  # reading the catalog never makes a picture


def test_without_provider_registered_it_is_not_connected():
    module = _module()
    with mock.patch.object(module, "provider_resolver", lambda: None):
        assert module.connection_state() == {"connected": False, "reason": "Not connected"}


def test_the_provider_is_hermes_openai_codex_by_name_only(monkeypatch):
    module = _module()
    seen = []
    tool = type("T", (), {"_get_plugin_provider": staticmethod(lambda name: seen.append(name) or None)})
    monkeypatch.setitem(__import__("sys").modules, "tools.image_generation_tool", tool)
    assert module._hermes_provider() is None and seen == ["openai-codex"]
    other = type("P", (), {"name": "openai"})()
    tool._get_plugin_provider = staticmethod(lambda name: other)  # a different provider is never used
    assert module._hermes_provider() is None
    source = (GEN / "paid" / "subscription_image_provider.py").read_text(encoding="utf-8")  # Changed by w20-cat
    for word in ("_read_codex_credential", "Authorization", "httpx", "auth.json", "access_token"):
        assert word not in source


def test_absent_from_box_capabilities():
    caps = json.loads((GEN / "image_edit_capabilities.v1.json").read_text(encoding="utf-8"))
    assert "gpt" not in json.dumps(caps).lower()
    module = _module()
    for target in module.TARGETS:
        assert module.MANIFESTS[target]["descriptor"]["capabilities"]["native_mask"] is False


# --- runs through the routes (fake provider) -----------------------------------------------------------

def test_create_publishes_a_take_with_reported_size_and_recipe(tmp_path):
    fake = FakeCodex(tmp_path)

    async def run(scene, module):
        with mock.patch.object(scene.api._IMAGE_PREVIEW_HUB, "watch") as watch, \
                mock.patch.object(scene.api._IMAGE_PREVIEW_HUB, "ensure_started") as start:
            ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(controls={"quality": "medium", "aspect_ratio": "Landscape 1536×1024"}))
            watch.assert_not_called()  # the provider receipt is not a ComfyUI prompt
            start.assert_not_called()
        assert ans.status_code == 200, ans.text
        receipt = ans.json()
        assert receipt["target_id"] == CREATE and receipt["state"] == "queued"
        status = await _settle(scene, receipt["image_producer_job_id"])
        assert status["state"] == "published", status
        assert status["picture"] == "available"
        recipe = status["recipe"]
        assert recipe["schema"] == "studio.recipe/1" and recipe["provider_id"] == "openai-codex" and recipe["billing"] == "subscription"
        assert recipe["model"] == "gpt-image-2" and recipe["quality"] == "medium" and recipe["references"] == []
        assert recipe["reported_size"] == "1536x1024" and recipe["requested_size"] == "1536x1024"
        job = scene.root.scratch_operations().producer_jobs().get_job(receipt["image_producer_job_id"])
        assert (job["artifact"]["width"], job["artifact"]["height"]) == (1536, 1024)
        assert len(fake.calls) == 1 and fake.calls[0]["aspect_ratio"] == "landscape"
        assert fake.calls[0]["model"] == "gpt-image-2-medium" and fake.calls[0]["env_model"] == "gpt-image-2-medium"
        assert scene.engine.submits == []  # ComfyUI never sees a GPT Image take
        # replay = same job, no second request
        again = await scene.http.post("/projects/image-producer/workflow-submit", json=body(controls={"quality": "medium", "aspect_ratio": "Landscape 1536×1024"}))
        assert again.json()["image_producer_job_id"] == receipt["image_producer_job_id"] and len(fake.calls) == 1
    asyncio.run(_scene(run, fake))


def test_edit_sends_the_owned_picture_and_references(tmp_path):
    fake = FakeCodex(tmp_path)

    async def run(scene, module):
        refs = [{"image_producer_job_id": scene.source_job, "role": "target"}, {"image_producer_job_id": scene.source_job, "role": "reference"}]
        ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(EDIT, refs, op="b"))
        assert ans.status_code == 200, ans.text
        status = await _settle(scene, ans.json()["image_producer_job_id"])
        assert status["state"] == "published", status
        call = fake.calls[0]
        assert call["image_url"].startswith("data:image/png;base64,") and len(call["refs"]) == 1
        assert [r["role"] for r in status["recipe"]["references"]] == ["target", "reference"]
        assert status["recipe"]["operation"] == "workflow_edit" and status["recipe"]["reported_size"] == "1536x1024"
        missing = await scene.http.post("/projects/image-producer/workflow-submit", json=body(EDIT, [], op="c"))
        assert missing.status_code == 422  # Edit needs the picture to edit
    asyncio.run(_scene(run, fake))


@pytest.mark.parametrize("fake_kw, reason", [({"available": False}, "not_connected"),
                                              ({"error": "Codex images API returned HTTP 429: You've hit your usage limit."}, "limit_reached")])
def test_finite_failures_without_retry_or_fallback(tmp_path, fake_kw, reason):
    fake = FakeCodex(tmp_path, **fake_kw)

    async def run(scene, module):
        ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(op="d"))
        assert ans.status_code == 200, ans.text
        job_id = ans.json()["image_producer_job_id"]
        status = await _settle(scene, job_id)
        assert status["state"] == "failed" and status["failure_reason"] == reason, status
        for _ in range(3):  # polling again never asks again
            await scene.http.post("/projects/image-producer/status", json={"schema": support.OP_SCHEMA, "kind": "image_producer_status",
                                                                           "owner_scope": support.SCOPE, "image_producer_job_id": job_id})
        assert len(fake.calls) == 1
        assert scene.engine.submits == []  # never another provider
        assert module.FAILURE_TEXT[reason] in ("Not connected", "Limit reached")
    asyncio.run(_scene(run, fake))


def test_a_wrong_size_is_never_published_under_the_requested_one(tmp_path):
    fake = FakeCodex(tmp_path, size=(1024, 1024))

    async def run(scene, module):
        ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(op="e"))
        status = await _settle(scene, ans.json()["image_producer_job_id"])
        assert status["state"] == "failed" and status["failure_reason"] == "output_invalid"
        assert status["recipe"]["reported_size"] == "1024x1024"
    asyncio.run(_scene(run, fake))


def test_classify_error_is_finite():
    module = _module()
    assert module.classify_error({"error_type": "auth_required"}) == "not_connected"
    assert module.classify_error({"error": "HTTP 429: rate limit"}) == "limit_reached"
    assert module.classify_error({"error": "usage_limit_reached"}) == "limit_reached"
    assert module.classify_error({"error": "HTTP 500"}) == "execution_failed"


def test_agent_parity_one_route_for_create_and_edit():
    tools = (repository_root() / "backend/film-suite/agent_tools.py").read_text(encoding="utf-8")
    assert '"/projects/image-producer/workflow-submit"' in tools and '"/projects/image-producer/status"' in tools


# --- w7-rest item 2: the picture is on disk the moment the provider returns ---------------------------

def _restart(scene, module):
    """Hermes restarts: every in-process object is gone (root, coordinator, runtime, the module's own state)."""
    scene.root_patch.stop()
    scene.root.close()
    for name in ("_PICTURES", "_RESULT_DIRS"):  # the old module kept pictures in memory; the new one only folder names
        getattr(module, name, {}).clear()
    scene.root = scene.composition.ImageFilmCompositionRoot.open()
    scene.root_patch = mock.patch.object(scene.api, "_IMAGE_FILM_ROOT", scene.root)
    scene.root_patch.start()


@pytest.mark.parametrize("polled_before_restart", [False, True])
def test_a_restart_between_provider_answer_and_poll_still_publishes(tmp_path, polled_before_restart):
    """The provider answered (paid for); Hermes restarts before the collector published it."""
    fake = FakeCodex(tmp_path)

    async def run(scene, module):
        ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(controls={"quality": "medium", "aspect_ratio": "Landscape 1536×1024"}, op="f"))
        assert ans.status_code == 200, ans.text
        job_id = ans.json()["image_producer_job_id"]
        coordinator = scene.root.scratch_operations().producer_coordinator()
        jobs = scene.root.scratch_operations().producer_jobs()
        runtime = coordinator.adapter.routes[jobs.get_job(job_id)["provider"]["target_id"]]
        await runtime.tasks[job_id]  # the provider has returned
        assert len(fake.calls) == 1
        returned = Path(fake.tmp / "codex-1.png").read_bytes()
        if polled_before_restart:  # the ledger already says ready, the picture is not yet published
            await coordinator.status(job_id)
            assert jobs.get_job(job_id)["state"] == "ready"
        Path(fake.tmp / "codex-1.png").unlink()  # the provider's own temp file is not ours to rely on
        _restart(scene, module)
        status = await _settle(scene, job_id)
        assert status["state"] == "published", status
        assert status["picture"] == "available"
        job = scene.root.scratch_operations().producer_jobs().get_job(job_id)
        want = __import__("hashlib").sha256(returned).hexdigest()
        assert job["artifact"]["artifact_sha256"] == want  # the same picture, byte for byte
        assert status["recipe"]["picture_sha256"] == want and status["recipe"]["reported_size"] == "1536x1024"
        assert len(fake.calls) == 1  # 0 extra requests to the provider
        for _ in range(2):
            await _settle(scene, job_id)
        assert len(fake.calls) == 1
    asyncio.run(_scene(run, fake))


def test_the_result_is_written_before_ready_with_its_recipe(tmp_path):
    fake = FakeCodex(tmp_path)

    async def run(scene, module):
        ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(op="1"))
        job_id = ans.json()["image_producer_job_id"]
        coordinator = scene.root.scratch_operations().producer_coordinator()
        jobs = scene.root.scratch_operations().producer_jobs()
        runtime = coordinator.adapter.routes[jobs.get_job(job_id)["provider"]["target_id"]]
        await runtime.tasks[job_id]
        assert not hasattr(module, "_PICTURES")  # no picture waits in memory
        folder = Path(jobs.path).parent / "gpt-image-results"
        assert runtime.results_dir == folder
        record = json.loads((folder / f"{job_id}.json").read_text(encoding="utf-8"))
        sha = record["sha256"]
        picture = folder / record["descriptor"]["filename"]
        assert __import__("hashlib").sha256(picture.read_bytes()).hexdigest() == sha
        assert record["state"] == "ready" and record["requests"] == 1
        assert record["recipe"]["schema"] == "studio.recipe/1" and record["recipe"]["picture_sha256"] == sha
        assert record["recipe"]["provider_id"] == "openai-codex" and record["recipe"]["job_id"] == job_id
        picture.write_bytes(b"\x89PNG\r\n\x1a\n tampered")  # a picture whose bytes changed is never published
        _restart(scene, module)
        status = await _settle(scene, job_id)
        assert status["state"] != "published" and len(fake.calls) == 1
    asyncio.run(_scene(run, fake))


def test_a_failed_run_is_stored_and_never_asked_again_after_restart(tmp_path):
    fake = FakeCodex(tmp_path, error="Codex images API returned HTTP 429: You've hit your usage limit.")

    async def run(scene, module):
        ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body(op="2"))
        job_id = ans.json()["image_producer_job_id"]
        coordinator = scene.root.scratch_operations().producer_coordinator()
        jobs = scene.root.scratch_operations().producer_jobs()
        await coordinator.adapter.routes[jobs.get_job(job_id)["provider"]["target_id"]].tasks[job_id]
        _restart(scene, module)
        status = await _settle(scene, job_id)
        assert status["state"] == "failed" and status["failure_reason"] == "limit_reached", status
        assert len(fake.calls) == 1
    asyncio.run(_scene(run, fake))
