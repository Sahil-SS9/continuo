"""End-to-end proof: saved intention -> Krea2 (pinned ComfyUI graph) -> PNG -> Image revision -> read back.

Plain script, no UI, no routes, no production-code changes.  It wires ONLY
existing classes exactly as the composition root / tests do:

  ImageStateStore (studio_core/image_core/image_store.py)
  ImageProducerJobStore (generation/image_job_store.py)
  Krea2CreateAdapter + ComfyUIClient (generation/krea2_create_adapter.py, comfyui_client.py)
  ImageProducerCoordinator (generation/image_coordinator.py)
  ImageResultIngestor (generation/image_ingest.py)
  ImageAttachService (generation/image_attach.py)
  _PrivateImageBoundary (studio_core/image_core/composition_root.py) as the path boundary

Modes
  live     ComfyUI reachable at http://127.0.0.1:8188 AND queue empty -> ONE real submit.
  dry-run  otherwise (or --dry-run): a fake adapter/client returns a synthetic 1024x1024 PNG so
           the ingest -> publish -> attach -> load-back path is still exercised for real.

Everything is rooted in a fresh directory under %LOCALAPPDATA%/Temp/studio-image-proof/.
Prints PROOF: OK or PROOF: FAIL <stage> <reason>.  Never fabricates.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import hashlib
import importlib
import importlib.util
import json
import os
import secrets
import struct
import sys
import time
import zlib
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = REPO_ROOT / "backend" / "film-suite" / "dashboard"
_lazy_spec = importlib.util.spec_from_file_location("film_suite_lazy_module", DASHBOARD / "lazy_module.py")
_lazy_module = importlib.util.module_from_spec(_lazy_spec)
_lazy_spec.loader.exec_module(_lazy_module)
GENERATION_PACKAGE = _lazy_module.own_name("film_suite_generation")  # image_store.py imports the contract under this name
STUDIO_CORE_PACKAGE = _lazy_module.own_name("film_suite_studio_core")

PROMPT = "a single red apple on a wooden table, soft window light, photographic"
WIDTH = 1024
HEIGHT = 1024
SEED = 42
POLL_TIMEOUT_S = 300.0
POLL_INTERVAL_S = 2.0
COMFY_ORIGIN = "http://127.0.0.1:8188"


class ProofFailure(Exception):
    def __init__(self, stage: str, reason: str) -> None:
        super().__init__(f"{stage}: {reason}")
        self.stage = stage
        self.reason = reason


# --------------------------------------------------------------------------- loading


def _load_package(name: str, directory: Path) -> ModuleType:
    """Same importlib trick as tests/backend/test_image_attach.py (hyphenated parent dir)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    if spec is None or spec.loader is None:
        raise ProofFailure("import", f"could not load {name}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return package


def load_modules() -> dict[str, ModuleType]:
    _load_package(GENERATION_PACKAGE, DASHBOARD / "generation")
    _load_package(STUDIO_CORE_PACKAGE, DASHBOARD / "studio_core")
    mods = {
        "contract": importlib.import_module(f"{GENERATION_PACKAGE}.image_contract"),
        "jobs": importlib.import_module(f"{GENERATION_PACKAGE}.image_job_store"),
        "adapter": importlib.import_module(f"{GENERATION_PACKAGE}.krea2_create_adapter"),
        "client": importlib.import_module(f"{GENERATION_PACKAGE}.comfyui_client"),
        "coordinator": importlib.import_module(f"{GENERATION_PACKAGE}.image_coordinator"),
        "ingest": importlib.import_module(f"{GENERATION_PACKAGE}.image_ingest"),
        "attach": importlib.import_module(f"{GENERATION_PACKAGE}.image_attach"),
        "image_core": importlib.import_module(f"{STUDIO_CORE_PACKAGE}.image_core"),
        "composition_root": importlib.import_module(f"{STUDIO_CORE_PACKAGE}.image_core.composition_root"),
        "path_boundary": importlib.import_module(f"{STUDIO_CORE_PACKAGE}.path_boundary"),
    }
    return mods


# --------------------------------------------------------------------------- synthetic PNG (dry-run only)


def synthetic_png(width: int, height: int) -> bytes:
    """Deterministic RGB 8-bit PNG (gradient) that passes image_contract._png_facts."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter: none
        g = (y * 255) // max(1, height - 1)
        for x in range(width):
            r = (x * 255) // max(1, width - 1)
            rows += bytes((r, g, 96))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")


# --------------------------------------------------------------------------- fake provider (dry-run only)


class FakeComfyClient:
    """Minimal stand-in for ComfyUIClient: no network, one synthetic PNG."""

    def __init__(self, png: bytes) -> None:
        self.png = png
        self.views = 0

    async def system_stats(self) -> dict[str, Any]:
        raise RuntimeError("fake client: ComfyUI unreachable")

    async def queue(self) -> dict[str, Any]:
        return {"queue_running": [], "queue_pending": []}

    async def view(self, output_ref: dict[str, str]) -> bytes:
        self.views += 1
        return self.png


class FakeKrea2Adapter:
    """Same outcome shapes as Krea2CreateAdapter (SubmitOutcome/PollOutcome/CancelOutcome)."""

    def __init__(self, adapter_module: ModuleType, descriptor: dict[str, str]) -> None:
        self.m = adapter_module
        self.descriptor = descriptor
        self.submits = 0
        self.prompt_id = "fake-prompt-" + secrets.token_hex(8)

    async def submit(self, **kwargs: Any) -> Any:
        self.submits += 1
        return self.m.SubmitOutcome("accepted", provider_prompt_id=self.prompt_id)

    async def recover_submit(self, client_request_id: str, **kwargs: Any) -> Any:
        return self.m.SubmitOutcome("unresolved", reason="submission_unknown")

    async def poll(self, provider_prompt_id: str, **kwargs: Any) -> Any:
        if provider_prompt_id != self.prompt_id:
            return self.m.PollOutcome("missing", "missing", reason="job_lost")
        return self.m.PollOutcome("ready", "ready", output_identity=dict(self.descriptor))

    async def cancel(self, provider_prompt_id: str) -> Any:
        return self.m.CancelOutcome("accepted")


# --------------------------------------------------------------------------- helpers


def png_dimensions(data: bytes) -> tuple[int, int, str]:
    try:
        from PIL import Image  # type: ignore
        import io

        with Image.open(io.BytesIO(data)) as im:
            return im.width, im.height, f"PIL:{im.mode}"
    except Exception:
        pass
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ProofFailure("readback", "not a PNG (IHDR missing)")
    w, h = struct.unpack(">II", data[16:24])
    return w, h, "IHDR"


async def comfy_preflight(client: Any) -> tuple[bool, str]:
    """Return (may_submit, reason). Never starts or touches ComfyUI state."""
    try:
        stats = await client.system_stats()
    except Exception as exc:
        return False, f"ComfyUI unreachable ({type(exc).__name__}: {exc})"
    version = ""
    try:
        version = str(stats.get("system", {}).get("comfyui_version", ""))
    except Exception:
        pass
    try:
        queue = await client.queue()
    except Exception as exc:
        return False, f"/queue unreadable ({type(exc).__name__}: {exc})"
    running = len(queue.get("queue_running", []) or [])
    pending = len(queue.get("queue_pending", []) or [])
    if running or pending:
        return False, f"ComfyUI busy (running={running}, pending={pending}); user queue must stay untouched"
    return True, f"ComfyUI reachable (version={version or '?'}), queue empty"


def make_proof_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "studio-image-proof"
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = base / f"{stamp}-{os.getpid()}"
    root.mkdir(parents=True, exist_ok=False)
    return root


# --------------------------------------------------------------------------- main flow


async def run(force_dry_run: bool) -> dict[str, Any]:
    report: dict[str, Any] = {"mode": None, "stage": "init"}
    mods = load_modules()
    contract = mods["contract"]
    core = mods["image_core"]
    cr = mods["composition_root"]
    pb = mods["path_boundary"]

    # ---- roots + boundaries (composition_root pattern, but under a fresh temp home)
    report["stage"] = "roots"
    proof_root = make_proof_root()
    report["proof_root"] = str(proof_root)
    profile_boundary = pb.PathBoundary(hermes_home=proof_root)
    profile_key = secrets.token_bytes(32)
    contexts_root = proof_root / "image-contexts"           # ImageStateStore requires this exact dir name
    material_root = proof_root / "image-materials"
    ctx_boundary = cr._PrivateImageBoundary(profile_boundary, profile_key, contexts_root)
    mat_boundary = cr._PrivateImageBoundary(profile_boundary, profile_key, material_root)
    pb.ensure_private_node(contexts_root, directory=True)
    pb.ensure_private_node(material_root, directory=True)
    mat_boundary.ensure_private_node(material_root / "materials", directory=True)
    mat_boundary.ensure_private_node(material_root / ".image-staging", directory=True)

    # ---- stores
    report["stage"] = "stores"
    enrollment_id = "imgkey_" + secrets.token_hex(16)
    authority = core.HmacImageOwnerAuthority(profile_key, enrollment_id, hashlib.sha256(profile_key).hexdigest())
    states = core.ImageStateStore(contexts_root, boundary=ctx_boundary, authority=authority)
    jobs = mods["jobs"].ImageProducerJobStore(proof_root / "image-producer-jobs.sqlite3")

    # ---- NEW image context holding the saved intention (revision 1)
    report["stage"] = "context"
    context_id = "imgctx_" + secrets.token_hex(16)
    work_id = "imgwork_" + secrets.token_hex(16)
    intention_revision_id = "imgrev_" + secrets.token_hex(16)
    now = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    content = {
        "intent": PROMPT,
        "intent_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
        "notes": "image_proof.py: saved intention, literal prompt",
        "references": [],
        "alternatives": [],
    }
    initial_state = {
        "schema": "studio.image-state/2",
        "context_id": context_id,
        "revision": 1,
        "updated_at": now,
        "receipt_key_fingerprint": authority.receipt_key_fingerprint,
        "receipt_key_enrollment_id": authority.receipt_key_enrollment_id,
        "state": {
            "works": [{
                "work_id": work_id,
                "name": "Apple proof",
                "draft": {**dict(content), "based_on_revision_id": intention_revision_id, "draft_generation": 1},
                "saved_revisions": [{
                    "revision_id": intention_revision_id,
                    "work_id": work_id,
                    "parent_revision_id": None,
                    "saved_at": now,
                    "content": dict(content),
                    "selected_artifact": None,
                    "material_ids": [],
                }],
            }],
            "materials": [],
            "receipts": [],
            "receipt_floor_at": now,
        },
    }
    states.publish_initial(initial_state, "imgop_" + secrets.token_hex(16))

    # ---- owner claim -> request snapshot (intention -> job input)
    report["stage"] = "snapshot"
    claim = states.load_current_owner(context_id, work_id, "saved_revision", intention_revision_id)
    basis = {k: claim[k] for k in ("context_id", "work_id", "basis_kind", "revision_id", "draft_generation", "basis_content_sha256")}
    policy = {
        "mode": "specified", "owner_token": claim["owner_token"], "expected_revision": claim["expected_revision"],
        "context_id": context_id, "work_id": work_id, "revision_id": intention_revision_id,
    }
    snapshot = contract.build_snapshot(PROMPT, SEED, WIDTH, HEIGHT, basis, policy)

    # ---- provider: real adapter + real client, preflight decides live vs dry-run
    report["stage"] = "preflight"
    real_client = mods["client"].ComfyUIClient(COMFY_ORIGIN)
    real_adapter = mods["adapter"].Krea2CreateAdapter(real_client)  # loads + hash-verifies manifest/workflow-api
    report["adapter_static_health"] = real_adapter.static_health()
    report["asset_root"] = str(real_adapter.asset_root)
    may_submit, preflight_reason = await comfy_preflight(real_client)
    report["preflight"] = preflight_reason
    if force_dry_run:
        may_submit = False
        preflight_reason = "--dry-run requested; " + preflight_reason
    live = may_submit
    report["mode"] = "live" if live else "dry-run"
    report["live_reason"] = preflight_reason

    if live:
        client: Any = real_client
        adapter: Any = real_adapter
    else:
        fake_png = synthetic_png(WIDTH, HEIGHT)
        fake_descriptor = {"filename": "image_proof_synthetic.png", "subfolder": "", "type": "temp",
                           "mime_type": "image/png", "extension": ".png"}
        client = FakeComfyClient(fake_png)
        adapter = FakeKrea2Adapter(mods["adapter"], fake_descriptor)

    coordinator = mods["coordinator"].ImageProducerCoordinator(jobs, adapter)

    # ---- submit exactly one job
    report["stage"] = "submit"
    idem = "image-proof-" + secrets.token_hex(8)
    job = await coordinator.submit(idem, snapshot, client_request_id=idem)
    job_id = job["image_producer_job_id"]
    report["job_id"] = job_id
    report["state_after_submit"] = job["state"]
    if job["state"] != "queued":
        raise ProofFailure("submit", f"state={job['state']} quarantine_reason={job.get('quarantine_reason')} (provider rejected or transport failed; no retry by design)")
    report["provider_prompt_id"] = job["provider"]["prompt_id"]

    # ---- poll until terminal (coordinator owns the ledger transitions)
    report["stage"] = "poll"
    deadline = time.monotonic() + POLL_TIMEOUT_S
    last_state = job["state"]
    while True:
        job = await coordinator.status(job_id)
        if job["state"] != last_state:
            print(f"  poll: {last_state} -> {job['state']}", flush=True)
            last_state = job["state"]
        if job["state"] in {"ready", "failed", "cancelled", "quarantined"}:
            break
        if time.monotonic() > deadline:
            raise ProofFailure("poll", f"timeout after {POLL_TIMEOUT_S:.0f}s in state={job['state']}")
        await asyncio.sleep(POLL_INTERVAL_S if live else 0)
    if job["state"] != "ready":
        raise ProofFailure("poll", f"state={job['state']} reason={job.get('failure_reason') or job.get('quarantine_reason')}")

    # ---- output descriptor: the ledger now carries the validated identity
    report["stage"] = "descriptor"
    descriptor = job.get("output_descriptor")
    if not isinstance(descriptor, dict):
        raise ProofFailure("descriptor", "ready job carries no output_descriptor (coordinator seam missing)")
    report["descriptor"] = descriptor

    # ---- fetch bytes through the adapter's asset path (/view)
    report["stage"] = "fetch"
    png = await client.view({k: descriptor[k] for k in ("filename", "subfolder", "type")})
    if not isinstance(png, bytes) or not png:
        raise ProofFailure("fetch", "empty /view body")
    result_sha256 = hashlib.sha256(png).hexdigest()
    report["fetched_bytes"] = len(png)

    # ---- ingest -> publish (content-addressed materials/<sha>.png)
    report["stage"] = "ingest"
    ready = jobs.get_job(job_id)
    evidence = {
        "provider_id": contract.PROVIDER_ID,
        "provider_prompt_id": ready["provider"]["prompt_id"],
        "target_id": contract.TARGET_ID,
        "capability_manifest_sha256": ready["capability_manifest_sha256"],
        "api_graph_sha256": ready["api_graph_sha256"],
        "request_snapshot_sha256": ready["request_snapshot_sha256"],
        "context_basis": dict(ready["context_basis"]),
        "result_sha256": result_sha256,
    }
    ingestor = mods["ingest"].ImageResultIngestor(job_store=jobs, material_root=material_root, boundary=mat_boundary)
    published = ingestor.ingest_and_publish(
        job_id, stream=[png], descriptor_count=1, descriptor=descriptor, result_evidence=evidence,
    )
    if published["state"] != "published":
        raise ProofFailure("ingest", f"state={published['state']} reason={published.get('quarantine_reason')}")
    png_path = (material_root / published["publication_path"]).resolve()
    report["publication_path"] = published["publication_path"]

    # ---- attach -> ONE new saved revision in the context
    report["stage"] = "attach"
    operation = {
        "kind": "attach", "image_producer_job_id": job_id, "mode": "specified",
        "expected_revision": claim["expected_revision"], "owner_token": claim["owner_token"],
        "context_id": context_id, "work_id": work_id, "revision_id": intention_revision_id,
    }
    attached = mods["attach"].ImageAttachService(jobs, states).attach(operation)
    revision_id = attached["attached_revision_id"]

    # ---- read back from the store (fresh load, not the returned candidate)
    report["stage"] = "readback"
    state = states.load(context_id)
    work = next(w for w in state["state"]["works"] if w["work_id"] == work_id)
    revisions = [r for r in work["saved_revisions"] if r["revision_id"] == revision_id]
    if len(revisions) != 1:
        raise ProofFailure("readback", f"revision {revision_id} not found exactly once in loaded context")
    revision = revisions[0]
    generated = [a for a in revision["content"]["alternatives"] if isinstance(a, dict) and a.get("origin") == "generated"]
    if len(generated) != 1 or generated[0]["producer_job_id"] != job_id:
        raise ProofFailure("readback", "generated artifact ref missing/ambiguous in the saved revision")
    disk = png_path.read_bytes()
    disk_sha = hashlib.sha256(disk).hexdigest()
    if disk_sha != generated[0]["artifact_sha256"] or disk_sha != result_sha256:
        raise ProofFailure("readback", "sha256 on disk != revision artifact_sha256 / fetched bytes")
    w, h, how = png_dimensions(disk)
    if (w, h) != (WIDTH, HEIGHT):
        raise ProofFailure("readback", f"dimensions {w}x{h} != requested {WIDTH}x{HEIGHT}")
    final_job = jobs.get_job(job_id)

    report.update({
        "stage": "done",
        "context_id": context_id,
        "revision_id": revision_id,
        "context_revision": state["revision"],
        "png_path": str(png_path),
        "sha256": disk_sha,
        "byte_size": len(disk),
        "dimensions": f"{w}x{h} ({how})",
        "prompt_in_revision_intent": revision["content"]["intent"],
        "prompt_in_job_snapshot": final_job["request_snapshot"]["artist_input"]["prompt"],
        "seed_in_job_snapshot": final_job["request_snapshot"]["artist_input"]["seed"],
        "job_final_state": final_job["state"],
        "job_attached_revision_id": final_job.get("attached_revision_id"),
        "revision_record": revision,
    })
    jobs.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="never submit to ComfyUI; use the fake adapter")
    args = parser.parse_args()
    report: dict[str, Any] = {}
    try:
        report = asyncio.run(run(args.dry_run))
    except ProofFailure as exc:
        print(json.dumps(report, indent=2, default=str))
        print(f"PROOF: FAIL {exc.stage} {exc.reason}")
        return 1
    except Exception as exc:  # honest failure, including the stage reached
        stage = report.get("stage", "unknown") if isinstance(report, dict) else "unknown"
        import traceback
        traceback.print_exc()
        print(f"PROOF: FAIL {stage} {type(exc).__name__}: {exc}")
        return 1
    print("MODE:", report["mode"], "-", report["live_reason"])
    print("context_id:", report["context_id"])
    print("revision_id:", report["revision_id"], "(context revision", report["context_revision"], ")")
    print("png_path:", report["png_path"])
    print("sha256:", report["sha256"])
    print("byte_size:", report["byte_size"])
    print("dimensions:", report["dimensions"])
    print("prompt (revision.content.intent):", repr(report["prompt_in_revision_intent"]))
    print("prompt (job.request_snapshot.artist_input.prompt):", repr(report["prompt_in_job_snapshot"]), "seed:", report["seed_in_job_snapshot"])
    print("job:", report["job_id"], "state:", report["job_final_state"], "attached_revision_id:", report["job_attached_revision_id"])
    print("revision_record:", json.dumps(report["revision_record"], indent=2, sort_keys=True))
    if report["mode"] != "live":
        print("NOTE: live generation NOT run -", report["live_reason"])
    print("PROOF: OK" + ("" if report["mode"] == "live" else " (dry-run: synthetic PNG, no ComfyUI inference)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
