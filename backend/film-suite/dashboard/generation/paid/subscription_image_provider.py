"""GPT Image through the artist's ChatGPT (Codex) subscription (lane w6-gptimage).

The picture is made by Hermes' own ``image_gen`` provider ``openai-codex`` (gpt-image-2,
quality low/medium/high, generations and edits with reference images), looked up by name in
Hermes' image_gen provider registry exactly as Hermes' ``image_generate`` tool does
(``tools.image_generation_tool._get_plugin_provider``).  This module never reads a token, never
builds an HTTP request and never names another provider: no Codex credential means
``not_connected``, a 429 / usage limit means ``limit_reached`` (one request, no retry), and
there is no fallback to any other provider.

On the Suite side it is one more catalog Image target on the shared durable ledger:

* ``SubscriptionImageAdapter``: the catalog adapter protocol (``compile`` / ``output_size`` /
  ``static_health``) the generic workflow contract and ``workflow-health`` call.  There is no
  ComfyUI graph: ``compile`` validates the request and returns ``{}`` so the generic runtime asks
  the image engine nothing.
* ``SubscriptionImageRuntime``: the provider seam the coordinator drives (``submit`` / ``poll`` /
  ``recover_submit`` / ``cancel``).  ``submit`` starts the one request in a worker thread and
  answers ``accepted`` at once; ``poll`` answers running / ready / failed.  The returned PNG is
  measured (``reported_size`` = its IHDR) and published through the ordinary collector, so the
  result is a take like any other.
* The moment the provider returns, the picture and its run record (sha256, ``studio.recipe/1``)
  are written to the profile's ``gpt-image-results`` folder beside the job ledger (w7-rest).
  ``poll`` and the collector's fetch only read that folder, so a Hermes restart between the
  provider's answer and the next poll still publishes the paid-for picture, with no second request.
* ``recipe(job)``: the provider-neutral ``studio.recipe/1`` of a GPT Image take (provider,
  model, quality, references, reported size).

Only sizes the provider really returns are offered (``SIZES``: the gpt-image-2 sizes of Hermes'
OpenAI image plugins).  A picture that comes back at another size is not published under the
requested one: the take fails ``output_invalid`` and the real size stays recorded.
"""
from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import hashlib
import io
import json
import os
import re
import struct
import threading
import time
from collections.abc import Mapping
from pathlib import Path
# Lane w47-q3: the one Windows file-sharing retry rule for replaced state files (studio_core/win_io.py, stdlib, by path).
import importlib.util as _win_io_import
_win_io_spec = _win_io_import.spec_from_file_location("film_suite_subscription_image_win_io", Path(__file__).resolve().parents[2] / "studio_core" / "win_io.py")
_win_io = _win_io_import.module_from_spec(_win_io_spec)
_win_io_spec.loader.exec_module(_win_io)
from typing import Any, Callable

PROVIDER_ID = "openai-codex"
PROVIDER_LABEL = "ChatGPT (Codex)"
BILLING = "subscription"
FAMILY_ID = "gpt_image"
API_MODEL = "gpt-image-2"
CREATE_TARGET = "gpt-image-2-create-v1"
EDIT_TARGET = "gpt-image-2-edit-v1"
TARGETS = (CREATE_TARGET, EDIT_TARGET)
REQUEST_SCHEMA = "studio.image-workflow-request/1"
RECIPE_SCHEMA = "studio.recipe/1"
QUALITIES = ("low", "medium", "high")
# Hermes' tier ids for the one API model (plugins/image_gen/_common.GPT_IMAGE_2_TIERS).
QUALITY_TIER = {q: f"gpt-image-2-{q}" for q in QUALITIES}
# The size per format the provider asks for and gets (plugins/image_gen/_common.OPENAI_SIZES).
SIZES = {"square": (1024, 1024), "landscape": (1536, 1024), "portrait": (1024, 1536)}
# Measured (item 3): asked for 1024x1024 three times, the provider returned 1536x1024 three times
# (the Codex backend does not enforce size; Hermes' cache also holds 1672x941, 1312x1199, 1370x1148 from other runs).
# Only the size it really returned is offered; any other returned size fails the take with its reported size.
FORMAT_OPTIONS = {"Landscape 1536×1024": "landscape"}
MAX_REFERENCES = 16
FAILURE_TEXT = {"not_connected": "Not connected", "limit_reached": "Limit reached"}
_LIMIT = re.compile(r"(?i)\bHTTP 429\b|usage[ _-]?limit|rate[ _-]?limit|too many requests|limit reached")

_CONTROLS = [
    {"id": "aspect_ratio", "label": "Format", "kind": "select", "default": "Landscape 1536×1024", "options": list(FORMAT_OPTIONS)},
    {"id": "quality", "label": "Quality", "kind": "select", "default": "medium", "options": list(QUALITIES)},
]


def _descriptor(target_id: str, edit: bool) -> dict[str, Any]:
    roles = ([{"id": "image_1", "label": "Image 1 · picture to edit", "kind": "image", "min": 1, "max": 1, "roles": ["target"]},
              {"id": "references", "label": "References", "kind": "image", "min": 0, "max": MAX_REFERENCES - 1, "roles": ["reference"]}]
             if edit else [])
    reason = ("GPT Image 2 edit with reference images, made by your ChatGPT (Codex) subscription through Hermes."
              if edit else "GPT Image 2 from a prompt, made by your ChatGPT (Codex) subscription through Hermes.")
    return {"descriptor_version": 1, "target_id": target_id, "request_schema": REQUEST_SCHEMA, "availability": "backend_only",
            "reason": reason, "controls": copy.deepcopy(_CONTROLS), "media_roles": roles,
            "capabilities": {"create": not edit, "edit": edit, "multi_reference": edit, "native_mask": False,
                             "prompt_enhancer": False, "effective_prompt": False},
            "output": {"kind": "image", "format": "png", "size_policy": "explicit"}}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# The catalog pins these two fingerprints per target (model_catalog.v1.json, family gpt_image).
MANIFESTS = {t: {"schema": "studio.subscription-image/1", "target_id": t, "provider_id": PROVIDER_ID, "billing": BILLING,
                 "api_model": API_MODEL, "sizes": {k: list(v) for k, v in SIZES.items()}, "descriptor": _descriptor(t, t == EDIT_TARGET)}
             for t in TARGETS}
REQUESTS = {t: {"provider_id": PROVIDER_ID, "endpoint": "images/edits" if t == EDIT_TARGET else "images/generations",
                "api_model": API_MODEL, "n": 1} for t in TARGETS}
MANIFEST_SHA256 = {t: hashlib.sha256(_canonical(m)).hexdigest() for t, m in MANIFESTS.items()}
API_SHA256 = {t: hashlib.sha256(_canonical(r)).hexdigest() for t, r in REQUESTS.items()}


class SubscriptionImageError(ValueError):
    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code


# --- Hermes' provider registry (the only way out) ------------------------------------------------

def _hermes_provider() -> Any:
    """Hermes' registered ``openai-codex`` image_gen provider, or None. Never another provider."""
    try:
        from tools.image_generation_tool import _get_plugin_provider  # how image_generate resolves it
        provider = _get_plugin_provider(PROVIDER_ID)
    except Exception:  # noqa: BLE001 - older Hermes: the registry directly, after discovery
        try:
            from hermes_cli.plugins import _ensure_plugins_discovered
            from agent.image_gen_registry import get_provider
            _ensure_plugins_discovered()
            provider = get_provider(PROVIDER_ID)
        except Exception:  # noqa: BLE001 - Hermes not importable: not connected
            return None
    if provider is None or getattr(provider, "name", PROVIDER_ID) != PROVIDER_ID:
        return None
    return provider


# Tests replace this with a fake; nothing else does.
provider_resolver: Callable[[], Any] = _hermes_provider


def connection_state() -> dict[str, Any]:
    """``{"connected": bool, "reason": str}`` from the provider's own ``is_available()``."""
    provider = provider_resolver()
    try:
        connected = bool(provider is not None and provider.is_available())
    except Exception:  # noqa: BLE001 - a failing probe is not a connection
        connected = False
    return {"connected": connected, "reason": "Connected" if connected else FAILURE_TEXT["not_connected"]}


# --- request handling -----------------------------------------------------------------------------

def _values(target_id: str, controls: Any) -> dict[str, Any]:
    offered = {c["id"]: c for c in MANIFESTS[target_id]["descriptor"]["controls"]}
    if type(controls) is not dict or set(controls) - set(offered):
        raise SubscriptionImageError("controls-not-offered")
    out = {}
    for name, control in offered.items():
        value = controls.get(name, control["default"])
        if type(value) is not str or value not in control["options"]:
            raise SubscriptionImageError("control-invalid", f"{name} is not one of {control['options']}")
        out[name] = value
    return out


def _check(request: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if (type(request) is not dict or set(request) != {"schema", "target_id", "prompt", "controls", "references"}
            or request["schema"] != REQUEST_SCHEMA or request["target_id"] not in TARGETS):
        raise SubscriptionImageError("request-shape")
    prompt = request["prompt"]
    if type(prompt) is not str or not prompt.strip() or len(prompt) > 16384 or "\x00" in prompt:
        raise SubscriptionImageError("prompt-invalid")
    refs = request["references"]
    if type(refs) is not list or len(refs) > MAX_REFERENCES:
        raise SubscriptionImageError("references-invalid")
    if request["target_id"] == CREATE_TARGET and refs:
        raise SubscriptionImageError("references-invalid", "Create takes no reference (Edit does)")
    if request["target_id"] == EDIT_TARGET and (not refs or refs[0].get("role") != "target"):
        raise SubscriptionImageError("references-invalid", "Edit needs the picture to edit as image 1")
    return request["target_id"], _values(request["target_id"], request["controls"])


class SubscriptionImageAdapter:
    """Catalog adapter protocol for the generic workflow contract (no graph, no engine)."""

    def compile(self, request: Mapping[str, Any]) -> dict[str, Any]:
        _check(dict(request))
        return {}

    def output_size(self, request: Mapping[str, Any], references: list[dict[str, Any]]) -> tuple[int, int]:
        _, values = _check(dict(request))
        return SIZES[FORMAT_OPTIONS[values["aspect_ratio"]]]

    def static_health(self, request: Mapping[str, Any], object_info: Mapping[str, Any]) -> dict[str, Any]:
        state = connection_state()
        return {"state": "ready_static" if state["connected"] else "not_connected", "missing_classes": [], "missing_files": [],
                "schema_mismatches": [], "inference_tested": False, "availability": "backend_only",
                "provider_id": PROVIDER_ID, "billing": BILLING, "reason": state["reason"]}

    def load_assets(self, target_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return copy.deepcopy(MANIFESTS[target_id]), {}

    def effective_prompt(self, entry: Any, expected_body: Any) -> str | None:
        return None


def create_adapter() -> SubscriptionImageAdapter:
    return SubscriptionImageAdapter()


# --- PNG facts and normalisation ------------------------------------------------------------------

def png_size(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", data[16:24])


def _ledger_png(data: bytes) -> bytes:
    """The ledger takes 8-bit RGB/RGBA PNG; anything else (JPEG, palette, 16 bit) is re-encoded once."""
    if png_size(data) and data[24] == 8 and data[25] in (2, 6) and data[28] == 0:
        return data
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        converted = image.convert("RGBA" if "A" in image.getbands() else "RGB")
        out = io.BytesIO()
        converted.save(out, format="PNG")
        return out.getvalue()


def classify_error(result: Mapping[str, Any]) -> str:
    """The finite failure reason of one provider error response."""
    kind = str(result.get("error_type") or "")
    text = str(result.get("error") or "")
    if kind in {"auth_required", "missing_dependency", "provider_not_registered"}:
        return "not_connected"
    if _LIMIT.search(text):
        return "limit_reached"
    return "execution_failed"


# --- the one request --------------------------------------------------------------------------------

_ENV_LOCK = threading.Lock()  # quality is the provider's OPENAI_IMAGE_MODEL tier: one request at a time


def call_provider(prompt: str, aspect: str, quality: str, sources: list[str]) -> dict[str, Any]:
    """One request through Hermes' provider; returns the provider's own response dict."""
    provider = provider_resolver()
    if provider is None:
        return {"success": False, "error": "openai-codex is not registered", "error_type": "provider_not_registered"}
    kwargs: dict[str, Any] = {"prompt": prompt, "aspect_ratio": aspect, "model": QUALITY_TIER[quality]}
    if sources:
        kwargs["image_url"] = sources[0]
        if sources[1:]:
            kwargs["reference_image_urls"] = sources[1:]
    with _ENV_LOCK:
        previous = os.environ.get("OPENAI_IMAGE_MODEL")
        os.environ["OPENAI_IMAGE_MODEL"] = QUALITY_TIER[quality]
        try:
            result = provider.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001 - a raising provider is one failed request
            result = {"success": False, "error": str(exc)[:400], "error_type": "provider_exception"}
        finally:
            if previous is None:
                os.environ.pop("OPENAI_IMAGE_MODEL", None)
            else:
                os.environ["OPENAI_IMAGE_MODEL"] = previous
    return result if isinstance(result, dict) else {"success": False, "error": "non-dict result", "error_type": "provider_contract"}


def _read_result_image(result: Mapping[str, Any]) -> bytes:
    image = result.get("image")
    if not isinstance(image, str) or not image:
        raise SubscriptionImageError("output_missing")
    if image.startswith("data:"):
        return base64.b64decode(image.split(",", 1)[1])
    path = Path(image)
    if not path.is_file():
        raise SubscriptionImageError("output_missing")
    return path.read_bytes()


def descriptor_for(sha256: str) -> dict[str, str]:
    return {"filename": f"filmsuite-gpt-{sha256[:32]}.png", "subfolder": "", "type": "temp",
            "mime_type": "image/png", "extension": ".png"}


_FILENAME = re.compile(r"^filmsuite-gpt-[0-9a-f]{32}\.png$")
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
RUN_SCHEMA = "studio.subscription-image-run/1"
RESULTS_FOLDER = "gpt-image-results"
# Result folders of the runtimes built in this process (one per profile ledger); the fetch reads pictures there.
_RESULT_DIRS: list[Path] = []


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _win_io.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_picture(filename: str) -> bytes | None:
    """The picture named by a descriptor, from disk, only if its bytes still hash to the name."""
    for folder in list(_RESULT_DIRS):
        path = folder / filename
        if path.is_file():
            data = _win_io.read_bytes(path)
            if hashlib.sha256(data).hexdigest()[:32] == filename[len("filmsuite-gpt-"):-len(".png")]:
                return data
    return None


def is_own_output(ref: Mapping[str, Any]) -> bool:
    return isinstance(ref, Mapping) and isinstance(ref.get("filename"), str) and bool(_FILENAME.match(ref["filename"]))


def wrap_fetch(fetch: Callable[[Mapping[str, str]], Any]) -> Callable[[Mapping[str, str]], Any]:
    """The collector's fetch: this provider's pictures from disk, everything else unchanged."""
    async def routed(ref: Mapping[str, str]) -> bytes:
        if is_own_output(ref):
            data = await asyncio.to_thread(_read_picture, ref["filename"])
            if data is None:
                error = SubscriptionImageError("output_missing")
                error.http_status = 404  # type: ignore[attr-defined]  # the collector ends the job honestly
                raise error
            return data
        return await fetch(ref)
    return routed


class SubscriptionImageRuntime:
    """Provider seam on the shared ledger: one request per job, no retry, no fallback."""

    target_ids = TARGETS

    def __init__(self, jobs: Any, reader: Any, *, call: Callable[..., dict[str, Any]] | None = None,
                 results_dir: Path | str | None = None) -> None:
        self.jobs, self.reader = jobs, reader
        self.call = call or call_provider
        self.runs: dict[str, dict[str, Any]] = {}
        self.tasks: dict[str, asyncio.Future] = {}
        # Beside the profile's job ledger: same privacy, survives a restart of Hermes.
        self.results_dir = Path(results_dir) if results_dir is not None else Path(jobs.path).parent / RESULTS_FOLDER
        self.results_dir.mkdir(parents=True, exist_ok=True)
        if self.results_dir not in _RESULT_DIRS:
            _RESULT_DIRS.append(self.results_dir)

    def _record_path(self, job_id: str) -> Path | None:
        return self.results_dir / f"{job_id}.json" if isinstance(job_id, str) and _JOB_ID.fullmatch(job_id) else None

    def _persist(self, job_id: str, data: bytes | None = None, record: dict[str, Any] | None = None) -> None:
        """Write the finished run to disk at once: picture first, then its record (sha256 + studio.recipe/1)."""
        record = self.runs[job_id] if record is None else record
        if data is not None:
            _atomic_write(self.results_dir / record["descriptor"]["filename"], data)
        row = {"schema": RUN_SCHEMA, "image_producer_job_id": job_id, **copy.deepcopy(record)}
        try:
            job = self.jobs.get_job(job_id)
            row["recipe"] = {**recipe(job, record), "picture_sha256": record.get("sha256")}
        except Exception:  # noqa: BLE001 - the record without its recipe still publishes the picture
            pass
        _atomic_write(self._record_path(job_id), json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8"))

    def _load(self, job_id: str) -> dict[str, Any] | None:
        """A finished run from disk (after a restart), or None. Never a request."""
        path = self._record_path(job_id)
        try:
            row = json.loads(_win_io.read_text(path, encoding="utf-8")) if path is not None else None
        except (OSError, ValueError):
            return None
        if not isinstance(row, dict) or row.get("schema") != RUN_SCHEMA or row.get("image_producer_job_id") != job_id:
            return None
        if row.get("state") == "ready":
            descriptor = row.get("descriptor") or {}
            if (not is_own_output(descriptor) or descriptor != descriptor_for(str(row.get("sha256")))
                    or _read_picture(descriptor["filename"]) is None):
                return None
        elif row.get("state") != "failed":
            return None
        record = {k: v for k, v in row.items() if k not in {"schema", "image_producer_job_id", "recipe"}}
        self.runs[job_id] = record
        return record

    @staticmethod
    def prompt_id(job_id: str) -> str:
        return f"{PROVIDER_ID}:{job_id}"

    async def health(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Admission: a valid request is admitted; a missing connection fails the take as ``not_connected``
        (one finite reason the agent and the stage both show), instead of a generic refusal."""
        _check(dict(request))
        return {**SubscriptionImageAdapter().static_health(request, {}), "state": "ready_static"}

    def _sources(self, refs: list[Mapping[str, Any]]) -> list[str]:
        out = []
        for ref in refs:
            data, artifact = self.reader.read_published_job(ref["image_producer_job_id"])
            if (artifact["artifact_sha256"], artifact["width"], artifact["height"]) != (ref["sha256"], ref["width"], ref["height"]):
                raise SubscriptionImageError("reference-mismatch")
            out.append("data:image/png;base64," + base64.b64encode(data).decode("ascii"))
        return out

    def _run(self, job_id: str, snapshot: Mapping[str, Any]) -> None:
        record = self.runs[job_id]
        workflow = snapshot["effective_input"]["workflow"]
        values = workflow["controls"]
        started = time.monotonic()
        try:
            sources = self._sources(snapshot["effective_input"]["owned_references"])
        except Exception:  # noqa: BLE001 - a reference that cannot be read is a failed take, not a request
            record.update(state="failed", reason="execution_failed", error="reference unreadable")
            self._persist_quietly(job_id)
            return
        aspect = FORMAT_OPTIONS[values["aspect_ratio"]]
        result = self.call(workflow["prompt"], aspect, values["quality"], sources)
        try:
            self._settle(job_id, record, result, aspect, started)
        finally:
            if record["state"] == "running":  # never left running: the poll would wait forever
                record.update(state="failed", reason="execution_failed", error="result not stored")
                self._persist_quietly(job_id)

    def _persist_quietly(self, job_id: str) -> None:
        try:
            self._persist(job_id)
        except Exception:  # noqa: BLE001 - a failed take stays failed in memory
            pass

    def _settle(self, job_id: str, record: dict[str, Any], result: Mapping[str, Any], aspect: str, started: float) -> None:
        record["seconds"] = round(time.monotonic() - started, 1)
        record["requests"] = record.get("requests", 0) + 1
        record["provider_response"] = {k: result.get(k) for k in ("model", "quality", "reported_quality", "reported_size", "requested_size",
                                                                  "pixel_size", "input_image_count", "error_type") if k in result}
        if not result.get("success"):
            record.update(state="failed", reason=classify_error(result), error=str(result.get("error") or "")[:400])
            self._persist_quietly(job_id)
            return
        try:
            data = _ledger_png(_read_result_image(result))
        except Exception:  # noqa: BLE001
            record.update(state="failed", reason="output_invalid", error="picture unreadable")
            self._persist_quietly(job_id)
            return
        size = png_size(data)
        record["reported_size"] = f"{size[0]}x{size[1]}" if size else None
        if size != tuple(SIZES[aspect]):
            record.update(state="failed", reason="output_invalid", error=f"returned {record['reported_size']}, asked {SIZES[aspect]}")
            self._persist_quietly(job_id)
            return
        sha = hashlib.sha256(data).hexdigest()
        descriptor = descriptor_for(sha)
        try:  # on disk before anyone can see "ready"
            self._persist(job_id, data, {**record, "state": "ready", "descriptor": descriptor, "sha256": sha})
        except Exception:  # noqa: BLE001 - not stored means not publishable; never a second request
            record.update(state="failed", reason="execution_failed", error="picture could not be stored")
            self._persist_quietly(job_id)
            return
        record.update(state="ready", descriptor=descriptor, sha256=sha)

    async def submit(self, *, image_producer_job_id: str, request_snapshot: Mapping[str, Any], client_request_id: str,
                     request_snapshot_sha256: str | None = None) -> dict[str, Any]:
        job = self.jobs.get_job(image_producer_job_id)
        if (request_snapshot.get("target_id") not in TARGETS or request_snapshot_sha256 != job["request_snapshot_sha256"]
                or client_request_id != job["provider"]["client_request_id"]):
            return {"kind": "malformed"}
        if image_producer_job_id in self.runs or self._load(image_producer_job_id) is not None:  # one request per job, ever
            return {"kind": "accepted", "provider_prompt_id": self.prompt_id(image_producer_job_id)}
        self.runs[image_producer_job_id] = {"state": "running", "target_id": request_snapshot["target_id"], "requests": 0}
        snapshot = copy.deepcopy(dict(request_snapshot))
        self.tasks[image_producer_job_id] = asyncio.get_running_loop().run_in_executor(
            None, contextvars.copy_context().run, self._run, image_producer_job_id, snapshot)  # in the profile of the request
        return {"kind": "accepted", "provider_prompt_id": self.prompt_id(image_producer_job_id)}

    async def recover_submit(self, client_request_id: str, **kwargs: Any) -> dict[str, Any]:
        job_id = kwargs.get("image_producer_job_id")
        if job_id in self.runs or self._load(job_id) is not None:
            return {"kind": "accepted", "provider_prompt_id": self.prompt_id(job_id)}
        return {"kind": "unresolved"}  # never a second request: the coordinator quarantines

    recover = recover_submit

    async def poll(self, provider_prompt_id: str, *, expected_identity: Mapping[str, Any]) -> dict[str, Any]:
        job_id = expected_identity.get("image_producer_job_id")
        if provider_prompt_id != self.prompt_id(str(job_id)):
            return {"kind": "malformed"}
        record = self.runs.get(job_id) or self._load(job_id)  # after a restart: the stored result
        if record is None:
            return {"kind": "missing"}
        if record["state"] == "running":
            return {"kind": "running"}
        if record["state"] == "failed":
            return {"kind": "failed", "reason": record["reason"]}
        return {"kind": "ready", "output_identity": dict(record["descriptor"])}

    async def cancel(self, provider_prompt_id: str) -> dict[str, Any]:
        return {"kind": "unsupported"}

    cancel_prompt = cancel

    def record(self, job_id: str) -> dict[str, Any] | None:
        found = self.runs.get(job_id) or self._load(job_id)
        return copy.deepcopy(found) if found is not None else None


def recipe(job: Mapping[str, Any], run: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``studio.recipe/1`` of one GPT Image take, from its own ledger snapshot (+ the run record)."""
    snap = job["request_snapshot"]
    workflow = snap["effective_input"]["workflow"]
    values = workflow["controls"]
    artifact = job.get("artifact") or {}
    size = (f"{artifact['width']}x{artifact['height']}" if artifact.get("width") else (run or {}).get("reported_size"))
    return {"schema": RECIPE_SCHEMA, "provider_id": PROVIDER_ID, "provider_label": PROVIDER_LABEL, "billing": BILLING,
            "target_id": snap["target_id"], "operation": snap["operation"], "model": API_MODEL, "quality": values["quality"],
            "format": FORMAT_OPTIONS[values["aspect_ratio"]], "prompt": workflow["prompt"],
            "references": [{"role": r["role"], "sha256": r["sha256"], "width": r["width"], "height": r["height"]}
                           for r in snap["effective_input"]["owned_references"]],
            "requested_size": "x".join(map(str, SIZES[FORMAT_OPTIONS[values["aspect_ratio"]]])), "reported_size": size,
            "job_id": job.get("image_producer_job_id"), "picture_sha256": artifact.get("artifact_sha256"),
            "tool": {"plugin": "film-suite"}}


__all__ = ["API_MODEL", "API_SHA256", "BILLING", "CREATE_TARGET", "EDIT_TARGET", "FAILURE_TEXT", "FAMILY_ID", "FORMAT_OPTIONS",
           "MANIFESTS", "MANIFEST_SHA256", "PROVIDER_ID", "PROVIDER_LABEL", "QUALITIES", "SIZES", "SubscriptionImageAdapter",
           "SubscriptionImageError", "SubscriptionImageRuntime", "TARGETS", "call_provider", "classify_error",
           "connection_state", "create_adapter", "descriptor_for", "is_own_output", "png_size", "provider_resolver", "recipe",
           "wrap_fetch"]
