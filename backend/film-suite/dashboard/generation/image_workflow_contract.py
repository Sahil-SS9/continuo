"""Additive descriptor-driven snapshots; historical producer bytes are unchanged."""
from __future__ import annotations
import copy
from . import image_contract as c, model_catalog
from . import image_sampling, image_workflow_run as run
from importlib import import_module


def entries():
    # Shared read-only catalog view: every job validation reaches this via
    # known_target_ids(); callers read entries and copy what they keep.
    return {v["workflow"]["descriptor"]["target_id"]: (f, v["workflow"])
            for f in model_catalog.catalog_view()["families"] if f["id"] in model_catalog.IMAGE_WORKFLOW_ADAPTERS
            for v in f["variants"] if v.get("workflow")}


def compiler(target_id):
    # The adapter registry is backend-only; controls and roles remain catalog data.
    family, entry = entries()[target_id]
    module_name = model_catalog.IMAGE_WORKFLOW_ADAPTERS[family["id"]]
    module = import_module("." + module_name, __package__)
    files = getattr(module, "SYSTEM_PROMPT_FILES", None)
    if isinstance(files, dict):
        # w41-qwen2: a rewriter's system prompts are model files on this machine (next to its checkpoint), read
        # here where the models root is known; the adapter is loaded by file path and never searches the disk.
        return module.create_adapter(system_prompts={
            task: model_catalog.model_file_bytes(module.SYSTEM_PROMPT_FOLDER, name, module.SYSTEM_PROMPT_MAX_BYTES)
            for task, name in files.items()})
    return module.create_adapter()


def sampling_defaults(target):
    return {row["id"]: row["default"] for row in entries()[target][1]["descriptor"]["controls"]}


def normalize_sampling(target, controls, sampling):
    defaults = sampling_defaults(target)
    values = {**defaults, **controls}
    image_sampling.admit(target, values, sampling)
    normalized = c.normalize_sampling(sampling, values["steps"])
    if target == image_sampling.H3:
        image_sampling.h3_offsets(controls, defaults, normalized)
    return normalized


def build_snapshot(request, owned_references, basis, policy):
    target = request["target_id"]
    family, entry = entries()[target]
    desc = entry["descriptor"]
    values = {control["id"]: copy.deepcopy(request["controls"].get(control["id"], control["default"])) for control in desc["controls"]}
    if set(request["controls"]) - set(values):
        # w45-s1 item 3: the refusal names the controls this target offers.
        error = c.ContractError("controls-not-offered")
        error.control, error.accepted = "controls", sorted(values)
        raise error
    effective = {"schema": desc["request_schema"], "target_id": target, "prompt": request["prompt"], "controls": values,
                 "references": [{"image": "filmsuite-ref-" + ref["sha256"][:32] + ".png [temp]", "role": ref["role"]} for ref in owned_references]}
    if "loras" in request:
        # w1-imgout: a LoRA chain after the target's model node. Without LoRAs the key is absent,
        # so every historical snapshot keeps its exact bytes.
        try:
            loras = run.normalize_loras(request["loras"])
        except run.RunError as exc:
            raise c.ContractError("workflow-loras-invalid") from exc
        if not loras or loras != request["loras"]:
            raise c.ContractError("workflow-loras-invalid")
        effective["loras"] = loras
    sampling = normalize_sampling(target, request["controls"], request["sampling"]) if "sampling" in request else None
    if sampling and target == image_sampling.H3:
        values.update(image_sampling.h3_offsets(request["controls"], sampling_defaults(target), sampling))
    adapter = compiler(target)
    run.compile_request(adapter, effective, sampling)
    width, height = adapter.output_size(run.strip(effective)[0], owned_references)
    c._strict_int(width, "width", 16, c.MAX_DIMENSION, 8)
    c._strict_int(height, "height", 16, c.MAX_DIMENSION, 8)
    if width * height > c.MAX_PIXELS:
        raise c.ContractError("output-size-exceeded")
    c.validate_basis(basis); c.validate_policy(policy)
    return {"operation": "workflow_edit" if desc["capabilities"]["edit"] else "workflow_create", "target_id": target,
            "artist_input": {"prompt": request["prompt"], "seed": values.get("seed", 0), "width": width, "height": height},
            "effective_input": {"workflow": effective, "owned_references": copy.deepcopy(owned_references), "output": copy.deepcopy(desc["output"]),
                                **({"sampling": sampling} if sampling else {})},
            "context_basis": copy.deepcopy(basis), "attach_policy": copy.deepcopy(policy),
            "capability_manifest_sha256": entry["manifest_sha256"], "api_graph_sha256": entry["api_sha256"]}


def validate_snapshot(snapshot):
    effective = snapshot["effective_input"]
    if type(effective) is not dict or set(effective) - {"sampling"} != {"workflow", "owned_references", "output"}:
        raise c.ContractError("workflow-effective-shape")
    refs = effective["owned_references"]
    if type(refs) is not list or len(refs) > 16:
        raise c.ContractError("workflow-reference-shape")
    for ref in refs:
        if type(ref) is not dict or set(ref) != {"image_producer_job_id", "sha256", "width", "height", "role"}:
            raise c.ContractError("workflow-reference-shape")
        c._id_value(ref["image_producer_job_id"], "imgjob_", "reference-job")
        c._hex64(ref["sha256"], "reference-sha256")
        c._strict_int(ref["width"], "reference-width", 1, c.MAX_DIMENSION)
        c._strict_int(ref["height"], "reference-height", 1, c.MAX_DIMENSION)
    request = effective["workflow"]
    sampling = c.stored_sampling(effective)
    if sampling is not None:
        request = {**request, "sampling": sampling}
    rebuilt = build_snapshot(request, refs, snapshot["context_basis"], snapshot["attach_policy"])
    raw = c.canonical_bytes(snapshot)
    if raw == c.canonical_bytes(rebuilt):
        return raw
    pin = _pin_pair(snapshot)
    if sampling is not None or pin == _pin_pair(rebuilt) or not _historical_shape(snapshot, rebuilt):
        raise c.ContractError("workflow-snapshot-mismatch")
    # A historical job is checked by structure and against its own pin, not today's derived values.
    if pin not in pin_history().get(snapshot["target_id"], ()):
        c._hex64(pin[0], "capability-manifest-sha256")
        c._hex64(pin[1], "api-graph-sha256")
        raise c.ContractError("workflow-pin-unknown")
    return raw


_PIN_HISTORY = None


def pin_history():
    """target_id -> [(manifest_sha256, api_sha256)] of every earlier committed pin (workflow_pin_history.v1.json)."""
    global _PIN_HISTORY
    if _PIN_HISTORY is None:
        import json
        from pathlib import Path
        doc = json.loads((Path(__file__).with_name("workflow_pin_history.v1.json")).read_text(encoding="utf-8"))
        _PIN_HISTORY = {target: {(p["manifest_sha256"], p["api_sha256"]) for p in pins} for target, pins in doc["earlier"].items()}
    return _PIN_HISTORY


def _pin_pair(snapshot):
    return snapshot["capability_manifest_sha256"], snapshot["api_graph_sha256"]


def _historical_shape(snapshot, rebuilt):
    target = snapshot["target_id"]
    # Structure: the same operation and target, the request as the workflow schema has it, a real picture size.
    effective, request = snapshot["effective_input"], snapshot["effective_input"]["workflow"]
    if snapshot["operation"] != rebuilt["operation"] or target != rebuilt["target_id"]:
        return False
    if type(request) is not dict or request.get("target_id") != target or request.get("schema") != rebuilt["effective_input"]["workflow"]["schema"]:
        return False
    if type(request.get("controls")) is not dict or type(request.get("prompt")) is not str:
        return False
    artist = snapshot["artist_input"]
    if type(artist) is not dict or set(artist) != {"prompt", "seed", "width", "height"} or artist["prompt"] != request["prompt"]:
        return False
    c._strict_int(artist["width"], "width", 16, c.MAX_DIMENSION, 8)
    c._strict_int(artist["height"], "height", 16, c.MAX_DIMENSION, 8)
    if artist["width"] * artist["height"] > c.MAX_PIXELS:
        return False
    return type(effective["output"]) is dict
