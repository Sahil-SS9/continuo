"""Additive Qwen PE v3 Create/Edit compiler and injected transport boundary.

This boundary is deliberately NOT registered as a durable Image job route yet.
Callers must resolve/upload owned media and durably admit a job before submit;
this class neither uploads arbitrary paths nor retries an ambiguous submission.
Legacy crop-edit assets, ledger snapshots and adapter remain byte-stable.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

REQUEST_SCHEMA = "studio.image-workflow-request/1"
_UPLOAD = re.compile(r"^filmsuite-(?:edit|ref)-[0-9a-f]{32}\.png \[temp\]$")
# w41 img-b F6: the whole PE answer -> the JSON string value of rewritten_prompt (or the mis-typed rewrited_prompt);
# RegexReplace node 516 then unescapes \" \\ \/. An answer without the key does not match and passes unchanged.
QWEN_PE_REWRITE_PATTERN = r'^.*?"rewritt?e[dn]_prompt"\s*:\s*"((?:[^"\\]|\\.)*)".*$'
_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_CATALOG_MODULE = None
_GUARD_MODULE = None
_ENDPOINT_MODULE = None
# w41-qwen2: Qwen's official PE system prompts (QwenLM/Qwen-Image-2.1 prompt_rewrite/prompts/system_prompt_*.txt,
# the system_prompt.txt of Qwen/Qwen-Image-2.1-PE-T2I / -PE-I2I) are part of what the rewriter weights were trained
# on, so they are model files: Continuo ships neither text. The artist's machine holds each one byte for byte next to
# its rewriter checkpoint (ComfyUI models/text_encoders), named after the checkpoint with ".system_prompt.txt". The
# caller that knows the models root reads them (image_workflow_contract.compiler) and passes them in; this module
# never searches the disk. Pinned by the sha256 of the text stripped of outer whitespace (CRLF read as LF), as QwenLM
# pe_core.load_system_prompt reads it; a file with another hash counts as absent.
SYSTEM_PROMPT_FOLDER = "text_encoders"
SYSTEM_PROMPT_FILES = {
    "t2i": "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.system_prompt.txt",
    "edit": "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.system_prompt.txt",
}
SYSTEM_PROMPT_MAX_BYTES = 64 * 1024
SYSTEM_PROMPT_SHA256 = {
    "t2i": "7950572bdd4c8350b6bddd38c7af74c517d77799c8b9e2572aa6bbd5e9e7de73",
    "edit": "f2676789fdfcc427f9f314df0d01d3f3f2526b79aaa026274b3f493387a7940b",
}
# w41-qwen: Qwen's PE sampling profile (QwenLM prompt_rewrite pe_core.py:83-97; README "thinking | on (required)").
# The installed TextGenerate takes thinking (opens <think> in the chat template, comfy qwen35.py:1273-1274) and
# max_length, which counts generated tokens only (qwen35.py _generate_mtp: while len(ids) < max_length; llama.py
# generate: for step in range(max_length)), i.e. max_new_tokens. temperature/top_p/top_k already match the pins.
PE_PROFILES = {
    "t2i": {"thinking": True, "max_length": 16256, "sampling_mode.presence_penalty": 1.5},
    "edit": {"thinking": True, "max_length": 24000, "sampling_mode.presence_penalty": 0},
}


class WorkflowRequestError(ValueError):
    """A finite refusal before any transport I/O."""


def echo_owned(echoed: Any, sent: Mapping[str, Any]) -> bool:
    """Whether ComfyUI's stored ``prompt[3]`` is the ``extra_data`` the Suite sent.

    The server adds its own keys (``client_id``, ``create_time`` in 0.41) to
    what it stores; every key the Suite sent must come back unchanged.
    """
    return isinstance(echoed, Mapping) and all(key in echoed and echoed[key] == value for key, value in sent.items())


def _endpoint():
    """comfy_endpoint by path (this module is loaded by path too)."""
    global _ENDPOINT_MODULE
    if _ENDPOINT_MODULE is None:
        spec = importlib.util.spec_from_file_location("film_suite_comfy_endpoint", Path(__file__).with_name("comfy_endpoint.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ENDPOINT_MODULE = module
    return _ENDPOINT_MODULE


def graph_owned(echoed: Any, sent: Any) -> bool:
    """Whether ComfyUI's stored ``prompt[2]`` is the graph the Suite compiled. A model file in a subfolder is sent with
    the engine's own separator, so it may come back spelled with the other one (comfy_endpoint.same_graph, by path)."""
    return _endpoint().same_graph(echoed, sent)


def file_listed(value: Any, options: Any) -> bool:
    """Whether the engine's list holds this model file, by path (comfy_endpoint.model_listed): the engine lists a file
    in a subfolder with its own separator, and the job goes with that spelling."""
    return _endpoint().model_listed(value, options)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def load_catalog_module():
    """Also works when the host loads this leaf unregistered by file path."""
    global _CATALOG_MODULE
    if _CATALOG_MODULE is None:
        path = Path(__file__).with_name("model_catalog.py")
        spec = importlib.util.spec_from_file_location("image_workflow_catalog", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CATALOG_MODULE = module
    return _CATALOG_MODULE


def load_guard_module():
    """The area-edit route's enhancer guard (qwen_enhancer_guard.py), by file path like the catalog."""
    global _GUARD_MODULE
    if _GUARD_MODULE is None:
        path = Path(__file__).with_name("qwen_enhancer_guard.py")
        spec = importlib.util.spec_from_file_location("qwen_enhancer_guard_shared", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _GUARD_MODULE = module
    return _GUARD_MODULE


def official_system_prompt(task: str, raw: Any) -> str | None:
    """Qwen's official system prompt for ``task`` ("t2i" or "edit") from the file's bytes, stripped like QwenLM
    pe_core; None when the file is absent, too large, not UTF-8 or holds another text than the pinned one."""
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > SYSTEM_PROMPT_MAX_BYTES:
        return None
    try:
        text = bytes(raw).decode("utf-8").replace("\r\n", "\n").strip()
    except UnicodeDecodeError:
        return None
    return text if hashlib.sha256(text.encode("utf-8")).hexdigest() == SYSTEM_PROMPT_SHA256.get(task) else None


def _read_asset(folder: Path, name: str, expected: str) -> dict:
    path = folder / name
    try:
        if path.is_symlink() or folder.is_symlink():
            raise WorkflowRequestError("workflow asset is a link")
        resolved = path.resolve(strict=True)
        resolved.relative_to(folder.resolve(strict=True))
        if not resolved.is_file() or resolved.stat().st_size > 512 * 1024:
            raise WorkflowRequestError("workflow asset size invalid")
        raw = resolved.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise WorkflowRequestError("workflow asset fingerprint mismatch")
        value = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise WorkflowRequestError("workflow asset unavailable or invalid") from exc
    if type(value) is not dict:
        raise WorkflowRequestError("workflow asset malformed")
    return value


def _slot_value(graph: Mapping[str, Any], pointer: Any) -> Any:
    """The compiled graph's value at a manifest slot pointer ``/<node>/inputs/<name>``, or None."""
    if not isinstance(pointer, str):
        return None
    parts = pointer.split("/")[1:]
    if len(parts) != 3 or parts[1] != "inputs":
        return None
    node = graph.get(parts[0])
    inputs = node.get("inputs") if isinstance(node, Mapping) else None
    value = inputs.get(parts[2]) if isinstance(inputs, Mapping) else None
    return value if type(value) in (str, int, float) else None


def _spec_kind(spec: Any) -> str | None:
    """The ComfyUI input type of a schema entry: ``COMBO`` for a choice list in either shape (``[[...], {}]`` of
    ComfyUI <= 0.41 nodes or ``["COMBO", {"options": [...]}]`` of V3 nodes), else the type string."""
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return "COMBO"
    return spec[0] if isinstance(spec[0], str) else None


def _spec_options(spec: Any) -> list | None:
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    meta = spec[1] if len(spec) > 1 and isinstance(spec[1], Mapping) else {}
    return meta.get("options") if isinstance(meta.get("options"), list) else None


def _spec_meta(spec: Any) -> Mapping[str, Any]:
    return spec[1] if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], Mapping) else {}


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _on_grid(value: float, base: float, step: float) -> bool:
    ratio = (value - base) / step
    return abs(ratio - round(ratio)) <= 1e-6 * max(1.0, abs(ratio))


def slot_problem(graph: Mapping[str, Any], slot: Mapping[str, Any], live: Any,
                 control: Mapping[str, Any] | None = None) -> dict | None:
    """Why one manifest slot cannot take this run on the live ``/object_info`` input of its node, or None when it fits.

    w45-s1 item 1 (IMG-253): the pinned ``schema`` is a recording of the engine the workflow was made on; what is not
    ours (step size, tooltip, default, round, display hints) is never compared. A slot fits when every value Continuo
    can send for it is valid on the live node:
    - the live input exists with the same type (``missing_input`` / ``type_changed``);
    - a choice list holds the value THIS run uses (``option_removed``); the author's whole list is not required
      (PR #2 by @ShawnCRMer, 8c6ba33: a ComfyUI without RES4LYF lacks ``res_6s`` / ``beta57``);
    - a number: the run's value and the control's whole range (``control``, the descriptor control of the slot) lie
      inside the live min/max (``range_narrowed``) and on the live step grid when the live node declares one: a live
      step that is finer than or divides ours fits, a coarser one our values do not land on does not (``off_grid``).
    A value the graph does not hold at the slot's pointer fails closed (``value_missing``).
    The answer: {problem, class_type, input, pinned, live} with pinned/live the compared facts, never the whole schema.
    """
    expected = slot["schema"]
    where = {"class_type": slot.get("class_type"), "input": slot.get("input_name")}
    pinned_kind, live_kind = _spec_kind(expected), _spec_kind(live)
    if live_kind is None:
        return {"problem": "missing_input", **where, "pinned": pinned_kind, "live": None}
    if pinned_kind != live_kind:
        return {"problem": "type_changed", **where, "pinned": pinned_kind, "live": live_kind}
    chosen = _slot_value(graph, slot.get("pointer"))
    if pinned_kind == "COMBO":
        options = _spec_options(live) or []
        if chosen is None:
            return {"problem": "value_missing", **where, "pinned": None, "live": None}
        return None if file_listed(chosen, options) else {"problem": "option_removed", **where, "pinned": chosen, "live": None}
    if pinned_kind not in ("INT", "FLOAT"):
        # STRING / BOOLEAN: the type is the whole contract (the graph's value of that type is valid).
        return None
    pinned_meta = _spec_meta(expected)
    if not isinstance(control, Mapping) or control.get("kind") not in ("number", "integer"):
        # No descriptor control: what may be sent is unknown beyond the pinned declaration, so its range and step
        # stand for it (fail closed: a narrowed live range still refuses).
        control = {"kind": "number", "min": pinned_meta.get("min"), "max": pinned_meta.get("max"), "step": pinned_meta.get("step")}
    values = [v for v in (chosen,) if _is_number(v) and type(v) is not bool]
    values += [v for v in (control.get("min"), control.get("max")) if _is_number(v)]
    if not values:
        return None
    meta = _spec_meta(live)
    low, high = meta.get("min"), meta.get("max")
    if (_is_number(low) and min(values) < low) or (_is_number(high) and max(values) > high):
        return {"problem": "range_narrowed", **where, "pinned": [min(values), max(values)],
                "live": [low if _is_number(low) else None, high if _is_number(high) else None]}
    step = meta.get("step")
    if _is_number(step) and step > 0:
        base = low if _is_number(low) else 0
        ours = control.get("step") if _is_number(control.get("step")) else None
        first = control.get("min") if _is_number(control.get("min")) else None
        if ours is not None and first is not None:
            # The control's grid (min + k * our step) lands on the live grid: our step is a multiple of the live one
            # (a finer or dividing live step) and our first value is on the live grid. A free number between grid
            # points is the artist's value: ComfyUI checks only min/max on submit, so it is never refused here.
            fits = _on_grid(ours, 0, step) and _on_grid(first, base, step)
        elif first is not None and pinned_kind == "INT":
            fits = _on_grid(1, 0, step) and _on_grid(first, base, step)  # every integer from min is sent
        else:
            fits = True
        if not fits:
            return {"problem": "off_grid", **where, "pinned": ours if ours is not None else chosen, "live": step}
    return None


def slot_compatible(graph: Mapping[str, Any], slot: Mapping[str, Any], live: Any,
                    control: Mapping[str, Any] | None = None) -> bool:
    """One manifest slot against the live ``/object_info`` input of its node (``slot_problem`` is None)."""
    return slot_problem(graph, slot, live, control) is None


def schema_sentence(problem: Mapping[str, Any]) -> str:
    """One stating sentence for a slot problem (refusals name what does not fit, pinned versus live)."""
    name = f"{problem.get('class_type')}.{problem.get('input')}"
    kind = problem.get("problem")
    if kind == "missing_input":
        return f"{name} is not an input of the running engine's node"
    if kind == "type_changed":
        return f"{name} is {problem.get('live')} on the running engine, the workflow sends {problem.get('pinned')}"
    if kind == "option_removed":
        return f"{name} does not offer {problem.get('pinned')!r} on the running engine"
    if kind == "range_narrowed":
        return f"{name} takes {problem.get('live')[0]} to {problem.get('live')[1]} on the running engine; the workflow sends {problem.get('pinned')[0]} to {problem.get('pinned')[1]}"
    if kind == "input_required":  # w45-s19 item 1: a required input the running engine added
        return f"{name} is required on the running engine; the workflow does not send it"
    if kind == "off_grid":
        return f"{name} moves in steps of {problem.get('live')} on the running engine; the workflow sends steps of {problem.get('pinned')}"
    return f"{name} holds no value in the compiled workflow"


def slot_problems(graph: Mapping[str, Any], manifest: Mapping[str, Any], object_info: Mapping[str, Any], *, transformed=False) -> list[dict]:
    """Every slot of ``manifest`` that does not fit the live ``object_info`` (classes the engine lacks are reported by
    the caller as missing classes, not here)."""
    controls = {c.get("id"): c for c in (manifest.get("descriptor") or {}).get("controls", []) if isinstance(c, Mapping)}
    found = []
    for slot in manifest["slots"]:
        if transformed and graph.get(slot["pointer"].split("/")[1], {}).get("class_type") != slot["class_type"]:
            continue  # the transformed sampling path is checked against its own native classes
        schema = object_info.get(slot["class_type"])
        if not isinstance(schema, Mapping):
            continue
        inputs = schema.get("input") or {}
        live = (inputs.get(slot["schema_group"]) or {}).get(slot["input_name"])
        if live is None:  # an input that moved between required and optional is the same input
            other = "optional" if slot["schema_group"] == "required" else "required"
            live = (inputs.get(other) or {}).get(slot["input_name"])
        problem = slot_problem(graph, slot, live, controls.get(slot.get("id")))
        if problem is not None:
            found.append(problem)
    return found


def _set_pointer(graph: dict, pointer: str, value: Any) -> None:
    parts = pointer.split("/")[1:]
    node = graph
    for part in parts[:-1]:
        node = node[part]
    if parts[-1] not in node:
        raise WorkflowRequestError("declared slot missing")
    node[parts[-1]] = copy.deepcopy(value)


def control_alias(control: Mapping, value: Any) -> Any:
    """w45-s1 item 3 (IMG-254): a select value written in its short form is read as the one option it names: ``"3:4"``
    -> ``"3:4 (Portrait Standard)"`` (the option's leading word, before its label in brackets), or a letter-case
    variant of one option. Ambiguous or unknown values come back unchanged (and are refused with the accepted list)."""
    if control.get("kind") != "select" or type(value) is not str or value in control.get("options", ()):
        return value
    text = value.strip()
    hits = [o for o in control.get("options", ()) if isinstance(o, str)
            and (o.split(" (", 1)[0].strip() == text or o.casefold() == text.casefold())]
    return hits[0] if len(hits) == 1 else value


def canonical_controls(controls: Any, offered: list[Mapping]) -> Any:
    """``controls`` with every short-form select value replaced by the option it names (see ``control_alias``)."""
    if type(controls) is not dict:
        return controls
    by_id = {c.get("id"): c for c in offered if isinstance(c, Mapping)}
    return {name: (control_alias(by_id[name], value) if name in by_id else value) for name, value in controls.items()}


def _load_refusal_text() -> Any:
    """studio_core/refusal_text.py by path (lane w45-s19 item 2): the one sanitiser for caller text in a refusal."""
    path = Path(__file__).resolve().parent.parent / "studio_core" / "refusal_text.py"
    spec = importlib.util.spec_from_file_location("film_suite_refusal_text_" + Path(__file__).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_refusal_text = _load_refusal_text()


def unknown_controls_reason(values: Any, offered: Mapping) -> str:
    """Lane w45-s19 item 2 (cold review s1-s4 Medium): the refusal for control keys the target does not offer. Every
    echoed key is the caller's text: one clean line each (control, bidi and zero-width characters become a space),
    at most 40 characters and 8 keys, so a key such as ``bad\rname`` never puts a control character on the page."""
    unknown = sorted(set(values) - set(offered)) if type(values) is dict else []
    shown = [_refusal_text.one_line(key, 40) for key in unknown[:8]]
    return "controls not offered: " + ", ".join(shown) + (f" and {len(unknown) - 8} more" if len(unknown) > 8 else "")


def _refused_control(reason: str, control: Mapping, accepted: Any) -> WorkflowRequestError:
    error = WorkflowRequestError(reason)
    error.control = control["id"]
    error.accepted = accepted
    return error


def _validate_control(control: Mapping, value: Any) -> None:
    """A refused control names what it takes (w45-s1 item 3, IMG-254): ``accepted`` on the error holds the options
    of a select, the bounds and step of a number, or the type."""
    kind = control["kind"]
    valid = ((kind == "boolean" and type(value) is bool)
             or (kind == "integer" and type(value) is int)
             or (kind == "number" and type(value) in (float, int) and math.isfinite(value))
             or (kind == "textarea" and type(value) is str and len(value) <= 16384 and "\x00" not in value)
             or (kind == "select" and type(value) is str and value in control["options"]))
    if not valid:
        if kind == "select":
            raise _refused_control(f"invalid control: {control['id']} takes one of {len(control['options'])} values",
                                   control, list(control["options"]))
        if kind in ("number", "integer"):
            raise _refused_control(f"invalid control: {control['id']} takes a {kind} from {control['min']} to {control['max']}",
                                   control, {k: control[k] for k in ("kind", "min", "max", "step") if k in control})
        raise _refused_control(f"invalid control: {control['id']} takes a {kind}", control, {"kind": kind})
    if kind in ("number", "integer"):
        bounds = {k: control[k] for k in ("kind", "min", "max", "step") if k in control}
        if not control["min"] <= value <= control["max"]:
            raise _refused_control(f"control out of range: {control['id']} takes {control['min']} to {control['max']}", control, bounds)
        if kind == "integer" and (value - control["min"]) % control.get("step", 1):
            raise _refused_control(f"control not on grid: {control['id']} moves in steps of {control.get('step', 1)} from {control['min']}",
                                   control, bounds)


class QwenImageWorkflowAdapter:
    """Pinned family compilation only; injected transport never drains a queue."""

    def __init__(self, client: Any = None, *, asset_root: Path | None = None, system_prompts: Mapping[str, Any] | None = None):
        self.client = client
        # w41-qwen2: the file contents the caller read from this machine, per task; kept only when they are the
        # pinned official text, so a missing or changed file is the same fact: absent.
        given = system_prompts if isinstance(system_prompts, Mapping) else {}
        self.system_prompts = {task: official_system_prompt(task, given.get(task)) for task in SYSTEM_PROMPT_FILES}
        here = Path(__file__).resolve()
        repository = here.parents[4] / "workflows"
        installed = here.parents[1] / "workflows"
        pinned = repository / "qwen-image-2.1-create-pe-v3-v2" / "manifest.json"
        self.asset_root = Path(asset_root) if asset_root is not None else (repository if pinned.is_file() else installed)

    def _entry(self, target_id: str) -> dict:
        catalog = load_catalog_module().catalog_view()  # shared, read-only
        family = next(f for f in catalog["families"] if f["id"] == "qwen_image_2_1")
        for variant in family["variants"]:
            workflow = variant.get("workflow")
            if workflow and workflow["descriptor"]["target_id"] == target_id:
                return workflow
        raise WorkflowRequestError("workflow target not offered")

    def load_assets(self, target_id: str) -> tuple[dict, dict]:
        entry = self._entry(target_id)
        folder = self.asset_root / target_id
        manifest = _read_asset(folder, "manifest.json", entry["manifest_sha256"])
        graph = _read_asset(folder, "workflow-api.json", entry["api_sha256"])
        if (manifest.get("schema") != "studio.image-workflow/1" or manifest.get("id") != target_id
                or manifest.get("family") != "qwen_image_2_1" or manifest.get("descriptor") != entry["descriptor"]
                or manifest["workflow"]["api_sha256"] != entry["api_sha256"]
                or manifest["workflow"]["node_count"] != len(graph)):
            raise WorkflowRequestError("workflow identity mismatch")
        return manifest, graph

    def compile(self, request: Mapping[str, Any]) -> dict:
        if (type(request) is not dict or set(request) != {"schema", "target_id", "prompt", "controls", "references"}
                or request["schema"] != REQUEST_SCHEMA or type(request["target_id"]) is not str):
            raise WorkflowRequestError("request shape invalid")
        manifest, graph = self.load_assets(request["target_id"])
        prompt = request["prompt"]
        if type(prompt) is not str or not prompt.strip() or len(prompt) > 16384 or "\x00" in prompt:
            raise WorkflowRequestError("prompt invalid")
        # Preserve artist bytes. Role instructions are a separate, visible suffix.
        values = request["controls"]
        offered = {c["id"]: c for c in manifest["descriptor"]["controls"]}
        if type(values) is not dict or set(values) - set(offered):
            raise _refused_control(unknown_controls_reason(values, offered), {"id": "controls"}, sorted(offered))  # w45-s19 item 2
        effective = {}
        for name, control in offered.items():
            effective[name] = copy.deepcopy(values.get(name, control["default"]))
            _validate_control(control, effective[name])
        refs = request["references"]
        if type(refs) is not list or len(refs) > manifest["references"]["max"]:
            raise WorkflowRequestError("reference count invalid")
        editing = manifest["operation"] == "edit"
        roles = next(r["roles"] for r in manifest["descriptor"]["media_roles"] if r["id"] == "references")
        for index, ref in enumerate(refs):
            if (type(ref) is not dict or set(ref) != {"image", "role"}
                    or type(ref["image"]) is not str or not _UPLOAD.fullmatch(ref["image"])
                    or type(ref["role"]) is not str
                    or ref["role"] not in (["target"] if editing and index == 0 else roles)):
                raise WorkflowRequestError("reference image or role invalid")
        if editing and not refs:
            raise WorkflowRequestError("edit target required")
        for slot in manifest["slots"]:
            _set_pointer(graph, slot["pointer"], effective[slot["id"]])
        encoder = graph["490"]["inputs"]
        batch = graph["503"]["inputs"]
        for name in list(encoder):
            if name.startswith("images."):
                del encoder[name]
        batch.clear()
        graph.pop("492")
        role_lines = []
        for index, ref in enumerate(refs):
            node_id = str(manifest["references"]["additional_node_base"] + index)
            if node_id in graph:
                raise WorkflowRequestError("reference node collision")
            graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": ref["image"]}}
            encoder[f"images.image_{index + 1}"] = [node_id, 0]
            batch[f"images.image{index}"] = [node_id, 0]
            role_lines.append(f"<image{index + 1}>: {'edit target; preserve everything not requested' if ref['role'] == 'target' else ref['role'] + ' reference'}.")
        graph["502"]["inputs"]["value"] = prompt + ("\n\nReference roles:\n" + "\n".join(role_lines) if refs else "")
        enhancer = manifest["enhancer"]
        if not refs:
            graph.pop("503")
            graph["504"]["inputs"].pop("image", None)
        if effective["prompt_enhancer"]:
            graph["500"]["inputs"]["clip_name"] = enhancer["i2i_model" if refs else "t2i_model"]
            # w41 img-b F6: the enhancer samples with the run's seed (a fixed 0 gave every picture of a batch the same
            # rewrite), like the area-edit route (qwen_image_edit_adapter ENHANCER_SEED_POINTER, p13-img IMG-130).
            graph[enhancer["generate_node"]]["inputs"]["sampling_mode.seed"] = effective["seed"]
            # w41 img-b F6: only the rewrite reaches the image model. The PE answers {"rewritten_prompt": ...,
            # "wh_ratio": ..., "ratio_follow": ...} (QwenLM prompt_rewrite pe_core.parse_answer; it also accepts the
            # mis-typed "rewrited_prompt"); node 515 flattened every value with ". ", so "16:9" / "<image1>" landed in
            # the prompt. It now keeps the rewritten_prompt string only; an answer without it passes as before.
            graph["515"]["inputs"]["regex_pattern"] = QWEN_PE_REWRITE_PATTERN
            graph["515"]["inputs"]["replace"] = "\\1"
            graph["515"]["inputs"]["count"] = 1
            # w41-qwen: the area-edit route's guard (qwen_enhancer_guard: RegexMatch 911 + ComfySwitchNode 912 on
            # switch 505). A rewrite that is word soup or grounding JSON falls back to the artist's prompt 502.
            load_guard_module().insert(graph, enhancer["switch_node"], WorkflowRequestError)
            official = self.system_prompts["edit" if refs else "t2i"]
            if official is not None:
                # w41-qwen: the rewriter gets Qwen's official system prompt ("required, ships with each model"),
                # here read from this machine (w41-qwen2). Node 501 held a house edit text in both pins and switch
                # 513 sent none. Chosen like the checkpoint (500): the t2i text without references, the edit text
                # with them. Pins stay unchanged.
                graph["501"]["inputs"]["value"] = official
                graph["513"]["inputs"]["switch"] = True
                # w41-qwen: thinking on with the official budget and presence penalty of the chosen checkpoint (it
                # was off, 8192, 0). Node 514 already cuts the think block; a rewrite cut off while thinking comes
                # back empty and the guard passes the artist's prompt.
                for name, value in PE_PROFILES["edit" if refs else "t2i"].items():
                    if name not in graph[enhancer["generate_node"]]["inputs"]:
                        raise WorkflowRequestError("declared slot missing")
                    graph[enhancer["generate_node"]]["inputs"][name] = value
            # w41-qwen2: without its official text the rewriter runs as published after w41 round one: no system
            # prompt (513 off), thinking off, 8192 tokens, presence 0 (the pinned values); guard and parse stay.
            # Thinking and the large budget belong to the official contract; without its system prompt the
            # rewriter does not think for 16k tokens.
        else:
            # OFF is structurally pruned, not just lazy-unselected: an absent PE
            # checkpoint must not block validation or load any enhancer weights.
            graph["505"]["inputs"].pop("on_true")
            for node_id in enhancer["branch_nodes"]:
                graph.pop(node_id, None)
        return graph

    def warnings(self, request: Mapping[str, Any]) -> list[str]:
        """Facts about how this request runs, in the area-edit route's ``warnings`` form ("code: fact"). w41-qwen2:
        with the enhancer on and the chosen rewriter's official system prompt absent on this machine."""
        controls = request.get("controls") if isinstance(request, Mapping) else None
        if not isinstance(controls, Mapping) or controls.get("prompt_enhancer") is not True:
            return []
        task = "edit" if request.get("references") else "t2i"
        if self.system_prompts.get(task) is not None:
            return []
        return [f"enhancer_system_prompt_absent: {SYSTEM_PROMPT_FILES[task]} is not in {SYSTEM_PROMPT_FOLDER} or holds "
                "another text; the rewrite runs without Qwen's system prompt and without thinking (8192 tokens)"]

    def output_size(self, request: dict, references: list[dict]) -> tuple[int, int]:
        manifest, graph = self.load_assets(request["target_id"])
        values = {c["id"]: request["controls"].get(c["id"], c["default"]) for c in manifest["descriptor"]["controls"]}
        if manifest["descriptor"]["output"]["size_policy"] == "first_reference":
            if not references:
                raise WorkflowRequestError("edit target required")
            w, h = references[0]["width"], references[0]["height"]
            resolution = values["reference_resolution"]
            if resolution:
                ratio = w / h
                return max(32, round(math.sqrt(resolution * resolution * ratio) / 32) * 32), max(32, round(math.sqrt(resolution * resolution / ratio) / 32) * 32)
            return max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
        a, b = map(int, values["aspect_ratio"].split(" ")[0].split(":"))
        node = next(n for n in graph.values() if n["class_type"] == "ResolutionSelector")
        multiple = node["inputs"]["multiple"]
        scale = math.sqrt(values["megapixels"] * 1024 * 1024 / (a * b))
        return round(a * scale / multiple) * multiple, round(b * scale / multiple) * multiple

    def static_health(self, request: dict, object_info: Mapping[str, Any], *, graph=None) -> dict:
        """Read-only admission facts for the chosen PE branch; never inference."""
        transformed = graph is not None
        graph = graph if transformed else self.compile(request)
        manifest, _ = self.load_assets(request["target_id"])
        missing_classes, missing_files, schema_mismatches = [], [], []
        for node in graph.values():
            class_type = node["class_type"]
            schema = object_info.get(class_type)
            if not isinstance(schema, Mapping):
                if class_type not in missing_classes:
                    missing_classes.append(class_type)
                continue
            inputs = schema.get("input") or {}
            declared = {**inputs.get("required", {}), **inputs.get("optional", {})}
            for name in ("unet_name", "clip_name", "vae_name", "lora_name"):
                if name not in node["inputs"]:
                    continue
                spec = declared.get(name)
                options = (spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list)
                           else spec[1].get("options") if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], Mapping) else None)
                if not isinstance(options, list):
                    schema_mismatches.append(f"{class_type}.{name}")
                elif not file_listed(node["inputs"][name], options):
                    missing_files.append(node["inputs"][name])
        # w45-s1 item 1 (IMG-253): one rule for every slot (qwen_image_workflow_adapter.slot_problems): what this run
        # sends must be valid live; the recording's step, tooltip or default never refuse.
        problems = slot_problems(graph, manifest, object_info, transformed=transformed)
        schema_mismatches += [f"{p['class_type']}.{p['input']}" for p in problems]
        return {"state": "missing" if missing_classes or missing_files or schema_mismatches else "ready_static",
                "missing_classes": sorted(set(missing_classes)), "missing_files": sorted(set(missing_files)),
                "schema_mismatches": sorted(set(schema_mismatches)), "schema_problems": problems, "inference_tested": False,
                "availability": manifest["descriptor"]["availability"]}

    def submit_body(self, request: dict, client_request_id: str) -> dict:
        if type(client_request_id) is not str or not _TOKEN.fullmatch(client_request_id):
            raise WorkflowRequestError("client request id invalid")
        graph = self.compile(request)
        entry = self._entry(request["target_id"])
        identity = {"target_id": request["target_id"], "client_request_id": client_request_id,
                    "request_sha256": hashlib.sha256(canonical_bytes(request)).hexdigest(),
                    "manifest_sha256": entry["manifest_sha256"], "api_sha256": entry["api_sha256"]}
        return {"prompt": graph, "client_id": client_request_id, "extra_data": {"studio": identity}}

    async def submit(self, request: dict, client_request_id: str) -> str:
        if self.client is None:
            raise WorkflowRequestError("transport is not configured")
        body = self.submit_body(request, client_request_id)
        receipt = await self.client.submit(body["prompt"], client_id=body["client_id"], extra_data=body["extra_data"])
        if (not isinstance(receipt, Mapping) or receipt.get("node_errors")
                or type(receipt.get("prompt_id")) is not str or not receipt["prompt_id"].strip()
                or len(receipt["prompt_id"]) > 256 or any(ord(c) < 32 for c in receipt["prompt_id"])):
            raise WorkflowRequestError("submit receipt invalid")
        return receipt["prompt_id"]

    def effective_prompt(self, entry: dict, expected_body: dict) -> str | None:
        queued = entry.get("prompt") if isinstance(entry, Mapping) else None
        if (not isinstance(queued, (list, tuple)) or len(queued) < 4
                or not graph_owned(queued[2], expected_body["prompt"]) or not echo_owned(queued[3], expected_body["extra_data"])):
            raise WorkflowRequestError("history is not owned by this request")
        manifest, _ = self.load_assets(expected_body["extra_data"]["studio"]["target_id"])
        node = (entry.get("outputs") or {}).get(manifest["outputs"]["effective_prompt"]["node_id"])
        text = node.get("text") if isinstance(node, Mapping) else None
        if not isinstance(text, list) or len(text) != 1 or type(text[0]) is not str:
            return None
        if len(text[0]) > 16384:
            raise WorkflowRequestError("effective prompt too large")
        return text[0]


def create_adapter(system_prompts: Mapping[str, Any] | None = None):
    """Catalog adapter-factory protocol; generic admission has no model branch. ``system_prompts``: the contents of
    SYSTEM_PROMPT_FILES as read from this machine by the caller (w41-qwen2)."""
    return QwenImageWorkflowAdapter(system_prompts=system_prompts)
