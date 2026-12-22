"""Manifest-driven text-to-image compiler for pinned catalog Create targets.

One adapter serves every create-only family whose graph needs no reference
uploads (Anima, FLUX.2 Klein T2I, Ideogram 4, MOSS-Image, FLUX.3 Klein). Every
model difference lives in the pinned manifest: typed slots, the prompt node,
the size node, an optional prompt format check and optional pruned branches.
The artist prompt is written byte-for-byte; the one exception is a JSON-caption
prompt (Ideogram 4), whose same object is written compact (w41 img-b F12).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Mapping

_QWEN = None


def _shared():
    """Reuse the pinned-asset/slot helpers of the Qwen boundary (file-path safe)."""
    global _QWEN
    if _QWEN is None:
        path = Path(__file__).with_name("qwen_image_workflow_adapter.py")
        spec = importlib.util.spec_from_file_location("catalog_create_shared", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _QWEN = module
    return _QWEN


WorkflowRequestError = _shared().WorkflowRequestError
REQUEST_SCHEMA = _shared().REQUEST_SCHEMA
FAMILIES = frozenset({"anima", "flux2_klein", "ideogram4", "moss_image", "flux3_klein", "p_h3_image", "minimax_h3_image"})
# The prompt-upsampler node that reads the artist's words, per target, and the control that switches it on.
UPSAMPLER_CANVAS = {"flux3-klein-sd-create-v1": {"node_id": "32", "control": "prompt_upsampler"}}


class CatalogCreateWorkflowAdapter:
    """Create-only, zero-reference compilation; transport is the generic runtime's."""

    def __init__(self, *, asset_root: Path | None = None):
        here = Path(__file__).resolve()
        repository = here.parents[4] / "workflows"
        installed = here.parents[1] / "workflows"
        pinned = repository / "anima-turbo-create-v1" / "manifest.json"
        self.asset_root = Path(asset_root) if asset_root is not None else (repository if pinned.is_file() else installed)

    def _entry(self, target_id: str) -> tuple[str, dict]:
        catalog = _shared().load_catalog_module().catalog_view()  # shared, read-only
        for family in catalog["families"]:
            if family["id"] not in FAMILIES:
                continue
            for variant in family["variants"]:
                workflow = variant.get("workflow")
                if workflow and workflow["descriptor"]["target_id"] == target_id:
                    return family["id"], workflow
        raise WorkflowRequestError("workflow target not offered")

    def load_assets(self, target_id: str) -> tuple[dict, dict]:
        family, entry = self._entry(target_id)
        folder = self.asset_root / target_id
        manifest = _shared()._read_asset(folder, "manifest.json", entry["manifest_sha256"])
        graph = _shared()._read_asset(folder, "workflow-api.json", entry["api_sha256"])
        if (manifest.get("schema") != "studio.image-workflow/1" or manifest.get("id") != target_id
                or manifest.get("family") != family or manifest.get("operation") != "create"
                or manifest.get("descriptor") != entry["descriptor"]
                or manifest["workflow"]["api_sha256"] != entry["api_sha256"]
                or manifest["workflow"]["node_count"] != len(graph)
                or manifest["references"]["max"] != 0):
            raise WorkflowRequestError("workflow identity mismatch")
        return manifest, graph

    @staticmethod
    def _values(manifest: dict, controls: Any) -> dict:
        offered = {c["id"]: c for c in manifest["descriptor"]["controls"]}
        if type(controls) is not dict or set(controls) - set(offered):
            raise _shared()._refused_control(  # w45-s19 item 2: every echoed key through the shared sanitiser
                _shared().unknown_controls_reason(controls, offered), {"id": "controls"}, sorted(offered))
        values = {}
        for name, control in offered.items():
            values[name] = copy.deepcopy(controls.get(name, control["default"]))
            _shared()._validate_control(control, values[name])
        return values

    def _slot_value(self, slot: Mapping[str, Any], values: dict) -> Any:
        """The value a slot writes into the graph: the control's value (a family adapter may derive it)."""
        return values[slot["id"]]

    def compile(self, request: Mapping[str, Any]) -> dict:
        if (type(request) is not dict or set(request) != {"schema", "target_id", "prompt", "controls", "references"}
                or request["schema"] != REQUEST_SCHEMA or type(request["target_id"]) is not str):
            raise WorkflowRequestError("request shape invalid")
        manifest, graph = self.load_assets(request["target_id"])
        prompt = request["prompt"]
        if type(prompt) is not str or not prompt.strip() or len(prompt) > 16384 or "\x00" in prompt:
            raise WorkflowRequestError("prompt invalid")
        if manifest["prompt"].get("format") == "json_object":
            # Ideogram 4 reads a structured caption; prose is refused, not rewritten.
            try:
                parsed = json.loads(prompt)
            except ValueError as exc:
                raise WorkflowRequestError("prompt must be a JSON object") from exc
            if type(parsed) is not dict or not parsed:
                raise WorkflowRequestError("prompt must be a JSON object")
            # w41 img-b F12: the model was trained on compact captions (official template and maintainer: no
            # indentation, no spaces after separators); pretty JSON is re-serialised, the words stay as written.
            prompt = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        if request["references"] != []:
            raise WorkflowRequestError("reference count invalid")
        values = self._values(manifest, request["controls"])
        for slot in manifest["slots"]:
            _shared()._set_pointer(graph, slot["pointer"], self._slot_value(slot, values))
        graph[manifest["prompt"]["node_id"]]["inputs"]["value"] = prompt
        upsampler = UPSAMPLER_CANVAS.get(request["target_id"])
        if upsampler and values.get(upsampler["control"]):
            # w41 img-b F8: BFL's t2i upsampler plans for a "TARGET CANVAS: W:H" first line (flux3 pup prompts; the
            # pinned system prompt, node 31, says the same). Only the upsampler's input gets it; the caption path
            # (switch on_false) and an upsampler that is off stay exactly as before.
            ratio = str(values["aspect_ratio"]).split(" ")[0]
            graph[upsampler["node_id"]]["inputs"]["prompt"] = f"TARGET CANVAS: {ratio}\n{prompt}"
        for branch in manifest.get("branches", []):
            if not values[branch["control"]]:
                # OFF is structurally pruned: absent weights never block or load.
                graph[branch["switch_node"]]["inputs"].pop("on_true")
                for node_id in branch["nodes"]:
                    graph.pop(node_id)
        return graph

    def output_size(self, request: dict, references: list[dict]) -> tuple[int, int]:
        if references:
            raise WorkflowRequestError("reference count invalid")
        manifest, graph = self.load_assets(request["target_id"])
        values = self._values(manifest, request["controls"])
        a, b = map(int, values["aspect_ratio"].split(" ")[0].split(":"))
        multiple = graph[manifest["size"]["node_id"]]["inputs"]["multiple"]
        scale = math.sqrt(values["megapixels"] * 1024 * 1024 / (a * b))
        return round(a * scale / multiple) * multiple, round(b * scale / multiple) * multiple

    def static_health(self, request: dict, object_info: Mapping[str, Any], *, graph=None) -> dict:
        transformed = graph is not None
        graph = graph if transformed else self.compile(request)
        manifest, _ = self.load_assets(request["target_id"])
        missing_classes, missing_files, schema_mismatches = [], [], []
        for node in graph.values():
            class_type = node["class_type"]
            schema = object_info.get(class_type)
            if not isinstance(schema, Mapping):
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
                elif not _shared().file_listed(node["inputs"][name], options):
                    missing_files.append(node["inputs"][name])
        # w45-s1 item 1 (IMG-253): the one slot rule of the Qwen boundary (slot_problems): what this run sends must be
        # valid live (the run's own sampler / scheduler / file, PR #2 by @ShawnCRMer; numbers inside the live range and
        # grid); the recording's step, tooltip or default never refuse.
        problems = _shared().slot_problems(graph, manifest, object_info, transformed=transformed)
        schema_mismatches += [f"{p['class_type']}.{p['input']}" for p in problems]
        return {"state": "missing" if missing_classes or missing_files or schema_mismatches else "ready_static",
                "missing_classes": sorted(set(missing_classes)), "missing_files": sorted(set(missing_files)),
                "schema_mismatches": sorted(set(schema_mismatches)), "schema_problems": problems, "inference_tested": False,
                "availability": manifest["descriptor"]["availability"]}

    def effective_prompt(self, entry: dict, expected_body: dict) -> str | None:
        queued = entry.get("prompt") if isinstance(entry, Mapping) else None
        if (not isinstance(queued, (list, tuple)) or len(queued) < 4
                or not _shared().graph_owned(queued[2], expected_body["prompt"])
                or not _shared().echo_owned(queued[3], expected_body["extra_data"])):
            raise WorkflowRequestError("history is not owned by this request")
        manifest, _ = self.load_assets(expected_body["extra_data"]["studio"]["target_id"])
        node = (entry.get("outputs") or {}).get(manifest["outputs"]["effective_prompt"]["node_id"])
        text = node.get("text") if isinstance(node, Mapping) else None
        if not isinstance(text, list) or len(text) != 1 or type(text[0]) is not str:
            return None
        if len(text[0]) > 16384:
            raise WorkflowRequestError("effective prompt too large")
        return text[0]


def create_adapter():
    """Catalog adapter-factory protocol; generic admission has no model branch."""
    return CatalogCreateWorkflowAdapter()


def asset_sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
