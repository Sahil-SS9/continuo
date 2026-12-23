"""studio.controls/1: every control value of the Video, Image, Audio and Cut pages, generated (GEM-245, lane l130-catalog).

One row per value and target: key, label, kind, range or options, default, the modes that take it, what it depends on,
why it is off, the graph input it binds, and the route field and Hermes tool argument that set it (or "unreachable").

Nothing here is a copy. Ranges, options and defaults are read from the sources the pages and the submit read (the
generation registry, the H3 controls descriptor, the workflow manifests, model_catalog.v1.json, the route request
models). The graph input a value binds is MEASURED: the target's own compile runs twice, once with a base request and
once with that one value changed, and the differing node inputs are the binding (a removed node is named too). Where no
module compiles a target in-process (the music, voice, effects and image workflow manifests write declared pointers
themselves), the manifest's own declared pointer is the binding, and the check below reads it from the same place the
compile does. Route fields and tool arguments are checked against the live FastAPI routes and the Hermes tool table.

check() is the standing check: it fails when a graph input Continuo binds has no row, or when a row names a route field
or a tool argument that does not exist. It never talks to ComfyUI, never uploads, never writes.

Standalone module (no package-relative imports): the route area passes the loaded modules in (``sources``).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Mapping

SCHEMA = "studio.controls/1"
UNREACHABLE = "unreachable"
PAGES = (
    ("video", "Video", (("text", "Text"), ("keyframes", "Picture and keyframes"), ("references", "References"),
                        ("continue", "Continue"), ("finish", "Finish and upscale"))),
    ("image", "Image", (("create", "Create"), ("edit", "Edit"), ("upscale", "Upscale"))),
    ("audio", "Audio", (("voice", "Voice"), ("music", "Music"), ("stems", "Stems"), ("effects", "Effects"))),
    ("cut", "Cut", (("edit", "Edit verbs"), ("deliver", "Deliver"))),
)
MEDIA_KINDS = ("keyframes", "image", "video", "audio", "media")
H3_EXTRA_OFF = ("The {target} graph carries no {what}; these controls are built for MiniMax H3 Frames and References "
                "only (h3_controls.TARGET_IDS).")


# --------------------------------------------------------------------------- graph diff


def _diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Node inputs that differ between two compiled graphs, plus nodes added or removed."""
    out: list[dict[str, Any]] = []
    for node_id in sorted(set(before) | set(after), key=lambda n: (len(n), n)):
        a, b = before.get(node_id), after.get(node_id)
        if a is None or b is None:
            node = a or b
            out.append({"node": node_id, "class_type": node.get("class_type"), "input": None,
                        "change": "removed" if b is None else "added"})
            continue
        ia, ib = a.get("inputs", {}), b.get("inputs", {})
        for name in sorted(set(ia) | set(ib)):
            if ia.get(name) != ib.get(name):
                out.append({"node": node_id, "class_type": b.get("class_type"), "input": name})
    return out


def _pointer_entry(graph: Mapping[str, Any], pointer: str) -> dict[str, Any]:
    _blank, node, _inputs, name = pointer.split("/")
    return {"node": node, "class_type": (graph.get(node) or {}).get("class_type"), "input": name}


def _graph_refs(rows: list[dict[str, Any]]) -> set[str]:
    return {f"/{g['node']}/inputs/{g['input']}" for r in rows for g in r["graph"] if g.get("input")}


# --------------------------------------------------------------------------- rows


def _row(page: str, mode: str, target_id: str, control: Mapping[str, Any], *, graph: list[dict[str, Any]],
         route: Any, tool: Any, modes: list[str], depends: list[str] | None = None,
         off: Mapping[str, str] | None = None, source: str, **extra: Any) -> dict[str, Any]:
    row = {"page": page, "mode": mode, "target_id": target_id, "key": control["id"],
           "label": control.get("label") or control["id"], "kind": control.get("kind"),
           "default": copy.deepcopy(control.get("default"))}
    for key in ("min", "max", "step", "options", "unit", "max_chars"):
        if key in control:
            row[key] = copy.deepcopy(control[key])
    row.update({"modes": list(modes), "depends": list(depends or []), "off": dict(off or {}), "graph": graph,
                "route": route, "tool": tool, "source": source})
    row.update(extra)
    return row


def _route(method: str, path: str, field: str) -> dict[str, str]:
    return {"method": method, "path": path, "field": field}


def _tool(name: str, arg: str) -> dict[str, str]:
    return {"name": name, "arg": arg}


# --------------------------------------------------------------------------- Video


_VIDEO_MODE = {"text_to_video": "text", "keyframes_to_video": "keyframes", "references_to_video": "references",
               "video_continuation": "continue"}
_SUBMIT = ("POST", "/submit", "continuo_video_submit")


def _h3_base(target_id: str, h3c: Any) -> dict[str, Any]:
    args = {"prompt": "catalog probe", "duration_seconds": 5, "seed": 1, "aspect_ratio": "16:9 (Widescreen)",
            "megapixels": 0.98, "steps": 12, "sampler_name": "er_sde", "scheduler": "beta"}
    return args


def _h3_changed(key: str, value: Any, control: Mapping[str, Any]) -> Any:
    if control.get("options"):
        others = [o for o in control["options"] if o != value]
        return others[0] if others else None
    if control.get("kind") == "integer":
        return value + 1 if value + 1 <= control.get("max", value + 1) else value - 1
    if control.get("kind") == "textarea":
        return value + " changed"
    return None


def _video_conditioning(src: Mapping[str, Any], registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    h3c, h3k, assets = src["h3c"], src["h3k"], src["assets"]
    rows: list[dict[str, Any]] = []
    extras = h3k.descriptor(None)
    for target_id in h3c.TARGET_IDS:
        target = registry[target_id]
        mode = _VIDEO_MODE[target["mode"]]
        profile, graph = assets(target_id)
        base = _h3_base(target_id, h3c)

        def compiled(args: Mapping[str, Any]) -> dict[str, Any]:
            return h3c.compile_h3_conditioning_request(graph=graph, manifest=profile.manifest, args=dict(args), media={})["graph"]

        ref = compiled(base)
        for control in target["controls"]:
            key = control["id"]
            if control["kind"] in MEDIA_KINDS:
                rows.append(_row("video", mode, target_id, control, graph=_media_graph(h3c, key, graph), route=_route(*_SUBMIT[:2], "args." + key),
                                 tool=_tool(_SUBMIT[2], "args." + key), modes=[mode], source="registry media role; h3_conditioning.media_items"))
                continue
            value = base.get(key, control.get("default"))
            changed = _h3_changed(key, value, control)
            if key == "megapixels":
                changed = 0.4 if base["megapixels"] != 0.4 else 0.98
            if key == "prompt":
                changed = base["prompt"] + " changed"
            if key == "aspect_ratio":
                changed = "1:1 (Square)"
            diff = _diff(ref, compiled({**base, key: changed})) if changed is not None else []
            if key in ("megapixels", "aspect_ratio"):  # both size the canvas: the generator's width/height
                diff = [d for d in diff if d["input"] in ("width", "height")]
            rows.append(_row("video", mode, target_id, control, graph=diff, route=_route(*_SUBMIT[:2], "args." + key),
                             tool=_tool(_SUBMIT[2], "args." + key), modes=[mode], source="generation registry controls; measured by h3_conditioning.compile_h3_conditioning_request"))
        rows.extend(_h3_extra_rows(src, target_id, mode, graph, profile, base, extras))
        rows.append(_row("video", mode, target_id, {"id": "camera", "label": "Camera move", "kind": "camera",
                                                     "default": None, "options": sorted(h3c.CAMERA_MOVES)},
                         graph=[], route=_route(*_SUBMIT[:2], "args.camera"), tool=_tool(_SUBMIT[2], "args.camera"),
                         modes=[mode], source="h3_conditioning.CAMERA_MOVES (written into the prompt, no node input)",
                         note="move, direction, amplitude, speed; the move is written into the prompt text"))
    return rows


def _media_graph(h3c: Any, key: str, graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The loader inputs a media role fills (the module's own node ids)."""
    base = {"keyframes": [h3c._FIRST, h3c._LAST, *[str(h3c._KEYFRAME_LOADER_BASE + i) for i in range(h3c._GUIDE_SLOTS)]],
            "reference_images": [str(h3c._REF_IMAGE_BASE + i) for i in range(h3c.LIMITS["reference_images"])],
            "reference_videos": [str(h3c._REF_VIDEO_BASE + i) for i in range(h3c.LIMITS["reference_videos"])],
            "control_video": [h3c._CONTROL_NODES[1]],
            "reference_audios": [str(h3c._REF_AUDIO_BASE + i) for i in range(h3c.LIMITS["reference_audios"])],
            "sound_track": [h3c._TRACK_LOADER]}.get(key, [])
    out = []
    for node in base:
        if node in graph:
            for name in ("image", "file", "audio", "video"):
                if name in graph[node]["inputs"]:
                    out.append({"node": node, "class_type": graph[node]["class_type"], "input": name})
    if key == "keyframes":
        for i in range(h3c._GUIDE_SLOTS):
            node = str(h3c._GUIDE_BASE + i)
            if node in graph and "frame_idx" in graph[node]["inputs"]:
                out.append({"node": node, "class_type": graph[node]["class_type"], "input": "frame_idx"})
    if key == "sound_track" and h3c._TRACK_GUIDE in graph:
        out.append({"node": h3c._TRACK_GUIDE, "class_type": graph[h3c._TRACK_GUIDE]["class_type"], "input": "frame_idx"})
    return out


_EXTRA_PROBES: dict[str, Any] = {
    "turbo": False, "turbo_strength": 1.0, "sigma_shift_video": 9.0, "sigma_shift_audio": 2.0, "engine": "shark",
    "recipe": "sandwich", "attention": "sage", "sparse": "sla", "cache": "t8",
    "loras": [{"file": "catalog-probe.safetensors", "strength": 0.5}],
}


def _h3_extra_rows(src: Mapping[str, Any], target_id: str, mode: str, graph: Mapping[str, Any], profile: Any,
                   base: Mapping[str, Any], extras: Mapping[str, Any]) -> list[dict[str, Any]]:
    h3c, h3k = src["h3c"], src["h3k"]
    # the reference is the controls path at its defaults (turbo true is the default): one changed value, one diff
    ref = h3c.compile_h3_conditioning_request(graph=graph, manifest=profile.manifest, args={**base, "turbo": True}, media={})["graph"]
    rows = []
    depends = {"turbo_strength": ["needs turbo on (turbo_strength needs turbo on)"],
               "passes": ["needs recipe custom (passes need recipe custom)"],
               "sparsity": ["needs sparse sla or native (sparsity needs sparse sla or native)"],
               "recipe": ["runs on the Native engine only; sandwich and fast_0903 need at least "
                          f"{h3k.RECIPE_A_STEPS + h3k.RECIPE_C_STEPS + 1} steps"],
               "attention": ["leave unset with sparse native (native sparse runs its own attention)"],
               "engine": ["shark needs at least 2 steps"]}
    for control in extras["controls"]:
        key = control["id"]
        item = {k: v for k, v in control.items() if k not in ("evidence", "state", "proof", "section")}
        if isinstance(item.get("options"), list):
            item["options"] = [o["value"] if isinstance(o, dict) else o for o in item["options"]]
        diff: list[dict[str, Any]] = []
        if key in _EXTRA_PROBES:
            probe = {**base, "turbo": True}
            probe[key] = _EXTRA_PROBES[key]
            if key == "sparse":
                probe["sparsity"] = 0.85
            try:
                after = h3c.compile_h3_conditioning_request(graph=graph, manifest=profile.manifest, args=probe, media={})["graph"]
                diff = _diff(ref, after)
            except ValueError as exc:  # the probe value is refused: the row names the refusal
                diff = [{"node": None, "class_type": None, "input": None, "change": "probe refused: " + str(exc)}]
        elif key == "sigmas":
            diff = [{"node": None, "class_type": "ManualSigmas", "input": "sigmas", "change": "added"}]
        elif key == "passes":
            diff = [{"node": None, "class_type": "SamplerCustomAdvanced", "input": None, "change": "added per pass"}]
        elif key == "sparsity":
            diff = [{"node": None, "class_type": "H3SLAAttention", "input": "sparsity_ratio", "change": "added with sparse"}]
        off = {m: H3_EXTRA_OFF.format(target=m, what=item["label"].lower()) for m in ("text", "continue")}
        rows.append(_row("video", mode, target_id, item, graph=diff, route=_route(*_SUBMIT[:2], "args." + key),
                         tool=_tool(_SUBMIT[2], "args." + key), modes=["keyframes", "references"],
                         depends=depends.get(key, []), off=off, source="h3_controls.descriptor; measured by h3_controls.apply_controls",
                         section=control.get("section")))
    rows.extend(_h3_added_constants(src, target_id, mode, graph, profile, base, extras, ref))
    count = extras["count"]
    rows.append(_row("video", mode, target_id, {"id": "count", "label": "Takes per Generate", "kind": "integer",
                                                 "min": count["min"], "max": count["max"], "default": 1},
                     graph=[], route=_route(*_SUBMIT[:2], "args.count"), tool=_tool(_SUBMIT[2], "args.count"),
                     modes=["keyframes", "references"], off={m: H3_EXTRA_OFF.format(target=m, what="batch") for m in ("text", "continue")},
                     source="h3_controls.descriptor count", note="each take seed + index; no node input"))
    return rows


def _h3_added_constants(src: Mapping[str, Any], target_id: str, mode: str, graph: Mapping[str, Any], profile: Any,
                        base: Mapping[str, Any], extras: Mapping[str, Any], ref: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The fixed inputs of every node an H3 extra option adds (recipe splits and samplers, Shark stages, SLA, T8,
    Spectrum, the AdaLN fix): compiled with that option, read from the added nodes. Values only these options set."""
    h3c = src["h3c"]
    probes: list[tuple[str, Any, dict[str, Any]]] = []
    for control in extras["controls"]:
        options = [o["value"] if isinstance(o, dict) else o for o in control.get("options") or []]
        for option in options:
            if option == control.get("default"):
                continue
            extra = {control["id"]: option}
            if control["id"] == "sparse":
                extra["sparsity"] = 0.85 if option == "sla" else 1.3
            if control["id"] == "recipe" and option == "custom":
                extra["passes"] = [{"steps": base["steps"], "sampler": "er_sde", "noise": True}]
            probes.append((control["id"], option, extra))
    probes.append(("loras", "a LoRA", {"loras": [{"file": "catalog-probe.safetensors", "strength": 0.5}]}))
    other = {"steps": base["steps"] + 2, "sparsity": None, "loras": [{"file": "catalog-other.safetensors", "strength": 0.7}]}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for key, option, extra in probes:
        varied = dict(extra)
        if "sparsity" in varied:
            varied["sparsity"] = varied["sparsity"] + 0.05
        if "loras" in varied:
            varied["loras"] = other["loras"]
        if "passes" in varied:
            varied["passes"] = [{"steps": other["steps"], "sampler": "euler", "noise": True}]
        try:
            after = h3c.compile_h3_conditioning_request(graph=graph, manifest=profile.manifest, args={**base, "turbo": True, **extra},
                                                        media={})["graph"]
            again = h3c.compile_h3_conditioning_request(graph=graph, manifest=profile.manifest,
                                                        args={**base, "steps": other["steps"], "turbo": True, **varied}, media={})["graph"]
        except ValueError:
            continue
        for node_id in sorted(set(after) - set(ref), key=lambda n: (len(n), n)):
            node = after[node_id]
            for name, value in sorted(node["inputs"].items()):
                if isinstance(value, list) or (node["class_type"], name, json.dumps(value)) in seen:
                    continue
                if (again.get(node_id) or {}).get("inputs", {}).get(name) != value:
                    continue  # it follows a bound value (steps, sparsity, a LoRA, a pass): that value's row holds it
                seen.add((node["class_type"], name, json.dumps(value)))
                rows.append(_row("video", mode, target_id, {"id": f"{key}={option}:{node['class_type']}.{name}", "label": name,
                                                             "kind": "fixed", "default": value},
                                 graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=["keyframes", "references"], fixed=value,
                                 fixed_at={"node": None, "class_type": node["class_type"], "input": name, "added_by": f"{key}={option}"},
                                 depends=[f"{key} {option}"], source="h3_controls.apply_controls (an added node's fixed input)",
                                 off={mode: f"fixed at {value!r} in the node {key} {option} adds"}))
    return rows


def _video_common(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Values every Video take has that no node input holds: the output folder and name (submit fields), the frame rate
    and the canvas grid (the module's own constants), and the shot chain (Sequence)."""
    h3c = src["h3c"]
    rows = []
    for target_id, mode in _VIDEO_TARGET_MODES.items():
        if mode == "finish":
            continue
        for key, label in (("save_to", "Output folder"), ("requested_basename", "File name")):
            rows.append(_row("video", mode, target_id, {"id": key, "label": label, "kind": "text", "default": None},
                             graph=[], route=_route(*_SUBMIT[:2], key), tool=_tool(_SUBMIT[2], key), modes=[mode],
                             source="SubmitRequest (the take is written into the project's output folder)"))
        rows.append(_row("video", mode, target_id, {"id": "fps", "label": "Frame rate", "kind": "fixed", "default": 24, "unit": "fps"},
                         graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=[mode], fixed=24,
                         source="h3_conditioning.effective_frames (24 fps grid)", off={mode: "the model renders 24 fps"}))
    for target_id in h3c.TARGET_IDS:
        mode = _VIDEO_TARGET_MODES[target_id]
        rows.append(_row("video", mode, target_id, {"id": "canvas.multiple", "label": "Size grid", "kind": "fixed",
                                                     "default": h3c.CANVAS_MULTIPLE, "unit": "px"},
                         graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=[mode], fixed=h3c.CANVAS_MULTIPLE,
                         source="h3_conditioning.CANVAS_MULTIPLE", off={mode: "the canvas is on a 32 px grid"}))
        rows.append(_row("video", mode, target_id, {"id": "keyframes.fit", "label": "Picture fit", "kind": "fixed", "default": "cover"},
                         graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=[mode], fixed="cover (centre crop)",
                         source="h3_conditioning.media_items fit cover", off={mode: "stills and clips are cropped to the frame from the centre"}))
        rows.append(_row("video", mode, target_id, {"id": "chain", "label": "Run as a shot chain", "kind": "action", "default": None},
                         graph=[], route=_route("POST", "/projects/chain/shoot", "chain_id"), tool=_tool("continuo_chain_shoot", "chain_id"),
                         modes=[mode], source="projects/chain_1.py (studio.shot-chain/1; the step is this target)",
                         note="the chain's step takes this target's scalar args"))
    return rows


def _video_text(src: Mapping[str, Any], registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for target_id in ("minimax-h3-t2v", "minimax-h3-t2v-sampling-v2"):
        target = registry[target_id]
        profile, graph = src["assets"](target_id)
        manifest = profile.manifest
        pointers = {k: v["pointer"] for k, v in manifest["parameters"].items()}
        pointers.update({k: v["pointer"] for k, v in (manifest.get("sampling") or {}).items()})
        for control in target["controls"]:
            key = control["id"]
            entry = [_pointer_entry(graph, pointers[key])] if key in pointers else []
            rows.append(_row("video", "text", target_id, control, graph=entry, route=_route(*_SUBMIT[:2], "args." + key),
                             tool=_tool(_SUBMIT[2], "args." + key), modes=["text"], source="generation registry controls; manifest parameters/sampling pointers",
                             **({"note": "the Text target without sampling: steps, sampler and scheduler are graph constants"}
                                if target_id == "minimax-h3-t2v" else {})))
    return rows


def _video_continue(src: Mapping[str, Any], registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    h3x = src["h3x"]
    rows = []
    for target_id in h3x.TARGET_IDS:
        target = registry[target_id]
        profile, graph = src["assets"](target_id)
        role = h3x.ROLES[target_id]
        facts = [{"width": 960, "height": 544, "delivered_frames": 124, "pinned_head_frames": 0, "pinned_tail_frames": 0,
                  "self_id": "a" * 64, "fps": 24, "role": "source"}]
        if role == "bridge":
            facts.append(dict(facts[0], self_id="b" * 64, role="target"))
        staged = ["probe-a.mp4 [temp]", "probe-b.mp4 [temp]"][:len(facts)]
        base = {"prompt": "catalog probe", "duration_seconds": 6, "seed": 1, "steps": 20, "sampler_name": "res_multistep",
                "scheduler": "simple", **{k: "probe.mp4" for k in h3x.MEDIA_KEYS[target_id]}}

        def compiled(args: Mapping[str, Any]) -> dict[str, Any]:
            plan = h3x.validate_args(target_id, args)
            return h3x.compile_request(graph=graph, manifest=profile.manifest, plan=plan, facts=facts, staged=staged)["graph"]

        ref = compiled(base)
        for control in target["controls"]:
            key = control["id"]
            if control["kind"] in MEDIA_KINDS:
                node = h3x._LOAD_SOURCE if key == "source" else h3x._LOAD_TARGET
                entry = [{"node": node, "class_type": graph[node]["class_type"], "input": "clip"}]
            else:
                value = base[key]
                changed = _h3_changed(key, value, control) if key != "prompt" else value + " changed"
                if key == "duration_seconds":  # one more second can land on the same 51-frame grid step
                    changed = value + 3
                entry = _diff(ref, compiled({**base, key: changed}))
            rows.append(_row("video", "continue", target_id, control, graph=entry, route=_route(*_SUBMIT[:2], "args." + key),
                             tool=_tool(_SUBMIT[2], "args." + key), modes=["continue"], source="generation registry controls; measured by h3_continuation.compile_request",
                             direction=role))
        window = [{"node": n, "class_type": graph[n]["class_type"], "input": i}
                  for n in ((h3x._SPEC_BRIDGE_SOURCE, h3x._SPEC_LAST) if role == "bridge" else (h3x._SPEC_LAST,))
                  for i in ("take_from", "take_from_frame")]
        rows.append(_row("video", "continue", target_id, {"id": "source.canvas", "label": "Canvas of the source take",
                                                           "kind": "derived", "default": None},
                         graph=[{"node": h3x._GEN, "class_type": graph[h3x._GEN]["class_type"], "input": i} for i in ("width", "height")],
                         route=_route(*_SUBMIT[:2], "args.source"), tool=_tool(_SUBMIT[2], "args.source"), modes=["continue"],
                         derived=True, source="h3_continuation.compile_request (the source take's width and height)", direction=role,
                         off={"continue": "the source take decides the canvas; a continuation never resizes"}))
        rows.append(_row("video", "continue", target_id, {"id": "source.window", "label": "Held window of the take",
                                                           "kind": "derived", "default": None},
                         graph=window, route=_route(*_SUBMIT[:2], "args.source"), tool=_tool(_SUBMIT[2], "args.source"),
                         modes=["continue"], derived=True, direction=role,
                         source="h3_continuation.window_for (the take's edge on the 17-frame grid)"))
        if role in h3x.SOURCE_FRAME_ROLES:
            rows.append(_row("video", "continue", target_id, {"id": "source_frame", "label": "Continue from frame",
                                                               "kind": "integer", "min": 0, "default": None},
                             graph=[g for g in window if g["node"] == h3x._SPEC_LAST],
                             route=_route(*_SUBMIT[:2], "args.source_frame"), tool=_tool(_SUBMIT[2], "args.source_frame"),
                             modes=["continue"], source="h3_continuation.validate_args optional source_frame", direction=role))
    return rows


def _video_finish(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    h3f, vsr, assets = src["h3f"], src["vsr"], src["assets"]
    rows = []
    profile, graph = assets(h3f.TARGET_ID)
    facts = {"width": 960, "height": 544, "delivered_frames": 124, "pinned_head_frames": 0, "self_id": "a" * 64}
    both = h3f.compile_request(graph=graph, manifest=profile.manifest, plan={"take": "", "upscale": True, "rife": True},
                               facts=facts, staged="probe.mp4")["graph"]
    for key, label in (("upscale", "LBH latent upscale 1.5 MP"), ("rife", "RIFE 48 fps")):
        plan = {"take": "", "upscale": key != "upscale", "rife": key != "rife"}
        after = h3f.compile_request(graph=graph, manifest=profile.manifest, plan=plan, facts=facts, staged="probe.mp4")["graph"]
        rows.append(_row("video", "finish", h3f.TARGET_ID, {"id": key, "label": label, "kind": "boolean",
                                                           "default": key == "upscale"},
                         graph=_diff(both, after), route=_route("POST", "/generation/take/finish", key),
                         tool=_tool("continuo_take_finish", key), modes=["finish"], depends=["at least one of upscale and rife is on"],
                         source="h3_finish.validate_args; measured by h3_finish.compile_request"))
    rows.append(_row("video", "finish", h3f.TARGET_ID, {"id": "source", "label": "Source take", "kind": "derived", "default": None},
                     graph=[{"node": n, "class_type": graph[n]["class_type"], "input": i} for n, i in
                            ((h3f._LOAD, "clip"), (h3f._CUT, "batch_index"), (h3f._CUT, "length"),
                             (h3f._CUT_AUDIO, "start_index"), (h3f._CUT_AUDIO, "duration"))],
                     route=_route("POST", "/generation/take/finish", "studio_job_id"), tool=_tool("continuo_take_finish", "studio_job_id"),
                     modes=["finish"], derived=True, source="h3_finish.compile_request (the take file, its pinned head and delivered frames)"))
    profile, graph = assets(vsr.TARGET_ID)
    options = vsr.settings_options()
    source = {"width": 960, "height": 544, "frames": 124, "fps": 24.0, "audio": True}

    def compiled(settings: Mapping[str, Any]) -> dict[str, Any]:
        plan = vsr.plan(vsr.normalize_settings(dict(settings)), source)
        return vsr.compile_request(graph=graph, manifest=profile.manifest, plan=plan, upload=vsr.upload_name("0" * 64))

    ref = compiled({"model": "x4", "size": "1080p"})
    probes = {"model": ("x2", {"kind": "select", "options": options["model"]}),
              "detail": (0.7, {"kind": "number", **options["detail"]}),
              "size": ("1440p", {"kind": "select", "options": options["size"]}),
              "filter": ("bicubic", {"kind": "select", "options": options["filter"]}),
              "seed": (5, {"kind": "integer", "min": options["seed"]["min"], "max": options["seed"]["max"]})}
    for key, (value, shape) in probes.items():
        rows.append(_row("video", "finish", vsr.TARGET_ID, {"id": key, "label": key, "default": vsr.DEFAULTS[key], **shape},
                         graph=_diff(ref, compiled({"model": "x4", "size": "1080p", key: value})), route=_route("POST", "/generation/take/upscale", key),
                         tool=_tool("continuo_video_upscale", key), modes=["finish"],
                         source="video_upscale.settings_options; measured by video_upscale.compile_request"))
    for key in ("width", "height"):
        rows.append(_row("video", "finish", vsr.TARGET_ID, {"id": key, "label": f"custom {key}", "kind": "integer",
                                                           "min": options["custom"]["min"], "max": options["custom"]["max"], "default": None},
                         graph=[_pointer_entry(graph, profile.manifest["parameters"][key]["pointer"])],
                         route=_route("POST", "/generation/take/upscale", key), tool=_tool("continuo_video_upscale", key),
                         modes=["finish"], depends=["size custom; even"], source="video_upscale.settings_options custom"))
    rows.append(_row("video", "finish", vsr.TARGET_ID, {"id": "source", "label": "Source take", "kind": "derived", "default": None},
                     graph=[{"node": vsr._LOAD, "class_type": graph[vsr._LOAD]["class_type"], "input": "file"}],
                     route=_route("POST", "/generation/take/upscale", "studio_job_id"), tool=_tool("continuo_video_upscale", "studio_job_id"),
                     modes=["finish"], derived=True, source="video_upscale.compile_request (the uploaded take)"))
    for key in ("in_frame", "out_frame"):
        rows.append(_row("video", "finish", vsr.TARGET_ID, {"id": key, "label": key, "kind": "integer", "min": 0, "default": None},
                         graph=[{"node": n, "class_type": graph[n]["class_type"], "input": i} for n, i in
                                ((vsr._CUT, "batch_index"), (vsr._CUT, "length"), (vsr._CUT_AUDIO, "start_index"), (vsr._CUT_AUDIO, "duration"))],
                         route=_route("POST", "/generation/take/upscale", key), tool=_tool("continuo_video_upscale", key),
                         modes=["finish"], depends=["both or neither"], source="video_upscale.SETTING_KEYS"))
    rows += _video_finish_seedvr2(src) + _video_finish_lbh(src)
    return rows


def _video_finish_seedvr2(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """SeedVR2 on /generation/take/upscale with method seedvr2 (VID-226), measured like RelayVSR above."""
    sv2, assets = src["sv2"], src["assets"]
    profile, graph = assets(sv2.TARGET_ID)
    options = sv2.settings_options()
    source = {"width": 960, "height": 544, "frames": 124, "fps": 24.0, "audio": True}
    upload = "filmsuite-vsr-" + "0" * 32 + ".mp4 [temp]"
    route, tool = ("POST", "/generation/take/upscale"), "continuo_video_upscale"

    def compiled(settings: Mapping[str, Any]) -> dict[str, Any]:
        plan = sv2.plan(sv2.normalize_settings(dict(settings)), source)
        return sv2.compile_request(graph=graph, manifest=profile.manifest, plan=plan, upload=upload)

    def row(control: Mapping[str, Any], graph_refs: list[dict[str, Any]], field: str, **extra: Any) -> dict[str, Any]:
        return _row("video", "finish", sv2.TARGET_ID, control, graph=graph_refs, route=_route(*route, field),
                    tool=_tool(tool, field), modes=["finish"], **extra)

    ref = compiled({})
    by_megapixels = compiled({"scale": "megapixels", "megapixels": 2.0})
    rows = [row({"id": "method", "label": "Upscale method", "kind": "select", "options": ["relayvsr", "seedvr2"],
                 "default": "relayvsr"}, [], "method", depends=["seedvr2 runs this graph, relayvsr the RelayVSR graph"],
                source="video_upscale_1.VideoUpscaleRequest.method"),
            row({"id": "scale", "label": "Scale by", "kind": "select", "options": options["scale"],
                 "default": sv2.DEFAULTS["scale"]}, _diff(ref, by_megapixels), "scale", depends=["method seedvr2"],
                source="video_upscale_seedvr2.settings_options; measured by video_upscale_seedvr2.compile_request"),
            row({"id": "multiplier", "label": "Multiplier", "kind": "number", **options["multiplier"],
                 "default": sv2.DEFAULTS["multiplier"]}, _diff(ref, compiled({"multiplier": 1.5})), "multiplier",
                depends=["method seedvr2", "scale multiplier"],
                source="video_upscale_seedvr2.settings_options; measured by video_upscale_seedvr2.compile_request"),
            row({"id": "megapixels", "label": "Megapixels", "kind": "number", **options["megapixels"], "default": None},
                _diff(by_megapixels, compiled({"scale": "megapixels", "megapixels": 3.0})), "megapixels",
                depends=["method seedvr2", "scale megapixels"],
                source="video_upscale_seedvr2.settings_options; measured by video_upscale_seedvr2.compile_request"),
            row({"id": "color", "label": "Colour correction", "kind": "select", "options": options["color"],
                 "default": sv2.DEFAULTS["color"]}, _diff(ref, compiled({"color": "lab"})), "color", depends=["method seedvr2"],
                source="video_upscale_seedvr2.settings_options; measured by video_upscale_seedvr2.compile_request"),
            row({"id": "seed", "label": "Seed", "kind": "integer", "min": options["seed"]["min"], "max": options["seed"]["max"],
                 "default": sv2.DEFAULTS["seed"]}, _diff(ref, compiled({"seed": 5})), "seed", depends=["method seedvr2"],
                source="video_upscale_seedvr2.settings_options; measured by video_upscale_seedvr2.compile_request"),
            row({"id": "source", "label": "Source take", "kind": "derived", "default": None},
                [{"node": sv2._LOAD, "class_type": graph[sv2._LOAD]["class_type"], "input": "file"}], "studio_job_id",
                derived=True, source="video_upscale_seedvr2.compile_request (the uploaded take)")]
    for key in ("in_frame", "out_frame"):
        rows.append(row({"id": key, "label": key, "kind": "integer", "min": 0, "default": None},
                        [{"node": n, "class_type": graph[n]["class_type"], "input": i} for n, i in
                         ((sv2._CUT, "batch_index"), (sv2._CUT, "length"), (sv2._CUT_AUDIO, "start_index"), (sv2._CUT_AUDIO, "duration"))],
                        key, depends=["method seedvr2", "both or neither"], source="video_upscale_seedvr2.SETTING_KEYS"))
    return rows


def _video_finish_lbh(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """LBH at any size and LBH + Refine on /generation/take/finish (VID-010): a finish with megapixels runs this graph."""
    h3u, assets = src["h3u"], src["assets"]
    profile, graph = assets(h3u.TARGET_ID)
    facts = {"width": 960, "height": 544, "delivered_frames": 124, "pinned_head_frames": 0, "self_id": "a" * 64}
    take = "studio:" + "0" * 32
    route, tool = ("POST", "/generation/take/finish"), "continuo_take_finish"

    def compiled(**args: Any) -> dict[str, Any]:
        plan = h3u.validate_args({"take": take, "megapixels": 1.5, "refine": True, "seed": 0, **args})
        return h3u.compile_request(graph=graph, manifest=profile.manifest, plan=plan, facts=facts, staged="probe.mp4",
                                   prompt="probe")["graph"]

    def row(control: Mapping[str, Any], graph_refs: list[dict[str, Any]], field: str, **extra: Any) -> dict[str, Any]:
        return _row("video", "finish", h3u.TARGET_ID, control, graph=graph_refs, route=_route(*route, field),
                    tool=_tool(tool, field), modes=["finish"], **extra)

    ref = compiled()
    at = lambda n, i: {"node": n, "class_type": graph[n]["class_type"], "input": i}  # noqa: E731
    return [row({"id": "megapixels", "label": "LBH size (MP)", "kind": "number", "min": h3u.MEGAPIXELS[0],
                 "max": h3u.MEGAPIXELS[1], "step": 0.01, "default": None}, _diff(ref, compiled(megapixels=2.0)), "megapixels",
                depends=["set: the finish runs LBH at this size; unset: the earlier finish (minimax-h3-finish-v1)"],
                source="h3_upscale.validate_args; measured by h3_upscale.compile_request"),
            row({"id": "refine", "label": "Refine", "kind": "boolean", "default": False}, _diff(ref, compiled(refine=False)),
                "refine", depends=["megapixels set", "the take has a stored prompt"],
                source="h3_upscale.validate_args; measured by h3_upscale.compile_request"),
            row({"id": "seed", "label": "Refine seed", "kind": "integer", "min": 0, "max": h3u.SEED_MAX, "default": 0},
                _diff(ref, compiled(seed=5)), "seed", depends=["megapixels set", "refine on"],
                source="h3_upscale.validate_args; measured by h3_upscale.compile_request"),
            row({"id": "source", "label": "Source take", "kind": "derived", "default": None},
                [at(h3u._LOAD, "clip"), at(h3u._CUT, "batch_index"), at(h3u._CUT, "length"), at(h3u._CUT_AUDIO, "start_index"),
                 at(h3u._CUT_AUDIO, "duration"), at(h3u._CONDITION, "prompt"), at(h3u._CONDITION, "length"),
                 at(h3u._CONDITION, "width"), at(h3u._CONDITION, "height")], "studio_job_id", derived=True,
                source="h3_upscale.compile_request (the take file, its pinned head and delivered frames, its stored prompt; "
                       "Refine's size follows megapixels)")]


# --------------------------------------------------------------------------- Image


def _image_sampling_rows(src, target, family, *, krea=False):
    descriptor = src["image_sampling"].descriptor(target)
    path, tool = (("/projects/image-producer/submit", "continuo_image_submit") if krea else
                  ("/projects/image-producer/workflow-submit", "continuo_image_workflow_submit"))
    for key, label, cls, field in (("passes", "Sampling passes", "SplitSigmas", "step"),
                                    ("sigmas", "Noise curve", "ManualSigmas", "sigmas")):
        support = descriptor[key]
        offered = support["available"]
        yield _row("image", "create", target, {"id": key, "label": label, "kind": "list", "max": support.get("max")},
                   graph=[{"node": None, "class_type": cls, "input": field, "change": "added"}] if offered else [],
                   route=_route("POST", path, key) if offered else UNREACHABLE,
                   tool=_tool(tool, key) if offered else UNREACHABLE, modes=["create"], family=family,
                   off={} if offered else {"create": support["reason"]},
                   depends=[descriptor["condition"]] if "condition" in descriptor else [], source="Native image sampling")


def _image(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    root: Path = src["workflow_root"]
    for target_id, family, variant, descriptor in src["image_entries"]():
        manifest = json.loads((root / target_id / "manifest.json").read_text(encoding="utf-8"))
        graph = json.loads((root / target_id / "workflow-api.json").read_text(encoding="utf-8"))
        slots: dict[str, list[dict[str, Any]]] = {}
        for slot in manifest.get("slots", []):
            slots.setdefault(slot["id"], []).append(slot)
        ops = variant.get("operations") or []
        mode = "edit" if "edit" in ops and "create" not in ops else "create"
        for control in descriptor["controls"]:
            key = control["id"]
            entry = [_pointer_entry(graph, slot["pointer"]) for slot in slots.get(key, ())]
            if not entry and key in ("aspect_ratio", "megapixels") and manifest.get("size"):
                node = manifest["size"]["node_id"]
                entry = [{"node": node, "class_type": graph[node]["class_type"], "input": n} for n in ("width", "height")
                         if n in graph[node]["inputs"]]
            off = {}
            if descriptor.get("availability") == "unavailable":
                off = {mode: descriptor.get("reason") or "unavailable"}
            rows.append(_row("image", mode, target_id, control, graph=entry,
                             route=_route("POST", "/projects/image-producer/workflow-submit", "controls." + key),
                             tool=_tool("continuo_image_workflow_submit", "controls." + key), modes=[mode], off=off,
                             source="model_catalog.v1.json workflow descriptor; manifest slots", family=family))
        prompt = manifest.get("prompt") or {}
        node = prompt.get("node_id")
        rows.append(_row("image", mode, target_id, {"id": "prompt", "label": "Prompt", "kind": "textarea", "default": None, "max_chars": 16384},
                         graph=[{"node": node, "class_type": graph[node]["class_type"], "input": "value"}] if node in graph else [],
                         route=_route("POST", "/projects/image-producer/workflow-submit", "prompt"),
                         tool=_tool("continuo_image_workflow_submit", "prompt"), modes=[mode], family=family,
                         source="manifest prompt node" if node in graph else "written by the family adapter (no declared pointer)"))
        lora = (descriptor.get("capabilities") or {}).get("loras") or {}
        rows.append(_row("image", mode, target_id, {"id": "loras", "label": "LoRAs", "kind": "lora_list", "default": [],
                                                     "max": variant.get("lora_max")},
                         graph=[], route=_route("POST", "/projects/image-producer/workflow-submit", "loras"),
                         tool=_tool("continuo_image_workflow_submit", "loras"), modes=[mode], family=family,
                         off={} if variant.get("lora_max") else {mode: "this model takes no LoRA (catalog lora_max 0)"},
                         source="model_catalog.v1.json lora_max; LoraLoaderModelOnly nodes added per LoRA"))
        if mode == "create":
            rows.extend(_image_sampling_rows(src, target_id, family))
        rows.extend(_graph_constants("image", mode, target_id, graph, rows, family=family))
        refs = manifest.get("references") or {}
        if refs.get("max"):
            rows.append(_row("image", mode, target_id, {"id": "references", "label": "References", "kind": "media", "default": [],
                                                         "max": refs["max"]},
                             graph=[], route=_route("POST", "/projects/image-producer/workflow-submit", "references"),
                             tool=_tool("continuo_image_workflow_submit", "references"), modes=[mode], family=family,
                             source="manifest references (loader nodes added per picture)"))
    rows.extend(_image_sampling_rows(src, "gpt-image-2-create-v1", "gpt_image"))
    rows.extend(_image_edit(src))
    rows.extend(_image_render_spec(src))
    rows.extend(_image_upscale(src))
    return rows


_EDIT_FIELDS = {"image": "source", "instruction": "prompt", "seed": "seed", "negative": "negative",
                "prompt_enhancer": "options.prompt_enhancer"}


def _edit_targets(root: Path) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for folder in sorted(root.iterdir()):
        path = folder / "manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        pointers = manifest.get("mutable_json_pointers")
        if isinstance(pointers, Mapping) and "instruction" in pointers:
            out.append((folder.name, manifest))
    return out


def _image_edit(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The edit operations (/image/edit, continuo_image_edit): each family's pinned edit graph."""
    root: Path = src["workflow_root"]
    rows = []
    for target_id, manifest in _edit_targets(root):
        graph = json.loads((root / target_id / "workflow-api.json").read_text(encoding="utf-8"))
        for key, pointer in manifest["mutable_json_pointers"].items():
            field = _EDIT_FIELDS.get(key)
            rows.append(_row("image", "edit", target_id, {"id": key, "label": key, "kind": "boolean" if key == "prompt_enhancer" else "text",
                                                          "default": False if key == "prompt_enhancer" else None},
                             graph=[_pointer_entry(graph, pointer)],
                             route=_route("POST", "/image/edit", field) if field else UNREACHABLE,
                             tool=_tool("continuo_image_edit", field) if field else UNREACHABLE, modes=["edit"],
                             family=manifest.get("family"), source="edit manifest mutable_json_pointers"))
        rows.extend(_graph_constants("image", "edit", target_id, graph, rows, family=manifest.get("family"),
                                     asserted=manifest.get("fixed_assertions", {})))
    return rows


def _graph_constants(page: str, mode: str, target_id: str, graph: Mapping[str, Any], built: list[dict[str, Any]], *,
                     family: str | None = None, asserted: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every literal node input of one pinned graph that no row binds: a graph constant, listed with its value."""
    listed = _graph_refs([r for r in built if r["target_id"] == target_id])
    rows = []
    for node_id in sorted(graph, key=lambda n: (len(n), n)):
        node = graph[node_id]
        for name, value in sorted((node.get("inputs") or {}).items()):
            pointer = f"/{node_id}/inputs/{name}"
            if isinstance(value, list) or pointer in listed:
                continue
            at = {"node": node_id, "class_type": node.get("class_type"), "input": name}
            rows.append(_row(page, mode, target_id, {"id": f"{node_id}.{name}", "label": name, "kind": "fixed", "default": value},
                             graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=[mode], fixed=value, fixed_at=at, family=family,
                             source="manifest fixed_assertions (re-checked by the compile)" if pointer in (asserted or {}) else "pinned graph constant",
                             off={mode: f"fixed at {value!r} in the pinned graph"}))
    return rows


def _image_render_spec(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Krea 2 Turbo/Raw: the legacy render_spec path (continuo_image_submit), pointers from the runtime mutation files."""
    root: Path = src["workflow_root"]
    spec = src["krea2_spec"]
    rows = []
    raw = json.loads((root / "krea2-raw-t2i-create" / "manifest.json").read_text(encoding="utf-8"))
    raw_graph = json.loads((root / "krea2-raw-t2i-create" / "workflow-api.json").read_text(encoding="utf-8"))
    turbo = json.loads((root / "krea2-turbo-t2i-create" / "manifest.json").read_text(encoding="utf-8"))
    turbo_graph = json.loads((root / "krea2-turbo-t2i-create" / "workflow-api.json").read_text(encoding="utf-8"))
    shapes = {"steps": {"kind": "integer", "min": 1, "max": 100}, "cfg": {"kind": "number", "min": 0.1, "max": 20},
              "sampler": {"kind": "select", "options": list(spec.SAMPLERS)}, "scheduler": {"kind": "select", "options": list(spec.SCHEDULERS)},
              "negative": {"kind": "textarea", "max_chars": 8192}, "seed": {"kind": "integer", "min": 0, "max": 18446744073709551615},
              "width": {"kind": "integer", "min": 16, "max": 4096, "step": 8}, "height": {"kind": "integer", "min": 16, "max": 4096, "step": 8},
              "batch_size": {"kind": "integer", "min": 1, "max": 1}, "prompt": {"kind": "textarea"}}
    runtime = json.loads((root / "krea2-turbo-t2i-create" / "render-mutations.v1.json").read_text(encoding="utf-8"))
    for target_id, graph, pointers, fixed in (
            ("krea2-raw-t2i-create", raw_graph, raw["mutations"], {}),
            ("krea2-turbo-t2i-create", turbo_graph, runtime["mutations"], turbo["fixed_assertions"])):
        rows.extend(_image_sampling_rows(src, target_id, "krea2", krea=True))
        for key, pointer in pointers.items():
            field = key if key in ("prompt", "seed", "width", "height") else "render_spec." + key
            rows.append(_row("image", "create", target_id, {"id": key, "label": key, "default": None, **shapes.get(key, {})},
                             graph=[_pointer_entry(graph, pointer)],
                             route=_route("POST", "/projects/image-producer/submit", field), tool=_tool("continuo_image_submit", field),
                             modes=["create"], source="krea2 runtime mutations; krea2_render_spec.validate_spec",
                             depends=["turbo profile: negative must be empty"] if key == "negative" else []))
        for key, label in (("loras", "LoRAs"), ("files", "Model files")):
            rows.append(_row("image", "create", target_id, {"id": key, "label": label, "kind": "object", "default": None},
                             graph=[], route=_route("POST", "/projects/image-producer/submit", "render_spec." + key),
                             tool=_tool("continuo_image_submit", "render_spec." + key), modes=["create"],
                             source="krea2_render_spec.default_spec_v2 (LoRA nodes inserted; files written into the loaders)"))
        for pointer, value in fixed.items():
            if "/inputs/" not in pointer or pointer in pointers.values():
                continue  # a pinned default the render_spec overwrites is a bound value, not a constant
            entry = _pointer_entry(graph, pointer)
            key = entry["input"]
            rows.append(_row("image", "create", target_id, {"id": key, "label": key, "kind": "fixed", "default": value},
                             graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=["create"], fixed=value,
                             fixed_at=entry, source="manifest fixed_assertions",
                             off={"create": f"fixed at {value!r} in the pinned Turbo graph"}))
    return rows


def _image_upscale(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    up = src["image_upscale"]
    rows = []
    shapes = {"factor": {"kind": "select", "options": list(up.FACTORS)},
              "long_edge": {"kind": "integer", "min": up.LONG_EDGE_MIN, "max": up.OUTPUT_MAX_SIDE, "step": 2},
              "tile_size": {"kind": "select", "options": list(up.TILE_SIZES)},
              "tile_overlap": {"kind": "select", "options": list(up.TILE_OVERLAPS)},
              "color_correction": {"kind": "select", "options": list(up.COLOR_CORRECTIONS)},
              "seed": {"kind": "integer", "min": 0, "max": up.SEED_MAX}}
    image = {"image": up.upload_name("0" * 64), "model": up.MODEL_FILE, "vae": up.VAE_FILE}
    base = {**up.normalize_request({"factor": 2}, (512, 512)), **image}
    ref = up.graph(base, 42)
    probes = {"factor": {"factor": 4}, "long_edge": {"long_edge": 1600}, "tile_size": {"factor": 2, "tile_size": up.TILE_SIZES[0] if up.TILE_SIZES[0] != base["tile_size"] else up.TILE_SIZES[-1]},
              "tile_overlap": {"factor": 2, "tile_overlap": up.TILE_OVERLAPS[0] if up.TILE_OVERLAPS[0] != base["tile_overlap"] else up.TILE_OVERLAPS[-1]},
              "color_correction": {"factor": 2, "color_correction": next(c for c in up.COLOR_CORRECTIONS if c != base["color_correction"])}}
    for key, shape in shapes.items():
        if key == "seed":
            diff = _diff(ref, up.graph(base, 43))
        else:
            diff = _diff(ref, up.graph({**up.normalize_request(probes[key], (512, 512)), **image}, 42))
        rows.append(_row("image", "upscale", up.TARGET_ID, {"id": key, "label": key, "default": up.DEFAULTS.get(key), **shape},
                         graph=diff, route=_route("POST", "/image/upscale", key), tool=_tool("continuo_image_upscale", key),
                         modes=["upscale"], depends=["exactly one of factor and long_edge"] if key in ("factor", "long_edge") else [],
                         source="image_upscale constants; measured by image_upscale.graph"))
    rows.append(_row("image", "upscale", up.TARGET_ID, {"id": "source", "label": "Picture", "kind": "media", "default": None},
                     graph=[{"node": "1", "class_type": ref["1"]["class_type"], "input": "image"}],
                     route=_route("POST", "/image/upscale", "source"), tool=_tool("continuo_image_upscale", "source"), modes=["upscale"],
                     source="image_upscale.graph (the uploaded picture)"))
    return rows


# --------------------------------------------------------------------------- Audio


def _audio(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    voice = src["voice_targets"]
    for target_id in voice.TARGET_IDS:
        target = voice.load_target(target_id, src["workflow_root"])
        manifest, graph = target["manifest"], target["graph"]
        for control in manifest["controls"]:
            key = control["id"]
            rows.append(_row("audio", "voice", target_id, control,
                             graph=[_pointer_entry(graph, manifest["parameters"][key]["pointer"])],
                             route=_route("POST", "/voice/generate", "values." + key), tool=_tool("continuo_voice_generate", "values." + key),
                             modes=["voice"], source="voice manifest controls and parameters pointers",
                             depends=["never accent with dialect"] if key in ("trait_accent", "trait_dialect") else []))
        for key, label in (("text", "Line"), ("words", "Words of the voice clip"), ("reference", "Voice clip"), ("description", "Voice description")):
            entry = manifest.get(key)
            if not isinstance(entry, Mapping) or "pointer" not in entry:
                continue
            field = {"text": "state.lines[].text", "words": "state.voices[].words", "reference": "state.voices[].clip",
                     "description": "state.voices[].description"}[key]
            rows.append(_row("audio", "voice", target_id, {"id": key, "label": label, "kind": "text", "default": None},
                             graph=[_pointer_entry(graph, entry["pointer"])], route=_route("POST", "/voice/state/write", field),
                             tool=_tool("continuo_voice_state_write", field), modes=["voice"],
                             source="voice manifest text/words/reference/description pointers"))
    music = src["music_targets"]
    for target_id in music.TARGET_IDS:
        target = music.load_target(target_id, src["workflow_root"])
        manifest = target["manifest"]
        writes: dict[str, list[dict[str, Any]]] = {}
        for gid, entry in manifest["graphs"].items():
            for slot, pointers in entry["writes"].items():
                for pointer in pointers:
                    writes.setdefault(slot, []).append({**_pointer_entry(target["graphs"][gid], pointer), "graph": gid})
        slot_of = _music_slot_controls(music, manifest, target)
        for control in manifest["controls"]:
            key = control["id"]
            entry = [g for slot in slot_of.get(key, ()) for g in writes.get(slot, [])]
            rows.append(_row("audio", "music", target_id, control, graph=entry,
                             route=_route("POST", "/music/gen/generate", "values." + key), tool=_tool("continuo_music_gen_generate", "values." + key),
                             modes=["music"], source="music manifest controls; measured by music_gen.targets._slots"))
        for model in manifest["models"]:
            role = model.get("role")
            if not role or model.get("find") != "by_name":
                continue
            # The model file is found by name in the engine's own list before each take (never a value).
            rows.append(_row("audio", "music", target_id, {"id": role, "label": "Model file", "kind": "model", "default": model["name"]},
                             graph=writes.get(role, []), route=UNREACHABLE, tool=UNREACHABLE, modes=["music"],
                             source="music manifest models (find by_name); music_gen.targets.find_model_files",
                             off={"music": f"found by name in the engine's {model['folder']} list"}))
        for gid, entry in manifest["graphs"].items():
            for pointer, value in entry["fixed"].items():
                if "/inputs/" not in pointer:
                    continue
                at = _pointer_entry(target["graphs"][gid], pointer)
                rows.append(_row("audio", "music", target_id, {"id": f"{gid}.{at['input']}", "label": at["input"], "kind": "fixed", "default": value},
                                 graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=["music"], fixed=value, fixed_at={**at, "graph": gid},
                                 source="music manifest graphs.fixed", off={"music": f"fixed at {value!r} in the pinned graph"}))
    stems = src["stems"]
    stem_manifest = stems.manifest()
    stem_graph = []
    for split in stem_manifest["splits"]:
        entry, graph = stems.load_split(split)
        stem_graph.append({**_pointer_entry(graph, entry["source_pointer"]), "graph": split})
    rows.append(_row("audio", "stems", "audio-stems-v1", {"id": "path", "label": "Sound file", "kind": "media", "default": None},
                     graph=stem_graph, route=_route("POST", "/audio/stems/start", "path"), tool=_tool("continuo_audio_stems_start", "path"),
                     modes=["stems"], source="audio-stems-v1 splits.*.source_pointer"))
    rows.append(_row("audio", "stems", "audio-stems-v1", {"id": "split", "label": "Split", "kind": "select",
                                                           "options": list(stems.manifest()["splits"]), "default": None},
                     graph=[], route=_route("POST", "/audio/stems/start", "split"), tool=_tool("continuo_audio_stems_start", "split"),
                     modes=["stems"], source="audio-stems-v1 manifest splits", note="each split is its own pinned graph"))
    effects = src["effects"]
    entry, graph = effects.load_apply()
    contract = effects.manifest()["contract"]
    pointers = entry["setting_pointers"]
    rows.append(_row("audio", "effects", "audio-effects-v1", {"id": "path", "label": "Sound file", "kind": "media", "default": None},
                     graph=[_pointer_entry(graph, entry["source_pointer"])], route=_route("POST", "/audio/effects/start", "path"),
                     tool=_tool("continuo_audio_effects_start", "path"), modes=["effects"], source="audio-effects-v1 apply.source_pointer"))
    for key, shape, field in (("chain", {"kind": "text"}, "chain"),
                              ("loudness", {"kind": "select", "options": list(effects.LOUDNESS_MODES)}, "loudness"),
                              ("target_lufs", {"kind": "select", "options": list(contract["loudness_targets"])}, "target_lufs"),
                              ("expected_revision", {"kind": "text"}, "revision")):
        rows.append(_row("audio", "effects", "audio-effects-v1", {"id": key, "label": key, "default": None, **shape},
                         graph=[_pointer_entry(graph, pointers[key])], route=_route("POST", "/audio/effects/start", field),
                         tool=_tool("continuo_audio_effects_start", field), modes=["effects"],
                         depends=["loudness target"] if key == "target_lufs" else [],
                         source="audio-effects-v1 apply.setting_pointers; audio_effects.settings"))
    rows.append(_row("audio", "effects", "audio-effects-v1", {"id": "ceiling_dbtp", "label": "True-peak ceiling", "kind": "fixed",
                                                               "default": contract["ceiling_dbtp"], "unit": "dBTP"},
                     graph=[_pointer_entry(graph, pointers["ceiling_dbtp"])], route=UNREACHABLE, tool=UNREACHABLE, modes=["effects"],
                     fixed=contract["ceiling_dbtp"], source="audio-effects-v1 contract.ceiling_dbtp",
                     off={"effects": "fixed by the manifest; a chain never changes it"}))
    if "automation" in pointers:  # PR #22: knob lanes over the song (audio_effects.automation_doc checks them)
        rows.append(_row("audio", "effects", "audio-effects-v1", {"id": "automation", "label": "Automation lanes", "kind": "lanes",
                                                                   "default": None, "max": effects.AUTOMATION_MAX_LANES,
                                                                   "options": list(effects.AUTOMATION_SHAPES)},
                         graph=[_pointer_entry(graph, pointers["automation"])], route=_route("POST", "/audio/effects/start", "automation"),
                         tool=_tool("continuo_audio_effects_start", "automation"), modes=["effects"],
                         depends=["a chain whose stages have the knobs the lanes name", "comfyui-vst-chain 0.3 or newer"],
                         source="audio-effects-v1 apply.setting_pointers.automation; audio_effects.automation_doc "
                                f"(up to {effects.AUTOMATION_MAX_LANES} lanes, {effects.AUTOMATION_MAX_POINTS} points each; shapes "
                                + ", ".join(effects.AUTOMATION_SHAPES) + ")"))
    return rows


def _music_slot_controls(music: Any, manifest: Mapping[str, Any], target: Mapping[str, Any]) -> dict[str, list[str]]:
    """Which write slots each control feeds, measured through music_gen.targets._slots with one value changed."""
    out: dict[str, list[str]] = {}
    defaults = {c["id"]: (c["default"] or "probe") if c["kind"] == "text" and (c.get("required") or c["id"] in ("notes", "prompt"))
                else c["default"] for c in manifest["controls"]}
    if manifest["engine"] == "foundation1":
        defaults["notes"] = "C4 E4 G4"
    for gid in manifest["graphs"]:
        try:
            base = music._slots(manifest, gid, music.resolve_values(manifest, defaults))
        except ValueError:
            continue
        for control in manifest["controls"]:
            changed = _music_changed(control)
            if changed is None:
                continue
            try:
                after = music._slots(manifest, gid, music.resolve_values(manifest, {**defaults, control["id"]: changed}))
            except ValueError:
                continue
            for slot in after:
                if slot in manifest["graphs"][gid]["writes"] and after[slot] != base.get(slot):
                    out.setdefault(control["id"], [])
                    if slot not in out[control["id"]]:
                        out[control["id"]].append(slot)
    return out


def _music_changed(control: Mapping[str, Any]) -> Any:
    kind, value = control["kind"], control["default"]
    if kind == "boolean":
        return not value
    if kind in ("integer", "number"):
        # A change of one, else of one step (a top-p or a penalty has no room for a whole unit).
        for change in (value + 1, value - 1, value + control["step"], value - control["step"]):
            if control["min"] <= change <= control["max"]:
                return change
        return value - 1
    if kind == "text":
        return (value or "probe") + " changed"
    others = [o for o in control["options"] if o != value]
    return others[0] if others else None


# --------------------------------------------------------------------------- Cut


def _cut(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for verb, (required, optional) in sorted(src["timeline_verbs"]().items()):
        for name in (*required, *optional):
            rows.append(_row("cut", "edit", "timeline", {"id": f"{verb}.{name}", "label": f"{verb} {name}", "kind": "argument",
                                                          "default": None},
                             graph=[], route=_route("POST", "/projects/timeline/apply", f"ops[].{name}"),
                             tool=_tool("continuo_timeline_apply", f"ops[].{name}"), modes=["edit"],
                             depends=[] if name in optional else ["required"], source="timeline/ops*.py _args"))
    schema = src["export_schema"]()
    defs = schema.get("$defs", {})
    for name, prop in schema["properties"].items():
        if name in ("schema", "project_ref", "document", "expected_revision", "sources", "music", "timeline_id", "range"):
            continue
        shape = _json_shape(prop, defs)
        rows.append(_row("cut", "deliver", "timeline-export", {"id": name, "label": name, "default": prop.get("default"), **shape},
                         graph=[], route=_route("POST", "/projects/timeline/export", name), tool=_tool("continuo_timeline_export", name),
                         modes=["deliver"], source="TimelineExportRequest"))
    return rows


def _json_shape(prop: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any]:
    if "enum" in prop:
        return {"kind": "select", "options": list(prop["enum"])}
    if prop.get("type") == "boolean":
        return {"kind": "boolean"}
    if prop.get("type") in ("integer", "number"):
        return {"kind": prop["type"], **{k: prop[v] for k, v in (("min", "minimum"), ("max", "maximum")) if v in prop}}
    return {"kind": "object"}


# --------------------------------------------------------------------------- build


def build(sources: Mapping[str, Any]) -> dict[str, Any]:
    """The whole catalog: every page, mode and target. ``sources`` holds the loaded modules and readers."""
    registry = {t["id"]: t for p in sources["registry"]()["providers"] for t in p["targets"]}
    values: list[dict[str, Any]] = []
    values += _video_text(sources, registry)
    values += _video_conditioning(sources, registry)
    values += _video_continue(sources, registry)
    values += _video_finish(sources)
    values += _video_common(sources)
    values += _video_fixed(sources, values)
    values += _image(sources)
    values += _audio(sources)
    values += _cut(sources)
    catalog = {"schema": SCHEMA,
               "pages": [{"id": pid, "label": label, "modes": [{"id": m, "label": ml} for m, ml in modes]} for pid, label, modes in PAGES],
               "values": values}
    catalog["artist"] = sources["artist"](catalog)
    return catalog


_VIDEO_TARGET_MODES = {"minimax-h3-t2v": "text", "minimax-h3-t2v-sampling-v2": "text", "minimax-h3-frames-v1": "keyframes",
                       "minimax-h3-references-v1": "references", "minimax-h3-extend-mctx-v1": "continue",
                       "minimax-h3-prepend-mctx-v1": "continue", "minimax-h3-bridge-mctx-v1": "continue",
                       "minimax-h3-finish-v1": "finish", "relayvsr-video-upscale-v1": "finish",
                       "seedvr2-video-upscale-v1": "finish", "lbh-video-upscale-v1": "finish"}


def _video_fixed(src: Mapping[str, Any], built: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every value of the Video graphs (GEM-245): each literal node input no row binds is a graph constant, listed with
    its value; the manifest's fixed_assertions (the ones the compile re-checks) say so in ``source``. No route or tool
    sets them."""
    rows = []
    for target_id, mode in _VIDEO_TARGET_MODES.items():
        profile, graph = src["assets"](target_id)
        asserted = profile.manifest.get("fixed_assertions", {})
        listed = _graph_refs([r for r in built if r["target_id"] == target_id])
        for node_id in sorted(graph, key=lambda n: (len(n), n)):
            node = graph[node_id]
            for name, value in sorted(node.get("inputs", {}).items()):
                pointer = f"/{node_id}/inputs/{name}"
                if isinstance(value, list) or pointer in listed:
                    continue
                at = {"node": node_id, "class_type": node.get("class_type"), "input": name}
                rows.append(_row("video", mode, target_id, {"id": f"{node_id}.{name}", "label": name, "kind": "fixed", "default": value},
                                 graph=[], route=UNREACHABLE, tool=UNREACHABLE, modes=[mode], fixed=value, fixed_at=at,
                                 source="manifest fixed_assertions (re-checked by the compile)" if pointer in asserted else "pinned graph constant",
                                 off={mode: f"fixed at {value!r} in the pinned graph"}))
    return rows


def select(catalog: Mapping[str, Any], page: str | None, mode: str | None, target_id: str | None) -> dict[str, Any]:
    """One page / mode / target of the catalog (each filter optional); an unknown page or mode is a refusal."""
    pages = {p["id"]: p for p in catalog["pages"]}
    if page is not None and page not in pages:
        raise ValueError(f"page {page!r} is not one of " + ", ".join(pages))
    if mode is not None:
        known = {m["id"] for p in catalog["pages"] if page in (None, p["id"]) for m in p["modes"]}
        if mode not in known:
            raise ValueError(f"mode {mode!r} is not a mode of " + (page or "any page") + ": " + ", ".join(sorted(known)))
    values = [r for r in catalog["values"] if (page is None or r["page"] == page) and (mode is None or r["mode"] == mode)
              and (target_id is None or r["target_id"] == target_id)]
    out = {"schema": catalog["schema"], "pages": catalog["pages"], "values": values}
    artist = catalog["artist"]
    out["artist"] = {**artist, "rows": [r for r in artist["rows"] if (page is None or r["page"] == page)
                                        and (mode is None or r.get("mode") == mode)]}
    return out


# --------------------------------------------------------------------------- standing check


def check(catalog: Mapping[str, Any], *, bound: Mapping[str, set[str]], routes: Mapping[tuple[str, str], Any],
          tools: Mapping[str, Any], field_ok: Callable[[Any, Mapping[str, Any]], bool],
          tool_ok: Callable[[Mapping[str, Any], Mapping[str, Any]], bool]) -> list[str]:
    """Plain problems: a bound graph input without a row, a row whose route field or tool argument does not exist."""
    problems: list[str] = []
    by_target: dict[str, list[dict[str, Any]]] = {}
    for row in catalog["values"]:
        by_target.setdefault(row["target_id"], []).append(row)
    for target_id, pointers in sorted(bound.items()):
        listed = _graph_refs(by_target.get(target_id, []))
        for pointer in sorted(pointers - listed):
            problems.append(f"{target_id}: the graph input {pointer} is bound but has no catalog entry")
    for row in catalog["values"]:
        where = f"{row['target_id']} {row['key']}"
        route = row["route"]
        if route != UNREACHABLE:
            model = routes.get((route["method"], route["path"]))
            if model is None:
                problems.append(f"{where}: route {route['method']} {route['path']} does not exist")
            elif not field_ok(model, row):
                problems.append(f"{where}: route {route['path']} has no field {route['field']}")
        tool = row["tool"]
        if tool != UNREACHABLE:
            schema = tools.get(tool["name"])
            if schema is None:
                problems.append(f"{where}: tool {tool['name']} does not exist")
            elif not tool_ok(schema, row):
                problems.append(f"{where}: tool {tool['name']} has no argument {tool['arg']}")
    return problems


# --------------------------------------------------------------------------- what Continuo binds, per target


def bound_inputs(src: Mapping[str, Any]) -> dict[str, set[str]]:
    """Every graph input a submit writes, per target, from the declaration the compile itself checks against: the
    manifests' mutable pointers, parameters, slots, writes and setting pointers (never from the catalog rows)."""
    root: Path = src["workflow_root"]
    out: dict[str, set[str]] = {}

    def add(target_id: str, pointer: str) -> None:
        if isinstance(pointer, str) and "/inputs/" in pointer:
            out.setdefault(target_id, set()).add(pointer)

    for folder in sorted(root.iterdir()):
        path = folder / "manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        target_id = folder.name
        pointers = manifest.get("mutable_json_pointers")
        for pointer in (pointers.values() if isinstance(pointers, Mapping) else pointers or ()):
            add(target_id, pointer)
        for entry in (manifest.get("parameters") or {}).values():
            add(target_id, entry.get("pointer") if isinstance(entry, Mapping) else None)
        for slot in manifest.get("slots") or ():
            add(target_id, slot.get("pointer"))
        for key in ("text", "words", "reference", "description"):
            if isinstance(manifest.get(key), Mapping):
                add(target_id, manifest[key].get("pointer"))
        for entry in (manifest.get("graphs") or {}).values():
            for pointers_of in entry.get("writes", {}).values():
                for pointer in pointers_of:
                    add(target_id, pointer)
        apply = manifest.get("apply")
        if isinstance(apply, Mapping):
            add(target_id, apply.get("source_pointer"))
            for pointer in (apply.get("setting_pointers") or {}).values():
                add(target_id, pointer)
        for entry in (manifest.get("splits") or {}).values():
            add(target_id, entry.get("source_pointer"))
        for pointer in (manifest.get("mutations") or {}).values():
            add(target_id, pointer)
    runtime = root / "krea2-turbo-t2i-create" / "render-mutations.v1.json"
    if runtime.is_file():
        for pointer in json.loads(runtime.read_text(encoding="utf-8"))["mutations"].values():
            add("krea2-turbo-t2i-create", pointer)
    profile, _graph = src["assets"]("minimax-h3-t2v-sampling-v2")
    for entry in profile.manifest.get("sampling", {}).values():
        add("minimax-h3-t2v-sampling-v2", entry["pointer"])
    for entry in profile.manifest.get("parameters", {}).values():
        add("minimax-h3-t2v-sampling-v2", entry["pointer"])
    return out


# --------------------------------------------------------------------------- the artist's workflows


CLASSES = ("bound", "fixed", "missing", "unreachable")


def classify(data: Mapping[str, Any], catalog: Mapping[str, Any]) -> dict[str, Any]:
    """His values mapped to catalog keys (controls_artist.v1.json); the class is computed from the catalog:
    bound = a route/tool field sets it; fixed = a graph constant (value from the manifest); unreachable = in the graph,
    no route/tool field; missing = no catalog key (Continuo's graph has no such value). A mapped key the catalog does
    not hold is class "stale" (the check fails on it)."""
    index = {(r["page"], r["target_id"], r["key"]): r for r in catalog["values"]}
    rows = []
    for item in data["values"]:
        for mode, where in item["map"].items():
            row = {"workflow": item["workflow"], "node": item["node"], "label": item["label"], "his_value": item.get("value"),
                   "group": item.get("group"), "page": item["page"], "mode": mode, "note": item.get("note"),
                   "plan": item.get("plan")}
            if where is None:
                row.update({"class": "missing", "target_id": None, "key": None, "for_lane": item.get("for_lane")})
            else:
                target_id, key = where
                found = index.get((item["page"], target_id, key))
                row.update({"target_id": target_id, "key": key})
                if found is None:
                    row["class"] = "stale"
                elif "fixed" in found:
                    row.update({"class": "fixed", "fixed": found["fixed"]})
                elif found.get("derived"):
                    row.update({"class": "fixed", "fixed": "follows " + found["source"]})
                elif found["route"] == UNREACHABLE and found["tool"] == UNREACHABLE:
                    row["class"] = "unreachable"
                else:
                    row.update({"class": "bound", "route": found["route"], "tool": found["tool"],
                                **{k: found[k] for k in ("min", "max", "options", "default") if k in found}})
                    row["his_value_offered"] = _offered(found, item.get("value"))
            rows.append(row)
    counts = {c: sum(1 for r in rows if r["class"] == c) for c in CLASSES}
    counts["rows"] = len(rows)
    values = {c: len({(r["workflow"], r["node"], r["label"]) for r in rows if r["class"] == c}) for c in CLASSES}
    return {"workflows": data["workflows"], "rows": rows, "counts": counts, "counts_by_value": values,
            "counts_24_nov": dict(data["counts_24_nov"]), "note_24_nov": data.get("note_24_nov")}


def _offered(row: Mapping[str, Any], value: Any) -> bool | None:
    """Whether his saved value is one Continuo takes for that key (None: not comparable, e.g. a list or a switch)."""
    if isinstance(value, bool) or value is None or isinstance(value, (list, dict)):
        return None
    if isinstance(row.get("options"), list) and row["options"] and not isinstance(row["options"][0], (dict, list)):
        return value in row["options"] or (isinstance(value, float) and any(
            isinstance(o, (int, float)) and abs(o - value) < 1e-6 for o in row["options"]))
    if isinstance(value, (int, float)) and ("min" in row or "max" in row):
        low, high = row.get("min"), row.get("max")
        return (low is None or value >= low) and (high is None or value <= high)
    return None
