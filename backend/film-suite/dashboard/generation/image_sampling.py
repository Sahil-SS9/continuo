"""Opt-in native sampling on the existing image Create graphs."""
from __future__ import annotations

from itertools import count

from . import sampling_controls as native
from .image_contract import ContractError, TARGET_ID

H3 = "minimax-h3-image-create-v1"
P_H3 = "p-h3-image-lora-t2i-v1"
QWEN = "qwen-image-2.1-create-pe-v3-v2"
FLUX2 = "flux2-klein-9b-t2i-v1"
KSAMPLERS = {TARGET_ID: "38", "anima-turbo-create-v1": "16", "moss-image-sft-create-v1": "17",
             "flux3-klein-sd-create-v1": "17", QWEN: "487"}
ADVANCED = {P_H3: "20", FLUX2: "22"}
CLASSES = {"BasicScheduler", "CFGGuider", "DisableNoise", "KSamplerSelect", "ManualSigmas", "RandomNoise",
           "SamplerCustomAdvanced", "SplitSigmas", *(kind for kind, _ in native.NOISE_NODES.values())}
KREA_RAW = "krea2-raw-t2i-create"
SUPPORTED = frozenset({*KSAMPLERS, *ADVANCED, H3, KREA_RAW})
NO_SAMPLING = "This workflow does not offer sampling overrides"
FLUX2_CURVE = "FLUX.2 Klein uses Flux2Scheduler for its size-dependent curve"
REFUSALS = {"ideogram4-create-v1": "Ideogram 4 uses the model's own scheduler and a fixed Euler sampler",
            "gpt-image-2-create-v1": "GPT Image has no local sampler"}
PREVIEW_PASSES: dict[str, dict[str, tuple[int, int]]] = {}


def remember_preview_passes(prompt_id, graph, effective):
    if len(passes := (effective.get("sampling") or {}).get("passes", ())) > 1:
        nodes = [node for node, row in graph.items() if row["class_type"] == "SamplerCustomAdvanced"]
        if len(nodes) == len(passes):
            sizes = [row["steps"] for row in passes]
            PREVIEW_PASSES[prompt_id] = {node: (sum(sizes[:i]), sizes[i]) for i, node in enumerate(nodes)}
            if len(PREVIEW_PASSES) > 64:
                PREVIEW_PASSES.pop(next(iter(PREVIEW_PASSES)))


def admit(target, controls, sampling):
    reason = REFUSALS.get(target)
    if target == FLUX2 and "sigmas" in sampling:
        reason = FLUX2_CURVE
    elif target == QWEN and controls.get("denoise", 1) != 1:
        reason = "Qwen sampling overrides are available at denoise 1; this request uses partial denoise"
    elif target == H3 and isinstance(controls.get("megapixels"), (int, float)) and controls["megapixels"] > 16:
        reason = "MiniMax-H3-Image adds a separate refinement above 16 MP"
    elif target not in SUPPORTED and reason is None:
        reason = NO_SAMPLING
    if reason:
        raise ContractError(reason)


def h3_offsets(controls, defaults, sampling):
    """The model split stays only when the request does not replace the passes."""
    steps = controls.get("steps", defaults["steps"])
    if type(steps) is not int or steps < 1:
        return {}  # the base adapter owns invalid step values
    default_switch = min(defaults["switch_at"], steps - 1)
    switch = controls.get("switch_at", default_switch)
    if "passes" in sampling:
        noise_keys = ("lcm_noise", "lcm_noise_end")
        if switch not in (default_switch, defaults["switch_at"]) or any(
                controls.get(key, defaults[key]) != defaults[key] for key in noise_keys):
            raise ContractError("The pass list replaces the model's split and LCM settings")
        switch = default_switch
    elif type(switch) is not int or not 0 < switch < steps:
        raise ContractError("MiniMax-H3-Image uses two nonempty passes with a drawn curve")
    return {"switch_at": switch, "second_pass_start": min(defaults["second_pass_start"], steps - 1)}


def descriptor(target, sampler_options=()):
    if target not in SUPPORTED:
        return {key: {"available": False, "reason": REFUSALS.get(target, NO_SAMPLING)} for key in ("passes", "sigmas")}
    limits = {QWEN: "Denoise is 1", H3: "Megapixels is at most 16"}
    row = {"passes": {"available": True, "max": native.PASS_MAX, "steps": "sum equals run steps", "first_noise": True},
           "sigmas": {"available": True, "length": "steps + 1", "order": "strictly falling from at most 1 to 0"},
           "base_curve": {P_H3: "model_grid", FLUX2: "model_scheduler"}.get(target, "scheduler"),
           "inference_tested": False}
    if target in limits:
        row["condition"] = limits[target]
    if target == H3:
        row["sigmas"]["condition"] = "Without a pass list, the model split has two nonempty passes"
    if target == FLUX2:
        row["sigmas"] = {"available": False, "reason": FLUX2_CURVE}
    if {"dpm_2", "dpm_2_ancestral", "uni_pc", "uni_pc_bh2"}.intersection(sampler_options):
        row["curve_note"] = "Passes split the scheduler's own steps + 1 values; no penultimate sigma is removed."
    return row


def settings(effective):
    sampling = effective.get("sampling")
    if sampling is None:
        return {}
    result = {**sampling, "sampler_overridden": "passes" in sampling, "scheduler_overridden": "sigmas" in sampling}
    if effective.get("workflow", {}).get("target_id") == H3 and "passes" in sampling:
        result["overridden_controls"] = ["switch_at", "lcm_noise", "lcm_noise_end"]
    return {"sampling": result}


def _wire(graph, old, new):
    for node in graph.values():
        for key, value in node["inputs"].items():
            if value == old:
                node["inputs"][key] = list(new)


def _drop_unused(graph, candidates):
    for node_id in candidates:
        if not any(isinstance(v, list) and len(v) == 2 and v[0] == node_id
                   for node in graph.values() for v in node["inputs"].values()):
            graph.pop(node_id)


def apply(graph, target, sampling):
    """Change only the sampling path in a fresh compiled graph; model and conditioning connections survive."""
    index = count(max([1500, *(int(k) for k in graph if k.isdigit())]) + 1)

    def new():
        return str(next(index))

    def add(cls, **inputs):
        node_id = new()
        graph[node_id] = {"class_type": cls, "inputs": inputs}
        return [node_id, 0]

    passes, curve = sampling.get("passes"), sampling.get("sigmas")
    manual = None
    if curve:
        manual = {"class_type": "ManualSigmas", "inputs": {"sigmas": native.curve_text(curve, decimals=native.IMAGE_CURVE_DECIMALS)}}
    if target in KSAMPLERS:
        node_id = KSAMPLERS[target]
        old = graph[node_id]["inputs"]
        graph[node_id] = {"class_type": "CFGGuider", "inputs": {k: old[k] for k in ("model", "positive", "negative", "cfg")}}
        # Move the latent consumers before adding the guider link, which reuses the old node id.
        output = [node_id, 0]
        consumers = [(n["inputs"], k) for n in graph.values() for k, v in n["inputs"].items() if v == output]
        if manual:
            source = [new(), 0]
            graph[source[0]] = manual
        else:
            source = add("BasicScheduler", **{k: old[k] for k in ("model", "scheduler", "steps", "denoise")})
        noise = add("RandomNoise", noise_seed=old["seed"])
        run = {"guider": output, "latent_image": old["latent_image"]}
        if passes:
            latent = native.pass_chain(graph, new, run, source, noise, passes)
        else:
            sampler = [native.ksampler(graph, new, old["sampler_name"]), 0]
            latent = add("SamplerCustomAdvanced", noise=noise, guider=output, sampler=sampler,
                         sigmas=source, latent_image=run["latent_image"])
        for inputs, key in consumers:
            inputs[key] = list(latent)
    else:
        first = "17" if target == H3 else ADVANCED[target]
        run = graph[first]["inputs"]
        source = ["13", 0] if target == H3 else run["sigmas"]
        if manual:
            graph[source[0]] = manual
        if passes:
            last = "7" if target == H3 else first
            latent = native.pass_chain(graph, new, run, source, run["noise"], passes)
            _wire(graph, [last, 0], latent)
            del graph[first]
            if last != first:
                del graph[last]
            _drop_unused(graph, (run["sampler"][0], "14", "15", "16") if target == H3 else (run["sampler"][0],))
    return graph
