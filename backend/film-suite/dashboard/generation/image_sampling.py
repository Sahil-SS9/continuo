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
REFUSALS = {"ideogram4-create-v1": "Ideogram 4 uses the model's own scheduler and a fixed Euler sampler",
            "gpt-image-2-create-v1": "GPT Image has no local sampler"}


def admit(target, controls, sampling):
    reason = REFUSALS.get(target)
    if target == FLUX2 and "sigmas" in sampling:
        reason = "FLUX.2 Klein uses Flux2Scheduler for its size-dependent curve"
    elif target == QWEN and controls.get("denoise", 1) != 1:
        reason = "Qwen sampling overrides are available at denoise 1; this request uses partial denoise"
    elif target == H3 and isinstance(controls.get("megapixels"), (int, float)) and controls["megapixels"] > 16:
        reason = "MiniMax-H3-Image adds a separate refinement above 16 MP"
    elif target not in KSAMPLERS and target not in ADVANCED and target != H3 and reason is None:
        reason = "This workflow does not offer sampling overrides"
    if reason:
        raise ContractError(reason)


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
    manual = {"class_type": "ManualSigmas", "inputs": {"sigmas": native.curve_text(curve)}} if curve else None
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
