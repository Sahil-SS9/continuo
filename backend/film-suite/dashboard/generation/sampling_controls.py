"""Native ComfyUI pass-list and noise-curve primitives for image and video."""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping

PASS_MAX = 4
PASS_STEPS = (1, 100)
PASS_NOISE = (0.0, 64.0, 1.0)   # s_noise min, max (SamplerLCM's 64 is the smallest maximum of the nodes below), default
PASS_KEYS = frozenset({"steps", "sampler", "noise", "s_noise", "s_noise_end"})
# A pass with its own noise value runs the sampler's own node instead of KSamplerSelect.  Every fixed input is the value
# KSamplerSelect runs with (ComfyUI 0.45.0 comfy_extras/nodes_custom_sampler.py:396-511,585-631 and
# nodes_advanced_samplers.py:89-117; k_diffusion/sampling.py defaults), so only s_noise (and s_noise_end) differ.
NOISE_NODES: dict[str, tuple[str, dict[str, Any]]] = {
    "er_sde": ("SamplerER_SDE", {"solver_type": "ER-SDE", "max_stage": 3, "eta": 1.0}),
    "lcm": ("SamplerLCM", {"noise_clip_std": 0.0}),
    "dpmpp_3m_sde": ("SamplerDPMPP_3M_SDE", {"eta": 1.0, "noise_device": "cpu"}),
    "dpmpp_3m_sde_gpu": ("SamplerDPMPP_3M_SDE", {"eta": 1.0, "noise_device": "gpu"}),
    "dpmpp_2m_sde": ("SamplerDPMPP_2M_SDE", {"solver_type": "midpoint", "eta": 1.0, "noise_device": "cpu"}),
    "dpmpp_2m_sde_gpu": ("SamplerDPMPP_2M_SDE", {"solver_type": "midpoint", "eta": 1.0, "noise_device": "gpu"}),
    "dpmpp_sde": ("SamplerDPMPP_SDE", {"eta": 1.0, "r": 0.5, "noise_device": "cpu"}),
    "dpmpp_sde_gpu": ("SamplerDPMPP_SDE", {"eta": 1.0, "r": 0.5, "noise_device": "gpu"}),
    "euler_ancestral": ("SamplerEulerAncestral", {"eta": 1.0}),
    "dpmpp_2s_ancestral": ("SamplerDPMPP_2S_Ancestral", {"eta": 1.0}),
}
NOISE_END_SAMPLERS = ("lcm",)  # SamplerLCM ramps s_noise to s_noise_end over its pass
CURVE_DECIMALS = 6
IMAGE_CURVE_DECIMALS = 9


def number(value: Any, name: str, low: float, high: float, *, fail=ValueError) -> float:
    if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise fail(f"{name} must be a number from {low:g} to {high:g}")
    return round(float(value), 4)


_PASS_FORM = "{steps, sampler, noise, s_noise?, s_noise_end?}"


def _sampler_name(value: Any) -> bool:
    return type(value) is str and 0 < len(value) <= 64 and all(c.isascii() and (c.isalnum() or c == "_") for c in value) \
        and value == value.lower()


def normalize_passes(value: Any, steps: int, *, fail=ValueError) -> list[dict[str, Any]]:
    """The pass list of recipe custom: at most PASS_MAX passes whose steps add up to the run's steps; the first adds noise."""
    if type(value) is not list or not 1 <= len(value) <= PASS_MAX:
        raise fail(f"passes must be a list of at most {PASS_MAX} passes, each {_PASS_FORM}")
    out = []
    for index, item in enumerate(value):
        name = f"passes[{index}]"
        if not isinstance(item, Mapping):
            raise fail(f"{name} must be {_PASS_FORM}")
        missing = [key for key in ("steps", "sampler", "noise") if key not in item]
        if missing:
            raise fail(f"{name} lacks {', '.join(missing)}; a pass is {_PASS_FORM}")
        unknown = sorted(str(key) for key in item if key not in PASS_KEYS)
        if unknown:
            raise fail(f"{name} has an unknown field ({len(unknown)}); a pass is {_PASS_FORM}")
        count = item["steps"]
        if isinstance(count, bool) or type(count) is not int or not PASS_STEPS[0] <= count <= PASS_STEPS[1]:
            raise fail(f"{name}.steps must be a whole number from {PASS_STEPS[0]} to {PASS_STEPS[1]}")
        sampler = item["sampler"]
        if not _sampler_name(sampler):
            raise fail(f"{name}.sampler must be a sampler name such as er_sde or lcm")
        if type(item["noise"]) is not bool:
            raise fail(f"{name}.noise must be true or false")
        row: dict[str, Any] = {"steps": count, "sampler": sampler, "noise": item["noise"]}
        if "s_noise" in item:
            if sampler not in NOISE_NODES:
                raise fail(f"{name}.s_noise is offered for {', '.join(NOISE_NODES)}; {sampler} runs with its own noise")
            row["s_noise"] = number(item["s_noise"], f"{name}.s_noise", *PASS_NOISE[:2], fail=fail)
        if "s_noise_end" in item:
            if sampler not in NOISE_END_SAMPLERS:
                raise fail(f"{name}.s_noise_end is offered for {', '.join(NOISE_END_SAMPLERS)} only")
            row["s_noise_end"] = number(item["s_noise_end"], f"{name}.s_noise_end", *PASS_NOISE[:2], fail=fail)
        out.append(row)
    if not out[0]["noise"]:
        raise fail("the first pass adds the noise: passes[0].noise must be true")
    total = sum(row["steps"] for row in out)
    if total != steps:
        raise fail(f"the passes add up to {total} steps; steps is {steps}")
    return out


def normalize_sigmas(value: Any, steps: int, *, fail=ValueError, decimals=CURVE_DECIMALS) -> list[float]:
    """A drawn curve: steps + 1 numbers, the first at most 1, each smaller than the one before, the last 0."""
    if type(value) is not list:
        raise fail(f"sigmas must be a list of numbers: {steps + 1} values (steps + 1) falling from at most 1 to 0")
    out: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or type(item) not in (int, float) or not math.isfinite(item) or item < 0:
            raise fail(f"sigmas[{index}] must be a number from 0 to 1")
        out.append(round(float(item), decimals))
    if len(out) != steps + 1:
        raise fail(f"sigmas must hold {steps + 1} values (steps + 1); it holds {len(out)}")
    if out[0] > 1.0:
        raise fail("sigmas[0] must be at most 1")
    for index in range(1, len(out)):
        if out[index] >= out[index - 1]:
            raise fail(f"sigmas must fall from one value to the next (sigmas[{index}] does not, at {decimals} decimals)")
    if out[-1] != 0.0:
        raise fail("sigmas must end at 0")
    return out


def ksampler(g: dict[str, Any], new: Callable[[], str], name: str) -> str:
    nid = new()
    g[nid] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": name}}
    return nid


def _pass_sampler(g: dict[str, Any], new: Callable[[], str], row: Mapping[str, Any]) -> str:
    if "s_noise" not in row and "s_noise_end" not in row:
        return ksampler(g, new, row["sampler"])
    class_type, fixed = NOISE_NODES[row["sampler"]]
    s_noise = row.get("s_noise", PASS_NOISE[2])
    inputs = {**fixed, "s_noise": s_noise}
    if class_type == "SamplerLCM":
        inputs = {"s_noise": s_noise, "s_noise_end": row.get("s_noise_end", s_noise), **fixed}
    nid = new()
    g[nid] = {"class_type": class_type, "inputs": inputs}
    return nid


def pass_chain(g: dict[str, Any], new: Callable[[], str], run: Mapping[str, Any], source: list[Any],
               noise: list[Any], passes: list[Mapping[str, Any]]) -> list[Any]:
    """Split the scheduler's curve at step boundaries and continue each pass from output slot 0."""
    guider, latent = list(run["guider"]), list(run["latent_image"])
    quiet = None
    for index, row in enumerate(passes):
        if index < len(passes) - 1:
            split = new()
            g[split] = {"class_type": "SplitSigmas", "inputs": {"sigmas": list(source), "step": row["steps"]}}
            sigmas, source = [split, 0], [split, 1]
        else:
            sigmas = list(source)
        if not row["noise"] and quiet is None:
            quiet = new()
            g[quiet] = {"class_type": "DisableNoise", "inputs": {}}
        sampler = _pass_sampler(g, new, row)
        nid = new()
        g[nid] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": list(noise) if row["noise"] else [quiet, 0], "guider": list(guider), "sampler": [sampler, 0],
            "sigmas": sigmas, "latent_image": latent}}
        latent = [nid, 0]
    return latent


def curve_text(sigmas: Iterable[float], *, decimals=CURVE_DECIMALS) -> str:
    def precision(v: float) -> int:
        # Short values retain their legacy spelling, even within a higher-precision curve.
        return CURVE_DECIMALS if decimals > CURVE_DECIMALS and v == round(v, CURVE_DECIMALS) else decimals

    return ", ".join(f"{float(v):.{precision(v)}f}" for v in sigmas)
