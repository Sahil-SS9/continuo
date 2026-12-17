"""Effects on one sound file: a saved chain of the artist's own VST3 plugins, run on the local ComfyUI.

One pinned graph in workflows/audio-effects-v1 (manifest + sha256): LoadAudio -> VSTChain -> SaveAudio, where
VSTChain comes from the comfyui-vst-chain node pack the artist installs on the engine machine. Continuo only sends a
chain NAME from the pack's own list plus bounded settings; the pack resolves names in its own folders and never takes
a path. The chain list and the pack's readiness come from the pack's read-only routes (GET /vst_chain/chains and
/vst_chain/health), so reading them never waits behind queued work.

Each result is kept per render key: the chain's revision (from the pack: the chain, the states and presets it uses,
the plugin and pack versions), the source's content sha256, the effective settings, the pinned graph's sha256 and the
engine. An edited chain with the same name gets a new revision, so it renders again; the same request is answered from
the kept file. The result is measured on the returned file with ffmpeg (loudness, true peak, length, channels). The
source is never changed, and nothing is kept on stop or error. The ComfyUI side is injected (``comfy``) so this is
tested offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

# One Windows file-sharing retry rule for replaced state files (studio_core/win_io.py, stdlib, by path).
import importlib.util as _win_io_import
_win_io_spec = _win_io_import.spec_from_file_location("film_suite_audio_effects_win_io", Path(__file__).resolve().parents[1] / "studio_core" / "win_io.py")
_win_io = _win_io_import.module_from_spec(_win_io_spec)
_win_io_spec.loader.exec_module(_win_io)

# One minimal environment for every child process: dashboard/engine_process, loaded by path.
import importlib.util as _child_env_import
_child_env_spec = _child_env_import.spec_from_file_location(
    "film_suite_effects_engine_process", Path(__file__).resolve().parents[1] / "engine_process" / "__init__.py")
_child_env_module = _child_env_import.module_from_spec(_child_env_spec)
_child_env_spec.loader.exec_module(_child_env_module)
child_env = _child_env_module.child_env

# The node package that brings a missing class (node_packages.py beside this file, stdlib, by path).
import importlib.util as _node_packages_import
_node_packages_spec = _node_packages_import.spec_from_file_location("film_suite_audio_effects_node_packages", Path(__file__).resolve().parent / "node_packages.py")
_node_packages = _node_packages_import.module_from_spec(_node_packages_spec)
_node_packages_spec.loader.exec_module(_node_packages)

SCHEMA = "studio.audio-effects/1"
_HERE = Path(__file__).resolve()
WORKFLOW_ROOT = next((p / "workflows" / "audio-effects-v1" for p in (_HERE.parents[4], _HERE.parents[1]) if (p / "workflows" / "audio-effects-v1").is_dir()), _HERE.parents[4] / "workflows" / "audio-effects-v1")
POLL_SECONDS = 1.0
TIMEOUT_SECONDS = 1800.0
# A chain is named the way the pack names it (its file name): no folders, no paths, no inline JSON.
CHAIN_NAME = r"[A-Za-z0-9][\w.-]{0,79}"
LOUDNESS_MODES = ("chain", "off", "target")
# Loudness below this is silence or too short for an integrated value (BS.1770 gating floor).
NOT_MEASURABLE_LUFS = -70.0
TARGET_TOLERANCE_LU = 0.5
# ffmpeg ebur128 true peak (4x) can read about 0.5 dB above a 16x reading on extreme signals (an fs/4 tone read
# -0.5 dBTP where the pack held -1.0), so the post-check allows that much rather than failing at exactly the ceiling.
TRUE_PEAK_TOLERANCE_DB = 0.6


class EffectsError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def manifest(root: Path | None = None) -> dict[str, Any]:
    folder = root or WORKFLOW_ROOT
    try:
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EffectsError("effects_workflow_unreadable", "The effects workflow is unreadable") from exc


def load_apply(root: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The verified (apply entry, graph); the graph's bytes must match the pinned sha256."""
    folder = root or WORKFLOW_ROOT
    entry = manifest(folder)["apply"]
    raw = (folder / entry["api_file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["api_sha256"]:
        raise EffectsError("effects_workflow_changed", "The pinned effects graph does not match its sha256")
    return entry, json.loads(raw.decode("utf-8"))


def check_chain_name(name: Any) -> str:
    if not isinstance(name, str) or not re.fullmatch(CHAIN_NAME, name):
        raise EffectsError("effects_chain_refused", "A chain is chosen by its name from the chain list")
    return name


def settings(loudness: str, target_lufs: float | None, chain_row: Mapping[str, Any]) -> dict[str, Any]:
    """The effective settings, kept apart as the pack keeps them: the chain's own target, off (effects and ceiling, no
    loudness gain), or an explicit target from the manifest's list. The ceiling is fixed by the manifest; a chain can
    never change it (the graph always sends it)."""
    contract = manifest()["contract"]
    if loudness not in LOUDNESS_MODES:
        raise EffectsError("effects_settings_refused", "Loudness is chain, off or target")
    chain_target = ((chain_row.get("defaults") or {}).get("target_lufs")) if isinstance(chain_row, Mapping) else None
    if loudness == "target":
        if not isinstance(target_lufs, (int, float)) or isinstance(target_lufs, bool) or float(target_lufs) not in contract["loudness_targets"]:
            raise EffectsError("effects_settings_refused", "The loudness target is one of " + ", ".join(f"{t:g}" for t in contract["loudness_targets"]) + " LUFS")
        target: float | None = float(target_lufs)
    elif loudness == "chain":
        target = float(chain_target) if isinstance(chain_target, (int, float)) and not isinstance(chain_target, bool) else None
    else:
        target = None
    return {"loudness": loudness, "target_lufs": target, "ceiling_dbtp": float(contract["ceiling_dbtp"])}


# Automation: knobs that move over the song. A lane moves one knob of one chain stage (by its index in the chain and the
# knob's key from that stage's knob list); its points are [seconds, position 0..1, shape], the shape saying how the
# knob travels INTO the point (linear, smooth, hold). The pack reads the same document (comfyui-vst-chain 0.3+).
AUTOMATION_SHAPES = ("linear", "smooth", "hold")
AUTOMATION_MAX_LANES = 64
AUTOMATION_MAX_POINTS = 5000        # per lane (a drawn curve is dense)
AUTOMATION_MAX_TOTAL = 40000
AUTOMATION_MAX_SECONDS = 3 * 3600.0
AUTOMATION_MIN_PACK = (0, 3)


def automation_doc(lanes: Any) -> dict[str, Any] | None:
    """The lanes checked and in one canonical form (times to the millisecond, positions to 1/10000), or None without
    any. The same drawing always gives the same document, so a repeat is the same render."""
    if lanes in (None, []):
        return None
    if not isinstance(lanes, list) or len(lanes) > AUTOMATION_MAX_LANES:
        raise EffectsError("effects_automation_refused", f"Automation is up to {AUTOMATION_MAX_LANES} lanes")
    out, seen, total = [], set(), 0
    for n, lane in enumerate(lanes, 1):
        if not isinstance(lane, Mapping):
            raise EffectsError("effects_automation_refused", f"Lane {n} is not a lane")
        stage, param, points = lane.get("stage"), lane.get("param"), lane.get("points")
        if isinstance(stage, bool) or not isinstance(stage, int) or not 0 <= stage <= 31:
            raise EffectsError("effects_automation_refused", f"Lane {n}: the stage is its place in the chain, from 0")
        if not isinstance(param, str) or not re.fullmatch(KNOB_KEY, param):
            raise EffectsError("effects_automation_refused", f"Lane {n}: the knob is a key from the stage's knob list")
        if (stage, param) in seen:
            raise EffectsError("effects_automation_refused", f"Lane {n}: that knob already has a lane")
        seen.add((stage, param))
        if not isinstance(points, list) or not 1 <= len(points) <= AUTOMATION_MAX_POINTS:
            raise EffectsError("effects_automation_refused", f"Lane {n}: 1 to {AUTOMATION_MAX_POINTS} points")
        total += len(points)
        if total > AUTOMATION_MAX_TOTAL:
            raise EffectsError("effects_automation_refused", f"Automation is up to {AUTOMATION_MAX_TOTAL} points in all")
        rows, last = [], 0.0
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) not in (2, 3):
                raise EffectsError("effects_automation_refused", f"Lane {n}: a point is [seconds, position] or [seconds, position, shape]")
            t, x = point[0], point[1]
            shape = point[2] if len(point) == 3 else "linear"
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")) for v in (t, x)):
                raise EffectsError("effects_automation_refused", f"Lane {n}: point values are numbers")
            t, x = round(float(t), 3), round(float(x), 4)
            if not 0.0 <= t <= AUTOMATION_MAX_SECONDS or t < last:
                raise EffectsError("effects_automation_refused", f"Lane {n}: point times are in order, from 0 s")
            if not 0.0 <= x <= 1.0:
                raise EffectsError("effects_automation_refused", f"Lane {n}: a knob position is from 0 to 1")
            if shape not in AUTOMATION_SHAPES:
                raise EffectsError("effects_automation_refused", f"Lane {n}: a shape is linear, smooth or hold")
            rows.append([t, x] if shape == "linear" else [t, x, shape])
            last = t
        out.append({"stage": stage, "param": param, "points": rows})
    out.sort(key=lambda lane_: (lane_["stage"], lane_["param"]))
    return {"lanes": out}


def automation_facts(doc: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What a render's settings record of its automation: how many lanes and the drawing's digest (never the points)."""
    if not doc:
        return None
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return {"lanes": len(doc["lanes"]), "digest": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


# Preview: only IN -> OUT of the song, with a short run-up before IN so reverb and delay tails are already sounding,
# which is cut off the result. Loudness is off for a preview: a short piece matched to a target would not sound as the
# whole song does.
PREVIEW_MAX_SECONDS = 60.0
PREVIEW_RUN_UP = 2.0


def lane_position(points: list[list[Any]], t: float) -> float:
    """A lane's knob position at time t, as the pack computes it (linear, smooth = raised cosine, hold)."""
    import math
    if t <= points[0][0]:
        return float(points[0][1])
    for i in range(1, len(points)):
        t1, x1 = points[i][0], points[i][1]
        if t < t1:
            t0, x0 = points[i - 1][0], points[i - 1][1]
            shape = points[i][2] if len(points[i]) > 2 else "linear"
            f = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            f = (1 - math.cos(math.pi * f)) / 2 if shape == "smooth" else (0.0 if shape == "hold" else f)
            return float(x0 + (x1 - x0) * f)
    return float(points[-1][1])


def automation_window(doc: Mapping[str, Any] | None, start: float, seconds: float) -> dict[str, Any] | None:
    """The lanes as they sound from `start` for `seconds`, on a clock that starts at 0 there: the knob position at the
    window's start, the points inside it, and the position at its end (so the window plays exactly as the song does)."""
    if not doc:
        return None
    end = start + seconds
    lanes = []
    for lane in doc["lanes"]:
        pts = lane["points"]
        rows = [[0.0, round(lane_position(pts, start), 4)]]
        for p in pts:
            if start < p[0] < end:
                rows.append([round(p[0] - start, 3), p[1], *p[2:]])
        rows.append([round(seconds, 3), round(lane_position(pts, end), 4)])
        lanes.append({"stage": lane["stage"], "param": lane["param"], "points": rows})
    return {"lanes": lanes}


def pack_can_automate(pack_health: Mapping[str, Any] | None) -> bool:
    version = str((pack_health or {}).get("pack_version") or "")
    try:
        return tuple(int(part) for part in version.split(".")[:2]) >= AUTOMATION_MIN_PACK
    except ValueError:
        return False


def compile_graph(source_name: str, chain: str, effective: Mapping[str, Any], revision: str, root: Path | None = None,
                  automation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    entry, graph = load_apply(root)

    def put(pointer: str, value: Any) -> None:
        _blank, node, _inputs, key = pointer.split("/")
        graph[node]["inputs"][key] = value

    put(entry["source_pointer"], source_name)
    pointers = entry["setting_pointers"]
    put(pointers["chain"], check_chain_name(chain))
    put(pointers["loudness"], {"chain": "chain default", "off": "off", "target": "target"}[effective["loudness"]])
    if effective["loudness"] == "target":
        put(pointers["target_lufs"], float(effective["target_lufs"]))
    put(pointers["ceiling_dbtp"], float(effective["ceiling_dbtp"]))
    put(pointers["expected_revision"], str(revision))
    if automation:  # only with lanes: a render without automation sends the graph exactly as before
        put(pointers["automation"], json.dumps(automation, separators=(",", ":")))
    for item in graph.values():
        item.pop("_meta", None)
    return graph


def render_key(*, revision: str, source_digest: str, effective: Mapping[str, Any], engine: str, root: Path | None = None) -> str:
    """What a kept result answers for: the chain's revision, the source bytes, the effective settings, the pinned graph
    and the engine. Any of them changing is a new render."""
    entry, _graph = load_apply(root)
    blob = json.dumps({"revision": revision, "source": source_digest, "settings": dict(effective), "graph": entry["api_sha256"],
                       "engine": engine}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def chain_rows(answer: Any) -> list[dict[str, Any]]:
    """The pack's chain list, reduced to what the page shows: name, description, stages, defaults, revision, whether it
    can run and why not. Anything that is not a valid name is dropped (a pack answer never brings a path in)."""
    rows = []
    listed = answer.get("chains") if isinstance(answer, Mapping) else None
    for row in listed if isinstance(listed, list) else []:
        if not isinstance(row, Mapping) or not isinstance(row.get("name"), str) or not re.fullmatch(CHAIN_NAME, row["name"]):
            continue
        defaults = row.get("defaults") if isinstance(row.get("defaults"), Mapping) else {}
        target = defaults.get("target_lufs")
        rows.append({"name": row["name"], "description": str(row.get("description") or "")[:300],
                     "stages": [str(s)[:80] for s in (row.get("stages") or []) if isinstance(s, str)][:32],
                     "defaults": {"target_lufs": float(target) if isinstance(target, (int, float)) and not isinstance(target, bool) else None},
                     "revision": str(row.get("revision") or ""), "runnable": row.get("runnable") is True and bool(row.get("revision")),
                     "reason": (str(row.get("reason"))[:300] if row.get("reason") else None)})
    return rows


# A plugin is named the way the pack names it (its installed bundle name): never a folder or a path.
PLUGIN_NAME = r"[^/\\:\x00-\x1f]{1,120}"
BUILTIN_NAME = r"[A-Za-z][A-Za-z0-9]{0,39}"
PLUGIN_KINDS = ("effect", "instrument", "unknown")


def plugin_list(answer: Any) -> dict[str, Any]:
    """The pack's plugin list (GET /vst_chain/plugins, pack 0.3+), reduced to name, kind and vendor; anything that looks
    like a path is dropped. Built-in effects are listed apart."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("plugins"), list):
        raise EffectsError("effects_browser_unavailable", "The engine's VST chain pack is older than 0.3: it cannot list plugins")
    rows = []
    for row in answer["plugins"]:
        if not isinstance(row, Mapping) or not isinstance(row.get("name"), str) or not re.fullmatch(PLUGIN_NAME, row["name"]):
            continue
        vendor = row.get("vendor")
        rows.append({"name": row["name"], "kind": row.get("kind") if row.get("kind") in PLUGIN_KINDS else "unknown",
                     "vendor": vendor[:80] if isinstance(vendor, str) and re.fullmatch(PLUGIN_NAME, vendor) else None})
    builtins = [b for b in (answer.get("builtins") or []) if isinstance(b, str) and re.fullmatch(BUILTIN_NAME, b)]
    return {"plugins": rows[:5000], "builtins": builtins[:64]}


def chain_detail(answer: Any) -> dict[str, Any]:
    """One chain's stages as the chain builder shows them (GET /vst_chain/chain): kind, name, bypass, mix, a short text
    of its kept settings; editable is false for a chain written by hand with paths."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("stages"), list) or not isinstance(answer.get("name"), str):
        raise EffectsError("effects_browser_unavailable", "The engine's VST chain pack is older than 0.3: it cannot read chains")
    stages = []
    for row in answer["stages"][:32]:
        if not isinstance(row, Mapping):
            continue
        mix = row.get("stage_mix")
        stages.append({"index": int(row.get("index", len(stages))) if isinstance(row.get("index"), int) else len(stages),
                       "kind": "builtin" if row.get("kind") == "builtin" else "plugin", "name": str(row.get("name") or "?")[:120],
                       "bypass": row.get("bypass") is True,
                       "stage_mix": float(mix) if isinstance(mix, (int, float)) and not isinstance(mix, bool) else 1.0,
                       "settings": str(row.get("settings") or "")[:120]})
    return {"name": answer["name"], "revision": str(answer.get("revision") or "")[:80], "description": str(answer.get("description") or "")[:300],
            "editable": answer.get("editable") is True, "example": answer.get("example") is True, "runnable": answer.get("runnable") is True,
            "reason": str(answer["reason"])[:300] if answer.get("reason") else None, "stages": stages}


KNOB_KEY = r"[A-Za-z_][A-Za-z0-9_]{0,99}"
_KNOB_TEXT = re.compile(r"[\x00-\x1f\x7f]")


def _knob_text(value: Any, limit: int) -> str:
    return _KNOB_TEXT.sub("", str(value))[:limit]


def stage_knobs(answer: Any) -> dict[str, Any]:
    """One stage's knobs as the chain builder shows them (POST /vst_chain/stage_knobs, pack 0.4+): key, the plugin's own
    label, position 0..1, its text now, and a table of its text per step or per percent; a built-in knob carries its
    range and scale instead (the page computes its value)."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("knobs"), list):
        raise EffectsError("effects_browser_unavailable", "The engine's VST chain pack is older than 0.4: it cannot list knobs")
    knobs = []
    for row in answer["knobs"][:2048]:
        if not isinstance(row, Mapping) or not isinstance(row.get("param"), str) or not re.fullmatch(KNOB_KEY, row["param"]):
            continue
        pos = row.get("position")
        if isinstance(pos, bool) or not isinstance(pos, (int, float)) or not 0.0 <= float(pos) <= 1.0:
            continue
        knob: dict[str, Any] = {"param": row["param"], "label": _knob_text(row.get("label") or row["param"], 80),
                                "position": float(pos), "text": _knob_text(row.get("text") or "", 40)}
        steps = row.get("steps")
        if isinstance(steps, int) and not isinstance(steps, bool) and 1 < steps <= 64:
            knob["steps"] = steps
        table = row.get("table")
        if isinstance(table, list) and len(table) == (knob.get("steps") or 101):
            knob["table"] = [_knob_text(t, 24) for t in table]
        rng, scale = row.get("range"), row.get("scale")
        if (isinstance(rng, list) and len(rng) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in rng)
                and scale in ("lin", "log", "int")):
            knob["range"], knob["scale"] = [float(rng[0]), float(rng[1])], scale
        if row.get("locked"):
            knob["locked"] = _knob_text(row["locked"], 80)
        knobs.append(knob)
    return {"label": _knob_text(answer.get("label") or "", 120), "kind": "builtin" if answer.get("kind") == "builtin" else "plugin",
            "count": int(answer["count"]) if isinstance(answer.get("count"), int) else len(knobs), "knobs": knobs}


def readiness(*, reachable: bool, object_info: Mapping[str, Any] | None, pack_health: Mapping[str, Any] | None,
              chains: list[dict[str, Any]] | None, chain: str | None = None) -> dict[str, Any]:
    """One state the page and Hermes can name: engine_unreachable, pack_missing, engine_not_ready, no_chains,
    chain_unavailable or ready (each with a reason in words)."""
    entry, _graph = load_apply()
    if not reachable:
        return {"ready": False, "state": "engine_unreachable", "reason": "The engine is not reachable"}
    missing = [name for name in entry["required_classes"] if object_info is None or name not in object_info]
    if missing:
        return {"ready": False, "state": "pack_missing", "reason": "The VST chain node pack is not installed in ComfyUI ("
                + ", ".join(missing) + " missing)" + _node_packages.missing_node_reason(missing)}
    if not isinstance(pack_health, Mapping) or pack_health.get("ok") is not True:
        lacking = [str(m) for m in (pack_health or {}).get("missing") or []] if isinstance(pack_health, Mapping) else []
        return {"ready": False, "state": "engine_not_ready", "reason": "The VST chain engine cannot run" + (": " + ", ".join(lacking)[:200] if lacking else "")}
    usable = [row for row in chains or [] if row["runnable"]]
    if not usable:
        return {"ready": False, "state": "no_chains", "reason": "No chain can run on the engine"}
    if chain is not None:
        row = next((r for r in chains or [] if r["name"] == chain), None)
        if row is None or not row["runnable"]:
            return {"ready": False, "state": "chain_unavailable", "reason": (row or {}).get("reason") or "That chain is not on the engine"}
    return {"ready": True, "state": "ready", "reason": None}


def _ffprobe(ffmpeg: str | os.PathLike[str]) -> str:
    return str(Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix))


def probe(path: Path, ffmpeg: str | os.PathLike[str]) -> dict[str, Any]:
    """Channels, sample rate and seconds of the first audio stream."""
    done = subprocess.run([_ffprobe(ffmpeg), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate:format=duration",
                           "-of", "json", str(path)], capture_output=True, text=True, timeout=60, check=False, env=child_env())
    try:
        info = json.loads(done.stdout or "{}")
        stream = (info.get("streams") or [{}])[0]
        return {"channels": int(stream["channels"]), "sample_rate": int(stream["sample_rate"]), "seconds": round(float(info["format"]["duration"]), 3)}
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise EffectsError("effects_decode_failed", "The sound file could not be read") from exc


def check_source(path: Path, ffmpeg: str | os.PathLike[str]) -> dict[str, Any]:
    """Mono or stereo only, refused before anything is queued (the pack refuses it too)."""
    info = probe(path, ffmpeg)
    limit = int(manifest()["contract"]["max_channels"])
    if not 1 <= info["channels"] <= limit:
        raise EffectsError("effects_too_many_channels", f"Effects take mono or stereo sound; this file has {info['channels']} channels")
    return info


def loudness_of(path: Path, ffmpeg: str | os.PathLike[str]) -> tuple[float | None, float | None]:
    """(integrated LUFS or None when not measurable, true peak in dBTP or None) of a sound file, by ffmpeg's ebur128."""
    done = subprocess.run([str(ffmpeg), "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                          capture_output=True, text=True, timeout=600, check=False, env=child_env())
    if done.returncode != 0:
        raise EffectsError("effects_measure_failed", "The result could not be measured")
    summary = done.stderr.rsplit("Summary:", 1)[-1]
    lufs = re.search(r"I:\s+(-?[\d.]+|-inf)\s+LUFS", summary)
    peak = re.search(r"True peak:\s+Peak:\s+(-?[\d.]+|-inf)\s+dBFS", summary)
    value = float(lufs.group(1)) if lufs and lufs.group(1) != "-inf" else None
    tp = float(peak.group(1)) if peak and peak.group(1) != "-inf" else None
    return (None if value is None or value <= NOT_MEASURABLE_LUFS else round(value, 1)), (None if tp is None else round(tp, 1))


def measure(path: Path, source: Mapping[str, Any], effective: Mapping[str, Any], ffmpeg: str | os.PathLike[str]) -> dict[str, Any]:
    """What the returned file IS, against the source and the settings: length, channels, loudness and true peak.
    Loudness is a target, not a promise: short or silent sound has no integrated value ("not_measurable")."""
    info = probe(path, ffmpeg)
    lufs, true_peak = loudness_of(path, ffmpeg)
    target = effective.get("target_lufs")
    if target is None:
        status = "off" if lufs is not None else "not_measurable"
    elif lufs is None:
        status = "not_measurable"
    else:
        status = "target_met" if abs(lufs - float(target)) <= TARGET_TOLERANCE_LU else "target_missed"
    ceiling = float(effective["ceiling_dbtp"])
    return {"seconds": info["seconds"], "channels": info["channels"], "sample_rate": info["sample_rate"],
            "source_seconds": source.get("seconds"), "source_channels": source.get("channels"),
            "longer_by_seconds": round(max(0.0, info["seconds"] - float(source.get("seconds") or 0.0)), 3),
            "lufs": lufs, "true_peak_dbtp": true_peak, "loudness_status": status,
            "ceiling_held": None if true_peak is None else true_peak <= ceiling + TRUE_PEAK_TOLERANCE_DB}


def _engine_error(done: Mapping[str, Any]) -> str:
    messages = [m for m in (done.get("status") or {}).get("messages") or [] if isinstance(m, list) and m and m[0] == "execution_error"]
    detail = (messages[0][1] or {}).get("exception_message", "") if messages else ""
    line = str(detail).strip().splitlines()[0][:160] if str(detail).strip() else ""
    # The pack's own words, without its prefix; a path never reaches the page (the pack's strict mode carries none).
    line = re.sub(r"^vst-chain:\s*", "", line)
    return ("The engine stopped: " + line) if line else "The engine stopped"


def run(*, source: Path, source_info: Mapping[str, Any], source_digest: str, chain: str, revision: str, effective: Mapping[str, Any], comfy: Any, out_dir: Path,
        ffmpeg: str | os.PathLike[str], on_progress: Callable[[float, str], None] = lambda _f, _s: None,
        should_stop: Callable[[], bool] = lambda: False, clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep, automation: Mapping[str, Any] | None = None, trim_head: float = 0.0, keep_seconds: float | None = None) -> dict[str, Any]:
    """One chain on one file, blocking. Returns the kept result; on stop or error nothing is kept."""
    started = clock()
    entry, _graph = load_apply()
    data = source.read_bytes()
    name = hashlib.sha256(data).hexdigest() + source.suffix.lower()
    on_progress(0.02, "uploading")
    uploaded = comfy.upload(data, name)
    graph = compile_graph(uploaded, chain, effective, revision, automation=automation)
    comfy.queue()  # read before the submit; we only ever append behind what is there
    prompt_id = comfy.submit(graph)
    on_progress(0.05, "waiting")
    while True:
        done = comfy.history(prompt_id)
        if done is not None:
            break
        if should_stop():
            raise EffectsError("effects_stopped", "Stopped waiting (the engine finishes it on its own)")
        live = comfy.progress(prompt_id)
        on_progress(0.05 + 0.8 * (live if isinstance(live, (int, float)) else 0.0), "applying")
        if clock() - started > TIMEOUT_SECONDS:
            raise EffectsError("effects_timeout", "The chain took too long")
        sleep(POLL_SECONDS)
    if (done.get("status") or {}).get("status_str") == "error":
        raise EffectsError("effects_engine_error", _engine_error(done))
    if should_stop():
        raise EffectsError("effects_stopped", "Stopped waiting (the engine finishes it on its own)")
    files = ((done.get("outputs") or {}).get(entry["output"]["node_id"]) or {}).get("audio") or []
    if not files:
        raise EffectsError("effects_missing", "The engine made no result")
    on_progress(0.9, "measuring")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.with_name(f".{out_dir.name}.{uuid.uuid4().hex}.tmp")
    staging.mkdir()
    try:
        result_file = staging / "result.flac"
        result_file.write_bytes(comfy.view(files[0]))
        if trim_head > 0 or keep_seconds:  # a preview is exactly IN -> OUT: the run-up and the engine's tail are cut off, so it loops cleanly
            cut = staging / "cut.flac"
            length = ["-t", f"{keep_seconds:.3f}"] if keep_seconds else []
            done_cut = subprocess.run([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{trim_head:.3f}", "-i", str(result_file), *length, "-c:a", "flac", str(cut)],
                                      capture_output=True, text=True, timeout=300, check=False, env=child_env())
            if done_cut.returncode != 0:
                raise EffectsError("effects_measure_failed", "The preview could not be cut to IN")
            _win_io.replace(cut, result_file)
        measured = measure(result_file, source_info, effective, ffmpeg)
        digest = hashlib.sha256(result_file.read_bytes()).hexdigest()
        result = {"schema": SCHEMA, "result_id": out_dir.name, "source_sha256": source_digest, "chain": chain, "revision": revision,
                  "settings": dict(effective), "prompt_id": prompt_id,
                  "result_sha256": digest, "took_seconds": round(clock() - started, 2), "measured": measured, "made_at": time.time()}
        (staging / "result.json").write_text(json.dumps(result), encoding="utf-8")
        try:
            _win_io.replace(staging, out_dir)
        except OSError:
            kept = stored(out_dir)  # the same render finished twice (same key): the first one is kept
            if kept is None:
                raise
            return kept
    finally:
        if staging.exists():
            for child in staging.iterdir():
                child.unlink(missing_ok=True)
            staging.rmdir()
    on_progress(1.0, "done")
    return result


def stored(out_dir: Path) -> dict[str, Any] | None:
    try:
        result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return result if (out_dir / "result.flac").is_file() else None


__all__ = ["CHAIN_NAME", "EffectsError", "LOUDNESS_MODES", "SCHEMA", "chain_rows", "check_chain_name", "check_source", "compile_graph",
           "load_apply", "loudness_of", "manifest", "measure", "probe", "readiness", "render_key", "run", "settings", "stored",
           "automation_doc", "automation_facts", "automation_window", "lane_position", "pack_can_automate", "cut_source"]


def cut_source(source: Path, start: float, seconds: float, out: Path, ffmpeg: str | os.PathLike[str]) -> Path:
    """`seconds` of the source from `start`, as 24-bit WAV (a preview's input)."""
    done = subprocess.run([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(source),
                           "-c:a", "pcm_s24le", str(out)], capture_output=True, text=True, timeout=300, check=False, env=child_env())
    if done.returncode != 0 or not out.is_file():
        raise EffectsError("effects_decode_failed", "The sound file could not be cut for the preview")
    return out
