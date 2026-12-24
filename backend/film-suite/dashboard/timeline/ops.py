"""Timeline edit algebra (Python twin of ``desktop/film-suite/src/timeline/ops``): the verb table and the entry points.

``apply_op`` / ``apply_ops`` / ``clamp_op`` run a verb by name over a copy, run the post-pass and validate the result
(see ``ops_core`` for the rules every verb keeps). The modules depend in one direction only:
``schema`` <- ``ops_core`` (helpers, core verbs) <- the verb modules <- this module. No module of the package imports
this one at load time, so whichever module a process loads first, every other one loads after it (a restart
may load ``ops_place`` first, through ``schema.validate_state``).

Every name of ``ops_core`` is also a name of this module (the same objects), so ``ops._timeline`` and the other helpers
keep answering for the routes that use them.

The shared fixture suite ``tests/backend/fixtures/timeline/*.json`` runs against this module and the JS twin; both
must give byte-identical results.
"""
from __future__ import annotations

import copy
from typing import Any, Callable

from . import ops_core as _core
from .ops_core import (TimelineError, _bad, _edges, _free, _item_tracks, _merge_gaps, _sort_markers, _sort_overlay,
                       _storyline, _timeline, _video_tracks, fail, validate_state)
from .nest import NEST_OPS, NEST_STATE_OPS  # delete_timeline; nested cuts
from .ops_audio import AUDIO_OPS, sync_sound  # the sound verbs
from .ops_continue import CONTINUE_OPS  # place_with_parent, a continuation take at its parent's join
from .ops_cut import CUT_OPS  # lift_range, extract_range, slide
from .ops_frame import FRAME_OPS, fix_parts  # set_frame, per-clip framing and a move
from .ops_place import PLACE_OPS, check_originals  # bind_place, add_alternative; alternatives per clip occurrence
from .ops_pro import PRO_OPS, STATE_OPS, curve_guard, curve_heads, fit_transitions  # format, retime, transitions

globals().update({name: value for name, value in vars(_core).items() if not (name.startswith("__") and name.endswith("__"))})

OPS: dict[str, Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
    **_core.CORE_OPS, **AUDIO_OPS, **CONTINUE_OPS, **PRO_OPS, **CUT_OPS, **NEST_OPS, **FRAME_OPS, **PLACE_OPS}


# --- post-pass and entry points ---------------------------------------------------------

def _post_pass(timeline: dict[str, Any], before: dict[str, tuple[int, int]], pending: list) -> None:
    _merge_gaps(_storyline(timeline))
    after = _edges(timeline)
    clips = {item["id"]: item for track in _video_tracks(timeline) for item in track["items"] if item["type"] == "clip"}
    for track in _item_tracks(timeline):
        if not _free(track):
            continue
        for item in track["items"]:
            attach = item.get("attach")
            if attach is None:
                continue
            if attach["clip"] in clips and clips[attach["clip"]] is not item:
                item["record_start_frame"] = after[attach["clip"]][0] + attach["offset_frames"]
                if item["record_start_frame"] < 0:
                    fail("out_of_range", f"{item['id']} would start before frame 0")
            else:
                item["attach"] = None
        _sort_overlay(track)
    sync_sound(timeline, clips, _edges(timeline))
    for marker in timeline["markers"]:
        target = marker.get("attach_clip")
        if target is None:
            continue
        if target in after and target in before:
            marker["frame"] += after[target][0] - before[target][0]
            if marker["frame"] < 0:
                fail("out_of_range", f"marker {marker['id']} would move before frame 0")
        elif target not in after:
            marker["attach_clip"] = None
    _sort_markers(timeline)
    after = _edges(timeline)
    for ident, item in clips.items():
        if ident not in before or ident not in after:
            continue
        for edge, position in (("in", 0), ("out", 1)):
            anchor = item["anchors"][edge]
            if anchor is not None:
                anchor["offset_frames"] += after[ident][position] - before[ident][position]
    for ident, anchor in pending:
        clips[ident]["anchors"]["out"] = anchor
    fit_transitions(timeline, before)


def _capabilities(capabilities: Any) -> frozenset[str]:
    """The model-level options of the caller (never an op field): today only ``timing_memory`` (memory.py)."""
    from .memory import CAPABILITIES
    wanted = frozenset(capabilities or ())
    if not wanted <= CAPABILITIES or any(type(c) is not str for c in wanted):
        _bad("capabilities must be among " + ", ".join(sorted(CAPABILITIES)))
    return wanted


def _reserved(value: Any) -> frozenset[str]:
    """Place ids a project's history already used: a new or forked place never gets one of them."""
    reserved = frozenset(value or ())
    if any(type(v) is not str for v in reserved):
        _bad("reserved_places must be place ids")
    return reserved


def apply_op(state: dict[str, Any], op: Any, *, capabilities: Any = (), reserved_places: Any = ()) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply one verb by name; returns ``(new_state, result)``. ``state`` is untouched. ``reserved_places``: place ids
    the caller's history holds (the apply route reads them from the kept revisions and the place jobs)."""
    wanted = _capabilities(capabilities)
    reserved = _reserved(reserved_places)
    if type(op) is not dict or type(op.get("op")) is not str:
        _bad("an op is an object with an op name")
    handler = OPS.get(op["op"])
    if handler is None:
        fail("unknown_op", f"unknown op {op['op']}")
    work = copy.deepcopy(state)
    args = copy.deepcopy(op)
    target = _timeline(work, args) if op["op"] not in ("add_timeline", "set_active", "put_slot", *STATE_OPS, *NEST_STATE_OPS) else None
    before = _edges(target) if target is not None else {}
    ctx: dict[str, Any] = {"min_frames": 1, "pending_anchors": [], "capabilities": wanted, "reserved_places": reserved}
    heads = curve_heads(target)  # lane w6-tempo: speed keys count from a clip's first frame
    result = handler(work, args, ctx)
    check_originals(state, work)  # a place that stays keeps its original, whatever the verb
    # A source-only swap has no edges to update and must leave every other occurrence alone.
    if target is not None and op["op"] != "swap_music_source":
        _post_pass(target, before, ctx["pending_anchors"])
        curve_guard(heads, target, op["op"])
        fix_parts(target)  # lane w47-p3: a part that an edit pushed outside its move becomes the clip's own move
    validate_state(work)
    return work, result


def check_shape(ops: list[Any]) -> None:
    """What a caller may read from an op before its verb checks it: the op's name and the source of its clip or take."""
    for index, op in enumerate(ops):
        try:
            if type(op) is not dict or type(op.get("op")) is not str:
                _bad("an op is an object with an op name")
            for key in ("clip", "take"):
                if type(op.get(key)) is dict and type(op[key].get("source")) not in (dict, type(None)):
                    _bad(f"{key}.source must be an object")
        except TimelineError as exc:
            exc.op_index = index
            raise


def apply_ops(state: dict[str, Any], ops: Any, *, capabilities: Any = (), reserved_places: Any = ()) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply a batch atomically: all verbs or none. A refusal carries ``op_index``."""
    wanted = _capabilities(capabilities)
    reserved = _reserved(reserved_places)
    if type(ops) is not list or not 1 <= len(ops) <= 500:
        _bad("ops must be a list of 1..500 ops")
    validate_state(state)
    results = []
    current = state
    for index, op in enumerate(ops):
        try:
            current, result = apply_op(current, op, capabilities=wanted, reserved_places=reserved)
        except TimelineError as exc:
            exc.op_index = index
            raise
        results.append(result)
    return current, results


def clamp_op(state: dict[str, Any], op: Any) -> dict[str, Any]:
    """Clamp-first query: how far would this trim/roll/slip go, without applying it."""
    _new, result = apply_op(state, op)
    return {"requested": result.get("requested"), "applied": result.get("applied")}