"""What a real ComfyUI declares and the test engines left out (lane w45-s19 item 1).

Since w45-s19 the image readiness refuses a graph input the live node does not declare (``missing_input``). The
stand-in engines of the image tests declared only the inputs their tests looked at (files, slots), which a real
engine never does. ``declare_sent`` adds, to one class's object_info, every input the pinned graphs send to it that
the stand-in left out: a link as ``LINK``, a value by its own type. As ``optional``, so a stand-in never invents a
required input; what a stand-in declares itself is never changed.
"""
from __future__ import annotations

import functools
import importlib
import json
from typing import Any

from tests.backend.helpers import repository_root, own_name

FILE_INPUTS = ("unet_name", "clip_name", "vae_name", "lora_name", "ckpt_name", "model_name")


def _spec(value: Any) -> list:
    if isinstance(value, list):
        return ["LINK", {}]
    if type(value) is bool:
        return ["BOOLEAN", {}]
    if type(value) is int:
        return ["INT", {}]
    if type(value) is float:
        return ["FLOAT", {}]
    return ["STRING", {}]


@functools.lru_cache(maxsize=1)
def _sent() -> dict[str, dict[str, list]]:
    graphs = []
    root = repository_root()
    for path in sorted((root / "workflows").glob("*/workflow-api.json")):
        try:
            graphs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    try:
        readiness = importlib.import_module(own_name("film_suite_generation") + ".image_readiness")
        for target in readiness.EDIT_ADAPTERS:
            _module, adapter = readiness.edit_adapter(target)
            graphs.append(adapter(None).load_assets()[1])
    except Exception:  # noqa: BLE001 - the workflow folders above already hold the edit graphs
        pass
    out: dict[str, dict[str, list]] = {}
    for graph in graphs:
        if not isinstance(graph, dict):
            continue
        for node in graph.values():
            if not isinstance(node, dict) or "class_type" not in node:
                continue
            mine = out.setdefault(node["class_type"], {})
            for key, value in (node.get("inputs") or {}).items():
                if "." in key or key in FILE_INPUTS:
                    continue
                spec = _spec(value)
                # a value's kind wins over a link (a link into an INT input is valid; an INT into a LINK is not),
                # and FLOAT over INT (an int fits a FLOAT input)
                if key in mine and (spec[0] == "LINK" or (mine[key][0] == "FLOAT" and spec[0] == "INT")):
                    continue
                mine[key] = spec
    return out


def declare_sent(name: str, schema: dict) -> dict:
    """``schema`` (one class's object_info entry) with every input the pinned graphs send to ``name`` declared."""
    groups = schema.setdefault("input", {})
    declared = {key for group in groups.values() if isinstance(group, dict) for key in group}
    for key, spec in _sent().get(name, {}).items():
        if key not in declared:
            groups.setdefault("optional", {})[key] = list(spec)
    return schema
