from __future__ import annotations

import ast as _controls_ast
import typing as _controls_typing


# --- Control catalog (GEM-245, lane l130-catalog): every control value of Video, Image, Audio and Cut ----------------
# POST /generation/controls {page?, mode?, target_id?} answers studio.controls/1 (generation/controls_catalog.py): per
# value its range or options, default, modes, dependencies, off-reason, the graph input it binds (measured by compiling
# the pinned graph with that value changed) and the route field and Hermes tool argument that set it, or "unreachable".
# The artist's own workflows are compared in generation/controls_artist.v1.json (his node values mapped to catalog keys;
# the class bound / fixed / missing / unreachable is computed from the catalog, never written). Read-only: no engine
# call, no upload, no write. Hermes reads it with continuo_controls. _controls_check is the standing check.
def _load_controls_module() -> Any:
    spec = importlib.util.spec_from_file_location("film_suite_controls_catalog", Path(__file__).with_name("generation") / "controls_catalog.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("The control catalog module is unavailable.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_controls_module = _load_controls_module()
_CONTROLS_ARTIST = Path(__file__).with_name("generation") / "controls_artist.v1.json"


class ControlsRequest(BaseModel):
    """Every filter optional; an unknown page or mode is a refusal in words."""

    model_config = ConfigDict(extra="forbid")

    page: str | None = Field(default=None, max_length=40)
    mode: str | None = Field(default=None, max_length=40)
    target_id: str | None = Field(default=None, max_length=120)


def _controls_timeline_verbs() -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Each timeline verb and its named arguments, read from the verbs' own _args calls (timeline/ops*.py)."""
    ops = importlib.import_module(studio_core.ProjectStore._TIMELINE_PACKAGE + ".ops")
    found: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for source in sorted(Path(ops.__file__).parent.glob("ops*.py")):
        for node in _controls_ast.parse(source.read_text(encoding="utf-8")).body:
            if not isinstance(node, _controls_ast.FunctionDef) or not node.name.startswith("op_"):
                continue
            calls = [c for c in _controls_ast.walk(node) if isinstance(c, _controls_ast.Call) and getattr(c.func, "attr", getattr(c.func, "id", "")) == "_args"]
            if calls and len(calls[0].args) >= 2:
                try:
                    required = tuple(_controls_ast.literal_eval(calls[0].args[1]))
                    optional = tuple(_controls_ast.literal_eval(calls[0].args[2])) if len(calls[0].args) > 2 else ()
                except ValueError:
                    continue
                found[node.name[3:]] = (required, optional)
    return {verb: found.get(verb, ((), ())) for verb in ops.OPS}


def _controls_image_entries() -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    out = []
    root = _comfy_workflow_root()
    for family in _model_catalog_module.catalog_view()["families"]:
        if family["id"] not in _model_catalog_module.IMAGE_WORKFLOW_ADAPTERS:
            continue
        for variant in family["variants"]:
            workflow = variant.get("workflow")
            if workflow and (root / workflow["descriptor"]["target_id"] / "workflow-api.json").is_file():
                out.append((workflow["descriptor"]["target_id"], family["id"], variant, workflow["descriptor"]))
    return out


def _controls_artist(catalog: Mapping[str, Any]) -> dict[str, Any]:
    data = json.loads(_CONTROLS_ARTIST.read_text(encoding="utf-8"))
    return _controls_module.classify(data, catalog)


def _controls_sources() -> dict[str, Any]:
    return {"registry": _generation_registry.catalog, "h3c": _h3c_module, "h3k": _h3k_module, "h3x": _h3x_module,
            "h3f": _h3f_module, "vsr": _vsr_module, "sv2": _sv2_module, "h3u": _h3u_module, "assets": _comfy_assets, "workflow_root": _comfy_workflow_root(),
            "image_entries": _controls_image_entries, "krea2_spec": _krea2_spec_for_catalog(), "image_upscale": _upscale_module(),
            "image_sampling": _image_sampling_module(),
            "voice_targets": _voice_targets_module, "music_targets": _music_gen_targets, "stems": _audio_stems_module,
            "effects": _audio_effects_module, "timeline_verbs": _controls_timeline_verbs,
            "export_schema": lambda: TimelineExportRequest.model_json_schema(by_alias=True), "artist": _controls_artist}


def _controls_catalog() -> dict[str, Any]:
    return _controls_module.build(_controls_sources())


def _controls_routes() -> dict[tuple[str, str], Any]:
    out: dict[tuple[str, str], Any] = {}
    for route in router.routes:
        for method in getattr(route, "methods", ()) or ():
            body = getattr(route, "body_field", None)
            model = body.field_info.annotation if body is not None else None
            if model is None:
                hints = {k: v for k, v in _controls_typing.get_type_hints(route.endpoint).items() if k != "return"}
                models = [h for h in hints.values() if isinstance(h, type) and issubclass(h, BaseModel)]
                model = models[0] if len(models) == 1 else None
            out[(method, route.path)] = model
    return out


def _controls_free_keys(row: Mapping[str, Any]) -> dict[str, set[str]]:
    """The keys a free-form request field takes for this row's target, from the module that validates it."""
    target = row["target_id"]
    keys: dict[str, set[str]] = {}
    if target in _h3c_module.TARGET_IDS:
        keys["args"] = set(_h3c_module.SCALAR_KEYS) | set(_h3c_module.MEDIA_KEYS[target]) | set(_h3c_module.OPTIONAL_LENGTH_KEYS) \
            | set(_h3k_module.CONTROL_KEYS) | {"count"}
    elif target in _h3x_module.TARGET_IDS:
        keys["args"] = set(_h3x_module.SCALAR_KEYS) | set(_h3x_module.MEDIA_KEYS[target]) | {"source_frame"}
    elif target.startswith("minimax-h3-t2v"):
        profile, _graph = _comfy_assets(target)
        keys["args"] = set(profile.manifest["parameters"]) | set(profile.manifest.get("sampling") or {})
    elif target in _voice_targets_module.TARGET_IDS:
        keys["values"] = set(_voice_targets_module.load_target(target, _comfy_workflow_root())["manifest"]["parameters"])
        keys["state"] = {"lines", "voices"}
    elif target in _music_gen_targets.TARGET_IDS:
        keys["values"] = {c["id"] for c in _music_gen_targets.load_target(target, _comfy_workflow_root())["manifest"]["controls"]}
    elif target == "timeline":
        keys["ops"] = {name for args in _controls_timeline_verbs().values() for part in args for name in part} | {"op"}
    entries = {t: d for t, _f, _v, d in _controls_image_entries()} if "controls" not in keys else {}
    if target in entries:
        keys["controls"] = {c["id"] for c in entries[target]["controls"]}
    if target.startswith("krea2-") and target.endswith("-t2i-create"):
        keys["render_spec"] = set(_krea2_spec_for_catalog().default_spec_v2(1, 1024, 1024))
    keys.setdefault("options", {"prompt_enhancer"})
    return keys


def _controls_field_ok(properties: Mapping[str, Any], field: str, row: Mapping[str, Any],
                       free_keys: dict[str, dict[str, set[str]]] | None = None) -> bool:
    head, _dot, rest = field.partition(".")
    head = head.removesuffix("[]")
    if head not in properties:
        return False
    if not rest:
        return True
    if free_keys is None:
        free_keys = {}
    if row["target_id"] not in free_keys:
        free_keys[row["target_id"]] = _controls_free_keys(row)
    free = free_keys[row["target_id"]].get(head)
    if free is None:
        return False
    return rest.split(".")[0].removesuffix("[]") in free


def _controls_check(catalog: Mapping[str, Any]) -> list[str]:
    routes = _controls_routes()
    schemas = _controls_tool_schemas()
    free_keys: dict[str, dict[str, set[str]]] = {}

    def route_ok(model: Any, row: Mapping[str, Any]) -> bool:
        if model is None:
            return False
        fields = set(model.model_fields) | {f.alias for f in model.model_fields.values() if f.alias}
        return _controls_field_ok(dict.fromkeys(fields), row["route"]["field"], row, free_keys)

    def tool_ok(schema: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
        return _controls_field_ok(schema["parameters"].get("properties") or {}, row["tool"]["arg"], row, free_keys)

    return _controls_module.check(catalog, bound=_controls_module.bound_inputs(_controls_sources()), routes=routes,
                                  tools=schemas, field_ok=route_ok, tool_ok=tool_ok)


def _controls_tool_schemas() -> dict[str, Any]:
    """The Hermes tool table (agent_tools.schemas_for over this API), read from the plugin's own file."""
    spec = importlib.util.spec_from_file_location("film_suite_controls_agent_tools", Path(__file__).resolve().parents[1] / "agent_tools.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("The agent tool table is unavailable.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.schemas_for(sys.modules[__name__])


def _controls_answer(body: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return _controls_module.select(_controls_catalog(), body.get("page"), body.get("mode"), body.get("target_id"))
    except ValueError as exc:
        return {"error": {"code": "controls_unknown", "message": str(exc), "retryable": False}}


@router.post("/generation/controls")
async def generation_controls(request: ControlsRequest) -> dict[str, Any]:
    """Every control value of one page / mode / target: range, default, modes, dependencies, graph input, route, tool."""
    try:
        return await asyncio.to_thread(_controls_answer, request.model_dump())
    except Exception:  # noqa: BLE001 - finite plugin boundary
        return {"error": {"code": "controls_unavailable", "message": "The control catalog cannot be read now.", "retryable": True}}
