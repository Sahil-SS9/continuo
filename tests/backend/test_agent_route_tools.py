"""Agent/UI contract tests; never submit to a real provider."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from types import SimpleNamespace

from fastapi import FastAPI, Request
from starlette.responses import JSONResponse
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api, repository_root


def load_tools():
    path = repository_root() / "backend" / "film-suite" / "agent_tools.py"
    assert path.is_file(), "Film Suite backend route tools are not implemented"
    spec = importlib.util.spec_from_file_location("test_film_suite_agent_tools", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def api():
    return load_repository_plugin_api()


def test_target_health_redirects_a_music_target_without_probing(api):
    handlers = load_tools().handlers_for(api)

    def call(name, args):
        return json.loads(asyncio.run(handlers[name](args)))

    target_id = "sa3-small-music-v1"
    with mock.patch.object(api._comfy_client_module, "ComfyUIClient", side_effect=AssertionError("no engine")) as client:
        music = call("continuo_music_gen_targets", {"check": False})
        result = call("continuo_target_health", {"provider_id": "comfyui-local", "target_id": target_id})
    client.assert_not_called()
    assert target_id in {target["id"] for target in music["data"]["targets"]}
    assert result["http_status"] == 200 and result["ok"] is False
    error = result["data"]["error"]
    assert all(text in error for text in ("invalid_request", "target_id", target_id, "provider_id", "comfyui-local",
                                          "continuo_music_gen_targets", "check=true")), error


def test_target_health_names_the_registered_provider_without_echoing_input(api):
    handler = load_tools().handlers_for(api)["continuo_target_health"]
    private = r"C:\private\secret.txt"
    with mock.patch.object(api._comfy_client_module, "ComfyUIClient", side_effect=AssertionError("no engine")) as client:
        wrong_provider = json.loads(asyncio.run(handler({"provider_id": private, "target_id": "minimax-h3-t2v"})))
        unknown_target = json.loads(asyncio.run(handler({"provider_id": "comfyui-local", "target_id": private})))
    client.assert_not_called()
    error = wrong_provider["data"]["error"]
    assert "target_id=minimax-h3-t2v" in error and "provider_id=comfyui-local" in error, error
    error = unknown_target["data"]["error"]
    assert "target_id" in error and "provider_id=comfyui-local" in error and "continuo_targets_catalog" in error, error
    assert all("secret.txt" not in result["data"]["error"] for result in (wrong_provider, unknown_target))


def test_agent_lists_projects_through_existing_recent_store(api, tmp_path):
    tools = load_tools()
    store = api.studio_core.RecentProjectStore(hermes_home=tmp_path / "home")
    directory = tmp_path / "project"
    directory.mkdir()
    store.create_project(directory, name="Tool project")
    with mock.patch.object(api, "_recent_project_store_factory", return_value=store):
        handlers = tools.handlers_for(api)
        import asyncio
        result = json.loads(asyncio.run(handlers["continuo_projects_list"]({})))
    assert result["ok"] is True
    assert result["data"]["projects"][0]["name"] == "Tool project"
    assert result["http_status"] == 200


def test_registered_route_tools_have_real_route_schemas(api):
    tools = load_tools()
    ctx = mock.Mock()
    tools.register_route_tools(ctx, api=api)
    registered = {call.kwargs["name"]: call.kwargs for call in ctx.register_tool.call_args_list}
    assert "continuo_video_submit" in registered
    assert "continuo_image_submit" in registered
    assert "continuo_image_picture" in registered
    assert "continuo_music_peaks" in registered
    for name, method, path, _description in tools.ROUTE_TOOLS:
        entry = registered[name]
        route = next(route for route in api.router.routes if route.path == path and method in route.methods)
        assert entry["is_async"] is True
        assert entry["toolset"] == "continuo"
        assert entry["check_fn"]() is True
        params = entry["schema"]["parameters"]
        assert params["type"] == "object"
        if route.body_field:
            assert set(params["properties"]) == set(route.body_field.field_info.annotation.model_json_schema()["properties"])
    video = registered["continuo_video_submit"]["schema"]["parameters"]
    assert {"schema", "provider_id", "target_id", "client_request_id"} <= set(video["required"])


def test_plugin_entrypoint_registers_route_tools_without_replacing_legacy_tools(api):
    path = repository_root() / "backend" / "film-suite" / "__init__.py"
    spec = importlib.util.spec_from_file_location("test_film_suite_plugin_tools", path)
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    ctx = mock.Mock()
    agent.register(ctx)
    registrations = {call.kwargs["name"]: call.kwargs for call in ctx.register_tool.call_args_list}
    assert "continuo_video_submit" in registrations
    assert registrations["continuo_image_state"]["toolset"] == "continuo_image"
    assert registrations["continuo_music_analyze"]["toolset"] == "continuo_music"
    assert all(name in registrations for name, *_ in load_tools().ROUTE_TOOLS)


# Design change w38-sdk rule 11 (not a weakened check): verify marker and no credential header.
def test_film_import_uses_existing_authenticated_desktop_app(api, monkeypatch):
    # Design change w39-p4-be (catalog review point 1): the person's request on the plugin mount establishes the scope.
    from tests.backend.test_image_caller_scope import _desktop_request
    module = api._image_film_caller_scope_module
    monkeypatch.setattr(module, "_DESKTOP_SCOPE_NONCE", None)
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    expected = module.resolve_trusted_image_film_caller_scope(_desktop_request())
    router = FastAPI()
    @router.post("/projects/film-image/preview")
    async def route(request: Request):
        assert "x-hermes-session-token" not in request.headers
        scope = module.resolve_trusted_image_film_caller_scope(request)
        return {"scope": scope.scope_id}
    target = SimpleNamespace(router=router.router, _image_film_caller_scope_module=module)
    result = json.loads(asyncio.run(load_tools().handlers_for(target)["continuo_film_image_preview"]({})))
    assert result["ok"] is True
    assert result["data"]["scope"] == expected.scope_id


@pytest.mark.parametrize("entry", load_tools().ROUTE_TOOLS, ids=lambda entry: entry[0])
def test_each_tool_dispatches_exact_route_and_payload_with_fixtures(api, entry, monkeypatch):
    tools = load_tools()
    name, method, path, _description = entry
    app = FastAPI()
    payload = {"literal": "Keep  two spaces — <image1> 🖼", "controls": {"seed": 42, "media": [{"role": "fixture-role", "id": "unchanged-id"}]}}
    if method == "GET":
        payload = {"job": "imgjob_" + "a" * 32, "scope": "film_owner:scratch", "step": 3}
    if name == "continuo_video_submit":
        payload.update(schema="studio.generation-request/1", provider_id="fixture-provider", target_id="fixture-target", client_request_id="fixture-id")
    if name == "continuo_image_submit":
        payload["render_spec"] = {"target_id": "fixture-target", "controls": {"seed": 42}}
        # Design change w38-sdk run 4: bootstrap via the same verified Desktop gate.
        from tests.backend.test_image_caller_scope import _desktop_request
        module = api._image_film_caller_scope_module
        monkeypatch.setenv("HERMES_DESKTOP", "1")
        module._desktop_loopback_request_is_authenticated(_desktop_request())

    async def echo(request: Request):
        value = dict(request.query_params) if method == "GET" else await request.json()
        return {"method": request.method, "path": request.url.path, "payload": value}

    app.add_api_route(path, echo, methods=[method])
    with mock.patch.object(tools, "_app_for", return_value=app):
        result = json.loads(asyncio.run(tools.handlers_for(api)[name](payload)))
    assert result["ok"] is True
    expected = {key: str(value) for key, value in payload.items()} if method == "GET" else payload
    assert result["data"] == {"method": method, "path": path, "payload": expected}


@pytest.mark.parametrize("status,data", [
    (200, {"error": {"code": "insufficient_credits", "message": "Not enough credits"}}),
    (409, {"error": {"code": "revision_conflict", "message": "Changed"}}),
    (503, {"error": {"code": "unreachable", "message": "Offline"}}),
    (200, {"ok": False, "reason_code": "cancel_unsupported"}),
    (200, {"state": "queued", "id": "fixture-job"}),
])
def test_tool_preserves_backend_errors_and_pending_states(api, status, data):
    tools = load_tools()
    app = FastAPI()

    @app.post("/poll")
    async def fixture_result():
        return JSONResponse(data, status_code=status)

    with mock.patch.object(tools, "_app_for", return_value=app):
        result = json.loads(asyncio.run(tools.handlers_for(api)["continuo_video_poll"]({"id": "fixture-job"})))
    assert result["data"] == data
    assert result["http_status"] == status
    assert result["ok"] == (status == 200 and "error" not in data and data.get("ok") is not False)


def test_backend_reuse_prefers_mounted_host_over_earlier_cli_facade(api):
    tools = load_tools()
    host_api = SimpleNamespace(__file__=api.__file__, router=api.router, _lazy_module=api._lazy_module)
    with mock.patch.dict(sys.modules, {"hermes_dashboard_plugin_film-suite": host_api}):
        assert tools.backend_api() is host_api


def test_all_mounted_routes_are_mapped_or_explicitly_non_agent(api):
    tools = load_tools()
    mapped = {(method, path) for _name, method, path, _description in tools.ROUTE_TOOLS}
    exclusions = {
        ("POST", "/projects/image-producer/session"): "Renderer-only verified Desktop bootstrap; agent cannot establish its own identity",
        ("POST", "/music/bridge/state"): "Renderer publishes state; agent uses existing music_state tool",
        ("POST", "/music/bridge/actions"): "Renderer consumes actions; agent uses existing music_action tool",
        ("POST", "/music/bridge/ack"): "Only renderer may acknowledge an action",
        ("POST", "/image/bridge/state"): "Renderer publishes state; agent uses existing image_state tool",
        ("POST", "/image/bridge/actions"): "Renderer consumes actions; agent uses existing image_action tool",
        ("POST", "/image/bridge/ack"): "Only renderer may acknowledge an action",
        ("POST", "/image/bridge/view"): "Only renderer hands over a view_edit picture; agents use continuo_image_action view_edit",
        # Continuo frame (lane w1-frame): the page bridge, like the Image/Music bridges.
        ("POST", "/suite/bridge/state"): "Renderer publishes state; agent uses continuo_suite_state",
        ("POST", "/suite/bridge/actions"): "Renderer consumes actions; agent uses continuo_suite_action",
        ("POST", "/suite/bridge/ack"): "Only renderer may acknowledge an action",
        ("POST", "/media/thumb"): "Binary thumbnail, not an artist mutation",
        ("POST", "/media/feed/poster"): "Binary poster, not an artist mutation",
        ("POST", "/media/feed/thumb"): "Binary preview of a take, not an artist mutation",
        ("POST", "/recipe/stamp"): "Internal provenance maintenance, not settings restoration",
        ("POST", "/recipe/backfill"): "Internal legacy provenance maintenance",
        ("GET", "/health"): "Legacy provider health; agent uses catalog target health",
        ("PUT", "/projects/metadata"): "Artist owns folder approvals; agents cannot grant roots",
        ("PUT", "/projects/loose/folders"): "Artist owns Loose-work folder approvals; agents cannot grant roots",
        # Lane w41-safe (MED-102): the page reports the host's folder grants; a revoked one is read by no route.
        ("PUT", "/projects/folder-grants"): "Only the page can read the host's folder grants; agents cannot grant or revoke",
        ("PUT", "/projects/settings/output"): "Artist sets the project output folder in Project settings; Hermes reads it in continuo_project_state",  # lane p5c-frm
        # Delete a take: one service for both, run by the page, which moves the files to its own computer's trash. Hermes asks
        # with continuo_suite_action delete_take; the page shows the same confirmation and the artist decides.
        ("POST", "/takes/delete/plan"): "The page's Delete confirmation reads it; Hermes reaches it through continuo_suite_action delete_take",
        ("POST", "/takes/delete"): "The page records a take after moving its files to the OS trash; Hermes asks with continuo_suite_action delete_take",
        ("POST", "/takes/removed"): "The Video page keeps a removed take's place in its count; agent reads already leave removed takes out",
        # Weg A1: renderer handshake for push events; nothing for an agent to do.
        ("POST", "/events/ping"): "Renderer confirms event mode; no artist state",
        # Picture as version: the renderer hands over the flattened pixels it shows.
        ("POST", "/image/compose"): "Only renderer flattens the shown layers; agents use continuo_image_action accept/expand",
        # Scene analysis (lane w6-scene): the page's GET poll of a job; agents read the same job via continuo_scene_read (POST).
        ("GET", "/scene/map"): "Renderer poll of a scene job; agent uses continuo_scene_read (same answer)",
        # Audio range (lane p12-aud AUD-010, mapped by p12-int): the read is continuo_music_range_read; the page is the only writer.
        ("POST", "/music/range"): "One writer: Hermes sets IN–OUT with continuo_music_action set_selection; the Audio page stores it",
        ("POST", "/projects/previz/clip"): "Only the renderer has the rendered normal-pass frames (lane w20-plan2 guide seam, no UI)",
        ("POST", "/projects/subtitles/frame"): "Only the renderer shows a cue's picture over the viewer (lane w23-subs); Hermes reads the cues with continuo_subtitles_read",
        # Model downloads: the Image picker's Download. Only a person's click starts one; the page reads its plan and
        # progress and may stop it. Hermes reads the missing files with continuo_models_missing.
        ("GET", "/models/download"): "Renderer reads the Download plan and progress of the Image picker; agents use continuo_models_missing",
        ("POST", "/models/download/start"): "Only a person's click starts a model download",
        ("POST", "/models/download/stop"): "Stops a download the person started in the Image picker",
    }
    mounted = {(method, route.path) for route in api.router.routes for method in route.methods}
    assert mapped.isdisjoint(exclusions)
    assert mapped | set(exclusions) == mounted
    assert len(mapped) == len(tools.ROUTE_TOOLS)


def test_project_media_selection_persists_through_same_state_service(api, tmp_path):
    tools = load_tools()
    store = api.studio_core.RecentProjectStore(hermes_home=tmp_path / "home")
    directory, media = tmp_path / "project", tmp_path / "approved"
    directory.mkdir()
    media.mkdir()
    source = media / "reference.png"
    source.write_bytes(b"non-generating reference fixture")
    created = store.create_project(directory, name="Media project", approved_roots=[str(media)])
    ref = {"project_id": created["project"]["project_id"]}
    handlers = tools.handlers_for(api)
    with mock.patch.object(api, "_recent_project_store_factory", return_value=store), mock.patch.object(api, "_project_store_factory", return_value=store.project_store):
        direct = asyncio.run(api.projects_state(api.ProjectStateReadRequest(project_ref=ref)))
        assert "state" in direct
        current = json.loads(asyncio.run(handlers["continuo_project_state"]({"project_ref": ref})))["data"]
        state = dict(current["state"])
        state["image"] = str(source)
        body = {"project_ref": ref, "expected_revision": current["revision"], "state": state}
        saved = json.loads(asyncio.run(handlers["continuo_project_state_write"](body)))
        read_back = json.loads(asyncio.run(handlers["continuo_project_state"]({"project_ref": ref})))
        stale = json.loads(asyncio.run(handlers["continuo_project_state_write"](body)))
    assert saved["ok"] is True
    assert read_back["data"]["state"] == state
    assert read_back["data"]["state"]["sequence"] == current["state"]["sequence"]
    assert stale["ok"] is False
    assert source.read_bytes() == b"non-generating reference fixture"


def test_film_import_without_verified_host_fails_closed(api):
    tools = load_tools()
    body = {
        "schema": "studio.image-operation/2", "kind": "film_image_preview_new_reference",
        "branch_version": "new_reference/1", "expected_revision": 0,
        "target_scope": {"scope_kind": "film_binding_new_reference", "project_id": "prj_" + "a" * 32, "binding_id": None, "film_reference_id": None},
        "label": "Artist label", "source_context_id": "imgctx_" + "b" * 32,
        "source_work_id": "imgwork_" + "c" * 32, "source_revision_id": "imgrev_" + "d" * 32,
    }
    with mock.patch.dict(sys.modules, {"hermes_cli.web_server": None}):
        with mock.patch.object(api, "_initialized_image_film_root") as root:
            result = json.loads(asyncio.run(tools.handlers_for(api)["continuo_film_image_preview"](body)))
    assert result["ok"] is False
    assert result["data"]["error"]["code"] == "caller_identity_unavailable"
    root.assert_not_called()


@pytest.mark.parametrize("reason", ["remote", "gated", "different_backend", "missing_token"])
def test_film_dispatch_never_borrows_credentials_from_wrong_host(api, reason):
    tools = load_tools()
    app = FastAPI()
    app.state.bound_host = "203.0.113.1" if reason == "remote" else "127.0.0.1"
    app.state.auth_required = reason == "gated"
    path = "/projects/film-image/preview"

    @app.post("/api/plugins/film-suite" + path)
    async def must_not_run():
        raise AssertionError("wrong host must not be reached")

    host = SimpleNamespace(app=app, _SESSION_TOKEN="" if reason == "missing_token" else "fixture-only-token")
    mounted = SimpleNamespace() if reason == "different_backend" else api
    with mock.patch.dict(sys.modules, {"hermes_cli.web_server": host, "hermes_dashboard_plugin_film-suite": mounted}):
        target_app, request_path, headers = tools._dispatch_target(api, "POST", path, use_host=True)
    assert target_app is not app
    assert request_path == path
    assert headers == {}


def test_merge_time_baseline_refresh_includes_agent_module_for_installer(tmp_path):
    script = repository_root() / "scripts/verify-baseline.py"
    spec = importlib.util.spec_from_file_location("agent_tools_baseline_fixture", script)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    # This fixture is scratch-only. Never refresh docs/references/baseline.json
    # from a lane: the orchestrator adopts all lanes in one final refresh.
    baseline = checker.refresh_baseline(
        repository_root=repository_root(), baseline_path=tmp_path / "fixture-baseline.json", captured_at="fixture",
    )
    entry = baseline["sources"].get("agent_route_tools")
    assert entry is not None, "Installer would omit the new tool module after refresh"
    assert entry["repository_path"] == "backend/film-suite/agent_tools.py"
    assert entry["live_path_relative_to_hermes_home"] == "plugins/film-suite/agent_tools.py"
    assert len(entry["sha256"]) == 64


def test_review_start_names_what_shot_is():
    """Owner decision (w7-rest item 4): the agent learns that shot is the Script shot id, else the take's own id."""
    rows = {row[0]: row for row in load_tools().ROUTE_TOOLS}
    method, path, text = rows["continuo_review_start"][1:4]
    assert (method, path) == ("POST", "/projects/review/start")
    assert "shot (the Script shot id sh-xxxxxxxx when the takes came from a Script shot, otherwise the take's own id)" in text
    assert "Never decide for the artist." in text


@pytest.mark.parametrize("route_failure", [True, False])
def test_unexpected_tool_failure_logs_only_tool_class_and_plugin_frame(monkeypatch, caplog, route_failure):
    tools = load_tools()
    private_text = "synthetic private exception message"
    private_arg = "synthetic private argument"
    plugin = repository_root() / "backend" / "film-suite"
    relative = "dashboard/routes/projects/timeline_1.py"
    where = f"{relative}:3"
    program = "from fastapi import Request\nasync def fail(request: Request):\n    raise LookupError(private_text)\n"
    if not route_failure:
        program = "def fail():\n    raise LookupError(private_text)\n"
        where = f"{relative}:2"
    namespace = {"private_text": private_text}
    exec(compile(program, str(plugin / relative), "exec"), namespace)
    if route_failure:
        app = FastAPI()
        app.post("/projects/timeline/read")(namespace["fail"])
        handler = tools.handlers_for(app)["continuo_timeline_read"]
    else:
        monkeypatch.setattr(tools, "backend_api", namespace["fail"])
        handler = tools.handlers_for()["continuo_timeline_read"]

    raw = asyncio.run(handler({"private": private_arg}))
    assert private_text not in raw + caplog.text
    assert private_arg not in raw + caplog.text
    assert str(plugin) not in raw + caplog.text
    records = [record for record in caplog.records if record.name == "continuo.agent_tools"]
    assert len(records) == 1
    assert records[0].getMessage() == f"continuo_timeline_read LookupError {where}"
    assert records[0].exc_info is None
    if route_failure:
        assert json.loads(raw) == {"ok": False, "http_status": 500, "error": {
            "code": "agent_backend_unavailable", "message": "Continuo returned a non-JSON response", "where": where,
        }}
    else:
        assert json.loads(raw) == {"ok": False, "error": {
            "code": "agent_backend_unavailable", "message": "The Continuo backend is unavailable", "where": where,
        }}
