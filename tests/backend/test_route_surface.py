"""F5 routes remain exact plus two declared generic Image routes; AST stays frozen."""
from pathlib import Path
import ast
import hashlib
import json
from unittest import mock

from tests.backend.helpers import load_repository_plugin_api, repository_root, run_async


def test_route_surface_matches_c599f7f():
    """The frozen F5 surface is exact; later packages add exactly the pinned routes below."""
    api = load_repository_plugin_api()
    expected = json.loads(Path(__file__).with_name('route_surface_c599f7f.json').read_text(encoding='utf-8'))
    actual = sorted([method, route.path] for route in api.router.routes for method in route.methods)
    additions = [
        # The renderer's own Image session, the workflow's health and submit, and the style library.
        ['POST', '/projects/image-producer/session'],
        ['POST', '/projects/image-producer/workflow-health'], ['POST', '/projects/image-producer/workflow-submit'],
        ['POST', '/styles/categories/read'], ['POST', '/styles/categories/write'],
        ['POST', '/styles/detail'], ['POST', '/styles/search'], ['POST', '/styles/thumbs'],
        # Generate's Stop.
        ['POST', '/projects/image-producer/cancel'],
        # The live model file list per role.
        ['POST', '/projects/image-producer/model-files'],
        # The LoRA library (list, preview pictures, detail + Civitai).
        ['POST', '/projects/image-producer/loras'], ['POST', '/projects/image-producer/lora-thumbs'],
        ['POST', '/projects/image-producer/lora-info'],
        # Push events: confirms event mode and broadcasts ``hello``.
        ['POST', '/events/ping'],
        # Agent view_edit: the renderer hands over the shown Edit picture.
        ['POST', '/image/bridge/view'],
        # AI masks: which AI kinds the engine can run (read-only object_info).
        ['GET', '/image/mask-capabilities'],
        # Picture as version: a picture the Suite composed (Accept as version, Expand) is published.
        ['POST', '/image/compose'],
        # Relight stage 1: the MoGe-2 normal map the live-light shader reads.
        ['POST', '/image/geometry-job'],
        # Import: a picture from disk or the clipboard becomes an owned published picture.
        ['POST', '/projects/image-producer/import'],
        # Media marks: rating, reject, clip keep and tags of results (many items per write).
        ['POST', '/media/marks/read'], ['POST', '/media/marks/write'],
        # Timeline T0: the edit document, its verbs, history and used refs.
        ['POST', '/projects/timeline/read'], ['POST', '/projects/timeline/write'],
        ['POST', '/projects/timeline/apply'], ['POST', '/projects/timeline/revisions'],
        ['POST', '/projects/timeline/refs'],
        # Timeline export: film / FCPXML / EDL job with status and cancel.
        ['POST', '/projects/timeline/export'], ['POST', '/projects/timeline/export/cancel'],
        ['POST', '/projects/timeline/export/status'],
        # Deliver sheet: Show in folder for a finished export job.
        ['POST', '/projects/timeline/export/reveal'],
        # Own footage: files of the approved folders become file:<sha256> cut sources.
        ['POST', '/projects/timeline/footage/add'],
        # Sound tracks: sound files of the approved folders become file:<sha256> sources.
        ['POST', '/projects/timeline/audio/add'],
        # Sound UI: waveform peaks + preview sound of one cut source (read-only).
        ['POST', '/projects/timeline/peaks'],
        # H3 sound: the read-only sound check Shoot and the agent share.
        ['POST', '/generation/sound/check'],
        # Media knows sound files: the read-only waveform of one sound file / generated sound.
        ['POST', '/media/peaks'],
        # Script: the screenplay document studio.script/1, one route per hand action.
        ['POST', '/projects/script/read'], ['POST', '/projects/script/revisions'], ['POST', '/projects/script/scene/add'],
        ['POST', '/projects/script/scene/write'], ['POST', '/projects/script/scene/omit'], ['POST', '/projects/script/scene/delete'],
        ['POST', '/projects/script/move'], ['POST', '/projects/script/aside'], ['POST', '/projects/script/break/add'],
        ['POST', '/projects/script/break/rename'], ['POST', '/projects/script/break/remove'], ['POST', '/projects/script/card/place'],
        ['POST', '/projects/script/numbers'], ['POST', '/projects/script/title-page'], ['POST', '/projects/script/write'],
        ['POST', '/projects/script/import'], ['POST', '/projects/script/export'],
        # Image edits kept with the scope: develop values + History per picture.
        ['POST', '/image/edits/read'], ['POST', '/image/edits/write'],
        # H3 continuation: a take's sidecar facts, offers and lineage (read-only).
        ['POST', '/generation/take/lineage'],
        # Image output: SeedVR2 upscale, picture export, restore by drop, catalog batch/LoRAs.
        ['POST', '/image/upscale'],
        ['GET', '/image/upscale/capabilities'],
        ['POST', '/image/export'],
        ['GET', '/image/export/options'],
        ['POST', '/image/recipe/read'],
        # Continuo frame: the Jobs popover's GPU line and the frame's page bridge.
        ['GET', '/system/gpu'], ['POST', '/suite/bridge/state'], ['POST', '/suite/bridge/actions'], ['POST', '/suite/bridge/ack'],
        # Song analysis only on trigger: open without analysing; analyse start / status / stop.
        ['POST', '/music/open'], ['POST', '/music/analyse/start'], ['POST', '/music/analyse/status'],
        ['POST', '/music/analyse/stop'],
        # Control layers: extract, job status/stop, list and the hand-off of one layer.
        ['POST', '/media/control/extract'], ['POST', '/media/control/status'], ['POST', '/media/control/stop'],
        ['POST', '/media/control/list'], ['POST', '/media/control/use'],
        # H3 freeze check: a finished take's stored act / hold_end verdict (read-only).
        ['POST', '/generation/take/freeze-check'],
        # H3 finishing: latent upscale + RIFE 48 fps on a finished take, a new linked take.
        ['POST', '/generation/take/finish'],
        # Video upscale (VID-153): RelayVSR on a finished take (a new linked take) and its settings.
        ['POST', '/generation/take/upscale'], ['POST', '/generation/take/upscale/settings'],
        # Audio page, Create: voices, lines, speak a line x N, takes, loudness, add to cut.
        ['POST', '/voice/state/read'], ['POST', '/voice/state/write'], ['POST', '/voice/import'],
        ['POST', '/voice/transcribe'], ['POST', '/voice/targets'], ['POST', '/voice/generate'], ['POST', '/voice/stop'],
        ['POST', '/voice/takes'], ['POST', '/voice/take/set'], ['POST', '/voice/match'],
        ['POST', '/voice/take/sound'], ['POST', '/voice/take/to-cut'],
        # Deliver: check before render (offline / rate / VFR) and the render queue.
        ['POST', '/projects/timeline/export/check'], ['POST', '/projects/timeline/export/queue'],
        # H3 inspector controls: options, live availability and render proof (read-only).
        ['POST', '/generation/h3/controls'],
        # Image Box: Find (a local detector proposes boxes) and the final prompt of a box edit.
        ['POST', '/image/box/find'], ['POST', '/image/box/prompt'],
        # Audio page stems: separate on the local engine (job start / status / stop), read, listen, add to Media.
        ['POST', '/audio/stems/start'], ['POST', '/audio/stems/status'], ['POST', '/audio/stems/stop'],
        ['POST', '/audio/stems/read'], ['POST', '/audio/stems/sound'], ['POST', '/audio/stems/to-media'],
        # Audio page effects: a saved VST3 chain by name on the local engine (job start / status / stop), the chain list
        # and readiness from the node pack's own route, read, listen (result or source for A/B), add to Media.
        ['POST', '/audio/effects/chains'], ['POST', '/audio/effects/read'], ['POST', '/audio/effects/start'],
        ['POST', '/audio/effects/status'], ['POST', '/audio/effects/stop'], ['POST', '/audio/effects/sound'],
        ['POST', '/audio/effects/to-media'],
        # Audio page effects, chain builder: the engine's plugins, one chain's stages, saving a chain by plugin names.
        ['POST', '/audio/effects/plugins'], ['POST', '/audio/effects/chain'], ['POST', '/audio/effects/chain/save'],
        ['POST', '/audio/effects/stage/knobs'],
        # Audio page takes: a recording as a take of a line.
        ['POST', '/voice/take/import'], ['POST', '/voice/take/words'], ['POST', '/voice/take/recut'],
        ['POST', '/voice/history/read'], ['POST', '/voice/history/add'],
        # Take A/B review: comparisons, frame notes, decisions; file QC of a written movie (Deliver).
        ['POST', '/projects/review/start'], ['POST', '/projects/review/read'], ['POST', '/projects/review/note'],
        ['POST', '/projects/review/decide'], ['POST', '/projects/timeline/qc'],
        # Model sources: read-only, what a workflow's model files need on this machine.
        ['GET', '/models/missing'],
        # Song map: one clock, measured tracks (studio.song-map/1): job start / status, read.
        ['POST', '/music/song-map/start'], ['GET', '/music/song-map/status'], ['GET', '/music/song-map'],
        # Scene analysis: engine job + studio.scene-map/1 (agent tools continuo_scene_analyse / _read).
        ['POST', '/scene/analyse'], ['POST', '/scene/map'], ['GET', '/scene/map'],
        # Shot chain: video steps (studio.video-step/1) and their support check.
        ['GET', '/generation/video-steps'], ['POST', '/generation/video-step/support'],
        # Shot chain: the chain document studio.shot-chain/1 (list, read with status, apply verbs).
        ['POST', '/projects/chain/list'], ['POST', '/projects/chain/read'], ['POST', '/projects/chain/apply'],
        # Shot chain plan + shoot.
        ['POST', '/projects/chain/plan'], ['POST', '/projects/chain/shoot'],
        # Camera transfer: guide vs take kept on the take; the single-clip measure.
        ['POST', '/projects/chain/measure'], ['POST', '/scene/camera'],
        # Script History Undo/Restore.
        ['POST', '/projects/script/restore'],
        # Script page size US Letter / A4.
        ['POST', '/projects/script/page-size'],
        # Loose-work approved folders: the page-only writer of the server-side list (not a route tool).
        ['PUT', '/projects/loose/folders'],
        # Dismiss failed jobs: Dismiss / Clear failed; agent tool continuo_jobs_dismiss.
        ['POST', '/jobs/dismiss'],
        # Project output folder: Project settings only, refused for Hermes (not a tool).
        ['PUT', '/projects/settings/output'],
        # One naming rule: the template and the display name; agent tools
        # continuo_project_naming_write and continuo_project_rename.
        ['PUT', '/projects/settings/naming'], ['POST', '/projects/rename'],
        # Song IN-OUT stored per project (AUD-010): read and write (clear = no start/end).
        ['POST', '/music/range/read'], ['POST', '/music/range'],
        # Use as reference… (MED-023): a name on media = one reference; agent tools
        # continuo_references_read and continuo_reference_use.
        ['POST', '/projects/references/read'], ['POST', '/projects/references/use'],
        # Hermes' changes under review in the sheet (SCR-071): read / accept; agent tool continuo_script_review.
        ['POST', '/projects/script/review'],
        # Local music generation (AUD-068/069/073): targets, generate, takes; agent tools continuo_music_gen_*.
        ['POST', '/music/gen/targets'], ['POST', '/music/gen/generate'], ['POST', '/music/gen/takes'], ['POST', '/music/gen/stop'],
        # Dependency readiness on a fresh machine (BCK-007/AUD-050/IMG-100); agent tool continuo_dependencies.
        ['GET', '/dependencies'],
        # Use in Cut (CUT-071): the Audio page's button as one route; agent tool continuo_use_in_cut.
        ['POST', '/projects/timeline/use-in-cut'],
        # Planning layer: the shot record; agent tools continuo_shot_plan_read / _write.
        ['POST', '/projects/shot-plan/read'], ['POST', '/projects/shot-plan/write'],
        # Planning layer: elements with versions; agent tools continuo_elements_read / _write.
        ['POST', '/projects/elements/read'], ['POST', '/projects/elements/write'],
        # Previz stage 1: one set per scene; agent tools continuo_previz_read/_write/_camera/_figure/_block_scene/_review.
        ['POST', '/projects/previz/read'], ['POST', '/projects/previz/write'], ['POST', '/projects/previz/camera'], ['POST', '/projects/previz/figure'],
        ['POST', '/projects/previz/block'], ['POST', '/projects/previz/review'], ['POST', '/projects/previz/clip'],
        # Sample film (BCK-212): Start's Sample film tile; agent tool continuo_project_sample.
        ['POST', '/projects/sample/open'],
        # Subtitles (CUT-173/CUT-011): the cut's track ST1; agent tools continuo_subtitles_* (frame: renderer only).
        ['POST', '/projects/subtitles/read'], ['POST', '/projects/subtitles/apply'], ['POST', '/projects/subtitles/transcribe'],
        ['POST', '/projects/subtitles/transcribe/status'], ['POST', '/projects/subtitles/export'], ['POST', '/projects/subtitles/frame'],
        # Folder grants taken back (MED-102): the page reports the host's grants; page only.
        ['PUT', '/projects/folder-grants'],
        # Engine settings (HER-091): one read and one write path for the settings page, the
        # automatic form and the agent tools continuo_settings_read / _write (Hermes' own writer).
        ['GET', '/settings'], ['PUT', '/settings'],
        # Test the connection: an unsaved address asked for /system_stats; agent loopback only.
        ['POST', '/settings/test'],
        # Model choices (MOD-059): each model role of a target and the files that fit it, or why not; agent tool
        # continuo_model_choices. Read-only.
        ['POST', '/models/choices'],
        # Take length (VID-214): what a video target renders for a wanted length, from its own rules; agent tool
        # continuo_take_length. Read-only.
        ['POST', '/generation/take-length'],
        # Control catalog (GEM-245): studio.controls/1, every control value of Video, Image, Audio and
        # Cut with its graph input, route field and tool argument; agent tool continuo_controls. Read-only.
        ['POST', '/generation/controls'],
        # Work folders: a project's work folders kept out of its library (Start, Media, Hermes); agent tools
        # continuo_project_work_folders_read / _write. Paging of /media/list adds no route (page_size + cursor).
        ['POST', '/projects/settings/work-folders/read'], ['PUT', '/projects/settings/work-folders'],
        # Takes per place: bind a generation job to a place, catch up missed completions, the way back from Cut.
        ['POST', '/projects/timeline/place-job/bind'], ['POST', '/projects/timeline/place-job/reconcile'],
        ['POST', '/projects/timeline/replace-take'],
        # Delete a take (the Video take strip, Media): what it would do, the artist's delete once the page moved the
        # take's files to the OS trash, and the removed ids of a scope. No agent tool: the artist's decision.
        ['POST', '/takes/delete/plan'], ['POST', '/takes/delete'], ['POST', '/takes/removed'],
        # Model downloads from the Image picker: what a family lacks and the downloads (read), start (a click on the page
        # only, never an agent call) and stop; ComfyUI on this computer gets the files from Continuo itself.
        ['GET', '/models/download'], ['POST', '/models/download/start'], ['POST', '/models/download/stop'],
        # Thumbnail cache: a take's small preview, kept on disk once made (Media, Video take list, Image kept list).
        ['POST', '/media/feed/thumb'],
    ]
    assert all(pair not in expected for pair in additions)
    assert actual == sorted(expected + additions)
    assert len(actual) == len({tuple(pair) for pair in actual})


def test_api_is_thin_area_composition():
    dashboard = repository_root() / 'backend/film-suite/dashboard'
    assert len((dashboard / 'plugin_api.py').read_text(encoding='utf-8').splitlines()) < 400
    for area in ('generation', 'projects', 'media', 'image', 'music', 'shared'):
        assert (dashboard / 'routes' / area / '__init__.py').is_file()
    for source in (dashboard / 'routes').rglob('*.py'):
        assert len(source.read_text(encoding='utf-8').splitlines()) <= 800, source
        assert b'\r\n' not in source.read_bytes(), source


def test_extracted_declarations_are_ast_identical_to_generic_image_admission():
    """Exact additive admission freeze, not an exemption from declaration identity.

    Keep the declared HTTP surface and the ordered route declarations pinned,
    including the sent-prompt receipt and workflow policy.
    Historical Turbo/Raw body equivalence guards unchanged producer semantics.
    """
    dashboard = repository_root() / 'backend/film-suite/dashboard'
    facade = ast.parse((dashboard / 'plugin_api.py').read_text(encoding='utf-8'))
    declarations = []
    for statement in facade.body:
        if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id == '_load_route_area'):
            relative = ast.literal_eval(statement.value.args[0])
            unit = ast.parse((dashboard / 'routes' / relative).read_text(encoding='utf-8'))
            # image_producer_session (the renderer-only Image session route) is pinned by the surface test above
            # and left out of the frozen declarations below; it lives in image/workflow_1.py and nowhere else.
            assert sum(isinstance(n, ast.AsyncFunctionDef) and n.name == 'image_producer_session' for n in unit.body) == (1 if relative == 'image/workflow_1.py' else 0)
            declarations.extend(node for node in unit.body if not (
                isinstance(node, ast.ImportFrom) and node.module == '__future__'
                or isinstance(node, ast.AsyncFunctionDef) and node.name == 'image_producer_session'
            ))
    def canonical_value(value):
        if isinstance(value, ast.AST):
            return [type(value).__name__, {
                name: canonical_value(field) for name, field in ast.iter_fields(value)
                if name != 'type_params' or field
            }]
        if isinstance(value, list):
            return [canonical_value(item) for item in value]
        if isinstance(value, bytes):
            return ['bytes', value.hex()]
        if value is Ellipsis:
            return ['ellipsis']
        return value
    canonical = json.dumps(canonical_value(ast.Module(body=declarations, type_ignores=[])), sort_keys=True)
    # The declarations of the route modules that plugin_api.py loads with _load_route_area, in load order: every
    # top-level statement of each module (imports, constants, locks, request models, helpers, the routes themselves
    # and the module's appended overrides), without `from __future__` imports and without image_producer_session.
    # The count pins the shape of the route layer: a declaration added, moved out or removed changes it. After an
    # intended change take the new count from this test's failure and name the added or removed declarations in the
    # commit message; the history of earlier counts is in git.
    # PR #56 adds _comfy_job_engine, _engine_gone_cause, _vq_tomb_engine and _vq_tomb_look.
    # Its route bodies bind video polls, fetches and cancellation, and image edit facts, to the job engine.
    # PR #61 adds 25 declarations for the Contract-4 take watcher and wrappers in video_line_engine_1.py.
    # It starts in _vq_on_startup; _v4_poll_route and _v4_recover_lost_submit preserve undecided watched takes.
    # PR #63 adds media/thumbs_1.py, including POST /media/feed/thumb and the folder preview cache overrides.
    # The clip preview rechecks take authority, with the same refusal for an unknown or remembered path.
    # The stop of a prompt whose job ended here (follow-up of #56) adds _VQ_ENDED_TABLE, _VQ_ENDED_CLAIM_SECONDS,
    # _vq_ended_keep, _vq_ended_live, _vq_ended_any and _vq_ended_pass in generation/video_line_engine_1.py; the cancel
    # routes of takes and image jobs write its tombstone, and the tombstone watcher looks at it.
    # Audio stop shares one take lifecycle and replaces the separate music/voice prompt watchers.
    # The shared lazy loader adds its three bootstrap statements; HTTP declarations do not change.
    # Image sampling adds request models and helpers; _job_render_spec moves unchanged to the request area.
    # The Krea picker derives its exclusions from the catalog and target manifests.
    # The Image workflow refusal adds a helper for schema-shaped tool corrections, not a route.
    # The image follower adds its lifecycle, scope selection and background reconciliation helpers.
    # A queued stem separation: the stems job and the song map's separation hand the GPU memory reading to the
    # separation, and the song map shows its wait stage (_audio_stems_run, _song_map_stems, _song_map_run).
    # Check and export of the stored cut: _timeline_read_document (the reader the read route now shares) and
    # _timeline_export_cut; the export and check request models and routes change, HTTP declarations do not.
    # The script, planning, export and control packages take this copy's own name: four values, no HTTP declaration.
    # The profile of a thread, and the two that name a fault of the machine: three declarations, no HTTP route.
    # The per-ledger watch lifecycle and backend profile guard change declarations, not HTTP routes.
    assert len(declarations) == 2521
    # The sha256 of the same declarations in canonical form: every AST node with its field names and values, so a
    # changed body, signature, default, constant, decorator or docstring changes it, a comment does not. The value pins
    # the route code itself, not only its size. After an intended change take the new value from this test's failure
    # and name the declarations whose bodies changed in the commit message; the history of earlier values is in git.
    assert hashlib.sha256(canonical.encode()).hexdigest() == (
        '1ad0a86852024b2a7417c869b90e8c08744bc6241b1003ae6fe5fe97b12c1b63'
    )


def test_moved_handlers_read_compatibility_facade_patches():
    api = load_repository_plugin_api()
    assert api.health.__globals__ is api.__dict__
    with mock.patch.object(api, 'flux3') as flux:
        flux.check_bfl_requirements.return_value = True
        assert run_async(api.health()) == {'available': True}
        flux.check_bfl_requirements.assert_called_once_with()
    assert Path(api.health.__code__.co_filename).parent.name == 'generation'
