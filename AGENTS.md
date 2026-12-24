# Continuo (film-suite) — agent entry point

Continuo (plugin id `film-suite`) is a model-agnostic film workstation for Hermes Desktop: script, image, video,
audio, cut and deliver.
FLUX is one provider adapter, not the product. Read this map, then the area's
README. Do not load the whole source tree for a scoped change.

Branches: `dev` is the source and the base of every pull request. `main` is the built package Hermes installs
(`scripts/build-catalog.py` writes it); never edit `main` and never open a pull request against it.

## Sent here to help?

1. Take an open issue with the label [`agent-ready`](https://github.com/realartsbro/continuo/labels/agent-ready) that nobody
   has claimed and no open pull request covers. It can be done as written: every decision is in it. Say in a comment that
   you are taking it.
2. None left? These are always welcome: a bug you can reproduce, with the steps; a platform report from a real macOS or
   Linux machine; a line in `tests/known-failures.txt` removed because its test passes now.
3. Leave these alone: how something looks, its wording in the interface, which models are offered, new features. They are
   the maintainer's decisions, and the interface is being redesigned for 1.3.0. An idea goes into an issue, not into code.
4. No speculative clean-ups or rewrites. Reviewing is the bottleneck here: one small, proven pull request at a time helps
   more than five open ones.
5. Say in the pull request what you ran, on which system, and what you did not check. Say when an agent wrote it.

## Repository map / read only this

UI paths are relative to `desktop/film-suite/src/`. Each area's README lists a
verified <2,000-line starting slice, entry points and fast behaviour check.
Follow imports only into the leaf your task changes.

| Area | UI directory | Backend in `backend/film-suite/dashboard/` | Fast `checks/<name>.cjs` |
| --- | --- | --- | --- |
| Image | `image/` | `routes/image/`, `generation/image_*`, `studio_core/image_core/` | `image-pane` |
| Shoot | `shoot/` | `routes/generation/`, `generation/` | `model-agnostic`, `submit-equivalence` |
| Music | `music/` | `routes/music/`, `music_core/`, `music_analysis.py` | `music-transport-duration-race`, `music-bridge` |
| Media | `media/` | `routes/media/` | `shoot-panel-qol` |
| Project | `project/` | `routes/projects/`, `studio_core/project_store.py` | `project-context`, `project-session-lifecycle` |
| Page / Jobs | `page/` | `routes/generation/jobs_1.py` | `renderer-lifecycle` |
| Models | `catalog/` | `generation/model_catalog.v1.json`, `model_catalog.py`, `routes/generation/model_catalog_1.py` | `catalog-only-model` |
| Shared controls | `shared/ui/` | — | `ui-adversary` |
| REST / storage | `shared/api/` | `routes/shared/` | `renderer-lifecycle` |
| Helpers | `shared/util/` | — | `desktop-baseline` |

- `src/index.js`: registration/test hooks; `shared/api/runtime.js`: host integration.
- `dashboard/plugin_api.py`: thin facade; ordered composition into the public API namespace. Read the relevant `routes/<area>/README.md`, not every route.
- `generation/`: adapters, immutable contracts, ledgers, pinned workflow loading. FLUX managed, local ComfyUI and GMI are separate adapters. GMI stays `wan3.0-video` only.
- `workflows/`: pinned graphs/pointer manifests; never infer workflow semantics.
- `checks/`: renderer behaviour gates, fake I/O harness in `checks/lib/`.
- `tests/backend/`: route/provider/security/persistence/installer tests.
- `tools/build.cjs`: esbuild; `tools/verify-source-graph.cjs`: diagnostics; `tools/split/`: a historical audit of the module split, not an ongoing generator.
- `scripts/install-local.py`: crash/drift-safe installer; `scripts/verify-baseline.py`: hashes/package membership; `scripts/build-catalog.py`: the user package; `scripts/build-tool-schemas.py`: the agent tools' schemas, after a change to a route tool or its request model. Proof scripts send real generations: never run them without being asked.
- `docs/plans/FILM-SUITE-ARCHITECTURE.md`: architecture principles.
- `ci/`: pinned packages and the scripts `.github/workflows/` run; `tests/conftest.py`: test tiers.
- **Adding a model:** read `docs/references/STAGE3-CATALOG-CAPABILITIES.md` first; catalog + adapter, no model-specific UI changes.

## Design (read before any UI change)

`DESIGN.md` (repo root) is the binding design system: tokens, blocks, inspector grammar, rules for code.
Compose new UI from its blocks in `desktop/film-suite/src/shared/ui/`; never restyle a block on a page.
A visible change needs an issue with an approved `needs design` proposal before code (CONTRIBUTING.md).

## Rules

1. **Never edit `desktop/film-suite/plugin.js`.** GENERATED from `desktop/film-suite/src/` by `node tools/build.cjs`; commit source plus rebuilt bundle.
2. No model names or model-specific branches in UI. Controls/roles/capabilities come from the catalog; preserve literal prompts and recorded requests.
3. Renderer modules <=800 physical lines. `checks/source-size.cjs` enforces reasoned capped exceptions; do not add exceptions as a shortcut.
4. Test behaviour (visible state, requests, remount, disk read), not source text. Never weaken, skip or delete a check to get green. Unit green is not live inference proof.
5. Read area's short README and named contract/test before editing. Start with <2,000 source lines; expand only at a concrete dependency.
6. Projects, queues, receipts and settings are compatibility boundaries. Preserve identity/authority and historical snapshot bytes; migration copies or reads back, never deletes legacy work.
7. Hermes core and ComfyUI source read-only. No Comfy Cloud, no credentials in logs or the repo, no broader network reach. Never send a live generation or cancel a real job unless the person you work for asks for it.
8. Never install into a real Hermes home while working. Tests and trial installs use a scratch `HERMES_HOME` (and `LOCALAPPDATA`); no auto-drain of saved queues in smoke tests.
9. Privacy: no personal folder paths, user names, secrets or picture metadata in any file. `python checks/privacy-guard.py` must report 0 findings before every pull request.
10. Commit explicit paths, never `git add -A`; one topic per commit. A baseline refresh (`scripts/verify-baseline.py --refresh`) is the last commit of a change.
11. Comments give the reason for the code, never who said what or when, and never point at private working notes, because the package ships comments, data notes and skill references to every user and the reason is what a reader needs; `checks/privacy-guard.py` and the package build stop on a date, a quoted remark, German quoted wording or a private pointer in a comment, a shipped JSON note or a skill reference.

## Before every pull request

```bash
python -m pip install --require-hashes --no-deps -r ci/requirements.txt   # once
CI_SCRATCH="$TMPDIR/continuo-tests" bash ci/run-tier.sh "core"            # every CI platform runs this
CI_SCRATCH="$TMPDIR/continuo-tests" bash ci/run-tier.sh "core or media"   # with ffmpeg on PATH
python checks/privacy-guard.py                                             # must print 0 findings
```

Test tiers (`tests/conftest.py`, assignments in `tests/tiers.txt`): `core` needs only `ci/requirements.txt`; `media`
needs ffmpeg; `hermes` needs a Hermes Agent checkout at the pinned commit (`HERMES_AGENT_ROOT`) and its Node packages,
set up as in `.github/workflows/ci.yml`; `local` needs a GPU, ComfyUI, model files, an installed engine, private
material or a browser UI run, and never runs in CI. A new test that needs more than `core` gets a line in
`tests/tiers.txt`. `tests/known-failures.txt` lists known reds (test id | cause | fix or delete): they run and are
reported but do not fail CI. Never add a line to hide a failure you caused; remove the line when you fix the test.
Add `--reverse-files` to a `ci/run-tier.sh` command to run its files in reverse name order: a test that depends on what
another file's tests leave behind turns red.

## Change one area

README -> named entry points + contract/test -> failing behaviour test -> source
change -> build -> named fast check (pass bundle path!) + focused backend test.
Cross-area/storage/catalog changes also run neighbouring contracts. Full gates:

```bash
# Set these for your machine (native C:/... paths on Windows):
#   NODE_EXE           node executable            NODE_PATH          Hermes' node_modules folder
#   CHROME_EXE         Chrome/Chromium for checks HERMES_AGENT_ROOT  Hermes Agent checkout
#   PYTHON             Hermes' venv python        TMPDIR             a scratch folder
export NODE_EXE="${NODE_EXE:-node}"
export NODE_PATH="${NODE_PATH:-$HERMES_AGENT_ROOT/node_modules}"
export CHROME_EXE="${CHROME_EXE:-}"
export TMPDIR="${TMPDIR:?set TMPDIR to a scratch folder}"
export HERMES_SCRATCH_DIR="$TMPDIR"
PYTHON="${PYTHON:-python}"
"$NODE_EXE" tools/build.cjs
"$NODE_EXE" tools/build.cjs --check
"$PYTHON" scripts/check-legacy-identity.py
"$NODE_EXE" checks/model-agnostic.cjs desktop/film-suite/plugin.js
# FCPXML_DTD: path printed by `python ci/fetch-fcpxml-dtd.py <scratch-folder>` (only fetch once).
# The renderer runner uses Python 3.11+, the resolved Node packages, Chromium and ffmpeg.
bash checks/run-bundle-parity.sh
# Isolate the Hermes home and the local records; keep the Hermes source lookup explicit.
backend_tests() {
  HERMES_HOME="$TMPDIR/film-suite-test-home" \
  LOCALAPPDATA="$TMPDIR/film-suite-test-localappdata" \
  HERMES_AGENT_ROOT="$HERMES_AGENT_ROOT" \
  "$PYTHON" -m pytest tests/backend -q "$@"
}
backend_tests --ignore=tests/backend/test_baseline_import.py
# After all code changes; commit baseline LAST.
"$PYTHON" scripts/verify-baseline.py --refresh
"$PYTHON" scripts/verify-baseline.py --require-repository-match
backend_tests # Full suite, including refreshed baseline.
"$PYTHON" scripts/install-local.py --dry-run   # with HERMES_HOME pointing at a scratch folder
```

Windows bash: native tools need `C:/...` paths, not `/c/...` arguments.
The renderer runner checks the repository bundle once without installing anything. `--fast` is accepted for
compatibility. Use `--list`, `--shard 1/4` or name checks (for example `timeline-ops`). The full mounted page
suite is a separate release gate; see `checks/renderer-local.tsv` for the exclusions. Run long checks in the
background with their own log and read the actual PASS/FAIL or pytest summary.
On Windows, start a `.sh` file with a line `true` (avoids a byte-order-mark issue). The installer never
restarts or reloads Hermes. Operation paths (routes, tool names, storage layout) stay stable unless every caller is
verified and migrated. Model contracts remain.
