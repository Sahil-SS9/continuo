// Migrated declarations: original text and comments preserved.
import { stopAudioTake, voiceProjectRef } from "../audio/voice-api.js";
import { $shootControlRequest } from "../media/control/media-control.js";
import { imageOwnerScope } from "../image/builder-model/status-poll-limit.js";
import { useOpeningFrameAction } from "../image/components/fim-model-header.js";
import { canCancelJob } from "../shared/api/jobs/normalize-status.js";
import { cancelRequestBody } from "../shared/api/receipts/poll-request-body.js";
import { FilmSuiteImageModule } from "../image/module/film-suite-image-module.js";
import { useMediaFeed } from "../media/feed/normalize-media-item.js";
import { MediaColumn } from "../media/column/media-column.js";
import { useProjectScript } from "../media/column/media-shot-picker.js";
import { MEDIA_COLUMN_DOCK_PX, useMediaColumn } from "../media/column/media-column-model.js";
import { FilmSuiteLightbox } from "../media/lightbox/media-compare.js";
import { FilmSuiteMedia } from "../media/view/film-suite-media.js";
import { FilmSuiteTimelineModule } from "../timeline/view/film-suite-timeline-module.js";
import { $timelineCutRequest } from "../timeline/view/timeline-add.js";
import { $timelineSongRequest } from "../timeline/view/timeline-song.js";
import { openFileInCut } from "../timeline/view/timeline-source-request.js";
import { $cutInspector, $cutInspectorRequest } from "../timeline/view/timeline-readouts.js";
import { $timelineContinueRequest } from "../timeline/view/timeline-continue.js";
import { ProjectStartScreen } from "../project/start/project-start-screen.js";
import { $projectChooser, chooseNoProject, closeProjectChooser, openRecent, recheckRecent, refuseWhileBusy, requestShootContextChange, requestShootContextChangeWhenSaved, useProjectSwitchBlocked, useProjectDialogHost, useProjectSession } from "../project/session/project-session.js";
import { contextSwitchBlocked, projectContextKey } from "../project/context/project-state-keys.js";
import { $imageOpenRequest, $imageRestoreRequest, $shootContext, $shootOwner, $shootStageTake } from "../shared/api/state.js";
import { usePluginEventsSession } from "../shared/api/plugin-events.js";
import { rest } from "../shared/api/runtime.js";
import { storageGet, storageSet } from "../shared/api/storage.js";
import { useCallback, useEffect, useRef, useState } from "../shared/util/react.js";
import { useWindowControlsRoom } from "./window-controls-room.js";
import { shootMediaApi, shootRetryApi, shootWorkState } from "../shoot/workbench.js";
import { ShootWorkspace } from "../shoot/workspace/shoot-workspace.js";
import { FILM_SUITE_MODULE_KEY, FILM_SUITE_WIDE_PX, markResent, mergeRefusedTakes, useFilmSuiteJobs } from "./jobs/film-suite-path.js";
import { FILM_SUITE_PAGE_CSS } from "./styles/film-suite-page-css.js";
import { FRAME_BAR_CSS, FrameBar } from "./frame/frame-bar.js";
import { $pageRequest } from "./page-request.js";
import { DeliverScope, FRAME_MODULE_IDS, FRAME_PAGE_LABEL, requestDeliver, useOwnDeliverStores } from "./frame/frame-pages.js";
import { $frameJobs } from "./frame/frame-jobs.js";
import { newWindowId, useSuiteBridge } from "./frame/frame-bridge.js";
import { ScriptPage, scriptBridgeState, useScript } from "../script/page/script-page.js";
import { runScriptAction, useScriptLive } from "../script/page/script-write.js";
import { importPicture, isImportPath, openImported } from "../image/import/import-api.js";
import { pathsFromDrop } from "../shared/util/paths/is-url.js";
import { useExportEvents } from "../timeline/deliver/deliver-queue.js";
import { TakeDeleteHost, requestTakeDelete } from "../shoot/takes/take-delete.js";
import { Button, atom, cn, useValue } from "@hermes/plugin-sdk";
import { jsx, jsxs } from "react/jsx-runtime";


// `suite` is null for the classic side pane. The Film Suite page passes
// { view, onView, focusRequest, onOpenMedia }: it renders the Shoot canvas
// (view 'canvas') or the classic tabs (view 'classic') from the SAME
// workbench instance, so switching never starts a second queue or poll loop.
// The project decision is suite-level (project/session/project-session.js);
// this pane only renders the workspace for it, behind the Shoot lease.
function ShootPane({ tabRequest = null, suite = null } = {}) {
  // One Shoot workspace at a time: the side pane and the Film Suite page can
  // both be open, and two workspaces would run two drain loops over the same
  // saved queue (a double submission). The first mount owns Shoot; the other
  // shows where it is and can take it over when no work is in flight.
  const [leaseId] = useState(() => 'shoot_' + Math.random().toString(36).slice(2))
  const shootOwner = useValue($shootOwner)
  const ownsShoot = shootOwner === leaseId
  useEffect(() => {
    if (!$shootOwner.get()) $shootOwner.set(leaseId)
    return () => {
      if ($shootOwner.get() === leaseId) $shootOwner.set(null)
    }
  }, [leaseId])
  useEffect(() => {
    // Read the atom, not the render value: when the owner leaves, the first
    // remaining mount claims Shoot and the next one must see that claim.
    if (!$shootOwner.get()) $shootOwner.set(leaseId)
  }, [shootOwner, leaseId])
  const { decision, chooser } = useProjectSession()
  // Outside the Film Suite page (classic pane on its own) this pane shows the
  // project start screen itself, in its own area; inside the page, the page does.
  const dialogHost = useProjectDialogHost(!suite)
  const startShown = dialogHost && (!decision || chooser.open)
  const start = startShown ? jsx(ProjectStartScreen, {}, 'project-start') : null

  if (!ownsShoot) {
    if (start) return start
    const blocked = contextSwitchBlocked(shootWorkState, shootWorkState.heldQueue)
    return jsxs('div', {
      className: 'flex h-full min-h-0 flex-col items-center justify-center gap-2 p-6 text-center text-xs text-(--ui-text-secondary)',
      'data-testid': 'shoot-elsewhere',
      children: [
        jsx('p', { children: 'Video is open in another Continuo view.' }),
        jsx('p', {
          className: 'max-w-72 text-(--ui-text-tertiary)',
          children: 'One Video view at a time'
        }),
        jsx(Button, {
          type: 'button',
          variant: 'secondary',
          disabled: blocked,
          title: blocked ? 'Video work is running' : 'Move Video into this view',
          onClick: () => $shootOwner.set(leaseId),
          children: 'Use Video here'
        })
      ]
    })
  }

  if (decision) {
    const contextKey = decision.project ? projectContextKey(decision.project) : 'no-project'
    const workspace = jsx(ShootWorkspace, {
      key: contextKey,
      project: decision.project || null,
      contextKey,
      contextEpoch: decision.contextEpoch,
      tabRequest,
      suite
    })
    if (!start) return workspace
    // Switching project: the start screen takes the pane; the workspace stays
    // mounted (hidden) so Back returns to it exactly as it was.
    return [jsx('div', { style: { display: 'none' }, 'data-testid': 'shoot-behind-start', children: workspace }, 'workspace'), start]
  }
  // No decision yet: only the start screen; nothing of the workspace mounts
  // (no storage reads, no queue) until the artist decides.
  return start || jsx('div', { className: 'fsp-shoot-wait', 'data-testid': 'shoot-wait', 'aria-hidden': 'true' })
}

// The page: the start screen B-S1 alone until a project decision exists; after it, the
// Continuo bar R2 at the bottom (project · Start + pages · jobs) under the page that is open.
// Start is a page of the bar: the decided work stays mounted (hidden) under it, so leaving
// Start returns to it exactly as it was.
// The suite owns its keys wherever it is shown. On the full page Hermes already
// stands its composer down ($workspaceIsPage), but opened in a split beside the
// chat (sidebar row > Open in split) it does not: a bare B, F, M, [ or Enter on
// the Image canvas went into the chat composer and took the focus (measured in
// the real app). `data-terminal` is Hermes' keyboard-ownership marker
// (composerFocusBlockedBySurface: type-to-focus, soft '/' and Enter, paste and
// Ctrl+L stand down while focus is inside); `data-remote-screen` tells Ctrl+W
// this is not a terminal tab, as the Bots remote screen does (close-tab.ts).
const FILM_SUITE_OWNS_KEYS = { 'data-terminal': '', 'data-remote-screen': '' }

// What a drop on Start carries: local paths, else the first File (bytes).
function dropPayload(event) {
  const paths = pathsFromDrop(event).filter(path => !/^https?:/i.test(path))
  return { paths, file: paths.length ? null : [...((event.dataTransfer && event.dataTransfer.files) || [])][0] || null }
}

// A drop on the very first start screen (no project chosen yet): Loose work is chosen and the
// workspace opens the picture once it is mounted (its Shoot folders approve a local path).
const $startDrop = atom(null)

// A file dropped on Start: a picture opens in Image (the same import as the Image canvas);
// anything else is named, not guessed. Resolves to a note ('' = opened).
async function openDroppedFile({ paths, file }, ownerScope, wake, onOpened) {
  const name = paths[0] || (file && file.name) || ''
  if (!paths.length && !file) return 'That drop carried no readable file.'
  if (!isImportPath(name) && !(file && /^image\//.test(file.type || ''))) return `${String(name).split(/[\\/]/).pop()} cannot be opened from Start`
  try {
    const picture = await importPicture(ownerScope, paths.length ? { path: paths[0], wake } : { file, wake })
    onOpened()
    openImported(picture)
    return ''
  } catch (error) {
    return String((error && error.message) || error)
  }
}

function dropBeforeDecision(event) {
  const payload = dropPayload(event)
  if (!payload.paths.length && !payload.file) return 'That drop carried no readable file.'
  $startDrop.set({ ...payload, n: Date.now() })
  storageSet(FILM_SUITE_MODULE_KEY, 'image')
  chooseNoProject()
  return ''
}

// FRM-028: Start as Hermes reads it: the Recent tiles (id, name, available) and whether a project is opening.
function startBridgeState(chooser) {
  const recent = (Array.isArray(chooser.recent) ? chooser.recent : []).filter(p => p && typeof p.project_id === 'string' && /^prj_[0-9a-f]{32}$/.test(p.project_id)).slice(0, 50)
  // A name that reads like a path is left out (the bridge snapshot is path-free; suite_bridge refuses it whole).
  const name = p => { const n = String(p.name || '').slice(0, 200); return /(^|[\s"'(=])([A-Za-z]:[\\/]|\\\\[^\\]|\/(Users|home|tmp|var|mnt)\/)/.test(n) ? '' : n }
  return { recent: recent.map(p => ({ project_id: p.project_id, name: name(p), available: p.available !== false })), busy: chooser.busy === 'restore' || chooser.busy === 'open' ? chooser.busy : '' }
}

// Start's tiles for Hermes: open_project (a Recent tile) and no_project (Loose work), the same calls as their clicks
// (project-start-screen.js pick / pickLoose). A new project or a folder is the artist's own pick: no action.
async function runStartAction(action, chooser, current) {
  const kind = action && action.action
  if (kind === 'no_project') {
    if (current && current.kind === 'no-project' && closeProjectChooser()) return { ok: true, reason_code: null, message: null, applied: { project: null } }
    if (await refuseWhileBusy()) return { ok: false, reason_code: 'project_switch_blocked', message: 'Video work is running.', applied: null }
    chooseNoProject()
    return { ok: true, reason_code: null, message: null, applied: { project: null } }
  }
  const id = action && action.payload ? action.payload.project_id : ''
  let tile = (chooser.recent || []).find(p => p && p.project_id === id)
  if (!tile) return { ok: false, reason_code: 'project_not_recent', message: 'That project is not in Recent.', applied: null }
  // PRJ-062 (lane w22-cut): a folder Recent called missing may be back; read Recent again before refusing.
  if (tile.available === false) tile = (await recheckRecent(id)) || tile
  if (tile.available === false) return { ok: false, reason_code: 'project_folder_missing', message: 'Folder not found.', applied: null }
  if (current && current.project && current.project.project_id === id && closeProjectChooser()) return { ok: true, reason_code: null, message: null, applied: { project_id: id } }
  if (await refuseWhileBusy()) return { ok: false, reason_code: 'project_switch_blocked', message: 'Video work is running.', applied: null }
  await openRecent(tile)
  const now = $projectChooser.get()
  return now.error ? { ok: false, reason_code: 'project_open_failed', message: now.error, applied: null } : { ok: true, reason_code: null, message: null, applied: { project_id: id } }
}

// FRM-026: Hermes switches the open window's project from a decided page through the SAME steps as the hand: the bar's
// project chip (requestShootContextChange: active Video work blocks; a dirty timing draft shows its decision dialog
// on Music and nothing changes), then Start's tile (runStartAction: the same /projects/open-recent or Loose work).
// Where the hand would face the dialog, Hermes is refused (unsaved_changes) and the dialog stays for the artist.
async function switchProjectFromPage(action, current, showDecision) {
  const kind = action && action.action
  if (kind === 'no_project' && current && current.kind === 'no-project') return { ok: true, reason_code: null, message: null, applied: { project: null } }
  let chooser = $projectChooser.get()
  if (kind === 'open_project') {
    const id = action.payload ? action.payload.project_id : ''
    if (current && current.project && current.project.project_id === id) return { ok: true, reason_code: null, message: null, applied: { project_id: id } }
    // Checked before anything changes: a project that is not in Recent leaves the page as it is.
    if (!(chooser.recent || []).some(p => p && p.project_id === id) && rest) {
      const listed = await Promise.resolve(rest('/projects/recent', { method: 'GET', timeoutMs: 30_000 })).catch(() => null)
      chooser = { ...chooser, recent: Array.isArray(listed && listed.projects) ? listed.projects : [] }
    }
    let tile = (chooser.recent || []).find(p => p && p.project_id === id)
    if (!tile) return { ok: false, reason_code: 'project_not_recent', message: 'That project is not in Recent.', applied: null }
    // PRJ-062 (lane w22-cut): re-check a missing folder before refusing (Resolve re-checks offline media on access).
    if (tile.available === false) {
      tile = (await recheckRecent(id)) || tile
      chooser = $projectChooser.get()
    }
    if (tile.available === false) return { ok: false, reason_code: 'project_folder_missing', message: 'Folder not found.', applied: null }
  }
  if (await refuseWhileBusy()) return { ok: false, reason_code: 'project_switch_blocked', message: 'Video work is running.', applied: null }
  const step = requestShootContextChange(kind === 'no_project' ? 'no-project' : 'open-project')
  if (step === 'blocked') return { ok: false, reason_code: 'project_switch_blocked', message: 'Video work is running.', applied: null }
  if (step === 'pending') { showDecision(); return { ok: false, reason_code: 'unsaved_changes', message: 'Unsaved changes.', applied: null } }
  if (kind === 'no_project') return { ok: true, reason_code: null, message: null, applied: { project: null } }
  return runStartAction(action, { ...$projectChooser.get(), recent: chooser.recent }, null)
}

// The suite bridge before the first decision (FRM-028): the window is connected on Start, so Hermes reads Recent and
// picks a project or Loose work. open_page answers that a project comes first; Start is already open.
function StartBridge({ chooser, windowId }) {
  useSuiteBridge({ page: 'start', screen: 'start', project: null, surface_visible: true, script: null, start: startBridgeState(chooser) }, async action => {
    const kind = action && action.action
    if (kind === 'open_project' || kind === 'no_project') return runStartAction(action, $projectChooser.get(), null)
    if (kind === 'open_page' && action.payload && action.payload.page === 'start') return { ok: true, reason_code: null, message: null, applied: { page: 'start' } }
    return { ok: false, reason_code: 'project_not_chosen', message: 'No project chosen.', applied: null }
  }, windowId)
  return null
}

function FilmSuitePage() {
  const { decision, chooser } = useProjectSession()
  // The page shows the start screen even when a classic Shoot pane mounted first.
  useProjectDialogHost(true, true)
  // One window id per suite instance (main page or split tile), from Start to the decided page.
  const [windowId] = useState(newWindowId)
  const startOpen = !decision || chooser.open
  if (!decision) {
    return jsxs('div', {
      className: 'fsp is-start',
      'data-testid': 'film-suite-page',
      ...FILM_SUITE_OWNS_KEYS,
      'data-screen': 'start',
      children: [jsx('style', { children: FILM_SUITE_PAGE_CSS }, 'css'), jsx(StartBridge, { chooser, windowId }, 'bridge'), jsx(ProjectStartScreen, { onDropFiles: dropBeforeDecision }, 'project-start')]
    })
  }
  return jsx(FilmSuiteWorkspace, { startOpen, chooser, decision, windowId })
}

// The page the bar opens with: the saved one, else Image (a saved Deliver restores as Cut).
function savedPage() {
  const saved = storageGet(FILM_SUITE_MODULE_KEY, 'image')
  return FRAME_MODULE_IDS.includes(saved) ? saved : 'image'
}

function FilmSuiteWorkspace({ startOpen, chooser, decision, windowId }) {
  const context = useValue($shootContext)
  const project = context && context.project ? context.project : null
  const ownerScope = imageOwnerScope(project)
  // Export push (w4-fix 6): mounted once per window in the frame, so the job chip follows exports (Hermes' too)
  // on every page, also when Cut was never opened.
  useExportEvents(project)
  // `module` is the internal module id (script, music, image, shoot, timeline); the
  // Deliver page is the timeline module with its Deliver sheet open.
  const [module, setModuleState] = useState(savedPage)
  // P3S-8: this suite instance's own Deliver pair (main page and split tile never share it).
  const deliverStores = useOwnDeliverStores()
  const deliverState = useValue(deliverStores.state)
  const page = module === 'timeline' && deliverState.open ? 'deliver' : module
  // Shoot and Music share one workbench slot; the others have their own.
  const shootSideOf = id => id === 'shoot' || id === 'music'
  const [mounted, setMounted] = useState(() => ({ script: module === 'script', image: module === 'image', shoot: shootSideOf(module), timeline: module === 'timeline' }))
  const [shootTab, setShootTab] = useState(() => ({ tab: module === 'music' ? 'music' : 'create', n: 1 }))
  const rootRef = useRef(null)
  // Lane 1.2.6 (issue #18): the page root makes room under Hermes' self-drawn window buttons (window-controls-room.js).
  useWindowControlsRoom(rootRef)
  const [wide, setWide] = useState(false)
  // The Media column docks only while the page beside it keeps its full layout (>= 900 px, the
  // modules' own narrow line); below that it is the drawer over the page, as at 496 (board E3-spalte).
  const [dock, setDock] = useState(false)
  useEffect(() => {
    const node = rootRef.current
    if (!node || typeof ResizeObserver === 'undefined') return undefined
    const measure = width => { setWide(width >= FILM_SUITE_WIDE_PX); setDock(width >= MEDIA_COLUMN_DOCK_PX) }
    const observer = new ResizeObserver(entries => measure(entries[0] ? entries[0].contentRect.width : node.clientWidth))
    observer.observe(node)
    measure(node.clientWidth)
    return () => observer.disconnect()
  }, [])

  const setModule = useCallback((next, tab) => {
    setModuleState(next)
    storageSet(FILM_SUITE_MODULE_KEY, next)
    if (shootSideOf(next)) {
      setMounted(current => (current.shoot ? current : { ...current, shoot: true }))
      setShootTab(current => ({ tab: tab || (next === 'music' ? 'music' : 'create'), n: current.n + 1 }))
    } else {
      setMounted(current => (current[next] ? current : { ...current, [next]: true }))
    }
  }, [])
  // w45-s15 item 1 (FRM-020): a project made just now opens on the page you were on (was: always Image, UX review L1-04);
  // only the Media screen closes so the page shows.
  const createdKey = context && context.created && project ? projectContextKey(project) + ':' + (context.contextEpoch || '') : ''
  useEffect(() => { if (createdKey) setScreen('module') }, [createdKey])
  // The Media screen sits over the module area; the module stays mounted
  // (hidden) underneath, so Back returns to it exactly as it was.
  const [screen, setScreen] = useState('module')
  const [mediaFocus, setMediaFocus] = useState(null)
  // Pick for the cut (Timeline 2b-2): { place } while Media was opened by the Timeline's "Add takes
  // from Media"; any other way into Media is the plain browser.
  const [cutPick, setCutPick] = useState(null)
  const openMedia = useCallback((id, opts) => {
    setScreen('media')
    setMediaFocus({ id: id || null, n: Date.now() })
    setCutPick(opts && opts.cut ? { place: opts.cut } : null)
  }, [])
  // Add to cut: the Timeline places the sources (one apply); the page goes back to it.
  // opts.where: 'end' | 'playhead' (the source monitor's choice); default: where the Timeline said.
  const addToCut = useCallback((sources, opts) => {
    if (!sources || !sources.length) return
    $timelineCutRequest.set({ sources, where: opts && (opts.where === 'end' || opts.where === 'playhead') ? opts.where : undefined, n: Date.now() })
    setLightbox(null)
    setCutPick(null)
    setScreen('module')
    setModule('timeline')
  }, [setModule])
  const openInImage = useCallback(item => $imageOpenRequest.set({ item, n: Date.now() }), [])
  const useSettingsInImage = useCallback(item => {
    $imageRestoreRequest.set({ prompt: item.prompt, render_spec: item.spec, label: item.keptName || item.label })
    setScreen('module')
    setModule('image')
  }, [setModule])
  const [shootFocus, setShootFocus] = useState(null)
  const openInShoot = useCallback(item => {
    setScreen('module')
    setModule('shoot')
    if (item && item.id) setShootFocus({ id: item.id, item, n: Date.now() })
  }, [setModule])
  // Which of Shoot/Music the shared slot shows; it stays put while another page or
  // Media is on top, so returning finds the same surface.
  const [shootSide, setShootSide] = useState(() => (module === 'music' ? 'music' : 'shoot'))
  useEffect(() => { if (shootSideOf(module)) setShootSide(module) }, [module])
  const [lightbox, setLightbox] = useState(null)
  const openLarge = useCallback((id, ids, trigger) => setLightbox({ id, ids: ids || null, returnTo: trigger || (typeof document !== 'undefined' ? document.activeElement : null), n: Date.now() }), [])
  const useShootSettings = useCallback(held => {
    if (shootRetryApi) shootRetryApi.edit(held)
    setScreen('module')
    setModule('shoot')
  }, [setModule])
  // "Use as opening frame": ONE action for Image stage, kept rail, Media
  // detail and lightbox (one in-flight guard, one message). On success the
  // page lands in Shoot; the workbench applies the frame.
  const frameOpened = useCallback(() => {
    setLightbox(null)
    setScreen('module')
    setModule('shoot')
  }, [setModule])
  // A file of the artist's folders: the page's ONE Shoot workbench applies it with
  // the old Media tab's handlers (the path is already local: no staging), then
  // the page lands in Shoot with the editor for that mode in view.
  const [shootEditor, setShootEditor] = useState(0)
  const useFile = useCallback((action, file) => {
    const api = shootMediaApi
    if (!api || !file) return
    if (action === 'reveal') { api.reveal(file); return }
    if (!api.apply(action, file)) return
    setLightbox(null)
    setScreen('module')
    setModule('shoot')
    setShootEditor(Date.now())
  }, [setModule])
  const openFileLarge = useCallback((id, files, trigger) => { if (module === 'timeline' && openFileInCut((files || []).find(f => f && f.id === id))) { setScreen('module'); return } setLightbox({ id, files, returnTo: trigger || null, n: Date.now() }) }, [module]) // w11-cut M-100: a folder clip on Cut opens on the Source side
  // Shoot owns the approved folders. Opening Media (or "Add folder…") mounts
  // it hidden when it is not running yet: the SAME one workbench a visit to
  // Shoot would mount (lease and project gate unchanged), never a second one.
  const wakeShoot = useCallback(() => setMounted(current => (current.shoot ? current : { ...current, shoot: true })), [])
  useEffect(() => { if (screen === 'media') wakeShoot() }, [screen])
  // A control layer sent from Media (lane fs-ctrl): the page shows Shoot; the ONE workbench takes it.
  const controlRequest = useValue($shootControlRequest)
  useEffect(() => { if (controlRequest) frameOpened() }, [controlRequest])
  const frameAction = useOpeningFrameAction(ownerScope, frameOpened)
  const openingFrame = { ...frameAction, ownerScope }
  const shootSuite = {
    module: shootSide,
    openingFrame,
    visible: !startOpen && screen !== 'media' && shootSideOf(module),
    editorRequest: shootEditor,
    focusRequest: shootFocus,
    onOpenMedia: openMedia,
    onOpenLarge: openLarge,
    // Music "Use in cut": the Timeline places the song (place_music); the page shows the Timeline.
    onUseSongInCut: project ? song => { $timelineSongRequest.set({ song, n: Date.now() }); setScreen('module'); setModule('timeline') } : null,
    // Shoot "Place with its parent" (lane fs-obvb): the Timeline joins a continuation take to its parent (place_with_parent).
    onPlaceWithParent: project ? request => { $timelineContinueRequest.set({ ...request, n: Date.now() }); setScreen('module'); setModule('timeline') } : null,
    hasItem: id => Boolean(id) && feed.items.some(entry => entry.id === id)
  }

  // Weg A1: the page holds the push subscription and asks /events/ping once.
  usePluginEventsSession()
  const jobsQuery = useFilmSuiteJobs(ownerScope, { visible: !startOpen })
  // A fresh opening owns its Image status, not the cached list from an earlier opening of the same project.
  const imageUnreadable = jobsQuery.data?.contextEpoch === context?.contextEpoch ? jobsQuery.data?.imageUnreadable : undefined
  // Jobs of every kind: the ledger's (Image, Video) plus the ones this window runs that the
  // ledger does not hold (the Cut's export, the Audio analysis).
  const frameJobs = useValue($frameJobs) || {}
  const listedJobs = jobsQuery.data ? markResent(jobsQuery.data.jobs) : []
  // w12-o-frame M-205: a refused take is one row (the ledger's refused_… row merged into the take's).
  // Lane w20-dlv (GEM-056): Deliver jobs are listed by the backend (every process's render queue); this window's own
  // Deliver chip for the same job keeps its Stop, so the listed row gives way to it.
  const ownExport = new Set(Object.values(frameJobs).filter(j => j && j.module === 'export').map(j => j.jobId))
  // Lane w24-rest (Jobs parity): /jobs/list now lists the Audio runs too (module music, for Hermes); this window shows its
  // own Audio runs from $frameJobs (with their progress), so the listed music rows never add a second row here.
  // Lane w26-player (GEM-056): a listed Audio run this window does not report itself (the Song map of an earlier session,
  // Hermes' run) is a row too; one this window reports (same kind, started within a minute) stays its own row.
  const ownMusic = Object.values(frameJobs).filter(j => j && j.module === 'music')
  const listedMusicOwn = j => ownMusic.some(o => o.label === j.label && Math.abs((Number(o.startedAt) || 0) - (Number(j.startedAt) || 0)) < 60_000)
  const jobs = [...mergeRefusedTakes(listedJobs).filter(j => !(j.module === 'export' && ownExport.has(j.jobId)) && !(j.module === 'music' && listedMusicOwn(j))), ...Object.values(frameJobs)]
  // Stop where the backend supports it: an Image run (E1), a Video take the workbench holds
  // whose model can stop (the same rule as its own Stop), an export.
  const heldShootJob = job => (Array.isArray(shootWorkState.jobs) ? shootWorkState.jobs : []).find(j => j && j.id === job.jobId) || null
  // Lane w46-a7 (VID-172): a take waiting in the backend's line (Hermes', another window's, an earlier session's) stops too.
  const waitingShootRow = job => job.module === 'shoot' && job.rawState === 'waiting' && typeof job.jobId === 'string' && job.jobId.startsWith('studio:')
  const canStop = useCallback(job => Boolean(job.audioStop) || job.module === 'image' || job.module === 'export' || (job.module === 'shoot' && (canCancelJob(heldShootJob(job)) || waitingShootRow(job))), [])
  const cancelJob = useCallback(async job => {
    try {
      if (job.audioStop) {
        const ref = voiceProjectRef(project)
        if (ref) await stopAudioTake(job.audioStop.family, ref, job.audioStop.take_id)
      } else if (job.module === 'image' && ownerScope) {
        await rest('/projects/image-producer/cancel', { method: 'POST', body: { schema: 'studio.image-producer-operation/1', kind: 'image_producer_cancel', owner_scope: ownerScope, image_producer_job_id: job.jobId }, timeoutMs: 30_000 })
      } else if (job.module === 'export' && typeof job.cancel === 'function') {
        await job.cancel()
      } else if (job.module === 'export') {  // lane w20-dlv: a listed Deliver job (another window or Hermes started it)
        await rest('/projects/timeline/export/cancel', { method: 'POST', body: { job_id: job.jobId }, timeoutMs: 30_000 })
      } else if (job.module === 'shoot') {
        const held = heldShootJob(job)
        const body = held ? cancelRequestBody(held) : waitingShootRow(job) ? { id: job.jobId, expected_project_id: project ? project.project_id ?? null : null } : null
        if (body) await rest('/cancel', { method: 'POST', body, timeoutMs: 30_000 })
      }
    } catch { /* the next jobs read shows the row as it is */ }
    void jobsQuery.refetch()
  }, [ownerScope, project, jobsQuery.refetch])
  const switchBlocked = useProjectSwitchBlocked()
  // The bar's project and Start: the start screen takes the page; the work stays as it was
  // underneath. Only a dirty Music timing draft asks first, and that question lives in
  // Music, so show Music then (the existing dirty guard, unchanged).
  const changeProject = useCallback(() => {
    void requestShootContextChangeWhenSaved('open-project').then(r => { if (r === 'pending') { setScreen('module'); setModule('music') } })
  }, [setModule])
  const narrow = !wide
  const feed = useMediaFeed(ownerScope)
  const inMedia = screen === 'media'
  const [jobsOpen, setJobsOpen] = useState(false)
  // G1: the Media column left of the page on Image, Video, Cut and Audio (not Start, Script,
  // Deliver; Music shares the Video slot, so Audio has it too). Enlarge (G, board E3-A) lays the
  // library over the page: the column and the library are ONE state (bin, types, query, sort,
  // rating, selection), so the library opens as the column was; Esc comes back to the same place.
  const columnPage = startOpen || page === 'deliver' ? '' : module
  // The selection is already shared, so the library opens on it without a focus request.
  const enlargeMedia = useCallback(() => openMedia(null), [openMedia])
  const column = useMediaColumn({ ownerScope, feed, page: columnPage, project, jobs, narrow: !dock, onOpenInImage: openInImage, onOpenLarge: openLarge, onEnlarge: enlargeMedia, onOpenMedia: id => openMedia(id), onOpenShoot: openInShoot })
  const columnRef = useRef(column)
  columnRef.current = column
  // "Assign to shot…" (board E21): the column's item menu opens the script's shot picker. Hermes makes the
  // same assignment with continuo_script_read + continuo_media_marks_write (media-shot-picker.js).
  const projectScript = useProjectScript(project)
  const [assignItem, setAssignItem] = useState(null)
  // G (no modifier, not while typing) = Enlarge; Esc on the Media screen = back to the page.
  useEffect(() => {
    const onKey = event => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return
      const t = event.target
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return
      const root = rootRef.current
      if (!root || (t && t !== document.body && !root.contains(t))) return
      if (document.querySelector('[role="dialog"][aria-modal="true"]')) return
      const c = columnRef.current
      if ((event.key === 'g' || event.key === 'G') && !event.shiftKey && c.available) { event.preventDefault(); c.enlarge(); return }
      if (event.key === 'Escape' && screen === 'media' && !lightbox) { event.preventDefault(); setScreen('module'); setCutPick(null) }
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [screen, lightbox])
  // The start screen is on top: close what floats over the page (and listens
  // for Esc) so nothing hidden reacts to the start screen's keys.
  useEffect(() => { if (startOpen) { setJobsOpen(false); setLightbox(null) } }, [startOpen])

  // ONE handler for a page, whether the bar, the keyboard or the agent asks. Leaving Start
  // or Media lands on the page. Deliver is the Cut's Deliver sheet (only with clips).
  const openPage = useCallback(id => {
    if (startOpen) closeProjectChooser()
    setScreen('module')
    if (id === 'deliver') {
      setModule('timeline')
      requestDeliver(true, deliverStores.request)
      return
    }
    if (id === 'timeline' && deliverStores.state.get().open) requestDeliver(false, deliverStores.request)
    setModule(id)
  }, [startOpen, setModule])

  // The Script page reads through this query; the agent's view of the page uses the same.
  const scriptQuery = useScript(project, !startOpen && !inMedia && module === 'script')
  // The editor's caret scene/element, focus and typewriter re-render the bridge snapshot.
  useScriptLive()
  const cutInsp = useValue($cutInspector)
  const cutBridge = { inspector_visible: cutInsp.visible, inspector_docked: cutInsp.docked, ...(cutInsp.counts || {}) }
  // w35-ui GEM-222: the Video stage's take facts the stage no longer prints (barely moves, measured motion).
  const stageTake = useValue($shootStageTake)
  // Agent parity (P12): the page state, and open_page through the SAME handler as a click.
  useSuiteBridge({
    page: startOpen ? 'start' : page, screen: startOpen ? 'start' : inMedia ? 'media' : 'page',
    project: project ? { project_id: project.project_id, name: String(project.name || '').slice(0, 200) } : null,
    surface_visible: true,
    script: scriptBridgeState(project, scriptQuery),
    media: column.available ? column.bridge : null,
    start: startOpen ? startBridgeState(chooser) : null,
    // lane w17-pcut (CUT-121/124): the Cut page's view state and counts while Cut is open.
    cut: !startOpen && !inMedia && page === 'timeline' ? cutBridge : null,
    video: !startOpen && !inMedia && page === 'shoot' ? { take: stageTake || null } : null
  }, async action => {
    // Start's tiles (FRM-028): the same open/Loose work as on the very first start screen.
    if (action && (action.action === 'open_project' || action.action === 'no_project')) {
      if (startOpen) return runStartAction(action, $projectChooser.get(), decision)
      return switchProjectFromPage(action, decision, () => { setScreen('module'); setModule('music') })
    }
    // lane w17-pcut (CUT-121): the Cut inspector through the same setter as its ✕, Ctrl+[ and bar button.
    if (action && action.action === 'cut_inspector') {
      if (startOpen || inMedia || page !== 'timeline') return { ok: false, reason_code: 'cut_unavailable', message: 'Not on the Cut page.', applied: null }
      const on = Boolean(action.payload && action.payload.visible === true)
      if (on && !$cutInspector.get().wide) return { ok: false, reason_code: 'cut_too_narrow', message: 'Window too narrow.', applied: null }
      $cutInspectorRequest.set({ visible: on })
      return { ok: true, reason_code: null, message: null, applied: { visible: on } }
    }
    // delete_take (Hermes): the same Delete confirmation as the right click on the take; the artist decides, the answer
    // goes back once decided (shoot/takes/take-delete.js).
    if (action && action.action === 'delete_take') return { later: requestTakeDelete(ownerScope, action.payload && action.payload.take_id, 'hermes') }
    // script_*: the Script page's commands (the same runs as its palette rows).
    if (action && typeof action.action === 'string' && action.action.startsWith('script_')) return runScriptAction(action.action, action.payload)
    // The Media column's actions (G1 agent parity): the same handlers as its clicks.
    const kind = action && action.action
    if (kind === 'media_filter' || kind === 'media_select' || kind === 'media_toggle') {
      const c = columnRef.current
      const p = (action && action.payload) || {}
      if (!c.available) return { ok: false, reason_code: 'media_unavailable', message: `The Media column is not on ${FRAME_PAGE_LABEL[page] || 'this page'}; it is on Script, Image, Video, Cut and Audio.`, applied: null }
      if (kind === 'media_toggle') { c.setVisible(p.visible === true); return { ok: true, reason_code: null, message: null, applied: { visible: p.visible === true } } }
      if (kind === 'media_select') {
        // Lane p11-med item 2 (MED-053): Hermes names an item by its public id (a folder file by its ref folder:…),
        // the column runs the click on the item that id names.
        const id = c.idOf(p.id)
        if (!id || !c.ids.includes(id)) return { ok: false, reason_code: 'media_not_shown', message: 'That item is not in the Media column with this bin and filter.', applied: null }
        // In the library a pick selects (and on Cut sends the Cut source), exactly like its click.
        const out = inMedia ? c.pick(id) : c.select(id)
        return { ok: true, reason_code: null, message: null, applied: { selected: p.id, opened: out.opened || null } }
      }
      const patch = {}
      for (const key of ['bin', 'types', 'query', 'sort']) if (p[key] !== undefined) patch[key] = p[key]
      if ((patch.bin === 'cut' || patch.bin === 'uncut') && !c.hasCut) return { ok: false, reason_code: 'media_no_cut', message: 'The cut bins need a project.', applied: null }
      if (Array.isArray(patch.types) && !patch.types.length) return { ok: false, reason_code: 'media_no_type', message: 'At least one type stays shown.', applied: null }
      c.setFilter(patch)
      return { ok: true, reason_code: null, message: null, applied: patch }
    }
    const want = action && action.payload ? action.payload.page : ''
    if (want === 'start') {
      if (!startOpen) changeProject()
      return { ok: true, reason_code: null, message: null, applied: { page: 'start' } }
    }
    // p0-fix item 1: Deliver always opens (also on an empty cut), exactly like the bar; no redirect to Cut.
    openPage(want)
    return { ok: true, reason_code: null, message: null, applied: { page: want, label: FRAME_PAGE_LABEL[want] || want } }
  }, windowId)
  // Lane w6-link: page code asks for a page through $pageRequest (page-request.js), never by clicking the bar.
  const pageRequest = useValue($pageRequest)
  useEffect(() => {
    if (!pageRequest) return
    $pageRequest.set(null)
    if (pageRequest.page === 'media') openMedia((pageRequest.payload && pageRequest.payload.id) || null)
    else if (FRAME_PAGE_LABEL[pageRequest.page]) openPage(pageRequest.page)
  }, [pageRequest])
  const onDropFiles = useCallback(event => openDroppedFile(dropPayload(event), ownerScope, wakeShoot, () => openPage('image')), [ownerScope, openPage])
  // The drop that chose Loose work on the very first start: open it now that the page is here.
  const [startDropNote, setStartDropNote] = useState('')
  useEffect(() => {
    const pending = $startDrop.get()
    if (!pending) return
    $startDrop.set(null)
    void openDroppedFile(pending, ownerScope, wakeShoot, () => openPage('image')).then(note => setStartDropNote(note || ''))
  }, [])

  return jsx(DeliverScope, { stores: deliverStores, children: jsxs('div', {
    ref: rootRef,
    className: cn('fsp', wide ? 'is-wide' : 'is-narrow', !dock && 'is-drawer-col'),
    'data-testid': 'film-suite-page',
    ...FILM_SUITE_OWNS_KEYS,
    'data-module': module,
    'data-page': startOpen ? 'start' : page,
    'data-screen': startOpen ? 'start' : screen,
    children: [
      jsx('style', { children: FILM_SUITE_PAGE_CSS + FRAME_BAR_CSS }, 'css'),
      jsx(TakeDeleteHost, {}, 'take-delete-host'), // Hermes' delete_take: the same Delete confirmation, on any page
      startOpen ? jsx('div', { className: 'fsp-startwrap', children: jsx(ProjectStartScreen, { onDropFiles }) }, 'project-start') : null,
      jsxs('div', { className: 'fsp-work', hidden: startOpen, 'data-testid': 'film-suite-work', children: [
        jsxs('div', { className: 'fsp-row', 'data-testid': 'film-suite-row', children: [
        column.available && !inMedia && (!dock ? column.visible : true)
          ? jsx('div', { className: 'fsp-colwrap', hidden: !column.visible, children: jsx(MediaColumn, { col: column, ownerScope, jobs, wake: wakeShoot, script: projectScript, assign: assignItem, onAssign: setAssignItem, onCloseAssign: () => setAssignItem(null) }) }, 'column')
          : null,
        column.available && !inMedia && !dock && column.visible ? jsx('button', { type: 'button', className: 'fsp-scrim', tabIndex: -1, 'aria-label': 'Close Media', 'data-testid': 'media-col-scrim', onClick: () => column.setVisible(false) }, 'scrim') : null,
        jsxs('div', {
          className: 'fsp-module',
          'data-testid': 'film-suite-module',
          children: [
            mounted.script
              ? jsx('div', { className: 'fsp-slot', hidden: module !== 'script', 'data-slot': 'script', children: jsx(ScriptPage, { project, query: scriptQuery, onOpenProject: changeProject, visible: !startOpen && !inMedia && module === 'script' }) })
              : null,
            mounted.image
              ? jsx('div', { className: 'fsp-slot', hidden: module !== 'image', 'data-slot': 'image', children: jsx(FilmSuiteImageModule, { visible: !startOpen && !inMedia && module === 'image', jobsImageUnreadable: imageUnreadable, onOpenLarge: openLarge, onUseInShoot: openingFrame, onOpenMedia: () => openMedia(null), onOpenJobs: () => setJobsOpen(true), onWakeShoot: wakeShoot }) })
              : null,
            mounted.shoot
              ? jsx('div', { className: 'fsp-slot', hidden: !shootSideOf(module), 'data-slot': 'shoot', children: jsx(ShootPane, { tabRequest: shootTab, suite: shootSuite }) })
              : null,
            mounted.timeline
              ? jsx('div', { className: 'fsp-slot', hidden: module !== 'timeline', 'data-slot': 'timeline', children: jsx(FilmSuiteTimelineModule, { visible: !startOpen && !inMedia && module === 'timeline', project, ownerScope, onOpenMedia: (id, opts) => openMedia(id || null, opts), onOpenProject: changeProject }, project ? project.project_id : 'none') })
              : null,
          ]
        }, 'module'),
        // The library (board E3-A) over the column and the page; the page stays mounted underneath.
        inMedia
              ? jsx('div', { className: 'fsp-slot fsp-library', 'data-slot': 'media', children: jsx(FilmSuiteMedia, {
                  col: column, onOpenInImage: openInImage,
                  ownerScope, feed, jobs, focus: mediaFocus, narrow, backLabel: `Back to ${FRAME_PAGE_LABEL[page] || 'the page'}`,
                  scopeText: project ? `Everything ${project.name} has made` : 'Loose work',
                  // In pick mode Back is the one exit: back to the Timeline, nothing added.
                  onBack: () => { setScreen('module'); setCutPick(null) }, onUseSettings: useSettingsInImage, onOpenShoot: openInShoot,
                  onOpenLarge: openLarge, onUseShootSettings: useShootSettings, onJobsChanged: () => void jobsQuery.refetch(), openingFrame,
                  onOpenFile: openFileLarge, onFile: useFile, onWakeShoot: wakeShoot,
                  cutPick: cutPick && module === 'timeline' ? { place: cutPick.place, onAdd: addToCut } : null,
                  // A sound file's "Add to cut as" works outside pick mode too (lane fs-msnd): the Timeline places it.
                  onAddToCut: project ? addToCut : null
                }) }, 'library')
              : null
        ] }, 'row'),
        startDropNote ? jsx('p', { className: 'fsp-note is-error', role: 'alert', 'data-testid': 'start-drop-note', children: startDropNote }, 'drop-note') : null,
        lightbox ? jsx(FilmSuiteLightbox, { key: lightbox.n, ownerScope, feed, request: lightbox, onClose: () => setLightbox(null), onUseSettings: useSettingsInImage, onOpenShoot: openInShoot, openingFrame, onFile: useFile, cutPick: cutPick && inMedia && module === 'timeline' ? { place: cutPick.place, onAdd: addToCut } : null }) : null
      ] }, 'work'),
      // R2: the same bar on Start and on every page (full page, own tab, split tile).
      jsx(FrameBar, {
        project, page: inMedia ? '' : page, startOpen, onPage: openPage,
        onStart: () => (startOpen ? closeProjectChooser() : changeProject()), onProject: changeProject, switchBlocked,
        jobs, jobsQuery, jobsOpen, onJobs: setJobsOpen, onCancelJob: cancelJob, canStop,
        media: startOpen ? null : { on: inMedia, onToggle: () => (inMedia ? setScreen('module') : openMedia(null)) },
        // w39-p2-chrome: the bar's ONE Media column toggle (shown or hidden, docked or the drawer), so it never moves.
        column: !startOpen && !inMedia && column.available ? { on: column.visible, onToggle: () => column.setVisible(!column.visible), drawer: !dock } : null
      }, 'bar')
    ]
  }) })
}

export { FilmSuitePage, ShootPane };
