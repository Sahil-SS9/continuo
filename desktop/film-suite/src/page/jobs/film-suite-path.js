// Migrated declarations: original text and comments preserved.
import { elapsedClock, shootTakeOf } from "../../shared/api/jobs/normalize-status.js";
import { usePluginEvent, usePollInterval } from "../../shared/api/plugin-events.js";
import { rest } from "../../shared/api/runtime.js";
import { $shootContext, $shootTakeLabels } from "../../shared/api/state.js";
import { ID } from "../../shared/util/constants.js";
import { useEffect, useState } from "../../shared/util/react.js";
import { shootWorkState } from "../../shoot/workbench.js";
import { cn, relativeTime, useQuery, useValue } from "@hermes/plugin-sdk";
import { jsx, jsxs } from "react/jsx-runtime";
import { Spinner } from "../../shared/ui/components/workstation.js";
import { WILL_BE_CANCELLED, failureLine, failureRemedy, jobState, lineTotalOf, waitingLine } from "../../shared/jobs/job-state.js";


// ---------------------------------------------------------------------------
// Film Suite page (Step 1 of the page migration). One route that hosts the
// existing Image and Shoot/Music surfaces under a shared header, a Jobs panel
// covering every module, and a filmstrip of recent results. The old side
// panes stay registered and unchanged; Shoot is guarded by $shootOwner so the
// page and the pane never run two Shoot workspaces at once.
// ---------------------------------------------------------------------------

const FILM_SUITE_PATH = '/film-suite'
const FILM_SUITE_MODULE_KEY = 'filmSuite.page.module'
const FILM_SUITE_WIDE_PX = 980
const FILM_SUITE_JOBS_POLL_MS = 4_000
// Weg A1 event mode: jobs.changed re-reads at once; this is the safety net.
const FILM_SUITE_JOBS_SAFETY_MS = 30_000
const FILM_SUITE_STRIP_LIMIT = 24
// R2: the pictures of one take (render spec v2, batch > 1) sit together in
// the filmstrip. A take is identified by its shared settings and its first
// seed (seed - batch_index); neighbours of the same take form one group.
function filmstripTakeGroups(items) {
  const keyOf = item => {
    const s = item && item.kind === 'image' ? item.spec : null
    if (!s || !(s.batch_size > 1) || !Number.isInteger(s.batch_index) || !Number.isInteger(s.seed)) return ''
    const { seed, batch_index, ...rest } = s
    return JSON.stringify([item.prompt, seed - batch_index, rest])
  }
  const keys = items.map(keyOf)
  const out = items.map(() => null)
  let n = 0
  for (let i = 0; i < items.length;) {
    let j = i
    while (keys[i] && j + 1 < items.length && keys[j + 1] === keys[i]) j += 1
    if (keys[i] && j > i) {
      n += 1
      for (let k = i; k <= j; k++) out[k] = { key: 'take-' + n, first: k === i, last: k === j, label: `Take · picture ${(items[k].spec.batch_index || 0) + 1} of ${items[k].spec.batch_size}` }
    }
    i = j + 1
  }
  return out
}
const FILM_SUITE_THUMB_PX = 320
const FILM_SUITE_MEDIA_POLL_MS = 20_000
const JOB_MODULE_LABEL = { image: 'Image', shoot: 'Video', music: 'Music', timeline: 'Timeline' }
// Renderer-side first sighting of an active job whose ledger records no time
// (the image ledger has none). Elapsed is shown from here and says so.
const filmSuiteFirstSeen = new Map()

// Epoch seconds from the backend -> epoch ms, or null. relativeTime() throws a
// RangeError on anything non-finite, so nothing else may reach it.
const epochMs = seconds => (typeof seconds === 'number' && Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : null)

function normalizeListedJob(raw) {
  if (!raw || typeof raw !== 'object' || typeof raw.job_id !== 'string') return null
  // w24-rest (maintainer review): a submit the backend refused before sending (raw_state refused) is its own quiet state,
  // never a failed run and never in the failed count.
  const state = raw.raw_state === 'refused' ? 'refused' : ['queued', 'running', 'done', 'failed', 'cancelled'].includes(raw.state) ? raw.state : 'queued'
  return {
    module: raw.module === 'shoot' || raw.module === 'music' || raw.module === 'export' ? raw.module : 'image',
    targetId: typeof raw.target_id === 'string' ? raw.target_id : null,
    jobId: raw.job_id,
    state,
    audioStop: ['voice', 'music'].includes(raw.audio_stop?.family) && typeof raw.audio_stop.take_id === 'string' ? raw.audio_stop : null,
    rawState: typeof raw.raw_state === 'string' ? raw.raw_state : state,
    // Lane w46-a7 (VID-172): a take waiting in the backend's video line carries its place (1 = starts next).
    position: raw.raw_state === 'waiting' && Number.isInteger(raw.position) && raw.position > 0 ? raw.position : null,
    // VID-210: the length of the engine's line, counted over the same takes as the place (never the scope's own count).
    lineTotal: raw.raw_state === 'waiting' ? lineTotalOf(raw.position, raw.line_total) : null,
    // VID-211: a take whose cancel is kept but not settled yet will be cancelled; it is neither waiting nor running.
    cancelPending: raw.cancel_pending === true && (state === 'queued' || state === 'running'),
    label: typeof raw.label === 'string' && raw.label.trim() ? raw.label.trim() : 'Untitled',
    // lane p6-name (GEM-068): the file name the result gets, known at submit (project rule or the typed name).
    resultName: typeof raw.result_name === 'string' && raw.result_name.trim() ? raw.result_name.trim() : null,
    // lane w14-shell (GEM-063): "<runs on> · <workflow>" from the backend's catalogs (job_names_1.py), never a model title here.
    workflowLabel: typeof raw.workflow_label === 'string' && raw.workflow_label.trim() ? raw.workflow_label.trim() : null,
    // Lane w25-imgfix item 1 (IMG-212): the model in the artist's words ("Krea 2 Turbo") and the run's size (Generate xN).
    modelLabel: typeof raw.model_label === 'string' && raw.model_label.trim() ? raw.model_label.trim() : null,
    runSize: raw.run && Number.isInteger(raw.run.size) && raw.run.size > 1 ? raw.run.size : 1,
    // Lane w25-imgfix item 2 (IMG-212): a failed job that settled before this backend process started (it died with the
    // previous one) is "Interrupted": in its place by time, never counted or toned as a failure; Dismiss / Clear failed
    // still clear it (persisted by /jobs/dismiss).
    interrupted: state === 'failed' && raw.interrupted === true,
    createdAt: epochMs(raw.created_at),
    startedAt: epochMs(raw.started_at),
    finishedAt: epochMs(raw.finished_at),
    error: typeof raw.error === 'string' && raw.error ? raw.error : null,
    publicationDelayed: raw.module === 'image' && raw.collect_error === 'TimeoutError' && raw.collect_code === 'publication-overdue',
    fetchDelayed: raw.module === 'image' && raw.collect_error === 'TimeoutError' && raw.collect_code === 'collect-deadline',
    // Who sent it (the submit path's note; lane w5-backend): rows without it are the artist's.
    // w12-o-frame M-205: a submit the backend refused (job_causes_1 _job_refusals_for_scope, raw_state refused) carries
    // the backend's reason_text as its error: shown as the reason, never re-guessed ("It did not finish.").
    // Lane w20-dlv: a Deliver job's error is the export's own finite message (export_jobs: "App closed while rendering",
    // "Segment c5 failed."), so it is the reason too, never re-guessed.
    reason: raw.audio_stop && state === 'cancelled' && typeof raw.reason_text === 'string' ? raw.reason_text
      : (raw.raw_state === 'refused' || raw.module === 'export') && typeof raw.error === 'string' && raw.error ? raw.error : null,
    by: raw.by === 'hermes' ? 'hermes' : 'artist',
    // lane p12-shl (GEM-053): the failure's finite code (backend REASON_CODES / REFUSAL_REASON_CODES), or null.
    reasonCode: typeof raw.reason_code === 'string' && /^[a-z_]{2,40}$/.test(raw.reason_code) ? raw.reason_code : null,
    // A local take whose measured motion is below the backend's line.
    frozen: raw.frozen === true,
    // Lane w20-dlv (GEM-056): a Deliver render job (module export) carries its queue number and progress.
    ...(raw.module === 'export' ? { number: Number.isInteger(raw.number) ? raw.number : null, progress: typeof raw.progress === 'number' ? raw.progress : null, label: exportJobLabel(raw) } : {})
  }
}

// Lane w20-dlv: the Deliver row's name in the Jobs list, as the window's own Deliver chip names it (frame-jobs.js).
const EXPORT_KIND_TEXT = { film: 'Film', fcpxml: 'FCPXML', fcp7: 'FCP7', edl: 'EDL', otio: 'OTIO' }
const exportJobLabel = raw => `Export ${EXPORT_KIND_TEXT[raw.kind] || ''}`.trim()

// Lane w34-fix item 4 (VID-037): a request refused before sending needs the artist's action like a failure, so it sorts
// with it at the top (in a 64-row popover it was the last row). Resolve / Media Encoder put what needs attention first.
const JOB_STATE_ORDER = { refused: 0, failed: 0, running: 1, queued: 2, done: 3, cancelled: 4 }
// w25-imgfix item 2: an interrupted job sits with the finished ones (in the list's time order), never pinned on top.
const jobSortRank = job => (job && job.interrupted ? JOB_STATE_ORDER.done : JOB_STATE_ORDER[job && job.state]) ?? 9
function sortJobs(jobs) {
  return [...jobs].sort((a, b) => jobSortRank(a) - jobSortRank(b))
}

// A failed Shoot take that was sent again (Retry) is superseded by the job the
// retry created: the retried entry carries `retryOf` (the failed job's id). Real
// data only: nothing is inferred, and a retry still waiting in the queue says so.
function shootResentMap() {
  const map = new Map()
  const note = (entry, newId) => { if (entry && typeof entry.retryOf === 'string' && entry.retryOf) map.set(entry.retryOf, newId) }
  ;(Array.isArray(shootWorkState.pending) ? shootWorkState.pending : []).forEach(entry => note(entry, null))
  note(shootWorkState.outgoing, null)
  ;(Array.isArray(shootWorkState.jobs) ? shootWorkState.jobs : []).forEach(job => { if (job) note(job.entry, job.id) })
  return map
}
function markResent(jobs) {
  const map = shootResentMap()
  if (!map.size) return jobs
  return jobs.map(job => (job && job.state === 'failed' && job.module === 'shoot' && map.has(job.jobId) ? { ...job, resentBy: map.get(job.jobId) || 'pending' } : job))
}

// One list per owner scope, shared by every reader: Video and its History only read this cache, so a key that names
// more than the scope leaves them without Hermes' takes. The answer carries the opening it was asked in instead.
const filmSuiteJobsQuery = ownerScope => ({
    queryKey: [ID, 'film-suite', 'jobs', ownerScope],
    queryFn: async () => {
      const contextEpoch = $shootContext.get()?.contextEpoch
      const payload = await rest('/jobs/list', {
        method: 'POST',
        body: { schema: 'studio.jobs-list/1', owner_scope: ownerScope },
        timeoutMs: 15_000
      })
      if (!payload || payload.error || !Array.isArray(payload.jobs)) {
        throw new Error((payload && payload.error && payload.error.message) || 'The jobs list is unavailable.')
      }
      return {
        jobs: payload.jobs.map(normalizeListedJob).filter(Boolean),
        contextEpoch,
        imageUnreadable: payload.image_unreadable ?? (payload.sources?.image === 'ok' ? null : undefined),
        sources: payload.sources && typeof payload.sources === 'object' ? payload.sources : {}
      }
    }
})

function useFilmSuiteJobs(ownerScope, { visible = true, busy = false } = {}) {
  const every = usePollInterval(FILM_SUITE_JOBS_POLL_MS, FILM_SUITE_JOBS_SAFETY_MS, { visible, busy })
  const query = useQuery({ ...filmSuiteJobsQuery(ownerScope), refetchInterval: every == null ? false : every, enabled: Boolean(rest) })
  const refetch = query.refetch
  usePluginEvent('jobs.changed', payload => {
    if (payload.owner_scope && payload.owner_scope !== ownerScope) return
    void refetch()
  })
  return query
}

function useNow(active, everyMs = 1_000) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return undefined
    const timer = setInterval(() => setNow(Date.now()), everyMs)
    return () => clearInterval(timer)
  }, [active, everyMs])
  return now
}

// The words a job row, tile or large view prints for one job: a Shoot job
// the workbench numbered is "Take N" (the same words as the stage).
function jobDisplayLabel(job, takeLabels) {
  const take = job && job.module === 'shoot' ? shootTakeOf(takeLabels, job.jobId) : ''
  return take || (job ? job.label : '')
}
// Lane w25-imgfix item 1 (IMG-212, maintainer window): an Image run
// is named the way the artist asked for it, "Krea 2 Turbo · ×4 · <prompt start>" (Lightroom's activity bar names the
// task, Resolve's render queue the preset; the output file is a detail). A row whose model is unknown keeps its name.
const RUN_PROMPT_MAX = 48
function promptStart(text) {
  const value = String(text || '').split(/\s+/).filter(Boolean).join(' ')
  if (value.length <= RUN_PROMPT_MAX) return value
  const cut = value.slice(0, RUN_PROMPT_MAX)
  const at = cut.lastIndexOf(' ')
  return (at > 16 ? cut.slice(0, at) : cut).replace(/[\s,.;:·-]+$/, '') + '…'
}
// w39-p2-detail2 (decided, rule 3): a picture brought in reads "Import · shot 01": its name without extension, separators as
// spaces (the file name stays the tooltip); an import is no model run, so it has no model-id row in Details.
const IMPORT_TARGET_ID = 'filmsuite-import-v1'
const isImportJob = job => Boolean(job) && (job.targetId === IMPORT_TARGET_ID || (job.module === 'image' && job.modelLabel === 'Import'))
const importName = label => String(label || '').split(/[\\/]/).pop().replace(/\.[A-Za-z0-9]{1,5}$/, '').replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim()
function jobRunName(job) {
  if (isImportJob(job)) return `Import · ${importName(job.label) || 'picture'}`
  if (!job || job.module !== 'image' || !job.modelLabel) return null
  return [job.modelLabel, job.runSize > 1 ? `×${job.runSize}` : '', promptStart(job.label)].filter(Boolean).join(' · ')
}
// First line of a failure in plain words; the raw message sits behind Details.
function plainFailure(message) {
  const raw = String(message || '')
  if (/out of (video )?memory|\bOOM\b|out of VRAM|CUDA out of memory/i.test(raw)) return 'Ran out of video memory.'
  if (/checkpoint|model.*missing|missing.*model|not found/i.test(raw)) return 'A model file is missing.'
  if (/timed? ?out|timeout/i.test(raw)) return 'It took too long and was stopped.'
  if (/refused|unreachable|connect/i.test(raw)) return 'The model could not be reached.'
  // Lane w11-shell M-35: a refusal that names its cause after the generic prefix shows that cause
  // ("Generation request is invalid: The output folder is not an approved media folder").
  const named = raw.match(/^\s*(?:Generation (?:submission failed|request is invalid|request was refused)\s*:\s*)+(.+)$/i)
  if (named) {
    const cause = named[1].split(/(?<=[.!?])\s+/)[0].trim().replace(/[.!?]?$/, '.')
    if (cause.length > 1 && cause.length <= 160 && !/[\\/]{2}|[A-Za-z]:[\\/]/.test(cause)) return cause.charAt(0).toUpperCase() + cause.slice(1)
  }
  return 'It did not finish.'
}

// Lane w11-fixb item 3: the backend's own reason (reason_text) as one sentence with its full stop.
function reasonSentence(reason) {
  const text = String(reason || '').trim().replace(/[.!?]?$/, '.')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

// Lane w11-shell M-35: a take Shoot sent and the backend refused never reaches the jobs ledger
// (POST /jobs/list knows only accepted jobs), so the Jobs popover lists the workbench's own refused
// takes too, with the backend's words as their error.
function shootLocalFailures(listed = []) {
  const seen = new Set(listed.map(job => job && job.jobId))
  const jobs = Array.isArray(shootWorkState.jobs) ? shootWorkState.jobs : []
  return jobs
    .filter(job => job && typeof job.id === 'string' && job.id.startsWith('local-') && !seen.has(job.id) && job.status === 'Error')
    .map(job => ({
      // w24-rest: a take the backend refused before sending (job.refused) is refused, not failed.
      module: 'shoot', targetId: (job.entry && job.entry.targetId) || null, jobId: job.id, state: job.refused ? 'refused' : 'failed', rawState: job.refused ? 'refused' : job.outcome || 'failed',
      label: (typeof job.name === 'string' && job.name.trim()) || (typeof job.prompt === 'string' && job.prompt.trim().slice(0, 60)) || 'Untitled',
      createdAt: Number(job.startedAt) || null, startedAt: null, finishedAt: Number(job.startedAt) || null,
      // Lane w11-fixb item 3: the backend's reason alone (reason_text, kept as the take's tidied message), never the
      // raw line with its "Generation request is invalid:" prefix.
      error: String(job.reasonText || job.tidiedMessage || job.rawMessage || job.message || '') || null,
      reason: String(job.reasonText || job.tidiedMessage || '') || null, by: 'artist', frozen: false
    }))
}
// w12-o-frame M-205: the backend lists a refused Shoot submit as its own failed job (refused_<hex>: label = the prompt
// as _job_label writes it, target, time) while the workbench holds the same take as its failed card (local-…): one take,
// one row. Each local refused take absorbs the ledger row that names the same prompt and target within two minutes;
// the take keeps its row (name, Stop/Retry links) with the ledger's reason. A refusal no take here holds (another
// window, a reload) stays as the ledger's row.
const REFUSAL_MATCH_MS = 120_000
function jobLabelOf(text) {
  const value = String(text || '').split(/\s+/).filter(Boolean).join(' ')
  return value.length > 120 ? value.slice(0, 119).trimEnd() + '…' : value
}
function mergeRefusedTakes(listed = []) {
  const local = shootLocalFailures(listed)
  const held = Array.isArray(shootWorkState.jobs) ? shootWorkState.jobs : []
  const used = new Set()
  const merged = local.map(row => {
    const take = held.find(job => job && job.id === row.jobId) || {}
    const label = jobLabelOf(take.prompt)
    const at = Number(take.startedAt) || 0
    const hit = listed.find(job => job && !used.has(job.jobId) && job.module === 'shoot' && job.rawState === 'refused' && /^refused_/.test(job.jobId)
      && label && job.label === label && (!job.targetId || !row.targetId || job.targetId === row.targetId)
      && (!at || !job.createdAt || Math.abs(job.createdAt - at) <= REFUSAL_MATCH_MS))
    if (!hit) return row
    used.add(hit.jobId)
    const reason = hit.reason || hit.error || row.reason
    return { ...row, reason, error: row.error || reason, refusedJobId: hit.jobId, reasonCode: hit.reasonCode || row.reasonCode || null }
  })
  return [...listed.filter(job => !used.has(job.jobId)), ...merged]
}
function FailureDetails({ message, testid }) {
  if (!message) return null
  return jsxs('details', { className: 'fsp-fail-details', 'data-diagnostic': 'true', 'data-testid': testid, children: [
    jsx('summary', { children: 'Details' }, 's'),
    jsx('span', { className: 'fsp-m-why select-text', 'data-testid': testid + '-raw', children: message }, 'r')
  ] })
}

// Lane w25-imgfix item 1: the result file of a named run sits behind Details (neutral text, selectable), never in the name.
// w35-ui-3 (critic run 3 #12): the workflow's id (yue2-song-v1, ...) is a detail: the row names the workflow in words
// (workflow_label), Details keeps the id for support and Hermes.
function JobFileDetails({ name, workflowId = null }) {
  return jsxs('details', { className: 'fsp-fail-details', 'data-testid': 'film-suite-job-file', children: [
    jsx('summary', { children: 'Details' }, 's'),
    name ? jsx('span', { className: 'fsp-job-file select-text', 'data-testid': 'film-suite-job-file-name', 'data-name': name, children: name }, 'n') : null,
    // the raw id is a diagnostic (Copy / support), never the row's words: data-diagnostic, the id alone.
    workflowId ? jsx('span', { className: 'fsp-job-file select-text', 'data-testid': 'film-suite-job-workflow-id', 'data-diagnostic': 'true', title: 'Model id', children: workflowId }, 'w') : null
  ] })
}

// moduleLabel: the kind names the row prints (the frame bar passes the approved page names);
// canStop(job): whether this row's backend can stop it (default: Image runs only, E1).
// lane p12-shl (GEM-053/054): line 2 of a failed row is its one remedy (shared/jobs/job-state.js), a frameless action.
function FailureRemedy({ job, onRemedy }) {
  const remedy = failureRemedy(job)
  if (!remedy || (remedy.kind !== 'copy' && !onRemedy)) return null
  return jsx('button', { type: 'button', className: 'fsp-job-remedy fsp-icon-btn', 'data-testid': 'film-suite-job-remedy', 'data-remedy': remedy.kind, 'data-job-id': job.jobId,
    title: remedy.title, onClick: () => (onRemedy ? onRemedy(remedy.kind, job) : copyJobError(job)), children: remedy.label })
}
function copyJobError(job) {
  const clip = typeof navigator !== 'undefined' && navigator.clipboard
  const text = String((job && (job.error || job.reason)) || '')
  if (text && clip && clip.writeText) void Promise.resolve(clip.writeText(text)).catch(() => {})
}

// Lane w24-rest (maintainer review, 59 s real, read "Done · in 1 sec."): a finished row says how long
// the job took (start to finish, the Resolve render queue's render time), never a relative date: a finish time a second
// ahead of this window's clock read "in 1 sec.". Without a start time, how long ago it finished (never in the future).
function jobDoneText(job, now, relative) {
  const start = job.startedAt || job.createdAt
  if (job.finishedAt && start && job.finishedAt >= start) return `Done · took ${elapsedClock(job.finishedAt - start)}`
  return job.finishedAt ? `Done · ${relative(Math.min(job.finishedAt, now), now)}` : 'Done'
}

const dropLead = (label, word) => (word && label.startsWith(word + ' ') && label.length > word.length + 1 ? label.slice(word.length + 1) : label)
function FilmSuiteJobRow({ job, now, onCancel, moduleLabel = JOB_MODULE_LABEL, canStop = null, onRemedy = null }) {
  const takeLabels = useValue($shootTakeLabels)
  const label = jobDisplayLabel(job, takeLabels)
  const runName = jobRunName(job)
  const namedId = !isImportJob(job) && job.targetId && job.workflowLabel && job.workflowLabel !== job.targetId ? job.targetId : null // w35-ui-3 #12: the id in Details
  const active = job.state === 'running' || job.state === 'queued'
  const uncollected = job.state === 'done' && job.module !== 'shoot' && (job.rawState === 'ready' || job.rawState === 'ingested') // w24-rest VID-030
  let since = job.startedAt || (job.state === 'running' ? null : job.createdAt)
  let measuredHere = false
  if (active && !since) {
    if (!filmSuiteFirstSeen.has(job.jobId)) filmSuiteFirstSeen.set(job.jobId, now)
    since = filmSuiteFirstSeen.get(job.jobId)
    measuredHere = true
  }
  const vocab = jobState(job)  // lane p12-shl (GEM-058): one word + glyph per state, shared with the Media tiles
  let status = vocab.word
  if (job.interrupted) status = 'Interrupted'
  else if (job.cancelPending) status = WILL_BE_CANCELLED
  else if (job.state === 'running') status = `${vocab.word} ${elapsedClock(now - since)}`
  else if (job.state === 'queued' && job.position) status = waitingLine(job.position, job.lineTotal)
  else if (job.state === 'queued') status = job.createdAt ? `${vocab.word} ${elapsedClock(now - job.createdAt)}` : vocab.word
  else if (job.resentBy) status = job.resentBy === 'pending' ? 'Failed · new take waiting in Video' : 'Failed · retried as a new take'
  else if (uncollected) status = 'Done · not loaded'
  else if (job.state === 'done') status = jobDoneText(job, now, relativeTime)
  else if (job.state === 'cancelled') status = job.audioStop && job.reason ? `Cancelled · ${job.reason}` : 'Cancelled'
  // w24-rest: a refusal names its reason after its own word.
  else if (job.state === 'refused') status = `${vocab.word} · ${failureLine(job.reasonCode, job) || (job.reason ? reasonSentence(job.reason) : job.error ? plainFailure(job.error) : 'Not sent.')}`
  // lane p12-shl (GEM-053): a named code names the reason (what happened), never "Error" or a guess.
  else if (job.state === 'failed' && failureLine(job.reasonCode, job)) status = `Failed · ${failureLine(job.reasonCode, job)}` // p13-vid: path_refused names the item
  // A refused take carries the backend's reason as its own field: shown as it is (one sentence), never re-guessed.
  else if (job.state === 'failed' && job.reason) status = `Failed · ${reasonSentence(job.reason)}`
  else if (job.state === 'failed') status = job.error ? `Failed · ${plainFailure(job.error)}` : 'Failed'
  return jsxs('li', {
    // w45-s15 item 4 (HER-011): "barely moves" is an internal mark: no text, no warn tone in the row; data-barely and
    // suite_state video.take.barely_moves keep the fact for Hermes.
    className: cn('fsp-job', uncollected && 'is-uncollected'),
    'data-state': job.resentBy ? 'resent' : job.interrupted ? 'interrupted' : job.state,
    'data-cancel-pending': job.cancelPending ? 'true' : undefined, // VID-211: the row reads "Will be cancelled"
    'data-reason': (job.state === 'failed' || job.state === 'refused') && job.reasonCode ? job.reasonCode : undefined, // w24-rest: a refusal names its code too
    'data-word': vocab.word,
    'data-vocab-glyph': vocab.glyph,
    'data-uncollected': uncollected ? 'true' : undefined,
    'data-barely': job.state === 'done' && job.frozen ? 'true' : undefined,
    'data-module': job.module,
    'data-testid': 'film-suite-job',
    'data-job-id': job.jobId,
    'data-take': label !== job.label ? label : undefined,
    'data-surface': 'jobs',
    title: measuredHere ? 'Elapsed since this page saw it · no start time recorded' : undefined,
    children: [
      jsx('span', {
        className: 'fsp-job-dot',
        'aria-hidden': 'true',
        'data-glyph': job.state === 'running' ? 'spinner' : job.state === 'queued' ? 'clock' : undefined,
        children: job.state === 'running' ? jsx(Spinner, { label: 'Running', size: 'sm' }) : job.state === 'queued' ? '◷' : null
      }),
      jsxs('div', {
        className: 'fsp-job-text',
        children: [
          runName ? jsx('div', { className: 'fsp-job-title', children: jsx('span', { className: 'fsp-job-label', 'data-testid': 'film-suite-job-run', title: job.label, children: runName }) }) : jsxs('div', {
            className: 'fsp-job-title',
            children: [
              jsx('span', { className: 'fsp-job-module', 'data-testid': 'film-suite-job-workflow', children: job.workflowLabel || moduleLabel[job.module] || job.module }),
              // lane p6-name (GEM-068): a row whose result already has its file name shows that name, cut in the middle
              // (the start shrinks, the take/date/extension end stays whole); the prompt is its tooltip.
              job.resultName
                ? jsxs('span', { className: 'fsp-job-label is-file', 'data-testid': 'film-suite-job-name', 'data-name': job.resultName, title: `${job.resultName} · ${label}`, children: [
                    jsx('span', { className: 'fsp-job-name-a', children: job.resultName.slice(0, Math.max(0, job.resultName.length - 24)) }, 'a'),
                    jsx('span', { className: 'fsp-job-name-b', children: job.resultName.slice(Math.max(0, job.resultName.length - 24)) }, 'b')] })
                // w35-ui item 13 (critic run 2 #15, "Export Export Film"): the workflow word leads the row once; a label
                // that starts with it (the chip's "Export Film") shows its rest after it.
                : jsx('span', { className: 'fsp-job-label', title: label !== job.label ? job.label : undefined, children: dropLead(label, job.workflowLabel || moduleLabel[job.module] || job.module) })
            ]
          }),
          jsx('div', { className: 'fsp-job-status', children: status }),
          job.publicationDelayed ? jsx('div', { className: 'fsp-job-status', children: 'Still saving into Media' }) : null,
          job.fetchDelayed ? jsx('div', { className: 'fsp-job-status', children: 'Image delayed · Automatic fetch on next check' }) : null,
          (job.state === 'failed' || job.state === 'refused') && !job.resentBy && !job.interrupted ? jsx(FailureRemedy, { job, onRemedy }) : null,
          (job.state === 'failed' || job.state === 'refused') && job.error ? jsx(FailureDetails, { message: job.error, testid: 'film-suite-job-details' }) : null,
          !((job.state === 'failed' || job.state === 'refused') && job.error) && ((runName && job.resultName) || namedId)
            ? jsx(JobFileDetails, { name: runName ? job.resultName : null, workflowId: namedId }) : null
        ]
      }),
      // E1: every waiting or running Image run can be stopped on its own. A take whose cancel is being settled has no
      // Stop: it was already taken.
      active && !job.cancelPending && onCancel && (canStop ? canStop(job) : job.module === 'image')
        ? jsx('button', { type: 'button', className: 'fsp-job-cancel', 'data-testid': 'film-suite-job-cancel', 'aria-label': `Stop ${label}`, title: job.state === 'queued' ? 'Remove from the queue' : 'Stop this run', onClick: () => onCancel(job), children: '✕' })
        : null
    ]
  })
}

export { copyJobError };
export { FILM_SUITE_JOBS_POLL_MS, FILM_SUITE_MEDIA_POLL_MS, FILM_SUITE_MODULE_KEY, FILM_SUITE_PATH, FILM_SUITE_STRIP_LIMIT, FILM_SUITE_THUMB_PX, FILM_SUITE_WIDE_PX, FailureDetails, FilmSuiteJobRow, JOB_MODULE_LABEL, JOB_STATE_ORDER, epochMs, filmSuiteFirstSeen, filmSuiteJobsQuery, filmstripTakeGroups, jobDisplayLabel, jobRunName, markResent, mergeRefusedTakes, normalizeListedJob, plainFailure, shootLocalFailures, shootResentMap, sortJobs, useFilmSuiteJobs, useNow };
