'use strict'
// Film Suite page-live section W20Song (run alone with --only W20Song): lane w20-song, song to cut. The fake backend and
// the boot are P12Audio's (copied, not shared: that section belongs to its lane). Original header of that setup: the Audio page works
// before and without an analysis. Reference: charter audio F4 and owner decisions 4 and 10 ("playback, IN-OUT, hand
// markers, stems, Use in Cut work without it"; a missing package is a fact at Analyse, never prose on the canvas);
// R3 AUD-059 class C "Waveform + transport independent of analysis". Each step fails on the base bundle (906ec041).
module.exports = PL => async () => {
  const page = PL.page
  const SH = '[data-slot="shoot"] '
  const MT_INSP = SH + '[aria-label="Timing inspector"]'
  const PROJECT = { project_id: 'prj_' + '9'.repeat(32), name: 'Harbour', revision: 1, approved_roots: ['C:/music'], shoot: { revision: 1, state: {} } }
  const FAKE = () => {
    const base = window.fakeRest
    const S = window.__p12a = { adds: [], applies: [], open: 0, tl: { revision: 3, state: { active: 'tl_1', slots: [], timelines: [{ id: 'tl_1', name: 'Cut 1', rate: { num: 24, den: 1 }, format: { width: 1280, height: 704, fit: 'fit' }, start_tc_frame: 86400, transitions: [], markers: [],
      tracks: [{ id: 'V1', kind: 'video', role: 'storyline', enabled: true, locked: false, items: [] }, { id: 'M1', kind: 'music', enabled: true, locked: false, music: null }] }] } } }
    window.fakeRest = async (url, opts = {}) => {
      const b = opts.body || {}
      ;(S.urls = S.urls || []).push(url)
      // The bench environment's fact (AUD-059 REV-52): the engine cannot load, /music/open answers 200 with the error.
      // The shared fsInoutRest answers /music/open from /music/analyze, so the fault is faked there (the open then answers it).
      // p12-audb finding 1: the open can be held by the step, so the page's busy line is read while it runs (the shared
      // fsInoutRest answers /music/open through /music/analyze, so the hold sits there, once).
      if (url === '/music/analyze' && window.__p12aHoldOpen && !S.held) { S.held = true; await new Promise(r => { S.releaseOpen = r }) }
      if (url === '/music/analyze' && S.engineMissing) { S.open += 1; return { error: 'numpy not installed' } }
      if (url === '/music/peaks' && S.engineMissing) { const p = await base(url, opts); return p && p.peaks ? { ok: true, ...p, duration: p.peaks.length / p.buckets_per_sec, analysed: false } : p }
      if (url === '/music/analyze' && !S.engineMissing) { const a = await base(url, opts); return a && typeof a === 'object' && !a.error ? { ...a, key: 'A', mode: 'minor', key_confidence: 0.8, ...(window.__w20Peaks ? { peaks: window.__w20Peaks, buckets_per_sec: 200 } : {}) } : a }
      if (url === '/music/peaks' && window.__w20Peaks) { const p = await base(url, opts); return p && p.peaks ? { ...p, peaks: window.__w20Peaks, buckets_per_sec: 200 } : p }
      if (url === '/media/probe' && /long-song\.wav$/.test(String(b.path || ''))) return { path: b.path, bytes: 5760044, kind: 'audio', seconds: 30, samples: 1440000, sample_rate: 48000, channels: 2, codec: 'pcm_s16le' }
      if (url === '/audio/stems/read') return { ok: true, result: null, splits: { four: { ready: true, reasons: [] }, vocals_rest: { ready: true, reasons: [] } }, models: { four: 'HDEMUCS', vocals_rest: 'Mel-Band RoFormer' } }
      if (url === '/voice/history/read') return { entries: [] }
      // /music/range like range_1.py: per project + sha; kept in window.__p12aRanges so it outlives a page remount.
      if (url === '/music/range/read') { const R = window.__p12aRanges = window.__p12aRanges || {}; const v = R[b.project_ref.project_id + '|' + b.track_sha256]; return { ok: true, track_sha256: b.track_sha256, range: v || null } }
      if (url === '/music/range') { const R = window.__p12aRanges = window.__p12aRanges || {}; (S.rangeWrites = S.rangeWrites || []).push(JSON.parse(JSON.stringify(b)))
        if (b.start == null && b.end == null) { delete R[b.project_ref.project_id + '|' + b.track_sha256]; return { ok: true, track_sha256: b.track_sha256, range: null } }
        if (!(b.end > b.start)) return { ok: false, reason_code: 'music_range_invalid', message: 'OUT must be after IN.' }
        R[b.project_ref.project_id + '|' + b.track_sha256] = { start: b.start, end: b.end }; return { ok: true, track_sha256: b.track_sha256, range: { start: b.start, end: b.end } } }
      if (url === '/projects/timeline/read') return { exists: true, revision: S.tl.revision, updated_at: null, label: '', by: 'artist', state: S.tl.state }
      if (url === '/projects/timeline/apply') { S.applies.push(JSON.parse(JSON.stringify(b))); S.tl.revision += 1; return { revision: S.tl.revision, created: [] } }
      // The Cut's own route, as the backend answers it (timeline_audio_1.py): expected_revision must match.
      if (url === '/projects/timeline/audio/add') {
        S.adds.push(JSON.parse(JSON.stringify(b)))
        // timeline_audio_1.py without place: the file is registered only, no revision.
        if (!b.place) return { audio: [{ ref: 'file:' + 'c'.repeat(64), name: 'long-song.wav', kind: 'audio', samples: 1440000, sample_rate: 48000, channels: 2, duration_seconds: 30, codec: 'pcm_s16le', loudness: {} }], errors: [] }
        const place = b.place || {}
        if (place.expected_revision !== S.tl.revision) return { error: { code: 'timeline_conflict', message: 'the timeline is at revision ' + S.tl.revision } }
        // As the real route answers when the song already lies on the music lane at 0 (bench Harbour Demo, finding 2).
        if (S.overlap) return { error: { code: 'overlap', message: 'a2 would overlap a1 on A1', retryable: false } }
        S.tl.revision += 1
        return { audio: [{ ref: 'file:' + 'c'.repeat(64), name: 'long-song.wav', kind: 'audio', samples: 1440000, sample_rate: 48000, channels: 2, duration_seconds: 30, codec: 'pcm_s16le', loudness: {} }], errors: [],
          placed: { track: 'A2', revision: S.tl.revision, label: 'Add 1 sound to A2', created: ['a9'], placed_refs: ['file:' + 'c'.repeat(64)] } }
      }
      return base(url, opts)
    }
  }
  let seedRanges = '{}'
  let holdOpen = false
  let seedPeaks = 'null'
  const boot = async (vp, engineMissing, analysed = false) => {
    PL.frame = vp.width === 496 ? { w: 496, h: vp.height } : null
    await page.setViewportSize(vp.width === 496 ? { width: 496 + 960, height: vp.height } : vp)
    await page.evaluate(() => { if (window.__storage) { for (const k of Object.keys(window.__storage)) delete window.__storage[k]; window.__storage['filmSuite.page.module'] = 'shoot'; window.__storage['filmSuite.page.jobsOpen'] = false } })
    PL.shootLive = true
    PL.savedStorage = { 'filmSuite.page.module': 'shoot', 'filmSuite.page.jobsOpen': false }
    await PL.install('full', { before: [FAKE, `window.__p12aRanges = ${seedRanges}; window.__p12aHoldOpen = ${holdOpen}; window.__w20Peaks = ${seedPeaks}`] })
    await page.evaluate(([m, a]) => { window.__p12a.engineMissing = m; window.__fake.unanalysed = !a; window.__fake.analyseMs = 400; window.__fake.tm = { calls: [], by: {}, conflict: false } }, [engineMissing, analysed])
    // Open the project the way the artist does (as w10-audio's opened boot): the page then has its active project.
    await page.evaluate(p => {
      const session = new Map()
      Object.defineProperty(window, 'sessionStorage', { configurable: true, value: { getItem: k => session.has(k) ? session.get(k) : null, setItem: (k, v) => session.set(k, String(v)), removeItem: k => session.delete(k) } })
      const before = window.fakeRest
      window.fakeRest = (url, opts) => url === '/projects/open' ? Promise.resolve({ project: p, shoot: { revision: 1, state: { approvedRoots: p.approved_roots } } }) : before(url, opts)
      window.__pickList = ['D:/harbour']; window.hermesDesktop.selectPaths = async () => ['D:/harbour']
      window.__changeShootContext('open-project')
    }, PROJECT)
    const chooser = page.locator('[data-testid="project-start"] button', { hasText: /^Open folder…$/ })
    for (let i = 0; i < 20 && !(await chooser.count()); i++) { await page.waitForSelector('[data-testid="project-start"]', { timeout: 250 }).catch(() => {}); await page.evaluate(() => window.__changeShootContext('open-project')) }
    await chooser.click()
    await page.waitForSelector('[data-seg="music"]', { timeout: 6000 })
    await page.click('[data-seg="music"]')
    await page.waitForSelector(SH + '[data-testid="fmu-empty"]', { timeout: 8000 })
    await page.evaluate(() => { window.hermesDesktop.selectPaths = async () => ['C:/music/long-song.wav'] })
    await require('./audio-edit-open-song.cjs')(page, SH)
    await page.waitForSelector(SH + '[data-testid="fmu"][data-track]', { timeout: 8000 })
    // Signal: the open request settled (canvas drawn, or the base's error/wait line shown).
    await page.waitForFunction(s => document.querySelector(s + '[data-testid="mpro-canvas"]') || document.querySelector(s + '[data-testid="mpro-wait"]') || document.querySelector(s + '.mpro-err'), SH, { timeout: 15000 })
  }
  const inout = () => page.evaluate(s => { const q = x => document.querySelector(s + x); return { in: (q('[data-testid="mpro-in"]') || {}).value || null, out: (q('[data-testid="mpro-out"]') || {}).value || null } }, SH)
  const secs = v => { const m = /^(\d+):(\d+(?:\.\d+)?)$/.exec(String(v || '')); return m ? Number(m[1]) * 60 + Number(m[2]) : NaN }
  // W20-1 (AUD-003 + AUD-025; Premiere/Resolve "Insert IN-OUT from source"): no analysis, the artist drags an IN-OUT,
  // Use in Cut places exactly that IN-OUT on the music role (one apply with source_in/duration), not the whole file.
  {
    await boot({ width: 1600, height: 1000 }, true)
    await page.waitForSelector(SH + '[data-testid="mpro-ruler"]', { timeout: 8000 })
    const box = await page.locator(SH + '[data-testid="mpro-ruler"]').boundingBox()
    await page.mouse.move(box.x + box.width * 0.25, box.y + box.height / 2)
    await page.mouse.down()
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height / 2, { steps: 6 })
    await page.mouse.move(box.x + box.width * 0.5, box.y + box.height / 2, { steps: 6 })
    await page.mouse.up()
    await page.waitForFunction(s => { const e = document.querySelector(s + '[data-testid="mpro-in"]'); return e && e.value && e.value !== '0:00.000' }, SH, { timeout: 8000 })
    const io = await inout()
    const title = await page.waitForFunction(s => { const b = document.querySelector(s + '[data-testid="aud-use-in-cut"]'); return b && !b.disabled && /of the song/.test(b.title) && b.title }, SH, { timeout: 8000 }).then(h => h.jsonValue(), () => null)
    const n = await page.evaluate(() => window.__p12a.applies.length + window.__p12a.adds.length)
    if (title) await page.click(SH + '[data-testid="aud-use-in-cut"]')
    const done = title && await page.waitForFunction(k => window.__p12a.applies.length + window.__p12a.adds.length > k + 1 || (window.__p12a.adds.slice(-1)[0] || {}).place, n, { timeout: 8000 }).then(() => true, () => false)
    const op = await page.evaluate(() => ((window.__p12a.applies.slice(-1)[0] || {}).ops || [])[0] || null)
    const lastAdd = await page.evaluate(() => window.__p12a.adds.slice(-1)[0] || null)
    const mod = await page.waitForFunction(() => (document.querySelector('[data-testid="film-suite-page"]') || { dataset: {} }).dataset.module === 'timeline', null, { timeout: 8000 }).then(() => 'timeline', () => 'other')
    const wantIn = Math.round(secs(io.in) * 24), wantDur = Math.floor(secs(io.out) * 24) - wantIn
    PL.step(done && op && op.op === 'place_audio' && op.role === 'music' && op.at_frame === 0 && op.clip && op.clip.source_in_frame === wantIn && op.clip.duration_frames === wantDur && wantDur > 0 && wantDur < 720
      && lastAdd && !lastAdd.place && mod === 'timeline',
      `W20-1 1600: no analysis, IN-OUT ${io.in}-${io.out} -> Use in Cut places that range on the music role (source_in ${wantIn}, ${wantDur} frames), not the whole 720 (${JSON.stringify({ title, op: op && { op: op.op, role: op.role, at: op.at_frame, in: op.clip && op.clip.source_in_frame, dur: op.clip && op.clip.duration_frames }, lastAdd: lastAdd && { place: lastAdd.place || null }, mod })})`)
    await PL.shot('w20-song-use-range-no-analysis-1600')
  }
  // W20-2 (AUD-008; FILM-SUITE-UI-STANDARD.md:205 "Use as my tempo / ✓ My tempo"): an analysed song shows "Use as my
  // tempo" in the Tempo section; one press stores the shown BPM as the artist's (PUT /music/interpretation, fixed,
  // confirmed_by_artist) and the place then reads "✓ My tempo"; x1/2 after it stores half that BPM.
  {
    await boot({ width: 1600, height: 1000 }, false, true)
    await page.waitForSelector(MT_INSP, { timeout: 9000 })
    const mineSel = SH + '[data-testid="mti-my-tempo"]'
    const btn = await page.waitForSelector(mineSel, { timeout: 9000 }).then(() => page.evaluate(s => { const e = document.querySelector(s); return { tag: e.tagName, text: e.textContent, dis: e.disabled === true } }, mineSel), () => null)
    const puts = () => page.evaluate(() => window.__fake.tm.calls.filter(c => c.url === '/music/interpretation' && c.method === 'PUT').map(c => c.body))
    const n0 = (await puts()).length
    if (btn && btn.tag === 'BUTTON' && !btn.dis) await page.click(mineSel)
    const stored = await page.waitForFunction(k => window.__fake.tm.calls.filter(c => c.url === '/music/interpretation' && c.method === 'PUT').length > k, n0, { timeout: 9000 }).then(() => true, () => false)
    const body = (await puts()).slice(-1)[0] || null
    const mine = await page.waitForFunction(s => { const e = document.querySelector(s); return e && e.tagName !== 'BUTTON' && e.textContent === '✓ My tempo' }, mineSel, { timeout: 9000 }).then(() => true, () => false)
    const head = await page.evaluate(s => { const e = document.querySelector(s + '[data-testid="aud-tempo"]'); return e ? { own: e.dataset.own, title: e.title, text: e.textContent } : null }, SH)
    const tempo = body && body.value && body.value.tempo
    PL.step(btn && btn.tag === 'BUTTON' && btn.text === 'Use as my tempo' && stored && tempo && tempo.mode === 'fixed' && tempo.confirmed_by_artist === true && mine && head && head.own === 'true' && head.title === 'My tempo',
      `W20-2 1600: "Use as my tempo" (${JSON.stringify(btn)}) stores the shown BPM as mine (${JSON.stringify(tempo && { mode: tempo.mode, bpm: tempo.bpm, mine: tempo.confirmed_by_artist })}) and reads "✓ My tempo" (${mine}); header ${JSON.stringify(head)}`)
    const bpm0 = tempo && tempo.bpm
    const n1 = (await puts()).length
    await page.click(MT_INSP + ' button[aria-label^="Half tempo from"]')
    const halved = await page.waitForFunction(k => window.__fake.tm.calls.filter(c => c.url === '/music/interpretation' && c.method === 'PUT').length > k, n1, { timeout: 9000 }).then(() => true, () => false)
    const b2 = (await puts()).slice(-1)[0] || null
    const t2 = b2 && b2.value && b2.value.tempo
    PL.step(halved && t2 && Math.abs(t2.bpm - bpm0 / 2) < 0.01 && t2.confirmed_by_artist === true,
      `W20-2 1600: x1/2 after it stores half (${bpm0} -> ${t2 && t2.bpm})`)
    await PL.shot('w20-song-my-tempo-1600')
  }
  // W20-3 (CUT-021 one representation; bench Harbour copy: A1 already held song-a at 0 and Use in Cut said "Not
  // placed · the music lane already has a clip at the start"): the same song already on the music sound track is
  // replaced in ONE apply (delete the old clip + place_audio), never a second copy and never a refusal.
  {
    await boot({ width: 1600, height: 1000 }, true)
    await page.evaluate(() => { const t = window.__p12a.tl.state.timelines[0]; t.tracks.push({ id: 'A1', kind: 'audio', role: 'music', enabled: true, locked: false, gain_db: 0, items: [{ id: 'a1', type: 'clip', source: { kind: 'media', ref: 'file:' + 'c'.repeat(64) }, source_in_frame: 0, source_rate: { num: 24, den: 1 }, media_info: { frames: 720, sample_rate: 48000, channels: 2 }, record_start_frame: 0, duration_frames: 720, gain_db: 0, fade_in_frames: 0, fade_out_frames: 0, enabled: true, label: 'long-song', note: '' }] }); window.__p12a.overlap = true })
    const ok = await page.waitForFunction(s => { const b = document.querySelector(s + '[data-testid="aud-use-in-cut"]'); return b && !b.disabled }, SH, { timeout: 8000 }).then(() => true, () => false)
    const n = await page.evaluate(() => window.__p12a.applies.length)
    if (ok) await page.click(SH + '[data-testid="aud-use-in-cut"]')
    const sent = ok && await page.waitForFunction(k => window.__p12a.applies.length > k || document.querySelector('[data-slot="shoot"] [data-testid="aud-use-note"]'), n, { timeout: 8000 }).then(() => true, () => false)
    const ap = await page.evaluate(k => window.__p12a.applies.slice(k).map(a => ({ label: a.label, ops: a.ops.map(o => ({ op: o.op, clips: o.clips, role: o.role, track: o.track, in: o.clip && o.clip.source_in_frame, dur: o.clip && o.clip.duration_frames })) })), n)
    const note = await page.evaluate(s => (document.querySelector(s + '[data-testid="aud-use-note"]') || {}).textContent || '', SH)
    PL.step(sent && ap.length === 1 && ap[0].ops.length === 2 && ap[0].ops[0].op === 'delete' && JSON.stringify(ap[0].ops[0].clips) === '["a1"]' && ap[0].ops[1].op === 'place_audio' && /* the track the old clip was on, not any music track: place_audio takes track or role, never both */ ap[0].ops[1].track === 'A1' && ap[0].ops[1].role === undefined && ap[0].ops[1].in === 0 && ap[0].ops[1].dur === 720 && /^Replace /.test(ap[0].label) && !note,
      `W20-3 1600: Use in Cut with the same song already on A1 replaces it in one apply (${JSON.stringify(ap)}), no refusal ("${note}")`)
  }
  // W20-4 (AUD-010; Logic's cycle area / Resolve's ruler IN-OUT): a drag that starts INSIDE a set IN-OUT on the ruler
  // moves the range as a whole (same length, both edges by the same amount) and the moved range is stored; a drag
  // outside it still draws a new range.
  {
    await boot({ width: 1600, height: 1000 }, false, false) // engine there, song not analysed (time-only open with its sha)
    await page.evaluate(() => { window.__p12aRanges = {} })
    await page.waitForSelector(SH + '[data-testid="mpro-ruler"]', { timeout: 8000 })
    const box = await page.locator(SH + '[data-testid="mpro-ruler"]').boundingBox()
    const y = box.y + box.height / 2
    const drag = async (f0, f1) => { await page.mouse.move(box.x + box.width * f0, y); await page.mouse.down(); await page.mouse.move(box.x + box.width * f1, y, { steps: 8 }); await page.mouse.up() }
    await drag(0.2, 0.4)
    // Signal: the drag's last move is stored (the range the fields then show), not only its first one.
    await page.waitForFunction(s => { const e = document.querySelector(s + '[data-testid="mpro-out"]'); const r = Object.values(window.__p12aRanges || {})[0]; return e && r && e.value === `${Math.floor(r.end / 60)}:${(r.end % 60).toFixed(3).padStart(6, '0')}` && document.querySelector(s + '[data-testid="mpro-io"]').dataset.end === r.end.toFixed(3) && r.end - r.start > 0.19 * Number(document.querySelector(s + '[data-testid="mpro-ruler"]').getAttribute('aria-valuemax')) }, SH, { timeout: 8000 })
    const a = await inout()
    await drag(0.3, 0.45) // a new range from here would be 0.15 wide, the slid one keeps 0.2
    const b = await page.waitForFunction(([s, v]) => { const e = document.querySelector(s + '[data-testid="mpro-in"]'); return e && e.value !== v }, [SH, a.in], { timeout: 8000 }).then(() => inout(), () => inout())
    const stored = await page.waitForFunction(v => Object.values(window.__p12aRanges || {}).some(r => Math.abs(r.start - v) < 0.002), secs(b.in), { timeout: 8000 }).then(() => true, () => false)
    const wa = secs(a.out) - secs(a.in), wb = secs(b.out) - secs(b.in), din = secs(b.in) - secs(a.in), dout = secs(b.out) - secs(a.out)
    PL.step(wa > 1 && Math.abs(wa - wb) < 0.0015 && din > 1 && Math.abs(din - dout) < 0.0015 && stored,
      `W20-4 1600: a ruler drag inside IN-OUT ${a.in}-${a.out} moves it whole to ${b.in}-${b.out} (length ${wa.toFixed(3)} -> ${wb.toFixed(3)}, edges +${din.toFixed(3)} / +${dout.toFixed(3)}), stored ${stored} ${await page.evaluate(() => JSON.stringify(window.__p12aRanges))}`)
    await PL.shot('w20-song-range-slide-1600')
  }
  // W20-5 (AUD-013; Logic / Resolve keep the transport running while you change pages): Play on Audio, switch to the
  // Cut page -> the song's audio element keeps playing and its time advances; back on Audio the playhead shows that
  // later time and the transport still reads playing.
  {
    await boot({ width: 1600, height: 1000 }, false, true)
    const A = SH + 'audio'
    await page.waitForFunction(s => { const b = document.querySelector(s + '[data-testid="mpro-play-song"]'); return b && !b.disabled }, SH, { timeout: 9000 })
    await page.click(SH + '[data-testid="mpro-play-song"]')
    const playing = await page.waitForFunction(a => { const e = document.querySelector(a); return e && !e.paused && e.currentTime > 0.05 }, A, { timeout: 8000 }).then(() => true, () => false)
    const t0 = await page.evaluate(a => document.querySelector(a).currentTime, A)
    await page.click('[data-testid="frame-page-timeline"]')
    await page.waitForFunction(() => (document.querySelector('[data-testid="film-suite-page"]') || { dataset: {} }).dataset.module === 'timeline', null, { timeout: 8000 })
    const away = await page.waitForFunction(([a, t]) => { const e = document.querySelector(a); return e && !e.paused && e.currentTime > t + 0.3 }, [A, t0], { timeout: 6000 }).then(() => true, () => false)
    const t1 = await page.evaluate(a => { const e = document.querySelector(a); return { t: e.currentTime, paused: e.paused } }, A)
    await page.click('[data-testid="frame-page-music"]')
    const back = await page.waitForFunction(([s, t]) => { const p = document.querySelector(s + '[data-testid="mpro-playhead"]'); const b = document.querySelector(s + '[data-testid="mpro-play-song"]'); return p && Number(p.dataset.time) >= t && b && b.getAttribute('aria-pressed') === 'true' }, [SH, t1.t], { timeout: 6000 }).then(() => true, () => false)
    const ph = await page.evaluate(s => { const p = document.querySelector(s + '[data-testid="mpro-playhead"]'); return p ? Number(p.dataset.time) : null }, SH)
    PL.step(playing && away && back, `W20-5 1600: Play on Audio (${t0.toFixed(2)} s), Cut page -> the song plays on (${JSON.stringify(t1)}), back on Audio the playhead is at ${ph} and the transport reads playing (${back})`)
    if (await page.evaluate(a => !document.querySelector(a).paused, A)) {
      await page.click(SH + '[data-testid="mpro-play-song"]')
      await page.waitForFunction(a => document.querySelector(a).paused, A, { timeout: 6000 })
    }
  }
  // W20-6 (AUD-015; Audacity draws the peak outline light and the mean level (RMS) dark inside it): the first 15 s are
  // quiet with sparse full-scale clicks, the last 15 s are loud throughout. Base drew both as one full-height band (column
  // max only). Now the dense ink (alpha >= 75 % of the canvas maximum) is at least twice as tall in the loud half.
  {
    const peaks = []
    for (let i = 0; i < 6000; i++) { const v = i < 3000 ? (i % 3 === 0 ? 1 : 0.05) : 0.7 + 0.2 * ((i * 7) % 5) / 4; peaks.push([-v, v]) }
    seedPeaks = JSON.stringify(peaks)
    await boot({ width: 1600, height: 1000 }, false, true)
    seedPeaks = 'null'
    const H = await page.waitForFunction(s => {
      const c = document.querySelector(s + '[data-testid="mpro-wave"] [data-testid="mpro-canvas"]'); if (!c || !c.width) return null
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data
      let max = 0; for (let i = 3; i < d.length; i += 4) max = Math.max(max, d[i])
      if (!max) return null
      const col = x => { let n = 0; for (let y = 0; y < c.height; y++) if (d[(y * c.width + x) * 4 + 3] >= 0.75 * max) n++; return n }
      const avg = (f0, f1) => { let n = 0, k = 0; for (let x = Math.round(c.width * f0); x < Math.round(c.width * f1); x++) { n += col(x); k++ } return n / k }
      return { quiet: avg(0.1, 0.4), loud: avg(0.6, 0.9), h: c.height }
    }, SH, { timeout: 9000 }).then(h => h.jsonValue(), () => null)
    PL.step(H && H.loud >= 2 * H.quiet && H.loud > 0.3 * H.h, `W20-6 1600: quiet part with clicks vs loud part read differently: dense ink ${JSON.stringify(H)} (loud >= 2x quiet)`)
    await PL.shot('w20-song-wave-levels-1600')
  }
  // W20-7 (AUD-132; Tafel 2a: one thin neutral grid, no dashed lines on Audio Edit): an analysed song whose tempo is
  // unsure (the fake's 120? BPM) draws its bar lines solid; no element in the Audio work area has a dashed or dotted
  // border, at 1600 and 496, light and dark.
  for (const vp of [{ width: 1600, height: 1000 }, { width: 496, height: 790 }]) {
    for (const mode of ['light', 'dark']) {
      await boot(vp, false, true)
      await page.evaluate(m => { document.documentElement.classList.toggle('dark', m === 'dark'); document.documentElement.dataset.theme = m }, mode)
      const r = await page.waitForFunction(s => {
        const tl = document.querySelector(s + '[data-testid="mpro-tl"]'); const downs = tl ? tl.querySelectorAll('.mpro-mk.is-down') : []
        if (!downs.length) return null
        const bad = [...tl.querySelectorAll('*')].filter(e => { const c = getComputedStyle(e); return ['Left', 'Right', 'Top', 'Bottom'].some(k => /dashed|dotted/.test(c['border' + k + 'Style']) && parseFloat(c['border' + k + 'Width']) > 0) && e.getBoundingClientRect().height > 0 }).map(e => e.className)
        return { downs: downs.length, unsure: tl.querySelectorAll('.mpro-mk.is-down.is-unsure').length, bad: bad.slice(0, 4), nBad: bad.length }
      }, SH, { timeout: 9000 }).then(h => h.jsonValue(), () => null)
      PL.step(r && r.unsure > 0 && r.nBad === 0, `W20-7 ${vp.width} ${mode}: unsure bar lines on Audio Edit are solid, no dashed/dotted stroke in the work area ${JSON.stringify(r)}`)
      if (vp.width === 1600) await PL.shot(`w20-song-no-dash-1600-${mode}`)
    }
  }
  PL.frame = null
  await page.setViewportSize({ width: 1600, height: 1000 })
}
