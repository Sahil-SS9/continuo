'use strict'
// Film Suite page-live section AudioEffects (run alone with --only AudioEffects): the Audio Edit inspector's Effects
// section. A saved VST3 chain (comfyui-vst-chain on the local engine) chosen by name, loudness Off / −14 / −16 / −23 (the
// chain's own target added when it is none of these, and pressed as "chain default"), the fixed −1.0 dBTP ceiling, Apply
// with % and Stop, the result row with Play / Source (A/B) and its measured check, Add to Media. Refusals stay visible:
// a not-ready engine names its reason on the disabled Apply, a chain edited between the list and Apply is refused and the
// list read again. The music bridge's `effects` action does what the buttons do. /audio/effects/* answers are the real
// backend's shapes (routes/audio/effects_1.py, pinned by tests/backend/test_audio_effects.py). Waits are conditions only.
module.exports = PL => async () => {
  const page = PL.page
  const SH = '[data-slot="shoot"] '
  const FX = () => {
    const S = window.__fx = { calls: [], hold: false, changed: false, ready: true, done: {} }
    const rev = (name, n) => `r1-${name.length.toString(16).padStart(2, '0')}${String(n).repeat(30)}`
    const chains = () => [
      { name: 'warm-master', description: 'Gentle warmth.', stages: ['LowShelfFilter', 'Compressor'], defaults: { target_lufs: -14 }, revision: rev('warm-master', S.changed ? 2 : 1), runnable: true, reason: null },
      { name: 'big-room', description: 'A large room.', stages: ['Reverb'], defaults: { target_lufs: -18 }, revision: rev('big-room', 1), runnable: true, reason: null },
      ...(S.saved || []).map(c => ({ name: c.name, description: '', stages: c.stages.map(st => st.plugin || st.builtin || 'kept'), defaults: { target_lufs: null }, revision: 'r1-' + 'e'.repeat(32), runnable: true, reason: null })),
      { name: 'plugin-example', description: 'Template.', stages: ['YourSaturator'], defaults: { target_lufs: -16 }, revision: rev('plugin-example', 1), runnable: false, reason: "YourSaturator: plugin 'YourSaturator' is not installed in a VST3 folder" }]
    const readiness = () => S.ready ? { ready: true, state: 'ready', reason: null } : { ready: false, state: 'pack_missing', reason: 'The VST chain node pack is not installed on the engine' }
    // As the backend: the lanes are part of what a render was made with (their digest is in the render key).
    const key = b => `${b.chain}|${b.loudness}|${b.target_lufs ?? ''}|${b.preview ? JSON.stringify(b.preview) : ''}|${b.automation ? JSON.stringify(b.automation) : ''}`
    const result = b => ({ source_sha256: 'd'.repeat(64), result_id: (b.chain === 'big-room' ? 'b' : 'a').repeat(64), chain: b.chain, revision: chains().find(c => c.name === b.chain).revision,
      settings: { loudness: b.loudness, target_lufs: b.target_lufs ?? null, ceiling_dbtp: -1, ...(b.preview ? { preview: b.preview } : {}) },
      measured: { lufs: b.loudness === 'off' ? -19.4 : (b.target_lufs ?? chains().find(c => c.name === b.chain).defaults.target_lufs), true_peak_dbtp: -1.2, channels: 2, seconds: 30, longer_by_seconds: b.chain === 'big-room' ? 2.4 : 0, loudness_status: b.loudness === 'off' ? 'off' : 'target_met', ceiling_held: true } })
    const base = window.fakeRest
    window.fakeRest = async (url, opts = {}) => {
      const b = opts.body || {}
      if (!url.startsWith('/audio/effects/')) return base(url, opts)
      S.calls.push({ url, body: JSON.parse(JSON.stringify(b)) })
      if (url === '/audio/effects/read' && S.refuse) return { ok: false, reason_code: 'folder_not_approved', error: 'Folder not approved.' }
      if (url === '/audio/effects/read') return { ok: true, source: { seconds: 30 }, engine: { label: 'VST chain', local: true }, readiness: readiness(), chains: chains(), result: b.chain ? S.done[key(b)] || null : null, contract: { loudness_targets: [-14, -16, -23], ceiling_dbtp: -1, max_channels: 2 } }
      if (url === '/audio/effects/start') {
        const row = chains().find(c => c.name === b.chain)
        if (!S.ready) return { error: { code: 'effects_not_ready', message: readiness().reason } }
        if (!row || row.revision !== b.revision) return { error: { code: 'effects_chain_changed', message: 'The chain changed since it was listed; it was read again.' } }
        S.job = { id: 'fx_' + '1'.repeat(32), body: b, t: 0, stopped: false }
        return { ok: true, job_id: S.job.id, chain: b.chain, status: 'running', progress: 0, stage: 'starting' }
      }
      if (url === '/audio/effects/status') {
        const j = S.job
        if (j.stopped) return { ok: true, job_id: j.id, chain: j.body.chain, status: 'stopped', progress: 0.4, stage: 'stopped' }
        j.t++
        if (S.hold || j.t < 2) return { ok: true, job_id: j.id, chain: j.body.chain, status: 'running', progress: Math.min(0.8, 0.3 * j.t), stage: 'rendering' }
        S.done[key(j.body)] = result(j.body)
        return { ok: true, job_id: j.id, chain: j.body.chain, status: 'done', progress: 1, stage: 'done', result: S.done[key(j.body)] }
      }
      if (url === '/audio/effects/stop') { S.job.stopped = true; return { ok: true, job_id: S.job.id, chain: S.job.body.chain, status: 'running', progress: 0.4, stage: 'rendering' } }
      if (url === '/audio/effects/sound') return { ok: true, mime: 'audio/flac', which: b.which, result_id: b.result_id, data_b64: 'ZkxhQw==' }
      if (url === '/audio/effects/to-media') return { ok: true, folder: 'Effects', added: { name: 'Harbour_audio_free_1_20261207-120000 · long-song · ' + b.chain + '.flac', path: 'C:/music/output/Effects/Harbour_audio_free_1 · long-song.flac', chain: b.chain, result_id: b.result_id, item_id: 'file:' + 'f'.repeat(64) } }
      // Chain builder: the engine's plugins, one chain's stages, one stage's knobs, a save by names.
      if (url === '/audio/effects/plugins') return { ok: true, builtins: ['Delay', 'Reverb'], plugins: [
        { name: 'Ember', kind: 'effect', vendor: 'awk studios' }, { name: 'Bigsynth', kind: 'instrument', vendor: 'Synthco' }, { name: 'Oldtape', kind: 'unknown', vendor: null }] }
      if (url === '/audio/effects/chain') {
        const kept = (S.saved || []).find(c => c.name === b.name)
        return kept ? { ok: true, chain: { name: b.name, revision: 'r1-' + 'e'.repeat(32), description: '', editable: true, example: false, runnable: true, reason: null,
          stages: kept.stages.map((st, i) => ({ index: i, kind: st.builtin ? 'builtin' : 'plugin', name: st.plugin || st.builtin, bypass: false, stage_mix: 1, settings: '1 setting' })) } }
          : { error: { code: 'effects_chain_refused', message: 'no chain named ' + b.name } }
      }
      if (url === '/audio/effects/stage/knobs') return { ok: true, label: b.plugin || b.builtin || 'Ember', kind: b.builtin ? 'builtin' : 'plugin', count: 3, knobs: [
        { param: 'stage_mix', label: 'mix', position: 1, text: '100%', range: [0, 1], scale: 'lin' },
        { param: 'drive', label: 'Drive', position: b.chain ? 0.6 : 0.25, text: '25%', table: Array.from({ length: 101 }, (_, i) => `${i}%`) },
        { param: 'mode', label: 'Mode', position: 0, text: 'Clean', steps: 3, table: ['Clean', 'Warm', 'Hot'] }] }
      if (url === '/audio/effects/chain/save') {
        S.saved = [...(S.saved || []).filter(c => c.name !== b.name), b]
        return { ok: true, saved: b.name, replaced: false, chain: { name: b.name, description: '', stages: b.stages.map(st => st.plugin || st.builtin || 'kept'), defaults: { target_lufs: null }, revision: 'r1-' + 'e'.repeat(32), runnable: true, reason: null } }
      }
      return { error: { code: 'effects_unknown', message: url } }
    }
  }
  const PROJECT = { project_id: 'prj_' + '7'.repeat(32), name: 'Harbour', revision: 1, approved_roots: ['C:/music'], shoot: { revision: 1, state: {} } }
  const until = (fn, arg, timeout = 9000) => page.waitForFunction(fn, arg, { timeout }).then(() => true).catch(() => false)
  const boot = async vp => {
    PL.frame = vp.width === 496 ? { w: 496, h: vp.height } : null
    await page.setViewportSize(vp.width === 496 ? { width: 496 + 960, height: vp.height } : vp)
    await page.evaluate(() => { if (window.__storage) { for (const k of Object.keys(window.__storage)) delete window.__storage[k]; window.__storage['filmSuite.page.module'] = 'shoot'; window.__storage['filmSuite.page.jobsOpen'] = false } }).catch(() => {})
    PL.shootLive = true
    PL.savedStorage = { 'filmSuite.page.module': 'shoot', 'filmSuite.page.jobsOpen': false }
    await PL.install('full', { before: FX })
    await page.evaluate(() => { window.__fake.unanalysed = true })
    await page.evaluate(p => window.__shootContext.set({ kind: 'project', project: p, contextEpoch: 979 }), PROJECT)
    await page.click('[data-seg="music"]')
    await page.waitForSelector(SH + '[data-testid="fmu"]', { timeout: 20000 }).catch(() => {})
    await page.evaluate(p => { window.hermesDesktop.selectPaths = async () => [p] }, 'C:/music/long-song.wav')
    await require('./audio-edit-open-song.cjs')(page, SH)
    await page.waitForSelector(SH + '[data-blk="effects"] .fw-sec-h', { timeout: 20000 }).catch(() => {})
    if (!(await page.$(SH + '[data-blk="effects"] .fw-sec-b'))) await page.click(SH + '[data-blk="effects"] .fw-sec-h').catch(() => {})
    await until(s => { const e = document.querySelector(s + '[data-testid="aud-insp-effects"]'); return e && e.dataset.ready !== 'reading' }, SH, 20000)
  }
  const read = () => page.evaluate(s => {
    const q = x => document.querySelector(s + x), qa = x => [...document.querySelectorAll(s + x)]
    const root = q('[data-testid="aud-insp-effects"]'), vis = e => e.getClientRects().length
    const apply = q('[data-testid="aud-fx-apply"]')
    const text = x => ((q(x) || {}).textContent || '').trim()
    const inside = root ? [...root.querySelectorAll('*')].filter(vis) : []
    return { state: root ? root.dataset.state : null, ready: root ? root.dataset.ready : null, head: text('[data-testid="aud-sec-effects-v"]'),
      engine: text('[data-testid="aud-fx-engine"]'), reason: text('[data-testid="aud-fx-reason"]'), chain: (q('[data-testid="aud-fx-chain"] select') || {}).value || '',
      options: qa('[data-testid="aud-fx-chain"] option').map(o => o.value), about: text('[data-testid="aud-fx-about"]'),
      loud: qa('[data-testid="aud-fx-loudness"] button').filter(vis).map(b => `${b.textContent}${b.getAttribute('aria-pressed') === 'true' ? '*' : ''}${b.dataset.chain ? '^' : ''}`),
      ceiling: text('[data-testid="aud-fx-ceiling"]'), status: text('[data-testid="aud-fx-status"]'), stop: !!q('[data-testid="aud-fx-stop"]'),
      result: text('[data-testid="aud-fx-result"]'), measured: text('[data-testid="aud-fx-measured"]'), note: text('[data-testid="aud-fx-note"]'),
      apply: apply ? { label: apply.textContent, off: apply.getAttribute('aria-disabled') === 'true', focusable: apply.tabIndex >= 0 && !apply.disabled } : null,
      media: !!q('[data-testid="aud-fx-to-media"]'),
      // No native title tooltip on the section's own chrome (DESIGN.md §1.5: the Hermes tooltip only; a disabled
      // control's "action · reason" is the shared button's own).
      titles: inside.filter(e => e.title && !(e === apply && apply.getAttribute('aria-disabled') === 'true')).map(e => e.title),
      wide: inside.filter(e => e.getBoundingClientRect().right > root.getBoundingClientRect().right + 1).map(e => e.className || e.tagName).slice(0, 4),
      calls: window.__fx.calls.map(c => c.url) }
  }, SH)
  const last = url => page.evaluate(u => window.__fx.calls.filter(c => c.url === u).slice(-1)[0] || null, url)
  const state = want => until(([s, w]) => { const e = document.querySelector(s + '[data-testid="aud-insp-effects"]'); return e && e.dataset.state === w }, [SH, want])
  const noteIs = re => until(([s, r]) => new RegExp(r).test(((document.querySelector(s + '[data-testid="aud-fx-note"]') || {}).textContent) || ''), [SH, re.source])

  for (const vp of [{ width: 1600, height: 1000 }, { width: 496, height: 790 }]) {
    const W = vp.width
    await boot(vp)
    const r0 = await read()
    PL.step(r0.ready === 'ready' && r0.state === 'none' && r0.head === 'none' && r0.engine === 'VST chain · Local' && r0.chain === 'warm-master'
      && JSON.stringify(r0.options) === '["warm-master","big-room","plugin-example"]' && r0.about === 'warm-master · Gentle warmth. · LowShelfFilter → Compressor'
      && JSON.stringify(r0.loud) === '["Off","−14*^","−16","−23"]' && r0.ceiling === '−1.0 dBTP' && r0.apply && !r0.apply.off && r0.apply.label === 'Apply chain',
      `AE ${W}: the chain by name with what it does and its stages, loudness Off · −14 (chain default, pressed) · −16 · −23, ceiling −1.0 dBTP (${JSON.stringify(r0.loud)})`)
    PL.step(r0.titles.length === 0 && r0.wide.length === 0, `AE ${W}: no native tooltips and nothing past the inspector's edge ${JSON.stringify({ titles: r0.titles, wide: r0.wide })}`)
    await PL.shot(`audio-effects-before-${W}`)

    // A chain whose own target is not a listed one: it is added and pressed as chain default.
    await page.selectOption(SH + '[data-testid="aud-fx-chain"] select', 'big-room')
    await until(s => /big-room/.test((document.querySelector(s + '[data-testid="aud-fx-about"]') || {}).textContent || ''), SH)
    const r1 = await read()
    PL.step(JSON.stringify(r1.loud) === '["Off","−14","−16","−18*^","−23"]', `AE ${W}: big-room's own −18 joins the choices in loudness order, as chain default (${JSON.stringify(r1.loud)})`)

    // Apply, held: % and Stop; Stop keeps nothing.
    await page.evaluate(() => { window.__fx.hold = true })
    await page.click(SH + '[data-testid="aud-fx-apply"]')
    await state('running')
    const r2 = await read()
    const s2 = await last('/audio/effects/start')
    // A new choice mid-run would leave the run unseen: it is refused, the chain and the run stay.
    await page.selectOption(SH + '[data-testid="aud-fx-chain"] select', 'warm-master')
    await until(s => !!document.querySelector(s + '[data-testid="aud-fx-status"]'), SH)
    const mid = await read()
    PL.step(mid.chain === 'big-room' && mid.state === 'running' && mid.stop, `AE ${W}: choosing another chain mid-run is refused; the run stays in view (${mid.chain}, ${mid.state})`)
    PL.step(/^Applying · \d{1,2} %/.test(r2.status) && r2.stop && /^\d{1,2} %$/.test(r2.head) && s2 && s2.body.chain === 'big-room' && s2.body.loudness === 'chain' && !('target_lufs' in s2.body) && /^r1-/.test(s2.body.revision) && s2.body.path === 'C:/music/long-song.wav',
      `AE ${W}: Apply sends the chain by name with the revision it was listed at, chain default (${r2.status.replace('Stop', '').trim()}; head ${r2.head})`)
    await page.click(SH + '[data-testid="aud-fx-stop"]')
    await noteIs(/nothing was kept/)
    const r3 = await read()
    PL.step(r3.state === 'none' && !r3.result && /nothing was kept/.test(r3.note), `AE ${W}: Stop keeps nothing (${r3.note})`)
    await page.evaluate(() => { window.__fx.hold = false })

    // Apply to the end: the result row, its check, Play / Source, Add to Media.
    await page.click(SH + '[data-testid="aud-fx-apply"]')
    await state('done')
    const r4 = await read()
    PL.step(/long-song · big-room/.test(r4.result) && r4.measured === '−18.0\u00a0LUFS · −1.2\u00a0dBTP · stereo · +2.4\u00a0s' && r4.head === 'big-room' && r4.apply.label === 'Apply again' && r4.media,
      `AE ${W}: done: "${r4.measured}" (a reverb tail is longer and says so; each number keeps its unit on its line); head ${r4.head}`)
    await PL.shot(`audio-effects-done-${W}`)
    await page.click(SH + '[data-testid="aud-fx-play"]')
    await until(() => window.__fx.calls.some(c => c.url === '/audio/effects/sound' && c.body.which === 'result'))
    await page.click(SH + '[data-testid="aud-fx-source"]')
    await until(() => window.__fx.calls.some(c => c.url === '/audio/effects/sound' && c.body.which === 'source'))
    const sounds = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/sound').map(c => `${c.body.which}:${c.body.result_id[0]}`))
    // The timeline's live voice asks for the result too (Hear · Effects): Play and Source are the last two asks.
    PL.step(JSON.stringify(sounds.slice(-2)) === '["result:b","source:b"]', `AE ${W}: Play and Source ask for the auditioned result and its source (A/B) ${JSON.stringify(sounds)}`)
    await page.click(SH + '[data-testid="aud-fx-to-media"]')
    await noteIs(/In Media/)
    const r5 = await read()
    const m5 = await last('/audio/effects/to-media')
    PL.step(m5 && m5.body.result_id === 'b'.repeat(64) && m5.body.project_ref.project_id === PROJECT.project_id && r5.note === 'In Media · Effects',
      `AE ${W}: Add to Media adds the result that was heard (${r5.note})`)

    if (W === 1600) {
      // Use in Cut, Effects source: the applied result is added to Media, registered with the Cut and put in the dry
      // song's place on the music lane in one apply (here the apply is refused, so the page stays and says why).
      await page.evaluate(() => {
        const C = window.__cut = { calls: [] }, prev = window.fakeRest
        C.prev = prev
        const clip = (id, hash) => ({ id, type: 'clip', label: 'long-song.wav', source: { kind: 'media', ref: 'file:' + hash.repeat(64) } })
        C.items = [clip('dry1', 'd'), clip('foreign', 'e')]
        window.fakeRest = async (url, opts = {}) => {
          if (url === '/projects/timeline/read') return { revision: 7, state: { active: 't1', timelines: [{ id: 't1', rate: { num: 24, den: 1 }, tracks: [{ id: 'A1', kind: 'audio', role: 'music', items: C.items }] }] } }
          if (url === '/projects/timeline/audio/add') { C.calls.push({ url, body: opts.body }); return { audio: [{ ref: 'file:' + 'f'.repeat(64), samples: 48000 * 32, sample_rate: 48000, channels: 2, name: 'fx.flac' }] } }
          if (url === '/projects/timeline/apply') { C.calls.push({ url, body: opts.body }); return { error: { code: 'timeline_conflict' } } }
          return prev(url, opts)
        }
      })
      const opts = await page.evaluate(s => [...document.querySelectorAll(s + '[data-testid="aud-use-source"] option')].map(o => `${o.value}:${o.textContent}`), SH)
      await page.selectOption(SH + '[data-testid="aud-use-source"]', 'fx')
      const mediaBefore = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/to-media').length)
      await page.click(SH + '[data-testid="aud-use-in-cut"]')
      await until(s => /Not placed/.test((document.querySelector(s + '[data-testid="aud-use-note"]') || {}).textContent || ''), SH)
      const cut = await page.evaluate(() => window.__cut.calls)
      const mediaAfter = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/to-media').length)
      const apply = cut.find(c => c.url === '/projects/timeline/apply')
      const ops = apply ? apply.body.ops : []
      PL.step(opts.includes('fx:Effects · big-room') && mediaAfter === mediaBefore + 1 && cut[0] && cut[0].body.paths[0] === 'C:/music/output/Effects/Harbour_audio_free_1 · long-song.flac'
        && ops.length === 2 && ops[0].op === 'delete' && JSON.stringify(ops[0].clips) === '["dry1"]' && ops[1].op === 'place_audio' && ops[1].clip.source.ref === 'file:' + 'f'.repeat(64) && /* the dry song's own track: place_audio takes track or role, never both */ ops[1].track === 'A1' && ops[1].role === undefined,
        `AE Use in Cut: "Effects · big-room" adds the result to Media and puts it in the dry song's place in one apply ${JSON.stringify({ opts, ops: ops.map(o => o.op) })}`)
      PL.step(cut.length === 2 && apply.body.expected_revision === 7, 'AE Use in Cut: one registration and one revision-checked apply')
      // Only a namesake at frame zero: let placement report the collision, never delete it first.
      await page.evaluate(() => { window.__cut.items.shift(); window.__cut.calls = [] })
      await page.click(SH + '[data-testid="aud-use-in-cut"]')
      await until(() => window.__cut.calls.some(c => c.url === '/projects/timeline/apply'))
      const alone = await page.evaluate(() => window.__cut.calls)
      PL.step(alone.length === 2 && alone[1].body.expected_revision === 7 && alone[1].body.ops.length === 1 && alone[1].body.ops[0].op === 'place_audio'
        && alone[1].body.ops[0].clip.source.ref === 'file:' + 'f'.repeat(64), 'AE Use in Cut: do not delete a namesake when the dry source is absent')
      // No confirmation of the selected result: refuse before touching the timeline.
      await page.evaluate(() => {
        const C = window.__cut, prev = window.fakeRest
        C.calls = []
        window.fakeRest = async (url, opts) => {
          const out = await prev(url, opts)
          if (url === '/audio/effects/to-media') delete out.added.result_id
          return out
        }
      })
      await page.click(SH + '[data-testid="aud-use-in-cut"]')
      await until(s => /Not placed · Could not match the processed audio/.test((document.querySelector(s + '[data-testid="aud-use-note"]') || {}).textContent || ''), SH)
      PL.step(await page.evaluate(() => window.__cut.calls.length === 0), 'AE Use in Cut: no registration or apply without result confirmation')
      await page.evaluate(() => { window.fakeRest = window.__cut.prev })
      await page.selectOption(SH + '[data-testid="aud-use-source"]', 'mix-range')

      // Chain builder: effects only by default, a plugin added opens its knobs, a moved knob shows the plugin's own text
      // and is saved by key with the stage; the saved chain is chosen; Edit reads a kept stage's knobs from the chain.
      const CB = '[data-testid="aud-cb"] '
      const cb = () => page.evaluate(c => {
        const q = x => document.querySelector(c + x), qa = x => [...document.querySelectorAll(c + x)]
        return { open: !!document.querySelector(c.trim()), plugins: qa('[data-testid="aud-cb-plugin"]').map(e => e.dataset.name),
          stages: qa('[data-testid="aud-cb-stage"]').map(e => `${e.dataset.name}${e.dataset.picked === 'true' ? '*' : ''}: ${(e.querySelector('.aei-cb-meta') || {}).textContent || ''}`),
          knobs: qa('[data-testid="aud-cb-knob"]').map(e => `${e.dataset.param}=${e.querySelector('[data-testid="aud-cb-ktext"]').textContent}${e.dataset.edited === 'true' ? '!' : ''}`),
          save: (q('[data-testid="aud-cb-save"]') || {}).getAttribute ? q('[data-testid="aud-cb-save"]').getAttribute('aria-disabled') : null }
      }, CB)
      const slide = (param, v) => page.evaluate(([c, param, v]) => {
        const input = document.querySelector(`${c}[data-param="${param}"] input[type="range"]`)
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, String(v))
        input.dispatchEvent(new Event('input', { bubbles: true }))
      }, [CB, param, v])
      await page.click(SH + '[data-testid="aud-fx-new-chain"]')
      await until(c => document.querySelectorAll(c + '[data-testid="aud-cb-plugin"]').length > 0, CB)
      const b0 = await cb()
      PL.step(b0.open && JSON.stringify(b0.plugins) === '["Ember","Oldtape"]' && b0.save === 'true', `AE builder: effects only by default, Save waits for a name and a plugin ${JSON.stringify(b0.plugins)}`)
      await page.click(CB + '[data-testid="aud-cb-plugin"][data-name="Ember"]')
      await until(c => document.querySelectorAll(c + '[data-testid="aud-cb-knob"]').length === 3, CB)
      await slide('drive', 0.6)
      await slide('mode', 0.5)
      await until(c => /60%/.test((document.querySelector(c + '[data-param="drive"] [data-testid="aud-cb-ktext"]') || {}).textContent || ''), CB)
      const b1 = await cb()
      const k1 = await last('/audio/effects/stage/knobs')
      PL.step(k1 && k1.body.plugin === 'Ember' && JSON.stringify(b1.knobs) === '["stage_mix=100%","drive=60%!","mode=Warm!"]' && /^Ember\*: .*2 knobs moved/.test(b1.stages[0]),
        `AE builder: an added plugin shows its knobs; moved knobs show the plugin's own text ${JSON.stringify(b1)}`)
      await PL.shot('audio-chain-builder-1600')
      const why0 = await page.evaluate(c => (document.querySelector(c + '[data-testid="aud-cb-why"]') || {}).textContent || '', CB)
      await page.fill(CB + '[data-testid="aud-cb-name"]', 'my chain!')
      const typed = await page.evaluate(c => ({ value: document.querySelector(c + '[data-testid="aud-cb-name"]').value, why: !!document.querySelector(c + '[data-testid="aud-cb-why"]'),
        off: document.querySelector(c + '[data-testid="aud-cb-save"]').getAttribute('aria-disabled') }), CB)
      PL.step(why0 === 'The chain needs a name' && typed.value === 'my-chain' && !typed.why && typed.off !== 'true',
        `AE builder: why Save is off is said in words; a typed name with a space becomes a chain name and Save turns on (${why0} → ${JSON.stringify(typed)})`)
      await page.click(CB + '[data-testid="aud-cb-save"]')
      await until(c => !document.querySelector(c.trim()), CB)
      const sv = await last('/audio/effects/chain/save')
      await until(s => (document.querySelector(s + '[data-testid="aud-fx-chain"] select') || {}).value === 'my-chain', SH)
      const r10 = await read()
      PL.step(sv && JSON.stringify(sv.body.stages) === '[{"plugin":"Ember","knobs":{"drive":0.6,"mode":0.5}}]' && sv.body.name === 'my-chain' && r10.chain === 'my-chain',
        `AE builder: Save sends the plugin by name with its moved knobs and Effects chooses the new chain ${JSON.stringify(sv && sv.body.stages)}`)
      await page.click(SH + '[data-testid="aud-fx-edit-chain"]')
      await until(c => document.querySelectorAll(c + '[data-testid="aud-cb-stage"]').length === 1, CB)
      await page.click(CB + '[data-testid="aud-cb-knobs-open"]')
      await until(c => document.querySelectorAll(c + '[data-testid="aud-cb-knob"]').length === 3, CB)
      const k2 = await last('/audio/effects/stage/knobs')
      const b2 = await cb()
      PL.step(k2 && JSON.stringify(k2.body) === '{"chain":"my-chain","stage":0}' && b2.knobs.includes('drive=60%'),
        `AE builder: Edit reads a kept stage's knobs from its chain, with the settings it has ${JSON.stringify(k2 && k2.body)}`)
      await page.click(CB + '[data-testid="aud-cb-cancel"]')
      await until(c => !document.querySelector(c.trim()), CB)

      // Automation on the timeline: an Automation row under the waveform (effect + knob + "+ Lane", Points / Draw, snap)
      // and one row per lane, coloured by its effect; the new lane is armed, so it is edited over the waveform too.
      // Click adds a snapped point, drag moves it, right-click on the curve changes its shape, right-click on a point
      // removes it; every gesture is one step of the page's Undo; Draw keeps only the points the stroke needs; Esc disarms.
      const G = SH + '[data-testid="fxa-group"] '
      await until(c => { const s = document.querySelector(c + '[data-testid="fxa-knob"]'); return s && s.options.length > 1 }, G)
      await page.selectOption(G + '[data-testid="fxa-knob"]', 'drive')
      await page.click(G + '[data-testid="fxa-add"]')
      await until(c => document.querySelectorAll(c + '[data-testid="fxa-lane"]').length === 1, G)
      const lane = () => page.evaluate(() => { const k = Object.keys(window.__storage || {}).find(x => /fxAutomation/.test(x)); const all = k ? window.__storage[k] : null
        const row = all && Object.values(typeof all === 'string' ? JSON.parse(all) : all)[0]; return row ? row.lanes[0].points : null })
      const armed = await page.evaluate(s => ({ head: (document.querySelector(s + '[data-testid="fxa-lane-head"]') || {}).getAttribute?.('aria-pressed'),
        chip: ((document.querySelector(s + '[data-testid="fxa-over-chip"]') || {}).textContent || ''), color: getComputedStyle(document.querySelector(s + '[data-testid="fxa-lane"]')).getPropertyValue('--fxa-c').trim() }), SH)
      const LA = G + '[data-testid="fxa-lane"] [data-testid="fxa-area"]'
      const box = await page.locator(LA).boundingBox()
      await page.mouse.move(box.x + box.width * 0.5 + 3, box.y + box.height * 0.25)
      await page.mouse.down(); await page.mouse.up()                                   // 15.1 s -> snaps to 15 s, 75 %
      await until(() => document.querySelectorAll('[data-testid="fxa-lane"] [data-testid="fxa-point"]').length === 2)
      const p1 = await lane()
      const v1 = await page.evaluate(c => (document.querySelector(c + '[data-testid="fxa-lane-value"]') || {}).textContent || '', G)
      const pt = await page.locator(G + '[data-testid="fxa-lane"] [data-testid="fxa-point"]').nth(1).boundingBox()
      await page.mouse.move(pt.x + pt.width / 2, pt.y + pt.height / 2)
      await page.mouse.down()
      await page.mouse.move(box.x + box.width * (20 / 30) - 2, box.y + box.height * 0.5, { steps: 4 })
      await page.mouse.up()
      const p2 = await lane()
      await page.mouse.click(box.x + box.width * 0.3, box.y + box.height * 0.9, { button: 'right' })
      const p3 = await lane()
      PL.step(armed.head === 'true' && /Ember · Drive/.test(armed.chip) && armed.color !== ''
        && JSON.stringify(p1) === '[[0,0.6],[15,0.75]]' && /^75% · 0:15\.0$/.test(v1) && JSON.stringify(p2) === '[[0,0.6],[20,0.5]]' && JSON.stringify(p3) === '[[0,0.6],[20,0.5,"smooth"]]',
        `AE automation: a lane row under the waveform in its effect's colour, armed on the waveform; click adds a snapped point with the plugin's own text, drag moves it, right-click on the curve makes it smooth ${JSON.stringify({ armed, p1, v1, p2, p3 })}`)
      // Undo / Redo of the page take lane edits one gesture at a time.
      await page.click(SH + '[data-testid="aud-undo-b"]')
      const u1 = await lane()
      await page.click(SH + '[data-testid="aud-redo-b"]')
      const r1 = await lane()
      PL.step(JSON.stringify(u1) === '[[0,0.6],[20,0.5]]' && JSON.stringify(r1) === '[[0,0.6],[20,0.5,"smooth"]]',
        `AE automation: Undo takes back the last lane gesture and Redo makes it again ${JSON.stringify({ u1, r1 })}`)
      // Over the waveform: the armed lane is edited on top of the sound (a click there adds a point, not a selection).
      const OA = SH + '[data-testid="fxa-over-area"]'
      const ov = await page.locator(OA).boundingBox()
      await page.mouse.click(ov.x + ov.width * 0.8, ov.y + ov.height * 0.1)
      await until(() => { const k = Object.keys(window.__storage || {}).find(x => /fxAutomation/.test(x)); const v = k && window.__storage[k]; const all = typeof v === 'string' ? JSON.parse(v) : v
        const row = all && Object.values(all)[0]; return row && row.lanes[0].points.length === 3 })
      const p4 = await lane()
      await PL.shot('audio-automation-1600')
      // Draw: a straight stroke from 2 s to 8 s keeps only its two ends.
      await page.click(G + '[data-testid="fxa-tool"] [data-id="draw"]')
      await page.mouse.move(box.x + box.width * (2 / 30), box.y + box.height * 0.8)
      await page.mouse.down()
      for (let i = 1; i <= 30; i++) await page.mouse.move(box.x + box.width * ((2 + 6 * i / 30) / 30), box.y + box.height * (0.8 - 0.6 * i / 30))
      await page.mouse.up()
      const p5 = await lane()
      await page.click(G + '[data-testid="fxa-tool"] [data-id="point"]')
      await page.keyboard.press('Escape')
      const disarmed = await page.evaluate(s => !document.querySelector(s + '[data-testid="fxa-over-area"]') && Boolean(document.querySelector(s + '[data-testid="fxa-over-curve"]')), SH)
      const drawn = p5 ? p5.filter(p => p[0] >= 1.9 && p[0] <= 8.1) : []
      PL.step(JSON.stringify(p4) === '[[0,0.6],[20,0.5,"smooth"],[24,0.9]]' && drawn.length === 2 && p5.length === 5 && disarmed,
        `AE automation: a click over the waveform adds to the armed lane; a drawn straight stroke keeps ${drawn.length} points; Esc ends editing on the waveform ${JSON.stringify({ p4, p5 })}`)
      // Apply and the read of the kept render send the lanes; the inspector counts them.
      await until(s => /1 lane/.test((document.querySelector(s + '[data-testid="aud-fx-lanes"]') || {}).textContent || ''), SH)
      const lanesText = await page.evaluate(s => document.querySelector(s + '[data-testid="aud-fx-lanes"]').textContent, SH)
      const rd = await last('/audio/effects/read')
      await page.click(SH + '[data-testid="aud-fx-apply"]')
      await until(() => window.__fx.calls.some(c => c.url === '/audio/effects/start' && c.body.automation && !c.body.preview))
      const st = await last('/audio/effects/start')
      PL.step(lanesText === '1 lane' && rd && JSON.stringify(rd.body.automation) === JSON.stringify(st.body.automation) && st.body.automation[0].param === 'drive' && st.body.automation[0].points.length === p5.length,
        `AE automation: the lane count shows in Effects and Apply (and the read of the kept render) send the lanes ${JSON.stringify(st && st.body.automation)}`)
      await state('done')
      // Preview: without IN-OUT, 15 s from the playhead, rendered alone and played looped; the button then stops it.
      await page.click(SH + '[data-testid="aud-fx-preview"]')
      await until(s => (document.querySelector(s + '[data-testid="aud-fx-preview"]') || {}).getAttribute?.('aria-pressed') === 'true', SH)
      const pv = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/start' && c.body.preview).slice(-1)[0] || null)
      const pvNote = await page.evaluate(s => (document.querySelector(s + '[data-testid="aud-fx-note"]') || {}).textContent || '', SH)
      await page.click(SH + '[data-testid="aud-fx-preview"]')
      const stopped = await until(s => (document.querySelector(s + '[data-testid="aud-fx-preview"]') || {}).getAttribute?.('aria-pressed') === 'false', SH)
      PL.step(pv && JSON.stringify(pv.body.preview) === '{"start":0,"end":15}' && pv.body.automation && /^Preview .*looping · loudness off$/.test(pvNote) && stopped,
        `AE preview: 0:00–0:15 from the playhead with the lanes, looped, then stopped ${JSON.stringify({ preview: pv && pv.body.preview, pvNote })}`)
      // Range, bend, box, pattern fill, repeat, copy / paste, remove.
      const laneObj = () => page.evaluate(() => { const k = Object.keys(window.__storage || {}).find(x => /fxAutomation/.test(x)); const v = k ? window.__storage[k] : null
        const row = v && Object.values(typeof v === 'string' ? JSON.parse(v) : v)[0]; return row ? row.lanes[0] : null })
      const lastAuto = () => page.evaluate(() => { const c = window.__fx.calls.filter(x => x.url === '/audio/effects/read' && x.body.automation).slice(-1)[0]; return c ? c.body.automation[0].points : null })
      await page.click(G + '[data-testid="fxa-lane-head"]')
      await until(c => !!document.querySelector(c + '[data-testid="fxa-range-max"]'), G)
      await page.fill(G + '[data-testid="fxa-range-max"]', '50')
      await page.keyboard.press('Enter')
      await until(() => { const k = Object.keys(window.__storage || {}).find(x => /fxAutomation/.test(x)); const v = k && window.__storage[k]; const all = typeof v === 'string' ? JSON.parse(v) : v
        return all && Object.values(all)[0].lanes[0].max === 0.5 })
      await until(() => window.__fx.calls.some(x => x.url === '/audio/effects/read' && x.body.automation && x.body.automation[0].points[0][1] === 0.3))
      const scaled = await lastAuto()
      PL.step(scaled && scaled[0][1] === 0.3 && scaled.every(p => p[1] <= 0.5), `AE automation: a lane's range (0–50 %) scales what the engine gets ${JSON.stringify(scaled)}`)
      // Bend the 2 s -> 8 s stretch up: the point turns into a curve; the engine gets straight steps, never "curve".
      const bend = page.locator(G + '[data-testid="fxa-lane"] [data-testid="fxa-bend"]').nth(1)  // the 2 s -> 8 s stretch (the first is 0 -> 2 s)
      const bb = await bend.boundingBox()
      await page.mouse.move(bb.x + bb.width / 2, bb.y + bb.height / 2)
      await page.mouse.down()
      await page.mouse.move(bb.x + bb.width / 2, bb.y + bb.height / 2 - 12, { steps: 3 })
      await page.mouse.up()
      const bent = (await laneObj()).points.find(p => p[0] === 8)
      await until(() => { const c = window.__fx.calls.filter(x => x.url === '/audio/effects/read' && x.body.automation).slice(-1)[0]; return c && c.body.automation[0].points.length > 10 })
      const baked = await lastAuto()
      PL.step(bent && bent[2] === 'curve' && bent[3] < 0 && baked.length > 10 && !JSON.stringify(baked).includes('curve') && baked.filter(p => p[0] > 2 && p[0] < 8).every(p => p[1] > 0.1 + (p[0] - 2) / 6 * 0.3 - 0.001),
        `AE automation: dragging the middle handle bends the stretch; the engine gets it as straight steps above the old line ${JSON.stringify({ bent, steps: baked.length })}`)
      // Select tool: a box over 10–14 s and 20–80 %, then a sine fill at 1 s: four smooth cycles inside the box.
      await page.click(G + '[data-testid="fxa-tool"] [data-id="select"]')
      let lb = await page.locator(LA).boundingBox()
      await page.mouse.move(lb.x + lb.width * (10 / 30), lb.y + lb.height * 0.2)
      await page.mouse.down()
      await page.mouse.move(lb.x + lb.width * (14 / 30), lb.y + lb.height * 0.8, { steps: 5 })
      await page.mouse.up()
      await until(c => /0:10\.0–0:14\.0/.test((document.querySelector(c + '[data-testid="fxa-sel-text"]') || {}).textContent || ''), G)
      await page.click(G + '[data-testid="fxa-fill"] [data-id="sine"]')
      const filled = (await laneObj()).points.filter(p => p[0] >= 10 && p[0] <= 14)
      PL.step(filled.length === 9 && filled.every((p, i) => p[1] === (i % 2 ? 0.8 : 0.2)) && filled.slice(1).every(p => p[2] === 'smooth') && filled[2][0] === 11,
        `AE automation: a box and Fill · Sine put four smooth cycles inside it ${JSON.stringify(filled)}`)
      // Ctrl+B repeats the stretch right after itself and moves on (Ctrl+D is the host's); Ctrl+C then Ctrl+V lays it at the playhead (0:00).
      await page.keyboard.press('Control+b')
      await until(c => /0:14\.0–0:18\.0/.test((document.querySelector(c + '[data-testid="fxa-sel-text"]') || {}).textContent || ''), G)
      const rep = (await laneObj()).points.filter(p => p[0] > 14 && p[0] <= 18)
      await page.keyboard.press('Control+c')
      await page.keyboard.press('Control+v')
      await until(c => /0:00\.0–0:04\.0/.test((document.querySelector(c + '[data-testid="fxa-sel-text"]') || {}).textContent || ''), G)
      const pasted = (await laneObj()).points.filter(p => p[0] >= 0 && p[0] <= 4)
      await page.keyboard.press('Delete')
      const removed = (await laneObj()).points.filter(p => p[0] > 0 && p[0] < 4)
      await page.click(SH + '[data-testid="aud-undo-b"]')
      const back = (await laneObj()).points.filter(p => p[0] >= 0 && p[0] <= 4)
      PL.step(rep.length === 8 && rep[1][0] === 15 && pasted.length === 9 && pasted[0][1] === 0.2 && removed.length === 0 && back.length === 9,
        `AE automation: Ctrl+B repeats after itself, Ctrl+C / Ctrl+V lay it at the playhead, Delete removes the stretch, Undo brings it back ${JSON.stringify({ rep: rep.length, pasted: pasted.length, removed: removed.length, back: back.length })}`)
      await PL.shot('audio-automation-tools-1600')
      // Live: a lane edit renders by itself after a short quiet (no Apply), and the Hear row says when it is in.
      await page.click(G + '[data-testid="fxa-tool"] [data-id="point"]')
      const startsBefore = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/start').length)
      const lb2 = await page.locator(LA).boundingBox()
      await page.mouse.click(lb2.x + lb2.width * (27 / 30), lb2.y + lb2.height * 0.3)
      const autoStart = await until(n => window.__fx.calls.filter(c => c.url === '/audio/effects/start').length > n, startsBefore, 8000)
      const autoBody = await last('/audio/effects/start')
      const upToDate = await until(s => /Up to date/.test((document.querySelector(s + '[data-testid="aud-fx-hear-state"]') || {}).textContent || ''), SH, 12000)
      PL.step(autoStart && autoBody && !autoBody.body.preview && autoBody.body.automation && autoBody.body.automation[0].points.some(p => Math.abs(p[0] - 27) < 0.6) && upToDate,
        `AE live: a lane edit renders by itself (no Apply) and the Hear row says Up to date when it is in ${JSON.stringify({ autoStart, upToDate, points: autoBody && autoBody.body.automation && autoBody.body.automation[0].points.length })}`)
      // The rack: a card per stage (built-in or VST3), its values, a lane button per knob, Save into the chain.
      await page.keyboard.press('Escape')
      await page.click(G + '[data-testid="fxa-rack"]')
      const RK = G + '[data-testid="fxr-row"] '
      await until(c => document.querySelectorAll(c + '[data-testid="fxr-knob"]').length >= 3, RK)
      const rk1 = await page.evaluate(c => ({ cards: document.querySelectorAll(c + '[data-testid="fxr-card"]').length, kind: (document.querySelector(c + '[data-testid="fxr-kind"]') || {}).textContent,
        knobs: [...document.querySelectorAll(c + '[data-testid="fxr-knob"]')].map(k => `${k.dataset.param}=${k.querySelector('[data-testid="fxr-value"]').textContent}:${k.querySelector('[data-testid="fxr-lane"]').getAttribute('aria-pressed')}`) }), RK)
      PL.step(rk1.cards === 1 && rk1.kind === 'VST3' && rk1.knobs.join(' ') === 'stage_mix=100%:false drive=60%:true mode=Clean:false',
        `AE rack: a card per stage says VST3 or Built-in and shows Mix and the knobs with their values; Drive's lane button is lit ${JSON.stringify(rk1)}`)
      const lanesBefore = await page.evaluate(c => document.querySelectorAll(c + '[data-testid="fxa-lane"]').length, G)
      await page.click(RK + '[data-testid="fxr-knob"][data-param="mode"] [data-testid="fxr-lane"]')
      await until((c, n) => document.querySelectorAll(c + '[data-testid="fxa-lane"]').length === n + 1, G, 5000)
      const rk2 = await page.evaluate(c => ({ chip: (document.querySelector(c + '[data-testid="fxa-over-chip"]') || {}).textContent || '', lit: document.querySelector(c + '[data-testid="fxr-knob"][data-param="mode"] [data-testid="fxr-lane"]').getAttribute('aria-pressed') }), SH)
      PL.step(rk2.lit === 'true' && /Mode/.test(rk2.chip), `AE rack: a knob's lane button makes its lane and opens it on the waveform ${JSON.stringify({ lanesBefore, ...rk2 })}`)
      await page.keyboard.press('Escape')
      await page.locator(RK + '[data-testid="fxr-knob"][data-param="mode"] input[type=range]').fill('0.5')
      await until(c => /1 moved/.test((document.querySelector(c + '[data-testid="fxr-moved"]') || {}).textContent || ''), RK)
      const rk3 = await page.evaluate(c => document.querySelector(c + '[data-testid="fxr-knob"][data-param="mode"] [data-testid="fxr-value"]').textContent, RK)
      const savesBefore = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/chain/save').length)
      await page.click(RK + '[data-testid="fxr-save"]')
      await until(n => window.__fx.calls.filter(c => c.url === '/audio/effects/chain/save').length > n, savesBefore)
      const sv2 = await last('/audio/effects/chain/save')
      await until(c => !document.querySelector(c + '[data-testid="fxr-save"]'), RK)
      PL.step(rk3 === 'Warm' && sv2 && sv2.body.replace === true && sv2.body.base && sv2.body.base.name === sv2.body.name && JSON.stringify(sv2.body.stages) === '[{"keep":0,"knobs":{"mode":0.5}}]',
        `AE rack: a moved knob shows its value at once and Save writes only it into the chain, keeping the rest ${JSON.stringify({ rk3, body: sv2 && sv2.body })}`)
      await PL.shot('audio-automation-rack-1600')
      await page.click(G + '[data-testid="fxa-rack"]')
      await page.click(G + '[data-testid="fxa-lane"][data-param="mode"] [data-testid="fxa-lane-remove"]')
      await page.keyboard.press('Escape')
      await page.click(G + '[data-testid="fxa-tool"] [data-id="point"]')
      await page.selectOption(SH + '[data-testid="aud-fx-chain"] select', 'warm-master')

      // A chain edited between the list and Apply: refused, the reason shown, the list read again.
      await page.selectOption(SH + '[data-testid="aud-fx-chain"] select', 'warm-master')
      await until(s => /warm-master/.test((document.querySelector(s + '[data-testid="aud-fx-about"]') || {}).textContent || ''), SH)
      const readsBefore = await page.evaluate(() => window.__fx.calls.filter(c => c.url === '/audio/effects/read').length)
      await page.evaluate(() => { window.__fx.changed = true })
      await page.click(SH + '[data-testid="aud-fx-apply"]')
      await noteIs(/changed since it was listed/)
      const reread = await until(n => window.__fx.calls.filter(c => c.url === '/audio/effects/read').length > n, readsBefore)
      const r6 = await read()
      PL.step(reread && r6.state === 'none' && /changed since it was listed/.test(r6.note), `AE: a chain edited after the list is refused and read again (${r6.note})`)

      // Agent parity: the bridge's effects action = the buttons (choose, then apply at a loudness in one call).
      const send = (action, payload) => page.evaluate(([action, payload]) => {
        const M = window.__fake.music, lastState = M.states[M.states.length - 1], ws = [...M.windows], win = ws[ws.length - 1]
        const id = 'act_' + Math.random().toString(16).slice(2).padEnd(32, '0').slice(0, 32)
        window.__fake.musicActions = window.__fake.musicActions || { queue: [], acks: [] }
        window.__fake.musicActions.queue.push({ schema: 'studio.music-ui-action/1', window_id: win, action_id: id, action, payload, context_epoch: lastState.context_epoch, created_at: Date.now() / 1000 })
        if (!window.__fake.musicActionsHooked) { window.__fake.musicActionsHooked = true; const prev = window.fakeRest
          window.fakeRest = async (url, opts = {}) => { const A = window.__fake.musicActions
            if (url === '/music/bridge/actions') return { ok: true, actions: A.queue.splice(0) }
            if (url === '/music/bridge/ack') { A.acks.push(opts.body); return { ok: true } }
            return prev(url, opts) } }
        return id
      }, [action, payload])
      const ack = id => page.waitForFunction(i => (window.__fake.musicActions.acks || []).some(a => a.action_id === i), id, { timeout: 9000 }).then(() => page.evaluate(i => window.__fake.musicActions.acks.find(a => a.action_id === i).ack, id)).catch(() => null)
      const a1 = await ack(await send('effects', { do: 'apply', chain: 'warm-master', loudness: '-16' }))
      const s7 = await last('/audio/effects/start')
      await state('done')
      const a2 = await ack(await send('effects', { do: 'chain', chain: 'no-such-chain' }))
      PL.step(a1 && a1.ok && s7 && s7.body.chain === 'warm-master' && s7.body.loudness === 'target' && s7.body.target_lufs === -16 && a2 && !a2.ok,
        `AE agent parity: effects {do: apply, chain, loudness: -16} = choose + Apply (${JSON.stringify(s7 && { chain: s7.body.chain, loudness: s7.body.loudness, target: s7.body.target_lufs })}); an unknown chain is refused`)

      // A refused read (here the folder): the reason stays on the disabled Apply, never an endless "reading".
      await page.evaluate(() => { window.__fx.refuse = true })
      await page.selectOption(SH + '[data-testid="aud-fx-chain"] select', 'big-room')
      await until(s => { const e = document.querySelector(s + '[data-testid="aud-insp-effects"]'); return e && e.dataset.ready === 'refused' }, SH)
      const r9 = await read()
      PL.step(r9.apply && r9.apply.off && r9.note === 'Folder not approved.', `AE: a refused read names its reason and Apply stays disabled (${r9.note})`)
      await page.evaluate(() => { window.__fx.refuse = false })

      // Not ready: Apply stays in place, disabled with its reason in words, reachable by Tab.
      await page.evaluate(() => { window.__fx.ready = false })
      await page.selectOption(SH + '[data-testid="aud-fx-chain"] select', 'warm-master')
      await until(s => { const e = document.querySelector(s + '[data-testid="aud-insp-effects"]'); return e && e.dataset.ready === 'pack_missing' }, SH)
      const r8 = await read()
      PL.step(r8.apply && r8.apply.off && r8.apply.focusable && /not installed/.test(r8.reason) && /not ready/.test(r8.engine),
        `AE: a missing node pack: Apply disabled in place and reachable, the reason in words (${r8.reason})`)
      await PL.shot('audio-effects-not-ready-1600')
    }
  }
  await page.evaluate(() => { window.__fake.unanalysed = false; if (window.__storage) delete window.__storage['filmSuite.audio.mode'] })
  PL.frame = null
  await page.setViewportSize({ width: 1600, height: 1000 })
}