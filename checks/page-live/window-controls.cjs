'use strict'
// Film Suite page-live section WindowControls (lane 1.2.6, issue #18; run alone with --only WindowControls).
// Since Hermes 1.0 (Hermes commit 5e1cbec2d6) the new Hermes look (<html data-shell="portal">) draws minimise /
// maximise / close itself on Windows and Linux: a fixed 138 x 48 px block [data-window-controls] at the top right,
// OVER the page. Hermes publishes that state on <html> (apps/desktop/src/app/shell/use-touch-titlebar.ts 72-117):
// the attribute data-window-controls-end and the variables --window-controls-right / --window-native-top; the block's
// place is portal-shell.css 84-96 (top = --portal-workspace-inset-top + 1px, right = --portal-workspace-inset-end
// + 1px, height = --portal-chat-bar-height; 0.375rem / 0.375rem / 3rem in tokens/space.css). The harness is a
// stand-in Hermes that draws no window buttons, so this section plays them exactly so and measures, on every frame
// page (Start, Script, Audio, Image, Video, Cut, Deliver) at 2560, 1456, 1100 and 800 px and in the 496 px split tile:
// - new look (data-shell=portal + data-window-controls-end + the variables + the block): no visible Continuo
//   control (button, [role=tab], a[href], input, select) has its centre under the block (elementFromPoint at the
//   centre returns the control or its child), and making room loses none: every control the person reaches without
//   the attribute (scrolling its scroller where it has one) is still reached (not clipped by a narrower bar, not
//   pushed out of a page that does not scroll)
// - classic: Hermes also sets data-window-controls-end there whenever the window has caption buttons
//   (use-touch-titlebar.ts 100-105 does not look at the shell), but draws them in its own 34 px band, so the page
//   must not move: the layout box of every control with only data-window-controls-end (no data-shell), and after
//   the attributes are removed again, equals the box measured before anything was set.
// Waits are conditions only (the page tab, the page's own part, boxes stable over two frames).
const { FRAME_FAKE, frameData, scriptViews, seedScript } = require('../lib/frame-fake.cjs')
module.exports = PL => async () => {
  const page = PL.page
  const at = 'WindowControls'
  const PROJECT = { project_id: 'prj_' + '7'.repeat(32), name: 'Harbour film', revision: 1, approved_roots: ['C:/music'], shoot: { revision: 1, state: {} } }
  const views = scriptViews(PROJECT.name)
  const fix = frameData()
  const WIDTHS = [[2560, 1392], [1456, 900], [1100, 800], [800, 790], [496, 790, true]]
  const SH = '[data-slot="shoot"] '
  const PAGES = [
    ['script', '[data-slot="script"] [data-testid="script-page"] .cm-content'],
    ['music', SH + '[data-side="music"]:not([hidden]) [data-testid="aud-toolrow"]'],
    ['image', '[data-slot="image"] [data-image-workbench="true"]'],
    ['shoot', SH + '[data-side="shoot"]:not([hidden]) [data-testid="fsh"]'],
    ['timeline', '[data-slot="timeline"] [data-testid="tl"]'],
    ['deliver', '[data-testid="tl-deliver"]'],
    ['start', '[data-testid="project-start"] [data-testid="start-actions"]']
  ]
  const NAME = { start: 'Start', script: 'Script', music: 'Audio', image: 'Image', shoot: 'Video', timeline: 'Cut', deliver: 'Deliver' }

  // Hermes' state, as installTitlebarBandProperty + installShellAttribute leave it with the renderer-drawn cluster.
  const hermes = look => page.evaluate(look => {
    const root = document.documentElement
    root.removeAttribute('data-window-controls-end'); delete root.dataset.shell
    root.style.removeProperty('--window-controls-right'); root.style.removeProperty('--window-native-top')
    const old = document.querySelector('body > [data-window-controls]'); if (old) old.remove()
    if (look === 'none') return
    root.setAttribute('data-window-controls-end', '')
    root.style.setProperty('--window-controls-right', 'calc(3 * 2.875rem + 0.375rem + 1px)') // WINDOW_CONTROLS_RESERVE_CSS
    root.style.setProperty('--window-native-top', '2.125rem') // WINDOW_CONTROLS_TOP_CSS
    if (look !== 'portal') return
    root.dataset.shell = 'portal'
    const b = document.createElement('div'); b.setAttribute('data-window-controls', '')
    b.style.cssText = 'position:fixed;top:7px;right:7px;width:138px;height:48px;z-index:1600;pointer-events:auto;background:rgba(255,45,85,.35);outline:1px solid #ff2d55'
    for (const l of ['Minimize', 'Maximize', 'Close']) { const x = document.createElement('button'); x.type = 'button'; x.setAttribute('aria-label', l); x.style.cssText = 'width:46px;height:48px;border:0;background:transparent'; b.appendChild(x) }
    document.body.appendChild(b)
  }, look)

  // Every visible control of the suite page: its box, whether its centre is under the block, and whether the person
  // can reach it (scrolled into view where it sits in a scroller, its centre then reaches it with the block left out;
  // every scroll position is put back afterwards).
  const controls = () => page.evaluate(() => {
    const root = document.querySelector('[data-testid="film-suite-page"]'); if (!root) return null
    const blk = document.querySelector('body > [data-window-controls]'), w = blk && blk.getBoundingClientRect()
    const list = [...root.querySelectorAll('button, [role=tab], a[href], input, select')].filter(e => e.getClientRects().length && !e.closest('[hidden]') && getComputedStyle(e).visibility !== 'hidden')
    const rows = list.map((e, i) => {
      const r = e.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2
      const under = Boolean(w && r.width && r.height && cx >= w.left && cx <= w.right && cy >= w.top && cy <= w.bottom)
      const hit = under ? document.elementFromPoint(cx, cy) : null
      return { id: e.getAttribute('data-testid') || e.getAttribute('aria-label') || e.textContent.trim().slice(0, 24) || e.tagName + i, box: [r.left, r.top, r.width, r.height].map(v => Math.round(v * 10) / 10), covered: under && !(hit && (hit === e || e.contains(hit))) }
    })
    const scrolled = [document.scrollingElement, ...document.querySelectorAll('*')].filter(n => n && (n.scrollTop || n.scrollLeft)).map(n => [n, n.scrollTop, n.scrollLeft])
    list.forEach((e, i) => {
      e.scrollIntoView({ block: 'nearest', inline: 'nearest' })
      const r = e.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2
      const top = cx >= 0 && cy >= 0 && cx < innerWidth && cy < innerHeight ? document.elementsFromPoint(cx, cy).find(n => !n.closest('body > [data-window-controls]')) : null
      rows[i].reach = Boolean(top && (top === e || e.contains(top)))
      if (!rows[i].reach) rows[i].by = top ? (top.getAttribute('data-testid') || String(top.className || top.tagName).slice(0, 40)) : 'outside'
    })
    for (const n of document.querySelectorAll('*')) if (n.scrollTop || n.scrollLeft) { n.scrollTop = 0; n.scrollLeft = 0 }
    for (const [n, t, l] of scrolled) { n.scrollTop = t; n.scrollLeft = l }
    return rows
  })
  // Boxes stable over two animation frames (a page that reacts to the attribute re-renders first).
  const stable = () => page.waitForFunction(() => new Promise(done => {
    const snap = () => JSON.stringify([...document.querySelectorAll('[data-testid="film-suite-page"] button, [data-testid="film-suite-page"] [role=tab]')].map(e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height] }))
    const a = snap(); requestAnimationFrame(() => requestAnimationFrame(() => done(a === snap())))
  }), null, { timeout: 8000, polling: 50 }).catch(() => {})
  const go = async (id, sel) => {
    if (id !== 'start' && await page.locator('[data-testid="project-start"]').count()) { await page.keyboard.press('Escape'); await page.waitForSelector('[data-testid="project-start"]', { state: 'detached', timeout: 4000 }).catch(() => {}) }
    await page.click(`[data-testid="frame-bar"] [data-testid="frame-page-${id}"]`)
    await page.waitForFunction(id => (document.querySelector('[data-testid="film-suite-page"]') || { dataset: {} }).dataset.page === id, id, { timeout: 6000 }).catch(() => {})
    await page.waitForSelector(sel, { timeout: 15000 }).catch(() => {})
    // Deliver's check writes its state into its header, and the header's text names that control here: measure once it answered.
    await page.waitForFunction(() => { const v = document.querySelector('[data-testid="tl-deliver-check-value"]'); return !v || v.textContent !== 'checking' }, null, { timeout: 8000 }).catch(() => {})
    await stable()
  }

  // One project for every page: a script (the imported fixture), the sample cut, Image, Video, and a song on Audio.
  // The 496 px split tile is mounted like the harness' "Open in split" (a stand-in chat at its left), so the tile's
  // top right IS the window's top right here: the worst case of a tile at the window's right edge.
  const boot = async ([w, h, tile]) => {
    PL.frame = tile ? { w, h } : null
    await page.setViewportSize({ width: tile ? w + 960 : w, height: h })
    await page.evaluate(() => { for (const k of Object.keys(window.__storage || {})) delete window.__storage[k]; window.__storage['filmSuite.page.module'] = 'image'; window.__storage['filmSuite.page.jobsOpen'] = false })
    PL.shootLive = true
    PL.savedStorage = { 'filmSuite.page.module': 'image', 'filmSuite.page.jobsOpen': false }
    const PROBE = () => { const base = window.fakeRest; window.fakeRest = (url, opts = {}) => url === '/media/probe' && /long-song\.wav$/.test(String((opts.body || {}).path || '')) ? Promise.resolve({ path: opts.body.path, bytes: 5760044, kind: 'audio', seconds: 30, samples: 1440000, sample_rate: 48000, channels: 2, codec: 'pcm_s16le' }) : base(url, opts) }
    await PL.install('full', { before: [seedScript({ ...fix, views, timeline: fix.booth, script: { [PROJECT.project_id]: { revision: 1, view: views.imported } } }), FRAME_FAKE, PROBE] })
    await page.evaluate(p => { window.__shootContext.set({ kind: 'project', project: p, contextEpoch: 126 }) }, PROJECT)
    await page.waitForSelector('[data-testid="frame-bar"]', { timeout: 8000 }).catch(() => {})
    await go('music', SH + '[data-testid="fmu"]')
    await page.evaluate(() => { window.__fake.unanalysed = true; window.hermesDesktop.selectPaths = async () => ['C:/music/long-song.wav'] })
    await require('./audio-edit-open-song.cjs')(page, SH)
    await page.waitForSelector(SH + '[data-testid="aud-toolrow"]', { timeout: 15000 }).catch(() => {})
    PL.step(await page.locator(SH + '[data-testid="aud-toolrow"]').count() === 1, `${at} ${w}${tile ? ' tile' : ''}: a project is open on every page (script, sample cut, a song on Audio)`)
  }

  const table = {}
  for (const size of WIDTHS) {
    const [w, , tile] = size, vw = tile ? w + 960 : w
    await boot(size)
    for (const [id, sel] of PAGES) {
      await go(id, sel)
      const tag = `${NAME[id]} ${w}${tile ? ' tile' : ''}`
      const ready = await page.locator(sel).count()
      await hermes('none'); await stable()
      const before = await controls()
      // New look: the stand-in block over the page's top right.
      await hermes('portal'); await stable()
      const now = await controls()
      const blk = await page.evaluate(() => { const r = document.querySelector('body > [data-window-controls]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height].map(Math.round) })
      const covered = (now || []).filter(c => c.covered).map(c => c.id)
      table[tag] = covered
      PL.step(ready > 0 && now && now.length > 0 && JSON.stringify(blk) === JSON.stringify([vw - 145, 7, 138, 48]) && covered.length === 0,
        `${at} ${tag} new look: no Continuo control under Hermes' window buttons (block ${JSON.stringify(blk)}, ${now && now.length} controls) covered ${JSON.stringify(covered)}`)
      // Making room loses nothing: every control the person reaches without the attribute (scrolling where the page
      // scrolls) is still reached in the new look (not clipped by a narrower bar, not pushed out of a fixed page).
      const ids = list => new Set((list || []).filter(c => c.reach).map(c => c.id))
      // In the split tile in the window's corner the whole page starts below the buttons (data-wc-room=below), so it has
      // the height a tile that much shorter has: compare with that tile (same width, the block's bottom less height).
      let ref = before
      if (tile) {
        await hermes('none'); await page.evaluate(d => { document.getElementById('page').style.height = (parseFloat(document.getElementById('page').style.height) - d) + 'px' }, 55)
        await stable(); ref = await controls()
        await page.evaluate(d => { document.getElementById('page').style.height = (parseFloat(document.getElementById('page').style.height) + d) + 'px' }, 55)
        await hermes('portal'); await stable()
      }
      const lost = [...ids(ref)].filter(x => !ids(now).has(x))
      PL.step(before && before.length > 0 && lost.length === 0, `${at} ${tag} new look: every control reached without the window buttons is still reached with them (${ids(before).size}) lost ${JSON.stringify(lost.map(x => [x, ((before || []).find(c => c.id === x) || {}).box, ((now || []).find(c => c.id === x) || {}).box, ((now || []).find(c => c.id === x) || {}).by]))}`)
      // No subtitle binding in this opening: keep the reopen notice and its whole button accessible.
      if (id === 'deliver') {
        const dismiss = (now || []).find(c => c.id === 'tl-edit-note-dismiss')
        PL.step(dismiss && dismiss.reach && (dismiss.box[0] + dismiss.box[2] <= blk[0] || dismiss.box[1] >= blk[1] + blk[3]),
          `${at} ${tag} new look: notice dismiss reachable and clear of window buttons ${JSON.stringify(dismiss || null)}`)
        await PL.shot(`wc-deliver-${w}`)
      }
      if (id === 'start') await PL.shot(`wc-start-${w}`)
      if (['timeline', 'image', 'script', 'music'].includes(id) && (w === 2560 || w === 1100)) await PL.shot(`wc-${id}-${w}`)
      // Classic: the attribute alone (no data-shell) and then nothing at all leave every box where it was.
      await hermes('classic'); await stable()
      const classic = await controls()
      await hermes('none'); await stable()
      const after = await controls()
      const moved = (cur) => (before || []).map((c, i) => cur && cur[i] && cur[i].id === c.id && JSON.stringify(cur[i].box) === JSON.stringify(c.box) ? null : [c.id, c.box, cur && cur[i] && cur[i].box]).filter(Boolean)
      const m1 = moved(classic), m2 = moved(after)
      PL.step(before && before.length > 0 && classic.length === before.length && after.length === before.length && m1.length === 0 && m2.length === 0,
        `${at} ${tag} classic: every control (${before && before.length}) keeps its box with data-window-controls-end alone and after it is gone ${JSON.stringify({ classic: m1.slice(0, 4), after: m2.slice(0, 4) })}`)
      if (id === 'deliver') {
        await hermes('portal'); await stable()
        const note = page.locator('[data-testid="tl-edit-note"]')
        const clear = await note.evaluate(n => {
          const p = document.querySelector('[data-testid="tl-deliver"]')
          const text = n.querySelector('.tlv-htext')
          const head = p && p.querySelector('.tldp-cuthead')
          const viewer = p && p.querySelector('.tldp-viewer')
          const box = n.getBoundingClientRect()
          return head && viewer && text && text.textContent.includes('reopen the project') && text.scrollWidth <= text.clientWidth && text.scrollHeight <= text.clientHeight && box.top >= head.getBoundingClientRect().bottom && box.bottom <= viewer.getBoundingClientRect().top
        })
        const clicked = await note.locator('[data-testid="tl-edit-note-dismiss"]').click({ timeout: 2000 }).then(() => true, () => false)
        await stable()
        PL.step(clear && clicked && await note.count() === 0 && await page.locator(sel).isVisible(), `${at} ${tag} readable notice between cut header and viewer dismisses without leaving the page`)
        await hermes('none')
      }
    }
  }
  // Keep the five pointer checks above. A focused notice button must not start playback.
  for (const [w, key] of [[1456, 'Enter'], [1100, 'Space']]) {
    await boot(WIDTHS.find(size => size[0] === w))
    const sel = '[data-testid="tl-deliver"]'
    await go('deliver', sel)
    await hermes('portal'); await stable()
    const sheet = page.locator(sel)
    const name = sheet.locator('[data-testid="tl-deliver-name"]')
    await name.fill('Harbour')
    await name.press('Space'); await name.press('k')
    const prior = await sheet.evaluateHandle(s => ({ s, q: s.querySelector('.tldq'), input: s.querySelector('[data-testid="tl-deliver-name"]'), viewer: s.querySelector('.tldp-viewer').getBoundingClientRect().top }))
    await page.locator('[data-testid="tl-edit-note-dismiss"]').press(key)
    await stable()
    const kept = await prior.evaluate(({ s, q, input, viewer }) => s.isConnected && q.isConnected && input.isConnected && input.value === 'Harbour k' && s.querySelector('.tldp-viewer').getBoundingClientRect().top < viewer)
    await prior.dispose()
    const play = await sheet.locator('[data-testid="tl-deliver-play"]').getAttribute('aria-label')
    PL.step(kept && await page.locator('[data-testid="tl-edit-note"]').count() === 0 && await sheet.isVisible() && play === 'Play', `${at} Deliver ${w}: ${key} dismisses the notice, preserves Name and queue, and leaves playback stopped (${play})`)
    await hermes('none')
  }
  console.log('WINDOW CONTROLS TABLE ' + JSON.stringify(table))
  await hermes('none')
  PL.frame = null
  PL.shootLive = false
}