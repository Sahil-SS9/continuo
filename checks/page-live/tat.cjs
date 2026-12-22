'use strict'
// Film Suite page-live section TAT (--only Tat): the targeted adjustment tool on the Tone Curve and
// the Color Mixer, the Mixer's All view, and the agent action targeted_adjust. Runs after the R3
// set-up on its own synthetic 600 x 400 picture with flat patches of known values (no private
// pictures in checks): grey 60, grey 200, orange (255, 150, 0) and red (204, 51, 51) on #777.
module.exports = PL => async ({ IM }) => {
  const q = s => IM + s
  const P = PL.page
  await P.setViewportSize({ width: 1920, height: 1080 })
  await PL.install('full')
  await P.waitForSelector(q('[data-testid="fim-model"][data-source="catalog"]'), { timeout: 8000 }).catch(() => {})
  const tb64 = await P.evaluate(() => {
    const c = document.createElement('canvas'); c.width = 600; c.height = 400; const g = c.getContext('2d')
    g.fillStyle = '#777'; g.fillRect(0, 0, 600, 400)
    for (const [x, col] of [[40, 'rgb(60,60,60)'], [160, 'rgb(200,200,200)'], [280, 'rgb(255,150,0)'], [400, 'rgb(204,51,51)']]) { g.fillStyle = col; g.fillRect(x, 40, 100, 100) }
    const data = c.toDataURL('image/png').split(',')[1]; window.__fake.editPicture = { mime_type: 'image/png', width: 600, height: 400, data_base64: data }; return data
  })
  const tsha = require('crypto').createHash('sha256').update(Buffer.from(tb64, 'base64')).digest('hex')
  await P.fill(q('textarea[aria-label="Prompt"]'), 'flat patches')
  await P.click(q('[data-testid="fim-generate"]'))
  await P.waitForFunction(s => { const i = document.querySelector(s + '[data-testid="image-result"] img'); return i && i.naturalWidth === 600 }, IM, { timeout: 15000 }).catch(() => {})
  await P.click(q('[data-ws="edit"]')); await P.click(q('[data-testid="fw-emode-adjust"]')).catch(() => {})
  await P.waitForFunction(([s, h]) => { const o = document.querySelector(s + '[data-testid="fw-layer-original"]'); return o && o.dataset.sha === h }, [IM, tsha], { timeout: 6000 }).catch(() => {})
  await P.click(q('[data-testid="fw-zoom-fit"]')).catch(() => {})
  await P.click(q('[data-testid="fw-dock-tab-controls"]')).catch(() => {}) /* w4-image: one inspector; History is a tab beside Properties, read in place */
  await P.waitForTimeout(400)
  const focus = () => P.locator(q('[data-testid="fim-stage"]')).focus()
  const key = async k => { await focus(); await P.keyboard.press(k); await P.waitForTimeout(150) }
  const st = () => P.evaluate(() => (window.__fake.bridge.state || {}).develop || null)
  const groupsOf = d => JSON.stringify(['light', 'color', 'mixer', 'grading', 'curve', 'detail', 'effects'].map(g => d && d[g]))
  const agent = (action, payload = {}) => P.evaluate(async ([action, payload]) => {
    const B = window.__fake.bridge
    const id = 'act_' + Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, '0')).join('')
    const now = Date.now() / 1000
    B.pending.push({ schema: 'studio.image-ui-action/1', action_id: id, window_id: B.window, action, payload, expected_revision: B.revision, context_key: B.state.context_key, created_at: now, expires_at: now + 30 })
    for (let i = 0; i < 200; i += 1) { if (B.acks[id]) return B.acks[id]; await new Promise(r => setTimeout(r, 50)) }
    return null
  }, [action, payload])
  // Picture px -> screen (the picture is shown at fit; one picture px is `s` CSS px).
  const geo = () => P.evaluate(s => { const r = document.querySelector(s + '[data-testid="image-result"]').getBoundingClientRect(); return { x: r.left, y: r.top, s: r.width / 600 } }, IM)
  let G = await geo()
  const at = (x, y) => [G.x + (x + 0.5) * G.s, G.y + (y + 0.5) * G.s]
  const devPx = (x, y) => P.evaluate(([s, x, y]) => { const c = document.createElement('canvas'); c.width = 600; c.height = 400; const g = c.getContext('2d'); g.drawImage(document.querySelector(s + '[data-testid="fw-dev-canvas"]'), 0, 0); return [...g.getImageData(x, y, 1, 1).data.slice(0, 3)] }, [IM, x, y])
  const waitState = (fn, arg) => P.waitForFunction(([src, arg]) => { const d = (window.__fake.bridge.state || {}).develop; return Boolean(d) && new Function('d', 'arg', 'return (' + src + ')(d, arg)')(d, arg) }, [fn.toString(), arg], { timeout: 4000 }).catch(() => {})
  await agent('reset_develop'); await P.waitForTimeout(700)
  const tatAt0 = (await st() || { history: { at: -1 } }).history.at

  // ---- 1. Tone Curve: the target button, the hover marker, drags, history, Esc, the agent ----
  const curveBtn = q('[data-testid="fw-dev-tat-curve"]')
  await P.evaluate(s => { const e = document.querySelector(s + '[data-testid="fw-dev-curve"]'); if (e) e.scrollIntoView({ block: 'start' }) }, IM)
  const b0 = await P.evaluate(s => {
    const b = document.querySelector(s + '[data-testid="fw-dev-tat-curve"]'), h = b && b.closest('.fw-sec-hw')
    if (!b) return null
    const r = b.getBoundingClientRect(), others = [...h.querySelectorAll('.fw-sec-act .fw-btn, .fw-sec-t, .fw-sec-sum, .fw-sec-chev')].filter(e => e !== b && e.getClientRects().length).map(e => e.getBoundingClientRect())
    const overlap = others.filter(o => !(o.right <= r.left + 0.5 || o.left >= r.right - 0.5 || o.bottom <= r.top + 0.5 || o.top >= r.bottom - 0.5)).length
    return { w: Math.round(r.width), h: Math.round(r.height), title: b.title, label: b.getAttribute('aria-label'), pressed: b.getAttribute('aria-pressed'), overlap, icon: Boolean(b.querySelector('svg.fw-ic path')), inHead: r.top >= h.getBoundingClientRect().top - 0.5 && r.bottom <= h.getBoundingClientRect().bottom + 0.5 }
  }, IM)
  PL.step(Boolean(b0) && b0.w >= 24 && b0.h >= 24 && b0.title === 'Targeted adjustment (Ctrl+Alt+Shift+T)' && b0.pressed === 'false' && b0.overlap === 0 && b0.icon && b0.inHead,
    'TAT Tone Curve header has a target button (icon, >= 24 px, tooltip names the action and Ctrl+Alt+Shift+T, no overlap in the header) ' + JSON.stringify(b0))
  await P.click(curveBtn, { timeout: 3000 }).catch(() => {})
  await P.waitForTimeout(150)
  const on1 = await P.evaluate(s => ({ pressed: (document.querySelector(s + '[data-testid="fw-dev-tat-curve"]') || { getAttribute: () => null }).getAttribute('aria-pressed'), mask: (document.querySelector(s + '[data-testid="fw-ants"]') || { dataset: {} }).dataset.mask }), IM)
  // Hover: the marker sits at the pixel's curve input (RGB: Rec. 709 luma of what enters the curve).
  const mark = () => P.evaluate(s => {
    const g = document.querySelector(s + '[data-testid="fw-dev-curve-tat"]'), plot = document.querySelector(s + '[data-testid="fw-dev-curve-plot"]')
    if (!g || !plot || g.style.display === 'none' || !g.dataset.input) return null
    const l = g.querySelector('line').getBoundingClientRect(), p = plot.getBoundingClientRect(), read = document.querySelector(s + '[data-testid="fw-dev-curve-tat-read"]')
    return { input: Number(g.dataset.input), geo: Math.round(((l.left + l.width / 2) - p.left) / p.width * 255 * 100) / 100, read: read ? read.textContent : '' }
  }, IM)
  const hoverAt = async (x, y, expect) => {
    await P.mouse.move(...at(x, y), { steps: 3 })
    await P.waitForFunction(([s, e]) => { const g = document.querySelector(s + '[data-testid="fw-dev-curve-tat"]'); return g && g.dataset.input && Math.abs(Number(g.dataset.input) - e) <= 1 }, [IM, expect], { timeout: 3000 }).catch(() => {})
    return mark()
  }
  const hA = await hoverAt(90, 90, 60), hB = await hoverAt(210, 90, 200)
  const hR = await hoverAt(450, 90, 0.2126 * 204 + 0.7152 * 51 + 0.0722 * 51)
  await P.evaluate(s => document.querySelector(s + '[data-testid="fw-dev-curve-points"]').scrollIntoView({ block: 'center' }), IM)
  await P.waitForTimeout(150); await hoverAt(210, 90, 200)
  await PL.shot('tat-1920-curve-hover')
  const hG = await hoverAt(300, 300, 119)
  const cur = await P.evaluate(s => document.querySelector(s + '[data-testid="fw-edit-hit"]').style.cursor, IM)
  const near = (m, v) => Boolean(m) && Math.abs(m.input - v) <= 1 && Math.abs(m.geo - v) <= 1
  PL.step(on1.pressed === 'true' && on1.mask === 'tat-curve' && /^url\("data:image\/svg/.test(cur) && near(hA, 60) && near(hB, 200) && near(hG, 119) && near(hR, 83.5) && /^60 → 60$/.test(hA.read),
    'TAT hover: the curve graph marks the input of the pixel under the pointer (grey 60, 200, 119; red 204/51/51 = luma 83.5) within 1/255, by value and by its drawn x; readout in -> out; the stage shows the target cursor ' + JSON.stringify({ on1, cur: cur.slice(0, 30), hA, hB, hG, hR }))
  // Drag up 40 px on the grey-60 patch: exactly one point at input 60/255, output 100/255; one History row.
  // The page reports its state 300 ms after the last change, so a pointer that stalls in mid-drag gets a value on the way
  // reported too: read only once nothing new came for longer than that.
  const settled = () => P.evaluate(async () => {
    const now = () => JSON.stringify((window.__fake.bridge.state || {}).develop || null)
    for (let i = 0, last = now(); i < 12; i += 1) { await new Promise(r => setTimeout(r, 700)); const next = now(); if (next === last) return; last = next }
  })
  const dragUp = async (x, y, px) => { await P.mouse.move(...at(x, y)); await P.mouse.down(); const [sx, sy] = at(x, y); for (let k = 1; k <= 8; k++) await P.mouse.move(sx, sy - px * k / 8); await P.mouse.up(); await settled() }
  const h1 = await st()
  await dragUp(90, 90, 40)
  await waitState((d, n) => d.curve && d.curve.master.length === 3 && d.history.at === n, h1.history.at + 1)
  const s1 = await st(), pA1 = await devPx(90, 90)
  const pt1 = s1 && s1.curve.master[1]
  const lab = d => d.history.steps[d.history.at - d.history.first].label
  PL.step(s1 && s1.curve.master.length === 3 && Math.abs(pt1[0] * 255 - 60) <= 1 && Math.abs(pt1[1] * 255 - 100) <= 1 && s1.history.at === h1.history.at + 1 && lab(s1) === 'Point Curve' && Math.abs(pA1[0] - 100) <= 2 && pA1[0] === pA1[2],
    'TAT drag up 40 px on grey 60 adds exactly one point at input 60 (output 100: up is brighter, 1 px = 1/255), one "Point Curve" History row, the patch renders 60 -> 100 ' + JSON.stringify({ master: s1 && s1.curve.master, at: [h1.history.at, s1 && s1.history.at], pA1 }))
  const uiDev = groupsOf(s1)
  // A second drag near that point (same patch, other pixel) moves it instead of adding one.
  await dragUp(120, 120, 20)
  await waitState((d, n) => d.history.at === n, s1.history.at + 1)
  const s2 = await st(), pt2 = s2 && s2.curve.master[1]
  PL.step(s2 && s2.curve.master.length === 3 && Math.abs(pt2[0] - pt1[0]) < 1e-9 && Math.abs(pt2[1] * 255 - 120) <= 1 && s2.history.at === s1.history.at + 1,
    'TAT a second drag near the point moves it (still 3 points, same input, output 100 -> 120), one more row ' + JSON.stringify({ master: s2 && s2.curve.master }))
  // Esc ends the tool; one undo restores the state before the second drag.
  await key('Escape')
  const off1 = await P.evaluate(s => ({ pressed: (document.querySelector(s + '[data-testid="fw-dev-tat-curve"]') || { getAttribute: () => null }).getAttribute('aria-pressed'), mask: (document.querySelector(s + '[data-testid="fw-ants"]') || { dataset: {} }).dataset.mask, marker: (document.querySelector(s + '[data-testid="fw-dev-curve-tat"]') || { style: {} }).style.display }), IM)
  await key('Control+z')
  await waitState((d, n) => d.history.at === n, s2.history.at - 1)
  const s3 = await st()
  PL.step(off1.pressed === 'false' && off1.mask === '' && off1.marker === 'none' && s3 && groupsOf(s3) === uiDev && s3.history.at === s1.history.at,
    'TAT Esc ends the tool (button off, stage back, marker hidden); one Ctrl+Z restores the state before the drag ' + JSON.stringify({ off1, master: s3 && s3.curve.master }))
  // The button and Ctrl+Alt+Shift+T toggle it; the agent at the same spot and amount gives the same develop values.
  await key('Control+Alt+Shift+KeyT')
  const pressedOf = id => P.evaluate(([s, id]) => (document.querySelector(s + `[data-testid="${id}"]`) || { getAttribute: () => null }).getAttribute('aria-pressed'), [IM, id])
  const kOn = await pressedOf('fw-dev-tat-curve')
  await P.click(curveBtn, { timeout: 3000 }).catch(() => {})
  const kOff = await pressedOf('fw-dev-tat-curve')
  await key('Control+z')
  await waitState((d, n) => d.history.at === n, h1.history.at)
  await P.waitForTimeout(700)
  const a1 = await agent('targeted_adjust', { group: 'curve', x: 90.5 / 600, y: 90.5 / 400, amount: 40 })
  await waitState((d, n) => d.history.at === n, h1.history.at + 1)
  const s4 = await st()
  PL.step(kOn === 'true' && kOff === 'false' && a1 && a1.ok && a1.applied.changed === true && a1.applied.added === true && Math.abs(a1.applied.input * 255 - 60) <= 1 && s4 && groupsOf(s4) === uiDev && lab(s4) === 'Point Curve (Hermes)',
    'TAT Ctrl+Alt+Shift+T and the button toggle the tool; agent targeted_adjust {curve, x, y, amount 40} at the same spot deep-equals the UI drag, one "Point Curve (Hermes)" row ' + JSON.stringify({ kOn, kOff, a1: a1 && (a1.applied || a1.reason_code), same: s4 && groupsOf(s4) === uiDev }))
  await P.waitForTimeout(700)
  const a2 = await agent('targeted_adjust', { group: 'curve', x: 0.75, y: 0.75, amount: -30, channel: 'blue' })
  await waitState((d, n) => d.history.at === n, h1.history.at + 2)
  const s5 = await st()
  PL.step(a2 && a2.ok && a2.applied.channel === 'blue' && s5 && s5.curve.blue.length === 3 && s5.curve.blue[1][0] * 255 > 125 && Math.abs(s5.curve.blue[1][0] - a2.applied.input) < 1e-4 && Math.abs((s5.curve.blue[1][0] - s5.curve.blue[1][1]) * 255 - 30) <= 0.6 && JSON.stringify(s5.curve.master) === JSON.stringify(s4.curve.master),
    'TAT agent on the Blue channel at grey 119 reads the input after the RGB curve (lifted above 125) and lowers that point by 30/255; RGB stays ' + JSON.stringify({ blue: s5 && s5.curve.blue }))
  await P.waitForTimeout(700)
  await agent('edit_history_jump', { at: tatAt0 }); await P.waitForTimeout(700)

  // ---- 2. Color Mixer: the same tool moves the shown property of the pixel's two bands by their weights ----
  // Orange (255, 150, 0) lies between the Orange (30 deg) and Yellow (60 deg) centres, near Orange: the
  // mixer's raised cosine (OkLCh hue) gives Yellow about 0.08 (scratch oklab.py: 0.078 before the tone map).
  await P.evaluate(s => document.querySelector(s + '[data-testid="fw-dev-mixer"]').scrollIntoView({ block: 'start' }), IM)
  await P.click(q('[data-testid="fw-dev-mixer-tabs"] button:nth-child(2)'), { timeout: 3000 }).catch(() => {})
  await P.click(q('[data-testid="fw-dev-tat-mixer"]'), { timeout: 3000 }).catch(() => {})
  await P.waitForTimeout(150)
  G = await geo()
  const marks = () => P.evaluate(s => [...document.querySelectorAll(s + '[data-testid="fw-dev-mixer"] .fw-devrow[data-tat]')].map(r => [r.dataset.control, Number(r.dataset.tat)]), IM)
  const hoverMix = async (x, y) => { await P.mouse.move(...at(x, y), { steps: 3 }); await P.waitForFunction(s => document.querySelectorAll(s + '[data-testid="fw-dev-mixer"] .fw-devrow[data-tat]').length > 0, IM, { timeout: 3000 }).catch(() => {}); return marks() }
  const mb = await P.evaluate(s => { const b = document.querySelector(s + '[data-testid="fw-dev-tat-mixer"]'); return b ? { pressed: b.getAttribute('aria-pressed'), title: b.title, w: Math.round(b.getBoundingClientRect().width) } : null }, IM)
  const mkO = await hoverMix(330, 90)
  await P.evaluate(s => document.querySelector(s + '[data-testid="fw-dev-mixer"]').scrollIntoView({ block: 'center' }), IM)
  await P.waitForTimeout(200)
  // The marks as drawn: the ::after bar of each marked row (opacity = weight, at least 0.25 to stay visible).
  const bars = await P.evaluate(s => [...document.querySelectorAll(s + '[data-testid="fw-dev-mixer"] .fw-devrow[data-tat]')].map(r => { const a = getComputedStyle(r, '::after'), b = r.getBoundingClientRect(); return { id: r.dataset.control, op: Number(a.opacity), w: parseFloat(a.width), h: Math.round(parseFloat(a.height)), rowH: Math.round(b.height), shot: [Math.round(b.left - 8), Math.round(b.top + b.height / 2)] } }), IM)
  await PL.shot('tat-1920-mixer-hover')
  await P.mouse.move(...at(300, 300), { steps: 2 }); await P.waitForTimeout(250)
  const mkGrey = await marks()
  const wO = Object.fromEntries(mkO)
  PL.step(Boolean(mb) && mb.pressed === 'true' && mb.w >= 24 && /Saturation \(Ctrl\+Alt\+Shift\+H \/ S \/ L\)$/.test(mb.title) && mkO.length === 2 && wO.orangeSat > 0.8 && wO.yellowSat > 0.02 && wO.yellowSat < 0.16 && Math.abs(wO.orangeSat + wO.yellowSat - 1) < 0.002 && mkGrey.length === 0 &&
    bars.length === 2 && bars[0].id === 'orangeSat' && Math.abs(bars[0].op - wO.orangeSat) < 0.01 && bars[1].op === 0.25 && bars[0].w === 3 && bars[0].h >= bars[0].rowH - 4,
    'TAT Color Mixer: the header target button is on; hovering the orange patch marks only the Orange and Yellow rows with their mixer weights (summing to 1), a grey marks none; each marked row shows a 3 px accent bar as opaque as its weight ' + JSON.stringify({ mb, mkO, mkGrey, bars }))
  const m0 = await st()
  await dragUp(330, 90, 60)
  await waitState((d, n) => d.history.at === n, m0.history.at + 1)
  const m1 = await st()
  const movedM = Object.entries(m1.mixer).filter(([, v]) => v !== 0)
  PL.step(movedM.length === 2 && m1.mixer.orangeSat === Math.round(60 * wO.orangeSat) && m1.mixer.yellowSat === Math.round(60 * wO.yellowSat) && m1.mixer.orangeSat + m1.mixer.yellowSat === 60 && lab(m1) === 'Orange + Yellow Saturation' && m1.history.at === m0.history.at + 1,
    'TAT a 60 px drag up on orange moves only Orange and Yellow Saturation, each by 60 x its weight (one History row "Orange + Yellow Saturation") ' + JSON.stringify({ moved: movedM, label: lab(m1) }))
  const uiMix = groupsOf(m1)
  await key('Escape')
  const mOff = await P.evaluate(s => ({ pressed: (document.querySelector(s + '[data-testid="fw-dev-tat-mixer"]') || { getAttribute: () => null }).getAttribute('aria-pressed'), rows: document.querySelectorAll(s + '[data-testid="fw-dev-mixer"] .fw-devrow[data-tat]').length }), IM)
  await key('Control+z')
  await waitState((d, n) => d.history.at === n, m0.history.at)
  const m2 = await st()
  await P.waitForTimeout(700)
  const am = await agent('targeted_adjust', { group: 'mixer', x: 330.5 / 600, y: 90.5 / 400, amount: 60, property: 'saturation' })
  await waitState((d, n) => d.history.at === n, m0.history.at + 1)
  const m3 = await st()
  PL.step(mOff.pressed === 'false' && mOff.rows === 0 && groupsOf(m2) === groupsOf(m0) && am && am.ok && am.applied.property === 'saturation' && am.applied.bands.map(b => b.band).join() === 'orange,yellow' && groupsOf(m3) === uiMix && lab(m3) === 'Orange + Yellow Saturation (Hermes)',
    'TAT Mixer: Esc ends the tool and clears the marks, one Ctrl+Z restores; agent targeted_adjust {mixer, saturation, amount 60} at the same spot deep-equals the UI drag ' + JSON.stringify({ mOff, am: am && (am.applied || am.reason_code) }))
  await P.waitForTimeout(700)
  const ag = await agent('targeted_adjust', { group: 'mixer', x: 0.5, y: 0.75, amount: 20 })
  await P.waitForTimeout(700)
  await agent('edit_history_jump', { at: tatAt0 }); await P.waitForTimeout(700)
  PL.step(ag && !ag.ok && ag.reason_code === 'image_targeted_refused', 'TAT Mixer agent on a neutral grey is refused (the mixer leaves greys alone) ' + JSON.stringify(ag && { code: ag.reason_code, message: ag.message }))

  // ---- 3. Color Mixer All: a fourth tab with every band of every property, each row with its reset ----
  await P.click(q('[data-testid="fw-dev-mixer-tabs"] button:nth-child(4)'), { timeout: 3000 }).catch(() => {})
  await P.waitForTimeout(200)
  await P.evaluate(s => document.querySelector(s + '[data-testid="fw-dev-mixer"]').scrollIntoView({ block: 'start' }), IM)
  const allv = () => P.evaluate(s => {
    const sec = document.querySelector(s + '[data-testid="fw-dev-mixer"]'), tabs = [...sec.querySelectorAll('[data-testid="fw-dev-mixer-tabs"] button')]
    const rows = [...sec.querySelectorAll('.fw-devrow[data-control]')], heads = [...sec.querySelectorAll('.fw-mix-head')]
    const lbl = rows.map(r => r.querySelector('.fw-lbl')), sr = sec.getBoundingClientRect()
    return { tabs: tabs.map(b => b.textContent + (b.getAttribute('aria-pressed') === 'true' ? '*' : '')).join(), tabH: Math.min(...tabs.map(b => Math.round(b.getBoundingClientRect().height))),
      rows: rows.length, ids: rows.map(r => r.dataset.control).join(), heads: heads.map(h => h.textContent).join(), headPx: heads.map(h => parseFloat(getComputedStyle(h).fontSize)),
      clipped: lbl.filter(l => l.scrollWidth > l.clientWidth + 0.5).map(l => l.textContent), lblPx: Math.min(...lbl.map(l => parseFloat(getComputedStyle(l).fontSize))),
      inside: rows.every(r => { const b = r.getBoundingClientRect(); return b.left >= sr.left - 0.5 && b.right <= sr.right + 0.5 }), minRowH: Math.min(...rows.map(r => Math.round(r.getBoundingClientRect().height))),
      sliders: sec.querySelectorAll('input[type=range]').length, gaps: rows.slice(1).every((r, i) => r.getBoundingClientRect().top >= rows[i].getBoundingClientRect().bottom - 0.5) }
  }, IM)
  const av = await allv()
  // Shot: the tabs just under the sticky histogram, so the first heading is in view (measured, not assumed).
  const shotView = await P.evaluate(s => {
    const tabs = document.querySelector(s + '[data-testid="fw-dev-mixer-tabs"]'), hist = document.querySelector(s + '.fw-dev-hist')
    let sc = tabs.parentElement; while (sc && !(sc.scrollHeight > sc.clientHeight + 1 && /(auto|scroll)/.test(getComputedStyle(sc).overflowY))) sc = sc.parentElement
    if (sc) sc.scrollTop += tabs.getBoundingClientRect().top - hist.getBoundingClientRect().bottom - 12
    const h = document.querySelector(s + '[data-testid="fw-dev-mixer-head-Hue"]').getBoundingClientRect()
    return { headTop: Math.round(h.top), histBottom: Math.round(hist.getBoundingClientRect().bottom), headLeft: Math.round(h.left), lblLeft: Math.round(document.querySelector(s + '[data-control="redHue"] .fw-lbl').getBoundingClientRect().left) }
  }, IM)
  await P.waitForTimeout(150)
  await PL.shot('tat-1920-mixer-all')
  const bandIds = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta']
  PL.step(av.tabs === 'Hue,Saturation,Luminance,All*' && av.tabH >= 24 && av.rows === 24 && av.ids === ['Hue', 'Sat', 'Lum'].flatMap(f => bandIds.map(b => b + f)).join() && av.heads === 'Hue,Saturation,Luminance' && av.headPx.every(x => x >= __typeFloor) &&
    av.clipped.length === 0 && av.lblPx >= __typeFloor && av.inside && av.minRowH >= 24 && av.sliders === 24 && av.gaps && shotView.headTop > shotView.histBottom && shotView.headLeft === shotView.lblLeft,
    'TAT Mixer All: a fourth tab (same tab component) shows all 24 rows grouped under Hue / Saturation / Luminance, labels unclipped and >= 12 px, rows >= 24 px inside the section, no overlap; headings align with the row labels ' + JSON.stringify({ ...av, ids: av.ids.length, shotView }))
  // Each row resets on a double-click of its label; a heading's double-click resets its eight; the section reset everything.
  await P.waitForTimeout(700)
  await agent('set_develop', { mixer: { blueLum: -30, greenHue: 20, redSat: 40, magentaSat: -10 } })
  await waitState(d => d.mixer.blueLum === -30)
  const r0 = await st()
  await P.dblclick(q('[data-control="blueLum"] .fw-lbl'), { timeout: 3000 }).catch(() => {})
  await waitState((d, n) => d.history.at === n, r0.history.at + 1)
  const r1 = await st()
  await P.dblclick(q('[data-testid="fw-dev-mixer-head-Sat"]'), { timeout: 3000 }).catch(() => {})
  await waitState((d, n) => d.history.at === n, r1.history.at + 1)
  const r2 = await st()
  await P.click(q('[data-testid="fw-dev-sec-reset-mixer"]'), { timeout: 3000 }).catch(() => {})
  await waitState((d, n) => d.history.at === n, r2.history.at + 1)
  const r3 = await st(), av3 = await allv()
  PL.step(r1.mixer.blueLum === 0 && r1.mixer.greenHue === 20 && lab(r1) === 'Blue Luminance' && r2.mixer.redSat === 0 && r2.mixer.magentaSat === 0 && r2.mixer.greenHue === 20 && lab(r2) === 'Reset Saturation' &&
    Object.values(r3.mixer).every(v => v === 0) && lab(r3) === 'Reset Color Mixer' && av3.tabs === 'Hue,Saturation,Luminance,All*',
    'TAT Mixer All: a row label double-click resets that band, the Saturation heading double-click resets its eight, the section reset still resets everything (one row each) ' + JSON.stringify({ r1: lab(r1), r2: lab(r2), r3: lab(r3) }))
  await P.click(q('[data-testid="fw-dev-mixer-tabs"] button:nth-child(1)'), { timeout: 3000 }).catch(() => {})
  await P.waitForTimeout(700)
  await agent('edit_history_jump', { at: tatAt0 }); await P.waitForTimeout(400)
}
