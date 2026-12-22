'use strict'
module.exports = PL => async () => {
  const page = PL.page
  const first = 'prj_' + '1'.repeat(32)
  const second = 'prj_' + '2'.repeat(32)
  const notice = '[data-testid="fim-saved-jobs-notice"]'
  const generate = '[data-testid="fim-generate"]'
  const text = 'Some saved pictures cannot be shown'
  PL.frame = null; PL.shootLive = false; PL.modelMode = 'ready'; PL.v2Mode = 'v2'; PL.liveMode = null; PL.pushEvents = false
  await page.setViewportSize({ width: 1600, height: 900 })
  await page.evaluate(() => { window.__storage = { 'filmSuite.page.module': 'image' } })
  await PL.install('full', { keepChooser: true, session: null, before: () => {
    const projects = ['North pier', 'South pier'].map((name, i) => ({
      project_id: 'prj_' + String(i + 1).repeat(32), name, available: true, revision: 1, approved_roots: []
    }))
    const S = window.__fake
    S.savedJobsMode = 'pending'
    S.savedJobsReads = 0
    const jobs = Array.from({ length: 20 }, (_, i) => ({ image_producer_job_id: 'imgjob_' + i.toString(16).padStart(32, '0'),
      reason_code: 'workflow-pin-unknown', reason: 'made with a workflow this version does not know', created_at: 1 }))
    const one = { total: 1, jobs: jobs.slice(0, 1) }
    const prev = window.fakeRest
    window.fakeRest = async (url, opts = {}) => {
      if (url === '/projects/recent') return { projects }
      if (url === '/projects/open-recent') {
        const project = projects.find(p => p.project_id === opts.body.project_id)
        const withNotice = project === projects[0] && S.savedJobsMode !== 'clear' && S.savedJobsMode !== 'held'
        return { project, shoot: { revision: 1, state: {} },
          ...(withNotice ? { modules: { image: { state: 'available', unreadable_jobs: one } } } : {}) }
      }
      const answer = await prev(url, opts)
      if (url !== '/jobs/list' || opts.body.owner_scope !== 'film_owner:' + projects[0].project_id) return answer
      if (S.savedJobsMode === 'pending') return { ...answer, sources: { ...answer.sources, image: 'unavailable' } }
      if (S.savedJobsMode === 'held') return new Promise(done => { S.releaseSavedJobs = () => done(answer) })
      S.savedJobsReads += 1
      return S.savedJobsMode === 'clear' ? answer : { ...answer, image_unreadable: { total: 21, jobs } }
    }
  } })
  const open = async (name, id) => {
    await page.locator('[data-testid="project-recent"]').filter({ hasText: name }).click({ timeout: 8000 })
    await page.waitForFunction(id => window.__shootContext.get()?.project?.project_id === id, id, { timeout: 8000 })
    await page.fill('[data-slot="image"] textarea[aria-label="Prompt"]', 'The pier at dawn')
    await page.waitForSelector(`${generate}:not([disabled]):not([aria-disabled="true"])`, { timeout: 8000 })
  }
  const switchTo = async (name, id) => {
    await page.click('[data-testid="film-suite-project"]')
    await page.click('[data-testid="project-menu-all"]')
    await open(name, id)
  }
  const checkNotice = async () => page.evaluate(([sel, gen, text]) => {
    const items = document.querySelectorAll(sel), el = items[0], btn = document.querySelector(gen)
    if (!el || !btn) return { count: items.length }
    const rect = el.getBoundingClientRect(), range = document.createRange()
    range.selectNodeContents(el)
    return { count: items.length, exact: el.textContent === text && el.title.includes('kept unchanged'), status: el.getAttribute('role') === 'status', lines: range.getClientRects().length,
      fits: el.clientWidth === el.scrollWidth && rect.height > 0 && rect.x >= 0 && rect.right <= innerWidth && rect.bottom <= innerHeight,
      enabled: !btn.disabled && btn.getAttribute('aria-disabled') !== 'true' }
  }, [notice, generate, text])
  const setList = async mode => {
    const seen = await page.evaluate(mode => { const s = window.__fake; s.savedJobsMode = mode; return s.savedJobsReads }, mode)
    await page.waitForFunction(n => window.__fake.savedJobsReads > n, seen, { timeout: 8000 })
  }

  await open('North pier', first)
  const opening = await checkNotice()
  const good = x => x.count === 1 && x.exact && x.status && x.lines === 1 && x.fits && x.enabled
  await PL.shot('image-saved-jobs-wide-1600')
  const promptToggle = page.locator('[data-testid="fim-prompt"] .fw-sec-h')
  await promptToggle.click()
  const folded = await checkNotice()
  await promptToggle.click()
  await page.setViewportSize({ width: 560, height: 900 })
  await page.waitForSelector('[data-testid="fw-sheet-btn-controls"]', { timeout: 8000 })
  const narrow = await checkNotice()
  await PL.shot('image-saved-jobs-narrow-560')
  await setList('capped')
  await setList('clear')
  const recovered = await page.waitForSelector(notice, { state: 'detached', timeout: 3000 }).then(() => true, () => false)
  const recoveredEnabled = await page.locator(`${generate}:not([aria-disabled="true"])`).isEnabled()
  await setList('capped')
  const capped = await page.waitForSelector(notice, { timeout: 3000 }).then(checkNotice, () => ({}))
  await switchTo('South pier', second)
  const switched = await page.locator(notice).count()
  // Opened again with nothing set aside, before any new jobs read answers: the list kept from the earlier opening
  // must not bring the line back.
  await page.evaluate(() => { window.__fake.savedJobsMode = 'held' })
  await switchTo('North pier', first)
  const reopened = await page.locator(notice).count()
  await page.evaluate(() => { const s = window.__fake; s.savedJobsMode = 'clear'; if (s.releaseSavedJobs) s.releaseSavedJobs() })
  PL.step(good(opening) && good(folded) && good(narrow) && good(capped) && recovered && recoveredEnabled && switched === 0 && reopened === 0,
    'Image saved jobs: one quiet line, no exact total when capped, Generate available; clears on recovery, switch and reopening ' +
    JSON.stringify({ opening, folded, narrow, capped, recovered, recoveredEnabled, switched, reopened }))
}
