// The built page in a headless browser, with the real server and the viewer
// behind it: neurostats/_pages/, as the wheel carries it. With SITE=1, only the
// scenarios of `both`, on the site in both browsers; WHEEL is then the Pyodide
// wheel of neurostats.

import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { after, before, describe, test as run } from 'node:test'
import { fileURLToPath } from 'node:url'
import { BEHAVIOR, BRAIN, BROWSERS, SMALL, cell, colour, colours, go, idle, openSite, serveSite, step, viewed, write } from './page.js'

const at = p => fileURLToPath(new URL(p, import.meta.url))
const python = process.env.PYTHON ?? 'python'
const SITE = Boolean(process.env.SITE), browsers = {}
let browser, tmp, site

// `test` is for what needs the local app; `both` gives the scenario its `open`.
const test = SITE ? () => {} : run, shared = []
const both = (name, scenario) => SITE ? shared.push([name, scenario]) : run(name, t => scenario(t, open))

before(async () => {
  if (SITE) {
    tmp = mkdtempSync(join(tmpdir(), 'neurostats-site-'))
    site = await serveSite(tmp)
    for (const [name, launch] of Object.entries(BROWSERS)) browsers[name] = await launch()
    return
  }
  assert.ok(existsSync(at('../../neurostats/_pages/web/index.html')), 'run the build in viewer/ first')
  tmp = mkdtempSync(join(tmpdir(), 'neurostats-web-'))
  execFileSync(python, [at('study.py'), tmp])
  browsers.Chromium = browser = await BROWSERS.Chromium()
})
after(async () => { for (const b of Object.values(browsers)) await b.close(); site?.close(); rmSync(tmp, { recursive: true, force: true }) })

// A new app and a page on it.
async function open(t, { clock = false, env = {} } = {}) {
  const app = spawn(python, ['-m', 'neurostats', '--no-browser'], {
    cwd: tmp,
    env: { ...process.env, NEUROSTATS_WEB: at('../../neurostats/_pages/web'), NEUROSTATS_VIEWER: at('../../neurostats/_pages/viewer'), XDG_CACHE_HOME: join(tmp, 'cache'), ...env },
    stdio: ['ignore', 'pipe', 'inherit'],
  })
  const [link] = await createInterface(app.stdout)[Symbol.asyncIterator]().next().then(r => [r.value])
  const context = await browser.newContext({ viewport: { width: 1400, height: 1000 } }), page = await context.newPage(), errors = []
  t.after(async () => { await context.close(); app.kill('SIGINT'); assert.deepEqual(errors, []) })
  page.setDefaultTimeout(10000)
  page.on('pageerror', e => errors.push(e.message))
  if (clock) await page.clock.install()
  await page.goto(link)
  await page.waitForSelector('#connect:visible')
  return { page, app, link }
}
async function loaded(page) {
  await write(page, 1, BRAIN(20))
  await write(page, 2, BEHAVIOR(20))
  await write(page, 4, SMALL)
  await go(page, 4)
  assert.equal(await colours(page, 1, 2, 4), 'green green green')
}

test('through the popups: choose, run, look at the maps, export', async t => {
  const { page } = await open(t), size = async () => { const b = await page.locator('#dialog').boundingBox(); return [b.width, b.height] }
  await step(page, 1).locator('.pick').click()
  assert.deepEqual(await size(), [1060, 720])
  await page.fill('#root', join(tmp, 'mri'))
  await page.waitForSelector('#found.ok')
  assert.equal(await page.inputValue('#rule'), 'sub-<id>/sub-<id>_gm.nii.gz')
  assert.match(await page.textContent('#found'), /^12 images found/)
  await page.fill('#rule', '*/*_gm')
  await page.waitForSelector('#found.bad')
  assert.ok(await page.isDisabled('#done'))
  await page.fill('#rule', 'sub-<id>/*_gm')
  await page.waitForSelector('#found.ok')
  await page.fill('#mean', '1')
  await page.fill('#mean', '')
  await page.check('[name=keep][value=mask]')
  assert.deepEqual(await size(), [1060, 720])
  assert.ok(await page.isDisabled('#done'))
  await page.fill('#mask', 'mask.nii')
  assert.ok(await page.isEnabled('#mean') === false && await page.isEnabled('#done'))
  await page.check('[name=keep][value=mean]')
  await page.fill('#mean', '1')
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/brain.png` })
  // Enter in a field is Done, not Cancel.
  await page.press('#mean', 'Enter')
  await page.waitForFunction(() => !document.querySelector('#dialog').open)
  assert.equal(await page.inputValue('#t1'), `brain = ns.files.volume(\n    "${join(tmp, 'mri')}",\n    "sub-<id>/*_gm",\n    mean_above=1,\n)`)
  assert.equal(await page.textContent('#status'), 'Data chosen, not loaded')

  await step(page, 2).locator('.pick').click()
  await page.fill('#path', join(tmp, 'table.csv'))
  await page.waitForSelector('#more:not([hidden])')
  assert.equal(await page.textContent('#found b'), 'Pick the predictor.')
  assert.match(await page.textContent('#score option[value=age]'), /^age · 20 to 24 · 5 values$/)
  await page.selectOption('#score', 'score')
  await page.selectOption('#add', 'age')
  assert.match(await page.textContent('#confounds'), /^age · 20 to 24 · 5 values/)
  assert.equal(await page.textContent('#found'), '11 rows found11 of them have an image.')
  assert.deepEqual(await size(), [1060, 720])
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/behavior.png` })
  await page.click('#done')
  await page.waitForFunction(() => !document.querySelector('#dialog').open)

  await step(page, 4).locator('.pick').click()
  for (const name of ['bca', 'mean_test', 'glm']) {
    await page.check(`[name=method][value=${name}]`)
    assert.deepEqual(await size(), [1060, 720])
  }
  for (const name of ['fdr', 'fwe', 'tfce']) {
    await page.check(`[name=correction][value=${name}]`)
    assert.deepEqual(await size(), [1060, 720])
  }
  await page.fill('#n', '100')
  await page.check('#mean-confound')
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/analysis.png` })
  await page.click('#done')
  await page.waitForFunction(() => !document.querySelector('#dialog').open)
  assert.equal(await page.inputValue('#t4'), 'res = brain.glm(behavior, mean_as_confound=True).tfce(\n    n_perm=100,\n    seed=2809,\n)')
  assert.match(await step(page, 4).textContent(), /Runs brain data and behaviour first/)

  await go(page, 4)
  assert.equal(await page.textContent('#status'), 'Analysis done')
  assert.match(await step(page, 4).textContent(), /GLM \/ OLS, TFCE\. p = .*, p mean = /)
  await go(page, 3)
  assert.match(await step(page, 3).textContent(), /used 11 of 12 brain rows/)
  if (process.env.SHOTS) for (const m of ['script', 'steps', 'both']) { await page.click(`[data-m=${m}]`); await page.screenshot({ path: `${process.env.SHOTS}/${m}.png`, fullPage: true }) }

  const [zip] = await Promise.all([page.waitForEvent('download'), page.click('#export-results')])
  assert.equal(readFileSync(await zip.path()).subarray(0, 2).toString(), 'PK')
  const [script] = await Promise.all([page.waitForEvent('download'), page.click('#export-script')])
  const text = readFileSync(await script.path(), 'utf8')
  assert.ok(text.startsWith('import numpy as np\nimport neurostats as ns\n\n# %% Brain data\nbrain = '))
  assert.deepEqual(text.match(/# %% .*/g), ['# %% Brain data', '# %% Behaviour', '# %% Check data', '# %% Analysis', '# %% Visualise'])
  assert.ok(await page.isHidden('#note'))

  await go(page, 5)
  const frame = page.frameLocator('#vis')
  await frame.locator('#place').filter({ hasText: 'p FWE (TFCE)' }).waitFor()
  assert.equal(await frame.locator('#name').textContent(), 'glm · n = 11 · 1 confound · TFCE, 100 draws')
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/vis.png` })
  await page.click('#back')
  assert.equal(await step(page, 5).locator('.go').textContent(), 'Open')

  // The popup is filled in from the code, also when the code was typed.
  await write(page, 4, 'res = brain.bca(\n    behavior,\n    radius_mm=9,\n    n_perm=70,\n)')
  await step(page, 4).locator('.pick').click()
  await page.waitForSelector('#dialog[open]')
  assert.ok(await page.isChecked('[name=method][value=bca]'))
  assert.deepEqual([await page.inputValue('#radius'), await page.inputValue('#n'), await page.inputValue('#seed')], ['9', '70', '2809'])
})

both('the colours: undo, redo, edit and run', async (t, open) => {
  const { page } = await open(t)
  await loaded(page)
  await cell(page, 1).locator('[data-a=undo]').click()
  assert.equal(await colours(page, 1, 4), 'yellow green')
  await cell(page, 1).locator('[data-a=redo]').click()
  assert.equal(await colours(page, 1, 4), 'green green')
  await write(page, 1, `${BRAIN(20)} # a comment`)
  assert.equal(await colours(page, 1, 4), 'yellow green')
  assert.equal(await page.textContent('#status'), 'Changed since it ran')
  await write(page, 1, BRAIN(20))
  assert.equal(await colours(page, 1, 4), 'green green')
  await write(page, 1, BRAIN(20).replace('rng(1)', 'rng(5)'))
  await cell(page, 1).locator('[data-a=run]').click()
  await idle(page)
  assert.equal(await colours(page, 1, 2, 4), 'green green grey')
})

both('a changed part asks: both answers give their result', async (t, open) => {
  const { page } = await open(t)
  await loaded(page)
  const n = async () => /n = (\d+)/.exec(await cell(page, 4).locator('.out').textContent())[1]
  await write(page, 1, BRAIN(24))
  await write(page, 2, 'behavior = ns.Behavior(np.random.default_rng(2).standard_normal(len(brain.y) if hasattr(brain, "y") else brain.n))')
  await step(page, 4).locator('.go').click()
  assert.match(await page.textContent('#dialog h2'), /Brain data and Behaviour have changed/)
  await page.click('#dialog button:text("Cancel")')
  assert.equal(await colours(page, 1, 2, 4), 'yellow yellow green')

  await step(page, 4).locator('.go').click()
  await page.click('#dialog [value=old]')
  await page.waitForFunction(() => !document.querySelector('#dialog').open)
  await idle(page)
  assert.equal(await n(), '20')
  assert.equal(await colours(page, 1, 2, 4), 'yellow yellow green')

  await step(page, 4).locator('.go').click()
  await page.click('#dialog [value=new]')
  await page.waitForFunction(() => !document.querySelector('#dialog').open)
  await page.waitForFunction(() => document.querySelector('.cell[data-i="4"] .out').textContent.includes('n = 24'))
  await idle(page)
  assert.equal(await colours(page, 1, 2, 4), 'green green green')
})

both('changed My code: later parts turn yellow, and a rerun brings them all up to date', async (t, open) => {
  const { page } = await open(t)
  await write(page, 0, 'n = 20')
  await write(page, 1, BRAIN('n'))
  await write(page, 2, BEHAVIOR('n'))
  await write(page, 4, SMALL)
  await go(page, 4)
  assert.equal(await colours(page, 0, 1, 2, 4), 'green green green green')
  await write(page, 0, 'n = 22')
  assert.equal(await colours(page, 0, 1, 2, 4), 'yellow green green green')
  await step(page, 4).locator('.go').click()
  await page.click('#dialog [value=new]')
  await page.waitForFunction(() => document.querySelector('.cell[data-i="4"] .out').textContent.includes('n = 22'))
  await idle(page)
  assert.equal(await colours(page, 0, 1, 2, 4), 'green green green green')
})

both('a Done replaces code written by hand, and undo brings it back', async (t, open) => {
  const { page } = await open(t), mine = 'res = brain.glm(behavior).fwe(n_perm=my_own)'
  await write(page, 4, mine)
  await step(page, 4).locator('.face span', { hasText: 'Custom code' }).waitFor()
  await step(page, 4).locator('.pick').click()
  await page.waitForSelector('#dialog[open]')
  assert.match(await page.textContent('#dialog .note'), /Done will replace it/)
  await page.click('#done')
  await page.waitForFunction(() => !document.querySelector('#dialog').open)
  assert.match(await page.inputValue('#t4'), /tfce/)
  await step(page, 4).locator('[data-a=undo]').click()
  assert.equal(await page.inputValue('#t4'), mine)
})

both('the code of a part cannot write HTML into its popup', async (t, open) => {
  const { page } = await open(t), bad = JSON.stringify('"><img class="forged">')
  for (const [i, code] of [
    [1, `brain = ns.files.volume(\n    "mri",\n    "<id>.nii",\n    mean_above=${bad},\n)`],
    [4, `res = brain.bca(\n    behavior,\n    radius_mm=${bad},\n    n_perm=${bad},\n    seed=${bad},\n)`],
  ]) {
    await write(page, i, code)
    await step(page, i).locator('.pick').click()
    await page.waitForSelector('#dialog[open]')
    // Read as settings, not as custom code, whose popup shows none of it.
    assert.equal(await page.locator('#dialog .note', { hasText: 'Done will replace it' }).count(), 0)
    assert.equal(await page.locator('.forged').count(), 0)
    await page.click('#dialog [data-close]')
  }
})

both('a failed load is red, a failed analysis keeps its result', async (t, open) => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, 'res = 1 / 0')
  await go(page, 4)
  assert.equal(await colours(page, 1, 4), 'green yellow')
  assert.match(await step(page, 4).textContent(), /ZeroDivisionError: division by zero\. The result in memory is from the run before/)
  // An error that ends in a full stop, as the advice for too little memory does.
  await write(page, 4, `np.empty((2**25, 2**25))\n${SMALL}`)
  await go(page, 4)
  assert.match(await step(page, 4).textContent(), /(MemoryError: Unable to allocate .*\. The usual cause is too little memory|ValueError: array is too big.*\. The data are too large for the browser\. Install neurostats on your computer, or run it on a server)\. The result in memory is from the run before/)
  assert.ok(await page.isEnabled('#export-results'))
  await write(page, 1, 'raise OSError("no disk")')
  await go(page, 1)
  assert.equal(await colours(page, 1, 2, 4), 'red green grey')
  assert.match(await step(page, 1).textContent(), /OSError: no disk/)
  assert.match(await cell(page, 1).locator('.out').textContent(), /File "<Brain data>", line 1/)
})

const LONG = 'res = brain.glm(behavior).tfce(n_perm=10**6)'
test('a reload in the middle of a run', async t => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, LONG)
  await step(page, 4).locator('.go').click()
  await step(page, 4).locator('[data-a=stop]').waitFor()
  await page.waitForTimeout(600)
  await page.reload()
  await step(page, 4).locator('[data-a=stop]').click()
  assert.equal(await page.inputValue('#t4'), LONG)
  await idle(page)
  assert.equal(await colours(page, 1, 2, 4), 'green green yellow')
})

both('stop', async (t, open) => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, LONG)
  await step(page, 4).locator('.go').click()
  await step(page, 4).locator('progress').waitFor()
  await step(page, 4).locator('[data-a=stop]').click()
  await idle(page)
  assert.equal(await colours(page, 1, 2, 4), 'green green yellow')
  assert.match(await step(page, 4).textContent(), /Stopped\. The result in memory/)
  await write(page, 4, SMALL)
  assert.equal(await colour(page, 4), 'green')
  await go(page, 3)
  assert.equal(await colour(page, 3), 'green')
})

both('the bar of a run shows where the run was started', async (t, open) => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, LONG)
  await step(page, 4).locator('.go').click()
  await step(page, 4).locator('progress').waitFor()
  assert.equal(await cell(page, 4).locator('progress').count(), 0)
  await step(page, 4).locator('[data-a=stop]').click()
  await idle(page)
  await cell(page, 4).locator('[data-a=run]').click()
  await cell(page, 4).locator('progress').waitFor()
  assert.equal(await step(page, 4).locator('progress').count(), 0)
  await cell(page, 4).locator('[data-a=stop]').click()
  await idle(page)
  assert.equal(await page.locator('progress').count(), 0)
})

both('a click holds on while the page follows a run', async (t, open) => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, LONG)
  await step(page, 4).locator('.go').click()
  const bar = step(page, 4).locator('.bar'), press = async button => {
    await bar.waitFor()
    const before = await bar.textContent()
    await button.hover()
    await page.mouse.down()
    await page.waitForFunction(before => document.querySelector('#steps .bar').textContent !== before, before)
    await page.mouse.up()
  }
  for (const i of [1, 4]) {
    await press(step(page, i).locator('.pick'))
    await page.click('#dialog [data-close]')
  }
  await press(step(page, 4).locator('[data-a=stop]'))
  await idle(page)
  assert.match(await step(page, 4).textContent(), /Stopped/)
})

test('libraries: added ones run with every part, a wrong name is refused', async t => {
  const { page } = await open(t)
  await page.click('#libs')
  for (const l of ['nilearn', 'sklearn']) assert.ok(await page.isVisible(`#lib-list [value=${l}]`))
  await page.fill('#lib-new', 'os; print(1)')
  await page.click('#lib .b')
  assert.match(await page.textContent('#lib-bad'), /Write the name/)
  await page.fill('#lib-new', 'os.path as osp')
  await page.click('#lib .b')
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/lib.png` })
  await write(page, 0, 'osp.join("a", "b")')
  await cell(page, 0).locator('[data-a=run]').click()
  await idle(page)
  assert.equal(await cell(page, 0).locator('.out').textContent(), 'a/b')
})

test('the folder tree opens in the folder of the app and picks a relative path', async t => {
  const { page } = await open(t)
  await step(page, 1).locator('.pick').click()
  await page.click('[data-pick=root]')
  await page.click('#files [data-kind=folder][data-name=mri]')
  await page.locator('#where', { hasText: '/mri' }).waitFor()
  assert.equal(await page.locator('#files [data-kind=folder]').count(), 12)
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/tree.png` })
  await page.click('#files [value=here]')
  await page.waitForSelector('#found.ok')
  assert.equal(await page.inputValue('#root'), 'mri')
  // The list opens again where the field points.
  await page.click('[data-pick=root]')
  await page.locator('#where', { hasText: '/mri' }).waitFor()
  await page.click('#files [value=""]')
  assert.equal(await page.inputValue('#root'), 'mri')
})

// Steps up to a result with maps, and the number of blob: addresses in use.
async function mapped(page) {
  await page.evaluate(() => {
    window.live = new Set()
    const { createObjectURL: make, revokeObjectURL: drop } = URL
    URL.createObjectURL = blob => { const url = make(blob); window.live.add(url); return url }
    URL.revokeObjectURL = url => { window.live.delete(url); drop(url) }
  })
  await write(page, 1, 'brain = ns.files.volume("mri", "sub-<id>/sub-<id>_gm", mean_above=1)')
  await write(page, 2, 'behavior = ns.files.behavior("table.csv", id="id", score="score")')
  await write(page, 4, SMALL)
}
const live = page => page.evaluate(() => window.live.size)

test('the maps: opened again they stay as they are, a new view replaces them', async t => {
  const { page } = await open(t), asked = []
  page.on('request', r => { if (r.url().includes('/api/view/')) asked.push(r.url().split('/').pop()) })
  await mapped(page)
  await go(page, 5)
  await viewed(page)
  assert.deepEqual(asked, ['view.json', 'stat.nii.gz', 'fwe_p_fwe.nii.gz', 'fdr_q.nii.gz', 'background.nii.gz'])
  assert.equal(await live(page), 5)
  const frame = page.frameLocator('#vis')
  await frame.locator('#level').fill('0.5')
  await frame.locator('#level').press('Enter')
  await page.click('#back')
  await step(page, 5).locator('.go').click()
  await viewed(page)
  assert.equal(await frame.locator('#level').inputValue(), '0.5')
  assert.equal(asked.length, 5)

  // A new view of another result: its own maps, and no address of the last one is left.
  await page.click('#back')
  await write(page, 4, 'res = brain.glm(behavior).fdr()')
  await write(page, 5, 'res.view()')
  asked.length = 0
  await go(page, 4)
  await go(page, 5)
  await page.waitForFunction(() => window.live.size === 3)
  await viewed(page)
  assert.deepEqual(asked, ['view.json', 'stat.nii.gz', 'fdr_q.nii.gz'])
  assert.match(await frame.locator('#name').textContent(), /FDR$/)
})

test('Visualise code that makes no view stays on the steps', async t => {
  const { page } = await open(t)
  await mapped(page)
  await write(page, 5, 'print("no view")')
  await go(page, 5)
  await cell(page, 5).locator('.out', { hasText: 'no view' }).waitFor()
  assert.ok(await page.isVisible('#cols') && await page.isHidden('#vis') && await page.isHidden('#note'))
})

test('maps that cannot be read: an error, and the addresses are released', async t => {
  const { page } = await open(t)
  await mapped(page)
  await page.route('**/api/view/fdr_q.nii.gz', r => r.fulfill({ status: 404, json: { error: '<img src=x onerror=x>' } }))
  await step(page, 5).locator('.go').click()
  await page.waitForSelector('#note:visible')
  assert.equal(await page.textContent('#note'), '<img src=x onerror=x>')
  assert.ok(await page.isVisible('#cols') && await page.isHidden('#vis'))
  assert.equal(await live(page), 0)
  await page.unroute('**/api/view/fdr_q.nii.gz')
  await step(page, 5).locator('.go').click()
  await viewed(page)
  assert.ok(await page.isHidden('#note'))
})

// A page that waits for one of the maps of its view, until `release`.
async function held(t) {
  const { page, link } = await open(t)
  await mapped(page)
  let release
  const until = new Promise(done => { release = done })
  await page.route('**/api/view/fwe_p_fwe.nii.gz', async r => { await until; await r.continue() }, { times: 1 })
  const asked = page.waitForRequest('**/api/view/fwe_p_fwe.nii.gz')
  await step(page, 5).locator('.go').click()
  await asked
  await idle(page)
  return { page, link, release }
}

test('a run of another page while the maps load: this page follows it to its end', async t => {
  const { page, link, release } = await held(t), other = await page.context().newPage()
  await other.goto(link)
  await other.waitForSelector('#export-results:enabled')
  // Until the page no longer follows its own last run.
  await page.waitForTimeout(1000)
  await write(other, 0, 'import time\ntime.sleep(4)')
  await cell(other, 0).locator('[data-a=run]').click()
  await cell(other, 0).locator('[data-a=stop]').waitFor()
  let asked = 0
  page.on('request', r => { if (r.url().endsWith('/api/state')) asked++ })
  release()
  await viewed(page)
  await cell(page, 0).locator('[data-a=stop]').waitFor({ state: 'attached' })
  await idle(page)
  // One question each 0.7 s: the run is followed once.
  assert.ok(asked <= 8, `${asked} questions`)
})

test('a second click while the maps load waits for the same load', async t => {
  const { page, release } = await held(t), asked = []
  page.on('request', r => { if (r.url().includes('/api/view/')) asked.push(r.url().split('/').pop()) })
  assert.match(await step(page, 5).textContent(), /Loading the maps/)
  await step(page, 5).locator('.go').click()
  await page.waitForTimeout(300)
  release()
  await viewed(page)
  assert.deepEqual(asked, ['fdr_q.nii.gz', 'background.nii.gz'])
  assert.equal(await live(page), 5)
  assert.ok(!/Loading/.test(await step(page, 5).textContent()))
})

test('a new view while the maps load: the load is dropped', async t => {
  const { page, release } = await held(t)
  await write(page, 4, 'res = brain.glm(behavior).fdr()')
  await go(page, 4)
  await go(page, 5)
  await viewed(page)
  release()
  await page.waitForTimeout(500)
  assert.match(await page.frameLocator('#vis').locator('#name').textContent(), /FDR$/)
  assert.ok(await page.isHidden('#note'))
  assert.equal(await live(page), 4)
})

test('a new view from another page while the maps load: the new one is shown', async t => {
  const { page, link, release } = await held(t), other = await page.context().newPage()
  await other.goto(link)
  await other.waitForSelector('#export-results:enabled')
  await write(other, 4, 'res = brain.glm(behavior).fdr()')
  await go(other, 4)
  await go(other, 5)
  await viewed(other)
  release()
  await viewed(page)
  assert.match(await page.frameLocator('#vis').locator('#name').textContent(), /FDR$/)
  assert.ok(await page.isHidden('#note'))
  assert.equal(await live(page), 4)
})

test('the script, Libraries and Connect are there before the first answer', async t => {
  const { page } = await open(t), asked = []
  await write(page, 4, SMALL)
  await page.click('#libs')
  await page.check('#lib-list [value=scipy]')
  await page.waitForTimeout(400)
  page.on('request', r => asked.push(r.url()))
  await page.route('**/api/**', () => {})
  await page.reload()
  assert.equal(await page.inputValue('#t4'), SMALL)
  assert.match(await step(page, 4).textContent(), /Custom code/)
  assert.ok(await page.isVisible('#connect'))
  await page.click('#libs')
  assert.ok(await page.isChecked('#lib-list [value=scipy]'))
  assert.ok(!asked.some(u => /\/api\/script$|python\.js|worker\.js/.test(u)), asked.join(' '))
})

test('the page of a server: nothing is edited or saved before its script is there', async t => {
  const { page, link } = await open(t)
  await write(page, 0, 'here = 1')
  await page.waitForTimeout(400)
  let kept = { codes: ['there = 1', '', '', '', '', ''], imports: [] }, down = true
  const saved = []
  await page.route('**/api/state', r => down ? r.abort() : r.continue())
  await page.route('**/api/script', r => {
    if (down) return r.abort()
    if (r.request().method() === 'GET') return r.fulfill({ json: kept })
    saved.push(kept = r.request().postDataJSON())
    return r.fulfill({ json: {} })
  })
  // As Connect to server opens it, with the connection down.
  await page.goto(`${link}&banner=lab&back=${encodeURIComponent('http://127.0.0.1:1/disconnect?key=x')}`)
  assert.ok(await page.evaluate(() => document.querySelector('#box').inert))
  // The way out is there before the script.
  assert.equal(await page.textContent('#remote'), 'labDisconnectStop app')
  down = false
  await page.waitForFunction(() => !document.querySelector('#box').inert)
  assert.equal(await page.inputValue('#t0'), 'there = 1')
  assert.deepEqual(saved, [])
  await page.locator('#remote', { hasText: 'lab · neurostats' }).waitFor()
  await write(page, 0, 'there = 2')
  await page.waitForTimeout(400)
  assert.deepEqual(saved.map(s => s.codes[0]), ['there = 2'])
  // An edit that could not be saved is saved when the connection is back.
  down = true
  await write(page, 0, 'there = 3')
  await page.locator('#lost', { hasText: 'Connection lost' }).waitFor()
  down = false
  await page.waitForSelector('#lost', { state: 'hidden' })
  await page.waitForTimeout(400)
  assert.deepEqual(saved.map(s => s.codes[0]), ['there = 2', 'there = 3'])
  await page.reload()
  await page.waitForFunction(() => document.querySelector('#t0').value === 'there = 3')
  assert.ok(await page.isHidden('#connect'))

  // An app of this computer at the same address, in the same tab.
  await page.goto(link)
  await page.waitForSelector('#connect:visible')
  assert.equal(await page.inputValue('#t0'), 'here = 1')
  assert.ok(await page.isHidden('#remote'))
  assert.equal(saved.length, 2)
})

test('two apps at once keep their own scripts', async t => {
  const a = await open(t), b = await open(t), page = a.page
  await write(page, 0, 'a = 1')
  await page.waitForTimeout(400)
  await page.goto(b.link)
  assert.equal(await page.inputValue('#t0'), '')
  await write(page, 0, 'b = 1')
  await page.waitForTimeout(400)
  await page.goto(a.link)
  assert.equal(await page.inputValue('#t0'), 'a = 1')
  await page.goto(b.link)
  assert.equal(await page.inputValue('#t0'), 'b = 1')
})

test('a page left open asks for the state every 30 minutes', async t => {
  const { page } = await open(t, { clock: true })
  let n = 0
  page.on('request', r => { if (r.url().endsWith('/api/state')) n++ })
  await page.clock.runFor(29 * 60 * 1000)
  assert.equal(n, 0)
  await page.clock.runFor(2 * 60 * 1000)
  assert.equal(n, 1)
})

test('a link without the token says so', async t => {
  const { link } = await open(t), context = await browser.newContext(), page = await context.newPage()
  t.after(() => context.close())
  await page.goto(link.split('?')[0])
  await page.locator('#lost', { hasText: 'Open the link that the app printed' }).waitFor()
})

test('connect to a server: login, drop, disconnect, rejoin and stop', async t => {
  const ssh = join(tmp, 'ssh'), pids = join(tmp, 'pids')
  writeFileSync(ssh, `#!/bin/sh\nexec '${python}' '${at('fake_ssh.py')}' "$@"\n`)
  chmodSync(ssh, 0o700)
  const session = join(tmp, 'cache/neurostats/remote/session.json')
  t.after(() => { if (existsSync(session)) process.kill(JSON.parse(readFileSync(session)).pid) })
  const { page, link } = await open(t, { env: { NEUROSTATS_SSH: ssh, FAKE_SSH_PIDS: pids } }), local = link.split('?')[0]
  const login = async password => {
    await page.locator('#said', { hasText: "you@lab's password" }).waitFor()
    assert.equal(await page.getAttribute('#answer', 'type'), 'password')
    await page.fill('#answer', password)
    await page.press('#answer', 'Enter')
  }
  await page.click('#connect')
  await page.fill('#host', 'lab')
  await page.fill('#user', 'you')
  await page.fill('#python', python)
  await page.check('#save')
  await page.press('#host', 'Enter')
  if (process.env.SHOTS) { await page.waitForSelector('#answer'); await page.screenshot({ path: `${process.env.SHOTS}/connect.png` }) }
  await login('wrong')
  await page.locator('#said', { hasText: 'The login failed' }).waitFor()
  // A server with an old neurostats: the page says where to update and how.
  const old = join(tmp, 'old-python')
  const check = 'NEUROSTATS_CHECK ' + JSON.stringify({ python: '3.12.1', os: 'linux', neurostats: '0.3.1' })
  writeFileSync(old, `#!/bin/sh\ncase "$2" in *NEUROSTATS_CHECK*) echo '${check}'; exit 0;; esac\nexec '${python}' "$@"\n`)
  chmodSync(old, 0o700)
  await page.fill('#python', old)
  await page.click('#done')
  await login('secret')
  await page.locator('#said', { hasText: 'Update it on the server' }).waitFor()
  assert.match(await page.locator('#said pre').textContent(), /-m pip install -U "neurostats~=/)
  await page.fill('#python', python)
  await page.click('#done')
  await login('secret')
  await page.locator('#remote', { hasText: /^you@lab · neurostats \d/ }).waitFor()
  assert.notEqual(new URL(page.url()).origin + '/', local)
  assert.ok(await page.isHidden('#connect'))
  await loaded(page)
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/remote.png` })

  // The connection drops in the middle of a run: the run goes on, the local
  // page asks for the password, and the way back brings the result.
  await write(page, 0, 'import time\ntime.sleep(5)\nprint("slept")')
  await page.waitForTimeout(500)
  await cell(page, 0).locator('[data-a=run]').click()
  await page.waitForTimeout(800)
  process.kill(+readFileSync(pids, 'utf8').trim().split('\n').pop(), 'SIGKILL')
  await page.locator('#lost', { hasText: 'Connection lost, the app is still running' }).waitFor()
  await page.click('#lost a')
  await login('secret')
  await page.locator('#remote', { hasText: 'you@lab · neurostats' }).waitFor()
  await page.locator('.cell[data-i="0"] .out', { hasText: 'slept' }).waitFor()
  assert.equal(await page.inputValue('#t4'), SMALL)

  await page.click('#remote button:text("Disconnect")')
  await page.waitForSelector('#connect:visible')
  assert.equal(new URL(page.url()).origin + '/', local)
  await page.click('#connect')
  assert.deepEqual([await page.inputValue('#host'), await page.inputValue('#user')], ['lab', 'you'])
  await page.click('#done')
  await login('secret')
  await page.locator('#remote', { hasText: 'you@lab · neurostats' }).waitFor()
  assert.equal(await colour(page, 4), 'yellow')
  await page.click('#remote button:text("Stop app")')
  await page.waitForSelector('#connect:visible')
  for (let k = 0; k < 50 && existsSync(session); k++) await new Promise(done => setTimeout(done, 100))
  assert.ok(!existsSync(session))
})

if (SITE) {
  describe('on the site', { concurrency: 4 }, () => {
    for (const name of Object.keys(BROWSERS)) {
      for (const [title, scenario] of shared) run(`${title}, ${name}`, t => scenario(t, t => openSite(t, browsers[name], site)))
    }
  })
}
