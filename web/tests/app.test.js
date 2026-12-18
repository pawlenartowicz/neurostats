// The page in a headless browser, with the real server and the viewer in
// neurostats/_pages/viewer behind it.

import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const at = p => fileURLToPath(new URL(p, import.meta.url))
const python = process.env.PYTHON ?? 'python'
let browser, tmp

before(async () => {
  assert.ok(existsSync(at('../../neurostats/_pages/viewer/index.html')), 'run the build in viewer/ first')
  tmp = mkdtempSync(join(tmpdir(), 'neurostats-web-'))
  execFileSync(python, [at('study.py'), tmp])
  browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
})
after(async () => { await browser?.close(); rmSync(tmp, { recursive: true, force: true }) })

const SMALL = 'res = brain.glm(behavior).fwe(n_perm=50)'

// A new app and a page on it.
async function open(t, { clock = false, env = {} } = {}) {
  const app = spawn(python, ['-m', 'neurostats', '--no-browser'], {
    cwd: tmp,
    env: { ...process.env, NEUROSTATS_WEB: at('..'), NEUROSTATS_VIEWER: at('../../neurostats/_pages/viewer'), XDG_CACHE_HOME: join(tmp, 'cache'), ...env },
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
const cell = (page, i) => page.locator(`.cell[data-i="${i}"]`), step = (page, i) => page.locator(`#steps li[data-i="${i}"]`)
const write = (page, i, code) => page.fill(`#t${i}`, code)
const colour = (page, i) => cell(page, i).evaluate(e => ['grey', 'green', 'yellow', 'red'].find(c => e.classList.contains(c)))
const idle = page => page.waitForFunction(() => !document.querySelector('[data-a=stop]'))
async function go(page, i) {
  await step(page, i).locator('.go').click()
  await idle(page)
}
const colours = async (page, ...parts) => (await Promise.all(parts.map(i => colour(page, i)))).join(' ')

const BRAIN = n => `rng = np.random.default_rng(1)\nm = np.ones((8, 8, 8), bool)\nbrain = ns.Volume(rng.standard_normal((${n}, 512)), ns.Domain.from_mask(m))`
const BEHAVIOR = n => `behavior = ns.Behavior(np.random.default_rng(2).standard_normal(${n}))`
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
  assert.equal(await page.inputValue('#t1'), `brain = ns.files.volume(\n    '${join(tmp, 'mri')}',\n    'sub-<id>/*_gm',\n    mean_above=1,\n)`)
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
  await write(page, 4, 'res = brain.bca(behavior, radius_mm=9, n_perm=70)')
  await step(page, 4).locator('.pick').click()
  await page.waitForSelector('#dialog[open]')
  assert.ok(await page.isChecked('[name=method][value=bca]'))
  assert.deepEqual([await page.inputValue('#radius'), await page.inputValue('#n'), await page.inputValue('#seed')], ['9', '70', '2809'])
})

test('the colours: undo, redo, edit and run', async t => {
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

test('a changed part asks: both answers give their result', async t => {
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

test('changed My code: later parts turn yellow, and a rerun brings them all up to date', async t => {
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

test('a Done replaces code written by hand, and undo brings it back', async t => {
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

test('a failed load is red, a failed analysis keeps its result', async t => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, 'res = 1 / 0')
  await go(page, 4)
  assert.equal(await colours(page, 1, 4), 'green yellow')
  assert.match(await step(page, 4).textContent(), /ZeroDivisionError: division by zero\. The result in memory is from the run before/)
  assert.ok(await page.isEnabled('#export-results'))
  await write(page, 1, 'raise OSError("no disk")')
  await go(page, 1)
  assert.equal(await colours(page, 1, 2, 4), 'red green grey')
  assert.match(await step(page, 1).textContent(), /OSError: no disk/)
  assert.match(await cell(page, 1).locator('.out').textContent(), /File "<Brain data>", line 1/)
})

test('stop, and a reload in the middle of a run', async t => {
  const { page } = await open(t)
  await loaded(page)
  const long = 'res = brain.glm(behavior).tfce(n_perm=10**6)'
  await write(page, 4, long)
  await step(page, 4).locator('.go').click()
  await step(page, 4).locator('[data-a=stop]').waitFor()
  await page.waitForTimeout(600)
  await page.reload()
  await step(page, 4).locator('[data-a=stop]').waitFor()
  assert.equal(await page.inputValue('#t4'), long)
  await step(page, 4).locator('[data-a=stop]').click()
  await idle(page)
  assert.equal(await colours(page, 1, 2, 4), 'green green yellow')
  assert.match(await step(page, 4).textContent(), /Stopped\. The result in memory/)
  await write(page, 4, SMALL)
  assert.equal(await colour(page, 4), 'green')
  await go(page, 3)
  assert.equal(await colour(page, 3), 'green')
})

test('the bar of a run shows where the run was started', async t => {
  const { page } = await open(t)
  await loaded(page)
  await write(page, 4, 'res = brain.glm(behavior).tfce(n_perm=10**6)')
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

test('libraries: added ones run with every part, a wrong name is refused', async t => {
  const { page } = await open(t)
  await page.click('#libs')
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
