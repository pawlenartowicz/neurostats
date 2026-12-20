// What only the site does: Python loads in a worker while the page is used
// already. WHEEL is the Pyodide wheel of neurostats.

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { appendFileSync, cpSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, describe, test } from 'node:test'
import { BEHAVIOR, BRAIN, BROWSERS, SMALL, cell, colour, colours, go, idle, openSite, serveSite, step, viewed, write } from './page.js'

const PYTHON = '**/pyodide.asm.wasm'
const browsers = {}
let tmp, site
// Folders with images, and what tells their subjects apart. The names have the e of
// macOS, which is a letter and an accent.
const MRI = 'mri "caf\u0065\u0301" \'a\' \u4e2d', TABLE = 'wyniki \u017c\u00f3\u0142\u0107 "1".csv', MASK = "ma'sk \u00e9.nii"
const DATA = `
import os, sys, numpy as np, nibabel as nib
tmp, MRI, TABLE, MASK = sys.argv[1:]
def images(folder, n, ending):
    os.makedirs(folder)
    rng = np.random.default_rng(n)
    for k in range(n):
        nib.save(nib.Nifti1Image(1 + rng.random((8, 8, 8), "f4"), np.eye(4)), f"{folder}/sub-{k:02}{ending(k)}")
study = f"{tmp}/study"
images(f"{study}/{MRI}", 14, lambda k: ".nii" if k % 2 else ".nii.gz")
mask = np.zeros((8, 8, 8), "u1"); mask[2:7, 2:7, 2:7] = 1
nib.save(nib.Nifti1Image(mask, np.eye(4)), f"{study}/{MASK}")
with open(f"{study}/{TABLE}", "w") as f:
    f.write("id,score\\n" + "".join(f"{k:02},{v}\\n" for k, v in enumerate(np.random.default_rng(3).random(14))))
for n in (12, 10):
    images(f"{tmp}/{n}/export", n, lambda k: ".nii.gz")
images(f"{tmp}/20/mri", 20, lambda k: ".nii.gz")
images(f"{tmp}/many/mri", 20, lambda k: ".nii.gz")
for k in range(19980):
    if k % 200 == 0: os.mkdir(f"{tmp}/many/mri/{k}")
    open(f"{tmp}/many/mri/{k - k % 200}/{k}.txt", "w").write("x")
os.makedirs(f"{tmp}/ ~"); open(f"{tmp}/ ~/note.txt", "w").write("x")
os.makedirs(f"{tmp}/empty")
os.makedirs(f"{tmp}/odd/constructor"); open(f"{tmp}/odd/constructor/sub-01.nii", "w").write("x")
`

before(async () => {
  tmp = mkdtempSync(join(tmpdir(), 'neurostats-site-'))
  site = await serveSite(tmp)
  execFileSync(process.env.PYTHON ?? 'python3', ['-c', DATA, tmp, MRI, TABLE, MASK])
  for (const [name, launch] of Object.entries(BROWSERS)) browsers[name] = await launch()
})
after(async () => { for (const b of Object.values(browsers)) await b.close(); site?.close(); rmSync(tmp, { recursive: true, force: true }) })

async function table(page) {
  await step(page, 2).locator('.pick').click()
  await page.fill('#path', 'table.csv')
}

// Chooses a file or folder in the popup that is open; `button` is the field's name.
async function choose(page, button, path) {
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.click(`[data-pick=${button}]`)])
  if (path) await chooser.setFiles(path)
  return chooser
}
// Runs until Stop, and is no failed run.
const UNTIL_STOP = 'try:\n    while True: time.sleep(0.05)\nexcept KeyboardInterrupt: pass\n'
const stop = (page, i) => cell(page, i).locator('[data-a=stop]').click()
const brain = (folder, more = 'mean_above=0') => `brain = ns.files.volume(\n    ${JSON.stringify(folder)},\n    "sub-<id>",\n    ${more},\n)`

describe('the site', { concurrency: 4 }, () => {
  for (const name of Object.keys(BROWSERS)) {
    test(`Python held back: the page works, and what waits is done in order, ${name}`, async t => {
      const release = [], hold = (p, what) => {
        const until = new Promise(done => release.push(done))
        return p.route(what, async r => { await until; await r.continue() })
      }
      const { page } = await openSite(t, browsers[name], site, { prepare: async p => { await hold(p, PYTHON); await hold(p, '**/numpy-*.whl') } })
      await page.click('#libs')
      await page.check('#lib-list [value=scipy]')
      assert.match(await page.textContent('#imports'), /\nimport scipy$/)
      await page.uncheck('#lib-list [value=scipy]')
      await step(page, 4).locator('.pick').click()
      await page.check('[name=correction][value=fwe]')
      await page.fill('#n', '70')
      await page.click('#done')
      assert.equal(await page.inputValue('#t4'), 'res = brain.glm(behavior).fwe(\n    n_perm=70,\n    seed=2809,\n)')

      await write(page, 0, 'import time\nopen("table.csv", "w").write("id,score\\na,1\\nb,2\\nc,4\\n")\ntime.sleep(3)\nprint("made")')
      await cell(page, 0).locator('[data-a=run]').click()
      const share = cell(page, 0).locator('.out', { hasText: /^Python is loading, \d+%$/ })
      const before = await share.textContent()
      // A click holds on while the share changes.
      await step(page, 4).locator('.pick').hover()
      await page.mouse.down()
      release[0]()
      await page.waitForFunction(before => document.querySelector('.cell[data-i="0"] .out').textContent !== before, before)
      assert.match(await share.textContent(), /loading/)
      await page.mouse.up()
      await page.click('#dialog [data-close]')
      await table(page)
      await page.locator('#found', { hasText: /^Python is loading, \d+%$/ }).waitFor()
      release[1]()
      await page.locator('#found', { hasText: 'Waits for the run to end' }).waitFor()
      await page.locator('#found', { hasText: 'Pick the predictor.' }).waitFor()
      assert.match(await page.textContent('#score option[value=score]'), /^score/)
      await page.click('[data-close]')
      assert.equal(await cell(page, 0).locator('.out').textContent(), 'made')
    })

    test(`a failed load: Try again, and nothing is lost, ${name}`, async t => {
      const lost = r => r.abort(), damaged = async r => {
        const response = await r.fetch(), body = await response.body()
        return r.fulfill({ response, body: body.fill(0, 1e6, 2e6) })
      }
      const broken = [['**/python.js*', lost], ['**/worker.js', lost], ['**/worker.js', r => r.fulfill({ status: 404 })], [PYTHON, lost], [PYTHON, r => r.fulfill({ status: 404 })], [PYTHON, damaged], ['**/python_stdlib.zip', lost], ['**/numpy-*.whl', lost]]
      const { page, errors } = await openSite(t, browsers[name], site, { prepare: p => p.route(...broken[0]) })
      await write(page, 1, BRAIN(20))
      await write(page, 2, BEHAVIOR(20))
      await write(page, 4, SMALL)
      await step(page, 4).locator('.go').click()
      await page.locator('#lost', { hasText: 'Python could not be loaded' }).waitFor()
      await step(page, 1).locator('.face', { hasText: 'Python could not be loaded' }).waitFor()
      for (let k = 1; k < broken.length; k++) {
        await page.unroute(broken[k - 1][0])
        await page.route(...broken[k])
        await Promise.all([page.waitForRequest(broken[k][0]), page.click('#lost button:text("Try again")')])
        await page.waitForSelector('#lost:visible')
      }
      // The strip cannot be clicked behind a popup, so the popup has the button too.
      await table(page)
      await page.locator('#found', { hasText: 'Python could not be loaded' }).waitFor()
      await page.unroute(broken.at(-1)[0])
      await page.click('#found button:text("Try again")')
      // A request that fails does not stop the ones after it.
      await page.locator('#found.bad', { hasText: 'table.csv' }).waitFor()
      await page.click('[data-close]')
      await page.waitForFunction(() => document.querySelector('#status').textContent === 'Analysis done')
      assert.equal(await colours(page, 1, 2, 4), 'green green green')
      assert.ok(await page.isHidden('#lost'))
      // Chromium reports the lost download of Pyodide as an error of its own too.
      assert.deepEqual(errors.splice(0).filter(e => e !== 'Failed to fetch'), [])
    })

    test(`files chosen before Python is there, and the exported script in plain Python, ${name}`, async t => {
      const release = []
      const { page } = await openSite(t, browsers[name], site, { prepare: p => {
        const until = new Promise(done => release.push(done))
        return p.route(PYTHON, async r => { await until; await r.continue() })
      } })
      const study = join(tmp, 'study')
      await step(page, 1).locator('.pick').click()
      assert.match(await page.textContent('#dialog .file'), /The files stay on this computer\./)
      await choose(page, 'root', join(study, MRI))
      await page.locator('#found', { hasText: 'Python is loading' }).waitFor()
      assert.equal(await page.inputValue('#root'), MRI)
      // Closing the dialog of the browser changes nothing.
      const closed = await choose(page, 'root')
      await closed.element().evaluate(e => e.dispatchEvent(new Event('cancel')))
      await page.waitForSelector('[data-pick=root]:enabled')
      assert.equal(await page.inputValue('#root'), MRI)
      release[0]()
      await page.locator('#found.ok', { hasText: '7 images found' }).waitFor()
      await page.fill('#rule', 'sub-<id>')
      await page.locator('#found.ok', { hasText: '14 images found' }).waitFor()
      await page.check('[name=keep][value=mask]')
      if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/files-${name}.png` })
      await choose(page, 'mask', join(study, MASK))
      await page.waitForFunction(mask => document.querySelector('#mask').value === mask, MASK)
      await page.click('#done')
      assert.equal(await page.inputValue('#t1'), brain(MRI, `mask=${JSON.stringify(MASK)}`))
      await step(page, 2).locator('.pick').click()
      await choose(page, 'path', join(study, TABLE))
      await page.locator('#more:visible').waitFor()
      await page.selectOption('#score', 'score')
      await page.locator('#found.ok', { hasText: '14 of them have an image' }).waitFor()
      await page.click('#done')
      // Without mmap=False nibabel maps a .nii into memory.
      await write(page, 0, `import nibabel as nib\nprint(*(nib.load(f).get_fdata().ravel()[::97].tolist() for f in ${JSON.stringify([`${MRI}/sub-01.nii`, MASK])}))`)
      await write(page, 4, SMALL)
      await go(page, 4)
      const printed = await cell(page, 0).locator('.out').textContent()
      assert.match(printed, /^\[1\.\d+, .*\] \[.*\]$/)
      assert.equal(await colours(page, 1, 2, 4), 'green green green', await cell(page, 1).locator('.out').textContent())
      const to = async (button, as) => {
        const [file] = await Promise.all([page.waitForEvent('download'), page.click(button)])
        await file.saveAs(join(tmp, `${name}-${as}`))
      }
      await to('#export-script', 'analysis.py')
      await to('#export-results', 'results.zip')
      // view() would open a browser.
      const same = execFileSync(process.env.PYTHON ?? 'python3', ['-c', `
import io, sys, zipfile, numpy as np, neurostats as ns
ns.Results.view = lambda *args, **more: None
script, results = sys.argv[1:]
made = {}
exec(open(script, encoding="utf-8").read(), made)
made["res"].save(script + ".npz")
a, b = np.load(script + ".npz"), np.load(io.BytesIO(zipfile.ZipFile(results).read("result.npz")))
assert sorted(a) == sorted(b)
differ = [k for k in a if a[k].dtype.kind == "f" and a[k].tobytes() != b[k].tobytes()]
print(made["brain"].y.shape, [k for k in a if a[k].dtype.kind == "f"], differ)`, join(tmp, `${name}-analysis.py`), join(tmp, `${name}-results.zip`)], { cwd: study, encoding: 'utf8' })
      assert.equal(same, printed + "\n(14, 125) ['stat', 'null_t'] []\n")
    })

    test(`a folder chosen again replaces the one of its name, also in a run, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await write(page, 0, 'import os\nos.mkdir("export")\nopen("export/sub-99.nii", "w").write("x")')
      await cell(page, 0).locator('[data-a=run]').click()
      await idle(page)
      await step(page, 1).locator('.pick').click()
      await choose(page, 'root', join(tmp, '12', 'export'))
      await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
      await choose(page, 'root', join(tmp, '10', 'export'))
      await page.locator('#found.ok', { hasText: '10 images found' }).waitFor()
      await choose(page, 'root', join(tmp, '12', 'export'))
      await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
      await page.click('[data-close]')
      await write(page, 1, brain('export'))
      await write(page, 0, 'import time, nibabel as nib\nopen_one = nib.load("export/sub-01.nii.gz")\nfile = open("export/sub-00.nii.gz", "rb")')
      await step(page, 1).locator('.go').click()
      await page.click('#dialog [value=new]')
      await cell(page, 1).locator('.out', { hasText: 'n=12' }).waitFor()
      // In the middle of a run that uses the folder, and the popup is closed at once.
      await write(page, 2, 'file.read(1)\n' + UNTIL_STOP + 'print(len(file.read()) > 100, open_one.get_fdata().shape)\nbehavior = ns.Behavior(np.arange(12.0))')
      await cell(page, 2).locator('[data-a=run]').click()
      await step(page, 1).locator('.pick').click()
      await choose(page, 'root', join(tmp, '10', 'export'))
      await page.locator('#found', { hasText: 'Waits for the run to end' }).waitFor()
      await page.click('[data-close]')
      await stop(page, 2)
      await cell(page, 2).locator('.out', { hasText: 'True (8, 8, 8)' }).waitFor()
      // The data in memory are those of the folder before.
      await step(page, 1).locator('.face', { hasText: 'Changed since it ran' }).waitFor()
      assert.equal(await page.inputValue('#t1'), brain('export'))
      await cell(page, 1).locator('[data-a=run]').click()
      await page.click('#dialog [value=new]')
      await cell(page, 1).locator('.out', { hasText: 'n=10' }).waitFor()
    })

    test(`a run right after a folder was chosen again has its data, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site), mri = join(tmp, `small-${name}`, 'mri')
      cpSync(join(tmp, '12', 'export'), mri, { recursive: true })
      // Closes the popup while Python is still getting the files.
      const again = async path => {
        await step(page, 1).locator('.pick').click()
        await choose(page, 'root', path)
        await page.waitForSelector('[data-pick=root]:enabled')
        await page.click('[data-close]')
      }
      await again(mri)
      await write(page, 1, brain('mri'))
      // The request is held back until the folder is there; Stop would end the whole chain.
      const release = []
      const until = new Promise(done => release.push(done))
      await page.route('**/gate', async r => { await until; await r.fulfill({ body: '' }) })
      await write(page, 2, `import js\nr = js.XMLHttpRequest.new(); r.open("GET", "gate", False); r.send()\nbehavior = ns.Behavior(np.arange(20.0), ids=[f"{k:02}" for k in range(20)])`)
      await write(page, 4, `n = globals().get("n", 0) + 1\nprint("run", n)\n${SMALL}`)
      await go(page, 1)
      assert.match(await cell(page, 1).locator('.out').textContent(), /n=12/)
      // Chosen between two parts of one run.
      await step(page, 4).locator('.go').click()
      await cell(page, 2).locator('[data-a=stop]').waitFor()
      await again(join(tmp, '20', 'mri'))
      release[0]()
      await cell(page, 4).locator('.out', { hasText: 'run 1' }).waitFor()
      assert.match(await cell(page, 1).locator('.out').textContent(), /n=20/)
      await idle(page)
      assert.equal(await colours(page, 1, 2, 4), 'green green green')
      // Chosen with nothing running: the click waits for the files, and other steps cannot start.
      // In one go as soon as the page has the files, before Python can have them.
      await step(page, 1).locator('.pick').click()
      const chooser = await choose(page, 'root')
      await page.evaluate(() => {
        const go = i => document.querySelector(`#steps li[data-i="${i}"] .go`), pick = document.querySelector('[data-pick=root]')
        new MutationObserver(() => {
          document.querySelector('[data-close]').click()
          go(4).click()
          self.seen = [go(4).closest('li').querySelector('.face').textContent, go(1).disabled]
        }).observe(pick, { attributeFilter: ['disabled'] })
      })
      await chooser.setFiles(join(tmp, '20', 'mri'))
      await page.click('#dialog [value=new]')
      await cell(page, 4).locator('.out', { hasText: 'run 2' }).waitFor()
      await idle(page)
      assert.equal(await colours(page, 1, 2, 4), 'green green green')
      assert.deepEqual(await page.evaluate(() => self.seen), ['AnalysisGetting the files …', true])
      assert.match(await cell(page, 4).locator('.out').textContent(), /^run 2\n/)
      // Stop while the click waits for the files: no part runs.
      await step(page, 1).locator('.pick').click()
      const last = await choose(page, 'root')
      await page.evaluate(() => {
        const button = a => document.querySelector(`#steps li[data-i="4"] [data-a=${a}]`)
        new MutationObserver(async () => {
          document.querySelector('[data-close]').click()
          button('run').click()
          self.seen = button('stop') !== null
          button('stop').click()
          for (let k = 0; k < 20; k++) await null
          self.seen = [self.seen, button('stop') === null]
        }).observe(document.querySelector('[data-pick=root]'), { attributeFilter: ['disabled'] })
      })
      await last.setFiles(join(tmp, '20', 'mri'))
      await step(page, 1).locator('.face', { hasText: 'Changed since it ran' }).waitFor()
      assert.deepEqual(await page.evaluate(() => self.seen), [true, true])
      assert.match(await cell(page, 4).locator('.out').textContent(), /^run 2\n/)
      await idle(page)
    })

    test(`Stop while a run waits for Python, a question or a library, ${name}`, async t => {
      const gates = [], hold = (p, what) => {
        const until = new Promise(done => gates.push(done))
        return p.route(what, async r => { await until; await r.continue() })
      }
      const { page } = await openSite(t, browsers[name], site, { prepare: p => hold(p, PYTHON) })
      await write(page, 1, BRAIN(20))
      await write(page, 2, BEHAVIOR(20))
      await write(page, 4, SMALL)
      await step(page, 4).locator('.go').click()
      await step(page, 1).locator('.face', { hasText: 'Python is loading' }).waitFor()
      await step(page, 1).locator('[data-a=stop]').click()
      await idle(page)
      gates[0]()
      // Asked after the run, so that one would have been done by now.
      await write(page, 0, 'print("brain" in globals())')
      await cell(page, 0).locator('[data-a=run]').click()
      await cell(page, 0).locator('.out', { hasText: /^False$/ }).waitFor()
      assert.equal(await colours(page, 1, 2, 4), 'grey grey grey')

      await hold(page, '**/scipy-*.whl')
      await page.click('#libs')
      await page.check('#lib-list [value=scipy]')
      await Promise.all([page.waitForRequest('**/scipy-*.whl'), step(page, 1).locator('.go').click()])
      await step(page, 1).locator('[data-a=stop]').click()
      await step(page, 1).locator('.face', { hasText: 'Stopped' }).waitFor()
      assert.equal(await cell(page, 0).locator('.out').textContent(), 'False')
      gates[1]()
      await go(page, 4)
      assert.equal(await colours(page, 1, 2, 4), 'green green green', await cell(page, 1).locator('.out').textContent())
    })

    test(`Stop keeps the data, and a popup opened during the run gets its answer, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await write(page, 1, BRAIN(20))
      await write(page, 2, BEHAVIOR(20))
      await write(page, 4, 'res = brain.glm(behavior).tfce(n_perm=10**6)')
      await step(page, 4).locator('.go').click()
      await step(page, 4).locator('progress').waitFor()
      await table(page)
      await page.locator('#found', { hasText: 'Waits for the run to end' }).waitFor()
      // The popup covers the button.
      await step(page, 4).locator('[data-a=stop]').evaluate(b => b.click())
      await page.locator('#found.bad', { hasText: 'Choose the file `table.csv` first.' }).waitFor()
      await page.click('[data-close]')
      assert.equal(await colours(page, 1, 2, 4), 'green green red')
      assert.match(await step(page, 4).locator('.face').textContent(), /Stopped$/)
      await write(page, 0, 'print(brain.y.shape)')
      await cell(page, 0).locator('[data-a=run]').click()
      await cell(page, 0).locator('.out', { hasText: '(20, 512)' }).waitFor()
    })

    test(`Stop at the moment a run ends, ${name}`, async t => {
      // `late` gets the next answer of Python before the page does, and then passes it on.
      const { page } = await openSite(t, browsers[name], site, { prepare: p => p.addInitScript(() => {
        self.Worker = class extends Worker {
          constructor(...args) {
            super(...args)
            this.addEventListener('message', e => {
              if (!self.late || !e.data?.id) return
              e.stopImmediatePropagation()
              self.late()
              self.late = null
              setTimeout(() => this.dispatchEvent(new MessageEvent('message', { data: e.data })))
            })
          }
        }
      }) })
      await write(page, 1, BRAIN(20))
      await write(page, 2, BEHAVIOR(20))
      await page.evaluate(() => { self.late = () => document.querySelector('#steps [data-a=stop]').click() })
      await go(page, 3)
      assert.equal(await page.evaluate(() => self.late), null)
      // The part that had ended stays, and the next of the chain does not start.
      assert.equal(await colours(page, 1, 2, 3), 'green grey grey')
      await go(page, 3)
      assert.equal(await colours(page, 1, 2, 3), 'green green green')
      // At any other moment: the run ends either way, and the next one is whole.
      for (let k = 0; k < 25; k++) {
        await write(page, 0, `x = sum(range(200000))\nprint("run ${k}")`)
        await page.evaluate(async ms => {
          document.querySelector('.cell[data-i="0"] [data-a=run]').click()
          await new Promise(done => setTimeout(done, ms))
          document.querySelector('.cell[data-i="0"] [data-a=stop]')?.click()
        }, k)
        await idle(page)
        await write(page, 0, `print("after ${k}")`)
        await cell(page, 0).locator('[data-a=run]').click()
        await cell(page, 0).locator('.out', { hasText: new RegExp(`^after ${k}$`) }).waitFor()
      }
    })

    test(`Python dies: the files and the script stay, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      const gone = async i => {
        await step(page, i).locator('.face', { hasText: /Python stopped, and everything in memory is gone\. The data are too large for the browser\. Install neurostats on your computer, or run it on a server\./ }).waitFor()
        await idle(page)
        assert.equal(await colours(page, ...[1, 2, 3, 4, 5].filter(k => k !== i)), 'grey grey grey grey')
      }
      await step(page, 1).locator('.pick').click()
      await choose(page, 'root', join(tmp, '12', 'export'))
      await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
      await page.click('[data-close]')
      await write(page, 1, brain('export'))
      const behavior = 'behavior = ns.Behavior(np.arange(12.0), ids=[f"{k:02}" for k in range(12)])'
      await write(page, 2, behavior)
      await go(page, 3)
      assert.equal(await colours(page, 1, 2, 3), 'green green green')
      // A question waits while Python ends.
      const abort = 'import os, time\n' + UNTIL_STOP + 'os.abort()'
      await write(page, 3, abort)
      await step(page, 3).locator('.go').click()
      await step(page, 1).locator('.pick').click()
      await page.locator('#found', { hasText: 'Waits for the run to end' }).waitFor()
      await step(page, 3).locator('[data-a=stop]').evaluate(b => b.click())
      await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
      await page.click('[data-close]')
      await gone(3)
      assert.deepEqual([await page.inputValue('#t1'), await page.inputValue('#t3')], [brain('export'), abort])
      await go(page, 2)
      await go(page, 1)
      assert.equal(await colours(page, 1, 2), 'green green', await cell(page, 1).locator('.out').textContent())
      // An error in the code that runs the parts.
      await write(page, 2, `from neurostats import _runner\n_runner._Work.reply = None\n${behavior}`)
      await go(page, 2)
      await gone(2)
      // The worker ends without a word.
      await write(page, 2, behavior)
      await go(page, 2)
      assert.equal(await colour(page, 2), 'green')
      await write(page, 3, 'import js\njs.close()')
      await step(page, 3).locator('.go').click()
      await page.waitForFunction(() => document.querySelector('.cell[data-i="1"]').classList.contains('grey'))
      await idle(page)
      await write(page, 3, 'ns.check_data(brain, behavior)')
      await go(page, 3)
      assert.equal(await colours(page, 1, 2, 3), 'green green green')
    })

    test(`Python that is full, or ends with no run, is started again, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site), END = 'Python stopped, and everything in memory is gone.', scipy = '**/scipy-*.whl'
      const run = async (code, i = 0) => {
        await write(page, i, code)
        await cell(page, i).locator('[data-a=run]').click()
        await idle(page)
        assert.equal(await colour(page, i), 'green', await cell(page, i).locator('.out').textContent())
      }
      const ended = async () => {
        await page.locator('#note', { hasText: END }).waitFor()
        assert.equal(await colours(page, 1, 2), 'grey grey')
      }
      await write(page, 0, 'import scipy')
      await cell(page, 0).locator('[data-a=run]').click()
      await cell(page, 0).locator('.out', { hasText: 'Tick it under Libraries' }).waitFor()
      await run('x = 0')
      // A library that does not arrive is not the end of Python.
      await run(BRAIN(20), 1)
      await page.click('#libs')
      await page.check('#lib-list [value=scipy]')
      for (const broken of [r => r.abort(), r => r.fulfill({ body: 'x' })]) {
        await page.route(scipy, broken)
        await go(page, 1)
        await page.locator('#note', { hasText: 'scipy' }).waitFor()
        assert.equal(await colour(page, 1), 'green')
        await page.unroute(scipy)
      }
      await page.uncheck('#lib-list [value=scipy]')
      await run('print(brain.y.shape)')

      // The memory cannot grow any more, as at 4 GB: Promise() without new throws.
      await run(`import js
js.WebAssembly.Memory.prototype.grow = js.Promise
x = []
for size in (10**7, 10**5, 10**4, 3000):
    try:
        while True: x.append(bytearray(size))
    except MemoryError: pass`)
      await step(page, 1).locator('.go').click()
      await step(page, 1).locator('.face', { hasText: `${END} The data are too large for the browser.` }).waitFor()
      await idle(page)
      assert.ok(await page.isHidden('#note'))

      // While a question is answered. My code would run again, as Brain data uses it.
      await write(page, 0, '')
      await run(BRAIN(20), 1)
      await run('import os\nfrom neurostats import _popups\nopen("table.csv", "w").write("id,score")\n_popups.Images.table = lambda *a: os.abort()')
      await table(page)
      await page.locator('#found.bad', { hasText: END }).waitFor()
      await page.click('[data-close]')
      await ended()

      // With nothing going on.
      await write(page, 0, '')
      await run(BRAIN(20), 1)
      const release = [], until = new Promise(done => release.push(done))
      await page.route('**/gate', async r => { await until; await r.fulfill({ body: '' }) })
      await run('import js\np = js.fetch("gate").then(lambda _: js.close())')
      release[0]()
      await ended()
      await write(page, 0, '')
      await run(BRAIN(20), 1)
    })

    test(`Python that ends again at once is not started for ever, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await write(page, 1, BRAIN(20))
      await go(page, 1)
      let started = 0
      await page.route('**/worker.js', async r => {
        started++
        const response = await r.fetch()
        await r.fulfill({ response, body: 'onmessage = ({ data }) => navigator.locks.request(data.lock, () => { postMessage({ ready: true }); close(); return new Promise(() => {}) })' })
      })
      await write(page, 3, 'import os\nos.abort()')
      await write(page, 2, BEHAVIOR(20))
      await step(page, 3).locator('.go').click()
      await page.locator('#lost', { hasText: 'Python stopped again' }).waitFor()
      assert.equal(started, 1)
      await page.unroute('**/worker.js')
      await page.click('#lost button:text("Try again")')
      await step(page, 3).locator('.face', { hasText: 'Python stopped, and everything in memory is gone.' }).waitFor()
      await idle(page)
      assert.equal(await colours(page, 1, 2, 3), 'grey grey red')
      await go(page, 2)
      assert.equal(await colour(page, 2), 'green')
    })

    test(`a reload brings the script back and asks for the files, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site), asked = [], study = join(tmp, 'study')
      page.on('dialog', d => { asked.push(d.type()); d.accept() })
      const reload = async () => {
        await page.waitForFunction(() => (localStorage.getItem('neurostats-script') ?? '').includes('np.arange'))
        await page.reload()
        await page.waitForSelector('#lib-list label', { state: 'attached' })
      }
      const code = brain('export', `mask=${JSON.stringify(MASK)}`), behavior = 'behavior = ns.Behavior(np.arange(12.0), ids=[f"{k:02}" for k in range(12)])'
      await write(page, 1, code)
      await write(page, 2, behavior)
      await reload()
      assert.deepEqual(asked, [])
      const face = step(page, 1).locator('.face')
      // Code written just now has chosen nothing before, and the working folder is always there.
      for (const [folder, text] of [['./mri', 'Choose the folder `mri`'], ['.', 'sub-<id> in .']]) {
        await write(page, 1, brain(folder))
        assert.equal(await face.textContent(), `Brain data${text}`)
      }
      await write(page, 1, code)
      assert.equal(await face.textContent(), `Brain dataChoose the folder \`export\` and the file \`${MASK}\` again`)
      assert.deepEqual([await page.inputValue('#t1'), await page.inputValue('#t2')], [code, behavior])
      await step(page, 1).locator('.pick').click()
      await choose(page, 'root', join(tmp, '12', 'export'))
      await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
      await page.click('[data-close]')
      assert.equal(await face.textContent(), `Brain dataChoose the file \`${MASK}\` again`)
      await step(page, 1).locator('.pick').click()
      await choose(page, 'mask', join(study, MASK))
      await page.waitForSelector('[data-pick=mask]:enabled')
      await page.click('[data-close]')
      await go(page, 1)
      assert.equal(await colour(page, 1), 'green', await cell(page, 1).locator('.out').textContent())
      await reload()
      assert.deepEqual(asked, ['beforeunload'])
      assert.match(await face.textContent(), /Choose the folder `export` and the file/)
    })

    test(`a file changed or deleted after it was chosen, ${name}`, async t => {
      const mri = join(tmp, name, 'mri'), one = join(mri, 'sub-03.nii.gz')
      const { page } = await openSite(t, browsers[name], site)
      await write(page, 0, 'print(41 + 1)')
      await write(page, 1, brain('mri'))
      const spoil = [() => truncateSync(one, 100), () => rmSync(one), () => renameSync(join(mri, 'bigger'), one)]
      for (const change of spoil) {
        rmSync(mri, { recursive: true, force: true })
        cpSync(join(tmp, '12', 'export'), mri, { recursive: true })
        execFileSync(process.env.PYTHON ?? 'python3', ['-c', 'import sys, gzip, os; f = sys.argv[1]; d = gzip.open(f).read(); gzip.open(sys.argv[2], "w", 0).write(d); [os.utime(os.path.join(os.path.dirname(f), n), (1e9, 1e9)) for n in os.listdir(os.path.dirname(f))]', one, join(mri, 'bigger')])
        await step(page, 1).locator('.pick').click()
        await choose(page, 'root', mri)
        await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
        await page.click('[data-close]')
        await go(page, 1)
        assert.equal(await colour(page, 1), 'green', await cell(page, 1).locator('.out').textContent())
        change()
        await go(page, 1)
        assert.equal(await colour(page, 1), 'red')
        assert.match(await step(page, 1).locator('.face').textContent(), /Error.*choose the folder `mri` again\.$/i)
      }
      await cell(page, 0).locator('[data-a=run]').click()
      await cell(page, 0).locator('.out', { hasText: '42' }).waitFor()
      // A popup that reads such a file says it too.
      rmSync(one)
      await step(page, 2).locator('.pick').click()
      await page.fill('#path', 'mri/sub-03.nii.gz')
      await page.locator('#found.bad', { hasText: /error\. Choose the folder `mri` again\.$/ }).waitFor()
    })

    test(`paths that were not chosen, and folders with nothing to find, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await step(page, 1).locator('.pick').click()
      await page.fill('#root', 'mri')
      await page.locator('#found.bad', { hasText: 'Choose the folder `mri` first.' }).waitFor()
      await choose(page, 'root', join(tmp, 'empty'))
      await page.locator('#found.bad', { hasText: 'There are no files in this folder.' }).waitFor()
      await choose(page, 'root', join(tmp, 'odd'))
      await page.locator('#found.bad', { hasText: 'Rename the folder `constructor`' }).waitFor()
      await choose(page, 'root', join(tmp, ' ~'))
      // The field trims the name, and ~ would be the home folder.
      await page.locator('#found.bad', { hasText: 'no image in data fits' }).waitFor()
      // The popup is closed, and another is open, before the browser gives the files.
      const late = await choose(page, 'root')
      await page.click('[data-close]')
      await step(page, 1).locator('.pick').click()
      await late.setFiles(join(tmp, '12', 'export'))
      assert.equal(await page.inputValue('#root'), '')
      await page.fill('#root', 'export')
      await page.locator('#found.ok', { hasText: '12 images found' }).waitFor()
      await page.click('[data-close]')
      await step(page, 2).locator('.pick').click()
      await page.fill('#path', '~table.csv')
      await page.locator('#found.bad', { hasText: 'Choose the file `~table.csv` first.' }).waitFor()
      await page.click('[data-close]')
      await table(page)
      await page.locator('#found.bad', { hasText: 'Choose the file `table.csv` first.' }).waitFor()
      await page.click('[data-close]')
      await write(page, 1, 'brain = open("mask.nii")')
      await go(page, 1)
      assert.match(await step(page, 1).locator('.face').textContent(), /'mask\.nii'\. Choose the file or its folder first\.$/)
    })

    test(`20,000 files do not freeze the page, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await step(page, 1).locator('.pick').click()
      await page.fill('#root', 'x')
      await page.locator('#found.bad').waitFor()
      const chooser = await choose(page, 'root')
      // What the browser itself does before it gives the files is not counted.
      await chooser.element().evaluate(e => e.addEventListener('change', () => { document.body.dataset.began = performance.now() }, { capture: true }))
      await page.evaluate(() => {
        let last = 0
        self.longest = 0
        setInterval(() => {
          const now = performance.now(), { began } = document.body.dataset
          if (began) self.longest = Math.max(self.longest, now - Math.max(last, began))
          last = now
        }, 10)
      })
      await chooser.setFiles(join(tmp, 'many', 'mri'))
      await page.locator('#found.ok', { hasText: '20 images found' }).waitFor()
      const [longest, all] = await page.evaluate(() => [self.longest, performance.now() - document.body.dataset.began])
      t.diagnostic(`the page stood still for ${Math.round(longest)} ms at most; found after ${Math.round(all)} ms`)
      assert.ok(longest < 1000, `${longest} ms`)
    })

    test(`an answer for a popup that was closed does not reach the next one, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await write(page, 0, 'import time\ntime.sleep(2)')
      await cell(page, 0).locator('[data-a=run]').click()
      await table(page)
      await page.locator('#found', { hasText: 'Waits for the run to end' }).waitFor({ timeout: 60000 })
      await page.click('[data-close]')
      await step(page, 4).locator('.pick').click()
      await idle(page)
      // Asked after the question of the closed popup, so that one is answered by then.
      await cell(page, 0).locator('[data-a=clear]').evaluate(b => b.click())
      await cell(page, 0).locator('[data-a=clear]').waitFor({ state: 'detached' })
      assert.ok(await page.isHidden('#dialog #found'))
    })

    test(`answers that nobody asked for are ignored, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await write(page, 0, `import js, time
for k in range(20):
    js.postMessage(js.JSON.parse('{"status": 200, "data": {}}'))
    js.postMessage(js.JSON.parse('{"id": 99, "status": 200, "data": {}}'))
    time.sleep(0.1)
print("end")`)
      await cell(page, 0).locator('[data-a=run]').click()
      await table(page)
      await page.locator('#found.bad', { hasText: 'table.csv' }).waitFor()
      assert.equal(await cell(page, 0).locator('.out').textContent(), 'end')
    })

    test(`bars of tqdm and figures in the user's own code, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await page.click('#libs')
      await page.check('#lib-list [value="matplotlib.pyplot as plt"]')
      await write(page, 0, `from tqdm import tqdm
for k in tqdm(range(3)):
    pass
plt.plot([1, 2])
plt.show()
plt.savefig("figure.png")
print(plt.get_backend(), open("figure.png", "rb").read(4))`)
      await cell(page, 0).locator('[data-a=run]').click()
      await idle(page)
      const out = await cell(page, 0).locator('.out').textContent()
      assert.match(out, /100%[^]*\nagg b'\\x89PNG'$/i)
      assert.doesNotMatch(out, /Traceback|onitor/)
    })

    test(`Libraries, Connect to server and Export script, ${name}`, async t => {
      const { page } = await openSite(t, browsers[name], site)
      await page.click('#connect')
      assert.equal(await page.textContent('#dialog h2'), 'Connect to server')
      assert.deepEqual(await page.locator('#dialog pre').allTextContents(), ['ssh -t -L 8000:127.0.0.1:8000 you@server python3 -m neurostats --port 8000 --no-browser', 'pip install neurostats'])
      if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/connect-${name}.png` })
      await page.click('#dialog [data-close]')
      await page.click('#libs')
      if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/libraries-${name}.png` })
      const offered = await page.locator('#lib-list label').allTextContents()
      assert.deepEqual(offered.map(l => l.trim()), ['numpy as np', 'neurostats as ns', 'nibabel as nib', 'scipy', 'pandas as pd', 'polars as pl', 'matplotlib.pyplot as plt', 'sklearn'])
      assert.ok(await page.isHidden('#lib .b') && await page.isHidden('#lib-new'))
      for (const box of await page.locator('#lib-list input:enabled').all()) await box.check()
      await write(page, 0, 'print([m.__name__ for m in (nib, scipy, pd, pl, plt, sklearn)])')
      await cell(page, 0).locator('[data-a=run]').click()
      await idle(page)
      assert.equal(await cell(page, 0).locator('.out').textContent(), "['nibabel', 'scipy', 'pandas', 'polars', 'matplotlib.pyplot', 'sklearn']")
      await Promise.all([page.waitForEvent('download'), page.click('#export-script')])
      assert.equal(await page.textContent('#note'), 'Run the script from the folder that holds the image folder and the table.')
    })

    test(`a library, the maps and the exports, ${name}`, async t => {
      const scipy = '**/scipy-*.whl'
      const { page } = await openSite(t, browsers[name], site, { prepare: p => p.route(scipy, r => r.abort()) })
      await page.click('#libs')
      await page.check('#lib-list [value=scipy]')
      await write(page, 0, `import nibabel as nib, os
os.mkdir("mri")
rng = np.random.default_rng(1)
for k in range(12):
    nib.save(nib.Nifti1Image(1 + rng.random((8, 8, 8), "f4"), np.eye(4)), f"mri/sub-{k}.nii.gz")
print(scipy.special.erf(0.0))`)
      await cell(page, 0).locator('[data-a=run]').click()
      await page.locator('#note', { hasText: 'scipy' }).waitFor()
      await page.unroute(scipy)
      await cell(page, 0).locator('[data-a=run]').click()
      await cell(page, 0).locator('.out', { hasText: /^0\.0$/ }).waitFor()
      await write(page, 1, 'brain = ns.files.volume("mri", "sub-<id>", mean_above=1)')
      await write(page, 2, 'behavior = ns.Behavior(np.arange(12.0), ids=[str(k) for k in range(12)])')
      await write(page, 4, SMALL)
      await go(page, 5)
      await viewed(page)
      const saved = []
      page.on('download', d => saved.push(d))
      await page.frameLocator('#vis').locator('#download').click()
      for (let k = 0; k < 100 && saved.length < 3; k++) await page.waitForTimeout(100)
      assert.deepEqual(saved.map(d => d.suggestedFilename()).sort(), ['fdr_q.nii.gz', 'fwe_p_fwe.nii.gz', 'stat.nii.gz'])
      for (const d of saved) assert.deepEqual([...readFileSync(await d.path()).subarray(0, 2)], [0x1f, 0x8b])
      await page.click('#back')
      const [zip] = await Promise.all([page.waitForEvent('download', d => d.suggestedFilename() === 'results.zip'), page.click('#export-results')])
      assert.equal(readFileSync(await zip.path()).subarray(0, 2).toString(), 'PK')
    })

    test(`code of the user cannot write HTML into the page or reach another address, ${name}`, async t => {
      // Of a link with these only the local app takes any notice.
      const { page, errors } = await openSite(t, browsers[name], site, { query: `?token=x&banner=lab&back=${encodeURIComponent('http://127.0.0.1:1/')}` })
      assert.ok(await page.isHidden('#remote') && !await page.evaluate(() => document.querySelector('#box').inert))
      await write(page, 0, `import js, json, time
BAD = '"><img class="forged">'
post = lambda x: js.postMessage(js.JSON.parse(json.dumps(x)))
try:
    js.XMLHttpRequest.new().open("GET", "/other/", False)
    r = js.XMLHttpRequest.new(); r.open("GET", "/other/", False); r.send()
    reached = "yes"
except Exception:
    reached = "no"
part = {"ran": None, "failed": BAD, "tried": None, "stale": False, "facts": BAD, "output": reached, "view": None, "restored": False, "progress": BAD}
column = {"name": BAD, "about": BAD, "images": BAD, "number": True, "levels": BAD}
# The run is request 1 and the question of the popup request 2. The test ends with the run still going.
while True:
    for x in (None, "text", {"share": BAD}, {"failed": BAD}, {"state": {"parts": [part] * 6, "running": 0}}, {"id": 1, "status": 200, "data": {}},
              {"id": 2, "status": 200, "data": {"n": BAD, "columns": [{**column, "name": "id"}, column]}}):
        post(x)
    time.sleep(0.1)`)
      await cell(page, 0).locator('[data-a=run]').click()
      await cell(page, 0).locator('progress').waitFor()
      await table(page)
      await page.locator('#id option').nth(2).waitFor({ state: 'attached' })
      await page.selectOption('#score', { index: 2 })
      await page.locator('#found', { hasText: 'of them have an image' }).waitFor()
      assert.equal(await page.locator('.forged').count(), 0)
      await page.click('[data-close]')
      assert.equal(await cell(page, 2).locator('.out').textContent(), `no\n\n${'"><img class="forged">\n\n'.repeat(2).trim()}`)
      assert.equal(await page.locator('.forged').count(), 0)
      assert.ok(await page.isHidden('#lost'))
      // Chromium also tells of the request that the policy has stopped.
      assert.deepEqual(errors.splice(0).filter(e => !e.endsWith('/other/')), [])
    })
  }
})
