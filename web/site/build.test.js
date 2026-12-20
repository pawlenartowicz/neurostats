// The site: what build.js writes, and what its headers let a page do in
// Chromium and Firefox. WHEEL is the Pyodide wheel of neurostats, SITE_DIR the
// site built from it, if there is one already.

import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { homedir, tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { BROWSERS, watchRequests } from '../tests/page.js'
import { serve } from './serve.js'

const at = p => fileURLToPath(new URL(p, import.meta.url))
const wheel = process.env.WHEEL, pins = JSON.parse(readFileSync(at('pins.json')))
// Where build.js keeps its downloads, each named by its checksum.
const downloads = join(process.env.XDG_CACHE_HOME ?? join(homedir(), '.cache'), 'neurostats-site')
const LIBRARIES = ['scipy', 'pandas', 'polars', 'matplotlib', 'scikit-learn']
const build = (out, env = {}) => promisify(execFile)(process.execPath, [at('build.js'), out, wheel], { env: { ...process.env, ...env } })
const files = dir => readdirSync(dir, { recursive: true }).filter(f => statSync(join(dir, f)).isFile()).sort()
let tmp, out, site

before(async () => {
  assert.ok(wheel, 'set WHEEL to the Pyodide wheel of neurostats')
  tmp = mkdtempSync(join(tmpdir(), 'neurostats-site-'))
  out = process.env.SITE_DIR ?? join(tmp, 'site')
  if (!process.env.SITE_DIR) await build(out)
  site = await serve(out)
})
after(() => { site?.close(); rmSync(tmp, { recursive: true, force: true }) })

test('the site holds the pages, Pyodide and the packages, each below the limit of Cloudflare', () => {
  const pages = at('../../neurostats/_pages/'), inside = (dir, to) => files(join(pages, dir)).map(f => join('neurostats', to, f))
  const lock = JSON.parse(readFileSync(join(out, 'neurostats/pyodide/pyodide-lock.json'))).packages
  const all = files(out), packages = all.filter(f => f.startsWith('neurostats/pyodide/') && f.endsWith('.whl')).map(f => basename(f))
  for (const name of ['numpy', 'packaging', ...LIBRARIES]) {
    for (const n of [name, ...lock[name].depends]) assert.ok(packages.includes(lock[n].file_name), n)
  }
  assert.deepEqual(all, ['_headers', 'neurostats/python.js', 'neurostats/worker.js', `neurostats/wheels/${basename(wheel)}`, ...Object.keys(pins).map(f => `neurostats/${f}`),
    ...packages.map(f => `neurostats/pyodide/${f}`), ...inside('web', ''), ...inside('viewer', 'viewer')].sort())
  for (const f of all) assert.ok(statSync(join(out, f)).size <= 25 * 1024 ** 2, f)
})

test('the page is marked as the web app, and is otherwise the page of the local app', () => {
  const page = readFileSync(join(out, 'neurostats/index.html'), 'utf8')
  const [mark, wheels, bytes] = /(?<=<html) data-mode="web" data-wheels="(.*?)" data-bytes="(\d+)"/.exec(page)
  assert.deepEqual(wheels.split(' ').sort(), files(join(out, 'neurostats/wheels')).map(f => `wheels/${f}`))
  // What the worker downloads: Python, numpy, packaging and the wheels, but no library.
  assert.ok(bytes > 15e6 && bytes < 30e6, bytes)
  assert.equal(page.replace(mark, ''), readFileSync(at('../../neurostats/_pages/web/index.html'), 'utf8'))
})

test('_headers, word for word', () => {
  assert.equal(readFileSync(join(out, '_headers'), 'utf8'), `/neurostats/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  Content-Security-Policy: default-src https://pawlenartowicz.pl/neurostats/; script-src https://pawlenartowicz.pl/neurostats/ 'wasm-unsafe-eval'; connect-src https://pawlenartowicz.pl/neurostats/ blob:; worker-src https://pawlenartowicz.pl/neurostats/ blob:; img-src https://pawlenartowicz.pl/neurostats/ blob: data:; frame-src https://pawlenartowicz.pl/neurostats/ blob:; form-action https://pawlenartowicz.pl/neurostats/; base-uri https://pawlenartowicz.pl/neurostats/; frame-ancestors 'self'
`)
})

test('a wrong checksum ends the build, for a pinned file and for one of the lock file', async () => {
  const lock = JSON.parse(readFileSync(join(out, 'neurostats/pyodide/pyodide-lock.json'))).packages
  for (const sum of [pins['pyodide/python_stdlib.zip'].sha256, lock.six.sha256]) {
    const cache = mkdtempSync(join(tmp, 'cache-')), bad = mkdtempSync(join(tmp, 'bad-'))
    mkdirSync(join(cache, 'neurostats-site'))
    for (const f of readdirSync(downloads)) symlinkSync(join(downloads, f), join(cache, 'neurostats-site', f))
    rmSync(join(cache, 'neurostats-site', sum))
    writeFileSync(join(cache, 'neurostats-site', sum), 'something else')
    await assert.rejects(build(bad, { XDG_CACHE_HOME: cache }), e => e.code !== 0 && e.stderr.includes('wrong checksum'))
    assert.deepEqual(readdirSync(bad), [])
  }
})

test('a folder that holds something is left alone', async () => {
  const mine = join(tmp, 'mine')
  mkdirSync(mine)
  copyFileSync(at('pins.json'), join(mine, 'note'))
  await assert.rejects(build(mine), /is not empty/)
  assert.deepEqual(readdirSync(mine), ['note'])
})

for (const [name, launch] of Object.entries(BROWSERS)) {
  test(name, async t => {
    const browser = await launch(), page = await browser.newPage(), outside = []
    t.after(() => browser.close())
    watchRequests(page.context(), site, message => outside.push(message))
    await page.addInitScript(() => {
      window.blocked = []
      document.addEventListener('securitypolicyviolation', e => window.blocked.push(`${e.effectiveDirective} ${e.blockedURI}`))
    })
    await page.goto(site.base)

    await t.test('Python and every library start from the files of the site alone', async () => {
      assert.ok(await page.evaluate(() => crossOriginIsolated))
      const asked = []
      page.on('request', r => asked.push(r.url()))
      const version = await page.evaluate(async ([libraries, wheels]) => {
        const { loadPyodide } = await import(new URL('pyodide/pyodide.mjs', location.href))
        const py = await loadPyodide()
        await py.loadPackage(['numpy', 'packaging', ...libraries, ...wheels.map(f => new URL(f, location.href).href)])
        return py.runPython('import neurostats, nibabel, tqdm, scipy, pandas, polars, matplotlib, sklearn\nnibabel.__version__')
      }, [LIBRARIES, files(join(out, 'neurostats/wheels')).map(f => `wheels/${f}`)])
      assert.equal(version, '5.5.0')
      assert.ok(asked.length > 20)
      assert.deepEqual(await page.evaluate(() => window.blocked), [])
    })

    await t.test('another host, and another path of this host, cannot be reached', async t => {
      const hits = [], { port } = new URL(site.base)
      const other = createServer((req, res) => { hits.push(req.url); res.writeHead(200, { 'Access-Control-Allow-Origin': '*', 'Cross-Origin-Resource-Policy': 'cross-origin' }).end() })
      other.on('upgrade', (req, socket) => { hits.push(req.url); socket.destroy() })
      await new Promise(done => other.listen(0, '127.0.0.1', done))
      t.after(() => other.close())
      const there = `127.0.0.1:${other.address().port}/`, here = `127.0.0.1:${port}/other/`
      for (const url of [`http://${there}`, `http://${here}`, `ws://${there}`, `ws://${here}`]) {
        const result = await page.evaluate(async url => {
          window.blocked = []
          const outcome = await (url.startsWith('ws') ? new Promise((done, failed) => {
            Object.assign(new WebSocket(url), { onopen: done, onerror: failed })
          }) : fetch(url)).then(() => 'answered', () => 'failed')
          await new Promise(done => setTimeout(done))
          return [outcome, window.blocked.length, window.blocked[0]?.split(' ')[0]]
        }, url)
        assert.deepEqual(result, ['failed', 1, 'connect-src'], url)
      }
      assert.deepEqual(hits, [])
    })

    await t.test('the page shows its viewer in a frame, and a blob: download starts there', async () => {
      await page.evaluate(() => document.body.append(Object.assign(document.createElement('iframe'), { name: 'shown', src: 'viewer/index.html' })))
      await page.frameLocator('iframe[name=shown]').locator('#download').waitFor({ state: 'attached' })
      const frame = page.frame('shown')
      await frame.waitForFunction(() => window.viewer)
      const [download] = await Promise.all([page.waitForEvent('download', { timeout: 10000 }), frame.evaluate(() => {
        Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob(['maps'])), download: 'stat.nii.gz' }).click()
      })])
      assert.equal(download.suggestedFilename(), 'stat.nii.gz')
      assert.equal(readFileSync(await download.path(), 'utf8'), 'maps')
    })
    assert.deepEqual(outside, [])
  })
}
