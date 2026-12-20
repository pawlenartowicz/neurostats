// The page in a headless browser, against the fixtures of make_fixtures.py.
// The expected values are read from the NIfTI files here, without NiiVue. The
// server sends the headers of the public site, so its policy holds here too.

import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { gunzipSync } from 'node:zlib'
import { chromium } from 'playwright'
import { headers } from '../../web/site/headers.js'
import { mmAt } from '../maps.js'

const at = p => fileURLToPath(new URL(p, import.meta.url))
const TYPES = { html: 'text/html', js: 'text/javascript', css: 'text/css', json: 'application/json' }
let server, browser, base

before(async () => {
  assert.ok(existsSync(at('fixtures/tfce/view.json')), 'run make_fixtures.py first')
  server = createServer((req, res) => {
    const path = new URL(req.url, 'http://x').pathname
    const file = path.startsWith('/fixtures/') ? at('.' + path) : at('../../neurostats/_pages/viewer' + (path === '/' ? '/index.html' : path))
    if (!existsSync(file)) return res.writeHead(404).end()
    res.writeHead(200, { 'Content-Type': TYPES[file.split('.').pop()] ?? 'application/octet-stream', ...headers(base) }).end(readFileSync(file))
  })
  await new Promise(done => server.listen(0, '127.0.0.1', done))
  base = `http://127.0.0.1:${server.address().port}/`
  browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
})
after(async () => { await browser?.close(); server?.close() })

function nifti(path) {
  const b = gunzipSync(readFileSync(at(`fixtures/${path}`))), start = b.readFloatLE(108)
  const dims = [1, 2, 3].map(k => b.readInt16LE(40 + 2 * k))
  const A = [0, 1, 2].map(r => [0, 1, 2, 3].map(c => b.readFloatLE(280 + 16 * r + 4 * c)))
  const data = new Float32Array(b.buffer.slice(b.byteOffset + start, b.byteOffset + start + 4 * dims[0] * dims[1] * dims[2]))
  return { dims, A, data }
}

async function open(t, name) {
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } }), errors = []
  t.after(() => page.close())
  page.on('console', m => m.type() === 'error' && errors.push(m.text()))
  page.on('pageerror', e => errors.push(e.message))
  await page.goto(`${base}?data=fixtures/${name}/view.json`)
  await page.waitForFunction(() => window.viewer.ready || document.getElementById('message').textContent.startsWith('The viewer'))
  assert.deepEqual(errors, [])
  return page
}
const text = (page, id) => page.locator(`#${id}`).textContent()
const passing = page => page.evaluate(() => Array.from(window.viewer.nv.volumes[2].img, (v, i) => (v ? i : -1)).filter(i => i >= 0))
const minus = s => s.replace('-', '−')

for (const [name, stat, p] of [['fdr', 'stat', 'fdr_q'], ['fwe', 'stat', 'fwe_p_fwe'], ['tfce', 'stat', 'tfce_p_fwe'], ['bca', 'local_z', 'local_p_fwe']]) {
  test(`${name}: what is drawn and read out is what the files hold`, async t => {
    const page = await open(t, name)
    const map = nifti(`${name}/${stat}.nii.gz`), ps = nifti(`${name}/${p}.nii.gz`)
    const pass = [...map.data.keys()].filter(i => ps.data[i] <= Math.fround(0.05) && map.data[i] !== 0)
    assert.ok(pass.length > 0)
    assert.deepEqual(await passing(page), pass)

    const best = pass.reduce((a, i) => (Math.abs(map.data[i]) > Math.abs(map.data[a]) ? i : a))
    const place = await text(page, 'place'), mm = mmAt(best, map.A, map.dims)
    assert.ok(place.startsWith(minus(`x ${mm[0]}`)), place)
    assert.ok(place.includes(minus(map.data[best].toFixed(2))) && (ps.data[best] < 1e-4 || place.includes(ps.data[best].toFixed(4))), place)

    // A click elsewhere: the voxel under the crosshair, not the mirrored one.
    const i = pass[0], spot = mmAt(i, map.A, map.dims)
    await page.evaluate(mm => window.viewer.nv.setCrosshairPos(mm), spot)
    await page.waitForFunction(v => document.getElementById('place').textContent.includes(v), minus(map.data[i].toFixed(2)))
  })
}

test('nothing passes: a message, and the crosshair on the strongest voxel', async t => {
  const page = await open(t, 'nothing')
  assert.equal(await text(page, 'message'), 'nothing at or below .05')
  const map = nifti('nothing/stat.nii.gz')
  const best = map.data.reduce((a, v, i) => (Math.abs(v) > Math.abs(map.data[a]) ? i : a), 0)
  assert.ok((await text(page, 'place')).includes(minus(map.data[best].toFixed(2))))
})

test('the threshold follows the map, the level and the choice of size', async t => {
  const page = await open(t, 'bca')
  await page.selectOption('#map', 'shared z')
  assert.equal(await page.inputValue('#by'), 'none')
  const shared = nifti('bca/shared_z.nii.gz').data
  await page.waitForFunction(n => window.viewer.nv.volumes[2].img.filter(v => v).length === n, shared.filter(v => v).length)
  await page.selectOption('#by', 'abs')
  await page.waitForFunction(n => window.viewer.nv.volumes[2].img.filter(v => v).length === n, shared.filter(v => Math.abs(v) >= 3).length)
  await page.selectOption('#map', 'local z')
  assert.equal(await page.inputValue('#by'), 'p FWE (local)')
})

test('empty voxels stay white', async t => {
  const page = await open(t, 'tfce')
  await page.selectOption('#layout', '0')
  await page.waitForTimeout(300)
  const [corner, middle] = await page.evaluate(() => {
    const { data, width, height } = window.viewer.nv.getCanvasImage()
    // Inside the slice but outside the ellipsoid, then the centre.
    const px = (x, y) => Array.from(data.slice(4 * (Math.round(y) * width + Math.round(x)), 4 * (Math.round(y) * width + Math.round(x)) + 3))
    const side = height * 20 / 24
    return [px(width / 2 - side / 2 + side * 0.06, height * 0.06), px(width / 2 + 12, height / 2 + 12)]
  })
  assert.deepEqual(corner, [255, 255, 255])
  assert.notDeepEqual(middle, [255, 255, 255])
})

test('an own background: taken on the same grid, refused on another', async t => {
  const page = await open(t, 'fwe')
  await page.locator('summary').click()
  await page.setInputFiles('#own', at('fixtures/other_grid.nii.gz'))
  await page.waitForFunction(() => document.getElementById('message').textContent.includes('not on the grid'))
  const before = await passing(page)
  await page.setInputFiles('#own', at('fixtures/own.nii.gz'))
  await page.waitForFunction(() => window.viewer.nv.volumes[0].opacity === 1 && !document.getElementById('message').textContent)
  assert.deepEqual(await passing(page), before)
})

test('save picture and download maps', async t => {
  const page = await open(t, 'fdr')
  const [picture] = await Promise.all([page.waitForEvent('download'), page.click('#picture')])
  assert.match(picture.suggestedFilename(), /\.png$/)
  const names = []
  page.on('download', d => names.push(d.suggestedFilename()))
  await page.click('#download')
  await page.waitForTimeout(500)
  assert.deepEqual(names.sort(), ['fdr_q.nii.gz', 'stat.nii.gz'])
})

test('maps at blob: addresses: the voxels of the folder, and downloads named by the file', async t => {
  const page = await open(t, 'tfce')
  await page.evaluate(async () => {
    const folder = 'fixtures/tfce/', view = await (await fetch(`${folder}view.json`)).json()
    for (const m of [view.background, ...view.maps]) m.address = URL.createObjectURL(await (await fetch(folder + m.file)).blob())
    const data = URL.createObjectURL(new Blob([JSON.stringify(view)]))
    document.body.append(Object.assign(document.createElement('iframe'), { name: 'shown', src: `./?data=${encodeURIComponent(data)}` }))
  })
  const frame = await (await page.waitForSelector('iframe[name=shown]')).contentFrame()
  await frame.waitForFunction(() => window.viewer?.ready)
  assert.deepEqual(await passing(frame), await passing(page))
  assert.equal(await text(frame, 'place'), await text(page, 'place'))
  // The name chooses the reader, as a blob: address has no extension.
  assert.equal(await frame.evaluate(() => window.viewer.nv.volumes[0].name), 'background.nii.gz')
  const background = page => page.evaluate(() => Array.from(window.viewer.nv.volumes[0].img))
  assert.deepEqual(await background(frame), await background(page))
  const names = []
  page.on('download', d => names.push(d.suggestedFilename()))
  await frame.evaluate(() => document.getElementById('download').click())
  await page.waitForTimeout(500)
  assert.deepEqual(names.sort(), ['fdr_q.nii.gz', 'fwe_p_fwe.nii.gz', 'stat.nii.gz', 'tfce_p_fwe.nii.gz'])
})

test('a map at an address that is not of this site is refused', async t => {
  const page = await browser.newPage(), view = JSON.parse(readFileSync(at('fixtures/fdr/view.json')))
  t.after(() => page.close())
  for (const change of [{ address: 'javascript:alert(1)' }, { file: 'javascript:alert(1)' }, { address: 'data:,x' }, { address: 'http://127.0.0.1:1/x.nii.gz' }]) {
    await page.route(url => url.pathname.endsWith('/view.json'), r => r.fulfill({ json: { ...view, maps: [view.maps[0], { ...view.maps[1], ...change }] } }))
    await page.goto(`${base}?data=fixtures/fdr/view.json`)
    await page.waitForFunction(() => document.getElementById('message').textContent.includes('is not an address of this site'))
  }
})

test('Enter in a field does not send the form', async t => {
  const page = await open(t, 'fdr')
  await page.evaluate(() => { window.same = true })
  await page.fill('#level', '0.01')
  await page.press('#level', 'Enter')
  await page.waitForTimeout(200)
  assert.deepEqual([await page.evaluate(() => window.same), await page.inputValue('#level')], [true, '0.01'])
})

test('without WebGL2 the page says so', async t => {
  const page = await browser.newPage()
  t.after(() => page.close())
  await page.addInitScript(() => { HTMLCanvasElement.prototype.getContext = () => null })
  await page.goto(`${base}?data=fixtures/fdr/view.json`)
  await page.waitForFunction(() => document.getElementById('message').textContent.startsWith('This viewer needs WebGL2'))
})
