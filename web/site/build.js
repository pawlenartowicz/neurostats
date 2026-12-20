// Writes the site of the web app: node build.js OUT_DIR WHEEL, where WHEEL is
// the Pyodide wheel of neurostats. Run the build in viewer/ first. Downloads
// are kept in the user's cache folder, and checked each time they are used.

import { createHash } from 'node:crypto'
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { headers } from './headers.js'

// What neurostats and nibabel need of Pyodide, loaded at the start by web/worker.js,
// and what the page offers under Libraries, COMMON in web/app.js: change together.
const START = ['numpy', 'packaging'], LIBRARIES = ['scipy', 'pandas', 'polars', 'matplotlib', 'scikit-learn']

const at = p => fileURLToPath(new URL(p, import.meta.url))
const [out, wheel] = process.argv.slice(2)
if (!wheel) throw new Error('usage: node build.js OUT_DIR WHEEL')
if (!wheel.endsWith('_wasm32.whl')) throw new Error(`${wheel} is not a Pyodide wheel`)
if (existsSync(out) && readdirSync(out).length) throw new Error(`${out} is not empty`)

const cache = join(process.env.XDG_CACHE_HOME ?? join(homedir(), '.cache'), 'neurostats-site')
mkdirSync(cache, { recursive: true })

async function verified(url, sha256) {
  const kept = join(cache, sha256), cached = existsSync(kept)
  let bytes
  if (cached) bytes = readFileSync(kept)
  else {
    const r = await fetch(url)
    if (!r.ok) throw new Error(`${url}: ${r.status}`)
    bytes = Buffer.from(await r.arrayBuffer())
  }
  if (createHash('sha256').update(bytes).digest('hex') !== sha256) throw new Error(`wrong checksum: ${cached ? kept : url}`)
  if (!cached) writeFileSync(kept, bytes)
  return bytes
}

// Everything is read and checked before the first file of the site is written.
const files = { [`wheels/${basename(wheel)}`]: readFileSync(wheel) }
const pins = JSON.parse(readFileSync(at('pins.json')))
for (const [path, { url, sha256 }] of Object.entries(pins)) files[path] = await verified(url, sha256)

const LOCK = 'pyodide/pyodide-lock.json', lock = JSON.parse(files[LOCK]).packages
async function add(names) {
  // A Set also visits what is added to it on the way.
  const needed = new Set(names)
  for (const name of needed) {
    const { file_name: file, sha256, depends } = lock[name]
    files[`pyodide/${file}`] = await verified(new URL(file, pins[LOCK].url), sha256)
    for (const d of depends) needed.add(d)
  }
}
await add(START)
// What the worker fetches at the start, for the share it shows; import() loads the .mjs files.
const bytes = Object.entries(files).reduce((sum, [path, b]) => path.endsWith('.mjs') ? sum : sum + b.length, 0)
await add(LIBRARIES)

const page = readFileSync(at('../../neurostats/_pages/web/index.html'), 'utf8')
const marked = page.replace('<html ', `<html data-mode="web" data-wheels="${Object.keys(files).filter(f => f.startsWith('wheels/')).join(' ')}" data-bytes="${bytes}" `)
if (marked === page) throw new Error('no <html ...> to mark in web/index.html')

const site = join(out, 'neurostats')
cpSync(at('../../neurostats/_pages/web'), site, { recursive: true })
cpSync(at('../../neurostats/_pages/viewer'), join(site, 'viewer'), { recursive: true })
writeFileSync(join(site, 'index.html'), marked)
// Only the site has these, so the wheel does not carry them.
for (const f of ['python.js', 'worker.js']) cpSync(at(`../${f}`), join(site, f))
for (const [path, bytes] of Object.entries(files)) {
  mkdirSync(dirname(join(site, path)), { recursive: true })
  writeFileSync(join(site, path), bytes)
}
const lines = Object.entries(headers('https://pawlenartowicz.pl/neurostats/')).map(([name, value]) => `  ${name}: ${value}\n`)
writeFileSync(join(out, '_headers'), `/neurostats/*\n${lines.join('')}`)
