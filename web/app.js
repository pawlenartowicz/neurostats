// The page of the app. Python, behind a server or in a worker, keeps for each
// part the code that made what is in memory (`now.parts`); the page keeps the code
// as it stands (`P`), and the colour of a part comes from both.

import { codeFor, readCode } from './code.js'

const $ = q => document.querySelector(q)
const E = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))
const sleep = ms => new Promise(done => setTimeout(done, ms))

// The site, where Python runs in a worker of the page (python.js), and not the
// page of a local server.
const web = document.documentElement.dataset.mode === 'web'

// From the link; the session keeps them for a reload and for the way back. A
// link replaces them all: an app can get the port of an earlier one.
const query = new URLSearchParams(location.search)
const kept = name => {
  // The site has no server, whatever a link to it says.
  if (web) return null
  const v = query.has('token') ? query.get(name) : sessionStorage.getItem(name)
  if (v === null) sessionStorage.removeItem(name)
  else sessionStorage.setItem(name, v)
  return v
}
const token = kept('token') ?? '', banner = kept('banner'), back = kept('back')
// The token stays out of the address bar and the history.
history.replaceState(null, '', location.pathname)
// The app on this computer, when this page is of an app on a server.
const home = back?.startsWith('http://127.0.0.1:') ? new URL(back).origin + '/' : null

const P = [
  { name: 'My code', uses: [] },
  { name: 'Brain data', uses: [0], popup: brainPopup, ask: 'Choose data', hint: 'One image per subject' },
  { name: 'Behaviour', uses: [0], popup: behaviorPopup, ask: 'Choose table', hint: 'A table with one row per subject' },
  { name: 'Check data', uses: [1, 2], hint: 'Do the images and the rows belong together?', code: 'ns.check_data(brain, behavior)' },
  { name: 'Analysis', uses: [0, 1, 2], popup: analysisPopup, ask: 'Choose analysis', hint: 'What to test, and how' },
  { name: 'Visualise', uses: [1, 4], hint: 'Maps of the result', code: 'res.view(background=brain.background_map)' },
]
for (const p of P) Object.assign(p, { code: p.code ?? '' })
const ALWAYS = ['import numpy as np', 'import neurostats as ns']
// The site has these as files, which site/build.js puts there (change together), and
// nothing else can be installed there. nilearn is not among them.
const COMMON = ['nibabel as nib', 'scipy', 'pandas as pd', 'polars as pl', 'nilearn', 'matplotlib.pyplot as plt', 'sklearn'].filter(l => !web || l !== 'nilearn')
let libraries = []
const importsCode = () => [...ALWAYS, ...libraries.map(l => `import ${l}`)].join('\n')

// --- requests -----------------------------------------------------------------

const nothing = () => P.map(() => ({ ran: null, failed: null, tried: null, stale: false, facts: null, output: '', view: null, restored: false }))
let now = { parts: nothing(), running: null, version: '' }
// The part whose run request is open, and the number of answers taken so far.
let pending = null, taken = 0

class Gone extends Error {}

// The site only: what the load of Python has come to, null once it is ready, and
// what tries a failed load again.
let starting = web ? 'Python is loading' : null, again = null
function told(line, retry = null) {
  starting = line
  again = retry
  say('lost', again ? waits() : '')
  // Python may have ended, and nobody has asked for the state of the new one.
  if (line) now = { ...now, parts: nothing() }
  else refresh()
  draw()
}
// What a request to Python waits for, as HTML; empty for nothing. The server of a
// local app answers while a part runs.
const waits = () => starting ? E(starting) + (again ? ' <button class="b" type="button" data-again>Try again</button>' : '')
  : web && now.running !== null ? 'Waits for the run to end' : ''
document.addEventListener('click', e => { if (e.target.closest('[data-again]')) again?.() })
// A new address each time: a browser may keep the failure of an import.
const startPython = (n = 0) => import(`./python.js${n ? `?${n}` : ''}`).then(m => m.startPython(told, text => say('note', E(text)))).catch(() => new Promise(done => {
  told('Python could not be loaded', () => { told('Python is loading'); done(startPython(n + 1)) })
}))
const python = web && startPython()
// The files that Python has, by name.
let given = new Map()
if (web) python.then(p => { given = p.chosen })

// Sends a request and gives its answer as { status, data }: `data` is a Blob for
// a file, else what the JSON holds, which is { error } for a request that failed.
// Throws when no answer comes.
const send = web ? async (...request) => (await python).send(...request) : async (method, path, body) => {
  const r = await fetch(`api/${path}`, { method, headers: { 'X-Token': token }, body: body && JSON.stringify(body) })
  return { status: r.status, data: await (r.headers.get('Content-Type') === 'application/json' ? r.json() : r.blob()) }
}

async function api(method, path, body) {
  let r
  try {
    r = await send(method, path, body)
  } catch {
    lost()
    throw new Gone()
  }
  if (r.status === 403) {
    say('lost', home ? `The app on the server was restarted. <a href="${E(home)}">Back to the app on this computer</a>` : 'This page does not belong to the app that runs now. Open the link that the app printed.')
    throw new Gone()
  }
  if (r.status !== 200) throw new Error(r.data.error)
  return r.data
}
const post = (path, body = {}) => api('POST', path, body)

function take(state) {
  taken++
  now = { ...now, ...state }
  now.running ??= pending
  draw()
}

async function refresh() {
  const before = taken, state = await api('GET', 'state')
  // An answer that came in the meantime is newer than this one.
  if (before === taken) take(state)
  // Another page may have started a run.
  follow()
}

// While a part runs, also one started before a reload, its state is asked for again.
let following = null
// Started only while a part runs: a loop that ended before its first await
// would set `following = null` before `??=` stores the promise, and
// `following` would keep the finished one.
const follow = () => {
  if (now.running !== null) following ??= (async () => {
    while (now.running !== null) {
      await sleep(700)
      await refresh().catch(() => losing)
    }
    following = null
  })()
}

// No answer: say so, and ask until there is one.
let losing = null
const lost = () => losing ??= (async () => {
  for (let first = true; ; first = false) {
    try {
      const { status, data } = await send('GET', 'state')
      losing = null
      if (status === 200) {
        say('lost', '')
        take(data)
        follow()
      } else {
        refresh().catch(() => {})
      }
      return
    } catch {
      if (!first) say('lost', home ? `Connection lost, the app is still running on the server. <a href="${E(home)}">To the app on this computer</a>` : 'The app does not answer. Is it still running?')
      await sleep(first ? 500 : 3000)
    }
  }
})()

const say = (id, html) => { $(`#${id}`).innerHTML = html; $(`#${id}`).hidden = !html }
// Runs what a button does, and shows an error it did not handle.
const act = async job => {
  say('note', '')
  try { await job() } catch (e) { if (!(e instanceof Gone)) say('note', E(e.message)) }
}

// --- the state of a part --------------------------------------------------------

function colour(i) {
  const p = P[i], s = now.parts[i], failed = s.failed !== null && s.tried === p.code
  if (i === 0 && !p.code.trim()) return 'green'
  if (s.ran === null) return s.failed === null ? 'grey' : 'red'
  if (failed) return i === 4 ? 'yellow' : 'red'
  return s.ran === p.code && !s.stale ? 'green' : 'yellow'
}
// A result read back from disk comes with all that Visualise needs.
const uses = i => i === 5 && now.parts[4].restored ? [4] : P[i].uses
const absent = i => ['grey', 'red'].includes(colour(i))
// The parts to run before part i, in order, and the changed ones they and i use.
const need = i => [...new Set(uses(i).filter(absent).flatMap(j => [...need(j), j]))].sort()
const changed = i => [...new Set([i, ...need(i)].flatMap(uses))].filter(j => colour(j) === 'yellow').sort()
const ready = i => Boolean(P[i].code.trim()) && need(i).every(j => P[j].code.trim()) && !(i === 5 && noMap())
const noMap = () => readCode(4, P[4].code).method === 'mean_test'
const list = parts => parts.map(j => P[j].name.toLowerCase()).join(' and ')

// Undo points: the codes a Done or a run has set.
function point(p) {
  if (p.points[p.at] === p.code) return
  p.points = [...p.points.slice(0, p.at + 1), p.code]
  p.at++
}

// The site only: the end of the last choice of files, null when Python has them all.
let choosing = null
// Waits for the chosen files before part i runs: until Python has them, the state
// does not say which parts they make out of date. The part counts as running
// meanwhile, so that no other starts. While Python still loads nothing is in
// memory, and the run waits behind the files anyway.
async function filesThere(i) {
  while (choosing && !starting && !stopped) {
    pending = i
    now = { ...now, running: i }
    draw()
    await Promise.race([choosing, new Promise(done => { wake = done })])
    pending = null
    now = { ...now, running: null }
    draw()
  }
}

// Whether Stop was pressed since the last click on Run: no further part starts then.
// `wake` ends the wait for the files.
let stopped = false, wake = () => {}

async function run(i) {
  if (now.running !== null) return
  stopped = false
  await filesThere(i)
  if (stopped) return
  let old = false
  const yellow = changed(i)
  if (yellow.length) {
    const answer = await askOld(yellow)
    if (!answer) return
    old = answer === 'old'
  }
  for (;;) {
    await filesThere(i)
    if (stopped) return
    // Looked up again each time: a run can clear a part or make it out of date.
    const [next] = [...need(i), ...(old ? [] : changed(i))].sort()
    if (next === undefined) break
    if (!await runOne(next)) return
  }
  if (await runOne(i) && i === 5 && !stopped) await show(true)
}

// Runs one part and returns whether it succeeded.
async function runOne(i) {
  const p = P[i], code = p.code
  if (now.parts[i].ran !== code) point(p)
  pending = i
  taken++
  now = { ...now, running: i }
  const answer = post('run', { part: i, code, imports: importsCode() })
  draw()
  follow()
  try {
    const state = await answer
    pending = null
    take(state)
  } catch (e) {
    pending = null
    if (!(e instanceof Gone)) {
      await refresh()
      throw e
    }
    // The run goes on without the request.
    await losing
    await following
  }
  const s = now.parts[i]
  return s.ran === code && s.failed === null
}

const askOld = parts => new Promise(done => {
  const names = parts.map(j => P[j].name).join(' and '), one = parts.length === 1
  const d = popup(`<h2>${names} ${one ? 'has' : 'have'} changed since ${one ? 'it was' : 'they were'} loaded</h2>
    <div class="body"><p>The data in memory are from before the change.</p></div>
    <div class="end"><button class="b" value="">Cancel</button><button class="b" value="old">Use the old data</button><button class="b main" value="new">Rerun ${names} first</button></div>`, false)
  d.onclose = () => done(d.returnValue)
})

// --- drawing ---------------------------------------------------------------------

const PLACEHOLDER = ['# your own functions and loaders', '# choose data, or write: brain = ns.Volume(...)', '# choose a table, or write: behavior = ns.Behavior(...)', '', '# choose an analysis, or write: res = brain.glm(behavior).tfce()', '']
// The command of each step: not run, up to date, changed.
const COMMAND = [['Run', 'Done', 'Run again'], ['Load', 'Loaded', 'Load again'], ['Load', 'Loaded', 'Load again'], ['Check', 'Checked', 'Check again'], ['Run', 'Done', 'Run again'], ['Show', 'Open', 'Show again']]
const icon = d => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}"/></svg>`
const ICON = { grey: icon('M5 3.2v9.6L12.5 8z'), green: icon('M3 8.5l3.2 3.2L13 4.8'), yellow: icon('M13 8a5 5 0 1 1-1.6-3.7M13 2.5v3h-3'), red: icon('M4 4l8 8M12 4l-8 8'), next: icon('M6 3.5L10.5 8 6 12.5'), stop: icon('M4.5 4.5h7v7h-7z') }
const METHOD = { glm: 'GLM / OLS', bca: 'BCA', mean_test: 'Brain mean' }, CORRECTION = { tfce: 'TFCE', fwe: 'single voxels', fdr: 'FDR' }

// What the code of a part chooses, in words; `null` for nothing chosen.
function chosen(i) {
  const p = P[i]
  if (!p.popup || !p.code.trim()) return null
  const s = readCode(i, p.code)
  if (s.custom) return 'Custom code'
  if (i === 1) return `${s.pattern} in ${s.root}`
  if (i === 2) return `${s.score}${s.confounds.length ? ` with ${s.confounds.join(', ')}` : ''}, from ${s.path}`
  return s.method === 'glm' ? `${METHOD.glm}, ${CORRECTION[s.correction]}` : METHOD[s.method]
}
// The site only: the files in the code of a popup that were not chosen on this page, as
// after a reload. Of a path below a folder it is the folder.
// shortcut: a folder that the user's own code made counts as not chosen; ask Python if it matters.
function missing(i) {
  if (!web) return ''
  const { root, mask, path } = readCode(i, P[i].code), names = new Map()
  for (const [written, kind] of [[root, 'folder'], [mask, 'file'], [path, 'file']]) {
    if (typeof written !== 'string') continue
    const p = written.replace(/^(\.\/+)+/, ''), name = p.startsWith('/') ? p : p.split('/')[0]
    if (name && name !== '.' && !given.has(name)) names.set(name, name === p ? kind : 'folder')
  }
  return [...names].map(([name, kind]) => `the ${kind} \`${name}\``).join(' and ')
}
const lastLine = s => s.trim().split('\n').pop()
// The result of a part in one line.
function fact(i) {
  const s = now.parts[i]
  if (i === 3) return lastLine(s.output)
  if (i === 4) return (/^p = .*$/m.exec(s.facts) ?? [''])[0].replace(/ {2,}/g, ', ')
  return s.facts ?? ''
}
function line(i, c) {
  const p = P[i], s = now.parts[i], what = chosen(i)
  if (now.running === i) return starting ?? (choosing ? 'Getting the files …' : 'Running …')
  if (i === 5 && noMap()) return 'No map for this analysis'
  if (i === 5 && loading) return 'Loading the maps …'
  if (c === 'red') return lastLine(s.failed)
  const files = missing(i)
  if (c === 'grey' && files) return `Choose ${files}${p.code === p.restored ? ' again' : ''}`
  const parts = [what]
  if (c === 'yellow') parts.push(i === 4 && s.failed !== null && s.tried === p.code ? `${lastLine(s.failed).replace(/\.$/, '')}. The result in memory is from the run before` : s.stale && s.ran === p.code ? 'My code has changed since it ran' : 'Changed since it ran')
  if (c === 'green') parts.push(fact(i))
  return parts.filter(Boolean).join('. ') || p.hint
}

// Where the last run was started, 'ui' or 'script': the bar of a running part shows only there.
let from = 'ui'
function bar(i) {
  const x = now.parts[i].progress
  if (starting) return `<span>${E(starting)}</span>`
  return x == null ? null : `<span class="bar"><progress max="1" value="${E(x)}"></progress>${Math.round(100 * x)}%</span>`
}

function tools(i) {
  const p = P[i], edited = p.points[p.at] !== p.code, t = []
  if (p.at || edited) t.push('undo')
  if (p.at < p.points.length - 1 && !edited) t.push('redo')
  if ((now.parts[i].ran !== null || now.parts[i].failed !== null) && now.running === null) t.push('clear')
  return t.map(a => `<button class="q" data-a="${a}" data-i="${i}" aria-label="${a} ${P[i].name}">${a[0].toUpperCase()}${a.slice(1)}</button>`).join('')
}

// The text of a step, which changes while a part runs, apart from its buttons.
function face(i) {
  const p = P[i], c = colour(i), before = need(i), running = now.running === i
  const also = c !== 'green' && before.length && ready(i) && now.running === null ? `<small>Runs ${list(before)} first</small>` : ''
  const shown = running && from === 'ui' && bar(i)
  return `<b>${p.name}</b>${shown || `<span>${E(line(i, c))}</span>`}${also}`
}
function step(i) {
  const p = P[i], c = colour(i), what = chosen(i), running = now.running === i, face = '<span class="face"></span>'
  const label = c === 'red' ? 'Failed' : COMMAND[i][['grey', 'green', 'yellow'].indexOf(c)]
  return `<div class="cmd ${c}">${p.popup
    ? `<button class="pick ${what === null ? 'todo' : ''}" data-a="popup" data-i="${i}">${face}<span class="ask">${what === null ? p.ask : 'Change'}${ICON.next}</span></button>`
    : `<div class="pick">${face}</div>`}${running
    ? `<button class="go" data-a="stop" data-i="${i}">${ICON.stop}Stop</button>`
    : `<button class="go" data-a="run" data-i="${i}" ${ready(i) && now.running === null ? '' : 'disabled'}>${ICON[c]}${label}</button>`}</div><div class="tools">${tools(i)}</div>`
}

// Python code with a tag around each kind of word.
function coloured(code) {
  let out = '', k = 0
  for (const m of code.matchAll(/(#[^\n]*)|("""[\s\S]*?"""|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|\b(import|from|as|def|return|for|in|if|elif|else|while|with|lambda|class|not|and|or|is|try|except|raise|True|False|None)\b|\b(\d[\d_.]*)|([A-Za-z_]\w*)(?=\()|([A-Za-z_]\w*)(?==[^=])/g)) {
    const kind = 'csknfa'[m.slice(1).findIndex(x => x !== undefined)]
    out += `${E(code.slice(k, m.index))}<i class="${kind}">${E(m[0])}</i>`
    k = m.index + m[0].length
  }
  return out + E(code.slice(k))
}
const numbers = (from, n) => Array.from({ length: n }, (_, k) => from + k).join('\n')

$('#cells').innerHTML = P.map((p, i) => `<div class="cell" data-i="${i}"><div class="mark"><span class="ln"></span><label for="t${i}"># %% ${p.name}</label><span class="lens"></span></div><div class="src"><pre class="lns"></pre><div class="ed"><pre class="hl" aria-hidden="true"></pre><textarea id="t${i}" data-i="${i}" rows="1" spellcheck="false" autocapitalize="off" placeholder="${PLACEHOLDER[i]}"></textarea></div></div><output class="out"></output></div>`).join('')
$('#steps').innerHTML = P.slice(1).map((p, i) => `<li data-i="${i + 1}"></li>`).join('')

function status() {
  const c = P.map((p, i) => colour(i))
  if (c.slice(1, 5).includes('yellow')) return 'Changed since it ran'
  if (c[4] === 'green') return 'Analysis done'
  if (c[1] === 'green' && c[2] === 'green') return 'Data loaded'
  return P[1].code.trim() || P[2].code.trim() ? 'Data chosen, not loaded' : 'No data yet'
}

function draw() {
  const focus = { ...document.activeElement?.dataset }, inSteps = Boolean(document.activeElement?.closest('#ui'))
  const set = (e, text) => { if (e.textContent !== text) e.textContent = text }
  // Written only when it changes: a click is lost when its button is replaced
  // between mouse down and mouse up.
  const put = (e, html) => { if (e.written !== html) e.innerHTML = e.written = html }
  set($('#status'), status())
  $('#export-results').disabled = now.parts[4].ran === null || now.running !== null
  $('#imports').innerHTML = coloured(importsCode())
  let at = importsCode().split('\n').length + 1
  $('#imports-lines').textContent = numbers(1, at++)
  for (const cell of document.querySelectorAll('.cell')) {
    const i = +cell.dataset.i, p = P[i], s = now.parts[i], c = colour(i), q = x => cell.querySelector(x), n = p.code.split('\n').length + 1
    if (q('textarea').value !== p.code) q('textarea').value = p.code
    const grey = i === 0 && s.ran === null && c === 'green'
    for (const k of ['grey', 'green', 'yellow', 'red']) cell.classList.toggle(k, k === (grey ? 'grey' : c))
    q('.ln').textContent = at++
    q('.lns').textContent = numbers(at, n)
    at += n
    q('.hl').innerHTML = `${coloured(p.code || PLACEHOLDER[i])}\n`
    const command = now.running === i ? `<button class="q" data-a="stop" data-i="${i}" aria-label="Stop: ${p.name}">Stop</button>`
      : i || p.code.trim() || s.ran ? `<button class="q" data-a="run" data-i="${i}" ${(ready(i) || i === 0) && now.running === null ? '' : 'disabled'} aria-label="${s.ran === null ? 'Run cell' : 'Run again'}: ${p.name}">${s.ran === null ? 'Run cell' : 'Run again'}</button>` : ''
    put(q('.lens'), command + tools(i))
    const shown = now.running === i && from === 'script' && bar(i)
    if (shown) q('.out').innerHTML = shown
    else set(q('.out'), [s.output, s.facts, s.failed].filter(Boolean).map(x => x.trimEnd()).join('\n\n'))
  }
  for (const li of document.querySelectorAll('#steps li')) {
    put(li, step(+li.dataset.i))
    put(li.querySelector('.face'), face(+li.dataset.i))
  }
  for (const e of document.querySelectorAll('.waits')) if (waits()) put(e, waits())
  // The buttons may be new elements, so the focus goes back to the same one.
  if (focus.a && !document.activeElement?.dataset.a) document.querySelector(`${inSteps ? '#ui' : '#script'} [data-a="${focus.a}"][data-i="${focus.i}"]:enabled`)?.focus()
}

// --- the script ------------------------------------------------------------------

// The script is kept in this browser, or by the app when that runs on a server,
// so that it outlives the connection.
let saving
function save() {
  const script = () => ({ codes: P.map(p => p.code), imports: libraries })
  // At once: an edit that waits is lost when the page is left.
  if (!home) return localStorage.setItem('neurostats-script', JSON.stringify(script()))
  clearTimeout(saving)
  // Saved again, with the edits since, when a lost connection is back.
  saving = setTimeout(() => api('PUT', 'script', script()).catch(() => losing?.then(save)), 250)
}
async function restore() {
  let script = null
  if (!home) script = JSON.parse(localStorage.getItem('neurostats-script') ?? '{}')
  while (!script) {
    try {
      script = await api('GET', 'script')
    } catch (e) {
      // Asked again when the connection is back.
      if (!losing) throw e
      await losing
    }
  }
  script.codes?.forEach((code, i) => { P[i].code = P[i].restored = code })
  libraries = script.imports ?? []
}
const edited = () => { save(); draw() }

for (const t of document.querySelectorAll('.cell textarea')) t.oninput = () => { P[t.dataset.i].code = t.value; edited() }

const DO = {
  run: i => i === 5 && colour(5) === 'green' && now.parts[5].view ? show(true) : run(i),
  stop: () => { stopped = true; wake(); return post('stop') },
  popup: i => P[i].popup(),
  clear: async i => take(await post('clear', { part: i })),
  undo: i => { const p = P[i]; if (p.points[p.at] !== p.code) point(p); p.code = p.points[--p.at]; edited() },
  redo: i => { const p = P[i]; p.code = p.points[++p.at]; edited() },
}
$('#cols').addEventListener('click', e => {
  const b = e.target.closest('button[data-a]')
  if (b?.dataset.a === 'run') from = b.closest('#ui') ? 'ui' : 'script'
  if (b) act(() => DO[b.dataset.a](+b.dataset.i))
})
// A step and its cell light up together.
const light = i => document.querySelectorAll('.cell, #steps li').forEach(e => e.classList.toggle('hot', e.dataset.i === i))
for (const t of ['pointerover', 'focusin']) $('#cols').addEventListener(t, e => light(e.target.closest('.cell, #steps li')?.dataset.i))
$('#cols').addEventListener('pointerleave', () => light())

if (web) for (const e of document.querySelectorAll('#lib > :not(#lib-list)')) e.hidden = true
function drawLibraries() {
  const others = [...new Set([...COMMON, ...libraries])]
  $('#lib-list').innerHTML = [...ALWAYS.map(l => `<label><input type="checkbox" checked disabled> ${l.slice(7)}</label>`), ...others.map(l => `<label><input type="checkbox" value="${E(l)}" ${libraries.includes(l) ? 'checked' : ''}> ${E(l)}</label>`)].join('')
}
$('#libs').onclick = () => { $('#libs').setAttribute('aria-expanded', $('#lib').hidden); $('#lib').hidden = !$('#lib').hidden }
$('#lib-list').onchange = e => { libraries = e.target.checked ? [...libraries, e.target.value] : libraries.filter(l => l !== e.target.value); edited() }
$('#lib').onsubmit = e => {
  e.preventDefault()
  const l = $('#lib-new').value.trim().replace(/^import\s+/, '').replace(/\s+/g, ' ')
  const ok = /^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*( as [A-Za-z_]\w*)?$/.test(l)
  $('#lib-bad').textContent = ok ? '' : 'Write the name of a package, or: name as alias'
  if (!ok) return
  if (!libraries.includes(l)) libraries = [...libraries, l]
  $('#lib-new').value = ''
  drawLibraries()
  edited()
}

// --- export ------------------------------------------------------------------------

function download(blob, name) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
$('#export-script').onclick = () => act(() => {
  const cells = P.filter(p => p.code.trim()).map(p => `# %% ${p.name}\n${p.code}`)
  download(new Blob([`${[importsCode(), ...cells].join('\n\n')}\n`]), 'analysis.py')
  say('note', [
    web && 'Run the script from the folder that holds the image folder and the table.',
    P.some((p, i) => colour(i) === 'yellow') && 'The results in memory do not come from the script as it stands: a part has changed since it ran.',
  ].filter(Boolean).join(' '))
})
$('#export-results').onclick = () => act(async () => download(await api('GET', 'results.zip'), 'results.zip'))

// --- views ---------------------------------------------------------------------------

$('#mode').onclick = e => {
  const m = e.target.dataset.m
  if (!m) return
  for (const b of $('#mode').children) b.setAttribute('aria-pressed', b === e.target)
  $('#box').className = m
}
const grip = $('#grip')
function moveGrip(x) {
  const r = $('#box').getBoundingClientRect(), w = Math.max(25, Math.min(65, (x - r.left) / r.width * 100))
  $('#box').style.setProperty('--split', `${w}%`)
  grip.setAttribute('aria-valuenow', Math.round(w))
}
grip.onpointerdown = e => { grip.setPointerCapture(e.pointerId); grip.onpointermove = m => moveGrip(m.clientX) }
grip.onpointerup = () => { grip.onpointermove = null }
grip.onkeydown = e => {
  const d = { ArrowLeft: -40, ArrowRight: 40 }[e.key]
  if (d) { e.preventDefault(); moveGrip(grip.getBoundingClientRect().left + 5 + d) }
}
// The view in the viewer, the addresses of its maps, those of earlier views, and
// the load that goes on: { view, done }.
let shown = null, addresses = [], stale = [], loading = null
const release = urls => { for (const url of urls.splice(0)) URL.revokeObjectURL(url) }
// The page with the earlier maps is gone only now.
$('#vis').onload = () => release(stale)

// Gives the maps of the latest view to the viewer, and returns whether it did.
// A load of the same view that goes on already is used.
function load() {
  const { view } = now.parts[5]
  if (loading?.view !== view) {
    const mine = loading = { view }
    mine.done = fetchMaps(mine).finally(() => {
      if (loading === mine) loading = null
      draw()
    })
    draw()
  }
  return loading.done
}

async function fetchMaps(mine) {
  const { view } = mine, made = []
  const address = blob => { made.push(URL.createObjectURL(blob)); return made.at(-1) }
  let data, failed = null
  try {
    const what = await api('GET', 'view/view.json')
    for (const m of [...what.maps, ...(what.background ? [what.background] : [])]) m.address = address(await api('GET', `view/${m.file}`))
    data = address(new Blob([JSON.stringify(what)], { type: 'application/json' }))
  } catch (e) {
    failed = e
  }
  try {
    if (failed instanceof Gone) throw failed
    // The files have the same names in every view, so these may be of two views
    // when there is a new one by now, also from another page.
    await refresh()
    if (mine !== loading || now.running === 5) return false
    if (now.parts[5].view !== view) return now.parts[5].view !== null && await load()
    if (failed) throw failed
    stale.push(...addresses)
    addresses = made.splice(0)
    shown = view
    $('#vis').src = `viewer/?data=${encodeURIComponent(data)}`
    return true
  } finally {
    release(made)
  }
}

async function show(on) {
  const { view } = now.parts[5]
  if (on && !view) return
  // Maps that are there already stay, with what the user has set in the viewer.
  if (on && view !== shown && !await load()) return
  for (const id of ['vis', 'back']) $(`#${id}`).hidden = !on
  for (const id of ['cols', 'mode']) $(`#${id}`).hidden = on
}
$('#back').onclick = () => show(false)

// --- popups ----------------------------------------------------------------------------

function popup(html, big = true, d = $('#dialog')) {
  d.className = big ? 'big' : ''
  d.onclose = null
  d.returnValue = ''
  d.innerHTML = `<form method="dialog">${html}</form>`
  // Not a submit button: Enter in a field presses the first of those.
  for (const b of d.querySelectorAll('[data-close]')) b.onclick = () => d.close()
  d.showModal()
  return d
}
const END = '<div class="end"><button class="b" type="button" data-close>Cancel</button><button class="b main" id="done">Done</button></div>'
const tile = (group, value, title, text, on, off) => `<label><input type="radio" name="${group}" value="${value}" ${on ? 'checked' : ''} ${off ? 'disabled' : ''}><b>${title}</b><small>${text}</small>${off ? '<i>Later</i>' : ''}</label>`
const CUSTOM = '<p class="note">This part holds custom code. Done will replace it.</p>'

// The settings the popup starts from, and the line above them for custom code.
function settingsOf(i) {
  const s = readCode(i, P[i].code)
  return s.custom ? [{}, CUSTOM] : [s, '']
}
// Done: writes the code of the part and closes the popup.
function write(i, settings) {
  const p = P[i], code = codeFor(i, settings)
  point(p)
  p.code = code
  point(p)
  $('#dialog').close()
  edited()
}
// Wires Done, with errors shown in the popup.
const onDone = (d, i, settings) => {
  d.querySelector('form').onsubmit = e => {
    e.preventDefault()
    try { write(i, settings()) } catch (e) { found(d, e.message) }
  }
}
function found(d, bad, good = '', more = '') {
  const e = d.querySelector('#found')
  e.className = `found ${bad ? 'bad' : 'ok'}`
  e.innerHTML = `<b>${E(bad || good)}</b>${more}`
  e.hidden = false
}
// Asks Python something for the popup, which says what the answer waits for.
function question(d, path, body) {
  const e = d.querySelector('#found'), answer = post(path, body)
  if (waits()) {
    e.className = 'found'
    e.innerHTML = '<p class="waits"></p>'
    e.hidden = false
    draw()
  }
  return answer
}
// Calls `job` once calls have paused, and drops the answer of an older one and
// one that comes when the dialog holds another popup.
function paused(d, job) {
  const form = d.querySelector('form')
  let timer, n = 0
  return () => {
    const mine = ++n, latest = () => mine === n && form.isConnected
    clearTimeout(timer)
    timer = setTimeout(() => { if (latest()) job(latest) }, 250)
  }
}

// A folder or file, from a list of the server's files. When a folder is picked,
// the images in it are shown but cannot be clicked. The list opens where the
// field's path is, else in the folder of the last pick, else in the folder the app
// was opened in. A path below that folder comes back relative to it, as the script
// runs there.
let lastFolder = null
const relative = path => {
  if (!now.cwd) return path
  const cwd = now.cwd.replace(/\/$/, '')
  return path === cwd ? '.' : path.startsWith(`${cwd}/`) ? path.slice(cwd.length + 1) : path
}
const TREE = { up: icon('M8 13V3.5M3.5 8L8 3.5 12.5 8'), folder: icon('M1.5 3.5h4.5l1.5 1.5h7v8h-13z'), file: icon('M3.5 1.5h6l3 3v10h-9zM9.5 1.5v3h3') }
function pick(kind, from) {
  if (web) return choose(kind)
  return new Promise(done => {
    const d = popup(`<h2>Choose a ${kind}</h2><div class="body"><p class="mono" id="where"></p><p id="tree-bad" role="alert"></p><ul></ul></div>
      <div class="end"><button class="b" value="">Cancel</button>${kind === 'folder' ? '<button class="b main" value="here">Use this folder</button>' : ''}</div>`, false, $('#files'))
    let at, path = null
    const join = name => `${at.path.replace(/\/$/, '')}/${name}`
    const go = async (to, first = false) => {
      try {
        at = await post('list', { path: to })
      } catch (e) {
        // A path written by hand may not exist: then the list opens at home.
        if (first && to !== null) return go(null)
        if (!(e instanceof Gone)) d.querySelector('#tree-bad').textContent = e.message
        return
      }
      d.querySelector('#tree-bad').textContent = ''
      d.querySelector('#where').textContent = at.path
      const item = (kind, name, label, off) => `<li><button type="button" data-kind="${kind}" data-name="${E(name)}" ${off ? 'disabled' : ''}>${TREE[kind]}${E(label)}</button></li>`
      d.querySelector('ul').innerHTML = [...(at.parent === at.path ? [] : [item('up', '', 'Up one folder')]), ...at.folders.map(n => item('folder', n, n)), ...at.files.filter(n => kind === 'file' || /\.nii(\.gz)?$/.test(n)).map(n => item('file', n, n, kind === 'folder'))].join('')
    }
    d.querySelector('ul').onclick = e => {
      const b = e.target.closest('button')
      if (!b) return
      if (b.dataset.kind === 'file') { path = join(b.dataset.name); d.close('file') } else go(b.dataset.kind === 'up' ? at.parent : join(b.dataset.name))
    }
    d.onclose = () => {
      if (d.returnValue) lastFolder = at.path
      const chosen = d.returnValue === 'here' ? at?.path ?? null : path
      done(chosen && relative(chosen))
    }
    go(from ? (kind === 'file' ? (from.includes('/') ? from.replace(/\/[^/]*$/, '') || '/' : '.') : from) : lastFolder, true)
  })
}
// The same with the dialog of the browser, which gives the files and not where
// they are: Python gets them under their own name in its working folder. They are
// on their way when the name is returned, so a question about them comes after them.
async function choose(kind) {
  const input = Object.assign(document.createElement('input'), { type: 'file', webkitdirectory: kind === 'folder' })
  const files = await new Promise(done => {
    input.onchange = () => done([...input.files])
    input.oncancel = () => done(null)
    input.click()
  })
  if (!files) return null
  if (!files.length) throw new Error('There are no files in this folder.')
  const paths = kind === 'folder' ? files.map(f => f.webkitRelativePath) : null
  // Emscripten takes these for folders that it has made already.
  const odd = paths?.map(p => p.split('/')).find(p => p.length > 2 && p[1] in {})
  if (odd) throw new Error(`Rename the folder \`${odd[1]}\`: it cannot be read in the browser under this name.`)
  const own = paths ? paths[0].split('/')[0] : files[0].name
  // What a field of a popup keeps of it, and no name that Python takes for another folder.
  const name = own.replace(/[\r\n]/g, '').trim().replace(/^(~|\.\.?)?$/, 'data')
  const job = act(async () => take(await post('choose', { name, files, paths: paths?.map(p => p.slice(own.length + 1)) ?? null })))
  choosing = job
  job.then(() => { if (choosing === job) choosing = null })
  return name
}
// A field for a path with a button that picks it.
const pathField = (id, kind, label, value) => `<div class="file"><button type="button" class="b ${value ? '' : 'main'}" data-pick="${id}" data-kind="${kind}">Choose ${kind}</button>${web ? '<small>The files stay on this computer.</small>' : ''}<input id="${id}" class="mono" aria-label="${label}" value="${E(value ?? '')}" spellcheck="false" placeholder="or write the path"></div>`
function onPick(d, changed) {
  for (const b of d.querySelectorAll('[data-pick]')) {
    b.onclick = async () => {
      b.disabled = true
      try {
        const path = await pick(b.dataset.kind, d.querySelector(`#${b.dataset.pick}`).value.trim())
        // The browser's dialog does not keep the popup open: this may be another one.
        if (path && b.isConnected) { d.querySelector(`#${b.dataset.pick}`).value = path; changed(b.dataset.pick) }
      } catch (e) {
        if (b.isConnected && !(e instanceof Gone)) found(d, e.message)
      } finally {
        b.disabled = false
      }
    }
  }
}

async function brainPopup() {
  const [s, custom] = settingsOf(1)
  const d = popup(`<h2>Brain data</h2><div class="body"><div class="two"><div>${custom}
    <h3>Type of data</h3><div class="tiles">${tile('type', 'v', 'Volume', '3-D images, one per subject', true)}${tile('type', 's', 'Surface', 'Cortical surface maps', false, true)}${tile('type', 'f', 'Over time', 'fMRI series', false, true)}</div>
    <h3>Folder</h3>${pathField('root', 'folder', 'Folder', s.root)}</div>
    <div><p id="wait" ${s.root ? 'hidden' : ''}>Choose a folder first. Then you say where the subject id is, and see how many images fit.</p>
    <div id="more" ${s.root ? '' : 'hidden'}><h3>Where is the subject id?</h3>
    <p>Write the path of one image and put <b class="mono">&lt;id&gt;</b> in place of the subject's id. <b class="mono">*</b> stands for any text, <b class="mono">**/</b> for any folders.</p>
    <p>One of your files: <span class="mono" id="example"></span></p>
    <input id="rule" class="mono" aria-label="Rule" spellcheck="false" value="${E(s.pattern ?? '')}"></div>
    <div class="found" id="found" aria-live="polite" hidden></div>
    <div id="keep" ${s.root ? '' : 'hidden'}><h3>Voxels to keep</h3>
    <label class="or"><input type="radio" name="keep" value="mean" ${s.mask ? '' : 'checked'}>Where the mean image is above</label><input id="mean" type="number" step="0.01" required aria-label="Mean above" value="${E(s.mean_above ?? 0.2)}">
    <label class="or"><input type="radio" name="keep" value="mask" ${s.mask ? 'checked' : ''}>Where a mask image is not zero</label><div id="mask-row">${pathField('mask', 'file', 'Mask image', s.mask)}</div></div></div></div></div>${END}`)
  const q = x => d.querySelector(x), byMask = () => q('[name=keep]:checked').value === 'mask'
  // The arrows step from the value attribute when there is no min, so keeping it
  // at the current value makes the step a helper: 0.205 stays valid.
  q('#mean').oninput = e => { e.target.defaultValue = e.target.value }
  let fits = false, searched = null
  const ready = () => {
    q('#mean').hidden = q('#mean').disabled = byMask()
    q('#mask-row').hidden = !byMask()
    q('#done').disabled = !fits || (byMask() && !q('#mask').value.trim())
  }
  const look = paused(d, async latest => {
    const root = q('#root').value.trim()
    if (!root) return
    let r
    try { r = await question(d, 'find', { root, pattern: q('#rule').value.trim(), again: searched === root }) } catch (e) {
      if (latest() && !(e instanceof Gone)) found(d, e.message)
      return
    }
    if (!latest()) return
    searched = root
    for (const id of ['more', 'keep']) q(`#${id}`).hidden = false
    q('#wait').hidden = true
    q('#example').textContent = r.example ?? 'no .nii files in this folder'
    if (r.guess) q('#rule').value = r.guess
    fits = r.error === null
    found(d, r.error, `${r.n} images found`, `${r.maps.length ? `<p>${r.maps.length} maps per subject: ${r.maps.map(E).join(', ')}. This version analyses one map at a time.</p>` : ''}<p>Ids: ${r.ids.map(E).join(', ')}${r.n > r.ids.length ? ' …' : ''}</p><p>First image: ${E(r.first ?? '')}</p>`)
    ready()
  })
  // What was found is out of date from the first key on.
  const changed = id => {
    if (id !== 'mask') { fits = false; look() }
    if (id === 'root') q('#rule').value = ''
    ready()
  }
  for (const id of ['root', 'rule', 'mask']) q(`#${id}`).oninput = () => changed(id)
  for (const r of d.querySelectorAll('[name=keep]')) r.onchange = ready
  onPick(d, changed)
  onDone(d, 1, () => ({ root: q('#root').value.trim(), pattern: q('#rule').value.trim(), ...(byMask() ? { mask: q('#mask').value.trim() } : { mean_above: q('#mean').valueAsNumber }) }))
  ready()
  look()
}

async function behaviorPopup() {
  const [s, custom] = settingsOf(2), [images] = settingsOf(1)
  const d = popup(`<h2>Behaviour</h2><div class="body"><div class="two"><div>${custom}
    <h3>Table</h3><p>One row per subject, with a column of ids that match the images.</p>${pathField('path', 'file', 'Table', s.path)}</div>
    <div><p id="wait">Choose a file first. Then you say which columns to use.</p><div id="more" hidden>
    <label class="field">Subject id<select id="id"></select></label>
    <label class="field">Predictor, the score tested against the brain<select id="score"></select></label>
    <h3>Covariates</h3><ul id="confounds"></ul><select id="add" aria-label="Add a covariate"></select></div>
    <div class="found" id="found" aria-live="polite" hidden></div></div></div></div>${END}`)
  const q = x => d.querySelector(x)
  let table = null, confounds = []
  const option = (c, why = '') => `<option value="${E(c.name)}" ${why ? 'disabled' : ''}>${E(c.name)} · ${E(why || c.about)}`
  // What Behavior takes: a score of numbers or two groups, confounds of numbers or text with two or more values.
  const scoreWhy = c => c.number || c.levels === 2 ? '' : `${c.levels} text values, needs numbers or 2 groups`
  const confoundWhy = c => c.number || c.levels >= 2 ? '' : 'one text value'
  const draw = () => {
    const id = q('#id').value, score = q('#score').value
    confounds = confounds.filter(c => c !== id && c !== score)
    q('#confounds').innerHTML = confounds.map(name => `<li>${E(name)} · ${E(table.columns.find(c => c.name === name).about)} <button type="button" class="q" data-name="${E(name)}" aria-label="Remove ${E(name)}">×</button></li>`).join('')
    for (const e of d.querySelectorAll('#confounds button')) e.onclick = () => { confounds = confounds.filter(c => c !== e.dataset.name); draw() }
    const free = table.columns.filter(c => ![id, score, ...confounds].includes(c.name))
    q('#add').innerHTML = `<option value="">${free.length ? 'Add a covariate …' : 'No more columns'}</option>${free.map(c => option(c, confoundWhy(c))).join('')}`
    const bad = !id ? 'Pick the id column.' : !score ? 'Pick the predictor.' : id === score ? 'The id and the predictor must be different columns.' : ''
    const n = table.columns.find(c => c.name === id)?.images
    found(d, bad, `${table.n} rows found`, bad || n == null ? '' : `<p>${E(n)} of them have an image.</p>`)
    q('#done').disabled = Boolean(bad)
  }
  const look = paused(d, async latest => {
    const path = q('#path').value.trim()
    if (!path) return
    try {
      const t = await question(d, 'table', { path, root: images.root, pattern: images.pattern })
      if (!latest()) return
      table = t
    } catch (e) {
      if (latest() && !(e instanceof Gone)) { q('#more').hidden = true; found(d, e.message) }
      return
    }
    const names = table.columns.map(c => c.name), same = path === s.path
    const id = same && names.includes(s.id) ? s.id : names.find(n => /^(id|sub.*|participant.*)$/i.test(n)) ?? ''
    q('#id').innerHTML = `<option value="">choose …</option>${table.columns.map(c => option(c)).join('')}`
    q('#score').innerHTML = `<option value="">choose …</option>${table.columns.map(c => option(c, scoreWhy(c))).join('')}`
    q('#id').value = id
    q('#score').value = same && names.includes(s.score) ? s.score : ''
    confounds = same ? s.confounds.filter(c => names.includes(c)) : []
    q('#wait').hidden = true
    q('#more').hidden = false
    draw()
  })
  q('#id').onchange = q('#score').onchange = draw
  q('#add').onchange = () => { if (q('#add').value) confounds.push(q('#add').value); draw() }
  const changed = () => { q('#done').disabled = true; look() }
  q('#path').oninput = changed
  onPick(d, changed)
  onDone(d, 2, () => ({ path: q('#path').value.trim(), id: q('#id').value, score: q('#score').value, confounds }))
  changed()
}

async function analysisPopup() {
  const [set, custom] = settingsOf(4), s = { method: 'glm', correction: 'tfce', n_perm: 5000, seed: 2809, radius_mm: 6, ...set }
  const d = popup(`<h2>Analysis</h2><div class="body"><div class="two"><div>${custom}<h3>Type of analysis</h3><div class="tiles">${tile('method', 'glm', 'GLM / OLS', 'One test per voxel', s.method === 'glm')}${tile('method', 'bca', 'BCA', 'Whole-brain, shared and local effects together', s.method === 'bca')}${tile('method', 'mean_test', 'Brain mean', 'One test of each subject\'s mean', s.method === 'mean_test')}</div></div>
    <div><h3>How to find effects</h3><p id="fixed"></p><div class="tiles" id="correction">${tile('correction', 'tfce', 'TFCE', 'Clusters without picking a threshold', s.method !== 'glm' || s.correction === 'tfce')}${tile('correction', 'fwe', 'Single voxels', 'Strict, FWE corrected', s.method === 'glm' && s.correction === 'fwe')}${tile('correction', 'fdr', 'FDR', 'No shuffles, fast', s.correction === 'fdr')}</div>
    <label class="or" id="mean-label"><input type="checkbox" id="mean-confound" ${s.mean_as_confound ? 'checked' : ''}>Brain mean as a confound</label>
    <div id="options"><h3>Options</h3><div class="num"><label id="radius-label">Sphere radius, mm<input id="radius" type="number" min="0" step="any" required value="${E(s.radius_mm)}"></label><label>Shuffles<input id="n" type="number" min="1" step="1" required value="${E(s.n_perm)}"></label><label>Seed<input id="seed" type="number" min="0" step="1" required value="${E(s.seed)}"></label></div></div>
    <div class="found" id="found" aria-live="polite" hidden></div></div></div></div>${END}`)
  const q = x => d.querySelector(x), of = n => q(`[name=${n}]:checked`).value
  const update = () => {
    const m = of('method'), shuffles = m !== 'glm' || of('correction') !== 'fdr'
    q('#correction').hidden = q('#mean-label').hidden = m !== 'glm'
    q('#fixed').hidden = m === 'glm'
    q('#fixed').textContent = m === 'bca' ? 'BCA has its own inference: it removes and tests the mean, and uses TFCE for the local effects.' : 'One test, so there is nothing to correct across voxels.'
    q('#options').hidden = !shuffles
    q('#radius-label').hidden = m !== 'bca'
    // A field that is hidden must not hold up Done.
    q('#radius').disabled = m !== 'bca'
    q('#n').disabled = q('#seed').disabled = !shuffles
  }
  for (const e of d.querySelectorAll('[type=radio]')) e.onchange = update
  onDone(d, 4, () => {
    const method = of('method'), draws = { n_perm: q('#n').valueAsNumber, seed: q('#seed').valueAsNumber }
    if (method === 'bca') return { method, radius_mm: q('#radius').valueAsNumber, ...draws }
    if (method === 'mean_test') return { method, ...draws }
    const correction = of('correction'), mean = q('#mean-confound').checked ? { mean_as_confound: true } : {}
    return { method, correction, ...mean, ...(correction === 'fdr' ? {} : draws) }
  })
  update()
}

// --- connect to a server -----------------------------------------------------------------

let connection = null
const ENDED = ['idle', 'stopped', 'failed']

function drawConnection() {
  const c = connection, d = $('#dialog'), open = d.open && d.querySelector('#host')
  if (!banner) say('remote', c.state === 'connected' ? `Connected to ${E(c.host)} <a href="${E(c.url)}">Go to the app on the server</a> <button class="q" id="cut">Disconnect</button>` : c.state === 'reconnecting' ? `Connecting to ${E(c.host)} again … <button class="q" id="cut">Disconnect</button>` : c.state === 'stopped' ? 'The app on the server has stopped.' : '')
  if ($('#cut')) $('#cut').onclick = () => act(async () => { connection = await post('disconnect'); drawConnection() })
  if (!open) return
  const e = d.querySelector('#said')
  const html = c.prompt !== null ? `<label class="field"><span class="mono">${E(c.prompt)}</span><input id="answer" type="${c.prompt.includes('(yes/no') ? 'text' : 'password'}" autocomplete="off"></label><p><button class="b main" type="button" id="send">Send</button> <button class="b" type="button" id="refuse">Cancel</button></p>`
    : c.state === 'connecting' || c.state === 'reconnecting' ? `<p>Connecting to ${E(c.host)} …</p>`
    : c.state === 'failed' ? `<div class="found bad"><b>Not connected</b>${c.install ? `<p>${E(c.error)}</p><pre class="said">${E(c.install)}</pre>` : `<pre class="said">${E(c.error)}</pre>`}</div>`
    : c.state === 'stopped' ? '<p>The app on the server has stopped. Connect to start it again.</p>'
    : c.state === 'connected' ? `<div class="found"><b>Connected to ${E(c.host)}</b>${c.warning ? `<p>${E(c.warning)}</p>` : ''}</div><p><a class="b main" href="${E(c.url)}">Go to the app on the server</a></p>`
    : '<p>ssh runs on this computer, with your own keys and settings. Its questions show here.</p>'
  // Not drawn again while the user types an answer.
  if (e.dataset.html !== html) {
    e.dataset.html = html
    e.innerHTML = html
    d.querySelector('#answer')?.focus()
    const send = body => post('answer', body).then(() => { e.dataset.html = '' }).catch(() => {})
    if (d.querySelector('#send')) {
      d.querySelector('#send').onclick = () => send({ answer: d.querySelector('#answer').value })
      d.querySelector('#refuse').onclick = () => send({ cancel: true })
    }
  }
  d.querySelector('#done').disabled = !ENDED.includes(c.state)
}

let watching = false
async function watchConnection() {
  if (watching) return
  watching = true
  try {
    do {
      connection = await api('GET', 'connect')
      drawConnection()
      const open = $('#dialog').open && $('#dialog').querySelector('#host')
      if (connection.state === 'connected' && open && !connection.warning) return location.assign(connection.url)
      if (connection.prompt !== null && !$('#dialog').open) connectPopup()
      await sleep(connection.state === 'connected' ? 3000 : 400)
    } while (!ENDED.includes(connection.state))
  } finally {
    watching = false
  }
}

function connectPopup() {
  const s = connection.saved ?? {}
  const d = popup(`<h2>Connect to server</h2><div class="body"><div class="two"><div><h3>Server</h3><p>The app then runs on the server, next to the data.</p>
    <label class="field">Server<input id="host" required spellcheck="false" autocapitalize="off" placeholder="hpc.example.edu or 192.168.1.20" value="${E(s.host ?? '')}"></label>
    <label class="field">User name<input id="user" spellcheck="false" autocapitalize="off" placeholder="jsmith" value="${E(s.user ?? '')}"></label>
    <label class="field">Python on the server<input id="python" class="mono" spellcheck="false" placeholder="leave blank for the system Python, or ~/venv/bin/python" value="${E(s.python ?? '')}"></label>
    <label class="field">Folder on the server<input id="folder" class="mono" spellcheck="false" placeholder="leave blank for the home folder, or ~/study" value="${E(s.folder ?? '')}"></label>
    <label class="or"><input type="checkbox" id="save" ${connection.saved ? 'checked' : ''}>Save these for the next time</label></div>
    <div><h3>Login</h3><div id="said" aria-live="polite"></div></div></div></div>
    <div class="end"><button class="b" type="button" data-close>Close</button><button class="b main" id="done">Connect</button></div>`)
  const q = x => d.querySelector(x)
  q('form').onsubmit = e => {
    e.preventDefault()
    act(async () => {
      try {
        connection = await post('connect', { host: q('#host').value, user: q('#user').value, python: q('#python').value, folder: q('#folder').value, save: q('#save').checked })
      } catch (err) {
        if (err instanceof Gone) throw err
        connection = { ...connection, state: 'failed', error: err.message, prompt: null }
      }
      drawConnection()
      if (!ENDED.includes(connection.state)) watchConnection().catch(() => {})
    })
  }
  // Enter in the field of an answer sends the answer.
  q('form').onkeydown = e => {
    if (e.key === 'Enter' && e.target.id === 'answer') { e.preventDefault(); q('#send').click() }
  }
  drawConnection()
}
// The site only: a page of the web cannot start ssh, so the user does.
const commandPopup = () => popup(`<h2>Connect to server</h2><div class="body"><p>Run this in a terminal, with your own login in place of <b class="mono">you@server</b>, and open the link it prints.</p>
    <pre class="said">ssh -t -L 8000:127.0.0.1:8000 you@server python3 -m neurostats --port 8000 --no-browser</pre>
    <p>The app then comes from the server, with its version of neurostats, and starts in the home folder. It ends when the terminal is closed.</p>
    <p>If the server does not have neurostats, install it there:</p><pre class="said">pip install neurostats</pre>
    <p><b>Connect to server</b> of the local app keeps the app running after the connection drops.</p></div>
    <div class="end"><button class="b" type="button" data-close>Close</button></div>`, false)
$('#connect').onclick = () => web ? commandPopup() : act(async () => { connection = await api('GET', 'connect'); connectPopup() })

function drawBanner() {
  say('remote', E(banner) + (now.version && ` · neurostats ${E(now.version)}`))
  const button = (text, job) => {
    const b = Object.assign(document.createElement('button'), { className: 'b', textContent: text })
    b.onclick = () => act(job)
    $('#remote').append(b)
  }
  button('Disconnect', () => location.assign(back))
  button('Stop app', async () => { await post('quit'); location.assign(back) })
}

// The browser asks before it closes or reloads the page and deletes the objects.
if (web) addEventListener('beforeunload', e => { if (now.parts.some(s => s.facts !== null)) e.preventDefault() })

// --- start ---------------------------------------------------------------------------------

act(async () => {
  for (const p of P) Object.assign(p, { points: [p.code], at: 0 })
  draw()
  if (home) drawBanner()
  // An edit saved before the script of the server is here would replace it.
  $('#box').inert = home !== null
  await restore()
  $('#box').inert = false
  for (const p of P) Object.assign(p, { points: [p.code], at: 0 })
  drawLibraries()
  draw()
  $('#connect').hidden = home !== null
  if (!home && !web) watchConnection().catch(() => {})
  await refresh()
  if (home) drawBanner()
  // An app on a server stops when no page has asked it anything for an hour.
  setInterval(() => refresh().catch(() => {}), 30 * 60 * 1000)
})
