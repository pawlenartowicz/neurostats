// The page's side of the worker in which Python runs (worker.js).
//
// To the worker, first { start: { wheels, bytes }, interrupt, lock }, then one
// request at a time: { id, method, path, body }. Chosen files go as the request
// 'choose' with { name, paths }, where `paths` holds the path of each below the
// folder, or is null for one file; the File objects go before it, in parts, as
// { files }. The request 'died' with { part, code } tells a new worker which part
// ran when the one before it ended. { stop: true } comes with the interrupt, for a
// run that still waits for a library. From the worker:
//   { share }             percentage of Python that is downloaded
//   { ready: true }       Python takes requests
//   { failed }            why Python did not load
//   { state }             a new state of the parts, also in the middle of a run
//   { id, status, data }  the answer to request `id`; a file comes as its bytes
//   { died: true }        Python has ended, and the worker is of no more use
//
// A worker can also end without a word. It holds the lock `lock`, which the page
// then gets.
//
// Code of the user runs in the worker and can post any of these, so they are
// data that the page escapes, and never an address or code.

// Lets the page do other things. Not a timer: in a hidden tab those take a second.
const pause = () => new Promise(done => {
  const { port1, port2 } = new MessageChannel()
  port1.onmessage = () => { port1.close(); done() }
  port2.postMessage(null)
})

// Starts Python. `told(line, again)` is called when there is news of the load:
// `line` says it, and is null once Python is ready; `again`, only after a failed
// load, tries it again. Nothing is in memory until it is ready, also when Python has
// ended and is loaded again. `ended(text)` is called when it has ended and no run is
// there to show it. Returns { send, chosen }: `send` has the contract of
// `send` in app.js, and `chosen` is a Map with the names of the files that Python has.
export function startPython(told, ended) {
  const { wheels, bytes } = document.documentElement.dataset
  const interrupt = new Uint8Array(new SharedArrayBuffer(1))
  // The last 'choose' for each name. A new worker has to get them again, and only
  // the user could give the files to the page a second time.
  const chosen = new Map()
  const NOTHING = { running: null }, GONE = 'Python stopped, and everything in memory is gone.'
  let state = NOTHING, worker = null, ready = false, queue = [], sent = null, count = 0
  // Whether this worker replaces one that ended, and has had no request of the page yet.
  let again = false

  // What else the worker has posted must not be taken for news of the next one.
  function end() {
    worker.onmessage = worker.onerror = null
    worker.terminate()
    worker = null
    ready = false
  }

  function start() {
    const lock = crypto.randomUUID(), mine = worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' })
    const failed = why => {
      if (ready) return
      end()
      told(`Python could not be loaded: ${why}`, start)
    }
    // A worker.js that is not there gives no message.
    worker.onerror = e => failed(e.message ?? 'no answer from the site')
    worker.onmessage = ({ data }) => {
      const m = data ?? {}
      if (m.state) state = { ...state, ...m.state }
      else if (m.status) answered(m)
      else if (m.died) died()
      else if (ready) return
      else if (m.share) told(`Python is loading, ${m.share}%`)
      else if (m.failed) failed(m.failed)
      else if (m.ready) {
        ready = true
        navigator.locks.request(lock, () => { if (worker === mine) died() }).catch(() => {})
        told(null)
        next()
      }
    }
    worker.postMessage({ start: { wheels: wheels.split(' '), bytes: Number(bytes) }, interrupt, lock })
    told('Python is loading, 0%')
  }

  async function next() {
    if (!ready || sent || !queue.length) return
    const mine = sent = queue.shift(), to = worker, { files, ...body } = sent.message.body
    if (!mine.own) again = false
    // Chromium takes 0.1 ms for a file, so 20,000 at once would freeze the page.
    for (let k = 0; k < (files?.length ?? 0); k += 200) {
      to.postMessage({ files: files.slice(k, k + 200) })
      await pause()
      if (sent !== mine) return
    }
    interrupt[0] = 0
    to.postMessage({ ...sent.message, body })
  }
  function answered({ id, status, data }) {
    if (id !== sent?.message.id) return
    const { done, message } = sent
    sent = null
    if (status !== 200) forget(message)
    // A Blob without a type: no browser shows it as a page.
    done({ status, data: data instanceof Uint8Array ? new Blob([data]) : data })
    next()
  }

  // After a 'choose' that Python did not take; a later one of the same name stays.
  function forget({ body }) {
    if (chosen.get(body.name) === body) chosen.delete(body.name)
  }
  const request = (method, path, body, done, own = false) => ({ message: { id: ++count, method, path, body }, done, own })
  const isChoose = r => r.message.path === 'choose'

  // Ends the runs that wait, with nothing changed.
  function drop() {
    const runs = queue.filter(r => r.message.path === 'run')
    queue = queue.filter(r => !runs.includes(r))
    for (const { done } of runs) done({ status: 200, data: state })
  }

  // Python is gone, with every object. A new one gets the files first. Then it is
  // told which part had run, and its state is the answer to that run.
  function died() {
    const last = sent
    end()
    sent = null
    state = NOTHING
    // The objects that they need are gone.
    drop()
    const report = []
    if (last?.message.path === 'run') {
      const { part, code } = last.message.body
      report.push(request('POST', 'died', { part, code }, last.done, true))
    } else if (last?.message.path === 'died') {
      report.push(last)
    } else if (last) {
      forget(last.message)
      last.done({ status: 500, data: { error: GONE } })
    }
    // Those that the page waits for keep their place; the others are sent once more.
    const files = queue.filter(r => isChoose(r) && !r.own), waiting = new Set(files.map(r => r.message.body))
    const more = [...chosen.values()].filter(body => !waiting.has(body)).map(body => request('POST', 'choose', body, () => {}, true))
    queue = [...more, ...files, ...report, ...queue.filter(r => !isChoose(r))]
    if (!queue.some(r => r.message.path === 'died')) ended(GONE)
    // Not for ever: one that ended before it was asked anything would end again.
    if (again) return told('Python stopped again', start)
    again = true
    start()
  }

  // The state is answered at once, also while the worker is busy with a run.
  // Stop writes SIGINT, which Python looks for while the code of a part runs. It is
  // set back just before each request, so it never reaches a later run.
  async function send(method, path, body = {}) {
    if (path === 'state') return { status: 200, data: state }
    if (path === 'stop') {
      if (sent?.message.path === 'run') {
        interrupt[0] = 2
        worker.postMessage({ stop: true })
      }
      drop()
      return { status: 200, data: {} }
    }
    if (path === 'choose') chosen.set(body.name, body)
    return new Promise(done => {
      queue.push(request(method, path, body, done))
      next()
    })
  }
  start()
  return { send, chosen }
}
