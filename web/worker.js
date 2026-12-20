// Python of the web app: Pyodide in a web worker. python.js is the page's side
// and describes the messages.

const ADVICE = 'The data are too large for the browser. Install neurostats on your computer, or run it on a server.'

// Returns the function that answers a request, and one that says whether Python is
// still whole. The maps to view and to export go to a temporary folder, so they
// never mix with files of the user.
const SETUP = `
import json, os, tempfile
from pathlib import Path
import tqdm
from neurostats import _popups
from neurostats._api import Api, Refused, refusal
from neurostats._runner import DirectRunner

# For code of the user: tqdm would start a thread, and there are none; the own
# backend of matplotlib needs eval(), which the policy of the site blocks.
tqdm.tqdm.monitor_interval = 0
os.environ["MPLBACKEND"] = "agg"

def hint(exc):
    folder, failed = last_read()
    if failed:
        return f"Choose the folder \`{folder}\` again."
    # Firefox gives a file that has grown up to its old size.
    if folder and isinstance(exc, EOFError):
        return f"If the file has changed, choose the folder \`{folder}\` again."
    if isinstance(exc, ModuleNotFoundError):
        return "Tick it under Libraries, if it is there."
    return "Choose the file or its folder first." if isinstance(exc, FileNotFoundError) else ""

def check(kind, path):
    there = os.path.expanduser(path)
    if not (os.path.isdir(there) if kind == "folder" else os.path.exists(there)):
        raise Refused(400, f"Choose the {kind} \`{path}\` first.")

class SiteApi(Api):
    def post_find(self, do):
        check("folder", do["root"])
        return super().post_find(do)

    def post_table(self, do):
        check("file", do["path"])
        return super().post_table(do)

    # The files are in place by now.
    def post_choose(self, do):
        self.images = _popups.Images()
        return self.runner.outdate(do["name"])

    # The Python before this one ended while it ran this part.
    def post_died(self, do):
        self.runner._died(do["part"], do["code"])
        post_state(json.dumps(self.runner.state()))
        return self.runner.state()

api = SiteApi(DirectRunner(tempfile.mkdtemp(), lambda state: post_state(json.dumps(state)), advice=advice, hint=hint, stoppable=stoppable))
post_state(json.dumps(api.handle("GET", "state", {})))

def answer(method, path, body):
    try:
        data = api.handle(method, path, json.loads(body))
        if isinstance(data, Path):
            return (200, data.read_text("utf-8"), None) if data.suffix == ".json" else (200, None, data.read_bytes())
        return 200, json.dumps(data), None
    except Exception as exc:
        if not api.runner.whole:
            raise
        status, error = refusal(exc)
        more = hint(exc)
        return status, json.dumps({"error": f"{error.removesuffix('.')}. {more}" if more else error}), None

answer, lambda: api.runner.whole
`
let py, answer, whole, home, interrupt

// Pyodide reports a failed download only to `errorCallback`, and goes on.
async function load(method, what) {
  const errors = []
  await py[method](what, { messageCallback: () => {}, errorCallback: m => errors.push(m) })
  if (errors.length) throw new Error(errors.join(' '))
}

// Calls `share` with the percentage of `total` bytes that fetch() has brought,
// until the returned function is called.
function watch(total, share) {
  const { fetch } = self
  let bytes = 0, last = 0
  const read = async body => {
    for (const reader = body.getReader(); ;) {
      const { done, value } = await reader.read()
      if (done) return
      bytes += value.length
      // Not 100: Python still has to start when all is there.
      const now = Math.min(95, 5 * Math.floor(20 * bytes / total))
      if (now > last) share(last = now)
    }
  }
  self.fetch = async (...args) => {
    const r = await fetch(...args)
    // A copy is read: Pyodide compiles the original while it arrives, and reports
    // a broken download itself.
    read(r.clone().body).catch(() => {})
    return r
  }
  return () => { self.fetch = fetch }
}

// Python looks at the interrupt buffer only while the code of a part runs: a Stop
// that comes late then changes nothing, and one that came before, while a library
// was downloaded, ends the run at once.
function stoppable(on) {
  py.setInterruptBuffer(on ? interrupt : undefined)
  if (on) py.checkInterrupt()
}

async function start({ wheels, bytes }) {
  const end = watch(bytes, share => postMessage({ share }))
  const { loadPyodide } = await import('./pyodide/pyodide.mjs')
  // loadPyodide() never returns when its .wasm does not load, so that error is
  // taken here.
  const compile = WebAssembly.instantiateStreaming
  WebAssembly.instantiateStreaming = (...args) => {
    const made = compile.apply(WebAssembly, args)
    made.catch(failed)
    return made
  }
  py = await loadPyodide()
  WebAssembly.instantiateStreaming = compile
  // START in site/build.js: change together.
  await load('loadPackage', ['numpy', 'packaging', ...wheels.map(f => new URL(f, import.meta.url).href)])
  end()
  home = py.FS.cwd()
  fitFiles()
  const globals = py.toPy({ advice: ADVICE, stoppable, last_read: () => lastRead, post_state: state => postMessage({ state: JSON.parse(state) }) })
  ;[answer, whole] = py.runPython(SETUP, { globals })
}

// The chosen folder that was read last since the request came, and whether that failed.
let lastRead = ['', false]

// What Python needs of WORKERFS, the files of a chosen folder, beyond what Emscripten
// gives. The numbers are those of Emscripten for errors and mmap.
function fitFiles() {
  const { FS } = py, ops = FS.filesystems.WORKERFS.stream_ops, { read } = ops
  const { mmap } = FS.filesystems.MEMFS.ops_table.file.stream, EACCES = 2, EIO = 29, WRITE = 2, PRIVATE = 2
  // The browser refuses to read a file that was changed or deleted after it was
  // chosen. Its error would end Python; as an error number it becomes an OSError.
  ops.read = (stream, ...more) => {
    lastRead = [stream.path.slice(home.length + 1).split('/')[0], false]
    try {
      return read(stream, ...more)
    } catch {
      lastRead[1] = true
      throw new FS.ErrnoError(EIO)
    }
  }
  // nibabel maps a .nii into memory: it gets a copy there, as for the files that
  // are in the working folder itself.
  ops.mmap = (stream, length, position, prot, flags) => {
    if (prot & WRITE && !(flags & PRIVATE)) throw new FS.ErrnoError(EACCES)
    const contents = new Uint8Array(length)
    ops.read(stream, contents, 0, length, position)
    return mmap({ node: { mode: stream.node.mode, contents } }, length, 0, prot, flags)
  }
}

// Puts what the user chose at its name in the working folder, in place of what is
// there: a folder stays on the disk and is read through the browser, a file is copied.
const mounted = new Set()
// The files that came since the last request, for the 'choose' that follows them.
const arrived = []
async function choose({ name, paths }, files) {
  const { FS } = py, at = `${home}/${name}`
  if (mounted.delete(at)) FS.unmount(at)
  const { exists, object } = FS.analyzePath(at, true), folder = exists && FS.isDir(object.mode)
  if (exists && !folder) FS.unlink(at)
  if (!paths) {
    if (folder) FS.rmdir(at)
    const bytes = await files[0].arrayBuffer().catch(e => { throw new Error(`Choose the file \`${name}\` again. ${e.message}`) })
    FS.writeFile(at, new Uint8Array(bytes), { canOwn: true })
    return
  }
  // What the user's code wrote to a folder of this name is hidden, not deleted.
  if (!folder) FS.mkdir(at)
  FS.mount(FS.filesystems.WORKERFS, { blobs: files.map((data, i) => ({ name: paths[i], data })) }, at)
  mounted.add(at)
}

// Ends the wait for a library; the download goes on.
let halt = () => {}

async function handle({ method, path, body }) {
  lastRead = ['', false]
  if (path === 'choose') {
    await choose(body, arrived.splice(0))
    body = { name: body.name }
  }
  // The libraries that the script imports, when they are not there yet.
  if (path === 'run') await Promise.race([load('loadPackagesFromImports', body.imports), new Promise(done => { halt = done })])
  const result = answer(method, path, JSON.stringify(body)), [status, json, file] = result.toJs()
  result.destroy()
  return file ? { status, data: file } : { status, data: JSON.parse(json) }
}

// Of a Python error the last line of the traceback.
const failed = e => postMessage({ failed: e.message.trim().split('\n').pop() })

onmessage = async ({ data }) => {
  if (data.start) {
    try {
      interrupt = data.interrupt
      // Held for as long as the worker lives, so that the page gets it at the end.
      // A browser that blocks storage refuses it, and that end then stays unseen.
      await new Promise(held => navigator.locks.request(data.lock, () => { held(); return new Promise(() => {}) }).catch(held))
      await start(data.start)
      postMessage({ ready: true })
    } catch (e) {
      failed(e)
    }
    return
  }
  if (data.stop) return halt()
  if (data.files) return arrived.push(...data.files)
  const { id } = data
  try {
    postMessage({ id, ...await handle(data) })
  } catch (e) {
    // A download or a file that failed leaves Python as it was. An error of Python
    // itself comes here only when the memory is full, and after a fatal error Pyodide
    // throws when `runPython` is looked up, though `whole` may still answer.
    let alive = false
    try { alive = e.name !== 'PythonError' && Boolean(py.runPython) && whole() } catch {}
    postMessage(alive ? { id, status: 500, data: { error: e.message } } : { died: true })
  }
}
