// Runs cases.py in Pyodide and prints how its arrays differ from the native
// ones. A difference is only printed; an error exits with 1.
//   node run.mjs WHEEL NATIVE.npz
import { basename, dirname, resolve } from 'node:path'
import { loadPyodide } from 'pyodide'

const [wheel, native] = process.argv.slice(2).map((f) => resolve(f))
// Node would print the one-line source of Pyodide before an uncaught error,
// and cut the error itself when its output is a pipe.
process.on('uncaughtException', (e) => { console.error(e.message); process.exitCode = 1 })
const py = await loadPyodide()
for (const [at, dir] of [['/cases', import.meta.dirname], ['/wheel', dirname(wheel)], ['/native', dirname(native)]]) {
  py.mountNodeFS(at, dir)
}
// micropip takes numpy from Pyodide, and nibabel and tqdm from PyPI.
await py.loadPackage('micropip')
await py.pyimport('micropip').install([`emfs:/wheel/${basename(wheel)}`, 'nibabel==5.5.0', 'tqdm==4.70.2'])
py.globals.set('native', `/native/${basename(native)}`)
await py.runPythonAsync(`
import sys, time
sys.path.insert(0, "/cases")
import cases
import numpy as np
start = time.perf_counter()
here = cases.run()
print(f"ran in {time.perf_counter() - start:.1f} s")
with np.load(native) as z:
    cases.compare(dict(z), here)
`)
