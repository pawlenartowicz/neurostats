// The code of the popups, written from their settings and read back. Both
// directions live here, so a new method or option changes one place.

// The methods that run their own inference: no correction to pick.
const TESTS = ['bca', 'mean_test']
// Code without one of these uses the default of the call.
const OPTIONS = ['radius_mm', 'n_perm', 'seed']

// JSON.stringify writes a string, number or list of strings that Python reads as the same value.
const py = v => v === true ? 'True' : Array.isArray(v) ? `[${v.map(py).join(', ')}]` : JSON.stringify(v)
const args = (values, named, first) => `(\n${[...first ? [first] : [], ...values.map(py), ...named.map(([k, v]) => `${k}=${py(v)}`)].map(l => `    ${l},\n`).join('')})`
const options = s => OPTIONS.filter(k => k in s).map(k => [k, s[k]])

// The code of part 1 (brain data), 2 (behaviour) or 4 (analysis) from the settings of its popup.
export function codeFor(part, s) {
  if (part === 1) return `brain = ns.files.volume${args([s.root, s.pattern], [s.mask ? ['mask', s.mask] : ['mean_above', s.mean_above]])}`
  if (part === 2) return `behavior = ns.files.behavior${args([s.path], [['id', s.id], ['score', s.score], ...s.confounds.length ? [['confounds', s.confounds]] : []])}`
  if (TESTS.includes(s.method)) return `res = brain.${s.method}${args([], options(s), 'behavior')}`
  if (s.method !== 'glm') throw new Error(`unknown method ${JSON.stringify(s.method)}`)
  const fit = `res = brain.glm(behavior${s.mean_as_confound ? ', mean_as_confound=True' : ''})`
  if (s.correction === 'fdr') return `${fit}.fdr()`
  if (!['tfce', 'fwe'].includes(s.correction)) throw new Error(`unknown correction ${JSON.stringify(s.correction)}`)
  return `${fit}.${s.correction}${args([], options(s))}`
}

const value = t => t === 'True' ? true : JSON.parse(t)

// The arguments written one per line: [[name or null, value], ...].
function lines(body) {
  return body.map(l => {
    const m = /^ {4}(?:(\w+)=)?(.+),$/s.exec(l)
    return [m[1] ?? null, value(m[2])]
  })
}

function settings(part, code) {
  const rows = code.split('\n')
  if (part === 4) {
    const test = /^res = brain\.(bca|mean_test)\($/.exec(rows[0])
    const glm = /^res = brain\.glm\(behavior(, mean_as_confound=True)?\)\.(?:(tfce|fwe)\(|(fdr)\(\))$/.exec(rows[0])
    if (test) {
      if (rows[1] !== '    behavior,') throw new Error('no behavior')
      return { method: test[1], ...Object.fromEntries(lines(rows.slice(2, -1))) }
    }
    return { method: 'glm', correction: glm[2] ?? glm[3], ...Object.fromEntries(lines(rows.slice(1, -1))), ...glm[1] && { mean_as_confound: true } }
  }
  const head = part === 1 ? 'brain = ns.files.volume(' : 'behavior = ns.files.behavior('
  if (rows[0] !== head) throw new Error('not the call of the popup')
  const all = lines(rows.slice(1, -1)), given = all.filter(([k]) => k === null).map(([, v]) => v)
  const named = Object.fromEntries(all.filter(([k]) => k !== null))
  if (part === 1) return { root: given[0], pattern: given[1], ...named }
  if (!Array.isArray(named.confounds ?? [])) throw new Error('one name as confounds is not what the popup writes')
  return { path: given[0], confounds: [], ...named }
}

// The settings that make codeFor write `code`: `{}` for no code, `{ custom: true }` for any other code.
export function readCode(part, code) {
  if (!code.trim()) return {}
  try {
    // Writing the settings out again decides: an argument the popup does not know would be lost when it writes the part.
    const s = settings(part, code)
    if (codeFor(part, s) === code) return s
  } catch { /* not the layout of the popup */ }
  return { custom: true }
}
