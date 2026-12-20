// The code of the popups: settings to code and back.

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { test } from 'node:test'
import { codeFor, readCode } from '../code.js'

const python = process.env.PYTHON ?? 'python'

const SETTINGS = [
  [1, { root: '/data/a b', pattern: '**/sub-<id>_gm', mean_above: 0.2 }],
  [1, { root: 'it\'s "here"\\n', pattern: '<id>', mask: '~/m\'ask.nii' }],
  [2, { path: 't.csv', id: 'id', score: 'the score', confounds: ['age', 'se"x'] }],
  [2, { path: 't.csv', id: 'id', score: 'x', confounds: [] }],
  [4, { method: 'glm', correction: 'tfce', n_perm: 5000, seed: 2809 }],
  [4, { method: 'glm', correction: 'fdr' }],
  [4, { method: 'mean_test', n_perm: 100, seed: 1 }],
  [4, { method: 'bca', radius_mm: 6.5, n_perm: 100, seed: 1 }],
  [4, { method: 'bca', n_perm: 100 }],
  [4, { method: 'glm', correction: 'fwe' }],
  [4, { method: 'glm', correction: 'tfce', mean_as_confound: true, n_perm: 100 }],
  [4, { method: 'glm', correction: 'fdr', mean_as_confound: true }],
]

for (const [part, settings] of SETTINGS) {
  test(`part ${part} settings to code and back: ${JSON.stringify(settings)}`, () => {
    assert.deepEqual(readCode(part, codeFor(part, settings)), settings)
  })
}

test('the layout of the code', () => {
  assert.equal(codeFor(1, SETTINGS[0][1]), 'brain = ns.files.volume(\n    "/data/a b",\n    "**/sub-<id>_gm",\n    mean_above=0.2,\n)')
  assert.equal(codeFor(2, SETTINGS[2][1]), 'behavior = ns.files.behavior(\n    "t.csv",\n    id="id",\n    score="the score",\n    confounds=["age", "se\\"x"],\n)')
  assert.equal(codeFor(4, SETTINGS[10][1]), 'res = brain.glm(behavior, mean_as_confound=True).tfce(\n    n_perm=100,\n)')
  assert.equal(codeFor(4, SETTINGS[5][1]), 'res = brain.glm(behavior).fdr()')
  assert.equal(codeFor(4, SETTINGS[8][1]), 'res = brain.bca(\n    behavior,\n    n_perm=100,\n)')
})

const CUSTOM = [
  [1, 'brain = load(x)'], [1, 'brain = ('],
  [1, 'x = 1\nbrain = ns.files.volume("a", "<id>", mean_above=0.2)'],
  [1, 'brain = ns.files.volume(\n    "a",\n    "<id>",\n    mean_above=0.2,\n    conn=6,\n)'],
  [1, 'brain = ns.files.volume("a", "<id>", mean_above=0.2)'],
  [1, "brain = ns.files.volume(\n    'a',\n    '<id>',\n    mean_above=0.2,\n)"],
  [2, 'behavior = ns.Behavior(x)'],
  [2, 'behavior = ns.files.behavior(\n    "t.csv",\n    id="id",\n    score="x",\n    confounds="age",\n)'],
  [4, 'res = brain.glm(behavior).tfce(n_perm=n)'],
  [4, 'res = brain.glm(behavior).tfce(\n    n_perm=n,\n)'],
  [4, 'res = brain.glm(behavior).tfce(\n    workers=2,\n)'],
  [4, 'res = brain.glm(behavior).tfce(n_perm=50)'],
  [4, 'res'],
]
for (const [part, code] of CUSTOM) test(`part ${part} other code is custom: ${JSON.stringify(code)}`, () => {
  assert.deepEqual(readCode(part, code), { custom: true })
})

test('no code has no settings', () => {
  assert.deepEqual(readCode(1, '\n'), {})
})

test('a value changed by hand in the written layout is read', () => {
  assert.deepEqual(readCode(1, 'brain = ns.files.volume(\n    "a",\n    "<id>",\n    mean_above=0.35,\n)'), { root: 'a', pattern: '<id>', mean_above: 0.35 })
  assert.deepEqual(readCode(4, 'res = brain.glm(behavior).tfce(\n    n_perm=77,\n)'), { method: 'glm', correction: 'tfce', n_perm: 77 })
})

test('Python reads the same strings from the code', () => {
  const names = ['it\'s', 'say "hi"', 'back\\slash', 'two\nlines', 'café', 'brain \u{1F9E0}', '\t\u2028x']
  const settings = { path: names[0], id: names[1], score: names[2], confounds: names.slice(3) }
  const code = codeFor(2, settings)
  const py = 'import ast, json, sys\ncall = ast.parse(sys.stdin.read()).body[0].value\n' +
    'print(json.dumps({"path": ast.literal_eval(call.args[0]), **{k.arg: ast.literal_eval(k.value) for k in call.keywords}}))'
  const read = JSON.parse(execFileSync(python, ['-c', py], { input: code, encoding: 'utf8' }))
  assert.deepEqual(read, settings)
  assert.deepEqual(readCode(2, code), settings)
})
