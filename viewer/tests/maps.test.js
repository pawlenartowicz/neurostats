import assert from 'node:assert/strict'
import { test } from 'node:test'
import { indexAt, invert, mmAt, mosaic, range, split } from '../maps.js'

const A = [[-2, 0, 0, 10], [0, 2, 0, -4], [0, 0, 2, -6], [0, 0, 0, 1]], dims = [5, 4, 3]

test('a flipped grid: voxel to mm and back', () => {
  assert.deepEqual(mmAt(1 + 5 * (2 + 4 * 1), A, dims), [8, 0, -4])
  assert.equal(indexAt([8, 0, -4], invert(A), dims), 1 + 5 * (2 + 4 * 1))
  assert.equal(indexAt([100, 0, 0], invert(A), dims), -1)
})

test('an oblique grid: every voxel comes back', () => {
  const c = Math.cos(0.4), s = Math.sin(0.4)
  const B = [[-2 * c, 1.5 * s, 0.2, 3], [2 * s, 1.5 * c, 0, -7], [0.1, 0, 3, 11], [0, 0, 0, 1]], inv = invert(B)
  for (let i = 0; i < 60; i++) assert.equal(indexAt(mmAt(i, B, dims), inv, dims), i)
})

test('split by p: at the level passes, strongest passing voxel first', () => {
  const p = Float32Array.of(0.05, 0.0501, 1), t = Float32Array.of(-4, 6, 0)
  const s = split(t, { kind: 'p', data: p, level: 0.05 })
  assert.deepEqual([...s.pass], [-4, 0, 0])
  assert.deepEqual([...s.rest], [0, 6, 0])
  assert.equal(s.start, 0)
  assert.equal(s.any, true)
  const n = split(t, { kind: 'p', data: p, level: 0.01 })
  assert.equal(n.any, false)
  assert.equal(n.start, 1)
})

test('split by size and without a threshold', () => {
  const t = Float32Array.of(-4, 3, 0)
  assert.deepEqual([...split(t, { kind: 'abs', data: t, level: 4 }).pass], [-4, 0, 0])
  assert.deepEqual([...split(t, { kind: 'none' }).pass], [-4, 3, 0])
  assert.equal(split(new Float32Array(3), { kind: 'none' }).any, false)
})

test('the mosaic covers the slices that hold values', () => {
  const map = new Float32Array(60)
  map[0] = 1
  map[59] = 1
  const z = mosaic(map, A, dims).match(/-?[\d.]+/g).map(Number)
  assert.equal(z.length, 8)
  assert.ok(z.every((v, k) => v > -6 && v < -2 && (k === 0 || v > z[k - 1])))
})

test('the range leaves out zeros and the 2% at each end', () => {
  assert.deepEqual(range(Float32Array.from({ length: 101 }, (_, i) => i)), [3, 98])
})
