// The arithmetic of the viewer, without NiiVue and without the page.
//
// A map is in file order: voxel (i, j, k) is at i + nx * (j + ny * k). `A` is
// the 4 x 4 voxel-to-mm affine as rows, `dims` is [nx, ny, nz].

/** Inverse of an affine (last row 0 0 0 1), by the adjugate of its 3 x 3 part. */
export function invert(A) {
  const [[a, b, c, x], [d, e, f, y], [g, h, i, z]] = A
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  const R = [
    [e * i - f * h, c * h - b * i, b * f - c * e],
    [f * g - d * i, a * i - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ].map(row => row.map(v => v / det))
  return [...R.map(r => [...r, -(r[0] * x + r[1] * y + r[2] * z)]), [0, 0, 0, 1]]
}

const times = (A, v) => [0, 1, 2].map(r => A[r][0] * v[0] + A[r][1] * v[1] + A[r][2] * v[2] + A[r][3])

/** The voxel nearest to `mm`, or -1 outside the grid. */
export function indexAt(mm, Ainv, dims) {
  const v = times(Ainv, mm).map(Math.round)
  return v.some((x, k) => x < 0 || x >= dims[k]) ? -1 : v[0] + dims[0] * (v[1] + dims[1] * v[2])
}

/** The centre of voxel `index` in mm. */
export function mmAt(index, A, dims) {
  const [nx, ny] = dims
  return times(A, [index % nx, Math.floor(index / nx) % ny, Math.floor(index / nx / ny)])
}

/**
 * Whether voxel `i` passes `rule`: {kind: "p", data, level} at or below the
 * level, {kind: "abs", data, level} at least the level in size, {kind: "none"}.
 * The maps are float32, so a p of exactly .05 is a little above the double .05;
 * the level is rounded the same way.
 */
export function passes(rule, i) {
  if (rule.kind === 'p') return rule.data[i] <= Math.fround(rule.level)
  if (rule.kind === 'abs') return Math.abs(rule.data[i]) >= Math.fround(rule.level)
  return true
}

/**
 * `map` as two maps that add up to it: `pass` and `rest`. `start` is the
 * strongest voxel that passes, or of the whole map when none does; `any` says
 * which. A voxel with value 0 (outside the mask) never counts as passing.
 */
export function split(map, rule) {
  const pass = new Float32Array(map.length), rest = new Float32Array(map.length)
  let best = 0, at = 0, bestAll = 0, atAll = 0
  for (let i = 0; i < map.length; i++) {
    const v = map[i], size = Math.abs(v)
    if (size > bestAll) { bestAll = size; atAll = i }
    if (passes(rule, i)) {
      pass[i] = v
      if (size > best) { best = size; at = i }
    } else rest[i] = v
  }
  return { pass, rest, start: best ? at : atAll, any: best > 0 }
}

/** NiiVue's mosaic of 8 axial slices, evenly spaced over the z range where `map` is not 0. */
export function mosaic(map, A, dims) {
  let low = Infinity, high = -Infinity
  for (let i = 0; i < map.length; i++) {
    if (map[i] === 0) continue
    const z = mmAt(i, A, dims)[2]
    if (z < low) low = z
    if (z > high) high = z
  }
  if (low > high) low = high = 0
  const z = [...Array(8)].map((_, k) => +(low + (k + 0.5) * (high - low) / 8).toFixed(1))
  return `A ${z.slice(0, 4).join(' ')} ; A ${z.slice(4).join(' ')}`
}

/** The values between which the middle 96% of the non-zero voxels lie. */
export function range(map) {
  const v = Float32Array.from(map).filter(x => x !== 0 && Number.isFinite(x)).sort()
  return v.length ? [v[Math.floor(v.length * 0.02)], v[Math.ceil(v.length * 0.98) - 1]] : [0, 1]
}
