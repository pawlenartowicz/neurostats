// The screen: reads the view.json at the address in ?data= and its maps, and
// draws them with NiiVue. An entry of view.json has a `file`, its name, and may
// have an `address`; without one the file is read next to view.json. Volume 0
// is the background, 1 the voxels that do not pass the threshold, 2 those that
// do; NiiVue cuts a map on its own values only, so the threshold by another map
// is applied here, by splitting the map in two.

import NiiVue from './nv/niivue.webgl2.js'
import { indexAt, invert, mmAt, mosaic, range, split } from './maps.js'

const $ = id => document.getElementById(id)
// The address of the data is a secret: the tab keeps it for a reload, and it
// leaves the address bar.
const data = new URLSearchParams(location.search).get('data') ?? sessionStorage.getItem('data') ?? 'data/view.json'
sessionStorage.setItem('data', data)
history.replaceState(null, '', location.pathname)
const BACKGROUND = 0, REST = 1, PASS = 2

const state = { view: null, maps: {}, dims: null, A: null, Ainv: null, shown: null, any: false }
const nv = new NiiVue({
  backgroundColor: [1, 1, 1, 1], fontColor: [0.3, 0.32, 0.34, 1], crosshairColor: [0.3, 0.32, 0.34, 0.6],
  isColorbarVisible: true,
})
window.viewer = { nv, state, ready: false }

const say = text => { $('message').textContent = text }
const short = x => String(x).replace(/^0\./, '.')
const pText = p => (p < 0.001 ? '< .001' : `= ${short(p.toFixed(3))}`)
// A p or q below .0001 would read 0.0000.
const value = (m, v) => (m.kind === 'stat' ? v.toFixed(2) : v > 0 && v < 1e-4 ? v.toExponential(1) : v.toFixed(4)).replaceAll('-', '−')
const entry = name => state.view.maps.find(m => m.name === name)
const option = (value, text) => Object.assign(document.createElement('option'), { value, textContent: text })

/** The values drawn for a map: a p or q map as -log10, so that stronger is larger. */
function drawn(name) {
  const { kind } = entry(name), data = state.maps[name]
  // A q can underflow to 0; 45 is past -log10 of every other float32.
  return kind === 'stat' ? data : data.map(p => Math.min(-Math.log10(p), 45))
}

function rule() {
  const by = $('by').value, level = Number($('level').value)
  if (by === 'none') return { kind: 'none' }
  if (by !== 'abs') return { kind: 'p', data: state.maps[by], level }
  // The size of a p map means nothing, so the cut is on the stat map then.
  const name = entry($('map').value).kind === 'stat' ? $('map').value : state.view.maps.find(m => m.kind === 'stat').name
  return { kind: 'abs', data: state.maps[name], level }
}

async function update() {
  state.shown = drawn($('map').value)
  const r = rule(), parts = split(state.shown, r)
  state.any = parts.any
  await nv.updateVolumeData(REST, parts.rest)
  await nv.updateVolumeData(PASS, parts.pass)
  const level = short($('level').value)
  say(parts.any || r.kind === 'none' ? '' : `nothing at or ${r.kind === 'abs' ? 'above' : 'below'} ${level}`)
  nv.setCrosshairPos(mmAt(parts.start, state.A, state.dims))
  layout()
}

function layout() {
  const v = $('layout').value
  nv.mosaicString = v === 'mosaic' ? mosaic(state.shown, state.A, state.dims) : ''
  if (v !== 'mosaic') nv.sliceType = Number(v)
}

function setThreshold(by, level) {
  $('by').value = by
  $('level').value = level
  $('level-text').textContent = by === 'abs' ? 'at or above' : 'at or below'
  $('level-label').hidden = by === 'none'
  levelStep()
}

// p and q: steps of 0.01 down to 0.01, of 0.001 below it; the statistic: steps of 0.1.
function levelStep() {
  const e = $('level'), p = $('by').value !== 'abs'
  e.step = p ? (Number(e.value) > 0.01 ? 0.01 : 0.001) : 0.1
  // The value attribute, not a min, is then the base of the steps, so a typed 0.035 stays.
  e.defaultValue = e.value
}

// NiiVue outlines every overlay together, the faded rest included, which then
// traces the whole mask; so the outline is drawn only while the rest is hidden.
// Its width is in voxels: at most 1, fractions draw a band inside the next voxel.
function outline() {
  const hidden = $('rest').value === '0'
  $('outline').disabled = !hidden
  nv.volumeOutlineWidth = hidden ? Number($('outline').value) : 0
}

function place(mm) {
  const i = indexAt(mm, state.Ainv, state.dims)
  const parts = [['x', 'y', 'z'].map((a, k) => `${a} ${mm[k].toFixed(0).replace('-', '−')}`).join('  ')]
  if (i >= 0) {
    for (const m of state.view.maps) {
      parts.push(`${m.name} ${value(m, state.maps[m.name][i])}`)
    }
  }
  $('place').replaceChildren(...parts.map(text => Object.assign(document.createElement('span'), { textContent: text })))
}

/** The real values of a loaded volume: NIfTI may store them scaled. */
function values(volume) {
  const { scl_slope: slope, scl_inter: inter } = volume.hdr
  return slope && (slope !== 1 || inter) ? Float32Array.from(volume.img, v => v * slope + inter) : volume.img
}

/** The address at `href`, which must be of this site: one such as `javascript:`
    would run code when "Download maps" follows it. */
function addressOf(href, base) {
  const url = new URL(href, base)
  if (url.origin !== location.origin) throw new Error(`${href} is not an address of this site`)
  return url.href
}

// What NiiVue loads for an entry. The reader is chosen by the extension, which a blob: address lacks.
const source = m => ({ url: m.address, name: m.file })

// `background` is what NiiVue loads for volume 0, nothing for none.
async function load(background) {
  const first = source(state.view.maps[0])
  const overlay = {
    ...first, colormap: 'nsRed', colormapNegative: 'nsBlue', calMin: 0.001, calMax: Number($('range').value),
  }
  const [low, high] = background ? range(values(await nv.prepareVolume(background))) : [0, 1]
  await nv.loadVolumes([
    background ? { ...background, colormap: 'nsGrey', calMin: low, calMax: high, isColorbarVisible: false }
      : { ...first, opacity: 0, isColorbarVisible: false },
    { ...overlay, name: 'rest.nii.gz', opacity: Number($('rest').value), isColorbarVisible: false },
    { ...overlay, name: 'pass.nii.gz' },
  ])
}

const near = (a, b) => a.every((row, r) => row.every((v, c) => Math.abs(v - b[r][c]) < 1e-3))

async function ownBackground() {
  const file = $('own').files[0]
  if (!file) return
  let volume
  try {
    volume = await nv.prepareVolume({ url: file })
  } catch (e) {
    return say(`${file.name} could not be read: ${e.message}`)
  }
  const same = state.dims.every((n, k) => volume.hdr.dims[k + 1] === n) && near(rows(volume), state.A)
  if (!same) return say(`${file.name} is not on the grid of the maps`)
  await load({ url: file })
  await update()
}

const rows = volume => [0, 1, 2, 3].map(r => Array.from(volume.hdr.affine[r]))

function download(href, name) {
  Object.assign(document.createElement('a'), { href, download: name }).click()
}

function wire() {
  $('map').onchange = () => {
    const own = entry($('map').value).p
    if (own === null) setThreshold('none', '')
    else if (own) setThreshold(own, state.view.default.below ?? 0.05)
    return update()
  }
  $('by').onchange = () => {
    setThreshold($('by').value, $('by').value === 'abs' ? 3 : state.view.default.below ?? 0.05)
    return update()
  }
  $('level').oninput = levelStep
  $('level').onchange = update
  $('rest').onchange = () => { outline(); return nv.setVolume(REST, { opacity: Number($('rest').value) }) }
  $('outline').oninput = outline
  $('layout').onchange = layout
  $('cut').onchange = () => nv.setClipPlaneDepthAziElev($('cut').checked ? 0.1 : 2, 270, 0)
  $('range').onchange = () => Promise.all([REST, PASS].map(i => nv.setVolume(i, { calMax: Number($('range').value) })))
  $('own').onchange = ownBackground
  $('picture').onclick = () => nv.saveBitmap('neurostats.png')
  $('download').onclick = () => state.view.maps.forEach(m => download(m.address, m.file))
}

async function start() {
  if (!document.createElement('canvas').getContext('webgl2')) {
    $('side').inert = true
    return say('This viewer needs WebGL2, which this browser does not have or has turned off.')
  }
  const at = addressOf(data, location.href), answer = await fetch(at)
  if (!answer.ok) throw new Error(`no result at ${at}`)
  const view = state.view = await answer.json()
  for (const m of [...view.maps, ...(view.background ? [view.background] : [])]) m.address = addressOf(m.address ?? m.file, at)
  $('name').textContent = view.title
  $('summary').textContent = Object.entries(view.summary ?? {}).map(([k, p]) => `${k} ${pText(p)}`).join(' · ')

  $('map').append(...view.maps.map(m => option(m.name, m.name)))
  $('by').append(...view.maps.filter(m => m.kind !== 'stat').map(m => option(m.name, m.name)),
    option('abs', 'size of the value'), option('none', 'everywhere'))
  $('map').value = view.default.map
  setThreshold(view.default.mask_by ?? 'none', view.default.below ?? '')

  // The red and blue of BcaResult.plot. The first colour is clear: NiiVue
  // paints the zero voxels of an overlay with it.
  nv.addColormap('nsRed', { R: [253, 253, 178], G: [219, 219, 24], B: [199, 199, 43], A: [0, 255, 255], I: [0, 1, 255] })
  nv.addColormap('nsBlue', { R: [209, 209, 33], G: [229, 229, 102], B: [240, 240, 172], A: [0, 255, 255], I: [0, 1, 255] })
  // Grey that turns clear over its lowest quarter, so the weak voxels at the
  // edge of the mask fade into the white page instead of making a black rim.
  nv.addColormap('nsGrey', { R: [0, 64, 255], G: [0, 64, 255], B: [0, 64, 255], A: [0, 255, 255], I: [0, 64, 255] })
  await nv.attachToCanvas($('canvas'))
  await load(view.background && source(view.background))
  for (const m of view.maps) {
    state.maps[m.name] = Float32Array.from((await nv.prepareVolume(source(m))).img)
  }
  const overlay = nv.volumes[PASS]
  state.dims = Array.from(overlay.hdr.dims).slice(1, 4)
  state.A = rows(overlay)
  state.Ainv = invert(state.A)

  nv.addEventListener('locationChange', e => place(Array.from(e.detail.mm)))
  nv.clipPlaneColor = [0, 0, 0, 0]
  // Without this the empty voxels of the background are drawn black.
  nv.volumeIsAlphaClipDark = true
  // Without this a 2D slice ignores the clear part of nsGrey.
  nv.volumeIsColormapAlphaOn2D = true
  nv.isOrientCubeVisible = false
  nv.showRender = 1
  // 2 x 2; left alone, a wide window puts the four panels in one row.
  nv.multiplanarType = 2
  outline()
  await update()
  wire()
  window.viewer.ready = true
}

$('side').onsubmit = e => e.preventDefault()
start().catch(e => { say(`The viewer could not start: ${e.message}`); console.error(e) })
