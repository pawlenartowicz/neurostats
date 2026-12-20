# neurostats — crate guide

Front page: [`README.md`](../../README.md). API
reference: `cargo doc --open` or docs.rs once published.

## Layers as built

**L0 — adjacency (`no_std` core, no feature needed).** `Domain` is an
undirected graph over the in-mask voxels of a 3-D volume or over a
caller-built neighbour list. Built with `Domain::from_volume`,
`Domain::from_mask`, or `Domain::from_csr`; read back with `Domain::to_csr`,
`Domain::neighbours_into`, `Domain::n_nodes`, `Domain::n_edges`. `Conn`
carries the connectivity choice.

**L1 — TFCE (`no_std` core, no feature needed).** `tfce` / `tfce_into` /
`tfce_naive` enhance a statistic map over a `Domain`; `tfce_tail_into` does it
for a chosen `Tail` (the map, the negated map, or their signed difference);
`TfceParams` and `Weighting` set the rule; `TfceWorkspace` lets a caller reuse
allocations across calls. `tfce_bands` / `tfce_bands_into` /
`tfce_bands_naive` take an explicit band list instead of a threshold grid.

**L2 — brain store (`no_std` core, no feature needed).** `Store` is the
voxel-major `f64` copy of the brain data that the permutation loop reads,
each node's column residualised against a nuisance basis and scaled to unit
norm. `nuisance_basis` builds that basis from the confounds and the intercept.

**L3 — permutation inference for a linear model (feature `std`; threading needs `parallel`).** `tfce_ols` runs `brain ~ tested + confounds + intercept` end to end; with no tested regressor it tests the intercept, which without confounds is the one-sample test. TFCE is optional. `PermOpts` carries the settings; `PermProblem::ols` holds everything fixed across draws, and `PermProblem::gls` does the same for the GLS and ridge t maps; `stat_batch` gives the statistic maps of a batch of draws; `run_range` runs a range of draws into a `NullPartial` using a `PermWorkspace`; `finalize` turns a merged null into an `Inference`, which carries a `NullState`. The p-value rules are public functions of a stored null: `p_fwe_t`, `p_fwe_tfce`, `q_fdr_bh` and `min_p_value` (CommonStats's, re-exported). The row shuffle and the sign flips of a draw are `commonstats::resample::draw_permutation` and `draw_sign_flips`. `run_threads` and `tfce_ols_threads` (feature `parallel`) spread the same draws over a rayon pool.

## `Domain`

```rust
pub fn from_volume(dims: [usize; 3], conn: Conn) -> Self
pub fn from_mask(mask: &[bool], dims: [usize; 3], conn: Conn) -> Result<Self, NeuroError>
pub fn from_csr(offsets: Vec<u32>, neighbours: Vec<u32>) -> Result<Self, NeuroError>
```

`from_volume` is every voxel of `dims` in-mask (dense grid); it panics only
if `dims[0]·dims[1]·dims[2]` exceeds `u32::MAX` voxels. `from_mask` takes one
`bool` per voxel in row-major order of `dims`; `mask.len()` must equal the
`dims` product (`NeuroError::MismatchedLengths` otherwise), and a grid with
more than `u32::MAX` voxels returns `NeuroError::TooManyNodes` before the
length check runs. Both build a *lattice*: `dims`, `conn`, and the in-mask
voxel indices are kept, and each neighbour row is derived from voxel
coordinates on demand — no per-node neighbour list is stored, and the TFCE
sweep runs in voxel-index space for a lattice domain.

`from_csr` builds a *CSR* domain from the caller's own `(offsets, neighbours)` arrays — the route for surface meshes and scipy sparse matrices. `n = offsets.len() - 1`; `offsets` must be non-decreasing with `offsets[n] == neighbours.len()`; every neighbour index `< n`; no self-loops; no neighbour repeated within a row; and the graph symmetric, which the TFCE sweep needs. Violations return `NeuroError::InvalidAdjacency`.

Both representations answer `to_csr`, `neighbours_into`, `n_nodes`, and
`n_edges` with the same graph, but `==` compares representations, so a
lattice domain never equals the CSR domain built from its own `to_csr`.
`to_csr() -> Result<(Vec<u32>, Vec<u32>), NeuroError>` materialises the
adjacency in the crate's neighbour order; a lattice does this in `O(edges ·
log V)` and returns `NeuroError::TooManyNodes` if the directed edge count
does not fit `u32`; a CSR domain clones its arrays. `n_edges()` is O(1) (free)
for a CSR domain (the array length) and O(voxels) for a lattice domain
(recomputed on every call, since a lattice does not store its edge count).

**Node order.** Node `i` is the `i`-th in-mask voxel in row-major (C-order)
scan of `dims` — `linear = (x·dims[1] + y)·dims[2] + z`, the same order as
`numpy.ndarray.ravel()`. Worked example: `Domain::from_volume([2, 2, 1],
Conn::Face)` has all four voxels in-mask (`nx=2, ny=2, nz=1`), so node
indices and their voxel coordinates are:

| node | (x, y, z) |
|---|---|
| 0 | (0, 0, 0) |
| 1 | (0, 1, 0) |
| 2 | (1, 0, 0) |
| 3 | (1, 1, 0) |

With `Conn::Face`, node 0's neighbours are node 1 (`y` differs by 1) and node
2 (`x` differs by 1); node 3's neighbours are node 1 and node 2 by symmetry.

**`Conn` offsets.** `Conn::Face` enumerates 6 `(dx, dy, dz)` offsets (exactly
one non-zero coordinate), `Conn::Edge` 18 (one or two non-zero), `Conn::Vertex`
26 (any non-zero combination in `{-1,0,1}³ \ {0}`) — the full 3-D neighbour
template before boundary clipping; a boundary or in-mask voxel may realize
fewer than that count.

**Extent map.** `extent(&self, seed: &[bool], weak: &[bool]) -> Result<Vec<u8>, NeuroError>` marks `2` on the seeds, `1` on a non-seed node with `weak` set that is joined to a seed by a path of nodes each with `seed` or `weak` set, and `0` elsewhere. Every marked region holds a seed: with no seed the map is all `0`. `NeuroError::MismatchedLengths` when either slice is not `n_nodes()` long. Checked on path graphs worked out by hand (`src/domain.rs`, the `extent_*` tests).

## Searchlight spheres

```rust
pub fn from_affine(mask: &[bool], dims: [usize; 3], affine: &[f64; 12], radius_mm: f64, stride: usize) -> Result<Layout, NeuroError>
```

`Layout` (in the `no_std` core) reads the voxel grid's affine and gives the searchlight geometry that BCA's local test works on. `mask` is C-order over `dims`, as in `Domain::from_mask`; `affine` is the first three rows of the 4 × 4 voxel-to-world matrix, row-major.

- **Centres.** The in-mask voxels whose grid indices are all multiples of `stride` (aligned to grid index 0); `stride = 1` gives every voxel. Centre `c` is the `c`-th of them in C-order.
- **Sphere.** The in-mask voxels whose world distance from the centre, through the affine's 3 × 3 part, is at most `radius_mm` (with a relative slack of `1e-12`, so voxels exactly on the boundary are in): 123 voxels at 6 mm and 2 mm voxels, fewer at the mask edge.
- **Blocks.** Voxel `(i, j, k)` belongs to the block of the centre at `(⌊i/s⌋·s, ⌊j/s⌋·s, ⌊k/s⌋·s)`, `s = stride`, when that voxel is in the mask, and to no block otherwise.

Accessors: `n_nodes()`, `centres()` (store node ids, ascending), `sphere(c)` (store node ids of centre `c`'s sphere, ascending), `centre_domain()` (`Domain::from_mask` of the mask subsampled `[::stride]` per axis, face connectivity; node `c` is centre `c`), `voxel_centre()` (per node, its block's centre index, `-1` for none), `radius_mm()`, `stride()`.

Errors: `NeuroError::MismatchedLengths` when `mask.len()` is not the `dims` product; `NeuroError::TooManyNodes` for a grid of more than `u32::MAX` voxels; `NeuroError::InvalidParams` when `radius_mm` is not finite and `> 0`, `stride == 0`, or the affine has a non-finite entry or a singular 3 × 3 part.

Checks, on small grids worked out by hand (`src/layout.rs`): `sphere_has_123_voxels_at_2mm_radius_6`, `centres_are_the_stride_grid`, `sphere_follows_voxel_size` (anisotropic and sheared affines), `voxel_centre_maps_blocks`, `refuses_bad_geometry`.

## TFCE

```rust
pub struct TfceParams {
    pub e: f64,       // extent exponent E; Smith–Nichols/MNE default 0.5
    pub h: f64,       // height exponent H; default 2.0; > -1 under Weighting::Exact
    pub start: f64,   // first threshold h_0; nodes with stat <= start get 0; >= 0 under Exact; unused by Nilearn, Fsl, Palm
    pub step: f64,    // threshold spacing; > 0, finite; unused by Exact, Nilearn, Fsl, Palm
    pub weighting: Weighting,
}
```

```rust
use neurostats::{Conn, Domain, TfceParams, Weighting, tfce};

// mask: one bool per voxel in row-major (C) order of dims; stat: one f64 per
// in-mask voxel in the same scan order.
let dims = [4, 4, 4];
let mask = vec![true; 64];
let stat: Vec<f64> = (0..64).map(|i| (i % 5) as f64).collect();

let dom = Domain::from_mask(&mask, dims, Conn::Vertex).unwrap();
let p = TfceParams { e: 0.5, h: 2.0, start: 0.5, step: 0.5, weighting: Weighting::SmithNichols };
let enhanced = tfce(&dom, &stat, &p).unwrap();
assert_eq!(enhanced.len(), dom.n_nodes());
```

Under `SmithNichols` and `MneStep`, thresholds are NumPy `arange(start,
max(stat), step)` (start inclusive, stop exclusive), so the largest node
clears every band, and membership at a threshold is strict: `stat > h`.

Infinite values: `max(stat)` and every grid mean the largest finite value. A `+∞` node (a perfect fit) is above every threshold, so it counts in its cluster's extent at every height, and its own TFCE is `+∞`. A `−∞` node gets 0. A NaN in `stat` is `NeuroError::NonFiniteStat`.

The six `Weighting` variants:

- `SmithNichols`: `w_i = h_i^H · step`, the stepped integral of Smith &
  Nichols (2009). Neither FSL nor PALM uses this grid: their rules are `Fsl`
  and `Palm`.
- `MneStep`: `w_0 = |h_0|^H`, `w_i = |h_i − h_{i−1}|^H` for `i ≥ 1` — no
  `· step` factor and no threshold value — matching MNE-Python (`_find_clusters`,
  ≤ 1.12.1).
- `Exact`: closed-form `∫_{h0}^{stat[v]} e_v(h)^E · h^H dh` with `h0 = start`,
  no threshold grid and no `step`; `e_v(h)` is piecewise constant between
  distinct `stat` values, so a run of constant component size `s` over `[a,
  b)` contributes `s^E · (b^{H+1} − a^{H+1}) / (H+1)`. Requires `h > −1` and
  `start ≥ 0` (`NeuroError::InvalidParams` otherwise). Recommended for new
  analyses (`start = 0`).
- `Nilearn`: nilearn's `calculate_tfce` under `dh="auto"`. Thresholds are
  NumPy `linspace(0, max(stat), 101)[1:]`: 100 equal steps, rebuilt for every
  map, the last one being the maximum itself. `w_i = h_i^H` with no step
  factor, and membership is `stat >= h_i`, so the largest node is in every
  band. `start` and `step` are not used but are still validated. A map with
  `max(stat) <= 0` gets all zeros.
- `Fsl`: FSL `fslmaths -tfce H E C`. The step is `max(stat) / 100` rounded to
  float32, and the thresholds `0, dt, 2·dt, …` are added up in float32 while
  below `max(stat) + dt`. `w_i = h_i^H` with no step factor, and membership is
  strict, `stat > h_i`. `start` and `step` are not used but are still
  validated. A map with a finite value past `f32::MAX` is `NeuroError::InvalidParams`;
  a map with `max(stat) <= 0` gets all zeros. FSL's zeroing of the image's
  outer frame is not reproduced.
- `Palm`: PALM `palm_tfce` with its automatic `dh = max(stat) / 100`: the
  thresholds and membership of `Nilearn`, and `w_i = h_i^H · dh`, the
  `Nilearn` sum times `dh`. `start` and `step` are not used but are still
  validated. A map with `max(stat) <= 0` gets all zeros.

`tfce(domain, stat, params) -> Result<Vec<f64>, NeuroError>` allocates a fresh
`TfceWorkspace` per call; `tfce_into(domain, stat, params, ws, out)` reuses a
caller-owned `TfceWorkspace` and writes into a caller-owned `out` — the
allocation-free entry point for a permutation loop. Both compute the same
quantity by one descending union-find sweep (nodes sorted by `stat`,
activated as the threshold drops below them, merged in a disjoint-set
forest). `tfce_naive` re-clusters at every threshold from scratch and is the
readable oracle both are checked against; it agrees with `tfce`/`tfce_into`
to `rel 1e-12` (abs floor `1e-12 · max`), not bit equality, because the
summation order differs.

```rust
pub enum Tail { Positive, Negative, TwoSided }
pub fn tfce_tail_into(domain: &Domain, stat: &[f64], params: &TfceParams, tail: Tail,
                      ws: &mut TfceWorkspace, out: &mut [f64]) -> Result<(), NeuroError>
```

`tfce_tail_into` writes `TFCE(stat)` (`Positive`), `TFCE(−stat)` (`Negative`)
or `TFCE(stat) − TFCE(−stat)` (`TwoSided`, signed) into `out`, reusing `ws`.
`tfce_into` is the `Positive` case. Under the grid rules the thresholds come
from the maximum of the map being enhanced, and the two passes of a two-sided
call share one grid, built from `max |stat|`. That changes no value under
`SmithNichols` and `MneStep`, and it is nilearn's two-sided rule under
`Nilearn`. FSL and PALM have no two-sided TFCE, so under `Fsl` and `Palm` a
two-sided map follows this rule, not either tool.

`tfce_bands(domain, stat, thresholds, weights, e, strict) ->
Result<Vec<f64>, NeuroError>` (and `tfce_bands_into`, allocation-free) take an
explicit strictly increasing `thresholds` list, a same-length `weights` list,
and a `strict` flag (`stat > h` when `true`, `stat >= h` otherwise — nilearn's
convention). `tfce_bands_naive` is the readable per-band re-clustering oracle
for `tfce_bands`. With `thresholds = arange(start, max(stat), step)`, the
matching `Weighting` weights, and `strict = true`, `tfce_bands` is
bit-identical to `tfce`.

Errors: `NeuroError::MismatchedLengths` if `stat.len() != domain.n_nodes()`
(or `out.len() != domain.n_nodes()` for the `_into` variants, checked before
`stat`); `NeuroError::NonFiniteStat` on a NaN in `stat`;
`NeuroError::InvalidParams` if `step <= 0` or any `TfceParams` field is
non-finite, under `Weighting::Exact` if `h <= -1` or `start < 0`, under `Weighting::SmithNichols` if `start < 0`, under SmithNichols and MneStep if the grid would hold more than `u32::MAX` thresholds, or under
`Weighting::Fsl` if a finite value of `stat` is past `f32::MAX`;
`NeuroError::InvalidBands` from the `tfce_bands*` family if `thresholds` and
`weights` differ in length, hold a non-finite value, or `thresholds` is not
strictly increasing.

## Permutation inference

### Model and statistic

One linear model per node, the same design for every node:

```
brain ~ tested + confounds + intercept     (tested given: the t of tested)
brain ~ intercept + confounds              (tested = None: the t of the intercept)
```

Nothing is refitted per draw. The preparation is done once:

1. `nuisance_basis(confounds, n, intercept) -> Result<Vec<f64>, NeuroError>`
   orthonormalises the nuisance columns into `Q`: the constant column first
   when `intercept` is set, then the confound columns in order, by modified
   Gram–Schmidt with one re-orthogonalisation pass. A column whose norm after
   residualising is at most `1e-10` of its norm before is dropped; `q` is the
   number kept. `confounds` is row-major `n × c`. The result holds the `q`
   vectors one after another (`q = len / n`). `intercept` is `true` when a
   regressor is tested and `false` when the intercept is tested.
2. `Store::from_f64(src, n, n_nodes, rows, basis)` and `Store::from_f32(..)`
   build the store in one tiled pass over a subject-major source: gather the
   rows listed in `rows`, widen to `f64`, transpose to voxel-major,
   residualise each node's column against `Q` and scale it to unit norm. A
   node whose norm after residualising is at most `1e-10` of its norm before
   is stored as zeros. `n` is the number of rows of the source; the store has
   `rows.len()` subjects. Memory: `rows.len() · V · 8` bytes.
3. `PermProblem::ols(domain, store, tested, opts)` residualises the tested
   column (`tested`, or a constant column for `tested = None`) against `Q`
   and scales it to unit norm. If nothing is left of it (`1e-10` rule again)
   the call fails with `NeuroError::DegenerateDesign`. With `tested` given
   this column is `e`; with `tested = None` the design block is
   `W = [intercept column, Q]`, `n × p` with `p = 1 + q` and orthonormal
   columns.

With `d` the node's store column, `tested` given, draw `b` takes
`z_b = (I − Q Q') π_b(e)` (the shuffle `π_b` below):

```
beta = z_b' d / ‖z_b‖
t    = beta · sqrt((n − q − 1) / (1 − beta²))
```

`z_b` is orthogonal to `Q`, so this is the t of `z_b` in the fit of the raw
data on `[z_b, Q]`; for draw 0 it is the ordinary OLS t of the raw data. It is
the GLS and ridge statistic of `PermProblem::gls` with `M = I`. A draw with
`‖z_b‖ ≤ 1e-10` (`‖e‖ = 1`; the shuffled residual lies in the span of `Q`,
which a binary behaviour and a binary confound can give) is a failed draw:
its map is NaN, it is counted in `NullState::failed`, and it counts as
extreme in every p, as in CommonStats `Ols`.

`tested = None`: the rows of `W` are sign-flipped by `R_b` (below):

```
beta = (R_b x)' d              nuisance = (R_b Q)' d
rss  = 1 − beta² − Σ nuisance²
t    = beta · sqrt((n − q − 1) / rss)
```

This is the t of the full model fitted to the nuisance-residualised data with
the design rows flipped. With no confounds it is the one-sample t,
`mean / sqrt(var / n)` with `ddof = 1`. nilearn 0.14.1
(`t_score_with_covars_and_normalized_design`) has the same formula. The
nuisance term is part of every draw's statistic: with confounds `(R_b Q)' d`
is not zero for `b ≥ 1`.

In both forms a node with `1 − beta² ≤ 4ε · (n − q − 1)` (or
`rss ≤ 4ε · (n − q − 1)`; ε is the `f64` epsilon) is a perfect fit, the strongest evidence, and gets `t = ±∞` by the sign of `beta`. A sign-flip node with `beta = 0` there gets `t = 0`. A node the store zeroed gets `t = 0`.

### Draws

- `tested` given: the behaviour residual `e` is shuffled, projected off `Q`
  again, and the brain data stay fixed: the Smith method of Winkler et al.
  2014 (NeuroImage 92:381), the scheme of `PermProblem::gls`.
  `commonstats::resample::draw_permutation(n, draw, seed, out)` writes the
  shuffle: `π_b(e)[i] = e[out[i]]`. Draw 0 is the identity; draw `b ≥ 1` is
  `commonstats::resample::gen_resample_indices(Scheme::Permutation, n, b, seed)`.
- `tested = None`: the rows are sign-flipped by
  `commonstats::resample::draw_sign_flips`. `sign_flip_draws(n, n_perm)` gives
  the draw count: when `n < 64 && 2^n ≤ n_perm` every pattern is enumerated,
  `B = 2^n`, and draw `k` flips subject `i` when bit `i` of `k` is set.
  Otherwise draw 0 is the identity and draw `b ≥ 1` is
  `commonstats::resample::gen_sign_flips(n, b, seed)`.

`B` counts the identity draw.

### Options and the loop

```rust
pub struct PermOpts<'a> {
    pub params: Option<TfceParams>,      // TFCE settings; None skips the TFCE stage
    pub tail: Tail,                      // Positive, Negative or TwoSided
    pub seed: u64,
    pub n_perm: u64,                     // draw budget, identity included; 1..=u32::MAX
    pub batch: usize,                    // draws per pass over the store; >= 1
    pub extend: Option<&'a NullState>,   // a null to continue
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>, // returns true to stop the run
    pub progress: Option<&'a AtomicUsize>, // the run adds its finished draws here
    pub mean_last: bool,                 // the store's last basis vector is the row mean
}
```

`PermOpts::new(params, tail, seed, n_perm)` sets the default `batch`, `extend = None`, `cancel = None`, `progress = None` and `mean_last = false`. The batch size changes speed and memory, never a result: each dot product is one sum in subject order whatever the batch.

The row mean as a nuisance term: build the store on `with_row_mean(basis, row_mean, data_scale)`, which appends `g`, the row mean residualised against `basis` at unit norm (`DegenerateDesign` when its residual is at most `1e-10 · max(‖row_mean‖, data_scale)`, `data_scale` the largest norm of a raw data column), and set `mean_last`. `PermProblem::ols` with a tested column and `PermProblem::gls` then shuffle the residual of the tested column against the basis without `g`, and project each draw off the whole basis: the draws of the model without the row mean, with the observed map of the model with it. The other constructors refuse `mean_last`. `Engine::Ols`, `Gls` and `Ridge` record it, so `extend` continues only a run with the same value.

`PermWorkspace::new(&problem)` holds one thread's buffers: the batch matrix (`n × batch·p`), `batch` statistic maps, one TFCE map and a `TfceWorkspace`.

`stat_batch(problem, draws, ws) -> &[f64]` returns the statistic maps of up to `batch` draws, one after another, without TFCE.

`run_range(problem, draws, ws) -> Result<NullPartial, NeuroError>` runs the draws `draws` (a `Range<u64>` within `problem.draws()`) and returns their `NullPartial`: per draw the maximum over nodes of the tested t quantity and, with TFCE, of the tested TFCE quantity, and with TFCE per node a count of draws whose tested TFCE quantity reached the observed one (`≥`), and the number of failed draws. A failed draw (a NaN map) has `max_t` NaN (the maximum is a fold that returns NaN once a node is NaN); with TFCE it skips TFCE, its `max_tfce` is NaN and every node's count goes up by one. `NullPartial::merge` (the `Mergeable` impl) appends the other partial's maxima after its own and adds the counts and failed draws, so merging the partials of consecutive draw ranges in order gives the maxima in draw order. `NullPartial::empty(n_nodes, tfce)` is the identity to merge into. `finalize(problem, null) -> Result<Inference, NeuroError>` turns the merged null into the p-maps; it errors with `NeuroError::InvalidParams` if `null` does not hold exactly the problem's draws.

Stopping a run: `run_range` and `run_threads` call `PermOpts::cancel` before each batch of draws, `PermProblem::bca_patterns` before each tile of 256 nodes (it goes over the nodes twice) and `PermProblem::bca_searchlight` before each centre. At the first `true` they return `NeuroError::Cancelled`, with no partial result. `run_threads` calls it from its threads. To stop from another thread, read a flag: `let stop = || flag.load(Ordering::Relaxed);` and `opts.cancel = Some(&stop);`. A run that is not stopped gives the same bits with and without `cancel`.

Progress: `run_range` adds the number of draws of each batch to `PermOpts::progress` once the batch is done, so another thread can read how far the run is. Several runs may share one counter. The counter changes no result.

The tested quantity follows the tail:

| Tail | Of the t map | Of the TFCE map | Null value of a draw |
|---|---|---|---|
| `Positive` | `t` | `tfce` | the maximum |
| `Negative` | `−t` | `tfce` of the negated map | the maximum |
| `TwoSided` | `\|t\|` | `\|tfce\|` of the signed difference | the maximum |

```rust
pub struct Inference {
    pub stat_obs: Vec<f64>,   // observed statistic, signed
    pub p_fwe: Vec<f64>,      // TFCE FWE: #{b : max_tfce[b] >= T(v)} / B; empty without TFCE
    pub p_unc: Vec<f64>,      // TFCE uncorrected: #{b : T_b(v) >= T(v)} / B; empty without TFCE
    pub p_fwe_t: Vec<f64>,    // voxel FWE: #{b : max_t[b] >= T(v)} / B
    pub q_fdr: Vec<f64>,      // Benjamini–Hochberg over all nodes, parametric p of t
    pub df: usize,            // n − q − 1
    pub null: NullState,
}

pub struct NullState {
    pub seed: u64,
    pub max_t: Vec<f64>,      // per draw, in draw order, draw 0 first; len B
    pub max_tfce: Vec<f64>,   // per draw, in draw order; empty without TFCE
    pub exceed: Vec<u32>,     // per node: draws with T_b(v) >= T(v); empty without TFCE
    pub failed: u64,          // failed draws among 1..B: NaN in max_t and max_tfce, extreme in every p
    pub stat_obs: Vec<f64>,   // observed statistic, signed
    pub tfce_obs: Vec<f64>,   // observed TFCE map (signed under TwoSided); empty without TFCE
    pub params: Option<TfceParams>,
    pub tail: Tail,
    pub n: usize,
    pub n_nodes: usize,
    pub q: usize,
    pub engine: Engine,
}
```

The p-maps count with `≥` and include the identity draw, so every p is at least `1/B` and never `0`. A failed draw counts as extreme in every p. `q_fdr` is the one map that does not come from the permutations: it is Benjamini–Hochberg over the parametric p of the observed t.

The null values are stored in draw order, not sorted. The p-value rules are public functions of a stored null, so a caller can compute them again from a saved `NullState`:

```rust
pub fn p_fwe_t(max_t: &[f64], stat: &[f64], tail: Tail) -> Result<Vec<f64>, NeuroError>
pub fn p_fwe_tfce(max_tfce: &[f64], tfce: &[f64], tail: Tail) -> Result<Vec<f64>, NeuroError>
pub fn q_fdr_bh(stat: &[f64], df: usize, tail: Tail) -> Result<Vec<f64>, NeuroError>
pub use commonstats::resample::min_p_value; // Result<f64, StatError>
```

- `p_fwe_t` and `p_fwe_tfce`: `p_j = #{b : max[b] ≥ T_j} / B` with `T_j` the tested quantity of node `j` under the tail, on a sorted copy by binary search (`commonstats::resample::p_fwe`). An empty null is `NeuroError::InvalidParams`.
- `q_fdr_bh`: per node, p from Student t with `df` degrees of freedom, `min(2·sf(|t|), 1)` (`TwoSided`), `sf(t)` (`Positive`), `sf(−t)` (`Negative`), computed from the upper tail directly. A node with `t == 0.0` exactly gets `p = 1`; `±∞` gives p exactly 0 or 1 (a perfect-fit node). Then `q_(i) = min(1, min_{k ≥ i} p_(k) · V / k)` over the p sorted ascending, mapped back to node order (`commonstats::p_adjust_bh`). `df == 0` is `InvalidParams`, a NaN in `stat` is `NonFiniteStat`.
- `min_p_value`: `K ≥ 1` nulls of equal length `B`, each in draw order with draw 0 the observed data and larger values more extreme, all drawn with the same draws (same seed, draw count and subjects). Per null `p_k(b) = #{b' : s_k(b') ≥ s_k(b)} / B`, `m(b) = min_k p_k(b)`, and the result is `#{b : m(b) ≤ m(0)} / B`. With `K = 1` it is that null's own p of draw 0. A NaN shuffled draw counts as extreme.

This example builds the pieces by hand from an `f32` source with a row index,
splits the draws into two ranges, and checks the merged result against
`tfce_ols` on the same rows:

```rust
use commonstats::accum::Mergeable;
use neurostats::{
    Conn, Domain, NullPartial, PermOpts, PermProblem, PermWorkspace, Store, Tail, TfceParams,
    Weighting, finalize, nuisance_basis, run_range, tfce_ols,
};

let dom = Domain::from_volume([3, 1, 1], Conn::Face);
// Five source rows of three nodes; row 2 is left out of the model.
let src: [f32; 15] = [
    2.0, 0.3, 0.0, 2.5, -0.4, 0.5, 9.0, 9.0, 9.0, 1.8, 0.1, -0.5, 2.2, -0.2, 1.0,
];
let rows = [0usize, 1, 3, 4];
let n = rows.len();
let tested = [31.0, 45.0, 28.0, 52.0];
let confounds = [0.0, 1.0, 1.0, 0.0]; // row-major n × 1
let p = TfceParams { e: 0.5, h: 2.0, start: 0.0, step: 1.0, weighting: Weighting::Exact };
let opts = PermOpts::new(Some(p), Tail::TwoSided, 99, 500);

let basis = nuisance_basis(&confounds, n, true).unwrap(); // a regressor is tested
let store = Store::from_f32(&src, 5, dom.n_nodes(), &rows, &basis).unwrap();
let problem = PermProblem::ols(&dom, &store, Some(&tested), &opts).unwrap();
let draws = problem.draws(); // 0..500
let mut ws = PermWorkspace::new(&problem);

let half = draws.end / 2;
let a = run_range(&problem, draws.start..half, &mut ws).unwrap();
let b = run_range(&problem, half..draws.end, &mut ws).unwrap();
let mut merged = NullPartial::empty(dom.n_nodes(), true);
merged.merge(&a);
merged.merge(&b);
let split = finalize(&problem, &merged).unwrap();

// The same rows as an f64 slice, through the one-call function.
let y: Vec<f64> = rows
    .iter()
    .flat_map(|&r| src[r * 3..r * 3 + 3].iter().map(|&x| f64::from(x)))
    .collect();
let whole = tfce_ols(&dom, &y, n, Some(&tested), &confounds, &opts).unwrap();
assert_eq!(split, whole);
```

`tfce_ols(domain, y, n, tested, confounds, opts) -> Result<Inference,
NeuroError>` is `nuisance_basis` + `Store::from_f64` with every row +
`PermProblem::ols` + one `run_range` over `problem.draws()` + `finalize`.
`tfce_ols_threads(.., threads)` (feature `parallel`) is the same computation
with `run_threads(problem, draws, threads)` in place of `run_range`: a rayon
pool built per call and sized by `threads`; `threads == 0` uses every core
`std::thread::available_parallelism` reports (falling back to 1);
`threads == 1`, a single draw, or a pool-build failure all fall back to the
serial path.

### One node: the mean test

A mean test is the OLS engine on a domain of one node with no edges (`Domain::from_csr(vec![0, 0], vec![])`), whose data are each subject's mean over the brain, and no TFCE (`params = None`). Its null is the null of that node, and its draws are those of the same seed and rows on the full brain.

### GLS and ridge

`PermProblem::gls` is the other engine of the loop: two t maps that weight subjects by whole-brain similarity.

```rust
pub enum Kernel { Gls, Ridge }
impl<'a> PermProblem<'a> {
    pub fn gls(domain: &'a Domain, store: &'a Store, gram: &[f64], tested: &[f64],
               lam: f64, kernel: Kernel, opts: &PermOpts<'a>) -> Result<Self, NeuroError>;
}
impl Store { pub fn gram(&self) -> Vec<f64> }
```

- The store is built as for OLS, with the intercept in the nuisance basis. `Store::gram` is `commonstats::linalg::gram` of the store: `G = D D'`, `n × n` row-major with both triangles filled, one sum over the nodes in node order. A caller that runs several `λ` on one store builds `G` once and passes it to each call.
- `lam` is the fixed ridge value, finite and `> 0`. `G + λI` is factorised once by `commonstats::linalg::cholesky` (only the upper triangle of `G` is read); `M = (G + λI)⁻¹` enters only through `solve_lower` and `solve_lower_t`.
- With `e` the tested column residualised against the basis, draw `b` uses `z_b = (I − Q Q') e[π_b]`, with `π_b` from `commonstats::resample::draw_permutation`: the same shuffles as `PermProblem::ols` for the same seed and rows. Draw 0 is the identity.
- Per node, with `d_j` the store column: GLS `r_j = z' M d_j / (sqrt(z' M z) · sqrt(d_j' M d_j))`; ridge `r_j = z' M d_j / (‖z‖ · ‖M d_j‖)`; then `t_j = r_j · sqrt(df / (1 − r_j²))` with `df = n − q − 1`. A node the store zeroed gets `t = 0`; a node with `1 − r_j² ≤ 4ε · df` gets `t = ±∞` by the sign of `r_j`. A draw whose `z_b` falls into the span of the basis (`‖z_b‖ ≤ 1e-10 ‖e‖`) is a failed draw, as for OLS: its `t` map is NaN (a zeroed node stays 0).
- The loop, TFCE, voxel FWE, nulls and `extend` are shared with OLS. `Engine::Gls { lam, mean_last }` and `Engine::Ridge { lam, mean_last }` are recorded in `NullState`, and `extend` refuses another `lam` or kernel.
- `q_fdr_bh` takes the parametric p of `t` under Student t with `df`. For GLS and ridge that is a convention: the null of these `t` is not exactly Student t. The permutation p-values are the test.
- Errors: `InvalidParams` for `lam` not finite or `≤ 0`; `MismatchedLengths` for `gram.len() != n²`; `NonFiniteStat` for a non-finite `gram`; `DegenerateDesign` for `tested` in the span of the basis.

### BCA: shared patterns and the searchlight

Two engines of the loop for BCA (feature `std`; the dense setup runs on faer, single-threaded). Their draws are those of `PermProblem::ols` with a tested regressor, for the same seed and rows, so `min_p_value` combines them with the other tests.

```rust
impl<'a> PermProblem<'a> {
    pub fn bca_patterns(domain: &'a Domain, store: &'a Store, row_mean: &[f64], data_scale: f64,
                        tested: &[f64], lam: f64, opts: &PermOpts<'a>) -> Result<Self, NeuroError>;
    pub fn bca_searchlight(layout: &'a Layout, store: &'a Store, row_mean: &[f64], data_scale: f64,
                           tested: &[f64], n_comp: usize, opts: &PermOpts<'a>) -> Result<Self, NeuroError>;
    pub fn local_z(&self) -> &[f64];
}
pub fn signed_t_z(t: &[f64], df: f64) -> Result<Vec<f64>, NeuroError>;
```

**Shared patterns.** The store columns `d_v` with the row mean also projected out and renormalised: `d̃_v = (d_v − g g'd_v) / n_v`, `g` the raw data's row mean (`row_mean`, one value per used row) residualised against the basis at unit norm. `G = Σ_v d̃_v d̃_v' = U diag(e) U'` (faer `self_adjoint_eigen`, every component), weights `h_k = e_k / (e_k + λ)`. Per node `r_v` is the correlation of `z_b` and `d̃_v` in the inner product of `G (G + λI)⁻¹`, `t_v = r_v · sqrt(dof / (1 − r_v²))`, `dof = n − q − 2`. The per-draw statistic is `Σ_v r_v² / (1 − r_v²) = Σ_v t_v² / dof`, stored in `NullState::sum_t` (empty for the other engines); `max_t` keeps the maximum of `|t|`. Each draw takes `w_b = U diag(h) U' z_b` and one product with the store, each node scaled by `1 / (n_v · sqrt(Σ_k h_k P_kv²))`, `P = U'd̃`. `lam` is finite and `> 0`; `opts.params` must be `None`.

- A node whose column is zero or lies along `g` (`n_v ≤ 1e-10`) gets `t = 0`.
- Row means with no direction beyond the basis are left in and `dof = n − q − 1`: their residual against the basis is at most `1e-10 · max(‖row_mean‖, data_scale)`, with `data_scale` the largest raw column norm over the used rows. That covers rows each centred or z-scored, whose means are rounding noise.
- `TooFewSubjects` when `n < q + 3`.

**Searchlight.** The problem's domain is `Layout::centre_domain()`: one value per centre. The data are those of shared patterns, `x_v = (d_v − (g'd_v) g) / s_v` with `s_v = ‖d_v − (g'd_v) g‖`. Per centre, `U_k` is the top `n_comp` left singular vectors of the sphere's columns `X` (`n × m`), from the top eigenvectors of `X'X` (`u = X w / ‖X w‖`) when `n ≥ m` and of `XX'` when `n < m`, both by tridiagonalisation and `commonstats::linalg::tridiag_top_k`; a component whose eigenvalue is at most `1e-10` of the largest, or that a sphere of fewer than `n_comp` voxels does not have, is a zero row. Per draw, `ẑ_b` is the shuffled behaviour at unit norm with `g` projected out and renormalised, `R² = ‖U_k'ẑ_b‖²`, `F = (R² / k) / ((1 − R²) / df2)` with `k = n_comp` and `df2 = n − q − 1 − k` (`n − q − k` when the row mean is not projected out), and the centre's value is the one-sided normal z of the F upper tail p, `√2 · erfc_inv(2p)` (`FisherF::sf`, or `−√2 · erfc_inv(2 · cdf)` when `p > ½`; `p` that underflows gives `+∞`, `R² = 0` gives `−∞`). Each centre's `U_k` is read once per batch of draws and every dot product is one sum over the subjects, so a draw's bits do not depend on its batch. `opts.tail` must be `Tail::Positive`; with `opts.params` the run does TFCE over the centre graph, `None` scores the map by its maximum. `Inference::q_fdr` is empty (the map is not a t) and `df = df2`. The components of every centre are kept for the run: `centres × n_comp × n` f64.

`local_z()` is per voxel `signed_t_z` of `t = r · sqrt(df / (1 − r²))`, `r = ẑ_0'x_v`, `df = n − q − 2` (`n − q − 1` without the projection); 0 for a voxel with `s_v ≤ 1e-10`. `signed_t_z` gives `sign(t) · Φ⁻¹(1 − p)` with `p` the Student t upper tail of `|t|`, `0` for `t = 0`.

- `n_comp ≥ 1` and `df2 ≥ 1`: `InvalidParams` for `n_comp = 0` or another tail, `TooManyComponents` for a larger `n_comp`; `MismatchedLengths` when the store differs from the layout in node count; `DegenerateDesign` when `tested` lies in the span of the basis and `g`.

For both, a failed draw (the shuffled behaviour in the span of the basis) has a NaN map and counts as extreme, as for OLS, and `Engine::BcaPatterns { lam }` or `Engine::BcaSearchlight { n_comp, stride, radius_mm }` is recorded for `extend`, which refuses a null of another geometry. Checks: `tests/bca_oracle.rs` (`patterns_matches_numpy`, `searchlight_matches_numpy` on a set with every sphere larger than `n` and one with every sphere smaller, `bca_draw_is_the_observed_draw_of_the_shuffled_behaviour`, `bca_runs_split_and_extend_bitwise`, `equal_row_means_are_a_degenerate_design`, `degenerate_voxel_gives_zero_and_no_nan`, `edge_sphere_with_few_voxels_has_finite_z`, `searchlight_counts_failed_draws`); the F and t z against SciPy in `src/bca.rs::tests::f_z_matches_scipy` and `::signed_t_z_matches_scipy`.

### Extending a null

A result carries its `NullState` in `null`. A later call with
`opts.extend = Some(&state)` and a larger `n_perm` continues it:

```rust
let first = tfce_ols(&dom, &y, n, Some(&tested), &confounds, &opts).unwrap(); // 500 draws
let mut more = PermOpts::new(Some(p), Tail::TwoSided, 99, 2000);
more.extend = Some(&first.null);
let longer = tfce_ols(&dom, &y, n, Some(&tested), &confounds, &more).unwrap();
assert_eq!(longer.null.max_t.len(), 2000); // only draws 500..2000 were run
```

- `n_perm` is the new total. The call fails when the stored null already has
  that many draws or more.
- The run recomputes the observed statistic map and, with TFCE, the observed TFCE map. Both must equal the stored ones bit for bit, and the seed, the TFCE settings (every field, or none), the tail, `n`, `n_nodes`, `q` and the engine (the model, and for GLS and ridge `lam` and the kernel) must match.
- The call fails when the stored `failed` is `B` or more (draw 0 never fails), and `failed` of the result adds the new draws' failures to the stored count.
- With sign flips the call fails when `2^n ≤ n_perm`: a budget that large
  enumerates every pattern, an enumerated draw is not a seeded draw, and an
  enumerated null is already complete.
- Every failure is `NeuroError::InvalidParams`.
- The result equals one run with the larger budget, bit for bit
  (`tests/perm_oracle.rs::g14_extending_a_null_equals_one_run`).

The crate does no I/O. To keep a null between processes, write the fields of
`NullState` and build the struct again from them.

### Errors

`NeuroError::TooFewSubjects` when `n − q − 1 < 1` (so `n < 2` for the
one-sample test) or there is no subject; `NeuroError::DegenerateDesign` when
the tested column is in the span of the nuisance columns;
`NeuroError::NonFiniteStat` on a NaN or ±∞ in the brain data, `tested` or the
confounds; `NeuroError::MismatchedLengths` when `y`, `tested`, `confounds`,
the basis or the store do not fit `n` and the domain;
`NeuroError::InvalidParams` for `n_perm == 0`, `n_perm > u32::MAX`,
`batch == 0`, invalid TFCE settings, a row index past the source, or a null
that cannot be continued.

## RNG contract

Draws are addressable, not streamed: the row shuffle or sign pattern of draw
`b` comes only from `(seed, b)`. Exhaustive enumeration decodes the bit
pattern of `b` directly; Monte Carlo sign flips come from
`commonstats::resample::gen_sign_flips` and row shuffles from
`commonstats::resample::gen_resample_indices` (Philox4x32-10, each keyed to its own
stream), with no state carried between draws. This is why neither the thread
count nor the batch size can change the result: `run_range` rebuilds each
draw's design block from scratch, every dot product of the statistic is one
sum in subject order whatever the batch, and splitting the draws into any set
of ranges on any number of threads visits the same draws with the same
blocks. Merging a `NullPartial` appends the per-draw maxima in the order merged and adds counts, so partials merged in draw order keep the nulls in draw order, and the p functions sort a copy of a null before reading off p-values.
`tfce_ols_threads` is checked bit-identical to `tfce_ols` for thread counts
1, 2, 3 and 7 and several batch sizes on every permutation fixture
(`tests/perm_oracle.rs::g12_threaded_driver_matches_serial_bitwise`), and
hand-made splits merged through `NullPartial` are checked the same way
(`::g7_split_merge_is_deterministic`).

`B` counts the identity draw: draw 0 is always the design as observed, so
`p ≥ 1/B` and `p` is never exactly `0`.

## Oracles and fixtures

| fixture pattern | generator | oracle tool | tolerance |
|---|---|---|---|
| `tests/fixtures/tfce_*.json` (`expected_mne` field) | `scripts/gen_tfce_golden.py` | MNE-Python 1.12.1 `mne.stats.cluster_level._find_clusters`, `tail=1` | rel `1e-12` |
| `tests/fixtures/tfce_*.json` (`expected_smith_nichols` field) | `scripts/gen_tfce_golden.py` | NumPy transcription of this crate's own `SmithNichols` sum (not an independent tool) | rel `1e-12` |
| `tests/fixtures/tfce_palm.json` | `scripts/gen_palm_tfce.py` | FSL `fslmaths -tfce 2 0.5 6` (`fsl-avwutils` 2209.8, `fsl-newimage` 2601.0) for `Fsl`; PALM `palm_tfce` (git `9086eff`, GNU Octave 10.2.0) for `Palm` | rel `1e-6` (FSL writes float32) |
| `tests/fixtures/perm_exact_*.json` | `scripts/gen_perm_golden.py` | MNE-Python 1.12.1 `permutation_cluster_1samp_test(..., threshold=dict(...), tail=1)`, exact enumeration | rel `1e-12` for `null.max_tfce`/`stat_obs`/`null.tfce_obs`; `1/B` (plus `1e-15`) for `p_fwe` |
| `tests/fixtures/perm_mc_*.json` | `scripts/gen_perm_golden.py` | same MNE call, Monte Carlo | rel `1e-12` for `stat_obs`/`null.tfce_obs`; statistical for `p_fwe` (4σ band) and `null.max_tfce` (Kolmogorov distance `4/sqrt(B)`) |
| `tests/fixtures/bca_small.json` | `scripts/gen_bca_golden.py` | NumPy 2.5.4 `eigh` and `svd`, SciPy 1.18.1 `ndtri_exp` of `f.logsf` and `t.logsf`; centres and spheres from voxel coordinates; TFCE step neurostats's own `tfce` | shared patterns rel `1e-10`; centre z, TFCE and `local_z` rel `1e-9`; F and t z rel `1e-10` |

Every MNE fixture records `mne_version = 1.12.1`, `numpy_version = 2.3.5`,
`scipy_version = 1.16.3`; `tfce_palm.json` records its FSL, PALM and Octave
versions. The MNE permutation fixtures test the one-sample
case of `tfce_ols` (`tested = None`, no confounds, `Tail::Positive`).
`Weighting::Exact` and `p_unc` have no fixture generated from an external
tool: `Exact` is checked against `tfce_naive` (union-find vs re-clustering)
and as the `step → 0` limit of `SmithNichols`; `p_unc` is checked against a
naive per-draw loop (below).

The linear model's one frozen fixture, `tests/fixtures/ols_no_confounds.json`
(`scripts/gen_ols_golden.py`), is neurostats's own output, not an outside
oracle. `tests/ols_oracle.rs` checks the model in process:

- `Store` and `nuisance_basis` against least-squares residuals from the
  normal equations on the raw columns
  (`store_columns_are_unit_norm_ols_residuals`);
- the t of every draw against one normal-equations fit per node with that
  draw's design, for a tested regressor and for the intercept, with and
  without confounds, on data where the nuisance part moves from draw to draw:
  of the shuffled residual for a tested regressor, of the residual variance
  under sign flips (`o3_draw_statistics_match_per_draw_fits`, rel `1e-9`);
- the maps, the nulls and the p-maps (TFCE and voxel FWE) of `tfce_ols` against a loop that refits
  every node for every draw, three tails
  (`o4_inference_matches_a_naive_loop`);
- one node against CommonStats 0.4.1 `Ols::test` with `Method::Permutation`
  (the Smith method), every draw's t to rel `1e-12` and the same p, three
  tails (`ols_one_node_matches_commonstats_ols_permutation`);
- OLS as the `λ → ∞` limit of GLS, every draw to rel `1e-6`
  (`tests/gls_oracle.rs::ols_is_the_large_lambda_limit_of_gls`);
- without confounds, the observed maps and nulls against the saved run, rel
  `1e-12` (`ols_without_confounds_matches_the_saved_run`).

The Python package (`Volume.glm`) compares the same engine in process with nilearn 0.14.1
`permuted_ols(..., tfce=True)`: the t map and the TFCE map to rel `1e-10` under
`Weighting::Nilearn`, and `p_fwe` within a 4σ Monte Carlo band
(`tests/test_glm.py::test_matches_nilearn_permuted_ols` at the repo root).
`Weighting::Nilearn` has no frozen fixture either: the Python package checks
it in process against nilearn `calculate_tfce` on 1000 random maps and masks,
each under the three tails, to rel `1e-12` (`tests/test_tfce_parity.py` at the repo root), and `tfce` is
checked against `tfce_naive` here. The three tails are checked against
`tfce_naive` (`tests/tfce_oracle.rs::g13_tails_match_naive`).
`Domain`'s lattice neighbour rows are checked against a transcription of the
plain `dx, dy, dz` triple loop
(`src/domain.rs::lattice_rows_match_transcribed_dxdydz_scan`), and the CSR
round trip is checked over every masked-volume fixture in
`tests/fixtures/tfce_*.json`, dense and thinned, by sweeping both domains
(`tests/tfce_oracle.rs::lattice_matches_csr_on_fixtures`).

## Features, `no_std`, WASM

| feature | default | adds |
|---|---|---|
| `std` | yes | the `permute` module (permutation inference above); turns on CommonStats's `dist` and the standard library; adds faer (`~0.24.4`, single-threaded) for the dense setup of BCA |
| `parallel` | yes | `run_threads` and `tfce_ols_threads`; implies `std`; adds `rayon` |

CommonStats (`no_std`, `libm`) is in every build.

With `default-features = false`, only the `no_std` core compiles: `Domain`,
`tfce`/`tfce_into`/`tfce_tail_into`/`tfce_naive`, `tfce_bands*`, `TfceParams`,
`Weighting`, `Tail`, `TfceWorkspace`, `Store`, `nuisance_basis`, `Layout`. That is the
configuration the `wasm32-unknown-unknown` build uses, since rayon needs
threads that target does not have:

```
cargo build --no-default-features --target wasm32-unknown-unknown
```

Add `features = ["std"]` back for serial permutations without rayon. There is
no negative feature, because cargo features are additive and unify across the
dependency graph — one consumer asking for less would strip parallelism from
every other consumer in the build.

`RAYON_NUM_THREADS` and rayon's global pool have no effect here:
`run_threads` builds its own pool per call, sized by its `threads` argument,
so concurrent callers cannot disturb each other's thread counts.

`#![forbid(unsafe_code)]` crate-wide. The core and `permute` are `#![no_std]`
+ `alloc`; only `run_threads` and `tfce_ols_threads` link the standard
library, for threads.

## Benchmarks

All three use `std::time::Instant`. `tfce_bench`, `perm_bench` and `cell_bench split`
run the first pass and discard it, then report the min of the following passes;
`cell_bench run` prints every pass. No timing numbers are given here — run them
locally and pin/lock the machine first.

- `benches/tfce_bench.rs` — single-map `tfce` on the fixture
  `tests/fixtures/tfce_bench.json` (a masked-volume grid; the fixture also
  carries MNE's own wall time for the same map, `mne_seconds`). Run with
  `cargo bench --bench tfce_bench`.
- `benches/perm_bench.rs` — `run_range` over `B = 200` Monte Carlo draws of
  the one-sample test for `n = 30` synthetic subjects built from the same
  bench fixture's map plus fixed-LCG noise; reports ms/draw and the time of
  TFCE on the null maps of the same draws (as `cell_bench split` measures
  it); with `parallel`, also `tfce_ols_threads` at 1, 2, 4 and 6 threads
  against serial `tfce_ols` on a ~251k-node ellipsoid mask. Run with
  `cargo bench --bench perm_bench`.
- `benches/cell_bench.rs` — the OLS permutation loop on a data cell read
  from disk (a mask, an `f32` source with a row index, a tested regressor
  and confounds). `split` times the statistic maps and TFCE apart on one
  thread; `run` times the whole loop at a given thread count and batch size
  and reports the peak anonymous memory. The file's header describes the
  cell format and the arguments. With no arguments it prints its usage.

## CI gates

The Rust gates run in `neurostats-rs/`:

- `cargo fmt --all -- --check`
- `cargo build --all-features`
- `cargo test --all-features`
- `cargo clippy --all-targets --all-features -- -D warnings`
- `cargo test --no-default-features --features std`
- `cargo test --no-default-features`
- `cargo build --no-default-features --target wasm32-unknown-unknown`
- the `python` job: `cargo fmt --check` and `clippy` of the binding crate in `neurostats-py/`, then `maturin develop --release` and `pytest` at the repo root
