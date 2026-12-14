# neurostats — Python API guide

## Install and import

```bash
pip install neurostats
```

```python
import neurostats as ns
```

`neurostats` does not depend on nilearn or scipy — `pyproject.toml` lists only
`numpy>=1.24` as a runtime dependency. The `test` extra
(`pip install neurostats[test]`) pulls in what this package's own test suite needs.

The public names are `BrainData`, `Result`, `Domain`, `min_p_value`, `summary`, `tfce` and `grid_and_weights`. Mask the data once with `BrainData`, call one of its methods (`ols`, `one_sample`, `mean_test`, `gls`, `ridge`) to get a `Result`, and combine results with `min_p_value` or list them with `summary`.

To build from source, run in `python/`:

```bash
pip install maturin
maturin develop
```

## `Domain`

A `Domain` holds the adjacency graph that `tfce` and `BrainData` work over. Build one
once and reuse it across statistic maps and inferences.

- `Domain.from_mask(mask, conn=6)` — `mask` is a 3-D boolean array. Builds adjacency
  over the in-mask voxels. `conn` must be `6`, `18`, or `26`; any other value raises
  `ValueError`. Sets `shape` to the mask's shape and `mask` to a copy of it, which
  enables passing `stat` in 3-D form to `tfce` (see below).
- `Domain.from_volume(shape, conn=6)` — `shape` is a 3-tuple. Builds adjacency over
  every voxel of a full volume (no mask). Same `conn` rule. Sets `shape` and an
  all-`True` `mask`.
- `Domain.from_csr(indptr, indices)` — a caller-built CSR adjacency; symmetry is the
  caller's precondition. `shape` and `mask` are `None`, so only the 1-D node-vector
  form of `tfce` applies.
- `Domain.from_adjacency(adj, n=None)` — any object with `.tocoo()` (for example a
  scipy sparse matrix). Symmetrised, self-loops dropped, duplicate edges merged,
  explicitly stored zeros are not edges. `n` defaults to the matrix's own size (it
  must then be square). `shape` and `mask` are `None`.

Attributes: `n_nodes`, `n_edges` (both read from the Rust core), `shape` (the 3-D
shape, or `None`), `mask` (the boolean mask array, or `None`).

## Node order

For a mask-built `Domain`, node order is C-order over the mask — the same order numpy
gives you from `stat[mask]` (`ravel` order), and the column order of a nilearn
`NiftiMasker`. A 1-D `stat` and the columns of the data of `BrainData` must already be
in this order.

For 3-D input, `tfce` reads only the in-mask voxels and scatters its output back into
the full volume shape, with `0.0` outside the mask. `BrainData` methods return node vectors;
`Result.to_nilearn` puts them back into images.

## `tfce(stat, domain, *, params="exact", tail="two_sided")`

Threshold-free cluster enhancement of `stat` over `domain`.

- `stat` — 1-D of shape `(domain.n_nodes,)`, or 3-D of `domain.shape` if the domain
  was built with a shape. Any other shape raises `ValueError`. Values are cast to
  float64. Non-finite values inside the domain raise `ValueError`; for 3-D input,
  voxels outside the mask are never read, so NaN there is ignored.
- `params` — the TFCE settings: a preset name or a dict.
  - `"exact"` (the default) — the closed-form integral
    `∫ extent(h)**E * h**H dh` from `start = 0`, with `E = 0.5` and `H = 2.0`. No
    threshold grid.
  - `"nilearn"` — nilearn's `calculate_tfce` rule with `E = 0.5` and `H = 2.0`: 100
    equal steps from 0 up to and including the map's own maximum, weight `h_i**H` per
    threshold with no step factor, and a voxel belongs to a threshold when its value is
    `>= h_i`.
  - `"fsl"` — FSL `fslmaths -tfce` with `E = 0.5` and `H = 2.0`: a step of `max / 100`
    in float32, thresholds from 0 added up in float32 while below `max + step`, weight
    `h_i**H` with no step factor, and a voxel belongs to a threshold when its value is
    `> h_i`. FSL's zeroing of the image's outer frame is not reproduced.
  - `"palm"` — PALM `palm_tfce` with `E = 0.5` and `H = 2.0`: the thresholds and
    membership of `"nilearn"`, weight `h_i**H * max / 100`.
  - a dict with the key `weighting` and any of `e`, `h`, `start`, `step`. `e` and `h`
    default to `0.5` and `2.0`.

    | `weighting` | Band weight | `start` | `step` |
    |---|---|---|---|
    | `"exact"` | closed-form integral | optional, default 0 | not taken |
    | `"nilearn"` | `h_i**H` | not taken | not taken |
    | `"fsl"` | `h_i**H` | not taken | not taken |
    | `"palm"` | `h_i**H * max / 100` | not taken | not taken |
    | `"mne"` | `\|h_i - h_{i-1}\|**H`, with `\|h_0\|**H` for the first band (MNE-Python) | required | required |
    | `"smith_nichols"` | `h_i**H * step` (Smith & Nichols 2009) | required | required |

    The thresholds `h_i` of `"mne"` and `"smith_nichols"` are
    `arange(start, max, step)`, and a voxel belongs to a threshold when its value is
    `> h_i`. `start` must be `>= 0` and `step` `> 0`.
  - An unknown preset name, an unknown key, a key the weighting does not take, a
    missing required key, or a value out of range raises `ValueError` before `stat` is
    read.
- `tail` — one of `"positive"`, `"negative"`, `"two_sided"` (the default). Any other
  value raises `ValueError`.
  - `"positive"` enhances `stat` as given.
  - `"negative"` enhances `-stat`.
  - `"two_sided"` returns the positive enhancement minus the negative one, so the
    output is signed. Under the grid weightings both passes share one grid, built from
    `max(|stat|)`. FSL and PALM have no two-sided TFCE, so a two-sided `"fsl"` or
    `"palm"` map follows this rule, not either tool.

Returns a float64 array: 1-D `(domain.n_nodes,)` for 1-D input, or 3-D `domain.shape`
(zeros outside the mask) for 3-D input.

Enhance a single statistic image, keeping its 3-D shape with zeros outside the mask:

```python
import nibabel as nib, numpy as np, neurostats as ns
from nilearn.image import new_img_like

img, mask_img = nib.load("tstat1.nii.gz"), nib.load("mask.nii.gz")
mask = np.asarray(mask_img.dataobj) > 0
dom = ns.Domain.from_mask(mask, conn=6)
t = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float64))
enh = ns.tfce(t, dom, params="exact", tail="two_sided")
nib.save(new_img_like(img, enh), "tstat1_tfce.nii.gz")
```

## `grid_and_weights(stat_max, params)`

Returns the `(thresholds, weights)` pair of a grid weighting: `arange(start, stat_max,
step)` and the matching band weights (`smith_nichols` = `h_i**H * step`, `mne` =
`|h_i - h_{i-1}|**H` with `|h_0|**H` first).

`params` has no default. It is the dict form described under `tfce`, with `weighting`
one of `"smith_nichols"` or `"mne"`, and with `start` and `step`. Anything
else raises `ValueError`.

Call it when you want to inspect or reuse the threshold grid and per-band weights of a
weighting — for example, to plot the weighting curve.

## `BrainData(data, space=None, *, conn=None)`

Brain data and their space, masked once, with the methods that test a behaviour against them. Each method returns a new `Result` (`bca` a `BcaResult`). Mask once and call as many methods as needed.

```python
bd = ns.BrainData(subject_files, masker)
```

### `data`, `space` and `conn`

| `space` | `data` | What happens |
|---|---|---|
| `Domain` | array `(n, V)` | both are used as they are; `origin` is `None` |
| fitted masker | images | `masker.transform(images)`; the `Domain` is built from `masker.mask_img_` |
| fitted masker | array `(n, V)` | the array as it is; the `Domain` is built from `masker.mask_img_` |
| mask image | images | masked with a nilearn `NiftiMasker` built on that mask; the only case that imports nilearn |
| mask image | array `(n, V)` | the array as it is; the `Domain` is built from the mask |

- **Recognition.** A masker is an object with `transform` and `inverse_transform`; it is fitted when it also has `mask_img_`. An image is an object with `affine` and `dataobj` (a nibabel image). nilearn is not imported to recognise them.
- **Images** as `data` are one image, one file name, or a list of them: whatever the masker's `transform` turns into `(n, V)`, such as a list of 3-D images, one 4-D image, or a list of file names. One 3-D image alone is masked to a single vector and is refused; pass a list of one.
- **Arrays** are `(n, V)`, with `V` the number of in-mask voxels. A C-contiguous float32 or float64 array is kept without a copy, a NumPy memory map included (`np.load(..., mmap_mode="r")`); anything else is converted to float64. The engine computes in float64 on its own copy of the rows it uses, which takes `n * V * 8` bytes.
- **The mask.** A voxel is in the mask when its value is non-zero and finite, which is the rule of nilearn's `NiftiMasker`. The mask must be 3-D. Node order is C-order over the mask, the column order of `NiftiMasker.transform`.
- **`conn`** is `6`, `18` or `26`, the connectivity of the `Domain` built from a masker or a mask image; `None` (the default) is 6. With a `Domain` it must be left as `None`.

Errors (`ValueError`): images with no `space`, or with a `Domain`; a masker that is not fitted; a masker whose `mask_img_` is not an image (a surface masker); a `space` of any other kind, such as an array or a file name; a mask that is not 3-D; data that are not `(n, V)`; `conn` given with a `Domain`. Masking images through a mask image raises `ImportError` when nilearn is not installed.

### Attributes

| Attribute | Content |
|---|---|
| `y` | the `(n, V)` array as given; column `j` is node `j` of `domain`; no NaN handling |
| `domain` | the `Domain` |
| `origin` | the masker or mask image given as `space`; `None` when `space` was a `Domain` |
| `n`, `n_nodes` | the number of rows and of nodes |
| `mean` | `(n,)` float64: each row's mean over all `V` nodes, computed in float64 when first read and kept |

`mean` and the other values derived from `y` are computed once and kept. Changing `y` in place after construction makes them wrong; this is not checked.

`masker.transform` returns the whole `(n, V)` array in memory, and the engine's float64 copy comes on top of it. A float32 or float64 memory map of an array masked earlier avoids the first of the two. nilearn builds the full 4-D image of a `transform` call before masking it, so a list or tuple of more than 20 images is masked 20 at a time and the rows are stacked: the peak is that of 20 full images, not of all of them. A masker with any of `standardize`, `detrend`, `low_pass`, `high_pass`, `high_variance_confounds`, `clean_args` or `runs` set cleans signals across the images, so it gets one `transform` call over all of them; so does any masker without `get_params`.

### Arguments every method shares

- `y` is the behaviour: 1-D, one value per row of the data; `ols` also takes a 2-D `(n, k)`. `one_sample` has no `y`.
- `confounds` is `(n, c)`, `(n,)` for one column, or `None`. No constant column is needed. A column that is a combination of the columns before it is dropped, and so is a constant column when a regressor is tested.
- A row whose `y` value or any confound value is NaN is left out, with a `UserWarning` that states how many. `Result.rows` holds the rows used, and those rows of the data are read without a copy. An infinite value in `y` or `confounds` raises `ValueError`.
- `tail` is `"positive"`, `"negative"` or `"two_sided"` (the default).

  | `tail` | Tested quantity of `t` | Tested quantity of TFCE | Null value of a draw |
  |---|---|---|---|
  | `"positive"` | `t` | TFCE of the map | the maximum |
  | `"negative"` | `-t` | TFCE of the negated map | the maximum |
  | `"two_sided"` | `abs(t)` | `abs` of (TFCE of the map minus TFCE of the negated map) | the maximum |

- `seed` is an integer in `[0, 2**64)`, 2809 by default. No random seed is drawn. Two calls with the same seed, `n_perm` and rows draw the same shuffles, which is what `min_p_value` needs.
- `n_perm` is the number of draws, the unpermuted data included, default `5000`, at most `2**32 - 1`.
- `n_jobs`: `1` (the default) uses one thread, `-1` uses every core, a positive integer `k` uses exactly `k` threads, and `0` or any other negative value raises `ValueError`. A result has the same bits for every `n_jobs`.
- `extend` is an earlier `Result` to continue (see "Extending a null").
- `tfce` (all methods but `mean_test`) is `True` by default. `False` skips the TFCE stage: `tfce`, `null_max_tfce`, `exceed_tfce`, `p_fwe_tfce` and `p_tfce` of the result are then `None`, and `params` is not read.
- `params` (same methods) is the TFCE settings, a preset name or a dict, as described under `tfce` above.

Every problem with the inputs raises `ValueError`. `seed`, `n_perm`, `n_jobs`, `tfce`, `params` and `tail` are checked before the behaviour is read. The design errors are: `y` constant or a combination of the confounds (degenerate design); too few rows, since `n_used - rank` must be at least 1 on the rows kept; `y` or `confounds` without one row per row of the data; an infinite value.

### Draws

- With `y`, the behaviour residual (the part of `y` outside the span of the intercept and the confounds) is shuffled and projected off the confounds again; the brain data stay fixed. This is the Smith method (Winkler et al. 2014, NeuroImage 92:381). `ols`, `mean_test`, `gls` and `ridge` all use this scheme, and `one_sample` flips signs. No setting changes it.
- Draw 0 is the data as observed. Draw `b >= 1` is permutation `b` of `gen_resample_indices` of the Rust crate commonstats over the rows used. Every method that shuffles rows uses these draws, so for the same seed, `n_perm` and rows the shuffles are the same.
- `one_sample` flips signs (`gen_sign_flips`). When `2**n_used <= n_perm`, every one of the `2**n_used` sign patterns is used once, and `Result.n_perm` is `2**n_used`.
- A failed draw is one whose shuffled `y` lies in the span of the intercept and the confounds: its t is undefined. Its entries of `null_max_t` and `null_max_tfce` are NaN, it counts as extreme in every p, and the number of failed draws is reported in `Result.failed`.

### `bd.ols(y, confounds=None, *, tfce=True, params="exact", tail="two_sided", seed=2809, n_perm=5000, n_jobs=1, extend=None)`

Model `brain ~ y + confounds + intercept`, the same design at every node. The statistic is the t of `y`:

```
t = b * sqrt((n - q - 1) / (1 - b**2))
```

The node's data are first residualised against the nuisance columns `Q` (the confounds kept, plus the intercept) and scaled to unit length. `e` is the part of `y` outside the span of `Q`; draw `b` uses `z_b = (I - Q Q') e[perm_b]` (the Smith method, Winkler et al. 2014, NeuroImage 92:381). `b` is the dot product of the node's data and `z_b / norm(z_b)`, and `q` is the number of nuisance columns. For the unpermuted data this is the ordinary least-squares t. A node with no residual variance is a perfect fit and gets `t = ±inf` by the sign of `b`. A draw with `z_b` in the span of `Q` is a failed draw: its map is NaN (see Draws).

`df = n_used - q - 1 = n_used - rank([1, confounds, y])`: `n_used - 2` without confounds.

Outputs: the `t` map; voxel FWE `p_fwe` from the max-t null; voxel FDR `q_fdr`; and with `tfce=True` the TFCE map, `p_fwe_tfce` from the max-TFCE null and `p_tfce`.

**GM-adjusted OLS** is `bd.ols(y, confounds=np.c_[Z, bd.mean])`: each row's mean over the mask as one more confound. There is no separate method. Without `Z`, use `confounds=bd.mean`.

**More than one tested regressor.** `y` of shape `(n, k)` gives a list of `k` `Result`s, in column order; `(n, 1)` gives a list of one, and `k = 0` raises `ValueError`. Column `j` is the model `brain ~ y[:, j] + confounds + intercept`: the other columns are not confounds of it. A row with a NaN in any column of `y` or in the confounds is left out of every column, so every result has the same `rows`. Result `j` equals `bd.ols(y[:, j], confounds, ...)` bit for bit, and every column gets the same shuffle per draw. FWE is per regressor, as in nilearn: the null of column `j` is the per-draw maximum over the nodes of its own map, with no correction across regressors. `ns.min_p_value(rs)` gives one whole-brain p across the `k` regressors. Every column is checked before any draw runs, and an error names the column. `extend` is a list of `k` `Result`s in column order.

```python
rs = bd.ols(Y, confounds=Z)
rs[1].to_nilearn()
ns.min_p_value(rs)
pl.DataFrame(ns.summary(rs)).with_columns(pl.Series("regressor", names))
```

For nilearn's `design_matrix` and `second_level_contrast`, see "Design matrix and contrast" in [`nilearn_io.md`](nilearn_io.md).

Checked against nilearn 0.14.1 `permuted_ols(..., tfce=True)`: under `params="nilearn"` the t map and the TFCE map agree to a relative 1e-10, and `p_fwe_tfce` and `p_fwe` (nilearn's `logp_max_tfce` and `logp_max_t`) agree within the 4-sigma Monte Carlo band of two runs (`tests/test_ols.py::test_matches_nilearn_permuted_ols`). nilearn's `n_perm` does not count the unpermuted data, so `n_perm=B` here is `n_perm=B - 1` there. `q_fdr` is checked against scipy (`tests/test_ols.py::test_q_fdr_matches_scipy`).

### `bd.one_sample(confounds=None, *, tfce=True, params="exact", tail="two_sided", seed=2809, n_perm=5000, n_jobs=1, extend=None)`

Model `brain ~ intercept + confounds`. The statistic is the t of the intercept, which without confounds is the one-sample t, `mean / sqrt(var / n)` with `ddof = 1`. The t is `b * sqrt((n - q - 1) / (1 - b**2 - a2))`: `b` is the dot product of the node's residualised unit-length data and the residualised, sign-flipped intercept column, `a2` is the part of the node's variance the sign-flipped nuisance columns take in that draw, and `q` is the number of confounds kept. `df = n_used - q - 1 = n_used - rank([1, confounds])`: `n_used - 1` without confounds. A constant confound makes the tested intercept degenerate and raises `ValueError`. The outputs are those of `ols`.

The draws are sign flips (above). An enumerated null is complete: `extend` cannot continue it, and cannot continue a random null into an enumeration.

Checked against nilearn 0.14.1 `permuted_ols` with a column of ones as the tested variable, and against MNE-Python 1.12.1 for the enumeration.

### `bd.mean_test(y, confounds=None, *, tail="two_sided", seed=2809, n_perm=5000, n_jobs=1, extend=None)`

Permutation test of each row's mean over the brain against the behaviour: one whole-brain p, no map.

Model `bd.mean ~ y + confounds + intercept`; the statistic is the t of `y`. It is the engine of `ols` on one node whose data are `bd.mean` over the rows used, with no TFCE. So `t`, `p_fwe` and `q_fdr` have one value, `p` is `p_fwe[0]`, and `null_max_t` holds the tested t quantity of each draw. `df = n_used - rank([1, confounds, y])`. Without confounds the test is that of `abs(r)`, the correlation of `y` with the row mean.

The draws are those of `ols` for the same seed, `n_perm` and rows, so `ns.min_p_value([bd.ols(y), bd.mean_test(y)])` combines them exactly. `Result.to_nilearn` refuses a mean test: there is no map.

### `bd.gls(y, confounds=None, *, lam=None, tfce=True, params="exact", tail="two_sided", seed=2809, n_perm=5000, n_jobs=1, extend=None)` and `bd.ridge(...)`

Two t maps that weight subjects by how similar their whole brains are. `bd.ridge` has the same signature.

- `lam`: a positive finite float, or `None` for `V / n_used`. `settings["lam"]` holds the float used. REML is not part of this release.
- Preparation, once per call: `Q`, the orthonormal basis of the intercept and the confounds kept; `D`, the data with each node's column residualised against `Q` and scaled to unit length; `G = D D'`, the `n_used x n_used` subject Gram matrix; and the Cholesky factor of `G + lam * I`, with `M = inv(G + lam * I)`.
- Draws: the scheme of `ols`, with the same shuffles for the same seed, `n_perm` and rows. With `e` the part of `y` outside the span of `Q`, draw `b` uses `z_b = (I - Q Q') e[perm_b]`.
- Statistic, with `d_j` the node's column of `D`:
  - GLS: `r_j = z' M d_j / (sqrt(z' M z) * sqrt(d_j' M d_j))`, the correlation of `z` and `d_j` in the inner product of `M`.
  - ridge: `r_j = z' M d_j / (norm(z) * norm(M d_j))`, the correlation of `z` with `M d_j`.
  - both: `t_j = r_j * sqrt(df / (1 - r_j**2))`, with `df = n_used - q - 1` (`n_used - 2` without confounds).
- A node the store zeroes gets `t = 0`; a node with no residual variance is a perfect fit and gets `t = ±inf`. A draw in which the shuffled behaviour lands in the span of the confounds (a binary `y` with a binary confound, for example) is a failed draw: its `t` map is NaN (a node the store zeroes stays 0). `y` itself in that span raises `ValueError` (degenerate design).
- Without confounds, the GLS `sqrt(n_used - 1) * r_j` is the Wald Z of OSCA `--moa` (Couvy-Duchesne et al. 2022, J Med Imaging 9:052404; Zhang et al. 2019, Genome Biol 20:107) with `cov(y) = kappa * (G + lam * I)`, `kappa` the REML scale at `lam`.
- TFCE, voxel FWE and the null are those of `ols`.
- **`q_fdr` is a convention here.** It uses the parametric p of `t` under Student t with `df`, but the null of the GLS and ridge `t` is not exactly Student t. The permutation p-values are the test.
- `G` depends on the rows used and on the confounds. `BrainData` keeps it per rows and confounds, so a second `gls` or `ridge` call with the same rows and confounds does not build it again. `lam` is not part of that key.
- `extend` refuses another `lam` and another method (`gls` against `ridge`).

### `bd.bca(y, confounds=None, *, radius_mm=6.0, stride=2, n_comp=5, lam=None, params="exact", seed=2809, n_perm=5000, n_jobs=1, extend=None)`

BCA (brain component analysis) tests a behaviour against the brain in three parts on the same draws, and says which part carries the effect. It returns a `BcaResult` (below).

- `radius_mm`: the searchlight sphere radius, 6 mm, in world mm through the affine.
- `stride`: sphere centres every `stride` voxels per axis, 2; 1 puts a centre on every voxel.
- `n_comp`: components per sphere, default 5; at least 1, at most `n_used - q - 2`.
- `lam`: the shared-patterns `lam`, a positive finite float, or `None` for `V / n_used`.
- `params`: the TFCE of the local test, as for `ols`; `"exact"` (start 0) by default.
- `seed`, `n_perm`, `n_jobs`, NaN rows: as for every method. `extend` is an earlier `BcaResult` with the same settings.

The three tests, each a `Result` in `BcaResult.tests`:

1. **Whole-brain shift** (`"shift"`): `bd.mean_test(y, confounds, ...)`, two-sided.
2. **Shared patterns** (`"patterns"`, method `"bca_patterns"`): `D` is the data with each voxel residualised against the intercept and the confounds, each row's mean also projected out, and each column scaled to unit length; `G = D D' = U diag(e) U'`, with weights `h_k = e_k / (e_k + lam)` on every component. The map is `r_v`, the correlation of the shuffled behaviour and voxel `v` in the inner product of `G (G + lam I)^-1`, as `t = r * sqrt(df / (1 - r**2))` with `df = n_used - q - 2`. Per-draw statistic: `sum_v t_v**2 / df` (`Result.null_sum`). When the row means carry nothing beyond the intercept and confounds (rows each centred or z-scored), they are not projected out and `df = n_used - q - 1`.
3. **Local** (`"local"`, method `"bca_local"`): a searchlight on the same demeaned data `D`. The sphere centres are the mask voxels whose grid indices are all multiples of `stride`. A centre's sphere is the mask voxels within `radius_mm` of it (123 voxels at 6 mm and 2 mm voxels, fewer at the mask edge). Per centre, `U_k` is the top `n_comp` principal components of the sphere's columns of `D`; a component whose eigenvalue is at most `1e-10` of the largest, or that a small sphere does not have, is left out. The behaviour, residualised and demeaned the same way, gives `R^2 = ||U_k' y||^2` and `F = (R^2 / k) / ((1 - R^2) / df2)` with `k = n_comp` and `df2 = n_used - q - 1 - k`. The centre's value is the one-sided normal z of the F upper tail p. TFCE of that map over the centre grid (6 neighbours), positive tail. Per-draw statistic: the max TFCE. Its maps hold one value per centre.

Memory: the components of every centre are kept for the run, `n_centres * n_comp * n_used` float64: about 1 GB for 26,395 centres (2 mm brain, `stride=2`), 5 components and 926 subjects, about 8 GB with `stride=1`. The sphere members are kept too, one `uint32` per voxel of each sphere: a `radius_mm` that reaches across the brain (for example an affine in metres) makes every sphere the whole mask and runs out of memory.

`BrainData` must come from a fitted masker or a mask image, since the spheres need the affine; one built from a bare `Domain` raises `ValueError`.

Draws: those of `ols` for the same seed, `n_perm` and rows, shared by the three tests, so `BcaResult.p` is `min_p_value` of the three and each test combines with other methods' results. A draw whose shuffled behaviour lies in the span of the confounds fails in all three tests at once. `n_jobs` changes the speed only: a result has the same bits for every `n_jobs`.

Every check runs before any draw. The numbers of the two map tests are checked in the Rust crate against NumPy and SciPy (`tests/bca_oracle.rs`); the combination, voxel maps, extent map, `extend`, saving and the print in `tests/test_bca.py`.

## `Result`

One class for every method (`bd.bca` returns a `BcaResult` of three). Maps are 1-D float64 arrays, one value per node of the `Domain` (one value for `mean_test`). A field a method does not produce is `None`. A result is immutable: a call with `extend=` returns a new one.

Stored (what `save` writes):

| Field | Content |
|---|---|
| `method` | `"ols"`, `"one_sample"`, `"mean_test"`, `"gls"`, `"ridge"`, or one of the maps of `bd.bca`: `"bca_patterns"` (shared patterns) and `"bca_local"` (the local test, whose maps hold one value per sphere centre, not per voxel) |
| `settings` | every argument that changes numbers: `tail`, `tfce` (bool), `params` (the resolved TFCE settings, `None` without TFCE), `c` (the number of confound columns given, 0 for none), and for `gls` and `ridge` `lam` |
| `rows` | `(n_used,)` int64: the rows of the behaviour used, all of them when no row had a NaN |
| `seed` | the seed of the draws |
| `n_perm` | `B`, the number of draws in the null, the unpermuted data included; `2**n_used` when every sign pattern was enumerated |
| `df` | degrees of freedom of the parametric p of `t` |
| `q` | the number of nuisance columns the model kept; `extend` needs it |
| `failed` | the number of failed draws, those whose shuffled `y` lies in the span of the confounds and the intercept; their entries of `null_max_t` and `null_max_tfce` are NaN and each counts as extreme in every p |
| `t` | the observed t map, signed under every tail |
| `tfce` | its TFCE under `tail`: of the map (`"positive"`), of the negated map (`"negative"`), or the first minus the second, signed (`"two_sided"`); `None` without TFCE |
| `null_max_t` | `(B,)`: per draw the maximum over nodes of the tested t quantity, **in draw order**; entry 0 is the observed data |
| `null_max_tfce` | `(B,)` or `None`: per draw the maximum over nodes of the tested TFCE quantity, in draw order |
| `exceed_tfce` | `(V,)` uint32 or `None`: per node the number of draws whose TFCE at that node is at least the observed one |
| `null_sum` | `(B,)` for `"bca_patterns"`, `None` for every other method: per draw the sum over nodes of `t**2 / df`, in draw order, NaN for a failed draw; that test's per-draw statistic |
| `origin` | the masker or mask image the data came through, `None` for a `Domain` and for a loaded result; not saved |

Computed when first read:

| Property | Content |
|---|---|
| `p_fwe` | voxel FWE p: `#{b : null_max_t[b] >= T_j} / B`, with `T_j` the tested t quantity of node `j`; nilearn's `logp_max_t` is `-log10` of it |
| `p_fwe_tfce` | TFCE FWE p: the same count over `null_max_tfce`; `None` without TFCE |
| `p_tfce` | `exceed_tfce / B`: the TFCE p of each node against its own null, with no correction for the number of nodes; `None` without TFCE |
| `q_fdr` | Benjamini–Hochberg q (Benjamini & Hochberg 1995, JRSS B 57:289) over every node, from the parametric p of `t` under Student t with `df`: `2 * sf(abs(t))` (`"two_sided"`), `sf(t)` (`"positive"`), `sf(-t)` (`"negative"`); a node with `t == 0` has p = 1, and `t = ±inf` (a perfect-fit node) gives p exactly 0 or 1. Checked against scipy `false_discovery_control(..., method="bh")`. `None` for `"bca_local"`, whose map is a normal z |
| `q_fdr_tfce` | Benjamini–Hochberg q over every node of `p_tfce`; `None` without TFCE. Checked against scipy `false_discovery_control(..., method="bh")` |
| `p` | the whole-brain p, the permutation p of the result's per-draw statistic `s`: `#{b : s[b] >= s[0]} / B`. `s` is `null_sum` for `"bca_patterns"`, else `null_max_tfce` when TFCE ran, else `null_max_t`. This equals the single `p_fwe` of `mean_test`, `min(p_fwe_tfce)` with TFCE and `min(p_fwe)` without |
| `z` | how far the observed `s[0]` lies past the shuffled draws: `(s[0] - mean(s[1:])) / std(s[1:])`, the sd with divisor `B - 1` (numpy's `std`). NaN when `n_perm == 1` or when a draw failed |

Every permutation p counts the unpermuted data, so none is below `1/B`. nilearn's `(1 + #{null >= observed}) / (n_perm + 1)` is the same rule with `B = n_perm + 1`.

Size: with TFCE, `t`, `tfce` and `exceed_tfce` take 20 bytes per voxel.

### Printing a result

`print(r)` shows the run, `p` and `z`, and node counts:

```
ols · n = 20 · seed 2809 · 50 permutations · two-sided
p = 0.02   z = 9.5
                nodes (of 60)
  map       FWE .05    FWE .2
  TFCE            5         8
  max t           1         3
```

The first line names the method, the rows used, the seed, the draws (`sign flips` for `one_sample`) and the tail. `p` has 2 significant digits, `< 0.001` below 0.001; `z` has one decimal. The TFCE row counts nodes at `p_fwe_tfce <= 0.05` and `p_fwe_tfce <= 0.2`; the max t row the same over `p_fwe`. Without TFCE the TFCE row is left out, a `mean_test` result prints the first two lines only, and a map the result does not have prints `–`.

### `Result.to_nilearn(target=None)`

Returns the maps as a dict of images, with the keys of nilearn 0.14.1 `non_parametric_inference`:

| Key | Map |
|---|---|
| `"t"` | `t` |
| `"logp_max_t"` | `-log10(p_fwe)` |
| `"logq_fdr"` | `-log10(q_fdr)` |
| `"tfce"` | `tfce` (only when TFCE ran) |
| `"logp_max_tfce"` | `-log10(p_fwe_tfce)` (only when TFCE ran) |

- Every image is 0 outside the mask, so a p-map reads 0 there as `p = 1`. No permutation p is 0, so `logp_max_t` and `logp_max_tfce` are finite. `logq_fdr` is infinite where the parametric p underflows to 0.
- `target` is a fitted masker or a mask image. Left as `None`, the maps go back through `origin`. It is required when `origin` is `None` and replaces the origin when given.
- Through a masker, each image is `masker.inverse_transform(map)`. Through a mask image, each image has the class of the mask image and is built on the mask's affine and a copy of its header, with the data type set to float64.

Errors (`ValueError`): a `mean_test` result (it has no map); a `bca_local` result (its maps are over sphere centres; `BcaResult.to_nilearn` gives the voxel maps); no origin and no `target`; a `target` that is not a fitted masker or a mask image; a mask whose number of voxels is not the number of nodes of the result.

### `Result.save(path)` and `Result.load(path)`

`save` writes an `.npz` file, file format 3, with the name used as given. It holds `t`, `rows`, `null_max_t` and whichever of `tfce`, `null_max_tfce`, `exceed_tfce` and `null_sum` exist, plus a JSON `meta` with `format`, `method`, `settings`, `seed`, `n_perm`, `df`, `q` and `failed`. `origin` is not written.

`Result.load(path)` is a class method. The loaded result has `origin = None`, every property equals the original's, and it can be passed as `extend=`. A file that is not a saved result raises `ValueError`, and so does a file of another format than 3, naming the format found. Files saved by earlier versions are not read.

## `BcaResult`

What `bd.bca` returns. Immutable, like `Result`.

Stored:

| Field | Content |
|---|---|
| `tests` | `{"shift", "patterns", "local"}` to `Result`, each with its own `p` and `z` |
| `settings` | `params` (the resolved TFCE settings of the local test), `c`, `radius_mm`, `stride`, `n_comp` and `lam` as used |
| `rows`, `seed`, `n_perm` | as on `Result`, shared by the three tests |
| `n_rows` | the number of rows of the data, used and left out |
| `centres` | `(n_centres,)` int64: the voxel index of each centre; entry `k` is node `k` of the local test's maps |
| `voxel_centre` | `(V,)` int64: the centre of each voxel's block, the voxels at grid indices `centre ... centre + stride - 1` per axis; `-1` for a voxel whose block centre is outside the mask |
| `local_z` | `(V,)`: each voxel's correlation `r` of the behaviour with its demeaned column, as `t = r * sqrt(df / (1 - r**2))`, `df = n_used - c - 3` (`n_used - c - 2` when the rows are each centred or z-scored, so their means are not projected out), then the one-sided normal z of the Student t tail of `abs(t)` with the sign of `r`; 0 for a constant voxel |
| `extent` | `(V,)` uint8: 2 where `local_p_fwe <= 0.05`; 1 on voxels joined to a 2 along face neighbours through voxels with `local_p_fwe <= 0.2`; 0 elsewhere. Every marked region holds a 2 |
| `origin` | the masker or mask image of the data, `None` for a loaded result; not saved |

Computed when first read:

| Property | Content |
|---|---|
| `shared_z` | `(V,)`: the shared-patterns `t` as the same signed normal z, with that test's `df` |
| `local_p_fwe` | `(V,)`: the TFCE p_FWE of each voxel's block centre (against the per-draw max TFCE); 1 for a voxel in no block |
| `p` | BCA's one p: `min_p_value` over the three tests |
| `q` | `{name: q}`: Benjamini–Hochberg over the three tests' own `p` |
| `found` | the names with `q <= 0.05`, in the order shift, patterns, local |

`r.table()` gives one dict per test: `test`, `p`, `q`, `z`, `fwe_voxels` (voxels with `extent == 2`) and `extent_voxels` (voxels with `extent > 0`), both `None` but for the local test, and `found`.

`print(r)`:

```
BCA  brain ~ y + 3 confounds + intercept
n = 926 (0 left out) · seed 2809 · 5000 permutations
searchlight 6 mm · centres every 2 voxels (26,395) · 5 components

p = 0.001
                                                 voxels (of 211,416)
  test                     p        q        z    FWE .05     extent
  whole-brain shift     0.92     0.92     −1.2          –          –
* shared patterns      0.002    0.003      4.6          –          –
* local              < 0.001  < 0.001     17.3      5,486      9,674

* q ≤ 0.05 (Benjamini–Hochberg over the three tests)
  voxels: local searchlight TFCE; FWE .05 = extent 2, extent = FWE .2 clusters that reach FWE .05
found by: shared patterns, local
```

The numbers above are an example of the layout, not a real run. With `stride=1` the third line reads `centres at every voxel`. With no test passing, no row has `*`, the `*` footnote is left out and the last line is `found by: none`.

`r.to_nilearn(target=None)` returns the voxel maps as images: `local_z`, `shared_z`, `local_logp_max_tfce` (`-log10(local_p_fwe)`) and `local_extent`. `target` and the errors are those of `Result.to_nilearn`.

`r.plot(type="significant", outline=True, target=None)` returns a plotly figure of glass-brain projections. It needs plotly: `pip install neurostats[plot]`; without it, `ImportError`.

- Rows: **shared**, then **local**. The shared row colours every mask voxel with `shared_z` when `"patterns"` is in `found`, or with the shift test's `z` when only `"shift"` is. The local row colours the voxels with `extent > 0` with `local_z`.
- `type`: `"significant"` draws the rows of the parts in `found` (none found gives one row titled "no part significant"); `"both"` draws both rows; `"shared"` or `"local"` that row. A requested row whose part is not in `found` holds the brain outline only. Each row's title gives its p.
- Each row has three panels: sagittal, coronal and axial projections. Along each ray the panel shows the value of largest `|z|`, with its sign. The grid is first reordered and flipped to RAS from the affine, so the left hemisphere is on the left.
- Colour: red for positive, blue for negative, from −5 to 5 z, white at 0, one colour bar. Grey: the brain outline. Black, with `outline=True`: the outline of `extent == 2` (local TFCE p_FWE ≤ .05), on every panel.
- `target`: as for `to_nilearn`; a loaded result needs it. Any other `type` raises `ValueError`.

`r.save(path)` writes one `.npz` file, file format 3: each test's arrays as `"{name}.{field}"` (`name` in shift, patterns, local), then `centres`, `voxel_centre`, `local_z` and `extent`, and a JSON `meta` with `format`, `kind` (`"bca"`), `settings`, `seed`, `n_perm`, `n_rows` and each test's meta. `BcaResult.load(path)` reads it back with `origin = None`; the loaded result can be passed as `extend=`. `Result.load` refuses such a file.

`extend=` continues all three tests, as for a `Result` (see "Extending a null"); a mismatch names the test, and another `radius_mm`, `stride` or `n_comp` is refused.

## `min_p_value(results)`

One p for several results of the same subjects and draws: the permutation p of the smallest of their per-draw p-values.

Per result `k` the per-draw statistic `s_k` is the one its `p` uses: `null_sum` for `"bca_patterns"`, else `null_max_tfce` when TFCE ran, else `null_max_t`; and `p_k(b) = #{b' : s_k(b') >= s_k(b)} / B`. The combined statistic of draw `b` is `m(b) = min_k p_k(b)`, and the returned p is `#{b : m(b) <= m(0)} / B`, with draw 0 the observed data. Every result saw the same draws, so this p accounts for having picked the smallest one. For one result it is that result's `p`.

`ValueError` for an empty list; unless every result has the same `seed`, `n_perm` and `rows` (the message names the field); and when the results mix sign flips (`one_sample`) with row permutations (every other method), which are not the same shuffles.

## `summary(results)`

One dict per result, as a list: `method`, `settings`, `n_used` (rows used), `seed`, `n_perm`, `p`, and the number of nodes at or below 0.05 of `p_fwe_tfce` (`n_fwe_tfce`, `None` without TFCE), of `p_fwe` (`n_fwe`) and of `q_fdr` (`n_fdr`, `None` without it). A `BcaResult` in the list gives three rows, one per test (shift, shared patterns, local); the local row counts sphere centres, not voxels. No dataframe library is a dependency; a polars table is one call:

```python
import polars as pl

rs = [r_ols, r_gm, r_mt, r_gls]
print(pl.DataFrame(ns.summary(rs)))
```

## Extending a null

```python
r = bd.ols(y, confounds=Z, n_perm=1000)
r = bd.ols(y, confounds=Z, n_perm=5000, extend=r)
```

The second call runs draws 1000 to 4999 only and merges them into the stored null. The result equals one run of 5000 draws with the same seed, bit for bit (`tests/test_ols.py::test_extend_equals_one_long_run`). A result read with `Result.load` extends the same way. `extend` itself is not changed.

- `n_perm` is the new total and must be larger than the stored one.
- `method`, `settings`, `rows` (after the NaN rows of this call are left out) and `seed` must be those of `extend`. Each mismatch raises `ValueError` naming the field and both values.
- The call recomputes the observed maps and compares them with the stored ones bit for bit; any difference raises `ValueError`, which is how a changed `y`, `confounds` or data shows.
- For `one_sample`, a budget of `2**n_used` or more cannot continue a null: such a budget enumerates every sign pattern, which is a different set of draws.

## Seeds and reproducibility

`seed` is an integer in `[0, 2**64)`, the same range as the Rust crate's RNG, 2809 by default. A draw depends only on the seed and on its own number, so for a given `seed`, `n_perm` and input the null and every value derived from it are the same on every run, for every `n_jobs`, and whether the draws were run in one call or added with `extend`. An enumerated null (`one_sample` with `2**n_used <= n_perm`) does not depend on the seed at all.

## Crate behind this

`neurostats` binds the `neurostats` Rust crate through `python/src/lib.rs`.
For the domain construction rules, the TFCE algorithm, the permutation engine, and the
crate's own RNG contract, see [`../rust/README.md`](../rust/README.md).

## Not bound yet

Reading and writing image files (nilearn and nibabel do that; `BrainData` and `to_nilearn` take and return their objects), surface maskers and surface images, cluster size and cluster mass inference, and GLM families other than the linear model.
