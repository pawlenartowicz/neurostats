# neurostats — Python API guide

## Install and import

```bash
pip install neurostats
```

```python
import neurostats as ns
```

`neurostats` does not depend on nilearn or scipy — `pyproject.toml` lists only
`numpy>=1.24`, `tqdm>=4.70` and `nibabel>=5.5` as runtime dependencies. The `test` extra
(`pip install neurostats[test]`) pulls in what this package's own test suite needs.

The public names are `Volume`, `Behavior`, `check_data`, `DataCheck`, `Fit`, `Results`, `Fwe`, `Tfce`, `Fdr`, `BcaResult`, `BcaTest`, `Domain`, `files`, `app`, `min_p_value`, `summary`, `tfce` and `grid_and_weights`. Put the brain data in a `Volume` and the score and confounds in a `Behavior`; `check_data` shows how their rows pair up. A method of the `Volume` (`glm`, `one_sample`, `gls`, `ridge`) fits a model and returns a `Fit`. Inference runs on the `Fit` (`.fwe()`, `.tfce()`, `.fdr()`) and returns `Results`. `mean_test` returns `Results` and `bca` a `BcaResult` directly. Combine tests with `min_p_value` or list results with `summary`.

```python
vol = ns.Volume(subject_files, masker, ids=subject_ids)
beh = ns.Behavior(age, confounds=conf, ids=subject_ids)

fit = vol.glm(beh)
fit.stat                      # signed t map, no shuffles
res = fit.tfce(n_perm=1000)   # fills res.tfce, res.fwe and res.fdr
res.tfce.p_fwe                # TFCE FWE p map
res.tfce.p                    # one whole-brain p
```

Progress: `ns.files.volume`, `fit.fwe()`, `fit.tfce()`, `mean_test` and `bca` show a `tqdm` bar on stderr when they take more than a second. `TQDM_DISABLE=1` in the environment turns the bars off.

To build from source, run at the root of the repository:

```bash
pip install maturin
maturin develop
```

## `Volume(data, space, *, conn=None, ids=None)`

Brain data and their space, masked once, with the methods that fit a model of a `Behavior` against them. Mask once and call as many methods as needed. `Volume` is the data class for volumetric maps.

```python
vol = ns.Volume(subject_files, masker, ids=subject_ids)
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
- **`ids`** is one string or integer per row of the data, with no duplicates and none missing. They pair the rows with those of a `Behavior` (see "Matching rows" below).
- **The `Domain`** must come from a mask or a volume (`Domain.from_mask`, `Domain.from_volume`). A `Domain` from `from_csr` or `from_adjacency` raises `ValueError`. `tfce` still takes any `Domain`.

Errors (`ValueError`): images with no `space`, or with a `Domain`; a masker that is not fitted; a masker whose `mask_img_` is not an image (a surface masker); a `space` of any other kind, such as an array or a file name; a mask that is not 3-D; data that are not `(n, V)`; `conn` given with a `Domain`; a `Domain` from a graph; bad `ids`. Masking images through a mask image raises `ImportError` when nilearn is not installed.

### Attributes

| Attribute | Content |
|---|---|
| `y` | the `(n, V)` array as given; column `j` is node `j` of `domain`; no NaN handling |
| `domain` | the `Domain` |
| `origin` | the masker or mask image given as `space`; `None` when `space` was a `Domain` |
| `ids` | the ids as a list, or `None` |
| `background_map` | float64 `(V,)`, the mean of each node over the rows; a background for `view` |
| `n`, `n_nodes` | the number of rows and of nodes |
| `mean` | `(n,)` float64: each row's mean over all `V` nodes, computed in float64 when first read and kept |

`mean` and the other values derived from `y` are computed once and kept. Changing `y` in place after construction makes them wrong; this is not checked.

`masker.transform` returns the whole `(n, V)` array in memory, and the engine's float64 copy comes on top of it. A float32 or float64 memory map of an array masked earlier avoids the first of the two. nilearn builds the full 4-D image of a `transform` call before masking it, so a list or tuple of more than 20 images is masked 20 at a time and the rows are stacked: the peak is that of 20 full images, not of all of them. A masker with any of `standardize`, `detrend`, `low_pass`, `high_pass`, `high_variance_confounds`, `clean_args` or `runs` set cleans signals across the images, so it gets one `transform` call over all of them; so does any masker without `get_params`.

## `Behavior(score=None, *, confounds=None, ids=None)`

The behaviour side of a test: the score or scores, the confounds and the subject ids.

```python
beh = ns.Behavior(age, confounds=conf, ids=subject_ids)
```

- `score` is `(n,)` numbers, or `(n, k)` for `k` separate tests. Only `glm` takes more than one score. Numbers are used as they are.
- **Groups.** A 1-D score of strings or booleans with exactly two levels becomes 0 and 1, in sorted order of the levels. `beh.levels["score"]` holds the two levels, so the sign of the statistic can be read: positive means higher in the second. Any other number of levels raises `ValueError` with the levels in the message, because there is no F test.
- `confounds` is `(n, c)`, `(n,)` for one column, or `None`. No constant column is needed. With text it is a 2-D array or a list of columns, numbers and text mixed. A text column is a factor: its `k` levels in sorted order become `k - 1` columns of 0 and 1, and the first level is the reference. `beh.levels` holds the levels of each text column under its position among the columns given. A text column with one level raises `ValueError`. A nested list with numbers only is read as rows, as numpy reads it.
- `ids` is one string or integer per row, with no duplicates and none missing.
- **Missing values** are NaN, or `None` in text. A row with a missing score or confound is left out when the model is fitted, with a `UserWarning` that states how many.
- `ValueError` when the `Behavior` is built: an infinite value, lengths that differ, duplicate ids, and neither a score nor confounds.

Attributes: `score` (float64, `(n,)` or `(n, k)`, or `None`), `confounds` (float64 `(n, c)` or `None`), `ids` (a list or `None`), `levels` (a dict of the levels of a group score and of text confounds, else `None`) and `n` (the number of rows).

```python
group = ns.Behavior(["ctl", "pat", "pat", "ctl"] * 5, confounds=conf)
group.levels    # {'score': ('ctl', 'pat')}: a positive t means higher in "pat"
```

### Matching rows

- **Both have ids:** the behaviour is put in the order of the brain rows. A brain row whose id is not in the `Behavior` is left out like a row with a missing value. `Behavior` rows with no brain row are not used. One `UserWarning` gives both counts. No common id raises `ValueError`.
- **Only one has ids:** `ValueError`, so rows are never paired by position when ids were given.
- **Neither has ids:** row `i` of one is row `i` of the other. Only full pairs are used: when one side has more rows, its extra rows are left out, with the same `UserWarning`.

`Fit.rows` holds the rows of the brain data used.

### `check_data(volume, behavior)`

`ns.check_data(vol, beh)` shows how the rows pair up before any model is fitted. It uses the same rules and code as the methods, so its `rows` equal `Fit.rows`. A pairing a method would refuse (ids on one side only, no common id) is reported in `error`, not raised. It returns a `DataCheck`:

| Field | Meaning |
|---|---|
| `paired_by` | `"ids"` or `"position"` |
| `n_brain`, `n_behavior` | the rows of each side |
| `no_behavior` | brain rows with no `Behavior` row, as ids (row numbers without ids) |
| `no_brain` | `Behavior` rows with no brain row, the same way |
| `missing` | paired brain rows with a missing score or confound |
| `rows` | `(n_used,)` int64, the brain rows left for the analysis |
| `n_used`, `n_dropped` | `len(rows)` and `n_brain - n_used` |
| `error` | the message a method would raise, or `None`; with an error `rows` is empty |

```
rows paired by ids · 20 brain rows · 19 Behavior rows
no Behavior row       2: s03, s07
no brain row          1: x1
missing values        1: s04
used 17 of 20 brain rows (3 left out)
```

The print shows the first 10 ids of each list.

## `neurostats.files`

Two functions make the two data objects from files.

```python
brain = ns.files.volume("~/study/mri", "**/sub-<id>_gm", mean_above=0.2)
behavior = ns.files.behavior("subjects.csv", id="id", score="score", confounds=["age", "sex"])
```

### `ns.files.volume(root, pattern, *, mask=None, mean_above=None, conn=None)`

Returns a `Volume` with one row per subject, in the order of the sorted file paths. Its `ids` come from the paths and its `origin` is a nibabel image of the mask.

- **The pattern** is relative to `root`. `*` is any text within one folder level, `**/` any number of folder levels, and `<id>` the subject id. Where `<id>` stands more than once, every copy must hold the same text, or the file does not match. `.nii` and `.nii.gz` are added when the pattern has neither.
- **The voxels kept** are given by exactly one of `mask` and `mean_above`. `mask` is a file name or a nibabel image on the grid of the maps; a voxel is in it when its value is non-zero and finite. `mean_above` keeps the voxels where the mean over subjects is above the value. A voxel that is not finite in some subject is left out too, with a `UserWarning` that gives their number.
- **The data** are float32 when the first file stores float32, else float64. A 4-D image with a last axis of length 1 is taken as 3-D.
- `ValueError`: no `<id>` in the pattern, no match, two files for one id, a file or mask on another grid, both or neither of `mask` and `mean_above`, and a mask with no voxel.

### `ns.files.behavior(path, *, id, score=None, confounds=(), sep=None)`

Reads a table with the column names in its first row and returns a `Behavior`. `sep=None` takes a tab for `.tsv` and a comma for any other name. `id`, `score` and `confounds` are column names; an unknown one raises `ValueError` with the columns of the table.

The `id` column stays text, so `007` keeps its zeros. Another column is float64 when every cell that is not empty, `NA` or `NaN` is a number, and those three are missing values. Any other column is text with an empty cell missing, and `Behavior` codes it as a group or a factor.

## The methods of `Volume`

`glm`, `one_sample`, `gls` and `ridge` each fit a model to the observed data and return a `Fit`. `mean_test` returns `Results` and `bca` a `BcaResult`. In every method the score and the confounds come from the `Behavior`.

### What every method shares

- The score is 1-D, one value per row of the data; `glm` also takes a 2-D `(n, k)`. Every other method with a score takes one. `one_sample` takes a `Behavior` with confounds only, or none at all: a `Behavior` with a score raises `ValueError`, so a score is never ignored. Every other method needs a score.
- A confound column that is a combination of the columns before it is dropped, and so is a constant column when a score is tested.
- A row whose score value or any confound value is NaN is left out, with a `UserWarning` that states how many. `Fit.rows` holds the rows used, and those rows of the data are read without a copy.
- Every problem with the data or the design raises `ValueError` when the fit is made, before any shuffle: a score that is constant or a combination of the confounds (degenerate design); too few rows, since `n_used - rank` must be at least 1 on the rows kept; a `Behavior` without one row per row of the data.
- `tail`, `seed`, `n_perm`, `n_jobs`, `extend` and the TFCE `params` are arguments of the inference on the `Fit`, not of the methods. `lam` stays with the fit.

### Draws

- With a score, the behaviour residual (the part of the score outside the span of the intercept and the confounds) is shuffled and projected off the confounds again; the brain data stay fixed. This is the Smith method (Winkler et al. 2014, NeuroImage 92:381). `glm`, `mean_test`, `gls` and `ridge` all use this scheme, and `one_sample` flips signs. No setting changes it.
- Draw 0 is the data as observed. Draw `b >= 1` is permutation `b` of `gen_resample_indices` of the Rust crate commonstats over the rows used. Every method that shuffles rows uses these draws, so for the same seed, `n_perm` and rows the shuffles are the same.
- `one_sample` flips signs (`gen_sign_flips`). When `2**n_used <= n_perm`, every one of the `2**n_used` sign patterns is used once, and `Results.n_perm` is `2**n_used`.
- A failed draw is one whose shuffled score lies in the span of the intercept and the confounds: its t is undefined. Its entries of the nulls are NaN, it counts as extreme in every p, and the number of failed draws is reported in `Results.failed`.

### `vol.glm(behavior, *, mean_as_confound=False)`

Model `brain ~ score + confounds + intercept`, the same design at every node. The statistic is the t of the score:

```
t = b * sqrt((n - q - 1) / (1 - b**2))
```

The node's data are first residualised against the nuisance columns `Q` (the confounds kept, plus the intercept) and scaled to unit length. `e` is the part of the score outside the span of `Q`; draw `b` uses `z_b = (I - Q Q') e[perm_b]` (the Smith method, Winkler et al. 2014, NeuroImage 92:381). `b` is the dot product of the node's data and `z_b / norm(z_b)`, and `q` is the number of nuisance columns. For the unpermuted data this is the ordinary least-squares t. A node with no residual variance is a perfect fit and gets `t = ±inf` by the sign of `b`. A draw with `z_b` in the span of `Q` is a failed draw: its map is NaN (see Draws).

`df = n_used - q - 1 = n_used - rank([1, confounds, score])`: `n_used - 2` without confounds.

`fit.stat` is the t map. Inference adds voxel FWE from the max-t null (`fwe`), voxel FDR (`fdr`) and, with `.tfce()`, the TFCE map and its FWE p (`tfce`).

**Brain mean as a confound** (`mean_as_confound=True`): each row's mean over the brain (`vol.mean` over the rows used) is one more confound, and it is tested on the same draws.

```python
res = vol.glm(beh, mean_as_confound=True).tfce()
res.tfce      # the map, with each subject's brain mean as one more confound
res.mean      # vol.mean_test(beh) on the same draws
```

- The statistic is the t of the score in `brain ~ score + confounds + mean + intercept`. The observed map equals that of `ns.Behavior(score, confounds=np.c_[Z, vol.mean])`. `df` and `n_nuisance` count the mean: `df = n_used - q - 2`.
- The draws are those of the fit without the option: `e` is the residual of the score against `[1, confounds]`, and `g`, the mean residualised against `Q` at unit norm, is projected out of each `z_b` and of the data. So they are the draws of `glm`, `mean_test` and `bca` for the same seed, `n_perm` and rows, and `ns.min_p_value([res.tfce, res.mean.fwe])` combines the map and the mean exactly. `res.mean` is reported alone.
- Passing `vol.mean` as a confound instead gives the same observed map, but shuffles the residual against `[1, confounds, mean]`: other draws, which do not combine with `mean_test`.
- `res.mean` is `vol.mean_test(beh)` with the same `n_perm`, `tail`, `seed` and `n_jobs` after `fwe()` and `tfce()`, and the same test with no shuffles (`fdr` only) after `fdr()`. It is `None` without the option, and `save` does not write it.
- `settings["mean_as_confound"]` is `True` with the option; the key is absent without it, so a plain fit is unchanged.
- `ValueError`: a mean in the span of the intercept and the confounds (a confound that is itself the brain mean), and rows that are each centred or z-scored, whose means are rounding noise (the mean is judged against the largest norm of a data column, the rule of `bca`); a 2-D score; a value other than `True` or `False`.
- Checked: the observed map against least squares with the mean as a design column and against nilearn `permuted_ols` with `vol.mean` in `confounding_vars` (`tests/test_mean_as_confound.py`); each draw against a direct fit in the Rust crate (`tests/ols_oracle.rs::mean_last_draws_match_per_draw_fits`).

**More than one tested score.** A `Behavior` with a `(n, k)` score gives a `Fit` with `fit.stat` of shape `(k, V)`, and inference returns a list of `k` `Results`, in column order; `(n, 1)` gives a list of one, and `k = 0` raises `ValueError`. Column `j` is the model `brain ~ score[:, j] + confounds + intercept`: the other columns are not confounds of it. A row with a NaN in any column of the score or in the confounds is left out of every column, so every result has the same `rows`. Result `j` equals the fit of `score[:, j]` alone bit for bit, and every column gets the same shuffle per draw. FWE is per score, as in nilearn: the null of column `j` is the per-draw maximum over the nodes of its own map, with no correction across scores. `ns.min_p_value` of their tests gives one whole-brain p across the `k` scores. Every column is checked before any draw runs, and an error names the column. `extend` is a list of `k` `Results` in column order.

```python
rs = vol.glm(ns.Behavior(Y, confounds=Z, ids=subject_ids)).tfce(n_perm=100)
rs[1].to_nilearn()
ns.min_p_value([r.tfce for r in rs])
pl.DataFrame(ns.summary(rs)).with_columns(pl.Series("score", names))
```

For nilearn's `design_matrix` and `second_level_contrast`, see "Design matrix and contrast" in [`nilearn_io.md`](nilearn_io.md).

Checked against nilearn 0.14.1 `permuted_ols(..., tfce=True)`: under `params="nilearn"` the t map and the TFCE map agree to a relative 1e-10, and `tfce.p_fwe` and `fwe.p_fwe` (nilearn's `logp_max_tfce` and `logp_max_t`) agree within the 4-sigma Monte Carlo band of two runs (`tests/test_glm.py::test_matches_nilearn_permuted_ols`). nilearn's `n_perm` does not count the unpermuted data, so `n_perm=B` here is `n_perm=B - 1` there. `fdr.q` is checked against scipy (`tests/test_glm.py::test_q_fdr_matches_scipy`).

### `vol.one_sample(behavior=None)`

Model `brain ~ intercept + confounds`. The statistic is the t of the intercept, which without confounds is the one-sample t, `mean / sqrt(var / n)` with `ddof = 1`. The t is `b * sqrt((n - q - 1) / (1 - b**2 - a2))`: `b` is the dot product of the node's residualised unit-length data and the residualised, sign-flipped intercept column, `a2` is the part of the node's variance the sign-flipped nuisance columns take in that draw, and `q` is the number of confounds kept. `df = n_used - q - 1 = n_used - rank([1, confounds])`: `n_used - 1` without confounds. A constant confound makes the tested intercept degenerate and raises `ValueError`. The outputs are those of `glm`.

```python
res = vol.one_sample(ns.Behavior(confounds=conf, ids=subject_ids)).tfce(n_perm=100)
```

The draws are sign flips (above). An enumerated null is complete: `extend` cannot continue it, and cannot continue a random null into an enumeration.

Checked against nilearn 0.14.1 `permuted_ols` with a column of ones as the tested variable, and against MNE-Python 1.12.1 for the enumeration.

### `vol.mean_test(behavior, *, n_perm=5000, tail="two_sided", seed=2809, n_jobs=1, extend=None)`

Permutation test of each row's mean over the brain against the score: one whole-brain p, no map. Returns `Results`; the arguments are those of `fit.fwe`.

Model `vol.mean ~ score + confounds + intercept`; the statistic is the t of the score. It is the engine of `glm` on one node whose data are `vol.mean` over the rows used. So `stat`, `fwe.p_fwe` and `fdr.q` have one value, `fwe.p` is `fwe.p_fwe[0]`, the plain permutation p of the score, and `fwe.null` holds the tested t quantity of each draw. `df = n_used - rank([1, confounds, score])`. Without confounds the test is that of `abs(r)`, the correlation of the score with the row mean.

The draws are those of `glm` for the same seed, `n_perm` and rows, so `ns.min_p_value([vol.glm(beh).tfce().tfce, vol.mean_test(beh).fwe])` combines them exactly. `Results.to_nilearn` raises `ValueError`: there is no map.

### `vol.gls(behavior, *, lam=None, mean_as_confound=False)` and `vol.ridge(behavior, *, lam=None, mean_as_confound=False)`

Two t maps that weight subjects by how similar their whole brains are. `vol.ridge` has the same signature.

- `lam`: a positive finite float, or `None` for `V / n_used`. `settings["lam"]` holds the float used. REML is not part of this release.
- Preparation, once per fit: `Q`, the orthonormal basis of the intercept and the confounds kept; `D`, the data with each node's column residualised against `Q` and scaled to unit length; `G = D D'`, the `n_used x n_used` subject Gram matrix; and the Cholesky factor of `G + lam * I`, with `M = inv(G + lam * I)`.
- Draws: the scheme of `glm`, with the same shuffles for the same seed, `n_perm` and rows. With `e` the part of the score outside the span of `Q`, draw `b` uses `z_b = (I - Q Q') e[perm_b]`.
- Statistic, with `d_j` the node's column of `D`:
  - GLS: `r_j = z' M d_j / (sqrt(z' M z) * sqrt(d_j' M d_j))`, the correlation of `z` and `d_j` in the inner product of `M`.
  - ridge: `r_j = z' M d_j / (norm(z) * norm(M d_j))`, the correlation of `z` with `M d_j`.
  - both: `t_j = r_j * sqrt(df / (1 - r_j**2))`, with `df = n_used - q - 1` (`n_used - 2` without confounds).
- A node the store zeroes gets `t = 0`; a node with no residual variance is a perfect fit and gets `t = ±inf`. A draw in which the shuffled score lands in the span of the confounds (a binary score with a binary confound, for example) is a failed draw: its `t` map is NaN (a node the store zeroes stays 0). The score itself in that span raises `ValueError` (degenerate design).
- Without confounds, the GLS `sqrt(n_used - 1) * r_j` is the Wald Z of OSCA `--moa` (Couvy-Duchesne et al. 2022, J Med Imaging 9:052404; Zhang et al. 2019, Genome Biol 20:107) with `cov(y) = kappa * (G + lam * I)`, `kappa` the REML scale at `lam`.
- TFCE, voxel FWE and the null are those of `glm`.
- **`fdr.q` is a convention here.** It uses the parametric p of `t` under Student t with `df`, but the null of the GLS and ridge `t` is not exactly Student t. The permutation p-values are the test.
- `G` depends on the rows used and on the confounds. `Volume` keeps it per rows and confounds, so a second `gls` or `ridge` fit with the same rows and confounds does not build it again. `lam` is not part of that key.
- `extend` refuses another `lam` and another method (`gls` against `ridge`).
- `mean_as_confound`: as for `glm`. The mean is projected out of every column of `D` before `G` is built, and `G` is kept per rows, confounds and option.

### `vol.bca(behavior, *, radius_mm=6.0, stride=2, n_comp=5, lam=None, params="exact", seed=2809, n_perm=5000, n_jobs=1, extend=None)`

BCA (brain component analysis) tests a score against the brain in three parts on the same draws, and says which part carries the effect. It returns a `BcaResult` (below) directly: its p-values need the draws, so there is no fit-only step. `seed`, `n_perm`, `n_jobs` and `extend` are arguments of `bca` itself.

- `radius_mm`: the searchlight sphere radius, 6 mm, in world mm through the affine.
- `stride`: sphere centres every `stride` voxels per axis, 2; 1 puts a centre on every voxel.
- `n_comp`: components per sphere, default 5; at least 1, at most `n_used - q - 2`.
- `lam`: the shared-patterns `lam`, a positive finite float, or `None` for `V / n_used`.
- `params`: the TFCE of the local test, as for `Fit.tfce`; `"exact"` (start 0) by default.
- `seed`, `n_perm`, `n_jobs`, NaN rows: as for every inference. `extend` is an earlier `BcaResult` with the same settings.

```python
r = vol.bca(beh, n_perm=1000)
r.p, r.found
r.shared.stat       # signed z per voxel
r.local.p_fwe       # TFCE FWE p of each voxel's block centre
```

The three tests, each a `BcaTest` of the result:

1. **Whole-brain shift** (`shift`): `vol.mean_test(behavior)`, two-sided.
2. **Shared patterns** (`shared`): `D` is the data with each voxel residualised against the intercept and the confounds, each row's mean also projected out, and each column scaled to unit length; `G = D D' = U diag(e) U'`, with weights `h_k = e_k / (e_k + lam)` on every component. The map is `r_v`, the correlation of the shuffled score and voxel `v` in the inner product of `G (G + lam I)^-1`, as `t = r * sqrt(df / (1 - r**2))` with `df = n_used - q - 2`. Per-draw statistic: `sum_v t_v**2 / df`. When the row means carry nothing beyond the intercept and confounds (rows each centred or z-scored), they are not projected out and `df = n_used - q - 1`.
3. **Local** (`local`): a searchlight on the same demeaned data `D`. The sphere centres are the mask voxels whose grid indices are all multiples of `stride`. A centre's sphere is the mask voxels within `radius_mm` of it (123 voxels at 6 mm and 2 mm voxels, fewer at the mask edge). Per centre, `U_k` is the top `n_comp` principal components of the sphere's columns of `D`; a component whose eigenvalue is at most `1e-10` of the largest, or that a small sphere does not have, is left out. The score, residualised and demeaned the same way, gives `R^2 = ||U_k' y||^2` and `F = (R^2 / k) / ((1 - R^2) / df2)` with `k = n_comp` and `df2 = n_used - q - 1 - k`. The centre's value is the one-sided normal z of the F upper tail p. TFCE of that map over the centre grid (6 neighbours), positive tail. Per-draw statistic: the max TFCE. Its maps hold one value per centre.

Memory: the components of every centre are kept for the run, `n_centres * n_comp * n_used` float64: about 1 GB for 26,395 centres (2 mm brain, `stride=2`), 5 components and 926 subjects, about 8 GB with `stride=1`. The sphere members are kept too, one `uint32` per voxel of each sphere: a `radius_mm` that reaches across the brain (for example an affine in metres) makes every sphere the whole mask and runs out of memory.

The `Volume` must come from a fitted masker or a mask image, since the spheres need the affine; one built from a bare `Domain` raises `ValueError`.

Draws: those of `glm` for the same seed, `n_perm` and rows, shared by the three tests, so `BcaResult.p` is `min_p_value` of the three and each test combines with the tests of other methods. A draw whose shuffled score lies in the span of the confounds fails in all three tests at once. `n_jobs` changes the speed only: a result has the same bits for every `n_jobs`.

Every check runs before any draw. The numbers of the two map tests are checked in the Rust crate against NumPy and SciPy (`tests/bca_oracle.rs`); the combination, voxel maps, extent map, `extend`, saving and the print in `tests/test_bca.py`.

## `Fit`

What `glm`, `one_sample`, `gls` and `ridge` return: a model fitted to the observed data. It keeps the data and the design, so inference can run the shuffles. A `Fit` does not change; each inference call returns new `Results`.

Attributes:

| Attribute | Content |
|---|---|
| `method` | `"glm"`, `"one_sample"`, `"gls"` or `"ridge"` |
| `settings` | `c`, the number of confound columns given, and `lam` for `gls` and `ridge`, the float used |
| `stat` | the observed t map, signed, `(V,)`; `(k, V)` with `k` scores |
| `df` | degrees of freedom of the parametric p of `stat` |
| `rows` | `(n_used,)` int64: the rows of the brain data used |
| `volume` | the `Volume` it was fitted on |

```python
fit = vol.glm(beh)
res = fit.tfce(n_perm=1000)    # TFCE, voxel FWE and FDR
res = fit.fwe(n_perm=1000)     # no TFCE: faster; voxel FWE and FDR
res = fit.fdr()                # no shuffles: FDR only
```

### Inference: `fit.fwe(...)`, `fit.tfce(...)`, `fit.fdr(...)`

```
fit.fwe(*, n_perm=5000, tail="two_sided", seed=2809, n_jobs=1, extend=None)
fit.tfce(*, params="exact", n_perm=5000, tail="two_sided", seed=2809, n_jobs=1, extend=None)
fit.fdr(*, tail="two_sided")
```

- `fwe` gives voxel FWE from the max-t null. `tfce` gives TFCE with max-TFCE FWE and the voxel FWE from the same draws. `fdr` needs no shuffles: it comes from the t map.
- With `k` scores each returns a list of `k` `Results`.
- `tail` is `"positive"`, `"negative"` or `"two_sided"` (the default).

  | `tail` | Tested quantity of `t` | Tested quantity of TFCE | Null value of a draw |
  |---|---|---|---|
  | `"positive"` | `t` | TFCE of the map | the maximum |
  | `"negative"` | `-t` | TFCE of the negated map | the maximum |
  | `"two_sided"` | `abs(t)` | `abs` of (TFCE of the map minus TFCE of the negated map) | the maximum |

- `seed` is an integer in `[0, 2**64)`, 2809 by default. No random seed is drawn. Two calls with the same seed, `n_perm` and rows draw the same shuffles, which is what `min_p_value` needs.
- `n_perm` is the number of draws, the unpermuted data included, default `5000`, at most `2**32 - 1`.
- `n_jobs`: `1` (the default) uses one thread, `-1` uses every core, a positive integer `k` uses exactly `k` threads, and `0` or any other negative value raises `ValueError`. A result has the same bits for every `n_jobs`.
- `params` (`tfce` only) is the TFCE settings, a preset name or a dict, as described under `tfce` below.
- `extend` is an earlier `Results` to continue (see "Extending a null").

Every inference argument is checked before the draws start and raises `ValueError` when wrong.

### Which call fills which

| Call | `fwe` | `tfce` | `fdr` |
|---|---|---|---|
| `fit.fdr()` | `None` | `None` | filled |
| `fit.fwe()` | filled | `None` | filled |
| `fit.tfce()` | filled | filled | filled |

After `fit.fdr()` the fields `seed`, `n_perm` and `failed` are `None`.

### Extending a null

```python
fit = vol.glm(beh)
res = fit.tfce(n_perm=1000)
res = fit.tfce(n_perm=5000, extend=res)
```

The second call runs draws 1000 to 4999 only and merges them into the stored null. The result equals one run of 5000 draws with the same seed, bit for bit (`tests/test_glm.py::test_extend_equals_one_long_run`). A result read with `Results.load` extends the same way. `extend` itself is not changed.

- `n_perm` is the new total and must be larger than the stored one.
- `method`, `settings`, `rows` (after the NaN rows of this fit are left out) and `seed` must be those of `extend`. The settings include the tail and whether TFCE ran, so `extend` must come from the same inference method. Each mismatch raises `ValueError` naming the field and both values.
- The call recomputes the observed maps and compares them with the stored ones bit for bit; any difference raises `ValueError`, which is how a changed score, confounds or data shows.
- A result of `fit.fdr()` has no draws and cannot be extended.
- For `one_sample`, a budget of `2**n_used` or more cannot continue a null: such a budget enumerates every sign pattern, which is a different set of draws.

### Seeds and reproducibility

`seed` is an integer in `[0, 2**64)`, the same range as the Rust crate's RNG, 2809 by default. A draw depends only on the seed and on its own number, so for a given `seed`, `n_perm` and input the null and every value derived from it are the same on every run, for every `n_jobs`, and whether the draws were run in one call or added with `extend`. An enumerated null (`one_sample` with `2**n_used <= n_perm`) does not depend on the seed at all.

## `Results`

What the inference of a `Fit` returns; `mean_test` returns one too. Maps are 1-D float64 arrays, one value per node of the `Domain` (one value for `mean_test`). A field a call did not compute is `None`. A result is immutable: a call with `extend=` returns a new one.

| Field | Content |
|---|---|
| `method` | `"glm"`, `"one_sample"`, `"mean_test"`, `"gls"`, `"ridge"`, or `"bca_local"` (the searchlight of `bca`, whose maps hold one value per sphere centre, not per voxel) |
| `settings` | every argument that changes numbers: `tail`, `tfce` (bool), `params` (the resolved TFCE settings, `None` without TFCE), `c` (the number of confound columns given, 0 for none), and for `gls` and `ridge` `lam` |
| `rows` | `(n_used,)` int64: the rows of the behaviour used, all of them when no row had a NaN |
| `df` | degrees of freedom of the parametric p of `stat` |
| `n_nuisance` | the number of nuisance columns the model kept; `extend` needs it |
| `stat` | the observed t map, signed under every tail |
| `seed` | the seed of the draws; `None` after `fit.fdr()` |
| `n_perm` | `B`, the number of draws in the null, the unpermuted data included; `2**n_used` when every sign pattern was enumerated; `None` after `fit.fdr()` |
| `failed` | the number of failed draws, those whose shuffled score lies in the span of the confounds and the intercept; their entries of the nulls are NaN and each counts as extreme in every p; `None` after `fit.fdr()` |
| `fwe` | a `Fwe`; `None` after `fit.fdr()` |
| `tfce` | a `Tfce`; filled by `fit.tfce()` only |
| `fdr` | an `Fdr`; `None` for `"bca_local"`, whose map is a normal z, not a t with `df` |
| `origin` | the masker or mask image the data came through, `None` for a `Domain` and for a loaded result; not saved |
| `mean` | with `mean_as_confound`, the `Results` of the mean test on the same rows and draws; `None` otherwise; not saved |

### `Fwe`

Voxel FWE from the max-t null.

| Field | Content |
|---|---|
| `null` | `(B,)`: per draw the maximum over nodes of the tested t quantity, **in draw order**; entry 0 is the observed data; NaN for a failed draw |
| `p_fwe` | the map: `#{b : null[b] >= T_j} / B`, with `T_j` the tested t quantity of node `j`; nilearn's `logp_max_t` is `-log10` of it |
| `p` | the whole-brain p, the permutation p of `null`: `#{b : null[b] >= null[0]} / B`. This is `min(p_fwe)`; for `mean_test` it is its one `p_fwe` |
| `z` | how far the observed `null[0]` lies past the shuffled draws: `(null[0] - mean(null[1:])) / std(null[1:])`, the sd with divisor `B - 1` (numpy's `std`). NaN when `n_perm == 1` or when a draw failed |

### `Tfce`

TFCE with max-TFCE FWE.

| Field | Content |
|---|---|
| `map` | the TFCE of `stat` under `tail`: of the map (`"positive"`), of the negated map (`"negative"`), or the first minus the second, signed (`"two_sided"`) |
| `null` | `(B,)`: per draw the maximum over nodes of the tested TFCE quantity, in draw order |
| `p_fwe` | the map: the same count as `Fwe.p_fwe`, over this `null` |
| `p_unc` | the map: per node the share of draws whose TFCE at that node is at least the observed one, the TFCE p of each node against its own null, with no correction for the number of nodes |
| `q_fdr` | the map: Benjamini–Hochberg q over every node of `p_unc`. Checked against scipy `false_discovery_control(..., method="bh")` |
| `p`, `z` | the whole-brain p and the margin past the shuffles of `null`, as on `Fwe`. `p` is `min(p_fwe)` |

### `Fdr`

`q` is the map of Benjamini–Hochberg q (Benjamini & Hochberg 1995, JRSS B 57:289) over every node, from the parametric p of `stat` under Student t with `df`: `2 * sf(abs(t))` (`"two_sided"`), `sf(t)` (`"positive"`), `sf(-t)` (`"negative"`). A node with `t == 0` has p = 1, and `t = ±inf` (a perfect-fit node) gives p exactly 0 or 1. Checked against scipy `false_discovery_control(..., method="bh")`. For `gls` and `ridge` the Student t p is a convention.

Every permutation p counts the unpermuted data, so none is below `1/B`. nilearn's `(1 + #{null >= observed}) / (n_perm + 1)` is the same rule with `B = n_perm + 1`.

Size: with TFCE, `stat`, `tfce.map` and the per-node draw counts take 20 bytes per voxel.

### Printing a result

`print(res)` shows the run, `p` and `z`, and node counts:

```
glm · n = 20 · seed 2809 · 50 permutations · two-sided
p = 0.02   z = 9.5
                nodes (of 60)
  map       FWE .05    FWE .2
  TFCE            5         8
  max t           1         3
```

The first line names the method, the rows used, the seed, the draws (`sign flips` for `one_sample`) and the tail. `p` has 2 significant digits, `< 0.001` below 0.001; `z` has one decimal. `p` and `z` are those of `tfce` when TFCE ran, else those of `fwe`. With `mean_as_confound` the same line ends with `p mean = …`, the `p` of `res.mean`. The TFCE row counts nodes at `tfce.p_fwe <= 0.05` and `<= 0.2`; the max t row the same over `fwe.p_fwe`. Without TFCE the TFCE row is left out, and a `mean_test` result prints the first two lines only. After `fit.fdr()` the draw part of the first line, the `p` line and the node table are left out, and one line gives the number of nodes at `fdr.q <= 0.05`:

```
glm · n = 20 · two-sided
nodes at FDR q ≤ .05: 4 (of 60)
```

### `Results.to_nilearn(target=None)`

Returns the maps as a dict of images, with the keys of nilearn 0.14.1 `non_parametric_inference`:

| Key | Map |
|---|---|
| `"t"` | `stat` |
| `"logp_max_t"` | `-log10(fwe.p_fwe)` (not after `fit.fdr()`) |
| `"logq_fdr"` | `-log10(fdr.q)` |
| `"tfce"` | `tfce.map` (only when TFCE ran) |
| `"logp_max_tfce"` | `-log10(tfce.p_fwe)` (only when TFCE ran) |

- A map that was not computed is left out.
- Every image is 0 outside the mask, so a p-map reads 0 there as `p = 1`. No permutation p is 0, so `logp_max_t` and `logp_max_tfce` are finite. `logq_fdr` is infinite where the parametric p underflows to 0.
- `target` is a fitted masker or a mask image. Left as `None`, the maps go back through `origin`. It is required when `origin` is `None` and replaces the origin when given.
- Through a masker, each image is `masker.inverse_transform(map)`. Through a mask image, each image has the class of the mask image and is built on the mask's affine and a copy of its header, with the data type set to float64.

Errors (`ValueError`): a `mean_test` result (it has no map); a `bca_local` result (its maps are over sphere centres; `BcaResult.to_nilearn` gives the voxel maps); no origin and no `target`; a `target` that is not a fitted masker or a mask image; a mask whose number of voxels is not the number of nodes of the result.

### `Results.view(background=None, target=None)`

Opens the result on the brain in the browser: the `stat` map, and the p and q maps of the corrections that ran, which can threshold it.

```python
res.view(background=vol.background_map)
```

- `background`: one value per node, drawn under the maps, or `None`. `target` and the errors are those of `to_nilearn`.
- At the start `stat` is shown where the p of TFCE, else of FWE, else the q of FDR, is at or below .05. The page changes the map, the threshold and the layout, and saves the picture and the maps.
- It prints the link and opens it. In an interactive session it returns at once, and the viewer works until Python ends. In a script it waits for Ctrl+C.
- The viewer ships with the package and works offline. It listens on this computer only.

### `Results.save(path)` and `Results.load(path)`

`save` writes an `.npz` file, file format 4, with the name used as given. It holds `stat`, `rows` and whichever of the nulls, the TFCE map and the per-node draw counts exist, plus a JSON `meta` with `format`, `method`, `settings`, `seed`, `n_perm`, `df`, `n_nuisance` and `failed`. `origin` is not written.

`Results.load(path)` is a class method. The loaded result has `origin = None`, every field equals the original's, and it can be passed as `extend=`. A file that is not a saved result raises `ValueError`, and so does a file of another format than 4, naming the format found. A saved `BcaResult` is read with `BcaResult.load`. Files saved by earlier versions are not read.

## `BcaResult` and `BcaTest`

What `vol.bca` returns. Immutable, like `Results`.

| Field | Content |
|---|---|
| `shift`, `shared`, `local` | the three `BcaTest` objects, each with its own `p` and `z` |
| `settings` | `params` (the resolved TFCE settings of the local test), `c`, `radius_mm`, `stride`, `n_comp` and `lam` as used |
| `rows`, `seed`, `n_perm` | as on `Results`, shared by the three tests |
| `n_rows` | the number of rows of the data, used and left out |
| `origin` | the masker or mask image of the data, `None` for a loaded result; not saved |
| `p` | BCA's one p: `min_p_value` over the three tests |
| `q` | `{name: q}`: Benjamini–Hochberg over the three tests' own `p`, with the names `shift`, `shared`, `local` |
| `found` | the names with `q <= 0.05`, in the order shift, shared, local |

### `BcaTest`

All three tests have `stat`, `p`, `z` and `null`.

| Field | Content |
|---|---|
| `stat` | the t of the brain mean for `shift` (one number); the signed normal z per voxel for `shared` (the shared-patterns t with its `df`) and for `local` (each voxel's correlation `r` of the score with its demeaned column, as `t = r * sqrt(df / (1 - r**2))`, `df = n_used - c - 3`, or `n_used - c - 2` when the rows are each centred or z-scored so their means are not projected out; then the one-sided normal z of the Student t tail of `abs(t)` with the sign of `r`; 0 for a constant voxel) |
| `null` | `(B,)`: the per-draw statistic of the test, in draw order: the max `abs(t)` of the shift, the sum over voxels of `t**2 / df` of the shared patterns, the max TFCE over the centres of the local test; NaN for a failed draw |
| `p` | the permutation p of `null` |
| `z` | how far the observed value lies past the shuffles, as on `Fwe`; it is not the map |

On `local` only (`None` on the others):

| Field | Content |
|---|---|
| `p_fwe` | `(V,)`: the TFCE p_FWE of each voxel's block centre (against the per-draw max TFCE); 1 for a voxel in no block |
| `extent` | `(V,)` uint8: 2 where `p_fwe <= 0.05`; 1 on voxels joined to a 2 along face neighbours through voxels with `p_fwe <= 0.2`; 0 elsewhere. Every marked region holds a 2 |
| `centres` | `(n_centres,)` int64: the voxel index of each centre; entry `k` is node `k` of the maps of `centre_results` |
| `voxel_centre` | `(V,)` int64: the centre of each voxel's block, the voxels at grid indices `centre ... centre + stride - 1` per axis; `-1` for a voxel whose block centre is outside the mask |
| `centre_results` | the `Results` of the searchlight, method `"bca_local"`, with one value per centre |

`r.table()` gives one dict per test: `test` (`"shift"`, `"shared"` or `"local"`), `p`, `q`, `z`, `fwe_voxels` (voxels with `extent == 2`) and `extent_voxels` (voxels with `extent > 0`), both `None` but for the local test, and `found`.

`print(r)`:

```
BCA  brain ~ score + 3 confounds + intercept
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

`r.to_nilearn(target=None)` returns the voxel maps as images: `local_z` (`local.stat`), `shared_z` (`shared.stat`), `local_logp_max_tfce` (`-log10(local.p_fwe)`) and `local_extent`. `target` and the errors are those of `Results.to_nilearn`.

`r.view(background=None, target=None)` opens the result in the browser, as `Results.view` does. Its maps are `local.stat` with its `p_fwe`, and `shared.stat`. It starts with `local.stat` at p FWE ≤ .05 when `"local"` is in `found`, else with the whole `shared.stat`.

`r.plot(type="significant", outline=True, target=None)` returns a plotly figure of glass-brain projections. It needs plotly: `pip install neurostats[plot]`; without it, `ImportError`.

- Rows: **shared**, then **local**. The shared row colours every mask voxel with `shared.stat` when `"shared"` is in `found`, or with the shift test's `z` when only `"shift"` is. The local row colours the voxels with `extent > 0` with `local.stat`.
- `type`: `"significant"` draws the rows of the parts in `found` (none found gives one row titled "no part significant"); `"both"` draws both rows; `"shared"` or `"local"` that row. A requested row whose part is not in `found` holds the brain outline only. Each row's title gives its p.
- Each row has three panels: sagittal, coronal and axial projections. Along each ray the panel shows the value of largest `|z|`, with its sign. The grid is first reordered and flipped to RAS from the affine, so the left hemisphere is on the left.
- Colour: red for positive, blue for negative, from −5 to 5 z, white at 0, one colour bar. Grey: the brain outline. Black, with `outline=True`: the outline of `extent == 2` (local TFCE p_FWE ≤ .05), on every panel.
- `target`: as for `to_nilearn`; a loaded result needs it. Any other `type` raises `ValueError`.

`r.save(path)` writes one `.npz` file, file format 4: each test's arrays as `"{name}.{field}"` (`name` in shift, shared, local), then `centres`, `voxel_centre`, `local_z` and `extent`, and a JSON `meta` with `format`, `kind` (`"bca"`), `settings`, `seed`, `n_perm`, `n_rows` and each test's meta. `BcaResult.load(path)` reads it back with `origin = None`; the loaded result can be passed as `extend=`. `Results.load` refuses such a file.

`extend=` of `vol.bca` continues all three tests, as for a `Fit` (see "Extending a null"); a mismatch names the test, and another `radius_mm`, `stride` or `n_comp` is refused.

## `neurostats.app(*, port=0, open_browser=None)`

Opens the graphical app: choose the data, run the analysis in this Python, look at the result. [The app](app.md) describes the page and how to use it with data on a server.

```python
ns.app()
```

- `port`: the port to listen on; 0 takes a free one.
- `open_browser`: `None` opens the link when there is a screen.
- It prints its link and serves until Ctrl+C. It listens on this computer only, and the link holds a random token, without which the app runs nothing and gives out no data. Whoever has the link can run Python code as you.
- The page ships with the package, like the viewer.

## `Domain`

A `Domain` holds the adjacency graph that `tfce` and `Volume` work over. Build one
once and reuse it across statistic maps and inferences.

- `Domain.from_mask(mask, conn=6)` — `mask` is a 3-D boolean array. Builds adjacency
  over the in-mask voxels. `conn` must be `6`, `18`, or `26`; any other value raises
  `ValueError`. Sets `shape` to the mask's shape and `mask` to a copy of it, which
  enables passing `stat` in 3-D form to `tfce` (see below).
- `Domain.from_volume(shape, conn=6)` — `shape` is a 3-tuple. Builds adjacency over
  every voxel of a full volume (no mask). Same `conn` rule. Sets `shape` and an
  all-`True` `mask`.
- `Domain.from_csr(indptr, indices)` — a caller-built CSR adjacency. It must be symmetric, without self-loops or a repeated neighbour in a row; otherwise `ValueError`. `shape` and `mask` are `None`, so only the 1-D node-vector form of `tfce` applies.
- `Domain.from_adjacency(adj, n=None)` — any object with `.tocoo()` (for example a
  scipy sparse matrix). Symmetrised, self-loops dropped, duplicate edges merged,
  explicitly stored zeros are not edges. `n` defaults to the matrix's own size (it
  must then be square). `shape` and `mask` are `None`.

A `Volume` takes only a `Domain` from `from_mask` or `from_volume`. Attributes: `n_nodes`, `n_edges` (both read from the Rust core), `shape` (the 3-D
shape, or `None`), `mask` (the boolean mask array, or `None`).

## Node order

For a mask-built `Domain`, node order is C-order over the mask — the same order numpy
gives you from `stat[mask]` (`ravel` order), and the column order of a nilearn
`NiftiMasker`. A 1-D `stat` and the columns of the data of `Volume` must already be
in this order.

For 3-D input, `tfce` reads only the in-mask voxels and scatters its output back into
the full volume shape, with `0.0` outside the mask. `Volume` methods give node vectors;
`Results.to_nilearn` puts them back into images.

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


## `min_p_value(tests)`

One p for several tests of the same subjects and draws: the permutation p of the smallest of their per-draw p-values.

`tests` is a list of `res.fwe`, `res.tfce` and the `BcaTest` objects of a `BcaResult`, in any mix. Per test `k` the per-draw statistic `s_k` is its `null`, and `p_k(b) = #{b' : s_k(b') >= s_k(b)} / B`. The combined statistic of draw `b` is `m(b) = min_k p_k(b)`, and the returned p is `#{b : m(b) <= m(0)} / B`, with draw 0 the observed data. Every test saw the same draws, so this p accounts for having picked the smallest one. For one test it is that test's `p`.

```python
ns.min_p_value([res.tfce, other.fwe, bca.shared])
```

`ValueError` for an empty list; for an object that is not one of these tests (a `Results` for example); unless every test has the same `seed`, `n_perm` and `rows` (the message names the field); and when the tests mix sign flips (`one_sample`) with row permutations (every other method), which are not the same shuffles.

## `summary(results)`

One dict per `Results`, as a list: `method`, `settings`, `n_used` (rows used), `seed`, `n_perm`, `p`, and the number of nodes at or below 0.05 of `tfce.p_fwe` (`n_fwe_tfce`), of `fwe.p_fwe` (`n_fwe`) and of `fdr.q` (`n_fdr`). `p` is the `p` of `tfce` when TFCE ran, else of `fwe`, else `None`. What was not computed is `None`. `summary` takes `Results` only; `BcaResult.table()` lists the three BCA tests. No dataframe library is a dependency; a polars table is one call:

```python
import polars as pl

rs = [res_glm, res_gm, res_mt, res_gls]
print(pl.DataFrame(ns.summary(rs)))
```

## Crate behind this

`neurostats` binds the `neurostats` Rust crate through `neurostats-py/src/lib.rs`.
For the domain construction rules, the TFCE algorithm, the permutation engine, and the
crate's own RNG contract, see [`../rust/README.md`](../rust/README.md).

## Not bound yet

Surface maskers and surface images, cluster size and cluster mass inference, and GLM families other than the linear model.
