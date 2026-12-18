# neurostats and nilearn

nilearn prepares the data and displays the result; `neurostats` does the inference in between. `Volume` takes nilearn's maskers and images as they are, and `Results.to_nilearn` gives the maps back as images. nilearn is not a dependency of `neurostats`: its objects are recognised by their attributes, and `import neurostats` never imports it.

## Three ways to call

```python
import numpy as np
import neurostats as ns
from nilearn.maskers import NiftiMasker

masker = NiftiMasker(mask_img="mask.nii.gz").fit()
beh = ns.Behavior(age, confounds=conf)

# 1. nilearn objects straight in
vol = ns.Volume(subject_files, masker)
res = vol.glm(beh).tfce()
out = res.to_nilearn()                        # a dict of images
out["logp_max_tfce"].to_filename("age_logp_fwe_tfce.nii.gz")

# 2. mask once, run several methods
res_age = vol.glm(beh).tfce()
res_one = vol.one_sample().tfce()

# 3. plain arrays
y = masker.transform(subject_files)           # (n_subjects, n_voxels)
dom = ns.Domain.from_mask(np.asarray(masker.mask_img_.dataobj) != 0, conn=6)
res = ns.Volume(y, dom).glm(beh).tfce()
out = res.to_nilearn(target=masker)
```

With the same seed the three forms give the same result, bit for bit.

## Objects in: `Volume`

`Volume(data, space, *, conn=None, ids=None)` masks the data once. The [API guide](api.md) has the full table; in short:

- `space` is a fitted masker, a mask image (a nibabel image) or a `Domain` built from a mask or a volume.
- `data` is whatever the masker's `transform` takes (a list of 3-D images, one 4-D image, file names), or an `(n, V)` array that is already masked.
- With a fitted masker the images go through `masker.transform`, so the masker's own settings (smoothing, standardising, resampling) apply as they do in nilearn.
- With a mask image and images, the images are masked by a `NiftiMasker` built on that mask with nilearn's defaults. This is the one step that imports nilearn.
- The `Domain` is built from the mask (`masker.mask_img_`, or the mask image) with `conn=6` unless `conn` says 18 or 26. A voxel is in the mask when its value is non-zero and finite, as in `NiftiMasker`.
- Column `j` of the masked array is node `j` of the `Domain`: C-order over the mask, which is the column order of `NiftiMasker.transform`.

`Volume.y`, `.domain` and `.origin` hold the array, the `Domain` and the masker or mask image that was given. Every `Results` of a `Fit` keeps the origin.

`masker.transform` returns the whole `(n, V)` array in memory, and the engine's float64 copy of the rows it uses comes on top. When that is too much, mask once, save the array with `np.save`, and pass `np.load(path, mmap_mode="r")` as `data` with the same masker: a float32 or float64 memory map is read in place.

## Images out: `Results.to_nilearn`

`res.to_nilearn()` returns a dict of images with the keys of nilearn's `non_parametric_inference`: `"t"`, `"logp_max_t"` (`-log10(res.fwe.p_fwe)`), `"logq_fdr"` (`-log10(res.fdr.q)`) and, when TFCE ran, `"tfce"` and `"logp_max_tfce"` (`-log10(res.tfce.p_fwe)`). A map that was not computed is left out: after `fit.fdr()` there is no `"logp_max_t"`. Every image is 0 outside the mask. The p-maps are exported as `-log10(p)`, the form of nilearn's `logp_max_tfce`, so that 0 outside the mask reads as `p = 1`.

- The maps go back through `res.origin`: `masker.inverse_transform` for a masker; for a mask image, an image of the same class on the mask's affine and a copy of its header, with the data type set to float64.
- `res.to_nilearn(target=masker_or_mask_image)` exports through `target` instead. It is needed when the result has no origin: when `space` was a `Domain`, and for a result read with `Results.load`, which does not store the origin.
- A `mean_test` result has no map and raises `ValueError`, and so does `BcaResult.local.centre_results`, whose maps hold one value per sphere centre.

`BcaResult.to_nilearn(target=None)` returns BCA's voxel maps: `"local_z"`, `"shared_z"`, `"local_logp_max_tfce"` (`-log10` of `local.p_fwe`, the TFCE p_FWE of each voxel's searchlight centre) and `"local_extent"` (0, 1 or 2). `target` works as above.

The images are ordinary nibabel images: save them with `to_filename`, or hand them to nilearn's plotting functions.

## The `"nilearn"` preset

`neurostats.tfce(stat, domain, params="nilearn")` computes the TFCE values of nilearn's
`calculate_tfce` under its default `dh="auto"`:

- 100 thresholds in equal steps from 0 up to and including the map's own maximum,
  rebuilt for every map;
- a voxel belongs to a threshold when its value is `>=` the threshold;
- each cluster adds `size**E * h**H` at each threshold, with no step factor;
- `E = 0.5` and `H = 2`. The dict form `{"weighting": "nilearn", "e": ..., "h": ...}`
  sets other exponents.

The tails map to nilearn's `two_sided_test`:

| `tail` | nilearn call |
|---|---|
| `"two_sided"` | `calculate_tfce(..., two_sided_test=True)` |
| `"positive"` | `calculate_tfce(..., two_sided_test=False)` |
| `"negative"` | `calculate_tfce(...)` on the negated map with `two_sided_test=False` |

In the two-sided case both signs share one threshold grid, built from the largest
absolute value, and the output is signed, as in nilearn.

Connectivity: `conn=6`, `18` and `26` are scipy's
`generate_binary_structure(3, 1)`, `(3, 2)` and `(3, 3)`. nilearn's `permuted_ols` uses
the first, which is the default `conn=6`.

## `Volume.glm` and `permuted_ols`

`vol.glm(ns.Behavior(x, confounds=c)).tfce(params="nilearn")` fits the model of nilearn's `permuted_ols(x, y, c, model_intercept=True, masker=masker, tfce=True)` and uses the same t statistic. The permutation scheme differs: nilearn 0.14.1 `permuted_ols` shuffles the rows of the tested regressor and the confounds together, while `glm` shuffles the part of `x` outside the confounds and projects it off them again. Without confounds both give the same t for the same shuffle, so for a tested regressor the p-values are compared with nilearn only without confounds. `vol.one_sample(ns.Behavior(confounds=c))` is `permuted_ols` with a column of ones as the tested variable: the signs are flipped.

| nilearn `permuted_ols` | `neurostats` |
|---|---|
| `tested_vars`, one column | `vol.glm(ns.Behavior(y))`, a 1-D score |
| `tested_vars`, `k` columns | `vol.glm(ns.Behavior(Y))`, a list of `k` `Results` after inference; the other columns are not confounds of a column, as in nilearn |
| a constant `tested_vars` column | `vol.one_sample()` |
| `non_parametric_inference(design_matrix, second_level_contrast)` | the recipe below |
| `confounding_vars` | `confounds` of the `Behavior` |
| `model_intercept=True` | always: with a tested regressor the intercept is in the model |
| `two_sided_test=True` | `tail="two_sided"` in `.tfce()` or `.fwe()` |
| `two_sided_test=False` | `tail="positive"` |
| the negated regressor with `two_sided_test=False` | `tail="negative"` |
| `masker` | the same masker as `space` of the `Volume`; `conn` is 6 unless given |
| `n_perm=B - 1` | `n_perm=B` in `.tfce()`: the unpermuted data count as one draw |
| `random_state` | `seed` in `.tfce()`; the draws themselves are not nilearn's |
| output `t` | `res.stat`, as `to_nilearn()["t"]` |
| output `tfce` | `res.tfce.map`, as `to_nilearn()["tfce"]` |
| output `logp_max_tfce` | `-log10(res.tfce.p_fwe)`, as `to_nilearn()["logp_max_tfce"]` |
| output `logp_max_t` | `-log10(res.fwe.p_fwe)`, as `to_nilearn()["logp_max_t"]` |

The t map and the TFCE map agree to a relative tolerance of 1e-10. The p-values come from different random draws, so two runs agree only as two Monte Carlo runs do: for `B` draws each, `|p - p'| <= 4 * sqrt(m * (1 - m) * 2 / B) + 1 / B` with `m = (p + p') / 2`.

## Design matrix and contrast

nilearn's `non_parametric_inference(design_matrix, second_level_contrast)` tests `X @ c` and takes the columns with weight 0 as confounds (`glm/second_level/second_level.py:1253`–`:1268`, 0.14.1). The recipe does the same.

```python
X = design.to_numpy().astype(float)        # (n, p): a polars DataFrame or a nilearn design matrix
c = np.asarray(contrast, dtype=float)      # one weight per column of X
tested = X @ c
keep = (c == 0) & (np.ptp(X, axis=0) > 0)  # confounds: weight 0 and not constant
confounds = X[:, keep] if keep.any() else None
if np.ptp(tested) == 0:                    # X @ c is constant: the intercept is tested
    fit = vol.one_sample(ns.Behavior(confounds=confounds) if confounds is not None else None)
    r = fit.tfce(tail="positive" if tested[0] > 0 else "negative")  # t has the sign of mean, not of X @ c
else:
    r = vol.glm(ns.Behavior(tested, confounds=confounds)).tfce(tail="positive")
```

- `tail="positive"` is nilearn's default `two_sided_test=False` (`second_level.py:1015`); `tail="two_sided"` is `two_sided_test=True`. neurostats's own default is `"two_sided"`.
- Constant columns of `X` are left out of the confounds: the intercept is always in the model (nilearn's `model_intercept=True`, `second_level.py:1013`; there is no `False`).
- A constant `tested` with a negative value is the intercept with `"positive"` and `"negative"` swapped; `t` changes sign.
- A string contrast becomes a vector with nilearn's `expression_to_contrast_vector(expression, columns)` (`glm/contrasts.py:289`).
- `n_perm=B` here is `n_perm=B - 1` there, as for `glm`.

### What matches nilearn, and what does not

- **Maps.** `t` and, under `params="nilearn"`, `tfce` are nilearn's. A short run gave `t` within a relative 1.1e-14 of `permuted_ols` on the same split, for four designs.
- **Null.** neurostats always shuffles rows when a regressor is tested. nilearn flips signs when the confounds hold one constant column (see Differences below). In that case the two nulls come from different families of draws, and the p-values are not compared. With no constant confound column, nilearn also shuffles rows, and the p-values agree as two Monte Carlo runs do (the band above).
- **Model.** The split is nilearn's model, `brain ~ X c + X[:, c == 0] + 1` (`second_level.py:1254`, `:1257`–`:1268`). It gives the contrast t of the full design `X` only when its null model is the full design's null model: `[1, X[:, c == 0]]` spans the same space as `X N`, with `N = scipy.linalg.null_space(c[None, :])` and `X` holding a column of ones (append one, and a 0 to `c`, if it has none). As code: `r(np.c_[Z1, X @ N]) == r(X @ N) == r(Z1)`, with `Z1 = np.c_[np.ones(n), X[:, c == 0]]` and `r = np.linalg.matrix_rank`. A short run on six designs: the check passed and the t matched the full-design t (rel ≤ 5e-15) for `c = [1, −1, 0]` on three group columns, for `[0, 1, 0]` on `[1, age, a]`, and for `[1]` on `[age]`. The check failed and the t differed for `[1, −0.5, −0.5]` on three group columns (32 % relative), `[0, 1, 1]` on `[1, age, sex]` (a factor of about 150) and `[1, 1]` on `[1, age]` (a factor of about 16). A simpler test, `rank([1, X c, X[:, c == 0]]) == rank([1, X])`, passes the last design and is not enough.

## How this is checked

`tests/test_tfce_parity.py` compares `tfce` and `calculate_tfce` on 1000
random maps and masks, each checked under the three tails (the three connectivities,
three pairs of exponents). The values agree to a relative tolerance of 1e-12.

`tests/test_glm.py::test_matches_nilearn_permuted_ols` compares `Volume.glm` and `Volume.one_sample` with `permuted_ols` on five small data sets: a tested regressor and the intercept, with and without confounds, the three tails. It checks the t map, the TFCE map and, within the band above, `tfce.p_fwe` and `fwe.p_fwe`; the p-values are not compared for a tested regressor with confounds, where the two shuffle schemes differ. `tests/test_glm.py::test_two_columns_match_nilearn_permuted_ols` compares each column of `vol.glm` on a two-column score with `permuted_ols` on a two-column `tested_vars`: the t map, the TFCE map and the two p-values per column.

`tests/test_glm.py::test_design_matrix_recipe_matches_nilearn` runs nilearn's `non_parametric_inference` on a design matrix and compares the recipe: two group columns with `c = [1, -1]`, the same with an intercept column and `c = [1, 1, 0]`, `[age, sex, intercept]` with `c = [1, 0, 0]`, and `[intercept, age]` with `c = [1, 0]` and `c = [-1, 0]`. `t` and `tfce` at 1e-10 in every case; `fwe.p_fwe` and `tfce.p_fwe` within the band, except for `[age, sex, intercept]`, where nilearn flips signs.

`tests/test_io.py` checks `Volume` and `Results.to_nilearn` against a `NiftiMasker`: the masked array equals `masker.transform(images)` for a list of 3-D images, a 4-D image and file names; every exported image equals `masker.inverse_transform(map)`; and the result is the same from images and from the masked array with a `Domain`. `tests/test_without_nilearn.py` runs the array paths, and a masker recognised by its attributes, in an interpreter where nilearn cannot be imported.

The tests run against the nilearn installed in the test environment; the rules were
read from nilearn 0.14.1.

## Differences

- There is no cluster size or cluster mass inference (nilearn's `threshold`).
- A NaN or infinite value inside the domain raises `ValueError`. nilearn computes with
  it.
- Everything is float64. nilearn builds its threshold grid in the dtype of the input, so
  a float32 map can put a voxel on the other side of a threshold there.
- `import neurostats` never imports nilearn, and nilearn is not a dependency.
- Surface maskers and surface images are not taken.
- With exactly one constant column among the confounds, nilearn flips signs instead of shuffling rows, when the tested column is not constant (`mass_univariate/permuted_least_squares.py:672`–`:673`; the flips are at `:192`–`:195`, the row shuffles at `:203`–`:206`). `make_second_level_design_matrix` adds an `"intercept"` column (`glm/first_level/design_matrix.py:523`, `:532`), so nilearn's usual second-level design gets sign flips of the data. neurostats always shuffles rows when a regressor is tested, so the p-values of that case are not compared.
