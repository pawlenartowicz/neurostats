"""BCA golden for `tests/bca_oracle.rs` (shared patterns, the searchlight) and
`src/bca.rs` (`f_z`, `signed_t_z`).

Writes `tests/fixtures/bca_small.json`. Data, from `numpy.random.default_rng(2809)`:
a 12 × 10 × 8 grid at 2 mm with x = 11 − 2i; the mask is the ellipsoid
`((i − 5.5)/5.5)² + ((j − 4.5)/4.5)² + ((k − 3.5)/3.5)² ≤ 1` with 6 voxels of
`i < 6` removed (holes). n = 40 rows: `y` = unit noise + 3 shared components
(normal scores × normal voxel loadings) + `0.8·x` on the 20 voxels of `i ≥ 6`
nearest (8.5, 4.5, 3.5); `Z` has 2 columns, the first the row mean of `y` plus
noise of equal sd, the second pure noise. A second set of n = 150 rows is drawn
the same way after it.

Everything is NumPy and SciPy except the TFCE step, which is neurostats's own
`ns.tfce`, so `tfce` is neurostats's output; that TFCE is checked separately
against MNE, FSL and PALM (`tests/tfce_oracle.rs`). Centres and spheres come
from voxel coordinates times the 2 mm voxel size, not from the affine: an
independent route to `Layout::from_affine`.

With `D` the columns of `y` residualised against `[1, Z]` at unit norm and `tt`
the same for `x`:
- shared patterns: `g` the raw row mean residualised against `[1, Z]` at unit
  norm, `dg = D − g (g'D)` renormalised, `G = dg dg'`, `e, U = eigh(G)` with
  every component, `h = e / (e + lam)`, `r = (h·a) P / sqrt(Σ h a² · Σ h P²)` with
  `a = U'tt`, `P = U'dg`; `patterns_t = r sqrt(df / (1 − r²))` with
  `df = n − q − 2` (q = 3: intercept and two confounds),
  `patterns_sum = Σ r² / (1 − r²)`;
- searchlight, per set `(n, radius_mm)` = (40, 6) and (150, 4), stride 2,
  `n_comp = 5`: `D_dm`, `t_dm` the columns of `y` and `x` residualised against
  `[1, Z, row mean]` at unit norm; centres the mask voxels with all indices even
  (C-order); a centre's sphere the mask voxels within `radius_mm` (2 mm × index
  distance); `U` the left singular vectors of the sphere's `D_dm` columns
  (`numpy.linalg.svd`), the top 5 with `s² > 1e-10 s₀²`; `R² = ‖U't_dm‖²`;
  `centre_z = −ndtri_exp(f.logsf(F, 5, df2))` with
  `F = (R²/5) / ((1 − R²)/df2)`, `df2 = n − 4 − 5`; `tfce` its positive TFCE
  (exact, start 0) over `Domain.from_mask(mask[::2, ::2, ::2])`;
  `local_z` per voxel the signed `−ndtri_exp(t.logsf(|t|, df))` of
  `t = r sqrt(df / (1 − r²))`, `r = t_dm'D_dm`, `df = n − 5`;
- `f_z`: rows `[R², k, df2, z]`, z as `centre_z`; `t_z`: rows `[t, df, z]`, z
  the signed `−ndtri_exp(t.logsf(|t|, df))`.

Keys: `generator`, `numpy_version`, `scipy_version`, `dims`, `affine` (12, the
first three rows of the voxel-to-world matrix), `mask` (flat, C-order), `V`,
`n`, `y` (subject-major `n × V`, flat), `x`, `Z` (`n × 2`, row-major, flat),
`lam` (`V / n`), `patterns_t` (V), `patterns_sum`, `patterns_df`,
`searchlight` (list of sets: `n`, `radius_mm`, `stride`, `n_comp`, `y`, `x`,
`Z`, `centres` (store node ids), `sphere_sizes`, `centre_z`, `tfce`,
`local_z`), `f_z`, `t_z`.

Run from the repo root: `venv/bin/python neurostats-rs/scripts/gen_bca_golden.py [OUT]`
(default OUT is the fixture path above, relative to the repo).
"""

import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import stats
from scipy.special import ndtri_exp

import neurostats as ns

SEED = 2809
DIMS = (12, 10, 8)
N = 40
VOX_MM = 2.0
N_COMP, STRIDE = 5, 2
SETS = ((40, 6.0), (150, 4.0))


def floats(a) -> list[float]:
    # json writes each float with repr, which round-trips every f64 exactly.
    return [float(v) for v in np.asarray(a).ravel()]


def unit_resid(a, basis):
    """Columns of `a` residualised against the orthonormal `basis`, at unit norm."""
    r = a - basis @ (basis.T @ a)
    return r / np.linalg.norm(r, axis=0)


def tail_z(logsf):
    """One-sided normal z of an upper-tail p given as log p."""
    return -ndtri_exp(logsf)


def signed_t_z(t, df):
    return np.sign(t) * tail_z(stats.t.logsf(np.abs(t), df))


def f_z(r2, k, df2):
    return tail_z(stats.f.logsf((r2 / k) / ((1 - r2) / df2), k, df2))


def draw_set(rng, n, v, coords):
    """`y`, `x`, `Z` of n rows over the v mask voxels (see the module doc)."""
    x = rng.standard_normal(n)
    y = rng.standard_normal((n, v)) + rng.standard_normal((n, 3)) @ rng.standard_normal((3, v))
    dist = np.linalg.norm(coords - [8.5, 4.5, 3.5], axis=1)
    parcel = np.argsort(np.where(coords[:, 0] >= 6, dist, np.inf))[:20]
    y[:, parcel] += 0.8 * x[:, None]
    row_mean = y.mean(axis=1)
    z = np.column_stack([row_mean + row_mean.std() * rng.standard_normal(n), rng.standard_normal(n)])
    return y, x, z


def searchlight(mask, y, x, z, radius_mm):
    """The searchlight reference of one set (see the module doc)."""
    n, v = y.shape
    coords = np.argwhere(mask)
    qg = np.linalg.qr(np.column_stack([np.ones(n), z, y.mean(axis=1)]))[0]
    d = unit_resid(y, qg)
    tt = unit_resid(x[:, None], qg)[:, 0]
    centres = np.flatnonzero((coords % STRIDE == 0).all(axis=1))
    df2 = n - qg.shape[1] - N_COMP
    r2, sizes = np.empty(len(centres)), np.empty(len(centres), np.int64)
    for c, j in enumerate(centres):
        sphere = np.flatnonzero(VOX_MM * np.linalg.norm(coords - coords[j], axis=1) <= radius_mm)
        sizes[c] = len(sphere)
        u, sv, _ = np.linalg.svd(d[:, sphere], full_matrices=False)
        keep = sv[:N_COMP] ** 2 > 1e-10 * sv[0] ** 2
        r2[c] = ((u[:, :N_COMP][:, keep].T @ tt) ** 2).sum()
    centre_z = f_z(r2, N_COMP, df2)
    dom = ns.Domain.from_mask(mask[::STRIDE, ::STRIDE, ::STRIDE])
    assert dom.n_nodes == len(centres)
    tfce = ns.tfce(centre_z, dom, params="exact", tail="positive")
    r = tt @ d
    df = n - qg.shape[1] - 1
    local_z = signed_t_z(r * np.sqrt(df / (1 - r**2)), df)
    return {"n": n, "radius_mm": radius_mm, "stride": STRIDE, "n_comp": N_COMP, "y": floats(y),
            "x": floats(x), "Z": floats(z), "centres": centres.tolist(), "sphere_sizes": sizes.tolist(),
            "centre_z": floats(centre_z), "tfce": floats(tfce), "local_z": floats(local_z)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    i, j, k = np.indices(DIMS)
    mask = ((i - 5.5) / 5.5) ** 2 + ((j - 4.5) / 4.5) ** 2 + ((k - 3.5) / 3.5) ** 2 <= 1.0
    drop = rng.choice(np.flatnonzero(mask & (i < 6)), 6, replace=False)
    mask.ravel()[drop] = False
    v = int(mask.sum())
    coords = np.argwhere(mask)

    y, x, z = draw_set(rng, N, v, coords)
    row_mean = y.mean(axis=1)

    q_basis = np.linalg.qr(np.column_stack([np.ones(N), z]))[0]
    q = q_basis.shape[1]
    d = unit_resid(y, q_basis)
    tt = unit_resid(x[:, None], q_basis)[:, 0]
    lam = v / N

    g = unit_resid(row_mean[:, None], q_basis)[:, 0]
    dg = d - np.outer(g, g @ d)
    dg /= np.linalg.norm(dg, axis=0)
    e, u = np.linalg.eigh(dg @ dg.T)
    h = e / (e + lam)
    a = u.T @ tt
    pm = u.T @ dg
    r = ((h * a) @ pm) / np.sqrt((h * a**2).sum() * (h @ pm**2))
    df = N - q - 2
    patterns_t = r * np.sqrt(df / (1.0 - r**2))
    patterns_sum = float((r**2 / (1.0 - r**2)).sum())
    # Dense check of the eigen route: r is the correlation in the inner product of G (G + lam I)^-1.
    gram_p = dg @ dg.T
    m_rem = gram_p @ np.linalg.inv(gram_p + lam * np.eye(N))
    r_dense = (tt @ m_rem @ dg) / np.sqrt((tt @ m_rem @ tt) * (dg * (m_rem @ dg)).sum(axis=0))
    assert np.abs(r - r_dense).max() < 1e-10, np.abs(r - r_dense).max()

    sets = [searchlight(mask, y, x, z, SETS[0][1])]
    for n, radius in SETS[1:]:
        sets.append(searchlight(mask, *draw_set(rng, n, v, coords), radius))

    f_rows = [[r2, 5, df2, float(f_z(r2, 5, df2))] for df2 in (67.0, 180.0, 916.0) for r2 in (0.01, 0.2, 0.6)]
    t_rows = [[t, df, float(signed_t_z(t, df))] for df in (70.0, 900.0) for t in (-8.0, -2.0, 0.5, 3.0)]

    out = {
        "generator": "scripts/gen_bca_golden.py",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "dims": list(DIMS),
        "affine": [-2.0, 0.0, 0.0, 11.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
        "mask": [bool(m) for m in mask.ravel()],
        "V": v,
        "n": N,
        "y": floats(y),
        "x": floats(x),
        "Z": floats(z),
        "lam": lam,
        "patterns_t": floats(patterns_t),
        "patterns_sum": patterns_sum,
        "patterns_df": df,
        "searchlight": sets,
        "f_z": f_rows,
        "t_z": t_rows,
    }
    default = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "bca_small.json"
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}: V = {v}, centres = {len(sets[0]['centres'])}, "
          f"sphere sizes {[(min(s['sphere_sizes']), max(s['sphere_sizes'])) for s in sets]}")


if __name__ == "__main__":
    main()
