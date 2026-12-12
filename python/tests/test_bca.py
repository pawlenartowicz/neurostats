"""`BrainData.bca` and `BcaResult`: the shift test is `mean_test`, the
combination of the three tests, the voxel maps (`local_z`, `shared_z`,
`local_p_fwe`, the extent map), `extend`, save and load, `summary`, the
print, the images, and the cases of failed draws, NaN rows and bad
arguments. The numbers of the two map tests are checked in
`tests/bca_oracle.rs`."""

import warnings

import numpy as np
import pytest
from test_ols import assert_same

import neurostats as ns
from neurostats import _bca

nib = pytest.importorskip("nibabel")

SHAPE = (12, 10, 8)
AFFINE = np.array([[-2.0, 0, 0, 11], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]])
N = 30
N_PERM = 100
TESTS = ("shift", "patterns", "local")


def ellipsoid():
    """The mask of the Rust fixture: an ellipsoid with 6 voxels removed."""
    i, j, k = np.indices(SHAPE)
    mask = ((i - 5.5) / 5.5) ** 2 + ((j - 4.5) / 4.5) ** 2 + ((k - 3.5) / 3.5) ** 2 <= 1
    right = np.argwhere(mask & (i < 6))
    for c in right[:: len(right) // 6][:6]:
        mask[tuple(c)] = False
    return mask


def parcel_of(mask):
    i, j, k = np.indices(SHAPE)
    return ((i >= 7) & (i <= 9) & (j >= 3) & (j <= 6) & (k >= 2) & (k <= 5))[mask]


def scene(mask, n=N, seed=2809):
    """Brain data over `mask` with three shared components and a strong
    parcel effect of `x`; the behaviour `x` and two confounds."""
    rng = np.random.default_rng(seed)
    v = int(mask.sum())
    x = rng.standard_normal(n)
    conf = rng.standard_normal((n, 2))
    y = rng.standard_normal((n, v))
    y += rng.standard_normal((n, 3)) @ rng.standard_normal((3, v))
    y += conf @ rng.standard_normal((2, v))
    y[:, parcel_of(mask)] += 1.5 * x[:, None]
    return y, x, conf


def _grown(seeds, weak):
    """The extent rule worked out with a plain loop on the voxels of
    `ellipsoid`: 2 on the seeds, 1 on weak voxels joined to a seed through
    seed or weak face neighbours, 0 elsewhere."""
    coords = np.argwhere(ellipsoid())
    at = {tuple(c): k for k, c in enumerate(coords)}
    steps = [d for a in range(3) for d in (np.eye(3, dtype=int)[a], -np.eye(3, dtype=int)[a])]
    out = np.where(seeds, 2, 0).astype(np.uint8)
    stack = list(np.flatnonzero(seeds))
    while stack:
        c = coords[stack.pop()]
        for d in steps:
            q = at.get(tuple(c + d))
            if q is not None and out[q] == 0 and weak[q]:
                out[q] = 1
                stack.append(q)
    return out


def mask_img(mask, affine=AFFINE):
    return nib.Nifti1Image(mask.astype(np.uint8), affine)


@pytest.fixture(scope="module")
def data():
    mask = ellipsoid()
    y, x, conf = scene(mask)
    return ns.BrainData(y, mask_img(mask)), x, conf


@pytest.fixture(scope="module")
def r(data):
    bd, x, conf = data
    return bd.bca(x, conf, n_perm=N_PERM)


def test_bca_without_centres_raises():
    mask = np.zeros((4, 4, 4), bool)
    mask[1, 1, 1] = True
    bd = ns.BrainData(np.random.default_rng(0).standard_normal((N, 1)), mask_img(mask))
    with pytest.raises(ValueError, match="no sphere centre"):
        bd.bca(np.arange(N, dtype=float), n_perm=20)


def test_bca_needs_an_affine(data):
    bd, x, _ = data
    with pytest.raises(ValueError, match="bca needs the affine"):
        ns.BrainData(bd.y, ns.Domain.from_mask(ellipsoid())).bca(x)


def test_shift_is_the_mean_test(data, r):
    bd, x, conf = data
    assert_same(r.tests["shift"], bd.mean_test(x, conf, n_perm=N_PERM))


def test_p_q_and_found(r):
    scipy_stats = pytest.importorskip("scipy.stats")
    assert r.p == ns.min_p_value(list(r.tests.values()))
    want = scipy_stats.false_discovery_control([r.tests[k].p for k in TESTS])
    np.testing.assert_allclose([r.q[k] for k in TESTS], want, rtol=1e-15, atol=0)
    assert r.found == [k for k in TESTS if r.q[k] <= 0.05]
    # The parcel effect is strong: the local test finds it.
    assert "local" in r.found


def test_bca_defaults_and_settings(data, r):
    bd, _, _ = data
    s = r.settings
    assert (s["radius_mm"], s["stride"], s["n_comp"], s["c"]) == (6.0, 2, 5, 2)
    assert s["lam"] == bd.n_nodes / N
    assert s["params"] == {"weighting": "exact", "e": 0.5, "h": 2.0, "start": 0.0}
    assert r.tests["shift"].settings["tail"] == "two_sided"
    assert [r.tests[k].method for k in TESTS] == ["mean_test", "bca_patterns", "bca_local"]
    assert r.tests["patterns"].settings == {"tail": "two_sided", "tfce": False, "params": None,
                                            "c": 2, "lam": s["lam"]}
    assert r.tests["local"].settings == {"tail": "positive", "tfce": True, "params": s["params"],
                                         "c": 2, "radius_mm": 6.0, "stride": 2, "n_comp": 5}
    # Centres: the mask voxels with every index even, in C-order.
    coords = np.argwhere(ellipsoid())
    np.testing.assert_array_equal(r.centres, np.flatnonzero((coords % 2 == 0).all(axis=1)))
    assert len(r.tests["local"].t) == len(r.centres)
    # The local map is a normal z: no q_fdr, no voxel image of the centre map.
    assert r.tests["local"].q_fdr is None
    with pytest.raises(ValueError, match="sphere centre"):
        r.tests["local"].to_nilearn()
    with pytest.raises(TypeError):
        bd.bca(np.zeros(N), block_mm=20.0)


def test_local_p_fwe_is_one_outside_blocks(r):
    coords = np.argwhere(ellipsoid())
    mask = ellipsoid()
    block = coords // 2 * 2
    outside = ~mask[tuple(block.T)]
    assert outside.sum() > 0
    assert (r.voxel_centre[outside] == -1).all() and (r.local_p_fwe[outside] == 1).all()
    p = r.tests["local"].p_fwe_tfce
    at = {tuple(coords[c]): k for k, c in enumerate(r.centres)}
    want = [p[at[tuple(b)]] for b in block[~outside]]
    np.testing.assert_array_equal(r.local_p_fwe[~outside], want)


def test_extent_from_local_p_fwe(r):
    seeds = r.local_p_fwe <= 0.05
    assert seeds.sum() > 0
    np.testing.assert_array_equal(r.extent, _grown(seeds, r.local_p_fwe <= 0.2))
    parcel = parcel_of(ellipsoid())
    assert (r.extent[parcel] > 0).mean() > 0.8


def test_shared_z_sign_and_df(r):
    scipy = pytest.importorskip("scipy")
    pat = r.tests["patterns"]
    assert pat.df == N - 3 - 2
    np.testing.assert_array_equal(np.sign(r.shared_z), np.sign(pat.t))
    want = np.sign(pat.t) * -scipy.special.ndtri_exp(scipy.stats.t.logsf(np.abs(pat.t), pat.df))
    np.testing.assert_allclose(r.shared_z, want, rtol=1e-10, atol=0)
    np.testing.assert_array_equal(r.shared_z, ns._neurostats.signed_t_z(pat.t, float(pat.df)))
    assert np.isfinite(r.local_z).all()


def test_extend_equals_one_run(data):
    bd, x, conf = data
    short = bd.bca(x, conf, n_perm=40)
    long = bd.bca(x, conf, n_perm=100)
    ext = bd.bca(x, conf, n_perm=100, n_jobs=2, extend=short)
    for k in TESTS:
        assert_same(ext.tests[k], long.tests[k])
    np.testing.assert_array_equal(ext.local_z, long.local_z)
    np.testing.assert_array_equal(ext.extent, long.extent)
    with pytest.raises(ValueError, match="n_comp is 3 here and 5 in extend"):
        bd.bca(x, conf, n_comp=3, n_perm=100, extend=short)
    with pytest.raises(ValueError, match="extend must be a BcaResult, got Result"):
        bd.bca(x, conf, n_perm=100, extend=short.tests["shift"])


@pytest.mark.parametrize("kw, match", [
    ({"stride": 1}, "stride is 1 here and 2 in extend"),
    ({"radius_mm": 4.0}, "radius_mm is 4.0 here and 6.0 in extend"),
])
def test_extend_with_other_geometry_raises(data, kw, match):
    bd, x, conf = data
    short = bd.bca(x, conf, n_perm=40)
    with pytest.raises(ValueError, match=match):
        bd.bca(x, conf, n_perm=100, extend=short, **kw)


def test_save_and_load(data, r, tmp_path):
    bd, x, conf = data
    r.save(tmp_path / "bca.npz")
    back = ns.BcaResult.load(tmp_path / "bca.npz")
    assert back.origin is None
    for k in TESTS:
        assert_same(back.tests[k], r.tests[k])
    assert back.tests["local"].null_sum is None
    for name in ("settings", "seed", "n_perm", "n_rows"):
        assert getattr(back, name) == getattr(r, name), name
    for name in ("rows", "centres", "voxel_centre", "local_z", "extent", "shared_z", "local_p_fwe"):
        np.testing.assert_array_equal(getattr(back, name), getattr(r, name), err_msg=name)
    with pytest.raises(ValueError, match="not a saved result"):
        ns.Result.load(tmp_path / "bca.npz")
    bd.ols(x, n_perm=20).save(tmp_path / "ols.npz")
    with pytest.raises(ValueError, match="not a saved result"):
        ns.BcaResult.load(tmp_path / "ols.npz")
    ext = bd.bca(x, conf, n_perm=N_PERM + 20, extend=back)
    want = bd.bca(x, conf, n_perm=N_PERM + 20)
    for k in TESTS:
        assert_same(ext.tests[k], want.tests[k])


def test_summary_expands_to_three_rows(data, r):
    bd, x, conf = data
    rows = ns.summary([bd.ols(x, conf, n_perm=60), r])
    assert [row["method"] for row in rows] == ["ols", "mean_test", "bca_patterns", "bca_local"]
    assert rows[3]["n_fdr"] is None and rows[3]["n_fwe_tfce"] == int((r.tests["local"].p_fwe_tfce <= 0.05).sum())


def test_render_matches_the_spec_layout():
    head = {"n_used": 926, "n_rows": 926, "seed": 2809, "n_perm": 5000, "c": 3, "radius_mm": 6.0,
            "stride": 2, "n_centres": 26395, "n_comp": 5, "V": 211416, "p": 0.001}
    rows = [
        {"test": "shift", "p": 0.92, "q": 0.92, "z": -1.2, "fwe_voxels": None, "extent_voxels": None,
         "found": False},
        {"test": "patterns", "p": 0.002, "q": 0.003, "z": 4.6, "fwe_voxels": None, "extent_voxels": None,
         "found": True},
        {"test": "local", "p": 0.00025, "q": 0.00075, "z": 17.3, "fwe_voxels": 5486,
         "extent_voxels": 9674, "found": True},
    ]
    want = """\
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
found by: shared patterns, local"""
    assert _bca.render(head, rows).splitlines() == want.splitlines()
    none = _bca.render(head, [{**row, "found": False} for row in rows])
    assert none.splitlines()[-1] == "found by: none" and "*" not in none
    one = _bca.render({**head, "stride": 1}, rows)
    assert one.splitlines()[2] == "searchlight 6 mm · centres at every voxel (26,395) · 5 components"


def test_to_nilearn_keys(r):
    mask = ellipsoid()
    imgs = r.to_nilearn()
    assert sorted(imgs) == ["local_extent", "local_logp_max_tfce", "local_z", "shared_z"]
    for img in imgs.values():
        assert (np.asarray(img.dataobj)[~mask] == 0).all()
    assert set(np.unique(np.asarray(imgs["local_extent"].dataobj))) <= {0, 1, 2}
    np.testing.assert_array_equal(np.asarray(imgs["local_z"].dataobj)[mask], r.local_z)
    np.testing.assert_array_equal(np.asarray(imgs["shared_z"].dataobj)[mask], r.shared_z)


def test_failed_draw_counts_in_every_test():
    mask = ellipsoid()
    y = np.random.default_rng(0).standard_normal((8, int(mask.sum())))
    x = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    conf = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=float)
    r = ns.BrainData(y, mask_img(mask)).bca(x, conf, n_comp=1, n_perm=200)
    failed = [r.tests[k].failed for k in TESTS]
    assert failed[0] > 0 and failed == [failed[0]] * 3
    for k in ("patterns", "local"):
        assert not np.isnan(r.tests[k].p)


def test_nan_row_left_out_of_every_test(data):
    bd, x, conf = data
    x_nan = x.copy()
    x_nan[3] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = bd.bca(x_nan, conf, n_perm=40)
    assert [type(w.message) for w in caught] == [UserWarning]
    want = np.delete(np.arange(N), 3)
    np.testing.assert_array_equal(r.rows, want)
    for k in TESTS:
        np.testing.assert_array_equal(r.tests[k].rows, want)
    assert str(r).splitlines()[1].startswith(f"n = {N - 1} (1 left out)")


@pytest.mark.parametrize("kw, match", [
    ({"radius_mm": 0}, "radius_mm must be > 0"),
    ({"stride": 0}, "stride must be a positive integer"),
    ({"n_comp": 0}, "n_comp must be a positive integer"),
    ({"n_comp": N - 4}, "n_comp must be at most 25"),
    ({"lam": 0}, "lam must be a finite number > 0"),
    ({"extend": "x"}, "extend must be a BcaResult"),
])
def test_bad_bca_arguments(data, monkeypatch, kw, match):
    bd, x, conf = data
    monkeypatch.setattr(ns.BrainData, "mean_test", lambda *a, **k: pytest.fail("a test ran"))
    with pytest.raises(ValueError, match=match):
        bd.bca(x, conf, n_perm=20, **kw)
