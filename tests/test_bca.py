"""`Volume.bca` and `BcaResult`: the shift test is `mean_test`, the
combination of the three tests, the voxel maps (`local.stat`, `shared.stat`,
`local.p_fwe`, the extent map), `extend`, save and load, `summary`, the
print, the images, and the cases of failed draws, NaN rows and bad
arguments. The numbers of the two map tests are checked in
`tests/bca_oracle.rs`."""

import _thread
import threading
import time
import warnings

import numpy as np
import pytest
from test_glm import assert_same

import neurostats as ns
from neurostats import _neurostats
from neurostats.results import bca as _bca

nib = pytest.importorskip("nibabel")

SHAPE = (12, 10, 8)
AFFINE = np.array([[-2.0, 0, 0, 11], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]])
N = 30
N_PERM = 100
TESTS = ("shift", "shared", "local")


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
    return ns.Volume(y, mask_img(mask)), x, conf


@pytest.fixture(scope="module")
def r(data):
    vol, x, conf = data
    return vol.bca(ns.Behavior(x, confounds=conf), n_perm=N_PERM)


def test_bca_without_centres_raises():
    mask = np.zeros((4, 4, 4), bool)
    mask[1, 1, 1] = True
    vol = ns.Volume(np.random.default_rng(0).standard_normal((N, 1)), mask_img(mask))
    with pytest.raises(ValueError, match="no sphere centre"):
        vol.bca(ns.Behavior(np.arange(N, dtype=float)), n_perm=20)


def test_bca_needs_an_affine(data):
    vol, x, _ = data
    with pytest.raises(ValueError, match="bca needs the affine"):
        ns.Volume(vol.y, ns.Domain.from_mask(ellipsoid())).bca(ns.Behavior(x))


def test_shift_is_the_mean_test(data, r):
    vol, x, conf = data
    assert_same(r.shift._res, vol.mean_test(ns.Behavior(x, confounds=conf), n_perm=N_PERM))


def test_p_q_and_found(r):
    scipy_stats = pytest.importorskip("scipy.stats")
    assert r.p == ns.min_p_value([r.shift, r.shared, r.local])
    want = scipy_stats.false_discovery_control([getattr(r, k).p for k in TESTS])
    np.testing.assert_allclose([r.q[k] for k in TESTS], want, rtol=1e-15, atol=0)
    assert r.found == [k for k in TESTS if r.q[k] <= 0.05]
    # The parcel effect is strong: the local test finds it.
    assert "local" in r.found


def test_bca_defaults_and_settings(data, r):
    vol, _, _ = data
    s = r.settings
    assert (s["radius_mm"], s["stride"], s["n_comp"], s["c"]) == (6.0, 2, 5, 2)
    assert s["lam"] == vol.n_nodes / N
    assert s["params"] == {"weighting": "exact", "e": 0.5, "h": 2.0, "start": 0.0}
    assert r.shift._res.settings["tail"] == "two_sided"
    assert [r.shift._res.method, r.shared._res.method, r.local.centre_results.method] == [
        "mean_test", "bca_shared", "bca_local"]
    assert r.shared._res.settings == {"tail": "two_sided", "tfce": False, "params": None,
                                            "c": 2, "lam": s["lam"]}
    assert r.local.centre_results.settings == {"tail": "positive", "tfce": True, "params": s["params"],
                                         "c": 2, "radius_mm": 6.0, "stride": 2, "n_comp": 5}
    # Centres: the mask voxels with every index even, in C-order.
    coords = np.argwhere(ellipsoid())
    np.testing.assert_array_equal(r.local.centres, np.flatnonzero((coords % 2 == 0).all(axis=1)))
    assert len(r.local.centre_results.stat) == len(r.local.centres)
    # The local map is a normal z: no q_fdr, no voxel image of the centre map.
    assert r.local.centre_results.fdr is None
    with pytest.raises(ValueError, match="sphere centre"):
        r.local.centre_results.to_nilearn()
    with pytest.raises(TypeError):
        vol.bca(ns.Behavior(np.zeros(N)), block_mm=20.0)


def test_local_p_fwe_is_one_outside_blocks(r):
    coords = np.argwhere(ellipsoid())
    mask = ellipsoid()
    block = coords // 2 * 2
    outside = ~mask[tuple(block.T)]
    assert outside.sum() > 0
    assert (r.local.voxel_centre[outside] == -1).all() and (r.local.p_fwe[outside] == 1).all()
    p = r.local.centre_results.tfce.p_fwe
    at = {tuple(coords[c]): k for k, c in enumerate(r.local.centres)}
    want = [p[at[tuple(b)]] for b in block[~outside]]
    np.testing.assert_array_equal(r.local.p_fwe[~outside], want)


def test_extent_from_local_p_fwe(r):
    seeds = r.local.p_fwe <= 0.05
    assert seeds.sum() > 0
    np.testing.assert_array_equal(r.local.extent, _grown(seeds, r.local.p_fwe <= 0.2))
    parcel = parcel_of(ellipsoid())
    assert (r.local.extent[parcel] > 0).mean() > 0.8


def test_shared_stat_sign_and_df(r):
    scipy = pytest.importorskip("scipy")
    pat = r.shared._res
    assert pat.df == N - 3 - 2
    np.testing.assert_array_equal(np.sign(r.shared.stat), np.sign(pat.stat))
    want = np.sign(pat.stat) * -scipy.special.ndtri_exp(scipy.stats.t.logsf(np.abs(pat.stat), pat.df))
    np.testing.assert_allclose(r.shared.stat, want, rtol=1e-10, atol=0)
    assert np.isfinite(r.local.stat).all()


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_interrupt_during_the_setup(monkeypatch, n_jobs):
    rng = np.random.default_rng(0)
    vol = ns.Volume(rng.standard_normal((80, 16**3)), mask_img(np.ones((16, 16, 16), bool)))
    beh = ns.Behavior(rng.standard_normal(80))
    core, ticks, took = _neurostats.bca, [], []

    def timed(*args, tick):
        start = time.monotonic()
        try:
            return core(*args, tick=lambda *a: ticks.append(a))
        finally:
            took.append(time.monotonic() - start)

    monkeypatch.setattr(_neurostats, "bca", timed)
    # One draw: all but the set-up takes no time.
    vol.bca(beh, n_perm=1, n_jobs=n_jobs, radius_mm=6.0, stride=1)
    ticks.clear()

    def interrupted(*args, tick):
        threading.Timer(took[0] / 5, _thread.interrupt_main).start()
        return timed(*args, tick=tick)

    monkeypatch.setattr(_neurostats, "bca", interrupted)
    with pytest.raises(KeyboardInterrupt):
        vol.bca(beh, n_perm=1000, n_jobs=n_jobs, radius_mm=6.0, stride=1)
    assert not ticks
    assert took[1] < took[0] / 2


def test_every_n_jobs_gives_the_same_bits(data):
    vol, x, conf = data
    beh = ns.Behavior(x, confounds=conf)
    one = vol.bca(beh, n_perm=101, n_jobs=1)
    two = vol.bca(beh, n_perm=101, n_jobs=2)
    for k in TESTS:
        assert_same(getattr(one, k)._res, getattr(two, k)._res)
    np.testing.assert_array_equal(one.local.stat, two.local.stat)


def test_extend_equals_one_run(data):
    vol, x, conf = data
    beh = ns.Behavior(x, confounds=conf)
    short = vol.bca(beh, n_perm=40)
    long = vol.bca(beh, n_perm=100)
    ext = vol.bca(beh, n_perm=100, n_jobs=2, extend=short)
    for k in TESTS:
        assert_same(getattr(ext, k)._res, getattr(long, k)._res)
    np.testing.assert_array_equal(ext.local.stat, long.local.stat)
    np.testing.assert_array_equal(ext.local.extent, long.local.extent)
    with pytest.raises(ValueError, match="n_comp is 3 here and 5 in extend"):
        vol.bca(beh, n_comp=3, n_perm=100, extend=short)
    with pytest.raises(ValueError, match="extend must be a BcaResult, got Results"):
        vol.bca(beh, n_perm=100, extend=short.shift._res)


@pytest.mark.parametrize("kw, match", [
    ({"stride": 1}, "stride is 1 here and 2 in extend"),
    ({"radius_mm": 4.0}, "radius_mm is 4.0 here and 6.0 in extend"),
])
def test_extend_with_other_geometry_raises(data, kw, match):
    vol, x, conf = data
    beh = ns.Behavior(x, confounds=conf)
    short = vol.bca(beh, n_perm=40)
    with pytest.raises(ValueError, match=match):
        vol.bca(beh, n_perm=100, extend=short, **kw)


def test_save_and_load(data, r, tmp_path):
    vol, x, conf = data
    beh = ns.Behavior(x, confounds=conf)
    r.save(tmp_path / "bca.npz")
    back = ns.BcaResult.load(tmp_path / "bca.npz")
    assert back.origin is None
    for k in TESTS:
        assert_same(getattr(back, k)._res, getattr(r, k)._res)
    assert back.local._res._null_sum is None
    for name in ("settings", "seed", "n_perm", "n_rows"):
        assert getattr(back, name) == getattr(r, name), name
    np.testing.assert_array_equal(back.rows, r.rows, err_msg="rows")
    for name in ("centres", "voxel_centre", "extent", "p_fwe"):
        np.testing.assert_array_equal(getattr(back.local, name), getattr(r.local, name), err_msg=name)
    np.testing.assert_array_equal(back.local.stat, r.local.stat, err_msg="local.stat")
    np.testing.assert_array_equal(back.shared.stat, r.shared.stat, err_msg="shared.stat")
    with pytest.raises(ValueError, match="not a saved result"):
        ns.Results.load(tmp_path / "bca.npz")
    vol.glm(ns.Behavior(x)).fwe(n_perm=20).save(tmp_path / "glm.npz")
    with pytest.raises(ValueError, match="not a saved result"):
        ns.BcaResult.load(tmp_path / "glm.npz")
    ext = vol.bca(beh, n_perm=N_PERM + 20, extend=back)
    want = vol.bca(beh, n_perm=N_PERM + 20)
    for k in TESTS:
        assert_same(getattr(ext, k)._res, getattr(want, k)._res)


def test_render_matches_the_spec_layout():
    head = {"n_used": 926, "n_rows": 926, "seed": 2809, "n_perm": 5000, "c": 3, "radius_mm": 6.0,
            "stride": 2, "n_centres": 26395, "n_comp": 5, "V": 211416, "p": 0.001}
    rows = [
        {"test": "shift", "p": 0.92, "q": 0.92, "z": -1.2, "fwe_voxels": None, "extent_voxels": None,
         "found": False},
        {"test": "shared", "p": 0.002, "q": 0.003, "z": 4.6, "fwe_voxels": None, "extent_voxels": None,
         "found": True},
        {"test": "local", "p": 0.00025, "q": 0.00075, "z": 17.3, "fwe_voxels": 5486,
         "extent_voxels": 9674, "found": True},
    ]
    want = """\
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
    np.testing.assert_array_equal(np.asarray(imgs["local_z"].dataobj)[mask], r.local.stat)
    np.testing.assert_array_equal(np.asarray(imgs["shared_z"].dataobj)[mask], r.shared.stat)


def test_failed_draw_counts_in_every_test():
    mask = ellipsoid()
    y = np.random.default_rng(0).standard_normal((8, int(mask.sum())))
    x = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    conf = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=float)
    r = ns.Volume(y, mask_img(mask)).bca(ns.Behavior(x, confounds=conf), n_comp=1, n_perm=200)
    failed = [getattr(r, k)._res.failed for k in TESTS]
    assert failed[0] > 0 and failed == [failed[0]] * 3
    for k in ("shared", "local"):
        assert not np.isnan(getattr(r, k).p)


def test_nan_row_left_out_of_every_test(data):
    vol, x, conf = data
    x_nan = x.copy()
    x_nan[3] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = vol.bca(ns.Behavior(x_nan, confounds=conf), n_perm=40)
    assert [type(w.message) for w in caught] == [UserWarning]
    want = np.delete(np.arange(N), 3)
    np.testing.assert_array_equal(r.rows, want)
    for k in TESTS:
        np.testing.assert_array_equal(getattr(r, k)._res.rows, want)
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
    vol, x, conf = data
    monkeypatch.setattr(ns.Volume, "mean_test", lambda *a, **k: pytest.fail("a test ran"))
    with pytest.raises(ValueError, match=match):
        vol.bca(ns.Behavior(x, confounds=conf), n_perm=20, **kw)
