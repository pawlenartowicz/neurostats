"""`Volume.mean_test`: the t against scipy and least squares, the draws it
shares with `glm`, `extend`, and a result with no map."""

import numpy as np
import pytest
from test_glm import assert_same, make

import neurostats as ns


def mean_test(vol, y, conf=None, **kw):
    """`vol.mean_test` on a Behavior of `y` and `conf`."""
    return vol.mean_test(ns.Behavior(y, confounds=conf), **kw)


def test_mean_test_t_matches_linregress():
    stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    r = mean_test(vol, x, n_perm=10)
    fit = stats.linregress(x, vol.mean)
    assert r.stat.shape == (1,) and r.df == len(x) - 2
    np.testing.assert_allclose(r.stat[0], fit.slope / fit.stderr, rtol=1e-12)


def test_mean_test_t_with_confounds():
    dom, y, x, conf = make()
    n = len(x)
    vol = ns.Volume(y, dom)
    r = mean_test(vol, x, conf, n_perm=10)
    design = np.c_[np.ones(n), conf, x]
    beta = np.linalg.lstsq(design, vol.mean, rcond=None)[0]
    resid = vol.mean - design @ beta
    se = np.sqrt(resid @ resid / (n - design.shape[1]) * np.linalg.inv(design.T @ design)[-1, -1])
    np.testing.assert_allclose(r.stat[0], beta[-1] / se, rtol=1e-12)


def test_mean_test_shares_draws_with_glm():
    dom, y, x, conf = make()
    x_nan = x.copy()
    x_nan[4] = np.nan  # rows are left out, the same ones in every call
    vol = ns.Volume(y, dom)
    one_node = ns.Volume(vol.mean[:, None], ns.Domain.from_volume((1, 1, 1)))
    with pytest.warns(UserWarning):
        r = mean_test(vol, x_nan, conf, n_perm=200)
    with pytest.warns(UserWarning):
        want = one_node.glm(ns.Behavior(x_nan, confounds=conf)).fwe(n_perm=200)
    np.testing.assert_array_equal(r.fwe.null, want.fwe.null)
    np.testing.assert_array_equal(r.stat, want.stat)
    with pytest.warns(UserWarning):
        glm = vol.glm(ns.Behavior(x_nan, confounds=conf)).tfce(n_perm=200)
    p = ns.min_p_value([glm.tfce, r.fwe])
    assert 0 < p <= 1


def test_mean_test_extend_equals_one_run():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    long = mean_test(vol, x, conf, seed=4, n_perm=150)
    short = mean_test(vol, x, conf, seed=4, n_perm=50)
    assert_same(mean_test(vol, x, conf, seed=4, n_perm=150, extend=short), long)


def test_mean_test_has_no_map():
    dom, y, x, conf = make()
    r = mean_test(ns.Volume(y, dom), x, n_perm=50)
    with pytest.raises(ValueError, match="a mean test has no map"):
        r.to_nilearn()
    assert r.tfce is None and r._tfce_map is None and r._null_tfce is None and r._exceed is None
    assert r.fwe.p == r.fwe.p_fwe[0]
    assert r.method == "mean_test"
    assert r.settings == {"tail": "two_sided", "tfce": False, "params": None, "c": 0}
