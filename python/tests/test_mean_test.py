"""`BrainData.mean_test`: the t against scipy and least squares, the draws it
shares with `ols`, `extend`, and a result with no map."""

import numpy as np
import pytest
from test_ols import assert_same, make

import neurostats as ns


def test_mean_test_t_matches_linregress():
    stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    r = bd.mean_test(x, n_perm=10)
    fit = stats.linregress(x, bd.mean)
    assert r.t.shape == (1,) and r.df == len(x) - 2
    np.testing.assert_allclose(r.t[0], fit.slope / fit.stderr, rtol=1e-12)


def test_mean_test_t_with_confounds():
    dom, y, x, conf = make()
    n = len(x)
    bd = ns.BrainData(y, dom)
    r = bd.mean_test(x, conf, n_perm=10)
    design = np.c_[np.ones(n), conf, x]
    beta = np.linalg.lstsq(design, bd.mean, rcond=None)[0]
    resid = bd.mean - design @ beta
    se = np.sqrt(resid @ resid / (n - design.shape[1]) * np.linalg.inv(design.T @ design)[-1, -1])
    np.testing.assert_allclose(r.t[0], beta[-1] / se, rtol=1e-12)


def test_mean_test_shares_draws_with_ols():
    dom, y, x, conf = make()
    x_nan = x.copy()
    x_nan[4] = np.nan  # rows are left out, the same ones in every call
    bd = ns.BrainData(y, dom)
    one_node = ns.BrainData(bd.mean[:, None], ns.Domain.from_csr([0, 0], []))
    with pytest.warns(UserWarning):
        r = bd.mean_test(x_nan, conf, n_perm=200)
    with pytest.warns(UserWarning):
        want = one_node.ols(x_nan, conf, tfce=False, n_perm=200)
    np.testing.assert_array_equal(r.null_max_t, want.null_max_t)
    np.testing.assert_array_equal(r.t, want.t)
    with pytest.warns(UserWarning):
        p = ns.min_p_value([bd.ols(x_nan, conf, n_perm=200), r])
    assert 0 < p <= 1


def test_mean_test_extend_equals_one_run():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    long = bd.mean_test(x, conf, seed=4, n_perm=150)
    short = bd.mean_test(x, conf, seed=4, n_perm=50)
    assert_same(bd.mean_test(x, conf, seed=4, n_perm=150, extend=short), long)


def test_mean_test_has_no_map():
    dom, y, x, conf = make()
    r = ns.BrainData(y, dom).mean_test(x, n_perm=50)
    with pytest.raises(ValueError, match="a mean test has no map"):
        r.to_nilearn()
    for name in ("tfce", "p_fwe_tfce", "p_tfce", "null_max_tfce", "exceed_tfce"):
        assert getattr(r, name) is None, name
    assert r.p == r.p_fwe[0]
    assert r.method == "mean_test"
    assert r.settings == {"tail": "two_sided", "tfce": False, "params": None, "c": 0}
