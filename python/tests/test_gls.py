"""`BrainData.gls` and `BrainData.ridge`: the observed t against NumPy, `df`
and FDR against scipy, the default `lam`, refusals, TFCE off, the draws they
share with the other methods, and the Gram cache."""

import warnings

import numpy as np
import pytest
from test_ols import assert_same, make

import neurostats as ns


def numpy_t(y, x, conf, lam, kernel):
    """The observed GLS or ridge t written out with NumPy: residualise and
    unit-scale every node against `[1, conf]`, `G = D D'`,
    `M = inv(G + lam I)`, `e` the residualised `x`."""
    n = len(x)
    q = np.ones((n, 1)) if conf is None else np.c_[np.ones(n), conf]
    resid = lambda a: a - q @ np.linalg.lstsq(q, a, rcond=None)[0]  # noqa: E731
    d = resid(y)
    d /= np.linalg.norm(d, axis=0)
    e = resid(x)
    m = np.linalg.inv(d @ d.T + lam * np.eye(n))
    md = m @ d
    num = e @ md
    if kernel == "gls":
        r = num / np.sqrt((e @ m @ e) * (d * md).sum(axis=0))
    else:
        r = num / (np.linalg.norm(e) * np.linalg.norm(md, axis=0))
    df = n - q.shape[1] - 1
    return r * np.sqrt(df / (1 - r**2)), d


@pytest.mark.parametrize("kernel", ["gls", "ridge"])
@pytest.mark.parametrize("with_conf", [False, True])
def test_gls_ridge_observed_t_matches_numpy(kernel, with_conf):
    dom, y, x, conf = make()
    conf = conf if with_conf else None
    bd = ns.BrainData(y, dom)
    method = getattr(bd, kernel)
    for lam in (0.5, 7.0):
        r = method(x, conf, lam=lam, tfce=False, n_perm=5)
        np.testing.assert_allclose(r.t, numpy_t(y, x, conf, lam, kernel)[0], rtol=1e-10)
        assert r.settings["lam"] == lam and r.method == kernel
    r = method(x, conf, tfce=False, n_perm=5)
    assert r.settings["lam"] == dom.n_nodes / len(x)
    np.testing.assert_allclose(r.t, numpy_t(y, x, conf, dom.n_nodes / len(x), kernel)[0],
                               rtol=1e-10)


@pytest.mark.parametrize("kernel", ["gls", "ridge"])
@pytest.mark.parametrize("tail", ["positive", "two_sided"])
def test_gls_q_fdr_and_df(kernel, tail):
    stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    n = len(x)
    r = getattr(ns.BrainData(y, dom), kernel)(x, conf, tfce=False, tail=tail, n_perm=10)
    assert r.df == n - 2 - conf.shape[1]
    assert np.all(r.t != 0)
    t = np.abs(r.t) if tail == "two_sided" else r.t
    sf = stats.t.sf(t, r.df)
    p = 2 * sf if tail == "two_sided" else sf
    np.testing.assert_allclose(r.q_fdr, stats.false_discovery_control(p, method="bh"), rtol=1e-12)


def test_gls_extend_refusals():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    first = bd.gls(x, conf, lam=1.0, n_perm=20)
    with pytest.raises(ValueError, match="lam is 2.0 here and 1.0 in extend"):
        bd.gls(x, conf, lam=2.0, n_perm=40, extend=first)
    with pytest.raises(ValueError, match="extend is a result of gls, not of ridge"):
        bd.ridge(x, conf, lam=1.0, n_perm=40, extend=first)
    # The wiring of extend: a continued null equals one run.
    assert_same(bd.gls(x, conf, lam=1.0, n_perm=40, extend=first),
                bd.gls(x, conf, lam=1.0, n_perm=40))
    ridge = bd.ridge(x, conf, n_perm=20)
    assert_same(bd.ridge(x, conf, n_perm=40, extend=ridge), bd.ridge(x, conf, n_perm=40))


@pytest.mark.parametrize("lam", [0, -1, float("nan"), float("inf"), "reml", True])
def test_lam_must_be_positive(lam):
    dom, y, x, _ = make()
    bd = ns.BrainData(y, dom)
    # Checked before the behaviour is read: a y of the wrong length does not
    # get that far.
    for method in (bd.gls, bd.ridge):
        with pytest.raises(ValueError, match="lam must be"):
            method(x[:3], lam=lam)


def test_gls_tfce_off():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    on = bd.gls(x, conf, seed=3, n_perm=60)
    off = bd.gls(x, conf, tfce=False, params="bogus", seed=3, n_perm=60)
    for name in ("t", "null_max_t", "p_fwe", "q_fdr"):
        np.testing.assert_array_equal(getattr(off, name), getattr(on, name), err_msg=name)
    assert (off.df, off.q) == (on.df, on.q)
    for name in ("tfce", "p_fwe_tfce", "p_tfce", "null_max_tfce", "exceed_tfce"):
        assert getattr(off, name) is None, name
    lam = dom.n_nodes / len(x)
    assert off.settings == {"tail": "two_sided", "tfce": False, "params": None, "c": 2, "lam": lam}
    assert off.p == off.p_fwe.min()
    for tfce, stored in ((False, on), (True, off)):
        with pytest.raises(ValueError, match="settings are not those of extend: params .*; tfce"):
            bd.gls(x, conf, tfce=tfce, seed=3, n_perm=90, extend=stored)


def test_gls_shares_draws_with_ols():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    rs = [bd.ols(x, conf, n_perm=50), bd.gls(x, conf, n_perm=50), bd.ridge(x, conf, n_perm=50),
          bd.mean_test(x, conf, n_perm=50)]
    p = ns.min_p_value(rs)
    assert min(r.p for r in rs) <= p <= 1


def test_gram_cache_reused():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    runs = [("gls", {}), ("gls", {"seed": 4}), ("ridge", {"lam": 3.0})]
    for kernel, kw in runs:
        r = getattr(bd, kernel)(x, conf, n_perm=30, **kw)
        assert len(bd._gram) == 1
        assert_same(r, getattr(ns.BrainData(y, dom), kernel)(x, conf, n_perm=30, **kw))
    d = numpy_t(y, x, conf, 1.0, "gls")[1]
    (gram,) = bd._gram.values()
    np.testing.assert_allclose(gram, d @ d.T, rtol=1e-12, atol=1e-14)


def test_gram_cache_keyed_by_confounds_and_rows():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    x_nan = x.copy()
    x_nan[[2, 7]] = np.nan
    calls = [(x, conf), (x, conf[:, :1]), (x, None), (x_nan, conf)]
    for k, (xs, z) in enumerate(calls, start=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r = bd.ridge(xs, z, tfce=False, n_perm=20)
            fresh = ns.BrainData(y, dom).ridge(xs, z, tfce=False, n_perm=20)
        assert len(bd._gram) == k
        assert_same(r, fresh)
