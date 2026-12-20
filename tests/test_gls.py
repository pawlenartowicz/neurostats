"""`Volume.gls` and `Volume.ridge`: the observed t against NumPy, `df`
and FDR against scipy, the default `lam`, refusals, TFCE off, the draws they
share with the other methods, and the Gram cache."""

import warnings

import numpy as np
import pytest
from test_glm import assert_same, make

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
    vol = ns.Volume(y, dom)
    method = getattr(vol, kernel)
    beh = ns.Behavior(x, confounds=conf)
    for lam in (0.5, 7.0):
        r = method(beh, lam=lam).fwe(n_perm=5)
        np.testing.assert_allclose(r.stat, numpy_t(y, x, conf, lam, kernel)[0], rtol=1e-10)
        assert r.settings["lam"] == lam and r.method == kernel
    r = method(beh).fwe(n_perm=5)
    assert r.settings["lam"] == dom.n_nodes / len(x)
    np.testing.assert_allclose(r.stat, numpy_t(y, x, conf, dom.n_nodes / len(x), kernel)[0],
                               rtol=1e-10)


@pytest.mark.parametrize("kernel", ["gls", "ridge"])
@pytest.mark.parametrize("tail", ["positive", "two_sided"])
def test_gls_q_fdr_and_df(kernel, tail):
    stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    n = len(x)
    r = getattr(ns.Volume(y, dom), kernel)(ns.Behavior(x, confounds=conf)).fwe(tail=tail, n_perm=10)
    assert r.df == n - 2 - conf.shape[1]
    assert np.all(r.stat != 0)
    t = np.abs(r.stat) if tail == "two_sided" else r.stat
    sf = stats.t.sf(t, r.df)
    p = 2 * sf if tail == "two_sided" else sf
    np.testing.assert_allclose(r.fdr.q, stats.false_discovery_control(p, method="bh"), rtol=1e-12)


def test_gls_extend_refusals():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    first = vol.gls(beh, lam=1.0).fwe(n_perm=20)
    with pytest.raises(ValueError, match="lam is 2.0 here and 1.0 in extend"):
        vol.gls(beh, lam=2.0).fwe(n_perm=40, extend=first)
    with pytest.raises(ValueError, match="extend is a result of gls, not of ridge"):
        vol.ridge(beh, lam=1.0).fwe(n_perm=40, extend=first)
    # The wiring of extend: a continued null equals one run.
    assert_same(vol.gls(beh, lam=1.0).fwe(n_perm=40, extend=first),
                vol.gls(beh, lam=1.0).fwe(n_perm=40))
    ridge = vol.ridge(beh).fwe(n_perm=20)
    assert_same(vol.ridge(beh).fwe(n_perm=40, extend=ridge), vol.ridge(beh).fwe(n_perm=40))


@pytest.mark.parametrize("lam", [0, -1, float("nan"), float("inf"), "reml", True])
def test_lam_must_be_positive(lam):
    dom, y, x, _ = make()
    vol = ns.Volume(y, dom)
    # Checked before the behaviour is read: a y of the wrong length does not
    # get that far.
    for method in (vol.gls, vol.ridge):
        with pytest.raises(ValueError, match="lam must be"):
            method(ns.Behavior(x[:3]), lam=lam)


def test_gls_tfce_off():
    dom, y, x, conf = make()
    fit = ns.Volume(y, dom).gls(ns.Behavior(x, confounds=conf))
    on = fit.tfce(seed=3, n_perm=60)
    off = fit.fwe(seed=3, n_perm=60)
    for name, a, b in (("stat", off.stat, on.stat), ("null", off.fwe.null, on.fwe.null),
                       ("p_fwe", off.fwe.p_fwe, on.fwe.p_fwe), ("q_fdr", off.fdr.q, on.fdr.q)):
        np.testing.assert_array_equal(a, b, err_msg=name)
    assert (off.df, off.n_nuisance) == (on.df, on.n_nuisance)
    assert off.tfce is None
    lam = dom.n_nodes / len(x)
    assert off.settings == {"tail": "two_sided", "tfce": False, "params": None, "c": 2, "lam": lam}
    assert off.fwe.p == off.fwe.p_fwe.min()
    for call, stored in ((fit.fwe, on), (fit.tfce, off)):
        with pytest.raises(ValueError, match="settings are not those of extend: params .*; tfce"):
            call(seed=3, n_perm=90, extend=stored)


@pytest.mark.parametrize("kernel", ["gls", "ridge"])
def test_every_n_jobs_gives_the_same_bits(kernel):
    dom, y, x, conf = make()
    fit = getattr(ns.Volume(y, dom), kernel)(ns.Behavior(x, confounds=conf))
    one = fit.tfce(n_perm=101, n_jobs=1)
    for n_jobs in (2, 3):
        assert_same(one, fit.tfce(n_perm=101, n_jobs=n_jobs))


def test_gls_shares_draws_with_glm():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    glm = vol.glm(beh).fwe(n_perm=200).fwe.null[1:]
    # Same shuffles make the per-draw maxima of different methods move together.
    for kernel in ("gls", "ridge"):
        null = getattr(vol, kernel)(beh).fwe(n_perm=200).fwe.null[1:]
        assert np.corrcoef(glm, null)[0, 1] > 0.5


def test_gram_cache_reused():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    runs = [("gls", {}, {}), ("gls", {}, {"seed": 4}), ("ridge", {"lam": 3.0}, {})]
    for kernel, fit_kw, kw in runs:
        r = getattr(vol, kernel)(beh, **fit_kw).tfce(n_perm=30, **kw)
        assert len(vol._gram) == 1
        assert_same(r, getattr(ns.Volume(y, dom), kernel)(beh, **fit_kw).tfce(n_perm=30, **kw))
    d = numpy_t(y, x, conf, 1.0, "gls")[1]
    (gram,) = vol._gram.values()
    np.testing.assert_allclose(gram, d @ d.T, rtol=1e-12, atol=1e-14)


def test_gram_cache_keyed_by_confounds_and_rows():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    x_nan = x.copy()
    x_nan[[2, 7]] = np.nan
    calls = [(x, conf), (x, conf[:, :1]), (x, None), (x_nan, conf)]
    for k, (xs, z) in enumerate(calls, start=1):
        beh = ns.Behavior(xs, confounds=z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r = vol.ridge(beh).fwe(n_perm=20)
            fresh = ns.Volume(y, dom).ridge(beh).fwe(n_perm=20)
        assert len(vol._gram) == k
        assert_same(r, fresh)
