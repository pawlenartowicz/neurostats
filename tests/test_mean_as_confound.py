"""`mean_as_confound` on `glm`, `gls` and `ridge`: the observed map against
least squares, nilearn and NumPy; `Results.mean` against `mean_test`; the
settings; and the refusals. The draws are checked in the Rust crate
(`tests/ols_oracle.rs::mean_last_draws_match_per_draw_fits`)."""

import numpy as np
import pytest
from test_glm import assert_same, make
from test_gls import numpy_t

import neurostats as ns


def lstsq_t(y, x, nuisance):
    """The t of `x` in the least-squares fit of every column of `y` on
    `[x, nuisance, 1]`."""
    n = len(x)
    design = np.c_[x, nuisance, np.ones(n)]
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    df = n - design.shape[1]
    var = (resid**2).sum(axis=0) / df * np.linalg.inv(design.T @ design)[0, 0]
    return beta[0] / np.sqrt(var)


def test_observed_map_is_the_fit_with_the_mean_as_a_column():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    fit = vol.glm(ns.Behavior(x, confounds=conf), mean_as_confound=True)
    np.testing.assert_allclose(fit.stat, lstsq_t(y, x, np.c_[conf, vol.mean]), rtol=1e-10)
    assert fit.df == len(x) - conf.shape[1] - 3

    pytest.importorskip("nilearn")
    from nilearn.mass_univariate import permuted_ols

    out = permuted_ols(x[:, None], y, np.c_[conf, vol.mean], model_intercept=True, n_perm=0,
                       output_type="dict", verbose=0)
    np.testing.assert_allclose(fit.stat, out["t"][0], rtol=1e-10)


@pytest.mark.parametrize("kernel", ("gls", "ridge"))
def test_gls_and_ridge_observed_maps_project_the_mean_out(kernel):
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    fit = getattr(vol, kernel)(ns.Behavior(x, confounds=conf), lam=3.0, mean_as_confound=True)
    want, _ = numpy_t(y, x, np.c_[conf, vol.mean], 3.0, kernel)
    np.testing.assert_allclose(fit.stat, want, rtol=1e-10)
    assert fit.df == len(x) - conf.shape[1] - 3


@pytest.mark.parametrize("inference", ("tfce", "fwe", "fdr"))
def test_mean_is_the_mean_test_on_the_same_draws(inference):
    dom, y, x, conf = make()
    x = x.copy()
    x[3] = np.nan  # the mean test leaves out the same rows
    vol = ns.Volume(y, dom)
    b = ns.Behavior(x, confounds=conf)
    kw = {} if inference == "fdr" else dict(n_perm=60, seed=5)
    with pytest.warns(UserWarning):
        res = getattr(vol.glm(b, mean_as_confound=True), inference)(tail="positive", **kw)
    assert res.settings["mean_as_confound"] is True
    if inference == "fdr":
        # No shuffles: the parametric test of the mean alone.
        used = ~np.isnan(x)
        want_t = lstsq_t(vol.mean[used], x[used], conf[used])
        np.testing.assert_allclose(res.mean.stat, [want_t], rtol=1e-12)
        assert res.mean.seed is None and res.mean.fdr.q.shape == (1,)
        return
    with pytest.warns(UserWarning):
        want = vol.mean_test(b, tail="positive", **kw)
    for name in ("stat", "rows", "_null_t"):
        np.testing.assert_array_equal(getattr(res.mean, name), getattr(want, name), err_msg=name)
    assert res.mean.settings == want.settings and res.mean.seed == want.seed
    if inference == "tfce":
        assert 0 < ns.min_p_value([res.tfce, res.mean.fwe]) <= 1
        assert "p mean = " in str(res).splitlines()[1]


def test_extend_equals_one_run():
    dom, y, x, conf = make()
    fit = ns.Volume(y, dom).glm(ns.Behavior(x, confounds=conf), mean_as_confound=True)
    long = fit.tfce(n_perm=90, seed=4)
    ext = fit.tfce(n_perm=90, seed=4, extend=fit.tfce(n_perm=40, seed=4))
    assert_same(ext, long)
    assert_same(ext.mean, long.mean)


@pytest.mark.parametrize("method", ("glm", "gls"))
def test_a_left_out_row_warns_once_at_the_caller(method):
    dom, y, x, conf = make()
    x = x.copy()
    x[3] = np.nan
    vol = ns.Volume(y, dom)
    with pytest.warns(UserWarning) as record:
        getattr(vol, method)(ns.Behavior(x, confounds=conf), mean_as_confound=True)
    assert [w.filename for w in record] == [__file__]


def test_off_changes_nothing():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    b = ns.Behavior(x, confounds=conf)
    for method in ("glm", "gls", "ridge"):
        res = getattr(vol, method)(b, mean_as_confound=False).fwe(n_perm=20)
        assert "mean_as_confound" not in res.settings and res.mean is None, method
        assert "p mean" not in str(res), method


def test_refusals():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    in_span = ns.Behavior(x, confounds=np.c_[conf, 2 * vol.mean + 1])
    for method in ("glm", "gls", "ridge"):
        with pytest.raises(ValueError, match="brain mean lies in the span"):
            getattr(vol, method)(in_span, mean_as_confound=True)
    # Rows each centred: their means are rounding noise, not a direction.
    centred = ns.Volume(y - y.mean(axis=1, keepdims=True), dom)
    with pytest.raises(ValueError, match="brain mean lies in the span"):
        centred.glm(ns.Behavior(x), mean_as_confound=True)
    with pytest.raises(ValueError, match="takes one score"):
        vol.glm(ns.Behavior(np.c_[x, x**2]), mean_as_confound=True)
    with pytest.raises(ValueError, match="True or False"):
        vol.glm(ns.Behavior(x), mean_as_confound=1)
