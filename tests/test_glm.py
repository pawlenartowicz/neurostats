"""`Volume.glm` and `Volume.one_sample`: the result against its stated
rules, parity with nilearn `permuted_ols`, FDR against scipy, `df`, TFCE off,
the GM-adjusted recipe, `n_jobs`, `extend`, the source layouts, the rows left
out for a NaN and the error paths."""

import numpy as np
import pytest

import neurostats as ns

TAILS = ("positive", "negative", "two_sided")
STORED = ("stat", "_tfce_map", "_null_t", "_null_tfce", "_exceed", "_null_sum", "rows")


def make(seed=0, n=20, shape=(5, 4, 3), n_conf=2):
    """A domain, brain data with an effect of `x` and of the confounds in the
    first nodes, the behaviour `x` and the confounds."""
    rng = np.random.default_rng(seed)
    dom = ns.Domain.from_volume(shape)
    x = rng.standard_normal(n)
    conf = rng.standard_normal((n, n_conf))
    y = rng.standard_normal((n, dom.n_nodes))
    y[:, :8] += 0.8 * x[:, None] + 0.5
    y += conf @ rng.standard_normal((n_conf, dom.n_nodes))
    return dom, y, x, conf


def assert_same(a, b):
    """Two results with the same bits in every stored array and the same
    settings."""
    for name in STORED:
        u, v = getattr(a, name), getattr(b, name)
        assert (u is None) == (v is None), name
        if u is not None:
            np.testing.assert_array_equal(u, v, err_msg=name)
    keys = ("method", "settings", "seed", "n_perm", "df", "n_nuisance", "failed")
    assert [getattr(a, k) for k in keys] == [getattr(b, k) for k in keys]


def run_glm(vol, y, conf=None, *, tfce=True, **kw):
    """`vol.glm` on a Behavior of `y` and `conf`, then `tfce()` or `fwe()`;
    `params` is a TFCE setting, so it is dropped without TFCE."""
    fit = vol.glm(ns.Behavior(y, confounds=conf))
    if tfce:
        return fit.tfce(**kw)
    kw.pop("params", None)
    return fit.fwe(**kw)


def one_sample(vol, conf=None, *, tfce=True, **kw):
    """`vol.one_sample` on a Behavior of `conf`, then `tfce()` or `fwe()`."""
    fit = vol.one_sample(None if conf is None else ns.Behavior(confounds=conf))
    if tfce:
        return fit.tfce(**kw)
    kw.pop("params", None)
    return fit.fwe(**kw)


def tail_quantity(t, tail):
    """The tested quantity of a t map under `tail`."""
    return {"positive": t, "negative": -t, "two_sided": np.abs(t)}[tail]


# --- the statistic and the result ------------------------------------------


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("params", ["exact", {"weighting": "mne", "start": 0.0, "step": 0.3}])
def test_result_follows_the_stated_rules(tail, params):
    dom, y, x, conf = make()
    b = 120
    r = run_glm(ns.Volume(y, dom), x, conf, params=params, tail=tail, seed=5, n_perm=b)
    assert (r.method, r.n_perm, r.seed, r.origin) == ("glm", b, 5, None)
    resolved = ({"weighting": "exact", "e": 0.5, "h": 2.0, "start": 0.0} if params == "exact"
                else {"weighting": "mne", "e": 0.5, "h": 2.0, "start": 0.0, "step": 0.3})
    assert r.settings == {"tail": tail, "tfce": True, "params": resolved, "c": 2}
    np.testing.assert_array_equal(r.rows, np.arange(20))
    for a in (r.stat, r.tfce.map, r.fwe.p_fwe, r.tfce.p_fwe, r.tfce.p_unc, r.fdr.q):
        assert a.shape == (dom.n_nodes,) and a.dtype == np.float64
    assert r.fwe.null.shape == r.tfce.null.shape == (b,)
    # tfce is the plain TFCE of t under the same tail and settings.
    np.testing.assert_array_equal(r.tfce.map, ns.tfce(r.stat, dom, params=params, tail=tail))
    # The tested quantities, the nulls in draw order and the counting rules.
    big_t = np.abs(r.tfce.map) if tail == "two_sided" else r.tfce.map
    small_t = tail_quantity(r.stat, tail)
    assert r.tfce.null[0] == big_t.max() and r.fwe.null[0] == small_t.max()  # draw 0 is the data
    np.testing.assert_array_equal(r.tfce.p_fwe, (r.tfce.null[None, :] >= big_t[:, None]).sum(axis=1) / b)
    np.testing.assert_array_equal(r.fwe.p_fwe, (r.fwe.null[None, :] >= small_t[:, None]).sum(axis=1) / b)
    counts = r.tfce.p_unc * b
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)
    assert np.all(r.tfce.p_unc >= 1 / b) and np.all(r.tfce.p_unc <= r.tfce.p_fwe)
    assert r.tfce.p == r.tfce.p_fwe.min()


@pytest.mark.parametrize("tail", TAILS)
def test_q_fdr_matches_scipy(tail):
    stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    r = run_glm(ns.Volume(y, dom), x, conf, tfce=False, tail=tail, n_perm=10)
    assert np.all(r.stat != 0)
    sf = stats.t.sf(tail_quantity(r.stat, tail), r.df)
    p = 2 * sf if tail == "two_sided" else sf
    np.testing.assert_allclose(r.fdr.q, stats.false_discovery_control(p, method="bh"), rtol=1e-12)


def test_df_is_n_minus_rank():
    dom, y, x, conf = make()
    n = len(x)
    vol = ns.Volume(y, dom)
    # A constant column and a combination of earlier ones are dropped.
    z = np.c_[conf, np.ones(n), conf[:, 0] - conf[:, 1]]
    r = run_glm(vol, x, z, tfce=False, n_perm=10)
    assert r.df == n - np.linalg.matrix_rank(np.c_[np.ones(n), z, x]) == n - 4
    z = np.c_[conf, conf[:, 0] + 2 * conf[:, 1]]
    r = one_sample(vol, z, tfce=False, n_perm=10)
    assert r.df == n - np.linalg.matrix_rank(np.c_[np.ones(n), z]) == n - 3
    assert run_glm(vol, x, n_perm=10, tfce=False).df == n - 2


@pytest.mark.parametrize("preset", ["fsl", "palm"])
def test_fsl_and_palm_presets_run_in_glm(preset):
    # TFCE changes with the preset, the t map does not.
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    r = run_glm(vol, x, conf, params=preset, seed=5, n_perm=60)
    np.testing.assert_array_equal(r.stat, run_glm(vol, x, conf, params="exact", seed=5, n_perm=60).stat)
    np.testing.assert_array_equal(r.tfce.map, ns.tfce(r.stat, dom, params=preset))
    assert r.settings["params"] == {"weighting": preset, "e": 0.5, "h": 2.0}


def test_tfce_off():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    on = run_glm(vol, x, conf, seed=3, n_perm=60)
    off = run_glm(vol, x, conf, tfce=False, seed=3, n_perm=60)
    np.testing.assert_array_equal(off.stat, on.stat)
    for name in ("null", "p_fwe"):
        np.testing.assert_array_equal(getattr(off.fwe, name), getattr(on.fwe, name), err_msg=name)
    np.testing.assert_array_equal(off.fdr.q, on.fdr.q)
    assert (off.df, off.n_nuisance) == (on.df, on.n_nuisance)
    assert off.tfce is None and off._tfce_map is None and off._null_tfce is None and off._exceed is None
    assert off.settings == {"tail": "two_sided", "tfce": False, "params": None, "c": 2}
    assert off.fwe.p == off.fwe.p_fwe.min()
    for tfce, stored in ((False, on), (True, off)):
        with pytest.raises(ValueError, match="settings are not those of extend: params .*; tfce"):
            run_glm(vol, x, conf, tfce=tfce, seed=3, n_perm=90, extend=stored)


def test_gm_recipe():
    dom, y, x, conf = make()
    n = len(x)
    vol = ns.Volume(y, dom)
    r = run_glm(vol, x, np.c_[conf, vol.mean], tfce=False, n_perm=1)
    design = np.c_[np.ones(n), conf, vol.mean, x]
    inv = np.linalg.inv(design.T @ design)
    for j in (0, 3, 10, 25, dom.n_nodes - 1):
        beta = np.linalg.lstsq(design, y[:, j], rcond=None)[0]
        resid = y[:, j] - design @ beta
        se = np.sqrt(resid @ resid / (n - design.shape[1]) * inv[-1, -1])
        np.testing.assert_allclose(r.stat[j], beta[-1] / se, rtol=1e-10)


def test_mean_is_the_f64_row_mean():
    dom, y, x, conf = make()
    y32 = y.astype(np.float32)
    vol = ns.Volume(y32, dom)
    assert vol.mean.dtype == np.float64 and vol.mean.shape == (len(x),)
    np.testing.assert_allclose(vol.mean, y32.astype(np.float64).mean(axis=1), rtol=1e-12)


def test_default_seed_is_2809():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    a = run_glm(vol, x, conf, n_perm=40)
    assert a.seed == 2809
    assert_same(a, run_glm(vol, x, conf, n_perm=40))
    assert_same(a, run_glm(vol, x, conf, seed=2809, n_perm=40))


def test_every_n_jobs_gives_the_same_bits():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    one = run_glm(vol, x, conf, seed=7, n_perm=150, n_jobs=1)
    for n_jobs in (2, 3, 7, -1):
        assert_same(one, run_glm(vol, x, conf, seed=7, n_perm=150, n_jobs=n_jobs))


# --- extend ----------------------------------------------------------------


@pytest.mark.parametrize("tfce", [True, False])
@pytest.mark.parametrize("intercept", [False, True])
def test_extend_equals_one_long_run(intercept, tfce):
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)

    def run(**kw):
        if intercept:
            return one_sample(vol, conf, params="nilearn", tfce=tfce, seed=11, **kw)
        return run_glm(vol, x, conf, params="nilearn", tfce=tfce, seed=11, **kw)

    long = run(n_perm=130)
    short = run(n_perm=40)
    assert short.n_perm == 40
    # n_perm is the new total.
    assert_same(run(n_perm=130, n_jobs=3, extend=short), long)
    # In two steps, the first of one draw.
    mid = run(n_perm=41, extend=short)
    assert mid.n_perm == 41
    assert_same(run(n_perm=130, extend=mid), long)
    # The stored result is not changed by the call.
    assert short.n_perm == 40 and short.fwe.null.shape == (40,)


def test_one_sample_enumeration():
    rng = np.random.default_rng(3)
    dom = ns.Domain.from_volume((3, 2, 2))
    vol = ns.Volume(rng.standard_normal((8, dom.n_nodes)) + 0.4, dom)  # 2**8 = 256 sign patterns
    kw = dict(tail="positive", seed=5)
    # A budget at or above 2**n enumerates: n_perm is the number of draws used.
    full = one_sample(vol, n_perm=1000, **kw)
    assert full.n_perm == 256 and full.fwe.null.shape == (256,)
    assert one_sample(vol, n_perm=256, **kw).n_perm == 256
    # An enumerated null is complete: no budget continues it.
    with pytest.raises(ValueError, match="enumerate every sign pattern"):
        one_sample(vol, n_perm=2000, extend=full, **kw)
    with pytest.raises(ValueError, match="already has 256 draws"):
        one_sample(vol, n_perm=100, extend=full, **kw)
    # A random null continues up to 2**n - 1 draws, not into an enumeration.
    stored = one_sample(vol, n_perm=100, **kw)
    assert stored.n_perm == 100
    assert one_sample(vol, n_perm=255, extend=stored, **kw).n_perm == 255
    for n_perm in (256, 5000):
        with pytest.raises(ValueError, match="enumerate every sign pattern"):
            one_sample(vol, n_perm=n_perm, extend=stored, **kw)


# --- the source ------------------------------------------------------------


def test_float32_source_equals_its_float64_copy(tmp_path):
    dom, y, x, conf = make()
    kw = dict(seed=8, n_perm=60)
    y32 = y.astype(np.float32)
    kept = y32.copy()
    want = run_glm(ns.Volume(y32.astype(np.float64), dom), x, conf, **kw)
    vol = ns.Volume(y32, dom)
    assert vol.y is y32  # no copy
    assert_same(run_glm(vol, x, conf, **kw), want)
    np.testing.assert_array_equal(y32, kept)
    # The same bytes read through a read-only memory map.
    y32.tofile(tmp_path / "y.f32")
    mapped = np.memmap(tmp_path / "y.f32", dtype=np.float32, mode="r", shape=y32.shape)
    vol = ns.Volume(mapped, dom)
    assert vol.y is mapped
    assert_same(run_glm(vol, x, conf, **kw), want)


def test_other_layouts_and_dtypes_give_the_same_result():
    dom, y, x, conf = make()
    y = np.round(y * 8)
    kw = dict(seed=9, n_perm=40)
    want = run_glm(ns.Volume(y, dom), x, conf, **kw)
    sources = {
        "Fortran order": np.asfortranarray(y),
        "int64": y.astype(np.int64),
        "big-endian float32": y.astype(">f4"),
        "non-contiguous": np.repeat(y, 2, axis=1)[:, ::2],
        "nested list": y.tolist(),
    }
    for label, data in sources.items():
        assert_same(run_glm(ns.Volume(data, dom), x, conf, **kw), want)
    vol = ns.Volume(y, dom)
    designs = {
        "lists": (x.tolist(), conf.tolist()),
        "Fortran order": (x, np.asfortranarray(conf)),
        "non-contiguous": (np.repeat(x, 2)[::2], np.repeat(conf, 2, axis=0)[::2]),
    }
    for label, (t, c) in designs.items():
        assert_same(run_glm(vol, t, c, **kw), want)
    # A 1-D confound is one column.
    assert_same(run_glm(vol, x, conf[:, 0], **kw), run_glm(vol, x, conf[:, :1], **kw))


def test_a_domain_with_no_nodes_gives_empty_maps():
    empty = ns.Domain.from_mask(np.zeros((2, 2, 2), dtype=bool))
    r = run_glm(ns.Volume(np.zeros((6, 0)), empty), np.arange(6.0), seed=1, n_perm=10)
    for name, a in (("stat", r.stat), ("tfce.map", r.tfce.map), ("fwe.p_fwe", r.fwe.p_fwe),
                    ("tfce.p_fwe", r.tfce.p_fwe), ("tfce.p_unc", r.tfce.p_unc), ("fdr.q", r.fdr.q)):
        assert a.shape == (0,), name
    assert r.n_perm == 10 and np.all(r.fwe.null == 0) and np.all(r.tfce.null == 0)


# --- rows with a NaN -------------------------------------------------------


@pytest.mark.parametrize("intercept", [False, True])
def test_nan_rows_are_left_out(intercept):
    dom, y, x, conf = make(n=24)
    t, c = x.copy(), conf.copy()
    t[3] = np.nan
    c[5, 0] = c[17, 1] = np.nan
    # With one_sample only the confounds count.
    left_out = [5, 17] if intercept else [3, 5, 17]
    keep = np.setdiff1d(np.arange(24), left_out)
    vol = ns.Volume(y, dom)

    def run(data, behaviour, confounds, **kw):
        if intercept:
            return one_sample(data, confounds, seed=4, **kw)
        return run_glm(data, behaviour, confounds, seed=4, **kw)

    def by_hand(n_perm):
        return run(ns.Volume(y[keep], dom), x[keep], conf[keep], n_perm=n_perm)

    warned = f"{len(left_out)} of 24 rows have a NaN in the score or the confounds"
    with pytest.warns(UserWarning, match=warned):
        got = run(vol, t, c, n_perm=60)
    np.testing.assert_array_equal(got.rows, keep)
    want = by_hand(60)
    for name in STORED[:-1]:
        u, v = getattr(got, name), getattr(want, name)
        assert (u is None and v is None) or np.array_equal(u, v), name
    # extend finds the same rows in the same arrays and continues the null.
    with pytest.warns(UserWarning, match=warned):
        longer = run(vol, t, c, n_perm=90, extend=got)
    np.testing.assert_array_equal(longer.fwe.null, by_hand(90).fwe.null)
    # The arrays without the NaN use every row: another set of rows.
    with pytest.raises(ValueError, match="rows are not those of extend: this call uses 24 rows"):
        run(vol, x, conf, n_perm=90, extend=got)


# --- errors ----------------------------------------------------------------


def test_settings_are_checked_before_any_draw():
    vol = ns.Volume(np.zeros((5, 4)), ns.Domain.from_volume((2, 2, 1)))
    beh = ns.Behavior(np.arange(5.0))
    fits = {"glm": vol.glm(beh), "one_sample": vol.one_sample()}
    bad = [
        (dict(params="bogus"), "preset"),
        (dict(params={"weighting": "bogus"}), "weighting"),
        (dict(tail="two_sided_unsigned"), "tail"),
        (dict(seed=-1), "seed"),
        (dict(seed=2**64), "seed"),
        (dict(n_perm=0), "n_perm"),
        (dict(n_perm=2**32), "n_perm"),
        (dict(n_jobs=0), "n_jobs"),
        (dict(n_jobs=-2), "n_jobs"),
        (dict(seed=None), "must be integers"),
        (dict(n_perm=None), "must be integers"),
        (dict(n_jobs=None), "must be integers"),
        (dict(seed=[1]), "must be integers"),
        (dict(extend="null.npz"), "extend must be a Results, got str"),
    ]
    for change, match in bad:
        for name, fit in fits.items():
            if "params" in change:
                with pytest.raises(ValueError, match=match):
                    fit.tfce(**change)
            else:
                with pytest.raises(ValueError, match=match):
                    fit.fwe(**change)
        if "params" not in change:
            with pytest.raises(ValueError, match=match):
                vol.mean_test(beh, **change)
    with pytest.raises(TypeError):
        vol.glm()  # the Behavior is required
    with pytest.raises(TypeError):
        fits["glm"].fwe(10)  # and the settings are keyword-only


def test_bad_data_space_and_conn_are_value_errors():
    dom, y, x, conf = make()
    with pytest.raises(TypeError):
        ns.Volume(y)  # space is required
    with pytest.raises(ValueError, match="space must be a Domain"):
        ns.Volume(y, np.ones(dom.shape, dtype=bool))
    with pytest.raises(ValueError, match="conn cannot be given with a Domain"):
        ns.Volume(y, dom, conn=6)
    # One column short, 1-D, one volume per subject, and not an array at all.
    for data in (y[:, :-1], y[0], y.reshape(y.shape[0], *dom.shape), object()):
        with pytest.raises(ValueError, match="data must have shape"):
            ns.Volume(data, dom)
    y_nan = y.astype(np.float32)
    y_nan[3, 5] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        run_glm(ns.Volume(y_nan, dom), x, seed=1, n_perm=10)


def test_bad_designs_are_value_errors():
    dom, y, x, conf = make()
    n = len(x)
    vol = ns.Volume(y, dom)
    kw = dict(seed=1, n_perm=10)
    with pytest.raises(ValueError, match="glm needs a Behavior with a score"):
        vol.glm(None)
    # A shorter score without ids pairs by position: the last brain row has no pair.
    with pytest.warns(UserWarning, match=f"1 of {n} brain rows have no Behavior row"):
        short = run_glm(vol, x[:-1], **kw)
    np.testing.assert_array_equal(short.rows, np.arange(n - 1))
    with pytest.raises(ValueError, match="confounds must be 1-D or 2-D"):
        run_glm(vol, x, conf[:, :, None], **kw)
    with pytest.raises(ValueError, match="score and confounds have different numbers of rows"):
        run_glm(vol, x, conf[:-1], **kw)
    # 2 x 10 values would pass for one column of 20.
    with pytest.raises(ValueError, match="score and confounds have different numbers of rows"):
        run_glm(vol, x, np.ones((2, 10)), **kw)
    # An infinity in the design is refused, also next to a NaN.
    for name in ("score", "confounds"):
        args = dict(score=x.copy(), confounds=conf.copy())
        args[name][2, ...] = np.inf
        args[name][4, ...] = np.nan
        with pytest.raises(ValueError, match=f"{name} holds an infinite value"):
            run_glm(vol, args["score"], args["confounds"], **kw)
    # Each error of the engine arrives as a ValueError with its own text.
    with pytest.raises(ValueError, match="degenerate design"):
        run_glm(vol, conf[:, 0] - 2 * conf[:, 1] + 1, conf, **kw)
    with pytest.raises(ValueError, match="degenerate design"):
        one_sample(vol, np.ones((n, 1)), **kw)
    with pytest.raises(ValueError, match="too few subjects"):
        run_glm(ns.Volume(y[:4], dom), x[:4], conf[:4], **kw)
    # So does a model with too few rows once the rows with a NaN are left out:
    # three rows for three nuisance columns, and no row at all.
    for kept in (3, 0):
        t = x.copy()
        t[kept:] = np.nan
        with pytest.warns(UserWarning, match=f"{n - kept} of {n} rows"):
            with pytest.raises(ValueError, match="too few subjects"):
                run_glm(vol, t, conf, **kw)


# --- multiple regressors ---------------------------------------------------


def columns_data():
    """Data, `k = 3` tested columns (the second binary) and confounds."""
    dom, y, x, conf = make()
    rng = np.random.default_rng(5)
    Y = np.c_[x, (x > 0).astype(float), rng.standard_normal(len(x))]
    return ns.Volume(y, dom), Y, conf


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("tfce", [True, False])
@pytest.mark.parametrize("with_conf", [True, False])
def test_columns_equal_one_column_calls(tail, tfce, with_conf):
    vol, Y, conf = columns_data()
    Z = conf if with_conf else None
    kw = dict(tfce=tfce, params="nilearn", tail=tail, seed=7, n_perm=40)
    rs = run_glm(vol, Y, Z, **kw)
    assert isinstance(rs, list) and len(rs) == 3
    for j in range(3):
        assert_same(rs[j], run_glm(vol, Y[:, j], Z, **kw))


def test_nan_in_one_column_leaves_the_row_out_of_all():
    dom, y, x, conf = make(n=24)
    vol = ns.Volume(y, dom)
    rng = np.random.default_rng(1)
    Y = np.c_[x, rng.standard_normal(24), rng.standard_normal(24)]
    Y[3, 0] = np.nan
    with pytest.warns(UserWarning, match="1 of 24 rows have a NaN"):
        rs = run_glm(vol, Y, conf, seed=4, n_perm=30)
    for r in rs:
        np.testing.assert_array_equal(r.rows, np.delete(np.arange(24), 3))
    y2 = Y[:, 2].copy()
    y2[3] = np.nan
    with pytest.warns(UserWarning, match="1 of 24 rows have a NaN"):
        one = run_glm(vol, y2, conf, seed=4, n_perm=30)
    assert_same(rs[2], one)


def test_one_column_matrix_is_a_list_of_one():
    vol, Y, conf = columns_data()
    kw = dict(seed=2, n_perm=30)
    rs = run_glm(vol, Y[:, :1], conf, **kw)
    assert isinstance(rs, list) and len(rs) == 1
    assert_same(rs[0], run_glm(vol, Y[:, 0], conf, **kw))


def test_every_n_jobs_gives_the_same_bits_for_columns():
    vol, Y, conf = columns_data()
    kw = dict(params="nilearn", seed=3, n_perm=60)
    for a, b in zip(run_glm(vol, Y, conf, n_jobs=3, **kw), run_glm(vol, Y, conf, n_jobs=1, **kw)):
        assert_same(a, b)


def test_columns_errors_come_before_any_run():
    vol, Y, conf = columns_data()
    kw = dict(seed=1, n_perm=10)
    bad = Y.copy()
    bad[:, 2] = conf[:, 0] - 2 * conf[:, 1] + 1
    with pytest.raises(ValueError, match="column 2: .*degenerate design"):
        run_glm(vol, bad, conf, **kw)
    with pytest.raises(ValueError, match="the Behavior has no score columns"):
        run_glm(vol, Y[:, :0], conf, **kw)
    with pytest.raises(ValueError, match="score must be 1-D or 2-D"):
        run_glm(vol, Y[:, :, None], conf, **kw)
    bad = Y.copy()
    bad[2, 1] = np.inf
    bad[4, 0] = np.nan
    with pytest.raises(ValueError, match="score holds an infinite value"):
        run_glm(vol, bad, conf, **kw)


def test_extend_list_equals_one_long_run():
    vol, Y, conf = columns_data()

    def run(n_perm, **kw):
        return run_glm(vol, Y, conf, params="nilearn", seed=11, n_perm=n_perm, **kw)

    short, long = run(40), run(130)
    for a, b in zip(run(130, n_jobs=3, extend=short), long):
        assert_same(a, b)
    assert short[0].n_perm == 40


def test_extend_list_errors_name_the_column():
    vol, Y, conf = columns_data()
    kw = dict(params="nilearn", seed=11)
    short = run_glm(vol, Y, conf, n_perm=40, **kw)
    run = lambda e: run_glm(vol, Y, conf, n_perm=60, extend=e, **kw)  # noqa: E731
    with pytest.raises(ValueError, match="extend has 2 results, the Behavior has 3 scores"):
        run(short[:2])
    with pytest.raises(ValueError, match="column 1"):
        run([short[0], short[2], short[1]])
    with pytest.raises(ValueError, match="column 2: extend must be a Results"):
        run([short[0], short[1], "x"])
    other = run_glm(vol, Y[:, 1], conf, tail="positive", n_perm=40, params="nilearn", seed=11)
    with pytest.raises(ValueError, match="column 1: settings are not those of extend"):
        run([short[0], other, short[2]])
    with pytest.raises(ValueError, match="extend must be a list of 3 Results"):
        run(short[0])
    with pytest.raises(ValueError, match="extend must be a Results"):
        run_glm(vol, Y[:, 0], conf, n_perm=60, extend=short, **kw)


# --- nilearn ---------------------------------------------------------------


def band(p, q, b):
    """4-sigma band for two Monte Carlo p-values from `b` draws each."""
    mean = (p + q) / 2
    return 4 * np.sqrt(mean * (1 - mean) * (2 / b)) + 1 / b


@pytest.mark.parametrize(
    "tail, n_conf, intercept",
    [
        ("two_sided", 2, False),
        ("positive", 0, False),
        ("negative", 2, False),
        ("two_sided", 0, True),
        ("positive", 2, True),
    ],
)
def test_matches_nilearn_permuted_ols(tail, n_conf, intercept):
    pytest.importorskip("nilearn")
    import nibabel as nib
    from nilearn.maskers import NiftiMasker
    from nilearn.mass_univariate import permuted_ols

    rng = np.random.default_rng(20261014)
    n, b = 24, 400
    mask = rng.random((6, 6, 5)) < 0.8
    dom = ns.Domain.from_mask(mask, conn=6)
    v = dom.n_nodes
    x = rng.standard_normal(n)
    conf = rng.standard_normal((n, n_conf)) if n_conf else None
    y = rng.standard_normal((n, v))
    # An effect in the tested direction, so that small p-values are compared too.
    y[:, : v // 5] += 0.6 if intercept else (-0.7 if tail == "negative" else 0.7) * x[:, None]
    if n_conf:
        y += conf @ rng.standard_normal((n_conf, v))

    # nilearn has no negative tail: it is the positive tail of the negated
    # regressor. Its n_perm does not count the unpermuted data.
    if intercept:
        tested_vars = np.ones((n, 1))
    else:
        tested_vars = (-x if tail == "negative" else x).reshape(-1, 1)
    masker = NiftiMasker(mask_img=nib.Nifti1Image(mask.astype(np.uint8), np.eye(4))).fit()
    out = permuted_ols(tested_vars, y, conf, model_intercept=True, n_perm=b - 1,
                       two_sided_test=(tail == "two_sided"), random_state=0, n_jobs=1,
                       masker=masker, tfce=True, output_type="dict", verbose=0)
    t_nilearn = -out["t"][0] if tail == "negative" else out["t"][0]
    tfce_nilearn = out["tfce"][0]

    vol = ns.Volume(y, dom)
    kw = dict(params="nilearn", tail=tail, seed=1, n_perm=b)
    r = one_sample(vol, conf, **kw) if intercept else run_glm(vol, x, conf, **kw)
    np.testing.assert_allclose(r.stat, t_nilearn, rtol=1e-10)
    np.testing.assert_allclose(r.tfce.map, tfce_nilearn, rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(tfce_nilearn)))
    # With confounds a tested regressor's two nulls come from different shuffle schemes.
    if intercept or not n_conf:
        for ours, key in ((r.tfce.p_fwe, "logp_max_tfce"), (r.fwe.p_fwe, "logp_max_t")):
            theirs = 10.0 ** -out[key][0]
            excess = np.abs(ours - theirs) - band(ours, theirs, b)
            assert np.all(excess <= 0), f"{key}: largest excess over the band: {excess.max()}"
            assert ours.min() < 0.05 and theirs.min() < 0.05, key


@pytest.mark.parametrize("tail", ("two_sided", "positive"))
def test_two_columns_match_nilearn_permuted_ols(tail):
    pytest.importorskip("nilearn")
    import nibabel as nib
    from nilearn.maskers import NiftiMasker
    from nilearn.mass_univariate import permuted_ols

    # No confounds: with them nilearn shuffles [x, confounds] together and glm
    # shuffles the residual of x, so the p-values would come from different nulls.
    rng = np.random.default_rng(20261208)
    n, b = 24, 400
    mask = rng.random((6, 6, 5)) < 0.8
    dom = ns.Domain.from_mask(mask, conn=6)
    v = dom.n_nodes
    x = rng.standard_normal((n, 2))
    y = rng.standard_normal((n, v))
    y[:, : v // 5] += 0.7 * x[:, :1]
    y[:, v // 5 : 2 * (v // 5)] += 0.7 * x[:, 1:]

    masker = NiftiMasker(mask_img=nib.Nifti1Image(mask.astype(np.uint8), np.eye(4))).fit()
    out = permuted_ols(x, y, None, model_intercept=True, n_perm=b - 1,
                       two_sided_test=(tail == "two_sided"), random_state=0, n_jobs=1,
                       masker=masker, tfce=True, output_type="dict", verbose=0)
    rs = run_glm(ns.Volume(y, dom), x, None, params="nilearn", tail=tail, seed=1, n_perm=b)
    assert len(rs) == 2
    for j, r in enumerate(rs):
        np.testing.assert_allclose(r.stat, out["t"][j], rtol=1e-10)
        np.testing.assert_allclose(r.tfce.map, out["tfce"][j], rtol=1e-10,
                                   atol=1e-10 * np.max(np.abs(out["tfce"][j])))
        for ours, key in ((r.tfce.p_fwe, "logp_max_tfce"), (r.fwe.p_fwe, "logp_max_t")):
            theirs = 10.0 ** -out[key][j]
            excess = np.abs(ours - theirs) - band(ours, theirs, b)
            assert np.all(excess <= 0), f"{key}[{j}]: largest excess over the band: {excess.max()}"
            assert ours.min() < 0.05 and theirs.min() < 0.05, f"{key}[{j}]"


def _recipe(vol, design, contrast, two_sided, **kw):
    """The recipe of `Documentation/python/nilearn_io.md`; `two_sided` swaps
    its fixed `tail="positive"` for `"two_sided"` (nilearn's `two_sided_test`)."""
    X = design.to_numpy().astype(float)
    c = np.asarray(contrast, dtype=float)
    tested = X @ c
    keep = (c == 0) & (np.ptp(X, axis=0) > 0)
    confounds = X[:, keep] if keep.any() else None
    if np.ptp(tested) == 0:
        tail = "two_sided" if two_sided else ("positive" if tested[0] > 0 else "negative")
        return one_sample(vol, confounds, tail=tail, **kw)
    return run_glm(vol, tested, confounds, tail="two_sided" if two_sided else "positive", **kw)


@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("case", ["groups", "groups_intercept", "age_sex_intercept", "intercept_age", "negative_intercept"])
def test_design_matrix_recipe_matches_nilearn(case, two_sided):
    pytest.importorskip("nilearn")
    import nibabel as nib
    import pandas as pd
    from nilearn.glm.second_level import non_parametric_inference
    from nilearn.maskers import NiftiMasker

    if case == "negative_intercept" and two_sided:
        pytest.skip("the tail swap is a one-sided rule")
    rng = np.random.default_rng(20261204)
    n, b = 24, 400
    mask = rng.random((6, 6, 5)) < 0.8
    dom = ns.Domain.from_mask(mask, conn=6)
    v = dom.n_nodes
    age = rng.standard_normal(n)
    sex = (np.arange(n) % 2).astype(float)
    group = (rng.permutation(n) < n // 2).astype(float)
    # (design, contrast, signal per row, compare p?). nilearn flips signs for
    # `age_sex_intercept` (one constant confound column), so its p-values are not compared.
    designs = {
        "groups": (pd.DataFrame({"a": group, "b": 1 - group}), [1, -1], 2 * (group - 0.5), True),
        "groups_intercept": (pd.DataFrame({"a": group, "b": 1 - group, "intercept": 1.0}), [1, 1, 0], np.full(n, 0.9), True),
        "age_sex_intercept": (pd.DataFrame({"age": age, "sex": sex, "intercept": 1.0}), [1, 0, 0], age, False),
        "intercept_age": (pd.DataFrame({"intercept": 1.0, "age": age}), [1, 0], np.full(n, 0.9), True),
        "negative_intercept": (pd.DataFrame({"intercept": 1.0, "age": age}), [-1, 0], np.full(n, -0.9), True),
    }
    design, c, signal, compare_p = designs[case]
    y = rng.standard_normal((n, v))
    y[:, : v // 5] += 0.7 * signal[:, None]

    mask_img = nib.Nifti1Image(mask.astype(np.uint8), np.eye(4))
    masker = NiftiMasker(mask_img=mask_img, standardize=None).fit()
    out = non_parametric_inference([masker.inverse_transform(row) for row in y],
                                   design_matrix=design, second_level_contrast=c, mask=mask_img,
                                   n_perm=b - 1, two_sided_test=two_sided, random_state=0,
                                   tfce=True)
    theirs = {k: masker.transform(img).ravel() for k, img in out.items()}

    r = _recipe(ns.Volume(y, dom), design, c, two_sided, params="nilearn", seed=1, n_perm=b)
    # A negative constant tested column: ours is the intercept with the tails swapped, t has the other sign.
    t_theirs = -theirs["t"] if case == "negative_intercept" else theirs["t"]
    np.testing.assert_allclose(r.stat, t_theirs, rtol=1e-10)
    np.testing.assert_allclose(r.tfce.map, theirs["tfce"], rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(theirs["tfce"])))
    if compare_p:
        for ours, key in ((r.tfce.p_fwe, "logp_max_tfce"), (r.fwe.p_fwe, "logp_max_t")):
            other = 10.0 ** -theirs[key]
            excess = np.abs(ours - other) - band(ours, other, b)
            assert np.all(excess <= 0), f"{key}: largest excess over the band: {excess.max()}"
            assert ours.min() < 0.05 and other.min() < 0.05, key
