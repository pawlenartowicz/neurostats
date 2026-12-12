"""`BrainData.ols` and `BrainData.one_sample`: the result against its stated
rules, parity with nilearn `permuted_ols`, FDR against scipy, `df`, TFCE off,
the GM-adjusted recipe, `n_jobs`, `extend`, the source layouts, the rows left
out for a NaN and the error paths."""

import numpy as np
import pytest

import neurostats as ns

TAILS = ("positive", "negative", "two_sided")
STORED = ("t", "tfce", "null_max_t", "null_max_tfce", "exceed_tfce", "null_sum", "rows")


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
    keys = ("method", "settings", "seed", "n_perm", "df", "q", "failed")
    assert [getattr(a, k) for k in keys] == [getattr(b, k) for k in keys]


def tail_quantity(t, tail):
    """The tested quantity of a t map under `tail`."""
    return {"positive": t, "negative": -t, "two_sided": np.abs(t)}[tail]


# --- the statistic and the result ------------------------------------------


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("params", ["exact", {"weighting": "mne", "start": 0.0, "step": 0.3}])
def test_result_follows_the_stated_rules(tail, params):
    dom, y, x, conf = make()
    b = 120
    r = ns.BrainData(y, dom).ols(x, conf, params=params, tail=tail, seed=5, n_perm=b)
    assert (r.method, r.n_perm, r.seed, r.origin) == ("ols", b, 5, None)
    resolved = ({"weighting": "exact", "e": 0.5, "h": 2.0, "start": 0.0} if params == "exact"
                else {"weighting": "mne", "e": 0.5, "h": 2.0, "start": 0.0, "step": 0.3})
    assert r.settings == {"tail": tail, "tfce": True, "params": resolved, "c": 2}
    np.testing.assert_array_equal(r.rows, np.arange(20))
    for name in ("t", "tfce", "p_fwe", "p_fwe_tfce", "p_tfce", "q_fdr"):
        assert getattr(r, name).shape == (dom.n_nodes,) and getattr(r, name).dtype == np.float64
    assert r.null_max_t.shape == r.null_max_tfce.shape == (b,)
    # tfce is the plain TFCE of t under the same tail and settings.
    np.testing.assert_array_equal(r.tfce, ns.tfce(r.t, dom, params=params, tail=tail))
    # The tested quantities, the nulls in draw order and the counting rules.
    big_t = np.abs(r.tfce) if tail == "two_sided" else r.tfce
    small_t = tail_quantity(r.t, tail)
    assert r.null_max_tfce[0] == big_t.max() and r.null_max_t[0] == small_t.max()  # draw 0 is the data
    np.testing.assert_array_equal(r.p_fwe_tfce, (r.null_max_tfce[None, :] >= big_t[:, None]).sum(axis=1) / b)
    np.testing.assert_array_equal(r.p_fwe, (r.null_max_t[None, :] >= small_t[:, None]).sum(axis=1) / b)
    counts = r.p_tfce * b
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)
    assert np.all(r.p_tfce >= 1 / b) and np.all(r.p_tfce <= r.p_fwe_tfce)
    assert r.p == r.p_fwe_tfce.min()


@pytest.mark.parametrize("tail", TAILS)
def test_q_fdr_matches_scipy(tail):
    stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    r = ns.BrainData(y, dom).ols(x, conf, tfce=False, tail=tail, n_perm=10)
    assert np.all(r.t != 0)
    sf = stats.t.sf(tail_quantity(r.t, tail), r.df)
    p = 2 * sf if tail == "two_sided" else sf
    np.testing.assert_allclose(r.q_fdr, stats.false_discovery_control(p, method="bh"), rtol=1e-12)


def test_df_is_n_minus_rank():
    dom, y, x, conf = make()
    n = len(x)
    bd = ns.BrainData(y, dom)
    # A constant column and a combination of earlier ones are dropped.
    z = np.c_[conf, np.ones(n), conf[:, 0] - conf[:, 1]]
    r = bd.ols(x, z, tfce=False, n_perm=10)
    assert r.df == n - np.linalg.matrix_rank(np.c_[np.ones(n), z, x]) == n - 4
    z = np.c_[conf, conf[:, 0] + 2 * conf[:, 1]]
    r = bd.one_sample(z, tfce=False, n_perm=10)
    assert r.df == n - np.linalg.matrix_rank(np.c_[np.ones(n), z]) == n - 3
    assert bd.ols(x, n_perm=10, tfce=False).df == n - 2


@pytest.mark.parametrize("preset", ["fsl", "palm"])
def test_fsl_and_palm_presets_run_in_ols(preset):
    # TFCE changes with the preset, the t map does not.
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    r = bd.ols(x, conf, params=preset, seed=5, n_perm=60)
    np.testing.assert_array_equal(r.t, bd.ols(x, conf, params="exact", seed=5, n_perm=60).t)
    np.testing.assert_array_equal(r.tfce, ns.tfce(r.t, dom, params=preset))
    assert r.settings["params"] == {"weighting": preset, "e": 0.5, "h": 2.0}


def test_tfce_off():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    on = bd.ols(x, conf, seed=3, n_perm=60)
    # params is not read without TFCE.
    off = bd.ols(x, conf, tfce=False, params="bogus", seed=3, n_perm=60)
    for name in ("t", "null_max_t", "p_fwe", "q_fdr"):
        np.testing.assert_array_equal(getattr(off, name), getattr(on, name), err_msg=name)
    assert (off.df, off.q) == (on.df, on.q)
    for name in ("tfce", "p_fwe_tfce", "p_tfce", "null_max_tfce", "exceed_tfce"):
        assert getattr(off, name) is None, name
    assert off.settings == {"tail": "two_sided", "tfce": False, "params": None, "c": 2}
    assert off.p == off.p_fwe.min()
    for tfce, stored in ((False, on), (True, off)):
        with pytest.raises(ValueError, match="settings are not those of extend: params .*; tfce"):
            bd.ols(x, conf, tfce=tfce, seed=3, n_perm=90, extend=stored)


def test_gm_recipe():
    dom, y, x, conf = make()
    n = len(x)
    bd = ns.BrainData(y, dom)
    r = bd.ols(x, np.c_[conf, bd.mean], tfce=False, n_perm=1)
    design = np.c_[np.ones(n), conf, bd.mean, x]
    inv = np.linalg.inv(design.T @ design)
    for j in (0, 3, 10, 25, dom.n_nodes - 1):
        beta = np.linalg.lstsq(design, y[:, j], rcond=None)[0]
        resid = y[:, j] - design @ beta
        se = np.sqrt(resid @ resid / (n - design.shape[1]) * inv[-1, -1])
        np.testing.assert_allclose(r.t[j], beta[-1] / se, rtol=1e-10)


def test_mean_is_the_f64_row_mean():
    dom, y, x, conf = make()
    y32 = y.astype(np.float32)
    bd = ns.BrainData(y32, dom)
    assert bd.mean.dtype == np.float64 and bd.mean.shape == (len(x),)
    np.testing.assert_allclose(bd.mean, y32.astype(np.float64).mean(axis=1), rtol=1e-12)


def test_default_seed_is_2809():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    a = bd.ols(x, conf, n_perm=40)
    assert a.seed == 2809
    assert_same(a, bd.ols(x, conf, n_perm=40))
    assert_same(a, bd.ols(x, conf, seed=2809, n_perm=40))


def test_every_n_jobs_gives_the_same_bits():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    one = bd.ols(x, conf, seed=7, n_perm=150, n_jobs=1)
    for n_jobs in (2, 3, 7, -1):
        assert_same(one, bd.ols(x, conf, seed=7, n_perm=150, n_jobs=n_jobs))


# --- extend ----------------------------------------------------------------


@pytest.mark.parametrize("tfce", [True, False])
@pytest.mark.parametrize("intercept", [False, True])
def test_extend_equals_one_long_run(intercept, tfce):
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)

    def run(**kw):
        if intercept:
            return bd.one_sample(conf, params="nilearn", tfce=tfce, seed=11, **kw)
        return bd.ols(x, conf, params="nilearn", tfce=tfce, seed=11, **kw)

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
    assert short.n_perm == 40 and short.null_max_t.shape == (40,)


def test_one_sample_enumeration():
    rng = np.random.default_rng(3)
    dom = ns.Domain.from_volume((3, 2, 2))
    bd = ns.BrainData(rng.standard_normal((8, dom.n_nodes)) + 0.4, dom)  # 2**8 = 256 sign patterns
    kw = dict(tail="positive", seed=5)
    # A budget at or above 2**n enumerates: n_perm is the number of draws used.
    full = bd.one_sample(n_perm=1000, **kw)
    assert full.n_perm == 256 and full.null_max_t.shape == (256,)
    assert bd.one_sample(n_perm=256, **kw).n_perm == 256
    # An enumerated null is complete: no budget continues it.
    with pytest.raises(ValueError, match="enumerate every sign pattern"):
        bd.one_sample(n_perm=2000, extend=full, **kw)
    with pytest.raises(ValueError, match="already has 256 draws"):
        bd.one_sample(n_perm=100, extend=full, **kw)
    # A random null continues up to 2**n - 1 draws, not into an enumeration.
    stored = bd.one_sample(n_perm=100, **kw)
    assert stored.n_perm == 100
    assert bd.one_sample(n_perm=255, extend=stored, **kw).n_perm == 255
    for n_perm in (256, 5000):
        with pytest.raises(ValueError, match="enumerate every sign pattern"):
            bd.one_sample(n_perm=n_perm, extend=stored, **kw)


# --- the source ------------------------------------------------------------


def test_float32_source_equals_its_float64_copy(tmp_path):
    dom, y, x, conf = make()
    kw = dict(seed=8, n_perm=60)
    y32 = y.astype(np.float32)
    kept = y32.copy()
    want = ns.BrainData(y32.astype(np.float64), dom).ols(x, conf, **kw)
    bd = ns.BrainData(y32, dom)
    assert bd.y is y32  # no copy
    assert_same(bd.ols(x, conf, **kw), want)
    np.testing.assert_array_equal(y32, kept)
    # The same bytes read through a read-only memory map.
    y32.tofile(tmp_path / "y.f32")
    mapped = np.memmap(tmp_path / "y.f32", dtype=np.float32, mode="r", shape=y32.shape)
    bd = ns.BrainData(mapped, dom)
    assert bd.y is mapped
    assert_same(bd.ols(x, conf, **kw), want)


def test_other_layouts_and_dtypes_give_the_same_result():
    dom, y, x, conf = make()
    y = np.round(y * 8)
    kw = dict(seed=9, n_perm=40)
    want = ns.BrainData(y, dom).ols(x, conf, **kw)
    sources = {
        "Fortran order": np.asfortranarray(y),
        "int64": y.astype(np.int64),
        "big-endian float32": y.astype(">f4"),
        "non-contiguous": np.repeat(y, 2, axis=1)[:, ::2],
        "nested list": y.tolist(),
    }
    for label, data in sources.items():
        assert_same(ns.BrainData(data, dom).ols(x, conf, **kw), want)
    bd = ns.BrainData(y, dom)
    designs = {
        "lists": (x.tolist(), conf.tolist()),
        "Fortran order": (x, np.asfortranarray(conf)),
        "non-contiguous": (np.repeat(x, 2)[::2], np.repeat(conf, 2, axis=0)[::2]),
    }
    for label, (t, c) in designs.items():
        assert_same(bd.ols(t, c, **kw), want)
    # A 1-D confound is one column.
    assert_same(bd.ols(x, conf[:, 0], **kw), bd.ols(x, conf[:, :1], **kw))


def test_a_domain_with_no_nodes_gives_empty_maps():
    empty = ns.Domain.from_mask(np.zeros((2, 2, 2), dtype=bool))
    r = ns.BrainData(np.zeros((6, 0)), empty).ols(np.arange(6.0), seed=1, n_perm=10)
    for name in ("t", "tfce", "p_fwe", "p_fwe_tfce", "p_tfce", "q_fdr"):
        assert getattr(r, name).shape == (0,), name
    assert r.n_perm == 10 and np.all(r.null_max_t == 0) and np.all(r.null_max_tfce == 0)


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
    bd = ns.BrainData(y, dom)

    def run(data, behaviour, confounds, **kw):
        if intercept:
            return data.one_sample(confounds, seed=4, **kw)
        return data.ols(behaviour, confounds, seed=4, **kw)

    def by_hand(n_perm):
        return run(ns.BrainData(y[keep], dom), x[keep], conf[keep], n_perm=n_perm)

    warned = f"{len(left_out)} of 24 rows have a NaN in y or confounds"
    with pytest.warns(UserWarning, match=warned):
        got = run(bd, t, c, n_perm=60)
    np.testing.assert_array_equal(got.rows, keep)
    want = by_hand(60)
    for name in STORED[:-1]:
        u, v = getattr(got, name), getattr(want, name)
        assert (u is None and v is None) or np.array_equal(u, v), name
    # extend finds the same rows in the same arrays and continues the null.
    with pytest.warns(UserWarning, match=warned):
        longer = run(bd, t, c, n_perm=90, extend=got)
    np.testing.assert_array_equal(longer.null_max_t, by_hand(90).null_max_t)
    # The arrays without the NaN use every row: another set of rows.
    with pytest.raises(ValueError, match="rows are not those of extend: this call uses 24 rows"):
        run(bd, x, conf, n_perm=90, extend=got)


# --- errors ----------------------------------------------------------------


def test_settings_are_checked_before_the_behaviour_is_read():
    bd = ns.BrainData(np.zeros((5, 4)), ns.Domain.from_volume((2, 2, 1)))
    unread = object()  # not an array: any error about it means it was read
    bad = [
        (dict(params="bogus"), "preset"),
        (dict(params={"weighting": "bogus"}), "weighting"),
        (dict(tfce="yes"), "tfce must be True or False"),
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
        (dict(extend="null.npz"), "extend must be a Result, got str"),
    ]
    for change, match in bad:
        with pytest.raises(ValueError, match=match):
            bd.ols(unread, unread, **change)
        with pytest.raises(ValueError, match=match):
            bd.one_sample(unread, **change)
        if "params" not in change and "tfce" not in change:
            with pytest.raises(ValueError, match=match):
                bd.mean_test(unread, unread, **change)
    with pytest.raises(TypeError):
        bd.ols()  # y is required
    with pytest.raises(TypeError):
        bd.ols(np.zeros(5), None, True)  # and the settings are keyword-only


def test_bad_data_space_and_conn_are_value_errors():
    dom, y, x, conf = make()
    with pytest.raises(ValueError, match="space must be a Domain"):
        ns.BrainData(y)
    with pytest.raises(ValueError, match="space must be a Domain"):
        ns.BrainData(y, np.ones(dom.shape, dtype=bool))
    with pytest.raises(ValueError, match="conn cannot be given with a Domain"):
        ns.BrainData(y, dom, conn=6)
    # One column short, 1-D, one volume per subject, and not an array at all.
    for data in (y[:, :-1], y[0], y.reshape(y.shape[0], *dom.shape), object()):
        with pytest.raises(ValueError, match="data must have shape"):
            ns.BrainData(data, dom)
    y_nan = y.astype(np.float32)
    y_nan[3, 5] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        ns.BrainData(y_nan, dom).ols(x, seed=1, n_perm=10)


def test_bad_designs_are_value_errors():
    dom, y, x, conf = make()
    n = len(x)
    bd = ns.BrainData(y, dom)
    kw = dict(seed=1, n_perm=10)
    with pytest.raises(ValueError, match="y must be 1-D"):
        bd.ols(None, **kw)
    with pytest.raises(ValueError, match=f"y has {n - 1} values, the model has {n} subjects"):
        bd.ols(x[:-1], **kw)
    with pytest.raises(ValueError, match="confounds must be 1-D or 2-D"):
        bd.ols(x, conf[:, :, None], **kw)
    with pytest.raises(ValueError, match=f"confounds has {n - 1} rows, the model has {n} subjects"):
        bd.ols(x, conf[:-1], **kw)
    # 2 x 10 values would pass for one column of 20.
    with pytest.raises(ValueError, match="confounds has 2 rows"):
        bd.ols(x, np.ones((2, 10)), **kw)
    # An infinity in the design is refused, also next to a NaN.
    for name in ("y", "confounds"):
        args = dict(y=x.copy(), confounds=conf.copy())
        args[name][2, ...] = np.inf
        args[name][4, ...] = np.nan
        with pytest.raises(ValueError, match=f"{name} holds an infinite value"):
            bd.ols(args["y"], args["confounds"], **kw)
    # Each error of the engine arrives as a ValueError with its own text.
    with pytest.raises(ValueError, match="degenerate design"):
        bd.ols(conf[:, 0] - 2 * conf[:, 1] + 1, conf, **kw)
    with pytest.raises(ValueError, match="degenerate design"):
        bd.one_sample(np.ones((n, 1)), **kw)
    with pytest.raises(ValueError, match="too few subjects"):
        ns.BrainData(y[:4], dom).ols(x[:4], conf[:4], **kw)
    # So does a model with too few rows once the rows with a NaN are left out:
    # three rows for three nuisance columns, and no row at all.
    for kept in (3, 0):
        t = x.copy()
        t[kept:] = np.nan
        with pytest.warns(UserWarning, match=f"{n - kept} of {n} rows"):
            with pytest.raises(ValueError, match="too few subjects"):
                bd.ols(t, conf, **kw)


# --- multiple regressors ---------------------------------------------------


def columns_data():
    """Data, `k = 3` tested columns (the second binary) and confounds."""
    dom, y, x, conf = make()
    rng = np.random.default_rng(5)
    Y = np.c_[x, (x > 0).astype(float), rng.standard_normal(len(x))]
    return ns.BrainData(y, dom), Y, conf


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("tfce", [True, False])
@pytest.mark.parametrize("with_conf", [True, False])
def test_columns_equal_one_column_calls(tail, tfce, with_conf):
    bd, Y, conf = columns_data()
    Z = conf if with_conf else None
    kw = dict(tfce=tfce, params="nilearn", tail=tail, seed=7, n_perm=40)
    rs = bd.ols(Y, Z, **kw)
    assert isinstance(rs, list) and len(rs) == 3
    for j in range(3):
        assert_same(rs[j], bd.ols(Y[:, j], Z, **kw))


def test_nan_in_one_column_leaves_the_row_out_of_all():
    dom, y, x, conf = make(n=24)
    bd = ns.BrainData(y, dom)
    rng = np.random.default_rng(1)
    Y = np.c_[x, rng.standard_normal(24), rng.standard_normal(24)]
    Y[3, 0] = np.nan
    with pytest.warns(UserWarning, match="1 of 24 rows have a NaN"):
        rs = bd.ols(Y, conf, seed=4, n_perm=30)
    for r in rs:
        np.testing.assert_array_equal(r.rows, np.delete(np.arange(24), 3))
    y2 = Y[:, 2].copy()
    y2[3] = np.nan
    with pytest.warns(UserWarning, match="1 of 24 rows have a NaN"):
        one = bd.ols(y2, conf, seed=4, n_perm=30)
    assert_same(rs[2], one)


def test_one_column_matrix_is_a_list_of_one():
    bd, Y, conf = columns_data()
    kw = dict(seed=2, n_perm=30)
    rs = bd.ols(Y[:, :1], conf, **kw)
    assert isinstance(rs, list) and len(rs) == 1
    assert_same(rs[0], bd.ols(Y[:, 0], conf, **kw))


def test_every_n_jobs_gives_the_same_bits_for_columns():
    bd, Y, conf = columns_data()
    kw = dict(params="nilearn", seed=3, n_perm=60)
    for a, b in zip(bd.ols(Y, conf, n_jobs=3, **kw), bd.ols(Y, conf, n_jobs=1, **kw)):
        assert_same(a, b)


def test_columns_errors_come_before_any_run():
    bd, Y, conf = columns_data()
    kw = dict(seed=1, n_perm=10)
    bad = Y.copy()
    bad[:, 2] = conf[:, 0] - 2 * conf[:, 1] + 1
    with pytest.raises(ValueError, match="column 2: .*degenerate design"):
        bd.ols(bad, conf, **kw)
    with pytest.raises(ValueError, match="y has no columns"):
        bd.ols(Y[:, :0], conf, **kw)
    with pytest.raises(ValueError, match="y must be 1-D or 2-D"):
        bd.ols(Y[:, :, None], conf, **kw)
    bad = Y.copy()
    bad[2, 1] = np.inf
    bad[4, 0] = np.nan
    with pytest.raises(ValueError, match="y holds an infinite value"):
        bd.ols(bad, conf, **kw)


def test_extend_list_equals_one_long_run():
    bd, Y, conf = columns_data()

    def run(n_perm, **kw):
        return bd.ols(Y, conf, params="nilearn", seed=11, n_perm=n_perm, **kw)

    short, long = run(40), run(130)
    for a, b in zip(run(130, n_jobs=3, extend=short), long):
        assert_same(a, b)
    assert short[0].n_perm == 40


def test_extend_list_errors_name_the_column():
    bd, Y, conf = columns_data()
    kw = dict(params="nilearn", seed=11)
    short = bd.ols(Y, conf, n_perm=40, **kw)
    run = lambda e: bd.ols(Y, conf, n_perm=60, extend=e, **kw)  # noqa: E731
    with pytest.raises(ValueError, match="extend has 2 results, y has 3 columns"):
        run(short[:2])
    with pytest.raises(ValueError, match="column 1"):
        run([short[0], short[2], short[1]])
    with pytest.raises(ValueError, match="column 2: extend must be a Result"):
        run([short[0], short[1], "x"])
    other = bd.ols(Y[:, 1], conf, tail="positive", n_perm=40, params="nilearn", seed=11)
    with pytest.raises(ValueError, match="column 1: settings are not those of extend"):
        run([short[0], other, short[2]])
    with pytest.raises(ValueError, match="extend must be a list of 3 Results"):
        run(short[0])
    with pytest.raises(ValueError, match="extend must be a Result"):
        bd.ols(Y[:, 0], conf, n_perm=60, extend=short, **kw)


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

    bd = ns.BrainData(y, dom)
    kw = dict(params="nilearn", tail=tail, seed=1, n_perm=b)
    r = bd.one_sample(conf, **kw) if intercept else bd.ols(x, conf, **kw)
    np.testing.assert_allclose(r.t, t_nilearn, rtol=1e-10)
    np.testing.assert_allclose(r.tfce, tfce_nilearn, rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(tfce_nilearn)))
    # With confounds a tested regressor's two nulls come from different shuffle schemes.
    if intercept or not n_conf:
        for ours, key in ((r.p_fwe_tfce, "logp_max_tfce"), (r.p_fwe, "logp_max_t")):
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

    # No confounds: with them nilearn shuffles [x, confounds] together and bd.ols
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
    rs = ns.BrainData(y, dom).ols(x, None, params="nilearn", tail=tail, seed=1, n_perm=b)
    assert len(rs) == 2
    for j, r in enumerate(rs):
        np.testing.assert_allclose(r.t, out["t"][j], rtol=1e-10)
        np.testing.assert_allclose(r.tfce, out["tfce"][j], rtol=1e-10,
                                   atol=1e-10 * np.max(np.abs(out["tfce"][j])))
        for ours, key in ((r.p_fwe_tfce, "logp_max_tfce"), (r.p_fwe, "logp_max_t")):
            theirs = 10.0 ** -out[key][j]
            excess = np.abs(ours - theirs) - band(ours, theirs, b)
            assert np.all(excess <= 0), f"{key}[{j}]: largest excess over the band: {excess.max()}"
            assert ours.min() < 0.05 and theirs.min() < 0.05, f"{key}[{j}]"


def _recipe(bd, design, contrast, two_sided, **kw):
    """The recipe of `Documentation/python/nilearn_io.md`; `two_sided` swaps
    its fixed `tail="positive"` for `"two_sided"` (nilearn's `two_sided_test`)."""
    X = design.to_numpy().astype(float)
    c = np.asarray(contrast, dtype=float)
    tested = X @ c
    keep = (c == 0) & (np.ptp(X, axis=0) > 0)
    confounds = X[:, keep] if keep.any() else None
    if np.ptp(tested) == 0:
        tail = "two_sided" if two_sided else ("positive" if tested[0] > 0 else "negative")
        return bd.one_sample(confounds, tail=tail, **kw)
    return bd.ols(tested, confounds, tail="two_sided" if two_sided else "positive", **kw)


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

    r = _recipe(ns.BrainData(y, dom), design, c, two_sided, params="nilearn", seed=1, n_perm=b)
    # A negative constant tested column: ours is the intercept with the tails swapped, t has the other sign.
    t_theirs = -theirs["t"] if case == "negative_intercept" else theirs["t"]
    np.testing.assert_allclose(r.t, t_theirs, rtol=1e-10)
    np.testing.assert_allclose(r.tfce, theirs["tfce"], rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(theirs["tfce"])))
    if compare_p:
        for ours, key in ((r.p_fwe_tfce, "logp_max_tfce"), (r.p_fwe, "logp_max_t")):
            other = 10.0 ** -theirs[key]
            excess = np.abs(ours - other) - band(ours, other, b)
            assert np.all(excess <= 0), f"{key}: largest excess over the band: {excess.max()}"
            assert ours.min() < 0.05 and other.min() < 0.05, key
