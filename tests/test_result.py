"""`Results`: save and load, the refusals of `extend`, immutability, and the
functions over several results, `min_p_value` and `summary`."""

import dataclasses
import json

import numpy as np
import pytest
from test_glm import assert_same, make

import neurostats as ns



def props(r):
    """The maps and the p of a result that tests compare, None for what was
    not computed."""
    main = r.tfce if r.tfce is not None else r.fwe
    return {
        "fwe.p_fwe": None if r.fwe is None else r.fwe.p_fwe,
        "tfce.p_fwe": None if r.tfce is None else r.tfce.p_fwe,
        "tfce.p_unc": None if r.tfce is None else r.tfce.p_unc,
        "fdr.q": None if r.fdr is None else r.fdr.q,
        "p": None if main is None else main.p,
    }


def min_p_by_hand(nulls):
    """The definition of `min_p_value` on nulls in draw order, draw 0 the
    observed: `p_k(b) = #{b' : s_k(b') >= s_k(b)} / B`, `m(b) = min_k p_k(b)`,
    p = `#{b : m(b) <= m(0)} / B`."""
    s = np.array(nulls)
    b = s.shape[1]
    p = (s[:, None, :] >= s[:, :, None]).sum(axis=2) / b  # p[k, draw, other draw]
    m = p.min(axis=0)
    return (m <= m[0]).sum() / b


# --- save and load ---------------------------------------------------------


def runs(vol, x, conf):
    """One call of every method and both TFCE modes, keyed by a label; each
    takes the keywords of the call."""
    x_nan = x.copy()
    x_nan[2] = np.nan
    beh, beh_nan = ns.Behavior(x, confounds=conf), ns.Behavior(x_nan, confounds=conf)

    def no_params(kw):
        return {k: v for k, v in kw.items() if k != "params"}

    return {
        "glm": lambda **kw: vol.glm(beh).tfce(**kw),
        "glm without TFCE, a NaN row": lambda **kw: vol.glm(beh_nan).fwe(**no_params(kw)),
        "one_sample": lambda **kw: vol.one_sample(ns.Behavior(confounds=conf)).tfce(**kw),
        "mean_test": lambda **kw: vol.mean_test(beh, **no_params(kw)),
    }


@pytest.mark.filterwarnings("ignore:1 of 20 rows have a NaN:UserWarning")
def test_save_load_round_trip(tmp_path):
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    params = {"weighting": "smith_nichols", "start": 0.1, "step": 0.25, "e": 0.6, "h": 1.5}
    kw = dict(tail="negative", params=params, seed=2**64 - 3)
    for label, run in runs(vol, x, conf).items():
        short = run(n_perm=30, **kw)
        path = tmp_path / "null.result"
        short.save(path)
        back = ns.Results.load(path)
        assert_same(back, short)
        for name, v in props(short).items():
            u = props(back)[name]
            assert (u is None and v is None) or np.array_equal(u, v), (label, name)
        assert back.origin is None and back.rows.dtype == np.int64, label
        # What extend needs came back too: the loaded result continues to the
        # bits of one long run.
        assert_same(run(n_perm=90, extend=back, **kw), run(n_perm=90, **kw))
    # The name is used as given, a string path works, and a loaded result
    # saves again.
    assert [p.name for p in tmp_path.iterdir()] == ["null.result"]
    back.save(str(tmp_path / "again.npz"))
    assert_same(ns.Results.load(str(tmp_path / "again.npz")), back)


def test_load_refuses_other_format(tmp_path):
    dom, y, x, conf = make()
    ns.Volume(y, dom).glm(ns.Behavior(x)).tfce(n_perm=20).save(tmp_path / "r.npz")
    with np.load(tmp_path / "r.npz") as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    meta["format"] = 3
    np.savez(tmp_path / "old.npz", meta=np.array(json.dumps(meta)), **arrays)
    with pytest.raises(ValueError, match="file format 3; this version reads format 4 only"):
        ns.Results.load(tmp_path / "old.npz")


def test_load_refuses_a_file_that_is_not_a_saved_result(tmp_path):
    np.savez(tmp_path / "other.npz", t=np.zeros(3))
    with pytest.raises(ValueError, match="not a saved result"):
        ns.Results.load(tmp_path / "other.npz")
    np.save(tmp_path / "plain.npy", np.zeros(3))
    with pytest.raises(ValueError, match="not a saved result"):
        ns.Results.load(tmp_path / "plain.npy")
    (tmp_path / "text.npz").write_text("not an archive")
    with pytest.raises(ValueError):
        ns.Results.load(tmp_path / "text.npz")
    arrays = {k: np.zeros(3) for k in ("stat", "rows", "null_t")}
    # Every array present, but the meta is not the dict `save` writes.
    for meta, match in (("{}", "no format"), ("[]", "no format"), ("not json", "no format"),
                        ('{"format": 4}', "no meta entry")):
        np.savez(tmp_path / "meta.npz", meta=np.array(meta), **arrays)
        with pytest.raises(ValueError, match=f"not a saved result: .*{match}"):
            ns.Results.load(tmp_path / "meta.npz")
    # A result with TFCE whose TFCE arrays are missing.
    meta = {"format": 4, "method": "glm", "settings": {"tail": "two_sided", "tfce": True,
            "params": None, "c": 0}, "seed": 1, "n_perm": 3, "df": 1, "n_nuisance": 1, "failed": 0}
    np.savez(tmp_path / "meta.npz", meta=np.array(json.dumps(meta)), **arrays)
    with pytest.raises(ValueError, match="not a saved result: no entry"):
        ns.Results.load(tmp_path / "meta.npz")


def test_failed_draws(tmp_path):
    """A binary `x` orthogonal to a binary confound: the draws that shuffle
    `x` onto the confound (or one minus it) fail. They are NaN in both nulls,
    counted in `failed`, which survives save and load and adds up under
    `extend`."""
    y = np.random.default_rng(0).standard_normal((8, 10))
    dom = ns.Domain.from_volume((10, 1, 1))
    x = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    conf = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=float).reshape(8, 1)
    vol = ns.Volume(y, dom)
    fit = vol.glm(ns.Behavior(x, confounds=conf))
    r = fit.tfce(n_perm=200)
    assert r.failed > 0
    assert r.failed == np.isnan(r.fwe.null).sum() == np.isnan(r.tfce.null).sum()
    r.save(tmp_path / "r.npz")
    assert ns.Results.load(tmp_path / "r.npz").failed == r.failed
    short = fit.tfce(n_perm=100)
    assert fit.tfce(n_perm=200, extend=short).failed == r.failed
    assert vol.one_sample().tfce(n_perm=50).failed == 0


# --- extend ----------------------------------------------------------------


def test_extend_refusals():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    fit = vol.glm(beh)
    stored = fit.tfce(seed=11, n_perm=40)
    kw = dict(seed=11, n_perm=80, extend=stored)
    # The budget is the total, and the message states the stored number.
    for n_perm in (40, 39, 1):
        with pytest.raises(ValueError, match="extend already has 40 draws"):
            fit.tfce(seed=11, n_perm=n_perm, extend=stored)
    with pytest.raises(ValueError, match="extend is a result of glm, not of one_sample"):
        vol.one_sample(ns.Behavior(confounds=conf)).tfce(**kw)
    with pytest.raises(ValueError, match="extend is a result of glm, not of mean_test"):
        vol.mean_test(beh, **kw)
    with pytest.raises(ValueError, match="tail is 'positive' here and 'two_sided' in extend"):
        fit.tfce(tail="positive", **kw)
    for params in ("nilearn", {"weighting": "exact", "e": 0.6}, {"weighting": "exact", "start": 0.5}):
        with pytest.raises(ValueError, match="settings are not those of extend: params is"):
            fit.tfce(params=params, **kw)
    with pytest.raises(ValueError, match="c is 1 here and 2 in extend"):
        vol.glm(ns.Behavior(x, confounds=conf[:, :1])).tfce(**kw)
    x_nan = x.copy()
    x_nan[0] = np.nan
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="rows are not those of extend: "
                                                  "this call uses 19 rows, extend used 20"):
        vol.glm(ns.Behavior(x_nan, confounds=conf)).tfce(**kw)
    with pytest.raises(ValueError, match=r"seed 12 is not the seed of extend \(11\)"):
        fit.tfce(seed=12, n_perm=80, extend=stored)
    # What only the engine sees: other data, another design of the same
    # shape, another domain.
    cannot = "cannot be continued"
    y2 = y.copy()
    y2[0, 0] += 1e-9
    with pytest.raises(ValueError, match=cannot):
        ns.Volume(y2, dom).glm(beh).tfce(**kw)
    with pytest.raises(ValueError, match=cannot):
        vol.glm(ns.Behavior(x[::-1].copy(), confounds=conf)).tfce(**kw)
    with pytest.raises(ValueError, match=cannot):
        vol.glm(ns.Behavior(x, confounds=conf[::-1].copy())).tfce(**kw)
    small = ns.Domain.from_volume((5, 4, 2))
    with pytest.raises(ValueError, match=cannot):
        ns.Volume(y[:, : small.n_nodes], small).glm(beh).tfce(**kw)
    # Nothing above changed the stored result: it still extends.
    assert fit.tfce(seed=11, n_perm=41, extend=stored).n_perm == 41


def test_results_are_immutable():
    dom, y, x, conf = make()
    r = ns.Volume(y, dom).glm(ns.Behavior(x)).tfce(n_perm=20)
    for name in ("stat", "method", "seed", "n_perm", "fwe", "tfce"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(r, name, 0)


# --- min_p_value -----------------------------------------------------------


def test_min_p_value_matches_numpy():
    dom, y, x, conf = make()
    x2 = np.random.default_rng(1).standard_normal(len(x))
    vol = ns.Volume(y, dom)
    rs = [vol.glm(ns.Behavior(x)).tfce(n_perm=200), vol.glm(ns.Behavior(x)).fwe(n_perm=200),
          vol.glm(ns.Behavior(x2)).tfce(n_perm=200)]
    tests = [rs[0].tfce, rs[1].fwe, rs[2].tfce]
    assert ns.min_p_value(tests) == min_p_by_hand([t.null for t in tests])


def test_min_p_value_one_sample_family():
    dom, y, x, conf = make()
    # Random sign flips (2**20 patterns) and all 2**8 patterns.
    for data, z in ((y + 0.3, conf), (y[:8] + 0.3, conf[:8, :1])):
        vol = ns.Volume(data, dom)
        rs = [vol.one_sample().tfce(n_perm=1000), vol.one_sample(ns.Behavior(confounds=z)).tfce(n_perm=1000)]
        assert rs[0].n_perm == (1000 if len(data) == 20 else 256)
        tests = [r.tfce for r in rs]
        assert ns.min_p_value(tests) == min_p_by_hand([t.null for t in tests])
    vol = ns.Volume(y, dom)
    with pytest.raises(ValueError, match=r"mix sign flips \(one_sample\) and permutations"):
        ns.min_p_value([vol.glm(ns.Behavior(x)).tfce(n_perm=200).tfce, vol.one_sample().tfce(n_perm=200).tfce])


def test_min_p_value_refusals():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    fit = vol.glm(ns.Behavior(x))
    a = fit.tfce(n_perm=100).tfce
    x_nan = x.copy()
    x_nan[0] = np.nan
    with pytest.warns(UserWarning):
        fewer = vol.glm(ns.Behavior(x_nan)).tfce(n_perm=100).tfce
    for other, match in ((fit.tfce(seed=1, n_perm=100).tfce, "seed differs between the tests: 2809 and 1"),
                         (fit.tfce(n_perm=101).tfce, "n_perm differs between the tests: 100 and 101"),
                         (fewer, r"rows differ between the tests \(20 and 19 rows used\)")):
        with pytest.raises(ValueError, match=match):
            ns.min_p_value([a, other])
    with pytest.raises(ValueError, match="tests is empty"):
        ns.min_p_value([])


# --- summary ---------------------------------------------------------------


def test_summary_rows():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    fit = vol.glm(ns.Behavior(x, confounds=conf))
    rs = [fit.tfce(n_perm=200), fit.fwe(n_perm=200), vol.mean_test(ns.Behavior(x), n_perm=200)]
    rows = ns.summary(rs)
    keys = ["method", "settings", "n_used", "seed", "n_perm", "p", "n_fwe_tfce", "n_fwe", "n_fdr"]
    assert [list(row) for row in rows] == [keys] * 3
    for row, r in zip(rows, rs):
        main = r.tfce if r.tfce is not None else r.fwe
        assert (row["method"], row["settings"], row["n_used"], row["seed"], row["n_perm"], row["p"]) == (
            r.method, r.settings, 20, 2809, 200, main.p)
        assert row["n_fwe_tfce"] == (None if r.tfce is None else int(np.sum(r.tfce.p_fwe <= 0.05)))
        assert row["n_fwe"] == int(np.sum(r.fwe.p_fwe <= 0.05))
        assert row["n_fdr"] == int(np.sum(r.fdr.q <= 0.05))
    # The data have an effect, so the counts are not all 0.
    assert rows[0]["n_fwe_tfce"] > 0 and rows[0]["n_fdr"] > 0


# --- z, tfce.q_fdr, p and the print -----------------------------------------


@pytest.mark.parametrize("tfce", [True, False])
def test_z_is_the_margin_over_the_shuffles(tfce):
    dom, y, x, conf = make()
    fit = ns.Volume(y, dom).glm(ns.Behavior(x, confounds=conf))
    infer = fit.tfce if tfce else fit.fwe
    r = infer(n_perm=200)
    test = r.tfce if tfce else r.fwe
    s = test.null
    want = (s[0] - s[1:].mean()) / s[1:].std()
    assert test.z == pytest.approx(want, rel=1e-12)
    one = ns.Volume(y, dom).glm(ns.Behavior(x))
    one = (one.tfce if tfce else one.fwe)(n_perm=1)
    assert np.isnan((one.tfce if tfce else one.fwe).z)


def test_q_fdr_tfce_is_bh_of_p_unc():
    scipy_stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    fit = ns.Volume(y, dom).glm(ns.Behavior(x, confounds=conf))
    r = fit.tfce(n_perm=200)
    np.testing.assert_allclose(r.tfce.q_fdr, scipy_stats.false_discovery_control(r.tfce.p_unc, method="bh"),
                               rtol=1e-12, atol=0)
    assert fit.fwe(n_perm=50).tfce is None


@pytest.mark.parametrize("method", ["glm", "glm without TFCE", "mean_test"])
def test_p_is_the_own_permutation_p(method):
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    r = {"glm": lambda: vol.glm(beh).tfce(n_perm=200),
         "glm without TFCE": lambda: vol.glm(beh).fwe(n_perm=200),
         "mean_test": lambda: vol.mean_test(beh, n_perm=200)}[method]()
    if method == "mean_test":
        want = r.fwe.p_fwe[0]
    elif r.tfce is not None:
        want = r.tfce.p_fwe.min()
    else:
        want = r.fwe.p_fwe.min()
    assert (r.tfce if r.tfce is not None else r.fwe).p == want


def test_print_of_a_result():
    from neurostats.results.results import _fmt_p, _fmt_z

    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    r = vol.glm(beh).tfce(n_perm=50)
    v = dom.n_nodes

    def row(label, fwe):
        counts = ["–" if fwe is None else f"{int((fwe <= lv).sum()):,}" for lv in (0.05, 0.2)]
        return "  " + label.ljust(7) + "".join(c.rjust(10) for c in counts)

    head = ["glm · n = 20 · seed 2809 · 50 permutations · two-sided",
            f"p = {_fmt_p(r.tfce.p)}   z = {_fmt_z(r.tfce.z)}"]
    table = [f"nodes (of {v:,})".rjust(29),
             "  " + "map".ljust(7) + "FWE .05".rjust(10) + "FWE .2".rjust(10)]
    tfce_row = row("TFCE", r.tfce.p_fwe)
    max_row = row("max t", r.fwe.p_fwe)
    assert str(r).splitlines() == head + table + [tfce_row, max_row]
    # The data have an effect, so the counts are not all 0.
    assert int((r.tfce.p_fwe <= 0.05).sum()) > 0

    no_tfce = vol.glm(beh).fwe(n_perm=50)
    lines = str(no_tfce).splitlines()
    assert len(lines) == 5 and lines[-1] == row("max t", no_tfce.fwe.p_fwe)
    assert str(vol.mean_test(beh, n_perm=50)).splitlines()[0] == (
        "mean_test · n = 20 · seed 2809 · 50 permutations · two-sided")
    assert len(str(vol.mean_test(beh, n_perm=50)).splitlines()) == 2


def test_formatting_helpers():
    from neurostats.results.results import _fmt_n, _fmt_p, _fmt_z

    assert [_fmt_p(x) for x in (0.0009, 0.001, 0.0123, 0.92, 1.0)] == ["< 0.001", "0.001", "0.012", "0.92", "1"]
    assert [_fmt_z(x) for x in (-1.24, 4.56, float("nan"))] == ["−1.2", "4.6", "–"]
    assert [_fmt_n(k) for k in (0, 5486, None)] == ["0", "5,486", "–"]
