"""`Result`: save and load, the refusals of `extend`, immutability, and the
functions over several results, `min_p_value` and `summary`."""

import dataclasses
import json

import numpy as np
import pytest
from test_ols import assert_same, make

import neurostats as ns

PROPS = ("p_fwe", "p_fwe_tfce", "p_tfce", "q_fdr", "p")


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


def runs(bd, x, conf):
    """One call of every method and both TFCE modes, keyed by a label; each
    takes the keywords of the call."""
    x_nan = x.copy()
    x_nan[2] = np.nan
    return {
        "ols": lambda **kw: bd.ols(x, conf, **kw),
        "ols without TFCE, a NaN row": lambda **kw: bd.ols(x_nan, conf, tfce=False, **kw),
        "one_sample": lambda **kw: bd.one_sample(conf, **kw),
        "mean_test": lambda **kw: bd.mean_test(x, conf, **{k: v for k, v in kw.items() if k != "params"}),
    }


@pytest.mark.filterwarnings("ignore:1 of 20 rows have a NaN:UserWarning")
def test_save_load_round_trip(tmp_path):
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    params = {"weighting": "smith_nichols", "start": 0.1, "step": 0.25, "e": 0.6, "h": 1.5}
    kw = dict(tail="negative", params=params, seed=2**64 - 3)
    for label, run in runs(bd, x, conf).items():
        short = run(n_perm=30, **kw)
        path = tmp_path / "null.result"
        short.save(path)
        back = ns.Result.load(path)
        assert_same(back, short)
        for name in PROPS:
            u, v = getattr(back, name), getattr(short, name)
            assert (u is None and v is None) or np.array_equal(u, v), (label, name)
        assert back.origin is None and back.rows.dtype == np.int64, label
        # What extend needs came back too: the loaded result continues to the
        # bits of one long run.
        assert_same(run(n_perm=90, extend=back, **kw), run(n_perm=90, **kw))
    # The name is used as given, a string path works, and a loaded result
    # saves again.
    assert [p.name for p in tmp_path.iterdir()] == ["null.result"]
    back.save(str(tmp_path / "again.npz"))
    assert_same(ns.Result.load(str(tmp_path / "again.npz")), back)


def test_load_refuses_other_format(tmp_path):
    dom, y, x, conf = make()
    ns.BrainData(y, dom).ols(x, n_perm=20).save(tmp_path / "r.npz")
    with np.load(tmp_path / "r.npz") as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    meta["format"] = 2
    np.savez(tmp_path / "old.npz", meta=np.array(json.dumps(meta)), **arrays)
    with pytest.raises(ValueError, match="file format 2; this version reads format 3 only"):
        ns.Result.load(tmp_path / "old.npz")


def test_load_refuses_a_file_that_is_not_a_saved_result(tmp_path):
    np.savez(tmp_path / "other.npz", t=np.zeros(3))
    with pytest.raises(ValueError, match="not a saved result"):
        ns.Result.load(tmp_path / "other.npz")
    np.save(tmp_path / "plain.npy", np.zeros(3))
    with pytest.raises(ValueError, match="not a saved result"):
        ns.Result.load(tmp_path / "plain.npy")
    (tmp_path / "text.npz").write_text("not an archive")
    with pytest.raises(ValueError):
        ns.Result.load(tmp_path / "text.npz")
    arrays = {k: np.zeros(3) for k in ("t", "rows", "null_max_t")}
    # Every array present, but the meta is not the dict `save` writes.
    for meta, match in (("{}", "no format"), ("[]", "no format"), ("not json", "no format"),
                        ('{"format": 3}', "no meta entry")):
        np.savez(tmp_path / "meta.npz", meta=np.array(meta), **arrays)
        with pytest.raises(ValueError, match=f"not a saved result: .*{match}"):
            ns.Result.load(tmp_path / "meta.npz")
    # A result with TFCE whose TFCE arrays are missing.
    meta = {"format": 3, "method": "ols", "settings": {"tail": "two_sided", "tfce": True,
            "params": None, "c": 0}, "seed": 1, "n_perm": 3, "df": 1, "q": 1, "failed": 0}
    np.savez(tmp_path / "meta.npz", meta=np.array(json.dumps(meta)), **arrays)
    with pytest.raises(ValueError, match="not a saved result: no entry"):
        ns.Result.load(tmp_path / "meta.npz")


def test_failed_draws(tmp_path):
    """A binary `x` orthogonal to a binary confound: the draws that shuffle
    `x` onto the confound (or one minus it) fail. They are NaN in both nulls,
    counted in `failed`, which survives save and load and adds up under
    `extend`."""
    y = np.random.default_rng(0).standard_normal((8, 10))
    dom = ns.Domain.from_volume((10, 1, 1))
    x = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    conf = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=float).reshape(8, 1)
    bd = ns.BrainData(y, dom)
    r = bd.ols(x, conf, n_perm=200)
    assert r.failed > 0
    assert r.failed == np.isnan(r.null_max_t).sum() == np.isnan(r.null_max_tfce).sum()
    r.save(tmp_path / "r.npz")
    assert ns.Result.load(tmp_path / "r.npz").failed == r.failed
    short = bd.ols(x, conf, n_perm=100)
    assert bd.ols(x, conf, n_perm=200, extend=short).failed == r.failed
    assert bd.one_sample(n_perm=50).failed == 0


# --- extend ----------------------------------------------------------------


def test_extend_refusals():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    stored = bd.ols(x, conf, seed=11, n_perm=40)
    kw = dict(seed=11, n_perm=80, extend=stored)
    # The budget is the total, and the message states the stored number.
    for n_perm in (40, 39, 1):
        with pytest.raises(ValueError, match="extend already has 40 draws"):
            bd.ols(x, conf, seed=11, n_perm=n_perm, extend=stored)
    with pytest.raises(ValueError, match="extend is a result of ols, not of one_sample"):
        bd.one_sample(conf, **kw)
    with pytest.raises(ValueError, match="extend is a result of ols, not of mean_test"):
        bd.mean_test(x, conf, **kw)
    with pytest.raises(ValueError, match="tail is 'positive' here and 'two_sided' in extend"):
        bd.ols(x, conf, tail="positive", **kw)
    for params in ("nilearn", {"weighting": "exact", "e": 0.6}, {"weighting": "exact", "start": 0.5}):
        with pytest.raises(ValueError, match="settings are not those of extend: params is"):
            bd.ols(x, conf, params=params, **kw)
    with pytest.raises(ValueError, match="c is 1 here and 2 in extend"):
        bd.ols(x, conf[:, :1], **kw)
    x_nan = x.copy()
    x_nan[0] = np.nan
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="rows are not those of extend: "
                                                  "this call uses 19 rows, extend used 20"):
        bd.ols(x_nan, conf, **kw)
    with pytest.raises(ValueError, match=r"seed 12 is not the seed of extend \(11\)"):
        bd.ols(x, conf, seed=12, n_perm=80, extend=stored)
    # What only the engine sees: other data, another design of the same
    # shape, another domain.
    cannot = "cannot be continued"
    y2 = y.copy()
    y2[0, 0] += 1e-9
    with pytest.raises(ValueError, match=cannot):
        ns.BrainData(y2, dom).ols(x, conf, **kw)
    with pytest.raises(ValueError, match=cannot):
        bd.ols(x[::-1].copy(), conf, **kw)
    with pytest.raises(ValueError, match=cannot):
        bd.ols(x, conf[::-1].copy(), **kw)
    small = ns.Domain.from_volume((5, 4, 2))
    with pytest.raises(ValueError, match=cannot):
        ns.BrainData(y[:, : small.n_nodes], small).ols(x, conf, **kw)
    # Nothing above changed the stored result: it still extends.
    assert bd.ols(x, conf, seed=11, n_perm=41, extend=stored).n_perm == 41


def test_results_are_immutable():
    dom, y, x, conf = make()
    r = ns.BrainData(y, dom).ols(x, n_perm=20)
    for name in ("t", "method", "seed", "n_perm", "p", "p_fwe"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(r, name, 0)


# --- min_p_value -----------------------------------------------------------


def test_min_p_value_matches_numpy():
    dom, y, x, conf = make()
    x2 = np.random.default_rng(1).standard_normal(len(x))
    bd = ns.BrainData(y, dom)
    rs = [bd.ols(x, n_perm=200), bd.ols(x, tfce=False, n_perm=200), bd.ols(x2, n_perm=200)]
    nulls = [rs[0].null_max_tfce, rs[1].null_max_t, rs[2].null_max_tfce]
    assert ns.min_p_value(rs) == min_p_by_hand(nulls)


def test_min_p_value_one_sample_family():
    dom, y, x, conf = make()
    # Random sign flips (2**20 patterns) and all 2**8 patterns.
    for data, z in ((y + 0.3, conf), (y[:8] + 0.3, conf[:8, :1])):
        bd = ns.BrainData(data, dom)
        rs = [bd.one_sample(n_perm=1000), bd.one_sample(z, n_perm=1000)]
        assert rs[0].n_perm == (1000 if len(data) == 20 else 256)
        assert ns.min_p_value(rs) == min_p_by_hand([r.null_max_tfce for r in rs])
    bd = ns.BrainData(y, dom)
    with pytest.raises(ValueError, match=r"mix sign flips \(one_sample\) and permutations"):
        ns.min_p_value([bd.ols(x, n_perm=200), bd.one_sample(n_perm=200)])


def test_min_p_value_refusals():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    a = bd.ols(x, n_perm=100)
    x_nan = x.copy()
    x_nan[0] = np.nan
    with pytest.warns(UserWarning):
        fewer = bd.ols(x_nan, n_perm=100)
    for other, match in ((bd.ols(x, seed=1, n_perm=100), "seed differs between the results: 2809 and 1"),
                         (bd.ols(x, n_perm=101), "n_perm differs between the results: 100 and 101"),
                         (fewer, r"rows differ between the results \(20 and 19 rows used\)")):
        with pytest.raises(ValueError, match=match):
            ns.min_p_value([a, other])
    with pytest.raises(ValueError, match="results is empty"):
        ns.min_p_value([])


# --- summary ---------------------------------------------------------------


def test_summary_rows():
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    rs = [bd.ols(x, conf, n_perm=200), bd.ols(x, tfce=False, n_perm=200), bd.mean_test(x, n_perm=200)]
    rows = ns.summary(rs)
    keys = ["method", "settings", "n_used", "seed", "n_perm", "p", "n_fwe_tfce", "n_fwe", "n_fdr"]
    assert [list(row) for row in rows] == [keys] * 3
    for row, r in zip(rows, rs):
        assert (row["method"], row["settings"], row["n_used"], row["seed"], row["n_perm"], row["p"]) == (
            r.method, r.settings, 20, 2809, 200, r.p)
        assert row["n_fwe_tfce"] == (None if r.p_fwe_tfce is None else int(np.sum(r.p_fwe_tfce <= 0.05)))
        assert row["n_fwe"] == int(np.sum(r.p_fwe <= 0.05))
        assert row["n_fdr"] == int(np.sum(r.q_fdr <= 0.05))
    # The data have an effect, so the counts are not all 0.
    assert rows[0]["n_fwe_tfce"] > 0 and rows[0]["n_fdr"] > 0


# --- z, q_fdr_tfce, p and the print -----------------------------------------


@pytest.mark.parametrize("tfce", [True, False])
def test_z_is_the_margin_over_the_shuffles(tfce):
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    r = bd.ols(x, conf, tfce=tfce, n_perm=200)
    s = r.null_max_tfce if tfce else r.null_max_t
    want = (s[0] - s[1:].mean()) / s[1:].std()
    assert r.z == pytest.approx(want, rel=1e-12)
    assert np.isnan(bd.ols(x, tfce=tfce, n_perm=1).z)


def test_q_fdr_tfce_is_bh_of_p_tfce():
    scipy_stats = pytest.importorskip("scipy.stats")
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    r = bd.ols(x, conf, n_perm=200)
    np.testing.assert_allclose(r.q_fdr_tfce, scipy_stats.false_discovery_control(r.p_tfce, method="bh"),
                               rtol=1e-12, atol=0)
    assert bd.ols(x, conf, tfce=False, n_perm=50).q_fdr_tfce is None


@pytest.mark.parametrize("method", ["ols", "ols without TFCE", "mean_test"])
def test_p_is_the_own_permutation_p(method):
    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    r = {"ols": lambda: bd.ols(x, conf, n_perm=200),
         "ols without TFCE": lambda: bd.ols(x, conf, tfce=False, n_perm=200),
         "mean_test": lambda: bd.mean_test(x, conf, n_perm=200)}[method]()
    if method == "mean_test":
        want = r.p_fwe[0]
    elif r.p_fwe_tfce is not None:
        want = r.p_fwe_tfce.min()
    else:
        want = r.p_fwe.min()
    assert r.p == want


def test_print_of_a_result():
    from neurostats._result import _fmt_p, _fmt_z

    dom, y, x, conf = make()
    bd = ns.BrainData(y, dom)
    r = bd.ols(x, conf, n_perm=50)
    v = dom.n_nodes

    def row(label, fwe):
        counts = ["–" if fwe is None else f"{int((fwe <= lv).sum()):,}" for lv in (0.05, 0.2)]
        return "  " + label.ljust(7) + "".join(c.rjust(10) for c in counts)

    head = ["ols · n = 20 · seed 2809 · 50 permutations · two-sided",
            f"p = {_fmt_p(r.p)}   z = {_fmt_z(r.z)}"]
    table = [f"nodes (of {v:,})".rjust(29),
             "  " + "map".ljust(7) + "FWE .05".rjust(10) + "FWE .2".rjust(10)]
    tfce_row = row("TFCE", r.p_fwe_tfce)
    max_row = row("max t", r.p_fwe)
    assert str(r).splitlines() == head + table + [tfce_row, max_row]
    # The data have an effect, so the counts are not all 0.
    assert int((r.p_fwe_tfce <= 0.05).sum()) > 0

    no_tfce = bd.ols(x, conf, tfce=False, n_perm=50)
    lines = str(no_tfce).splitlines()
    assert len(lines) == 5 and lines[-1] == row("max t", no_tfce.p_fwe)
    assert str(bd.mean_test(x, conf, n_perm=50)).splitlines()[0] == (
        "mean_test · n = 20 · seed 2809 · 50 permutations · two-sided")
    assert len(str(bd.mean_test(x, conf, n_perm=50)).splitlines()) == 2


def test_formatting_helpers():
    from neurostats._result import _fmt_n, _fmt_p, _fmt_z

    assert [_fmt_p(x) for x in (0.0009, 0.001, 0.0123, 0.92, 1.0)] == ["< 0.001", "0.001", "0.012", "0.92", "1"]
    assert [_fmt_z(x) for x in (-1.24, 4.56, float("nan"))] == ["−1.2", "4.6", "–"]
    assert [_fmt_n(k) for k in (0, 5486, None)] == ["0", "5,486", "–"]
