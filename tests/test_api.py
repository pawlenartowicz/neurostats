"""`Volume`, `Behavior` and `Fit`: rows paired by id, group scores, the
refusals of the data classes, and inference after the fit (`stat`, the
shared draws of `fwe` and `tfce`, `fdr` without draws, save, load and
`extend` after each call)."""

import warnings

import numpy as np
import pytest
from test_glm import assert_same

import neurostats as ns

N = 20
B = 60


def make(seed=0, n=N):
    rng = np.random.default_rng(seed)
    dom = ns.Domain.from_volume((5, 4, 3))
    x = rng.standard_normal(n)
    conf = rng.standard_normal((n, 2))
    y = rng.standard_normal((n, dom.n_nodes))
    y[:, :8] += 0.8 * x[:, None]
    return dom, y, x, conf


IDS = [f"s{i:02d}" for i in range(N)]


# --- rows paired by id --------------------------------------------------------


def test_shuffled_rows_with_ids_give_the_ordered_result():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom, ids=IDS)
    order = np.random.default_rng(1).permutation(N)
    ordered = vol.glm(ns.Behavior(x, confounds=conf, ids=IDS)).tfce(n_perm=B)
    shuffled = vol.glm(ns.Behavior(x[order], confounds=conf[order], ids=[IDS[i] for i in order])).tfce(n_perm=B)
    assert_same(ordered, shuffled)
    # Without ids the rows pair by position, so the shuffle changes the map.
    plain = ns.Volume(y, dom).glm(ns.Behavior(x[order], confounds=conf[order])).tfce(n_perm=B)
    assert not np.array_equal(plain.stat, ordered.stat)


def test_ids_missing_on_either_side():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom, ids=IDS)
    # Behaviour lacks brain rows 3 and 7, and has two rows with no brain row.
    keep = [i for i in range(N) if i not in (3, 7)]
    beh = ns.Behavior(np.r_[x[keep], 0.0, 1.0], ids=[IDS[i] for i in keep] + ["x1", "x2"])
    with pytest.warns(UserWarning) as rec:
        res = vol.glm(beh).fwe(n_perm=B)
    msgs = [str(w.message) for w in rec]
    assert msgs == ["2 of 20 brain rows have no Behavior row and are left out; "
                    "2 of 20 Behavior rows have no brain row and are not used"]
    np.testing.assert_array_equal(res.rows, keep)
    # The rows left out are those of a NaN score, with the same draws.
    xn = x.copy()
    xn[[3, 7]] = np.nan
    with pytest.warns(UserWarning, match="2 of 20 rows have a NaN"):
        nan = ns.Volume(y, dom).glm(ns.Behavior(xn)).fwe(n_perm=B)
    assert_same(res, nan)


def test_a_nan_beside_a_missing_id_is_counted_apart():
    dom, y, x, _ = make()
    vol = ns.Volume(y, dom, ids=IDS)
    xn = x.copy()
    xn[5] = np.nan
    beh = ns.Behavior(xn[1:], ids=IDS[1:])
    with pytest.warns(UserWarning) as rec:
        res = vol.glm(beh).fdr()
    assert sorted(str(w.message) for w in rec) == [
        "1 of 20 brain rows have no Behavior row and are left out; 0 of 19 Behavior rows have no brain row "
        "and are not used",
        "1 of 20 rows have a NaN in the score or the confounds and are left out",
    ]
    np.testing.assert_array_equal(res.rows, [i for i in range(1, N) if i != 5])


def test_ids_on_one_side_or_none_in_common_raise():
    dom, y, x, _ = make()
    with pytest.raises(ValueError, match="only the Volume has ids"):
        ns.Volume(y, dom, ids=IDS).glm(ns.Behavior(x))
    with pytest.raises(ValueError, match="only the Behavior has ids"):
        ns.Volume(y, dom).glm(ns.Behavior(x, ids=IDS))
    with pytest.raises(ValueError, match="no id in common"):
        ns.Volume(y, dom, ids=IDS).glm(ns.Behavior(x, ids=[f"t{i}" for i in range(N)]))


@pytest.mark.parametrize("ids, match", [
    (IDS[:-1], "one per row"),
    (IDS[:-1] + [IDS[0]], "duplicates"),
    (IDS[:-1] + [None], "strings or integers"),
    (IDS[:-1] + [1.5], "strings or integers"),
])
def test_bad_ids_raise(ids, match):
    dom, y, x, _ = make()
    with pytest.raises(ValueError, match=match):
        ns.Volume(y, dom, ids=ids)
    with pytest.raises(ValueError, match=match):
        ns.Behavior(x, ids=ids)


def test_integer_ids_pair_rows():
    dom, y, x, _ = make()
    ids = list(range(100, 100 + N))
    a = ns.Volume(y, dom, ids=np.array(ids)).glm(ns.Behavior(x[::-1], ids=ids[::-1])).fdr()
    b = ns.Volume(y, dom).glm(ns.Behavior(x)).fdr()
    np.testing.assert_array_equal(a.stat, b.stat)


# --- Behavior -----------------------------------------------------------------


@pytest.mark.parametrize("levels", [("a", "b"), (False, True)])
def test_two_levels_give_the_result_of_the_0_1_score(levels):
    dom, y, _, conf = make()
    g = np.arange(N) % 2
    score = [levels[k] for k in g]
    beh = ns.Behavior(score, confounds=conf)
    assert beh.levels == {"score": levels}
    vol = ns.Volume(y, dom)
    assert_same(vol.glm(beh).tfce(n_perm=B), vol.glm(ns.Behavior(g.astype(float), confounds=conf)).tfce(n_perm=B))


def test_levels_are_sorted_and_none_is_missing():
    beh = ns.Behavior(["young", "old", None, "old"])
    assert beh.levels == {"score": ("old", "young")}
    np.testing.assert_array_equal(beh.score, [1.0, 0.0, np.nan, 0.0])


@pytest.mark.parametrize("score, n", [(["a"] * 4, 1), (["a", "b", "c", "a"], 3)])
def test_other_numbers_of_levels_raise(score, n):
    with pytest.raises(ValueError, match=f"exactly two levels, got {n}"):
        ns.Behavior(score)


def test_behavior_refusals():
    with pytest.raises(ValueError, match="needs a score, confounds, or both"):
        ns.Behavior()
    with pytest.raises(ValueError, match="score holds an infinite value"):
        ns.Behavior([1.0, np.inf])
    with pytest.raises(ValueError, match="confounds holds an infinite value"):
        ns.Behavior([1.0, 2.0], confounds=[0.0, -np.inf])
    with pytest.raises(ValueError, match="different numbers of rows"):
        ns.Behavior([1.0, 2.0], confounds=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="must be 1-D"):
        ns.Behavior(np.array([["a", "b"], ["a", "b"]]))


# --- text confounds -----------------------------------------------------------


def test_text_confound_with_three_levels():
    beh = ns.Behavior(confounds=["a", "c", "b", "a"])
    assert np.array_equal(beh.confounds, [[0, 0], [0, 1], [1, 0], [0, 0]])
    assert beh.levels == {0: ("a", "b", "c")}


@pytest.mark.parametrize("as_array", [False, True])
def test_mixed_confounds(as_array):
    age, sex = [30.0, 40.0, 50.0], ["M", "F", "M"]
    given = np.array([age, sex], dtype=object).T if as_array else [np.array(age), sex]
    beh = ns.Behavior([1.0, 2.0, 3.0], confounds=given)
    assert np.array_equal(beh.confounds, [[30, 1], [40, 0], [50, 1]])
    assert beh.levels == {1: ("F", "M")}


def test_missing_level_leaves_the_row_out():
    dom, y, x, _ = make()
    sex = ["M", "F"] * (len(x) // 2)
    sex[3] = None
    beh = ns.Behavior(x, confounds=sex)
    with pytest.warns(UserWarning, match="1 of"):
        assert 3 not in ns.Volume(y, dom).glm(beh).rows


@pytest.mark.parametrize("bad, match", [(["a", "a"], "one level"), (["a", 1.0], "mixes text and numbers")])
def test_bad_text_confounds_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        ns.Behavior([1.0, 2.0], confounds=bad)


def test_factor_gives_the_result_of_its_0_1_columns():
    dom, y, x, _ = make()
    site = [["a", "b", "c"][i % 3] for i in range(len(x))]
    coded = np.array([[s == "b", s == "c"] for s in site], dtype=float)
    vol = ns.Volume(y, dom)
    assert np.array_equal(vol.glm(ns.Behavior(x, confounds=site)).stat,
                          vol.glm(ns.Behavior(x, confounds=coded)).stat)


# --- what each method takes ---------------------------------------------------


def test_one_sample_refuses_a_score_and_takes_confounds_only():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    with pytest.raises(ValueError, match="takes confounds only"):
        vol.one_sample(ns.Behavior(x))
    assert vol.one_sample(ns.Behavior(confounds=conf)).settings == {"c": 2}
    assert vol.one_sample().settings == {"c": 0}


@pytest.mark.parametrize("method", ["glm", "mean_test", "gls", "ridge"])
def test_methods_need_a_score(method):
    dom, y, _, conf = make()
    vol = ns.Volume(y, dom)
    with pytest.raises(ValueError, match=f"{method} needs a Behavior with a score"):
        getattr(vol, method)(ns.Behavior(confounds=conf))
    with pytest.raises(ValueError, match="behavior must be a Behavior"):
        getattr(vol, method)(np.zeros(N))


@pytest.mark.parametrize("method", ["mean_test", "gls", "ridge"])
def test_only_glm_takes_several_scores(method):
    dom, y, x, _ = make()
    with pytest.raises(ValueError, match="takes one score"):
        getattr(ns.Volume(y, dom), method)(ns.Behavior(np.c_[x, x[::-1]]))


def test_a_graph_domain_raises():
    dom = ns.Domain.from_csr([0, 1, 2], [1, 0])
    with pytest.raises(ValueError, match="Domain from a graph"):
        ns.Volume(np.zeros((N, 2)), dom)


# --- Fit and its inference ----------------------------------------------------


def fits():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom)
    beh = ns.Behavior(x, confounds=conf)
    return {
        "glm": vol.glm(beh),
        "one_sample": vol.one_sample(ns.Behavior(confounds=conf)),
        "gls": vol.gls(beh),
        "ridge": vol.ridge(beh, lam=3.0),
    }


@pytest.mark.parametrize("name", ["glm", "one_sample", "gls", "ridge"])
def test_inference_after_the_fit(name):
    fit = fits()[name]
    assert fit.method == name
    runs = [fit.fwe(n_perm=B), fit.fdr(), fit.tfce(n_perm=B)]
    for res in runs:
        np.testing.assert_array_equal(res.stat, fit.stat)
        np.testing.assert_array_equal(res.rows, fit.rows)
        assert res.df == fit.df
    fwe, fdr = runs[0], runs[1]
    assert (fdr.fwe, fdr.tfce, fdr.seed, fdr.n_perm, fdr.failed) == (None, None, None, None, None)
    for res in runs:
        np.testing.assert_array_equal(res.fdr.q, fdr.fdr.q)
    assert fwe.tfce is None
    tfce = runs[2]
    np.testing.assert_array_equal(tfce.fwe.null, fwe.fwe.null)
    np.testing.assert_array_equal(tfce.fwe.p_fwe, fwe.fwe.p_fwe)


def test_several_scores_give_a_list():
    dom, y, x, conf = make()
    fit = ns.Volume(y, dom).glm(ns.Behavior(np.c_[x, conf[:, 0]]))
    assert fit.stat.shape == (2, dom.n_nodes)
    res = fit.tfce(n_perm=B)
    assert len(res) == 2 and len(fit.fdr()) == 2
    for j in range(2):
        np.testing.assert_array_equal(res[j].stat, fit.stat[j])
    more = fit.tfce(n_perm=2 * B, extend=res)
    assert_same(more[1], fit.tfce(n_perm=2 * B)[1])


@pytest.mark.parametrize("kind", ["fwe", "tfce", "fdr"])
def test_save_load_and_extend_after_each_call(kind, tmp_path):
    fit = fits()["glm"]
    run = {"fwe": lambda **k: fit.fwe(**k), "tfce": lambda **k: fit.tfce(**k),
           "fdr": lambda **k: fit.fdr()}[kind]
    res = run(n_perm=B)
    res.save(tmp_path / "r.npz")
    back = ns.Results.load(tmp_path / "r.npz")
    assert_same(res, back)
    if kind == "fdr":
        with pytest.raises(ValueError, match="no draws"):
            fit.fwe(n_perm=2 * B, extend=back)
        return
    assert_same(run(n_perm=2 * B, extend=back), run(n_perm=2 * B))
    other = fit.tfce if kind == "fwe" else fit.fwe
    with pytest.raises(ValueError, match="tfce is"):
        other(n_perm=2 * B, extend=back)


def test_format_3_is_refused(tmp_path):
    res = fits()["glm"].fwe(n_perm=B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arrays, meta = res._parts()
    ns._arrays.save_npz(tmp_path / "old.npz", arrays, '{"format": 3}')
    with pytest.raises(ValueError, match="file format 3"):
        ns.Results.load(tmp_path / "old.npz")


# --- rows paired by position, and check_data ---------------------------------


def test_unequal_rows_without_ids_use_the_full_pairs():
    dom, y, x, _ = make()
    vol = ns.Volume(y, dom)
    with pytest.warns(UserWarning, match=r"3 of 20 brain rows have no Behavior row .* "
                                         r"0 of 17 Behavior rows .*\(rows paired by position\)"):
        short = vol.glm(ns.Behavior(x[:17])).fwe(n_perm=B)
    assert_same(short, ns.Volume(y[:17], dom).glm(ns.Behavior(x[:17])).fwe(n_perm=B))
    with pytest.warns(UserWarning, match="0 of 20 brain rows .* 2 of 22 Behavior rows have no brain row"):
        long = vol.glm(ns.Behavior(np.r_[x, 0.5, 0.7])).fwe(n_perm=B)
    assert_same(long, vol.glm(ns.Behavior(x)).fwe(n_perm=B))


def test_check_data_reports_the_pairing_and_matches_fit_rows():
    dom, y, x, conf = make()
    vol = ns.Volume(y, dom, ids=IDS)
    xn = x.copy()
    xn[4] = np.nan
    keep = [i for i in range(N) if i not in (3, 7)]
    beh = ns.Behavior(np.r_[xn[keep], 1.0], confounds=np.r_[conf[keep], [[0.0, 0.0]]],
                      ids=[IDS[i] for i in keep] + ["x1"])
    c = ns.check_data(vol, beh)
    assert (c.paired_by, c.n_brain, c.n_behavior) == ("ids", 20, 19)
    assert (c.no_behavior, c.no_brain, c.missing) == (["s03", "s07"], ["x1"], ["s04"])
    assert (c.n_used, c.n_dropped, c.error) == (17, 3, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        np.testing.assert_array_equal(c.rows, vol.glm(beh).rows)
    assert str(c).splitlines() == [
        "rows paired by ids · 20 brain rows · 19 Behavior rows",
        "no Behavior row       2: s03, s07",
        "no brain row          1: x1",
        "missing values        1: s04",
        "used 17 of 20 brain rows (3 left out)",
    ]


def test_check_data_reports_what_a_method_would_raise():
    dom, y, x, _ = make()
    c = ns.check_data(ns.Volume(y, dom), ns.Behavior(x, ids=IDS))
    assert c.error.startswith("only the Behavior has ids") and c.n_used == 0 and c.n_dropped == N
    c = ns.check_data(ns.Volume(y, dom, ids=IDS), ns.Behavior(x, ids=[f"t{i}" for i in range(N)]))
    assert c.error == "the Volume and the Behavior have no id in common"
    c = ns.check_data(ns.Volume(y, dom), ns.Behavior(x[:15]))
    assert (c.paired_by, c.no_behavior, c.no_brain, c.n_used) == ("position", [15, 16, 17, 18, 19], [], 15)
    with pytest.raises(ValueError, match="behavior must be a Behavior"):
        ns.check_data(ns.Volume(y, dom), x)


def test_print_after_fdr_counts_the_fdr_nodes():
    fit = fits()["glm"]
    res = fit.fdr()
    k = int((res.fdr.q <= 0.05).sum())
    assert str(res).splitlines() == ["glm · n = 20 · two-sided", f"nodes at FDR q ≤ .05: {k} (of 60)"]
