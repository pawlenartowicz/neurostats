#![cfg(feature = "std")]
//! Permutation-loop gates:
//!   G5  — one-sample test, exact enumeration ≈ MNE 1.12.1 (RNG-independent)
//!   G6  — one-sample test, Monte Carlo ≈ MNE, statistically
//!   G7  — split, merge and batch-size determinism of the loop
//!   G8  — one-sample t of the engine == direct two-pass t on flipped data
//!   G12 — threaded driver == serial driver bit-for-bit, nulls in draw order
//!   G14 — a null extended to `B` draws == one run of `B` draws, with and
//!         without TFCE; a null is continued only by the run that made it
mod common;

use common::{Fixture, assert_map_close, load, load_perm};
use commonstats::accum::Mergeable;
use commonstats::resample::gen_sign_flips;
use neurostats::{
    Conn, Domain, Inference, NullPartial, PermOpts, PermProblem, PermWorkspace, Store, Tail,
    TfceParams, Weighting, finalize, min_p_value, nuisance_basis, run_range, stat_batch, tfce,
    tfce_ols,
};

const REL: f64 = 1e-12;
const ABS_FLOOR: f64 = 1e-12;

fn params(fx: &Fixture, weighting: Weighting) -> TfceParams {
    fx.params.with(weighting)
}

/// A sorted copy of a null, for comparisons that do not depend on draw order.
fn sorted(null: &[f64]) -> Vec<f64> {
    let mut out = null.to_vec();
    out.sort_unstable_by(f64::total_cmp);
    out
}

/// The engine's one-sample t (no tested regressor, no confounds) against a
/// direct two-pass mean/var on the sign-flipped data, for the engine's own
/// draws rebuilt from `commonstats::resample::gen_sign_flips`. Prints the worst relative
/// error seen.
#[test]
fn g8_one_sample_t_matches_direct() {
    let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let (n, v) = (17usize, 200usize);
    // Signal so some nodes have |t| ≫ 1 (where 1 − b² loses digits).
    let y: Vec<f64> = (0..n * v)
        .map(|k| {
            let node = k % v;
            let shift = if node < 40 { 1.5 } else { 0.0 };
            shift + (next() - 0.5) * 2.0
        })
        .collect();
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    let rows: Vec<usize> = (0..n).collect();
    let store = Store::from_f64(&y, n, v, &rows, &[]).unwrap();
    let (run_seed, b) = (11u64, 51u64);
    let mut opts = PermOpts::new(Some(p), Tail::Positive, run_seed, b);
    opts.batch = 7;
    let problem = PermProblem::ols(&dom, &store, None, &opts).unwrap();
    assert_eq!(problem.draws(), 0..b);
    let mut ws = PermWorkspace::new(&problem);
    let mut signs = vec![1.0; n];
    let mut worst = 0.0f64;
    for first in (0..b).step_by(7) {
        let last = b.min(first + 7);
        let maps = stat_batch(&problem, first..last, &mut ws);
        for draw in first..last {
            if draw == 0 {
                signs.fill(1.0);
            } else {
                gen_sign_flips(n, draw, run_seed, &mut signs).unwrap();
            }
            let t = &maps[(draw - first) as usize * v..][..v];
            for node in 0..v {
                let vals: Vec<f64> = (0..n).map(|i| signs[i] * y[i * v + node]).collect();
                let mean = vals.iter().sum::<f64>() / n as f64;
                let var = vals.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
                let want = mean / (var / n as f64).sqrt();
                let err = (t[node] - want).abs() / want.abs().max(1e-300);
                worst = worst.max(err);
                assert!(
                    err <= REL,
                    "G8 draw {draw} node {node}: got {} want {want} rel {err:e}",
                    t[node]
                );
            }
        }
    }
    println!("G8 worst rel error {worst:.3e}");
}

/// Synthetic data on the `blob` fixture's domain: `n` subjects, the fixture
/// map as a shared effect plus uniform noise.
fn blob_data(fx: &Fixture, n: usize, v: usize) -> Vec<f64> {
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n * v)
        .map(|k| 0.4 * fx.stat[k % v] + (next() - 0.5) * 2.0)
        .collect()
}

/// A tested regressor and two confounds for `n` subjects (fixed LCG).
fn design(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let tested: Vec<f64> = (0..n).map(|_| next()).collect();
    let confounds: Vec<f64> = (0..2 * n).map(|_| 1.0 + next()).collect();
    (tested, confounds)
}

/// Any partition of the draws merged in draw order, with any batch size,
/// finalizes bit-identically to the serial run with batch 1, nulls in draw
/// order included. Merged out of order, the nulls hold the same draws in
/// another order, and every p-map is still bit-identical. Sign flips (the
/// intercept is tested) and row shuffles (a regressor with confounds), three
/// tails.
#[test]
fn g7_split_merge_is_deterministic() {
    let fx = load("blob");
    let dom = fx.domain();
    let (n, v) = (12usize, dom.n_nodes());
    let y = blob_data(&fx, n, v);
    let (tested, confounds) = design(n);
    let p = params(&fx, Weighting::Exact);
    let rows: Vec<usize> = (0..n).collect();
    for (label, tested, confounds) in [
        ("sign flips", None, &[][..]),
        ("row shuffles", Some(&tested[..]), &confounds[..]),
    ] {
        let basis = nuisance_basis(confounds, n, tested.is_some()).unwrap();
        let store = Store::from_f64(&y, n, v, &rows, &basis).unwrap();
        for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
            let run = |batch: usize, cuts: &[u64], order: &[usize]| -> Inference {
                let mut opts = PermOpts::new(Some(p), tail, 99, 120);
                opts.batch = batch;
                let problem = PermProblem::ols(&dom, &store, tested, &opts).unwrap();
                assert_eq!(problem.draws(), 0..120);
                let mut ws = PermWorkspace::new(&problem);
                let parts: Vec<NullPartial> = cuts
                    .windows(2)
                    .map(|w| run_range(&problem, w[0]..w[1], &mut ws).unwrap())
                    .collect();
                let mut acc = NullPartial::empty(v, true);
                for &k in order {
                    acc.merge(&parts[k]);
                }
                finalize(&problem, &acc).unwrap()
            };
            let serial = run(1, &[0, 120], &[0]);
            for batch in [3usize, 8, 1000] {
                assert_eq!(
                    run(batch, &[0, 120], &[0]),
                    serial,
                    "G7 {label} {tail:?} batch {batch}"
                );
                assert_eq!(
                    run(batch, &[0, 7, 60, 61, 120], &[0, 1, 2, 3]),
                    serial,
                    "G7 {label} {tail:?} batch {batch} in order"
                );
                for order in [[2usize, 0, 3, 1], [3, 2, 1, 0]] {
                    let name = format!("G7 {label} {tail:?} batch {batch} order {order:?}");
                    let got = run(batch, &[0, 7, 60, 61, 120], &order);
                    assert_eq!(
                        (&got.p_fwe, &got.p_unc, &got.p_fwe_t, &got.q_fdr),
                        (&serial.p_fwe, &serial.p_unc, &serial.p_fwe_t, &serial.q_fdr),
                        "{name}"
                    );
                    assert_eq!(got.null.exceed, serial.null.exceed, "{name}");
                    assert_eq!(
                        sorted(&got.null.max_t),
                        sorted(&serial.null.max_t),
                        "{name}"
                    );
                    assert_eq!(
                        sorted(&got.null.max_tfce),
                        sorted(&serial.null.max_tfce),
                        "{name}"
                    );
                }
            }
        }
    }
}

/// A null that does not hold exactly the run's draws is refused.
#[test]
fn finalize_refuses_an_incomplete_null() {
    let dom = Domain::from_volume([3, 1, 1], Conn::Face);
    let y = [2.0, 0.3, 0.0, 2.5, -0.4, 0.0, 1.8, 0.1, 0.0, 2.2, -0.2, 0.0];
    let p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    let store = Store::from_f64(&y, 4, 3, &[0, 1, 2, 3], &[]).unwrap();
    let opts = PermOpts::new(Some(p), Tail::Positive, 1, 10);
    let problem = PermProblem::ols(&dom, &store, None, &opts).unwrap();
    let mut ws = PermWorkspace::new(&problem);
    assert_eq!(
        finalize(&problem, &NullPartial::empty(3, true)),
        Err(neurostats::NeuroError::InvalidParams)
    );
    assert_eq!(
        finalize(&problem, &run_range(&problem, 0..9, &mut ws).unwrap()),
        Err(neurostats::NeuroError::InvalidParams)
    );
    assert_eq!(
        finalize(&problem, &NullPartial::empty(2, true)),
        Err(neurostats::NeuroError::MismatchedLengths {
            expected: 3,
            got: 2
        })
    );
    assert!(finalize(&problem, &run_range(&problem, 0..10, &mut ws).unwrap()).is_ok());
}

fn perm_params(fx: &common::PermFixture) -> TfceParams {
    fx.params.with(Weighting::MneStep)
}

/// The one-sample test of `tfce_ols`: no tested regressor, no confounds,
/// positive tail.
fn one_sample(fx: &common::PermFixture) -> Inference {
    let opts = PermOpts::new(
        Some(perm_params(fx)),
        Tail::Positive,
        fx.seed,
        fx.n_permutations,
    );
    tfce_ols(&fx.domain(), &fx.x, fx.n, None, &[], &opts).unwrap()
}

/// Exact enumeration: both sides run every sign pattern, so the null is
/// RNG-independent. MNE 1.12.1 (`_get_1samp_orders`, tail=1) takes
/// `bin_perm_rep` rows `1..2^n−1` with `signs = 2·order − 1`, so it never
/// evaluates the full-negation pattern (row 0) and counts the identity twice
/// (row `2^n−1` plus the prepended observed statistic). neurostats
/// enumerates each pattern once, so MNE's `h0` is compared after swapping one
/// copy of the identity max for the full-negation max; that swapped-in value
/// is not MNE-sourced, it is computed by neurostats itself (`tfce(-t_obs)`,
/// exact because negating every subject negates `t` exactly). (a) sorted
/// max_tfce == corrected MNE H0, rel 1e-12; (b) |p_fwe − p_mne| ≤ 1/B per node
/// (a one-element swap moves any p by at most 1/B); (c) stat_obs rel 1e-12;
/// (d) tfce_obs rel 1e-12.
#[test]
fn g5_exact_enumeration_matches_mne() {
    for name in ["exact_n6_grid4", "exact_n8_blob"] {
        let fx = load_perm(name);
        assert!(fx.exact);
        let dom = fx.domain();
        let r = one_sample(&fx);
        let b = fx.h0.len();
        assert_eq!(r.null.max_tfce.len(), b, "G5 {name}: B");

        let neg: Vec<f64> = r.stat_obs.iter().map(|t| -t).collect();
        let full_neg_max = tfce(&dom, &neg, &perm_params(&fx))
            .unwrap()
            .iter()
            .fold(0.0f64, |m, &v| m.max(v));
        let ident_max = r.null.tfce_obs.iter().fold(0.0f64, |m, &v| m.max(v));

        let mut want = fx.h0.clone();
        let scale = want.iter().fold(0.0f64, |m, &w| m.max(w.abs()));
        let i = want
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (**a - ident_max).abs().total_cmp(&(**b - ident_max).abs()))
            .map(|(i, _)| i)
            .expect("h0 non-empty");
        assert!(
            (want[i] - ident_max).abs() <= REL * ident_max + ABS_FLOOR * scale,
            "G5 {name}: no h0 entry close to ident_max {ident_max}, closest was {}",
            want[i]
        );
        want.remove(i);
        want.push(full_neg_max);
        want.sort_unstable_by(f64::total_cmp);

        assert_map_close(
            &format!("G5 {name} max_tfce"),
            &sorted(&r.null.max_tfce),
            &want,
            REL,
            ABS_FLOOR,
        );
        assert_map_close(
            &format!("G5 {name} stat_obs"),
            &r.stat_obs,
            &fx.t_obs,
            REL,
            ABS_FLOOR,
        );
        assert_map_close(
            &format!("G5 {name} tfce_obs"),
            &r.null.tfce_obs,
            &fx.tfce_obs,
            REL,
            ABS_FLOOR,
        );
        for (v, (&p, &q)) in r.p_fwe.iter().zip(&fx.p_fwe).enumerate() {
            assert!(
                (p - q).abs() <= 1.0 / b as f64 + 1e-15,
                "G5 {name} p_fwe[{v}]: got {p} want {q}"
            );
        }
    }
}

/// Monte Carlo: different RNGs, and both p-maps are B-draw estimates, so the
/// difference has variance 2·p(1−p)/B; a 4σ band node-wise plus a Kolmogorov
/// distance of 4/sqrt(B) between the two sorted null-max curves.
#[test]
fn g6_monte_carlo_matches_mne_statistically() {
    let fx = load_perm("mc_n20_blob");
    assert!(!fx.exact);
    let r = one_sample(&fx);
    let null_max = &sorted(&r.null.max_tfce);
    let b = fx.h0.len();
    assert_eq!(null_max.len(), b);
    let bf = b as f64;
    assert_map_close("G6 stat_obs", &r.stat_obs, &fx.t_obs, REL, ABS_FLOOR);
    assert_map_close(
        "G6 tfce_obs",
        &r.null.tfce_obs,
        &fx.tfce_obs,
        REL,
        ABS_FLOOR,
    );
    let mut worst_ratio = 0.0f64;
    for (v, (&p, &q)) in r.p_fwe.iter().zip(&fx.p_fwe).enumerate() {
        let pbar = 0.5 * (p + q);
        let tol = 4.0 * (2.0 * pbar * (1.0 - pbar) / bf).sqrt() + 1.0 / bf;
        worst_ratio = worst_ratio.max((p - q).abs() / tol);
        assert!(
            (p - q).abs() <= tol,
            "G6 p_fwe[{v}]: got {p} want {q} tol {tol:.4}"
        );
    }
    println!("G6 worst |Δp|/tol ratio {worst_ratio:.3}");
    // Kolmogorov distance between the two empirical null-max CDFs.
    let mut all: Vec<f64> = null_max.iter().chain(&fx.h0).copied().collect();
    all.sort_unstable_by(f64::total_cmp);
    let mut ks = 0.0f64;
    for &x in &all {
        let fa = null_max.partition_point(|&m| m <= x) as f64 / bf;
        let fb = fx.h0.partition_point(|&m| m <= x) as f64 / bf;
        ks = ks.max((fa - fb).abs());
    }
    println!("G6 KS distance {ks:.4} (bound {:.4})", 4.0 / bf.sqrt());
    assert!(
        ks <= 4.0 / bf.sqrt(),
        "G6 null_max KS distance {ks:.4} > {:.4}",
        4.0 / bf.sqrt()
    );
}

/// One G12 case: a model plus its permutation settings.
#[cfg(feature = "parallel")]
struct Case<'a> {
    label: String,
    dom: &'a Domain,
    y: &'a [f64],
    n: usize,
    tested: Option<&'a [f64]>,
    confounds: &'a [f64],
    p: Option<TfceParams>,
    tail: Tail,
    seed: u64,
    b: u64,
}

/// G12 — the threaded driver is bit-identical to the serial one for thread
/// counts 1, 2, 3 and 7 and for several batch sizes: on every permutation
/// fixture (exact enumeration and Monte Carlo), on two toy problems with
/// fewer draws than chunks, and on a model with a tested regressor and
/// confounds (row shuffles, two-sided, the nilearn weighting, whose two
/// passes share one threshold grid per draw).
#[cfg(feature = "parallel")]
#[test]
fn g12_threaded_driver_matches_serial_bitwise() {
    use neurostats::tfce_ols_threads;

    let toy_dom = Domain::from_volume([3, 1, 1], Conn::Face);
    // 4 subjects × 3 nodes, subject-major; node 0 strong positive, node 2 zero.
    let toy_y = vec![
        2.0, 0.3, 0.0, //
        2.5, -0.4, 0.0, //
        1.8, 0.1, 0.0, //
        2.2, -0.2, 0.0,
    ];
    let toy_p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    // B = 16 (2^4 ≤ 1000, exact) and B = 10 (Monte Carlo); both < 4 · 7.
    let mut cases = vec![
        Case {
            label: "toy exact B=16".into(),
            dom: &toy_dom,
            y: &toy_y,
            n: 4,
            tested: None,
            confounds: &[],
            p: Some(toy_p),
            tail: Tail::Positive,
            seed: 1,
            b: 1000,
        },
        Case {
            label: "toy mc B=10".into(),
            dom: &toy_dom,
            y: &toy_y,
            n: 4,
            tested: None,
            confounds: &[],
            p: Some(toy_p),
            tail: Tail::Positive,
            seed: 1,
            b: 10,
        },
    ];

    let fx: Vec<common::PermFixture> = ["exact_n6_grid4", "exact_n8_blob", "mc_n20_blob"]
        .iter()
        .map(|name| load_perm(name))
        .collect();
    let doms: Vec<Domain> = fx.iter().map(|f| f.domain()).collect();
    for (f, dom) in fx.iter().zip(&doms) {
        cases.push(Case {
            label: format!("fixture n={} B={}", f.n, f.n_permutations),
            dom,
            y: &f.x,
            n: f.n,
            tested: None,
            confounds: &[],
            p: Some(perm_params(f)),
            tail: Tail::Positive,
            seed: f.seed,
            b: f.n_permutations,
        });
    }

    let blob = load("blob");
    let blob_dom = blob.domain();
    let n = 12usize;
    let blob_y = blob_data(&blob, n, blob_dom.n_nodes());
    let (tested, confounds) = design(n);
    cases.push(Case {
        label: "regressor with confounds, two-sided, nilearn weighting, B=120".into(),
        dom: &blob_dom,
        y: &blob_y,
        n,
        tested: Some(&tested),
        confounds: &confounds,
        p: Some(params(&blob, Weighting::Nilearn)),
        tail: Tail::TwoSided,
        seed: 5,
        b: 120,
    });
    cases.push(Case {
        label: "regressor with confounds, two-sided, no TFCE, B=120".into(),
        dom: &blob_dom,
        y: &blob_y,
        n,
        tested: Some(&tested),
        confounds: &confounds,
        p: None,
        tail: Tail::TwoSided,
        seed: 5,
        b: 120,
    });

    for c in cases {
        let mut opts = PermOpts::new(c.p, c.tail, c.seed, c.b);
        let want = tfce_ols(c.dom, c.y, c.n, c.tested, c.confounds, &opts).unwrap();
        for batch in [3usize, opts.batch] {
            opts.batch = batch;
            for threads in [1usize, 2, 3, 7] {
                let got = tfce_ols_threads(c.dom, c.y, c.n, c.tested, c.confounds, &opts, threads)
                    .unwrap();
                let name = format!("G12 {} batch {batch} threads {threads}", c.label);
                assert_eq!(got.null, want.null, "{name}: null state");
                assert_eq!(got, want, "{name}");
            }
        }
    }
}

/// G14 — extending a null. A run of `B_old` draws continued to `B` equals one
/// run of `B` draws, bit for bit (every field of the result, the nulls in
/// draw order): in one step or two, serial or threaded, and with another
/// batch size in the continuation. Row shuffles with confounds and Monte
/// Carlo sign flips, three tails, with and without TFCE.
#[test]
fn g14_extending_a_null_equals_one_run() {
    let fx = load("blob");
    let dom = fx.domain();
    let (n, v) = (12usize, dom.n_nodes());
    let y = blob_data(&fx, n, v);
    let (tested, confounds) = design(n);
    for p in [Some(params(&fx, Weighting::Exact)), None] {
        for (label, tested, confounds) in [
            ("sign flips", None, &[][..]),
            ("row shuffles", Some(&tested[..]), &confounds[..]),
        ] {
            for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
                let label = format!("G14 {label} {tail:?} tfce {}", p.is_some());
                let run = |b: u64, batch: usize, extend: Option<&neurostats::NullState>| {
                    let mut opts = PermOpts::new(p, tail, 31, b);
                    opts.batch = batch;
                    opts.extend = extend;
                    tfce_ols(&dom, &y, n, tested, confounds, &opts).unwrap()
                };
                let whole = run(100, 8, None);
                let first = run(40, 8, None);
                assert_eq!(first.null.max_t.len(), 40);
                let extended = run(100, 8, Some(&first.null));
                assert_eq!(extended.null.max_t, whole.null.max_t, "{label}: max_t");
                assert_eq!(extended, whole, "{label}");
                assert_eq!(run(100, 3, Some(&first.null)), whole, "{label} batch 3");
                let second = run(71, 5, Some(&first.null));
                assert_eq!(second, run(71, 8, None), "{label} 40 -> 71");
                assert_eq!(
                    run(100, 8, Some(&second.null)),
                    whole,
                    "{label} 40 -> 71 -> 100"
                );
                // A continuation of one draw.
                assert_eq!(run(41, 8, Some(&first.null)), run(41, 8, None));

                #[cfg(feature = "parallel")]
                for threads in [1usize, 2, 3, 7] {
                    let mut opts = PermOpts::new(p, tail, 31, 100);
                    opts.extend = Some(&first.null);
                    let got = neurostats::tfce_ols_threads(
                        &dom, &y, n, tested, confounds, &opts, threads,
                    )
                    .unwrap();
                    assert_eq!(got, whole, "{label} threads {threads}");
                }
            }
        }
    }
}

/// The min-p value of an extended max-t null equals that of one long run, bit
/// for bit: the prior draws come first and the new ones after, in draw order,
/// so the null lines up draw by draw with any other null of the same draws.
/// A second null of other data under the same draws is combined with it too.
#[test]
fn extended_null_keeps_draw_order() {
    let fx = load("blob");
    let dom = fx.domain();
    let (n, v) = (12usize, dom.n_nodes());
    let y = blob_data(&fx, n, v);
    let y2: Vec<f64> = y.iter().map(|a| -0.5 * a + 0.1).collect();
    let (tested, confounds) = design(n);
    let p = Some(params(&fx, Weighting::Exact));
    let run = |y: &[f64], b: u64, extend: Option<&neurostats::NullState>| {
        let mut opts = PermOpts::new(p, Tail::TwoSided, 17, b);
        opts.extend = extend;
        tfce_ols(&dom, y, n, Some(&tested), &confounds, &opts).unwrap()
    };
    let first = run(&y, 30, None);
    let extended = run(&y, 90, Some(&first.null));
    let whole = run(&y, 90, None);
    let other = run(&y2, 90, None);
    let (ext, whole, other) = (&extended.null, &whole.null, &other.null);
    let cases = [
        (vec![&ext.max_t[..]], vec![&whole.max_t[..]]),
        (
            vec![&ext.max_t[..], &ext.max_tfce[..]],
            vec![&whole.max_t[..], &whole.max_tfce[..]],
        ),
        (
            vec![&ext.max_t[..], &other.max_t[..]],
            vec![&whole.max_t[..], &other.max_t[..]],
        ),
    ];
    for (got, want) in cases {
        assert_eq!(
            min_p_value(&got).unwrap().to_bits(),
            min_p_value(&want).unwrap().to_bits(),
            "K = {}",
            got.len()
        );
    }
}

/// A null made without TFCE cannot be continued by a run with TFCE, nor the
/// reverse.
#[test]
fn extend_refuses_a_tfce_mismatch() {
    let fx = load("blob");
    let dom = fx.domain();
    let (n, v) = (12usize, dom.n_nodes());
    let y = blob_data(&fx, n, v);
    let (tested, confounds) = design(n);
    let p = params(&fx, Weighting::Exact);
    let run = |params: Option<TfceParams>, b: u64, extend: Option<&neurostats::NullState>| {
        let mut opts = PermOpts::new(params, Tail::TwoSided, 3, b);
        opts.extend = extend;
        tfce_ols(&dom, &y, n, Some(&tested), &confounds, &opts)
    };
    let with = run(Some(p), 20, None).unwrap();
    let without = run(None, 20, None).unwrap();
    let refused = Err(neurostats::NeuroError::InvalidParams);
    assert_eq!(run(Some(p), 40, Some(&without.null)), refused);
    assert_eq!(run(None, 40, Some(&with.null)), refused);
    assert!(run(Some(p), 40, Some(&with.null)).is_ok());
    assert!(run(None, 40, Some(&without.null)).is_ok());
}

/// G14 — a null is continued only by the test that made it. Every other case
/// is `InvalidParams`.
#[test]
fn g14_a_null_that_does_not_fit_is_refused() {
    let dom = Domain::from_volume([3, 2, 1], Conn::Face);
    let (n, v) = (6usize, dom.n_nodes());
    let (tested, confounds) = design(n);
    let mut seed: u64 = 0x0FED_CBA9_8765_4321;
    let y: Vec<f64> = (0..n * v)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect();
    let p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    let confound = &confounds[..n];
    let base = PermOpts::new(Some(p), Tail::TwoSided, 4, 30);
    let first = tfce_ols(&dom, &y, n, Some(&tested), confound, &base).unwrap();
    let refused = Err(neurostats::NeuroError::InvalidParams);
    let extend = |y: &[f64], confounds: &[f64], opts: PermOpts| {
        tfce_ols(&dom, y, n, Some(&tested), confounds, &opts).map(|r| r.null.max_t.len())
    };
    fn with(p: TfceParams, state: &neurostats::NullState, n_perm: u64) -> PermOpts<'_> {
        let mut opts = PermOpts::new(Some(p), Tail::TwoSided, 4, n_perm);
        opts.extend = Some(state);
        opts
    }
    let state = &first.null;
    assert_eq!(extend(&y, confound, with(p, state, 31)), Ok(31));

    // The budget is the total number of draws and must grow.
    assert_eq!(extend(&y, confound, with(p, state, 30)), refused);
    assert_eq!(extend(&y, confound, with(p, state, 7)), refused);
    // Another seed, tail or TFCE setting.
    assert_eq!(
        extend(
            &y,
            confound,
            PermOpts {
                seed: 5,
                ..with(p, state, 60)
            }
        ),
        refused
    );
    assert_eq!(
        extend(
            &y,
            confound,
            PermOpts {
                tail: Tail::Positive,
                ..with(p, state, 60)
            }
        ),
        refused
    );
    let other = TfceParams { e: 0.6, ..p };
    assert_eq!(
        extend(
            &y,
            confound,
            PermOpts {
                params: Some(other),
                ..with(p, state, 60)
            }
        ),
        refused
    );
    // Other data: the observed TFCE map differs.
    let mut y2 = y.clone();
    y2[0] += 1e-9;
    assert_eq!(extend(&y2, confound, with(p, state, 60)), refused);
    // Another design: no confound (other q), or another confound (same q).
    assert_eq!(extend(&y, &[], with(p, state, 60)), refused);
    assert_eq!(extend(&y, &confounds[n..], with(p, state, 60)), refused);
    // A state that is not a null of this problem.
    let mut broken = state.clone();
    broken.exceed.pop();
    assert_eq!(extend(&y, confound, with(p, &broken, 60)), refused);
    let mut broken = state.clone();
    broken.exceed[0] = 31;
    assert_eq!(extend(&y, confound, with(p, &broken, 60)), refused);
    let mut broken = state.clone();
    broken.max_t.clear();
    assert_eq!(extend(&y, confound, with(p, &broken, 60)), refused);
    let mut broken = state.clone();
    broken.max_tfce.pop();
    assert_eq!(extend(&y, confound, with(p, &broken, 60)), refused);
    let mut broken = state.clone();
    broken.stat_obs[0] += 1e-12;
    assert_eq!(extend(&y, confound, with(p, &broken, 60)), refused);
    let mut broken = state.clone();
    broken.failed = broken.max_t.len() as u64;
    assert_eq!(extend(&y, confound, with(p, &broken, 60)), refused);

    // Sign flips, n = 6: a budget of 2^6 = 64 or more enumerates the
    // patterns, so it cannot continue a Monte Carlo null of 50 draws, and an
    // enumerated null cannot be continued at all.
    let flips = |n_perm: u64, state: Option<&neurostats::NullState>| {
        let mut opts = PermOpts::new(Some(p), Tail::Positive, 4, n_perm);
        opts.extend = state;
        tfce_ols(&dom, &y, n, None, &[], &opts)
    };
    let mc = flips(50, None).unwrap();
    assert_eq!(flips(63, Some(&mc.null)).unwrap(), flips(63, None).unwrap());
    assert_eq!(
        flips(64, Some(&mc.null)).map(|_| ()),
        refused.map(|_: usize| ())
    );
    assert_eq!(
        flips(5000, Some(&mc.null)).map(|_| ()),
        refused.map(|_: usize| ())
    );
    let enumerated = flips(1000, None).unwrap();
    assert_eq!(enumerated.null.max_t.len(), 64);
    assert_eq!(
        flips(2000, Some(&enumerated.null)).map(|_| ()),
        refused.map(|_: usize| ())
    );
}

/// A cancelled run returns `Cancelled` and no null, whether the flag was set
/// before the run or by another thread during it; an unset flag changes no
/// bit, on one thread and on four.
#[cfg(feature = "parallel")]
#[test]
fn cancel_flag_stops_a_run_and_never_changes_one() {
    use neurostats::{NeuroError, tfce_ols_threads};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let dom = Domain::from_volume([12, 12, 12], Conn::Face);
    let n = 12;
    let y: Vec<f64> = (0..n * dom.n_nodes())
        .map(|i| ((i * 7919 % 1009) as f64).sin())
        .collect();
    let tested: Vec<f64> = (0..n).map(|i| ((i * i) as f64).cos()).collect();
    let p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    let flag = AtomicBool::new(false);
    let run = |n_perm: u64, threads: usize, cancel| {
        let mut opts = PermOpts::new(Some(p), Tail::TwoSided, 5, n_perm);
        opts.cancel = cancel;
        tfce_ols_threads(&dom, &y, n, Some(&tested), &[], &opts, threads)
    };
    for threads in [1, 4] {
        flag.store(false, Ordering::Relaxed);
        let plain = run(100, threads, None).unwrap();
        assert_eq!(run(100, threads, Some(&flag)).unwrap(), plain);

        // Millions of draws take minutes, so ending early is the flag's doing.
        let start = Instant::now();
        let stopped = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(50));
                flag.store(true, Ordering::Relaxed);
            });
            run(5_000_000, threads, Some(&flag))
        });
        assert_eq!(stopped, Err(NeuroError::Cancelled));
        assert!(start.elapsed() < Duration::from_secs(10));

        // The flag is still set.
        assert_eq!(run(100, threads, Some(&flag)), Err(NeuroError::Cancelled));
    }
}

/// The progress counter ends at the number of draws run, on one thread and
/// on four, and changes no bit of the result.
#[cfg(feature = "parallel")]
#[test]
fn progress_counter_counts_every_draw() {
    use neurostats::tfce_ols_threads;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dom = Domain::from_volume([6, 6, 6], Conn::Face);
    let n = 12;
    let y: Vec<f64> = (0..n * dom.n_nodes())
        .map(|i| ((i * 7919 % 1009) as f64).sin())
        .collect();
    let tested: Vec<f64> = (0..n).map(|i| ((i * i) as f64).cos()).collect();
    let p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    for threads in [1, 4] {
        let done = AtomicUsize::new(0);
        let mut opts = PermOpts::new(Some(p), Tail::TwoSided, 5, 101);
        let plain = tfce_ols_threads(&dom, &y, n, Some(&tested), &[], &opts, threads).unwrap();
        opts.progress = Some(&done);
        let counted = tfce_ols_threads(&dom, &y, n, Some(&tested), &[], &opts, threads).unwrap();
        assert_eq!(counted, plain);
        assert_eq!(done.load(Ordering::Relaxed), 101);
    }
}
