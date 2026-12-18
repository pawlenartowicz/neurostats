#![cfg(feature = "std")]
//! P-value rules on a stored null:
//!   P1 — `p_fwe_t`, `p_fwe_tfce`: the max-null count, per tail, hand values
//!   P2 — `q_fdr_bh` ≈ scipy `false_discovery_control(method="bh")` on p from
//!        `scipy.stats.t.sf`, three tails (`tests/fixtures/fdr_bh.json`)
use neurostats::{NeuroError, Tail, p_fwe_t, p_fwe_tfce, q_fdr_bh};
use serde::Deserialize;

const TAILS: [Tail; 3] = [Tail::Positive, Tail::Negative, Tail::TwoSided];

/// P1 — the voxel FWE rule: the tested quantity of `t` is `t`, `−t` or `|t|`,
/// and `p = #{b : max_b ≥ T} / B`.
#[test]
fn p_fwe_t_counts_the_max_null_per_tail() {
    let null = [0.5, 2.0, 1.0, 3.0];
    let stat = [2.0, -3.0, 0.0];
    for (tail, want) in [
        (Tail::Positive, [2.0 / 4.0, 4.0 / 4.0, 4.0 / 4.0]),
        (Tail::Negative, [4.0 / 4.0, 1.0 / 4.0, 4.0 / 4.0]),
        (Tail::TwoSided, [2.0 / 4.0, 1.0 / 4.0, 4.0 / 4.0]),
    ] {
        assert_eq!(p_fwe_t(&null, &stat, tail).unwrap(), want, "{tail:?}");
    }
    assert_eq!(
        p_fwe_t(&null, &[], Tail::Positive).unwrap(),
        Vec::<f64>::new()
    );
    for tail in TAILS {
        assert_eq!(p_fwe_t(&[], &stat, tail), Err(NeuroError::InvalidParams));
    }
}

/// P1 — the TFCE FWE rule: under a one-sided tail the map is already the
/// tail's TFCE, so its tested quantity is the value itself; two-sided takes
/// `|tfce|`.
#[test]
fn p_fwe_tfce_two_sided_uses_abs_and_one_sided_identity() {
    let null = [0.5, 2.0, 1.0, 3.0];
    let tfce = [2.0, -3.0];
    for (tail, want) in [
        (Tail::Positive, [2.0 / 4.0, 4.0 / 4.0]),
        (Tail::Negative, [2.0 / 4.0, 4.0 / 4.0]),
        (Tail::TwoSided, [2.0 / 4.0, 1.0 / 4.0]),
    ] {
        assert_eq!(p_fwe_tfce(&null, &tfce, tail).unwrap(), want, "{tail:?}");
    }
    assert_eq!(
        p_fwe_tfce(&[], &tfce, Tail::TwoSided),
        Err(NeuroError::InvalidParams)
    );
}

#[derive(Deserialize)]
struct TailCase {
    q: Vec<f64>,
}

#[derive(Deserialize)]
struct Tails {
    two_sided: TailCase,
    positive: TailCase,
    negative: TailCase,
}

#[derive(Deserialize)]
struct FdrFixture {
    scipy_version: String,
    df: usize,
    t: Vec<f64>,
    tails: Tails,
}

/// P2 — BH q-values against scipy, rel 1e-12 with an absolute floor of
/// 1e-300. The fixture has two exact ties (pinned to equal q here too) and
/// one `t = 0` node (a node the store zeroed), which gets `p = 1` by the crate's rule;
/// the generator sets that p the same way before calling scipy.
#[test]
fn q_fdr_matches_scipy() {
    let path = format!("{}/tests/fixtures/fdr_bh.json", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing fixture {path}: {e} — run scripts/gen_fdr_golden.py"));
    let fx: FdrFixture = serde_json::from_str(&txt).expect("fixture parse");
    assert_eq!(fx.t.len(), 50);
    let mut checked = 0usize;
    for (tail, case) in [
        (Tail::TwoSided, &fx.tails.two_sided),
        (Tail::Positive, &fx.tails.positive),
        (Tail::Negative, &fx.tails.negative),
    ] {
        let got = q_fdr_bh(&fx.t, fx.df, tail).unwrap();
        assert_eq!(got.len(), case.q.len());
        for (j, (&g, &w)) in got.iter().zip(&case.q).enumerate() {
            let tol = (1e-12 * w.abs()).max(1e-300);
            assert!(
                (g - w).abs() <= tol,
                "{tail:?} q[{j}]: got {g:e}, want {w:e} (scipy {})",
                fx.scipy_version
            );
            checked += 1;
        }
        assert_eq!(got[20], got[21], "{tail:?}: tie");
        assert_eq!(got[30], got[31], "{tail:?}: tie");
    }
    assert_eq!(checked, 150);
}

#[test]
fn q_fdr_refuses_bad_input() {
    for tail in TAILS {
        assert_eq!(q_fdr_bh(&[1.0], 0, tail), Err(NeuroError::InvalidParams));
        assert_eq!(
            q_fdr_bh(&[1.0, f64::NAN], 5, tail),
            Err(NeuroError::NonFiniteStat)
        );
        assert_eq!(q_fdr_bh(&[], 5, tail).unwrap(), Vec::<f64>::new());
        // A single node: q = p; t = 0 is p = 1 under every tail.
        assert_eq!(q_fdr_bh(&[0.0], 5, tail).unwrap(), vec![1.0]);
    }
}

/// A perfect-fit node (`t = ±∞`) gets p exactly 0 or 1 from the Student t
/// tail, then the BH step.
#[test]
fn q_fdr_takes_infinite_t() {
    use commonstats::dist::ContinuousCdf;
    use commonstats::dist::continuous::StudentT;
    let inf = f64::INFINITY;
    assert_eq!(q_fdr_bh(&[inf], 5, Tail::Positive).unwrap(), vec![0.0]);
    assert_eq!(q_fdr_bh(&[inf], 5, Tail::TwoSided).unwrap(), vec![0.0]);
    assert_eq!(q_fdr_bh(&[inf], 5, Tail::Negative).unwrap(), vec![1.0]);
    assert_eq!(q_fdr_bh(&[-inf], 5, Tail::Positive).unwrap(), vec![1.0]);
    assert_eq!(q_fdr_bh(&[-inf], 5, Tail::Negative).unwrap(), vec![0.0]);
    // A mixed map: the BH of p = [0, sf(1.3), 1] under Positive.
    let sf = StudentT::new(5.0).unwrap().sf(1.3);
    assert_eq!(
        q_fdr_bh(&[inf, 1.3, -inf], 5, Tail::Positive).unwrap(),
        commonstats::p_adjust_bh(&[0.0, sf, 1.0]).unwrap()
    );
}
