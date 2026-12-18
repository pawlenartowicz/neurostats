//! TFCE parity gates:
//!   G1 — union-find `tfce` ≈ `tfce_naive`, all four weightings (internal, no oracle)
//!   G2 — `tfce_naive` ≈ MNE 1.12.1 golden (`MneStep`)
//!   G3 — `tfce` ≈ MNE golden (`MneStep`)
//!   G4 — `tfce_naive` ≈ our own NumPy Smith–Nichols transcription (`SmithNichols`;
//!        separate code from neurostats, but not an outside reference)
//!   G4 (tool) — `Fsl` ≈ FSL `fslmaths -tfce`, `Palm` ≈ PALM `palm_tfce` (rel 1e-6)
//!   G11 — `Exact` is the limit of `SmithNichols` as `step → 0`
//!   G13 — `tfce_tail_into` ≈ `tfce_naive` for the three tails; nilearn hand case
//! Tolerance everywhere: rel 1e-12 with abs floor 1e-12 · max|expected|.
mod common;

use common::{Fixture, assert_map_close, conn_of, load};
use neurostats::{
    Conn, Domain, Tail, TfceParams, TfceWorkspace, Weighting, tfce, tfce_bands, tfce_bands_naive,
    tfce_naive, tfce_tail_into,
};

const REL: f64 = 1e-12;
const ABS_FLOOR: f64 = 1e-12;

/// Frozen cases; `bench` is excluded from the naive gates (O(V·|H|) on 58k nodes
/// is slow) and covered by G3 only.
const SMALL: [&str; 7] = [
    "grid4",
    "blob",
    "ties",
    "flat",
    "single",
    "empty_grid",
    "two_clusters",
];

fn params(fx: &Fixture, weighting: Weighting) -> TfceParams {
    fx.params.with(weighting)
}

#[test]
fn g1_union_find_matches_naive_on_fixtures() {
    for name in SMALL {
        let fx = load(name);
        let dom = fx.domain();
        for w in [
            Weighting::MneStep,
            Weighting::SmithNichols,
            Weighting::Exact,
            Weighting::Nilearn,
        ] {
            let p = params(&fx, w);
            let fast = tfce(&dom, &fx.stat, &p).unwrap();
            let slow = tfce_naive(&dom, &fx.stat, &p).unwrap();
            assert_map_close(&format!("G1 {name} {w:?}"), &fast, &slow, REL, ABS_FLOOR);
        }
    }
}

/// G1 on synthetic maps with no Python in the loop: random masks and maps from
/// a fixed LCG, all three connectivities, coarse steps to force many ties per band.
#[test]
fn g1_union_find_matches_naive_synthetic() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for (dims, conn) in [
        ([6, 5, 4], Conn::Face),
        ([5, 5, 5], Conn::Edge),
        ([4, 7, 3], Conn::Vertex),
    ] {
        for trial in 0..4 {
            let n_vox = dims[0] * dims[1] * dims[2];
            let mask: Vec<bool> = (0..n_vox).map(|_| next() < 0.75).collect();
            let dom = Domain::from_mask(&mask, dims, conn).unwrap();
            let stat: Vec<f64> = (0..dom.n_nodes())
                .map(|_| (next() * 6.0 * 4.0).round() / 4.0)
                .collect();
            for w in [
                Weighting::MneStep,
                Weighting::SmithNichols,
                Weighting::Exact,
                Weighting::Nilearn,
                Weighting::Fsl,
                Weighting::Palm,
            ] {
                let p = TfceParams {
                    e: 0.5,
                    h: 2.0,
                    start: 0.25,
                    step: 0.5,
                    weighting: w,
                };
                let fast = tfce(&dom, &stat, &p).unwrap();
                let slow = tfce_naive(&dom, &stat, &p).unwrap();
                assert_map_close(
                    &format!("G1 synth {dims:?} {conn:?} t{trial} {w:?}"),
                    &fast,
                    &slow,
                    REL,
                    ABS_FLOOR,
                );
            }
        }
    }
}

#[test]
fn g2_naive_matches_mne() {
    for name in SMALL {
        let fx = load(name);
        let dom = fx.domain();
        let got = tfce_naive(&dom, &fx.stat, &params(&fx, Weighting::MneStep)).unwrap();
        assert_map_close(
            &format!("G2 {name} (MNE {})", fx.mne_version),
            &got,
            &fx.expected_mne,
            REL,
            ABS_FLOOR,
        );
    }
}

#[test]
fn g3_union_find_matches_mne() {
    for name in SMALL.iter().copied().chain(["bench"]) {
        let fx = load(name);
        let dom = fx.domain();
        let got = tfce(&dom, &fx.stat, &params(&fx, Weighting::MneStep)).unwrap();
        assert_map_close(
            &format!("G3 {name} (MNE {})", fx.mne_version),
            &got,
            &fx.expected_mne,
            REL,
            ABS_FLOOR,
        );
    }
}

#[test]
fn g4_naive_matches_numpy_smith_nichols() {
    for name in SMALL {
        let fx = load(name);
        let dom = fx.domain();
        let got = tfce_naive(&dom, &fx.stat, &params(&fx, Weighting::SmithNichols)).unwrap();
        assert_map_close(
            &format!("G4 {name}"),
            &got,
            &fx.expected_smith_nichols,
            REL,
            ABS_FLOOR,
        );
    }
}

#[derive(serde::Deserialize)]
struct PalmTool {
    expected: Vec<f64>,
}

#[derive(serde::Deserialize)]
struct PalmCase {
    name: String,
    dims: [usize; 3],
    mask: String,
    stat: Vec<f64>,
    e: f64,
    h: f64,
    fsl: PalmTool,
    palm: PalmTool,
}

#[derive(serde::Deserialize)]
struct PalmFixture {
    cases: Vec<PalmCase>,
}

/// FSL `fslmaths -tfce 2 0.5 6` and PALM `palm_tfce` (6-connectivity, H = 2,
/// E = 0.5), each against its own rule; `scripts/gen_palm_tfce.py` documents
/// both rules with their source functions. Both write float32 (FSL) or are fed
/// float32-rounded input (PALM), so the tolerance is rel 1e-6. Worst case of
/// the generator's scipy re-computation of each rule against the tool, relative to
/// the map maximum: FSL 2.4e-7 (float32 output), PALM 6.2e-16.
///  * FSL: `Weighting::Fsl`, strict membership, weight `h^H` without a step
///    factor, on FSL's float32 threshold loop.
///  * PALM: `Weighting::Palm`, the 100-step `>=` grid with top threshold = max,
///    weight `h^H · dh`, `dh = max / 100`.
#[test]
fn g4_matches_fsl_and_palm() {
    const REL_TOOL: f64 = 1e-6;
    let path = format!(
        "{}/tests/fixtures/tfce_palm.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing fixture {path}: {e} — run scripts/gen_palm_tfce.py"));
    let fx: PalmFixture = serde_json::from_str(&txt).expect("fixture parse");
    let mut compared = 0;
    for c in &fx.cases {
        let mask: Vec<bool> = c.mask.bytes().map(|b| b == b'1').collect();
        let dom = Domain::from_mask(&mask, c.dims, Conn::Face).unwrap();

        let params = |weighting| TfceParams {
            e: c.e,
            h: c.h,
            // Unused by `Fsl` and `Palm`, which build their own grids; validated.
            start: 0.0,
            step: 1.0,
            weighting,
        };
        let got = tfce(&dom, &c.stat, &params(Weighting::Fsl)).unwrap();
        assert_map_close(
            &format!("G4 FSL {}", c.name),
            &got,
            &c.fsl.expected,
            REL_TOOL,
            REL_TOOL,
        );
        compared += 1;

        let got = tfce(&dom, &c.stat, &params(Weighting::Palm)).unwrap();
        assert_map_close(
            &format!("G4 PALM {}", c.name),
            &got,
            &c.palm.expected,
            REL_TOOL,
            REL_TOOL,
        );
        compared += 1;
    }
    assert_eq!(compared, 8, "4 maps x 2 tools");
}

/// A CSR domain over the same graph as `lat`, built from its `to_csr`. The
/// export must be symmetric, without a repeated column, and hold `n_edges`
/// entries: `from_csr` checks none of these, and the sweep assumes the first
/// two.
fn as_csr(lat: &Domain) -> Domain {
    let (offsets, neighbours) = lat.to_csr().unwrap();
    let row = |i: usize| &neighbours[offsets[i] as usize..offsets[i + 1] as usize];
    for i in 0..offsets.len() - 1 {
        let r = row(i);
        for (k, &j) in r.iter().enumerate() {
            assert!(!r[..k].contains(&j), "node {i}: repeated neighbour {j}");
            assert!(
                row(j as usize).contains(&(i as u32)),
                "edge {i} -> {j} has no reverse"
            );
        }
    }
    assert_eq!(neighbours.len(), lat.n_edges(), "to_csr edge count");
    let csr = Domain::from_csr(offsets.clone(), neighbours.clone()).unwrap();
    assert_eq!(csr.to_csr().unwrap(), (offsets, neighbours), "CSR to_csr");
    assert_eq!(csr.n_edges(), lat.n_edges(), "CSR n_edges");
    csr
}

/// The fixture with every third in-mask voxel dropped, keeping the stat values
/// of the survivors. Several fixture masks are all-true, where `lin_of` is the
/// identity and the lattice sweep's scatter, gather and node walk degenerate;
/// thinning is what puts them under test.
fn thinned(fx: &Fixture) -> (Domain, Vec<f64>) {
    let mut mask = fx.mask_bools();
    let mut stat = Vec::new();
    let mut node = 0usize;
    for m in mask.iter_mut() {
        if *m {
            if node % 3 == 2 {
                *m = false;
            } else {
                stat.push(fx.stat[node]);
            }
            node += 1;
        }
    }
    (
        Domain::from_mask(&mask, fx.dims, conn_of(fx.conn)).unwrap(),
        stat,
    )
}

/// The lattice sweep and the CSR sweep are the same computation on the same
/// graph: `tfce` on `from_mask` matches `tfce` on the CSR read out of it, for
/// every weighting and every fixture, dense and thinned. This is also the
/// round trip of `to_csr` through `from_csr` (see `as_csr`). (Not bit equality —
/// the two index spaces visit tied stats in different orders, so bank
/// additions group differently.)
#[test]
fn lattice_matches_csr_on_fixtures() {
    for name in SMALL.iter().copied().chain(["bench"]) {
        let fx = load(name);
        let (thin_dom, thin_stat) = thinned(&fx);
        for (kind, lat, stat) in [
            ("dense", fx.domain(), fx.stat.clone()),
            ("thinned", thin_dom, thin_stat),
        ] {
            let csr = as_csr(&lat);
            // `SmithNichols` is this crate's name for the FSL/PALM stepped rule.
            for w in [
                Weighting::MneStep,
                Weighting::SmithNichols,
                Weighting::Exact,
                Weighting::Nilearn,
            ] {
                let p = params(&fx, w);
                let a = tfce(&lat, &stat, &p).unwrap();
                let b = tfce(&csr, &stat, &p).unwrap();
                assert_map_close(
                    &format!("lattice-vs-csr {name} {kind} {w:?}"),
                    &a,
                    &b,
                    REL,
                    ABS_FLOOR,
                );
            }
        }
    }
}

/// A CSR node may have any number of neighbours, not only a lattice's 26: a
/// star whose hub has the lowest stat, so it activates after all 30 leaves.
#[test]
fn csr_hub_with_more_than_26_neighbours() {
    let leaves = 30u32;
    let mut offsets = vec![0, leaves];
    let mut neighbours: Vec<u32> = (1..=leaves).collect();
    for _ in 0..leaves {
        neighbours.push(0);
        offsets.push(neighbours.len() as u32);
    }
    let dom = Domain::from_csr(offsets, neighbours).unwrap();
    let mut stat = vec![2.0; leaves as usize + 1];
    stat[0] = 1.0;
    for w in [
        Weighting::MneStep,
        Weighting::SmithNichols,
        Weighting::Exact,
        Weighting::Nilearn,
    ] {
        let p = TfceParams {
            e: 0.5,
            h: 2.0,
            start: 0.25,
            step: 0.5,
            weighting: w,
        };
        let fast = tfce(&dom, &stat, &p).unwrap();
        let slow = tfce_naive(&dom, &stat, &p).unwrap();
        assert_map_close(&format!("star {w:?}"), &fast, &slow, REL, ABS_FLOOR);
    }
}

/// G6 — `tfce_bands` (union-find) ≈ `tfce_bands_naive` under non-strict
/// membership and an irregular hand-written grid, on every small fixture.
#[test]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn g6_bands_union_find_matches_naive() {
    for name in SMALL {
        let fx = load(name);
        let dom = fx.domain();
        let max = fx.stat.iter().cloned().fold(f64::MIN, f64::max);
        if !(max > 0.0) {
            continue;
        }
        // Irregular, strictly increasing grid ending below max; weights
        // deliberately not a power law so the sum is not a special case.
        let ths: Vec<f64> = [0.05, 0.2, 0.21, 0.5, 0.8, 0.95]
            .iter()
            .map(|f| f * max)
            .collect();
        let ws: Vec<f64> = vec![1.0, 0.5, 2.0, 0.25, 3.0, 0.1];
        for strict in [true, false] {
            let fast = tfce_bands(&dom, &fx.stat, &ths, &ws, 0.5, strict).unwrap();
            let slow = tfce_bands_naive(&dom, &fx.stat, &ths, &ws, 0.5, strict).unwrap();
            assert_map_close(
                &format!("G6 {name} strict={strict}"),
                &fast,
                &slow,
                REL,
                ABS_FLOOR,
            );
        }
    }
}

/// Non-strict membership must differ from strict when a node sits exactly on
/// a threshold (that is the whole reason the flag exists).
#[test]
fn g6_strict_flag_changes_membership_on_ties() {
    let dom = Domain::from_volume([3, 1, 1], Conn::Face);
    let stat = [1.0, 2.0, 3.0];
    let ths = [1.0, 2.0];
    let ws = [1.0, 1.0];
    let strict = tfce_bands(&dom, &stat, &ths, &ws, 1.0, true).unwrap();
    let loose = tfce_bands(&dom, &stat, &ths, &ws, 1.0, false).unwrap();
    // strict: band 1.0 = {2,3} (size 2), band 2.0 = {3} (size 1)
    assert_eq!(strict, vec![0.0, 2.0, 3.0]);
    // loose: band 1.0 = {1,2,3} (size 3), band 2.0 = {2,3} (size 2)
    assert_eq!(loose, vec![3.0, 5.0, 5.0]);
}

#[test]
fn tfce_bands_rejects_bad_bands() {
    let dom = Domain::from_volume([2, 1, 1], Conn::Face);
    let s = [1.0, 2.0];
    let bad = neurostats::NeuroError::InvalidBands;
    assert_eq!(
        tfce_bands(&dom, &s, &[1.0, 1.0], &[1.0, 1.0], 0.5, true),
        Err(bad)
    );
    assert_eq!(
        tfce_bands(&dom, &s, &[1.0], &[1.0, 1.0], 0.5, true),
        Err(bad)
    );
    assert_eq!(
        tfce_bands(&dom, &s, &[1.0, f64::NAN], &[1.0, 1.0], 0.5, true),
        Err(bad)
    );
    assert_eq!(
        tfce_bands(&dom, &s, &[1.0], &[1.0], f64::INFINITY, true),
        Err(neurostats::NeuroError::InvalidParams)
    );
    // Empty band list is legal: every node 0.
    assert_eq!(
        tfce_bands(&dom, &s, &[], &[], 0.5, true).unwrap(),
        vec![0.0, 0.0]
    );
}

const WEIGHTINGS: [Weighting; 6] = [
    Weighting::MneStep,
    Weighting::SmithNichols,
    Weighting::Exact,
    Weighting::Nilearn,
    Weighting::Fsl,
    Weighting::Palm,
];

/// The fixture map with every other node negated. With `balanced`, one node
/// is then forced to `+m` and another to `-m`, `m = 1.5 · max |stat|`, so both
/// signs have the same maximum.
fn signed(fx: &Fixture, balanced: bool) -> Vec<f64> {
    let mut stat: Vec<f64> = fx
        .stat
        .iter()
        .enumerate()
        .map(|(i, &s)| if i % 2 == 0 { s } else { -s })
        .collect();
    if balanced {
        let m = 1.5 * stat.iter().fold(0.0f64, |a, s| a.max(s.abs()));
        let last = stat.len() - 1;
        stat[0] = m;
        stat[last] = -m;
    }
    stat
}

/// G13 — the three tails against `tfce_naive`: positive is the naive map,
/// negative is the naive map of `-stat`, two-sided is their difference.
/// `tfce_naive` builds each grid from its own map's maximum, so it is the
/// two-sided oracle where the shared grid changes nothing: for `MneStep`,
/// `SmithNichols` and `Exact` on any map, and for `Nilearn`, `Fsl` and `Palm`,
/// whose grids scale with the maximum, on a map whose two signs have the same
/// maximum.
#[test]
fn g13_tails_match_naive() {
    let mut ws = TfceWorkspace::new(0);
    for name in ["grid4", "blob", "ties", "two_clusters"] {
        let fx = load(name);
        let dom = fx.domain();
        for balanced in [false, true] {
            let stat = signed(&fx, balanced);
            let neg: Vec<f64> = stat.iter().map(|s| -s).collect();
            for w in WEIGHTINGS {
                let scales = matches!(w, Weighting::Nilearn | Weighting::Fsl | Weighting::Palm);
                if scales && !balanced {
                    continue;
                }
                let p = params(&fx, w);
                let up = tfce_naive(&dom, &stat, &p).unwrap();
                let down = tfce_naive(&dom, &neg, &p).unwrap();
                let both: Vec<f64> = up.iter().zip(&down).map(|(a, b)| a - b).collect();
                let mut got = vec![f64::NAN; dom.n_nodes()];
                for (tail, want) in [
                    (Tail::Positive, &up),
                    (Tail::Negative, &down),
                    (Tail::TwoSided, &both),
                ] {
                    tfce_tail_into(&dom, &stat, &p, tail, &mut ws, &mut got).unwrap();
                    assert_map_close(
                        &format!("G13 {name} balanced={balanced} {w:?} {tail:?}"),
                        &got,
                        want,
                        REL,
                        ABS_FLOOR,
                    );
                }
            }
        }
    }
}

/// Under `Nilearn` both passes of a two-sided call use the grid of
/// `max |stat|`. Two adjacent nodes, stat = [100, -50], E = 1, H = 2: the grid
/// is h_k = k for k = 1..=100. Node 0 is alone in all 100 bands of the
/// positive pass: Σ k² = 338350. Node 1 is alone in bands 1..=50 of the
/// negative pass: Σ_{k≤50} k² = 42925. On its own grid (h_k = k/2) the
/// negative pass would give 84587.5. nilearn 0.14.1
/// `calculate_tfce(E=1, H=2, two_sided_test=True)` returns [338350, -42925].
#[test]
fn g13_two_sided_nilearn_grid_comes_from_max_abs() {
    let dom = Domain::from_volume([2, 1, 1], Conn::Face);
    let p = TfceParams {
        e: 1.0,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Nilearn,
    };
    let mut ws = TfceWorkspace::new(2);
    let mut got = vec![f64::NAN; 2];
    tfce_tail_into(&dom, &[100.0, -50.0], &p, Tail::TwoSided, &mut ws, &mut got).unwrap();
    assert_map_close("G13 hand", &got, &[338350.0, -42925.0], REL, ABS_FLOOR);
}

/// One workspace reused across tails, weightings and domains of different
/// size gives the bits a fresh workspace gives: nothing of an earlier call
/// (the negated map, its TFCE, the grid) leaks into a later one.
#[test]
fn g13_workspace_reuse_across_tails_is_bitwise() {
    let mut shared = TfceWorkspace::new(0);
    for name in [
        "bench",
        "grid4",
        "blob",
        "ties",
        "flat",
        "single",
        "empty_grid",
        "two_clusters",
    ] {
        let fx = load(name);
        let dom = fx.domain();
        let stat: Vec<f64> = fx
            .stat
            .iter()
            .enumerate()
            .map(|(i, &s)| if i % 3 == 0 { -0.6 * s } else { s })
            .collect();
        for w in WEIGHTINGS {
            let p = params(&fx, w);
            for tail in [Tail::TwoSided, Tail::Negative, Tail::Positive] {
                let mut want = vec![f64::NAN; dom.n_nodes()];
                let mut fresh = TfceWorkspace::new(dom.n_nodes());
                tfce_tail_into(&dom, &stat, &p, tail, &mut fresh, &mut want).unwrap();
                let mut got = vec![f64::NAN; dom.n_nodes()];
                tfce_tail_into(&dom, &stat, &p, tail, &mut shared, &mut got).unwrap();
                assert_eq!(got, want, "reuse {name} {w:?} {tail:?}");
            }
        }
    }
}

/// A map with no negative value: the negative tail is all zeros and the
/// two-sided tail equals the positive tail. An all-zero map is all zeros
/// under every tail. Compared as bits, so no NaN and no `-0.0` slips through.
#[test]
fn g13_one_signed_and_zero_maps() {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let zeros = bits(&[0.0; 6]);
    let dom = Domain::from_volume([3, 2, 1], Conn::Face);
    let stat = [0.5, 2.0, 0.0, 1.5, 3.0, 0.25];
    let mut ws = TfceWorkspace::new(dom.n_nodes());
    for w in WEIGHTINGS {
        let p = TfceParams {
            e: 0.5,
            h: 2.0,
            start: 0.0,
            step: 0.25,
            weighting: w,
        };
        let up = tfce(&dom, &stat, &p).unwrap();
        let mut got = vec![f64::NAN; 6];
        tfce_tail_into(&dom, &stat, &p, Tail::Negative, &mut ws, &mut got).unwrap();
        assert_eq!(bits(&got), zeros, "{w:?} negative");
        tfce_tail_into(&dom, &stat, &p, Tail::TwoSided, &mut ws, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&up), "{w:?} two-sided");
        for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
            tfce_tail_into(&dom, &[0.0; 6], &p, tail, &mut ws, &mut got).unwrap();
            assert_eq!(bits(&got), zeros, "{w:?} {tail:?} zero map");
        }
    }
}

#[test]
fn tfce_tail_into_rejects_bad_inputs() {
    let dom = Domain::from_volume([2, 1, 1], Conn::Face);
    let p = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Nilearn,
    };
    let mut ws = TfceWorkspace::new(2);
    let mut out = vec![0.0; 2];
    let mut short = vec![0.0; 1];
    for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
        assert_eq!(
            tfce_tail_into(&dom, &[1.0], &p, tail, &mut ws, &mut out),
            Err(neurostats::NeuroError::MismatchedLengths {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            tfce_tail_into(&dom, &[1.0, 2.0], &p, tail, &mut ws, &mut short),
            Err(neurostats::NeuroError::MismatchedLengths {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            tfce_tail_into(&dom, &[1.0, f64::NAN], &p, tail, &mut ws, &mut out),
            Err(neurostats::NeuroError::NonFiniteStat)
        );
    }
}

/// `Fsl` runs its grid in float32: a value past `f32::MAX`, of either sign,
/// is refused; the same map is fine under `Palm`, whose grid is `f64`.
#[test]
fn fsl_refuses_values_past_float32() {
    let dom = Domain::from_volume([2, 1, 1], Conn::Face);
    let p = |weighting| TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting,
    };
    for stat in [[1e39, 1.0], [1.0, -1e39]] {
        assert_eq!(
            tfce(&dom, &stat, &p(Weighting::Fsl)),
            Err(neurostats::NeuroError::InvalidParams)
        );
        assert!(tfce(&dom, &stat, &p(Weighting::Palm)).is_ok());
    }
}

/// Left Riemann sum → integral: node-wise max |SmithNichols(step) − Exact| is
/// O(step). Bound C·step with C taken from the larger of the two coarse-step
/// ratios (0.4 and 0.2): `2 · max(err(0.4)/0.4, err(0.2)/0.2)` — a single
/// coarse step can land a grid edge exactly on a tie value and understate the
/// true per-step error, so two steps guard against one of them being lucky.
/// The bound is calibrated on the coarse steps, so it tolerates an `Exact`
/// offset up to about `C·s` at the finest step `s`; `1e-3` keeps that offset
/// below a thousandth of the per-step slope.
/// No per-step ordering asserted (band edges land differently on each grid).
#[test]
fn g11_exact_is_limit_of_smith_nichols() {
    for name in SMALL {
        let fx = load(name);
        let dom = fx.domain();
        let exact = tfce(&dom, &fx.stat, &params(&fx, Weighting::Exact)).unwrap();
        let err = |step: f64| -> f64 {
            let p = TfceParams {
                step,
                ..params(&fx, Weighting::SmithNichols)
            };
            let sn = tfce(&dom, &fx.stat, &p).unwrap();
            sn.iter()
                .zip(&exact)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
        };
        let c = 2.0 * (err(0.4) / 0.4).max(err(0.2) / 0.2);
        for step in [0.1, 0.025, 1e-3] {
            let e = err(step);
            assert!(
                e <= c * step + 1e-12,
                "G11 {name}: err({step}) = {e:e} > C·step = {:e}",
                c * step
            );
        }
    }
}

/// TFCE on a path graph written out band by band: per `(h, w)` band the
/// members are `stat > h` (`strict`) or `stat >= h`, a member's extent is the
/// length of its run of members, and `TFCE(v) = Σ w · extent^e`. A `+∞` node
/// is a member of every band.
fn path_tfce(stat: &[f64], bands: &[(f64, f64)], e: f64, strict: bool) -> Vec<f64> {
    let n = stat.len();
    let mut out = vec![0.0; n];
    for &(h, w) in bands {
        let m: Vec<bool> = stat
            .iter()
            .map(|&s| if strict { s > h } else { s >= h })
            .collect();
        let mut i = 0;
        while i < n {
            if !m[i] {
                i += 1;
                continue;
            }
            let j = (i..n).find(|&k| !m[k]).unwrap_or(n);
            for o in &mut out[i..j] {
                *o += w * ((j - i) as f64).powf(e);
            }
            i = j;
        }
    }
    out
}

/// A `+∞` node is in its cluster at every threshold and its own TFCE is
/// `+∞`; every finite node gets the per-band sum with the `+∞` node counted
/// in its run. The grids run to the largest finite value, `M = 2`.
#[test]
fn infinite_node_is_in_every_band() {
    let dom = Domain::from_volume([8, 1, 1], Conn::Face);
    let inf = f64::INFINITY;
    let stat = [0.4, 1.3, inf, 2.0, 0.2, -0.5, 1.6, 0.9];
    let (m, e, h) = (2.0f64, 0.5, 2.0);
    let p = |weighting| TfceParams {
        e,
        h,
        start: 0.0,
        step: 0.5,
        weighting,
    };
    for w in [Weighting::Exact, Weighting::Fsl, Weighting::Palm] {
        let (bands, strict): (Vec<(f64, f64)>, bool) = match w {
            Weighting::Exact => {
                let mut u: Vec<f64> = stat
                    .iter()
                    .copied()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .collect();
                u.sort_by(f64::total_cmp);
                u.dedup();
                u.insert(0, 0.0);
                let b = u
                    .windows(2)
                    .map(|x| (x[0], (x[1].powi(3) - x[0].powi(3)) / 3.0))
                    .collect();
                (b, true)
            }
            Weighting::Fsl => {
                let dt = (m / 100.0) as f32;
                let mut b = Vec::new();
                let mut cur = 0.0f32;
                while cur < m as f32 + dt {
                    let hi = f64::from(cur);
                    b.push((hi, hi.powf(h)));
                    cur += dt;
                }
                (b, true)
            }
            _ => {
                let b = (1..=100)
                    .map(|k| {
                        let hk = if k == 100 { m } else { k as f64 * (m / 100.0) };
                        (hk, hk.powf(h) * m / 100.0)
                    })
                    .collect();
                (b, false)
            }
        };
        let oracle = path_tfce(&stat, &bands, e, strict);
        let scale = [0, 1, 3, 4, 5, 6, 7]
            .iter()
            .fold(0.0f64, |a, &v| a.max(oracle[v].abs()));
        for (name, got) in [
            ("tfce", tfce(&dom, &stat, &p(w)).unwrap()),
            ("naive", tfce_naive(&dom, &stat, &p(w)).unwrap()),
        ] {
            assert_eq!(got[2], inf, "{w:?} {name}");
            for v in [0, 1, 3, 4, 5, 6, 7] {
                let tol = (ABS_FLOOR * scale).max(REL * oracle[v].abs());
                assert!(
                    (got[v] - oracle[v]).abs() <= tol,
                    "{w:?} {name}[{v}]: got {:e}, want {:e}",
                    got[v],
                    oracle[v]
                );
            }
        }
    }
}

/// With no finite value above 0 every grid is empty and the `Exact` sweep
/// has no finite height: the finite nodes get 0, the `+∞` nodes `+∞`.
#[test]
fn infinite_nodes_without_a_positive_finite_value() {
    let dom = Domain::from_volume([5, 1, 1], Conn::Face);
    let inf = f64::INFINITY;
    let p = |weighting| TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 0.5,
        weighting,
    };
    let cases = [
        ([-1.0, inf, 0.0, inf, -2.0], [0.0, inf, 0.0, inf, 0.0]),
        ([inf; 5], [inf; 5]),
    ];
    for (stat, want) in cases {
        for w in [
            Weighting::Exact,
            Weighting::SmithNichols,
            Weighting::MneStep,
            Weighting::Nilearn,
            Weighting::Fsl,
            Weighting::Palm,
        ] {
            assert_eq!(tfce(&dom, &stat, &p(w)).unwrap(), want, "{w:?} {stat:?}");
            assert_eq!(
                tfce_naive(&dom, &stat, &p(w)).unwrap(),
                want,
                "{w:?} {stat:?} naive"
            );
        }
    }
}

/// A `+∞` and a `−∞` node under the negative and two-sided tails: each
/// infinite node gets `±∞` and no node is NaN (no `∞ − ∞`).
#[test]
fn infinite_nodes_under_every_tail() {
    let dom = Domain::from_volume([7, 1, 1], Conn::Face);
    let inf = f64::INFINITY;
    let stat = [0.5, inf, 1.2, -0.8, -inf, -1.5, 2.0];
    let mut ws = TfceWorkspace::new(7);
    for w in [Weighting::Exact, Weighting::Palm] {
        let p = TfceParams {
            e: 0.5,
            h: 2.0,
            start: 0.0,
            step: 0.5,
            weighting: w,
        };
        let run = |tail, ws: &mut TfceWorkspace| {
            let mut out = vec![0.0; 7];
            tfce_tail_into(&dom, &stat, &p, tail, ws, &mut out).unwrap();
            out
        };
        let pos = run(Tail::Positive, &mut ws);
        let neg = run(Tail::Negative, &mut ws);
        let two = run(Tail::TwoSided, &mut ws);
        assert_eq!(neg[4], inf, "{w:?}");
        assert_eq!(neg[1], 0.0, "{w:?}");
        assert_eq!(two[1], inf, "{w:?}");
        assert_eq!(two[4], -inf, "{w:?}");
        assert!(two.iter().all(|t| !t.is_nan()), "{w:?}: {two:?}");
        if w == Weighting::Exact {
            for v in 0..7 {
                assert_eq!(two[v], pos[v] - neg[v], "node {v}");
            }
        }
    }
}
