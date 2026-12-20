#![cfg(feature = "std")]
//! BCA engine gates (`PermProblem::bca_patterns`,
//! `PermProblem::bca_searchlight`). The oracle is
//! `tests/fixtures/bca_small.json` from `scripts/gen_bca_golden.py`: NumPy
//! and SciPy (`eigh`, `svd`, `ndtri_exp` of `f.logsf` and `t.logsf`), the
//! centres and spheres from voxel coordinates rather than the affine, and the
//! TFCE step neurostats's own `tfce` (checked separately in
//! `tests/tfce_oracle.rs`).
//!   B1 — shared patterns: map, `dof` and the sum of draw 0 against NumPy
//!   B2 — searchlight: centre map, its TFCE and `local_z` against NumPy, on
//!        a set with every sphere larger than n (components from `XX'`) and
//!        one with every sphere smaller (from `X'X`)
//!   B3 — draw b of either engine is the observed draw of the shuffled
//!        behaviour
//!   B4 — split and extend leave every bit unchanged; a stored null of other
//!        geometry is refused
//!   B5 — degenerate inputs: equal row means, a constant voxel, a sphere of
//!        one voxel, failed draws, refused arguments
//!   B6 — `cancel` stops either set-up at any of its calls, and changes no
//!        bit when it never says stop
mod common;

use common::assert_map_close;
use commonstats::linalg::{cholesky, solve_lower, solve_lower_t};
use commonstats::resample::draw_permutation;
use neurostats::{
    Conn, Domain, Engine, Inference, Layout, NeuroError, NullPartial, PermOpts, PermProblem,
    PermWorkspace, Store, Tail, TfceParams, Weighting, finalize, nuisance_basis, run_range,
    stat_batch,
};
use serde::Deserialize;

#[derive(Deserialize)]
#[allow(dead_code)]
struct Fixture {
    dims: [usize; 3],
    affine: [f64; 12],
    mask: Vec<bool>,
    #[serde(rename = "V")]
    v: usize,
    n: usize,
    y: Vec<f64>,
    x: Vec<f64>,
    #[serde(rename = "Z")]
    z: Vec<f64>,
    lam: f64,
    patterns_t: Vec<f64>,
    patterns_sum: f64,
    patterns_df: usize,
    searchlight: Vec<SlSet>,
}

#[derive(Deserialize)]
struct SlSet {
    n: usize,
    radius_mm: f64,
    stride: usize,
    n_comp: usize,
    y: Vec<f64>,
    x: Vec<f64>,
    #[serde(rename = "Z")]
    z: Vec<f64>,
    centres: Vec<u32>,
    sphere_sizes: Vec<usize>,
    centre_z: Vec<f64>,
    tfce: Vec<f64>,
    local_z: Vec<f64>,
}

fn load() -> Fixture {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bca_small.json");
    let txt = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("missing fixture {path}: {e} — run scripts/gen_bca_golden.py"));
    serde_json::from_str(&txt).expect("fixture parse")
}

/// The store of `y` (`n` rows; intercept and `z` as nuisance).
fn store_of(y: &[f64], z: &[f64], n: usize, v: usize) -> Store {
    let basis = nuisance_basis(z, n, true).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    Store::from_f64(y, n, v, &rows, &basis).unwrap()
}

/// The domain over the mask and the store of `y` with the fixture's `Z`.
fn setup(fx: &Fixture, y: &[f64]) -> (Domain, Store) {
    let dom = Domain::from_mask(&fx.mask, fx.dims, Conn::Face).unwrap();
    (dom, store_of(y, &fx.z, fx.n, fx.v))
}

fn layout(fx: &Fixture, radius_mm: f64, stride: usize) -> Layout {
    Layout::from_affine(&fx.mask, fx.dims, &fx.affine, radius_mm, stride).unwrap()
}

/// Each row's mean over the nodes, and the largest raw column norm.
fn row_stats(y: &[f64], n: usize, v: usize) -> (Vec<f64>, f64) {
    let means = y
        .chunks_exact(v)
        .map(|r| r.iter().sum::<f64>() / v as f64)
        .collect();
    let scale = (0..v)
        .map(|j| (0..n).map(|i| y[i * v + j].powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max);
    (means, scale)
}

/// TFCE of the searchlight: exact weighting from 0 (`step` unused).
fn exact() -> TfceParams {
    TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    }
}

fn run(p: &PermProblem<'_>) -> Inference {
    let mut ws = PermWorkspace::new(p);
    finalize(p, &run_range(p, p.draws(), &mut ws).unwrap()).unwrap()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x` residualised against the store's basis, at unit norm.
fn unit_resid(x: &[f64], store: &Store) -> Vec<f64> {
    let mut e = x.to_vec();
    for _ in 0..2 {
        for u in store.basis().chunks_exact(e.len()) {
            let c = dot(u, &e);
            e.iter_mut().zip(u).for_each(|(a, b)| *a -= c * b);
        }
    }
    let nrm = dot(&e, &e).sqrt();
    e.iter_mut().for_each(|a| *a /= nrm);
    e
}

fn patterns<'a>(
    dom: &'a Domain,
    store: &'a Store,
    y: &[f64],
    x: &[f64],
    lam: f64,
    opts: &PermOpts<'a>,
) -> PermProblem<'a> {
    let (means, scale) = row_stats(y, store.n(), store.n_nodes());
    PermProblem::bca_patterns(dom, store, &means, scale, x, lam, opts).unwrap()
}

fn searchlight<'a>(
    lay: &'a Layout,
    store: &'a Store,
    y: &[f64],
    x: &[f64],
    n_comp: usize,
    opts: &PermOpts<'a>,
) -> Result<PermProblem<'a>, NeuroError> {
    let (means, scale) = row_stats(y, store.n(), store.n_nodes());
    PermProblem::bca_searchlight(lay, store, &means, scale, x, n_comp, opts)
}

#[test]
fn patterns_matches_numpy() {
    let fx = load();
    let (dom, store) = setup(&fx, &fx.y);
    let opts = PermOpts::new(None, Tail::TwoSided, 2809, 1);
    let p = patterns(&dom, &store, &fx.y, &fx.x, fx.lam, &opts);
    let r = run(&p);
    assert_map_close("t", p.stat_obs(), &fx.patterns_t, 1e-10, 1e-12);
    assert_eq!(r.df, fx.patterns_df);
    let want = fx.patterns_sum;
    let got = r.null.sum_t[0];
    assert!((got - want).abs() <= 1e-10 * want, "{got} vs {want}");
}

#[test]
fn searchlight_matches_numpy() {
    let fx = load();
    assert_eq!(fx.searchlight.len(), 2);
    for (k, s) in fx.searchlight.iter().enumerate() {
        let lay = layout(&fx, s.radius_mm, s.stride);
        assert_eq!(lay.centres(), &s.centres[..], "set {k}");
        let sizes: Vec<usize> = (0..s.centres.len()).map(|c| lay.sphere(c).len()).collect();
        assert_eq!(sizes, s.sphere_sizes, "set {k}");
        // Set 0: every sphere larger than n, so the components come from
        // XX'; set 1: every sphere smaller, from X'X.
        let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
        assert!(if k == 0 { *lo > s.n } else { *hi < s.n }, "set {k}");
        let store = store_of(&s.y, &s.z, s.n, fx.v);
        let opts = PermOpts::new(Some(exact()), Tail::Positive, 2809, 1);
        let p = searchlight(&lay, &store, &s.y, &s.x, s.n_comp, &opts).unwrap();
        let r = run(&p);
        assert_map_close(
            &format!("centre z {k}"),
            p.stat_obs(),
            &s.centre_z,
            1e-9,
            1e-12,
        );
        assert_map_close(&format!("tfce {k}"), &r.null.tfce_obs, &s.tfce, 1e-9, 1e-9);
        assert_map_close(
            &format!("local_z {k}"),
            p.local_z(),
            &s.local_z,
            1e-9,
            1e-12,
        );
        assert!(r.q_fdr.is_empty());
        assert_eq!(r.df, s.n - 4 - s.n_comp);
        assert_eq!(
            r.null.engine,
            Engine::BcaSearchlight {
                n_comp: s.n_comp,
                stride: s.stride,
                radius_mm: s.radius_mm
            }
        );
    }
}

#[test]
fn bca_draw_is_the_observed_draw_of_the_shuffled_behaviour() {
    let fx = load();
    let (dom, store) = setup(&fx, &fx.y);
    let s = &fx.searchlight[0];
    let lay = layout(&fx, s.radius_mm, s.stride);
    let n = fx.n;
    let e = unit_resid(&fx.x, &store);
    let pat = PermOpts::new(None, Tail::TwoSided, 2809, 13);
    let loc = PermOpts::new(None, Tail::Positive, 2809, 13);
    let pp = patterns(&dom, &store, &fx.y, &fx.x, fx.lam, &pat);
    let pl = searchlight(&lay, &store, &fx.y, &fx.x, s.n_comp, &loc).unwrap();
    let rp = run(&pp);
    let (mut wp, mut wl) = (PermWorkspace::new(&pp), PermWorkspace::new(&pl));
    let mut perm = vec![0u32; n];
    for b in 1..=12u64 {
        draw_permutation(n, b, 2809, &mut perm).unwrap();
        let xb: Vec<f64> = perm.iter().map(|&r| e[r as usize]).collect();
        let one = |tail| PermOpts::new(None, tail, 2809, 1);
        let obs = patterns(&dom, &store, &fx.y, &xb, fx.lam, &one(Tail::TwoSided));
        let map = stat_batch(&pp, b..b + 1, &mut wp);
        assert_map_close(
            &format!("patterns draw {b}"),
            map,
            obs.stat_obs(),
            1e-12,
            0.0,
        );
        let want = obs.stat_obs().iter().map(|t| t * t).sum::<f64>() / rp.df as f64;
        let got = rp.null.sum_t[b as usize];
        assert!((got - want).abs() <= 1e-12 * want, "sum draw {b}");
        let obs = searchlight(&lay, &store, &fx.y, &xb, s.n_comp, &one(Tail::Positive)).unwrap();
        let map = stat_batch(&pl, b..b + 1, &mut wl);
        assert_map_close(
            &format!("searchlight draw {b}"),
            map,
            obs.stat_obs(),
            1e-10,
            1e-12,
        );
    }
}

/// The serial run of `p` (90 draws), checked equal to the merge of three
/// unequal ranges.
fn split(p: &PermProblem<'_>, tfce: bool) -> Inference {
    let serial = run(p);
    let mut ws = PermWorkspace::new(p);
    let mut merged = NullPartial::empty(p.n_nodes(), tfce);
    for r in [0..17, 17..50, 50..90] {
        commonstats::accum::Mergeable::merge(&mut merged, &run_range(p, r, &mut ws).unwrap());
    }
    assert_eq!(finalize(p, &merged).unwrap(), serial);
    serial
}

#[test]
fn bca_runs_split_and_extend_bitwise() {
    let fx = load();
    let (dom, store) = setup(&fx, &fx.y);
    let s = &fx.searchlight[0];
    let lay = layout(&fx, s.radius_mm, s.stride);
    let opts_p = PermOpts::new(None, Tail::TwoSided, 2809, 90);
    let opts_l = PermOpts::new(Some(exact()), Tail::Positive, 2809, 90);
    let local =
        |o: &PermOpts<'_>| run(&searchlight(&lay, &store, &fx.y, &fx.x, s.n_comp, o).unwrap());
    let pat = |o: &PermOpts<'_>| run(&patterns(&dom, &store, &fx.y, &fx.x, fx.lam, o));
    let full_p = split(
        &patterns(&dom, &store, &fx.y, &fx.x, fx.lam, &opts_p),
        false,
    );
    let pl = searchlight(&lay, &store, &fx.y, &fx.x, s.n_comp, &opts_l).unwrap();
    let full_l = split(&pl, true);
    assert_eq!(full_p.null.sum_t.len(), 90);
    assert!(full_l.null.sum_t.is_empty() && full_l.null.exceed.len() == lay.centres().len());
    // Batch width changes no bit.
    for batch in [1, 5, 32] {
        assert_eq!(
            local(&PermOpts { batch, ..opts_l }),
            full_l,
            "batch {batch}"
        );
    }
    let short_p = pat(&PermOpts {
        n_perm: 40,
        ..opts_p
    });
    let short_l = local(&PermOpts {
        n_perm: 40,
        ..opts_l
    });
    let ext = PermOpts {
        extend: Some(&short_l.null),
        ..opts_l
    };
    assert_eq!(
        pat(&PermOpts {
            extend: Some(&short_p.null),
            ..opts_p
        }),
        full_p
    );
    assert_eq!(local(&ext), full_l);
    // The same null continued with another radius or stride is refused.
    for (radius, stride) in [(4.0, s.stride), (s.radius_mm, 1)] {
        let other = layout(&fx, radius, stride);
        let r = searchlight(&other, &store, &fx.y, &fx.x, s.n_comp, &ext);
        assert_eq!(
            r.err(),
            Some(NeuroError::InvalidParams),
            "{radius} {stride}"
        );
    }
}

#[test]
fn equal_row_means_are_a_degenerate_design() {
    // Rows each centred: their means are rounding noise, not a direction, so
    // shared patterns leave them in and use dof = n − q − 1.
    let fx = load();
    let (n, v) = (fx.n, fx.v);
    let mut y = fx.y.clone();
    for row in y.chunks_exact_mut(v) {
        let m = row.iter().sum::<f64>() / v as f64;
        row.iter_mut().for_each(|x| *x -= m);
    }
    let (dom, store) = setup(&fx, &y);
    let q = store.q();
    let opts = PermOpts::new(None, Tail::TwoSided, 2809, 1);
    let p = patterns(&dom, &store, &y, &fx.x, fx.lam, &opts);
    let r = run(&p);
    assert_eq!(r.df, n - q - 1);
    // Dense route without the projection: M = G (G + λI)⁻¹ = I − λ (G + λI)⁻¹
    // with G = D D' of the store, r_v = z'M d_v / sqrt(z'M z · d_v'M d_v).
    let mut chol = store.gram();
    for i in 0..n {
        chol[i * n + i] += fx.lam;
    }
    cholesky(&mut chol, n).unwrap();
    let m = |x: &[f64]| -> Vec<f64> {
        let mut s = x.to_vec();
        solve_lower(&chol, n, &mut s).unwrap();
        solve_lower_t(&chol, n, &mut s).unwrap();
        x.iter().zip(&s).map(|(a, b)| a - fx.lam * b).collect()
    };
    let z = unit_resid(&fx.x, &store);
    let mz = m(&z);
    let dof = (n - q - 1) as f64;
    let want: Vec<f64> = store
        .as_slice()
        .chunks_exact(n)
        .map(|d| {
            let rv = dot(&mz, d) / (dot(&z, &mz) * dot(d, &m(d))).sqrt();
            rv * (dof / (1.0 - rv * rv)).sqrt()
        })
        .collect();
    assert_map_close("t", p.stat_obs(), &want, 1e-10, 1e-12);
    // The searchlight leaves them in too: df2 = n − q − k.
    let s = &fx.searchlight[0];
    let lay = layout(&fx, s.radius_mm, s.stride);
    let opts = PermOpts::new(None, Tail::Positive, 2809, 1);
    let r = run(&searchlight(&lay, &store, &y, &fx.x, s.n_comp, &opts).unwrap());
    assert_eq!(r.df, n - q - s.n_comp);
}

#[test]
fn degenerate_voxel_gives_zero_and_no_nan() {
    let fx = load();
    let (n, v) = (fx.n, fx.v);
    let s = &fx.searchlight[0];
    let flat = s.centres[3] as usize;
    let mut y = fx.y.clone();
    for row in y.chunks_exact_mut(v) {
        row[flat] = 3.0;
    }
    let (dom, store) = setup(&fx, &y);
    assert!(
        store.as_slice()[flat * n..(flat + 1) * n]
            .iter()
            .all(|&x| x == 0.0)
    );
    let lay = layout(&fx, s.radius_mm, s.stride);
    let pp = patterns(
        &dom,
        &store,
        &y,
        &fx.x,
        fx.lam,
        &PermOpts::new(None, Tail::TwoSided, 2809, 20),
    );
    let pl = searchlight(
        &lay,
        &store,
        &y,
        &fx.x,
        s.n_comp,
        &PermOpts::new(None, Tail::Positive, 2809, 20),
    )
    .unwrap();
    assert_eq!(pl.local_z()[flat], 0.0);
    assert!(pl.local_z().iter().all(|z| z.is_finite()));
    let (mut wp, mut wl) = (PermWorkspace::new(&pp), PermWorkspace::new(&pl));
    for b in 0..20u64 {
        let t = stat_batch(&pp, b..b + 1, &mut wp);
        assert_eq!(t[flat], 0.0, "draw {b}");
        assert!(t.iter().all(|x| !x.is_nan()), "patterns draw {b}");
        let map = stat_batch(&pl, b..b + 1, &mut wl);
        assert!(map.iter().all(|x| x.is_finite()), "searchlight draw {b}");
    }
}

/// A sphere of one voxel has one component, fewer than `n_comp`: its R² is
/// over that one, F still with `k = n_comp`, and the map stays finite.
#[test]
fn edge_sphere_with_few_voxels_has_finite_z() {
    let (n, dims) = (20usize, [10usize, 10, 10]);
    let mut mask = vec![false; 1000];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                mask[(i * 10 + j) * 10 + k] = true;
            }
        }
    }
    let lone = (8 * 10 + 8) * 10 + 8;
    mask[lone] = true;
    let aff = [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
    let lay = Layout::from_affine(&mask, dims, &aff, 4.0, 2).unwrap();
    let c = lay.centres().len() - 1;
    assert_eq!(lay.sphere(c), &[64]);
    let mut s = 2809u64;
    let mut r = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let y: Vec<f64> = (0..n * 65).map(|_| r()).collect();
    let x: Vec<f64> = (0..n).map(|_| r()).collect();
    let store = store_of(&y, &[], n, 65);
    let opts = PermOpts::new(Some(exact()), Tail::Positive, 2809, 30);
    let p = searchlight(&lay, &store, &y, &x, 5, &opts).unwrap();
    let res = run(&p);
    assert!(p.stat_obs().iter().all(|z| z.is_finite()));
    assert!(res.null.max_t.iter().all(|z| z.is_finite()));
    let lz = p.local_z()[64];
    assert!(lz.is_finite() && lz != 0.0);
}

#[test]
fn patterns_refuses_bad_arguments() {
    let fx = load();
    let (dom, store) = setup(&fx, &fx.y);
    let (means, scale) = row_stats(&fx.y, fx.n, fx.v);
    let opts = PermOpts::new(None, Tail::TwoSided, 2809, 1);
    for lam in [0.0, -1.0, f64::NAN] {
        let r = PermProblem::bca_patterns(&dom, &store, &means, scale, &fx.x, lam, &opts);
        assert_eq!(r.err(), Some(NeuroError::InvalidParams), "lam {lam}");
    }
    let tfce = PermOpts::new(Some(exact()), Tail::TwoSided, 2809, 1);
    let r = PermProblem::bca_patterns(&dom, &store, &means, scale, &fx.x, fx.lam, &tfce);
    assert_eq!(r.err(), Some(NeuroError::InvalidParams));
}

/// A draw whose `z` lies in the span of `[1, Z]` is a failed draw: NaN map,
/// counted.
#[test]
fn searchlight_counts_failed_draws() {
    let (n, seed, b) = (8usize, 2809u64, 200u64);
    let mask = [true, true, false, false];
    let aff = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let lay = Layout::from_affine(&mask, [4, 1, 1], &aff, 1.0, 1).unwrap();
    let y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let conf = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let data: Vec<f64> = (0..n * 2).map(|i| ((i * 7 + 3) % 5) as f64).collect();
    let store = store_of(&data, &conf, n, 2);
    let mut perm = vec![0u32; n];
    let in_span: Vec<usize> = (1..b)
        .filter(|&d| {
            draw_permutation(n, d, seed, &mut perm).unwrap();
            let shuffled: Vec<f64> = perm.iter().map(|&r| y[r as usize]).collect();
            shuffled == conf || shuffled.iter().zip(&conf).all(|(s, c)| *s == 1.0 - c)
        })
        .map(|d| d as usize)
        .collect();
    assert!(!in_span.is_empty());
    let opts = PermOpts::new(None, Tail::Positive, seed, b);
    let r = run(&searchlight(&lay, &store, &data, &y, 1, &opts).unwrap());
    assert_eq!(r.null.failed, in_span.len() as u64);
    for &d in &in_span {
        assert!(r.null.max_t[d].is_nan(), "draw {d}");
    }
}

#[test]
fn searchlight_refuses_bad_arguments() {
    let fx = load();
    let (_, store) = setup(&fx, &fx.y);
    let s = &fx.searchlight[0];
    let lay = layout(&fx, s.radius_mm, s.stride);
    let (n, q) = (fx.n, store.q());
    let two = PermOpts::new(None, Tail::TwoSided, 2809, 1);
    let pos = PermOpts::new(None, Tail::Positive, 2809, 1);
    let r = searchlight(&lay, &store, &fx.y, &fx.x, s.n_comp, &two);
    assert_eq!(r.err(), Some(NeuroError::InvalidParams));
    let r = searchlight(&lay, &store, &fx.y, &fx.x, 0, &pos);
    assert_eq!(r.err(), Some(NeuroError::InvalidParams));
    let max = n - q - 2;
    let r = searchlight(&lay, &store, &fx.y, &fx.x, max + 1, &pos);
    assert_eq!(
        r.err(),
        Some(NeuroError::TooManyComponents { max, got: max + 1 })
    );
    assert!(searchlight(&lay, &store, &fx.y, &fx.x, max, &pos).is_ok());
    let r = searchlight(&lay, &store, &fx.y, &fx.x[..n - 1], s.n_comp, &pos);
    assert_eq!(
        r.err(),
        Some(NeuroError::MismatchedLengths {
            expected: n,
            got: n - 1
        })
    );
    let small = Layout::from_affine(&[true; 8], [2, 2, 2], &fx.affine, 6.0, 2).unwrap();
    let r = searchlight(&small, &store, &fx.y, &fx.x, s.n_comp, &pos);
    assert_eq!(
        r.err(),
        Some(NeuroError::MismatchedLengths {
            expected: 8,
            got: fx.v
        })
    );
}

/// B6: the calls of `cancel` during a set-up are counted, then the set-up is
/// stopped at its first call, one in the middle and its last.
#[test]
fn cancel_stops_the_setup_and_never_changes_one() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let fx = load();
    let (dom, store) = setup(&fx, &fx.y);
    let lay = layout(&fx, fx.searchlight[0].radius_mm, fx.searchlight[0].stride);
    let (means, scale) = row_stats(&fx.y, fx.n, fx.v);
    let opts = |tail| PermOpts::new(None, tail, 5, 40);
    let patterns = |opts: &PermOpts<'_>| {
        PermProblem::bca_patterns(&dom, &store, &means, scale, &fx.x, fx.lam, opts)
            .map(|p| (run(&p), Vec::new()))
    };
    let local = |opts: &PermOpts<'_>| {
        PermProblem::bca_searchlight(&lay, &store, &means, scale, &fx.x, 3, opts)
            .map(|p| (run(&p), p.local_z().to_vec()))
    };
    type Built<'a> = &'a dyn Fn(&PermOpts<'_>) -> Result<(Inference, Vec<f64>), NeuroError>;
    let batches = 40usize.div_ceil(opts(Tail::Positive).batch);
    // Shared patterns go over the tiles of 256 nodes twice.
    let cases: [(Built<'_>, Tail, usize); 2] = [
        (&patterns, Tail::TwoSided, 2 * fx.v.div_ceil(256)),
        (&local, Tail::Positive, lay.centres().len()),
    ];
    for (build, tail, in_setup) in cases {
        assert!(in_setup > 2);
        let calls = AtomicUsize::new(0);
        let never = || {
            calls.fetch_add(1, Ordering::Relaxed);
            false
        };
        let mut o = opts(tail);
        let plain = build(&o).unwrap();
        o.cancel = Some(&never);
        assert_eq!(build(&o).unwrap(), plain);
        assert_eq!(calls.load(Ordering::Relaxed), in_setup + batches);

        for at in [1, in_setup / 2 + 1, in_setup] {
            let calls = AtomicUsize::new(0);
            let stop = || calls.fetch_add(1, Ordering::Relaxed) + 1 >= at;
            let mut o = opts(tail);
            o.cancel = Some(&stop);
            assert_eq!(build(&o).unwrap_err(), NeuroError::Cancelled);
            assert_eq!(calls.load(Ordering::Relaxed), at);
        }
    }
}
