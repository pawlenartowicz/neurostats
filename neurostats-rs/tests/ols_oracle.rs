#![cfg(feature = "std")]
//! OLS engine gates. The oracle throughout is the textbook path: one
//! least-squares fit per node from the normal equations on the raw columns.
//!   O1 — `nuisance_basis`: orthonormal, same span, dependent columns dropped
//!   O2 — `Store`: columns are unit-norm least-squares residuals; f32 source
//!        and row index; degenerate nodes
//!   O3 — the t of every draw ≈ a direct fit with that draw's design
//!        (`[z_b, confounds, 1]` with a tested regressor, sign-flipped rows
//!        with the intercept tested); with the row mean as a nuisance term
//!        (`PermOpts::mean_last`), `[z_b, confounds, row mean, 1]`
//!   O4 — `tfce_ols` maps, nulls in draw order and p-maps (TFCE and voxel
//!        FWE) ≈ a naive per-draw loop, three tails; Monte Carlo draws and
//!        exhaustive sign enumeration
//!   O5 — design edge cases and inputs the loop must refuse or survive
//!   O7 — the behaviour-shuffle statistic ≈ the loop written out
//!   O8 — a run without TFCE gives the t, voxel FWE and FDR of a run with it;
//!        a one-node store of subject means ≈ a naive permutation loop;
//!        `df` is `n` minus the rank of the design; one node ≈ CommonStats
//!        `Ols::test` with `Method::Permutation`
//!   O9 — without confounds, the nulls equal a saved run of neurostats's own
//!        output (`tests/fixtures/ols_no_confounds.json`)
use commonstats::accum::Mergeable;
use commonstats::linalg::qr;
use commonstats::resample::{draw_permutation, gen_sign_flips};
use commonstats::{Method, Ols, OlsH, Sidedness};
use neurostats::{
    Conn, Domain, Inference, NeuroError, PermOpts, PermProblem, PermWorkspace, Store, Tail,
    TfceParams, TfceWorkspace, Weighting, finalize, nuisance_basis, run_range, stat_batch, tfce,
    tfce_ols, tfce_tail_into, with_row_mean,
};
use serde::Deserialize;

/// Deterministic uniform numbers in `[-1, 1)` (64-bit LCG, top 53 bits).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn vec(&mut self, len: usize) -> Vec<f64> {
        (0..len).map(|_| self.next()).collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Least-squares fit of `y` on the columns of `x` (row-major `n × p`) from the
/// normal equations, solved by Gaussian elimination with partial pivoting.
/// Returns the coefficients, the inverse of `X'X` (row-major `p × p`) and the
/// residuals.
fn fit(x: &[f64], y: &[f64], n: usize, p: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Augmented system [X'X | X'y | I].
    let w = 2 * p + 1;
    let mut a = vec![0.0f64; p * w];
    for j in 0..p {
        for k in 0..p {
            a[j * w + k] = (0..n).map(|i| x[i * p + j] * x[i * p + k]).sum();
        }
        a[j * w + p] = (0..n).map(|i| x[i * p + j] * y[i]).sum();
        a[j * w + p + 1 + j] = 1.0;
    }
    for col in 0..p {
        let pivot = (col..p)
            .max_by(|&r, &s| a[r * w + col].abs().total_cmp(&a[s * w + col].abs()))
            .unwrap();
        for k in 0..w {
            a.swap(col * w + k, pivot * w + k);
        }
        let d = a[col * w + col];
        for k in 0..w {
            a[col * w + k] /= d;
        }
        for r in 0..p {
            if r != col {
                let f = a[r * w + col];
                for k in 0..w {
                    a[r * w + k] -= f * a[col * w + k];
                }
            }
        }
    }
    let beta: Vec<f64> = (0..p).map(|j| a[j * w + p]).collect();
    let inv: Vec<f64> = (0..p * p).map(|k| a[(k / p) * w + p + 1 + k % p]).collect();
    let resid: Vec<f64> = (0..n)
        .map(|i| y[i] - (0..p).map(|j| x[i * p + j] * beta[j]).sum::<f64>())
        .collect();
    (beta, inv, resid)
}

/// Row-major `n × (c + 1)` matrix `[confounds, 1]`.
fn with_ones(confounds: &[f64], n: usize) -> Vec<f64> {
    let c = confounds.len() / n;
    let mut out = Vec::with_capacity(n * (c + 1));
    for i in 0..n {
        out.extend_from_slice(&confounds[i * c..(i + 1) * c]);
        out.push(1.0);
    }
    out
}

/// Column `v` of a subject-major `n × n_nodes` matrix.
fn column(y: &[f64], n: usize, n_nodes: usize, v: usize) -> Vec<f64> {
    (0..n).map(|i| y[i * n_nodes + v]).collect()
}

/// O1 — the basis is orthonormal, starts with the constant vector, and spans
/// the confounds and the intercept: projecting any of those columns on it
/// gives the column back.
#[test]
fn basis_is_orthonormal_and_spans_the_columns() {
    let (n, c) = (12usize, 3usize);
    let mut rng = Lcg(0x5EED_0001);
    // A large offset makes the confounds far from centred: one Gram–Schmidt
    // pass loses orthogonality to ~1e-12 here, two keep it at ~1e-16.
    let confounds: Vec<f64> = rng.vec(n * c).iter().map(|x| 1e3 + x).collect();
    for intercept in [false, true] {
        let basis = nuisance_basis(&confounds, n, intercept).unwrap();
        let q = c + usize::from(intercept);
        assert_eq!(basis.len(), q * n);
        for a in 0..q {
            for b in 0..q {
                let g = dot(&basis[a * n..(a + 1) * n], &basis[b * n..(b + 1) * n]);
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((g - want).abs() < 1e-14, "Q'Q[{a},{b}] = {g}");
            }
        }
        if intercept {
            let s = 1.0 / (n as f64).sqrt();
            assert!(basis[..n].iter().all(|&x| (x - s).abs() < 1e-15));
        }
        let mut columns: Vec<Vec<f64>> = (0..c)
            .map(|j| (0..n).map(|i| confounds[i * c + j]).collect())
            .collect();
        if intercept {
            columns.push(vec![1.0; n]);
        }
        for col in &columns {
            let mut rest = col.clone();
            for u in basis.chunks_exact(n) {
                let k = dot(u, col);
                for (r, &ui) in rest.iter_mut().zip(u) {
                    *r -= k * ui;
                }
            }
            assert!(dot(&rest, &rest).sqrt() < 1e-12 * dot(col, col).sqrt());
        }
    }
}

/// O1 — the `1e-10` drop rule: a duplicate, a zero column, a constant column
/// next to the intercept and a combination of earlier columns are dropped; a
/// column that leaves the span by `1e-6` of its norm is kept.
#[test]
fn basis_drops_dependent_columns() {
    let n = 10usize;
    let mut rng = Lcg(0x5EED_0002);
    let a = rng.vec(n);
    let b = rng.vec(n);
    let noise = rng.vec(n);
    let rows = |cols: &[&[f64]]| -> Vec<f64> {
        (0..n)
            .flat_map(|i| cols.iter().map(move |col| col[i]))
            .collect()
    };
    let zero = vec![0.0; n];
    let seven = vec![7.0; n];
    let combo: Vec<f64> = (0..n).map(|i| 2.0 * a[i] - 3.0 * b[i] + 0.5).collect();
    let nearly: Vec<f64> = (0..n).map(|i| combo[i] + 1e-13 * noise[i]).collect();
    let apart: Vec<f64> = (0..n).map(|i| combo[i] + 1e-6 * noise[i]).collect();

    let q = |cols: &[&[f64]], intercept: bool| {
        nuisance_basis(&rows(cols), n, intercept).unwrap().len() / n
    };
    assert_eq!(q(&[&a, &b], true), 3);
    assert_eq!(q(&[&a, &a, &b], true), 3, "duplicate");
    assert_eq!(q(&[&a, &zero, &b], true), 3, "zero column");
    assert_eq!(
        q(&[&a, &seven, &b], true),
        3,
        "constant next to the intercept"
    );
    assert_eq!(q(&[&a, &seven, &b], false), 3, "constant with no intercept");
    assert_eq!(q(&[&a, &b, &combo], true), 3, "combination");
    assert_eq!(q(&[&a, &b, &nearly], true), 3, "combination within 1e-13");
    assert_eq!(q(&[&a, &b, &apart], true), 4, "1e-6 outside the span");
    assert_eq!(q(&[], true), 1);
    assert_eq!(q(&[], false), 0);

    // The duplicate is dropped, not the first copy: the basis equals the one
    // built without it, bit for bit.
    assert_eq!(
        nuisance_basis(&rows(&[&a, &a, &b]), n, true).unwrap(),
        nuisance_basis(&rows(&[&a, &b]), n, true).unwrap()
    );
}

#[test]
fn basis_rejects_bad_input() {
    assert_eq!(
        nuisance_basis(&[], 0, true),
        Err(NeuroError::TooFewSubjects)
    );
    assert_eq!(
        nuisance_basis(&[1.0, 2.0, 3.0, 4.0, 5.0], 3, true),
        Err(NeuroError::MismatchedLengths {
            expected: 6,
            got: 5
        })
    );
    for bad in [f64::NAN, f64::INFINITY, 1e200] {
        assert_eq!(
            nuisance_basis(&[1.0, bad, 3.0], 3, true),
            Err(NeuroError::NonFiniteStat),
            "{bad}"
        );
    }
}

/// O2 — every stored column is the residual of a least-squares fit of the
/// node on the raw nuisance columns, scaled to unit norm. With and without an
/// intercept, with and without confounds.
#[test]
fn store_columns_are_unit_norm_ols_residuals() {
    let (n, n_nodes) = (14usize, 9usize);
    let mut rng = Lcg(0x5EED_0003);
    let rows: Vec<usize> = (0..n).collect();
    // Brain data with a large mean, so centring matters.
    let y: Vec<f64> = rng.vec(n * n_nodes).iter().map(|x| 40.0 + x).collect();
    for c in [0usize, 3] {
        let confounds: Vec<f64> = rng.vec(n * c).iter().map(|x| 2.0 + x).collect();
        for intercept in [false, true] {
            let basis = nuisance_basis(&confounds, n, intercept).unwrap();
            let store = Store::from_f64(&y, n, n_nodes, &rows, &basis).unwrap();
            assert_eq!((store.n(), store.n_nodes()), (n, n_nodes));
            assert_eq!(store.q(), c + usize::from(intercept));
            let design = if intercept {
                with_ones(&confounds, n)
            } else {
                confounds.clone()
            };
            let p = store.q();
            for v in 0..n_nodes {
                let yv = column(&y, n, n_nodes, v);
                let resid = if p == 0 {
                    yv.clone()
                } else {
                    fit(&design, &yv, n, p).2
                };
                let norm = dot(&resid, &resid).sqrt();
                for (i, r) in resid.iter().enumerate() {
                    let got = store.as_slice()[v * n + i];
                    let want = r / norm;
                    assert!(
                        (got - want).abs() <= 1e-10,
                        "c {c} intercept {intercept} node {v} row {i}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

/// O2 — an f32 source with a row index gives the bits of an f64 source that
/// holds the selected rows already. More nodes than one tile, rows out of
/// order.
#[test]
fn store_from_f32_with_a_row_index_matches_the_gathered_f64_source() {
    let (n_src, n_nodes) = (9usize, 700usize);
    let mut rng = Lcg(0x5EED_0004);
    let src32: Vec<f32> = (0..n_src * n_nodes)
        .map(|_| (3.0 + rng.next()) as f32)
        .collect();
    let rows = [7usize, 0, 3, 8, 2, 5];
    let n = rows.len();
    let confounds = rng.vec(n * 2);
    let basis = nuisance_basis(&confounds, n, true).unwrap();
    let gathered: Vec<f64> = rows
        .iter()
        .flat_map(|&r| {
            src32[r * n_nodes..(r + 1) * n_nodes]
                .iter()
                .map(|&x| f64::from(x))
        })
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let want = Store::from_f64(&gathered, n, n_nodes, &all, &basis).unwrap();
    let got = Store::from_f32(&src32, n_src, n_nodes, &rows, &basis).unwrap();
    assert_eq!(got, want);
    assert_eq!(got.n(), n);
    // An f64 source with the same row index gives the same store too.
    let src64: Vec<f64> = src32.iter().map(|&x| f64::from(x)).collect();
    assert_eq!(
        Store::from_f64(&src64, n_src, n_nodes, &rows, &basis).unwrap(),
        want
    );
}

/// O2 — the degenerate-node rule: a node inside the span of the basis is
/// stored as zeros. With no basis nothing is removed, so a constant node stays
/// (it is caught later, by the residual-variance gate of the statistic).
#[test]
fn store_zeroes_nodes_in_the_span_of_the_basis() {
    let n = 8usize;
    let mut rng = Lcg(0x5EED_0005);
    let confound = rng.vec(n);
    let noise = rng.vec(n);
    // Nodes: constant, all zero, 2·confound + 3, ordinary.
    let n_nodes = 4;
    let mut y = vec![0.0f64; n * n_nodes];
    for i in 0..n {
        y[i * n_nodes] = 5.0;
        y[i * n_nodes + 2] = 2.0 * confound[i] + 3.0;
        y[i * n_nodes + 3] = noise[i];
    }
    let rows: Vec<usize> = (0..n).collect();
    let basis = nuisance_basis(&confound, n, true).unwrap();
    let store = Store::from_f64(&y, n, n_nodes, &rows, &basis).unwrap();
    let d = store.as_slice();
    for v in 0..3 {
        assert_eq!(&d[v * n..(v + 1) * n], &vec![0.0; n][..], "node {v}");
    }
    let last = &d[3 * n..];
    assert!((dot(last, last) - 1.0).abs() < 1e-14);

    let plain = Store::from_f64(&y, n, n_nodes, &rows, &[]).unwrap();
    let s = 1.0 / (n as f64).sqrt();
    assert!(plain.as_slice()[..n].iter().all(|&x| (x - s).abs() < 1e-15));
    assert_eq!(&plain.as_slice()[n..2 * n], &vec![0.0; n][..]);
}

#[test]
fn store_rejects_bad_input() {
    let y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let all = [0usize, 1, 2];
    assert_eq!(
        Store::from_f64(&y, 3, 3, &all, &[]),
        Err(NeuroError::MismatchedLengths {
            expected: 9,
            got: 6
        })
    );
    assert_eq!(
        Store::from_f64(&y, 3, 2, &[], &[]),
        Err(NeuroError::TooFewSubjects)
    );
    assert_eq!(
        Store::from_f64(&y, 3, 2, &[0, 3], &[]),
        Err(NeuroError::InvalidParams)
    );
    // A basis for 2 subjects with 3 selected rows.
    assert_eq!(
        Store::from_f64(&y, 3, 2, &all, &[0.6, 0.8]),
        Err(NeuroError::MismatchedLengths {
            expected: 3,
            got: 2
        })
    );
    for bad in [f64::NAN, f64::NEG_INFINITY, 1e200] {
        let mut z = y;
        z[3] = bad;
        assert_eq!(
            Store::from_f64(&z, 3, 2, &all, &[]),
            Err(NeuroError::NonFiniteStat),
            "{bad}"
        );
    }
    // A bad value in a row that is not selected is never read.
    let mut z = y;
    z[4] = f64::NAN;
    assert!(Store::from_f64(&z, 3, 2, &[0, 1], &[]).is_ok());
    assert_eq!(
        Store::from_f32(&[1.0f32, f32::NAN], 2, 1, &[0, 1], &[]),
        Err(NeuroError::NonFiniteStat)
    );
    // No nodes: an empty store.
    let empty = Store::from_f64(&[], 3, 0, &all, &[]).unwrap();
    assert_eq!(
        (empty.n(), empty.n_nodes(), empty.as_slice().len()),
        (3, 0, 0)
    );
}

const EXACT: TfceParams = TfceParams {
    e: 0.5,
    h: 2.0,
    start: 0.0,
    step: 1.0,
    weighting: Weighting::Exact,
};

/// One linear model for the tests: brain data with an effect of the tested
/// term on the first nodes, a tested regressor correlated with the confounds,
/// and confounds with a non-zero mean.
struct Model {
    n: usize,
    n_nodes: usize,
    y: Vec<f64>,
    tested: Option<Vec<f64>>,
    confounds: Vec<f64>,
}

impl Model {
    fn new(seed: u64, n: usize, n_nodes: usize, c: usize, with_tested: bool) -> Self {
        let mut rng = Lcg(seed);
        let confounds: Vec<f64> = rng.vec(n * c).iter().map(|x| 1.0 + x).collect();
        let tested: Option<Vec<f64>> = with_tested.then(|| {
            (0..n)
                .map(|i| rng.next() + 0.3 * confounds[i * c..(i + 1) * c].iter().sum::<f64>())
                .collect()
        });
        let slopes = rng.vec(c * n_nodes);
        let mut y = vec![0.0f64; n * n_nodes];
        for i in 0..n {
            for v in 0..n_nodes {
                let nuisance: f64 = (0..c)
                    .map(|j| confounds[i * c + j] * slopes[j * n_nodes + v])
                    .sum();
                let effect = if v < n_nodes / 3 {
                    tested.as_ref().map_or(0.9, |t| 0.8 * t[i])
                } else {
                    0.0
                };
                y[i * n_nodes + v] = 2.0 + nuisance + effect + rng.next();
            }
        }
        Self {
            n,
            n_nodes,
            y,
            tested,
            confounds,
        }
    }

    fn c(&self) -> usize {
        self.confounds.len() / self.n
    }

    fn store(&self) -> Store {
        let basis = nuisance_basis(&self.confounds, self.n, self.tested.is_some()).unwrap();
        let rows: Vec<usize> = (0..self.n).collect();
        Store::from_f64(&self.y, self.n, self.n_nodes, &rows, &basis).unwrap()
    }

    /// The raw design, row-major: `[tested, confounds, 1]`, or
    /// `[1, confounds]` when the intercept is tested. The tested term is
    /// column 0.
    fn design(&self) -> (Vec<f64>, usize) {
        let (n, c) = (self.n, self.c());
        let p = c + 1 + usize::from(self.tested.is_some());
        let mut x = Vec::with_capacity(n * p);
        for i in 0..n {
            match &self.tested {
                Some(t) => {
                    x.push(t[i]);
                    x.extend_from_slice(&self.confounds[i * c..(i + 1) * c]);
                    x.push(1.0);
                }
                None => {
                    x.push(1.0);
                    x.extend_from_slice(&self.confounds[i * c..(i + 1) * c]);
                }
            }
        }
        (x, p)
    }

    /// The nuisance columns alone, row-major: `[confounds, 1]`, or
    /// `[confounds]` when the intercept is tested.
    fn nuisance(&self) -> (Vec<f64>, usize) {
        if self.tested.is_some() {
            (with_ones(&self.confounds, self.n), self.c() + 1)
        } else {
            (self.confounds.clone(), self.c())
        }
    }

    /// The brain data with the nuisance fit removed, subject-major.
    fn residualised(&self) -> Vec<f64> {
        let (z, pz) = self.nuisance();
        if pz == 0 {
            return self.y.clone();
        }
        let mut out = vec![0.0f64; self.n * self.n_nodes];
        for v in 0..self.n_nodes {
            let resid = fit(&z, &column(&self.y, self.n, self.n_nodes, v), self.n, pz).2;
            for (i, r) in resid.iter().enumerate() {
                out[i * self.n_nodes + v] = *r;
            }
        }
        out
    }

    /// The least-squares residual of the tested regressor on the nuisance
    /// columns `[confounds, 1]`.
    fn tested_residual(&self) -> Vec<f64> {
        let (z, pz) = self.nuisance();
        fit(&z, self.tested.as_ref().unwrap(), self.n, pz).2
    }

    /// The design of draw `draw`, as the engine draws it. With a tested
    /// regressor: row `i` is `[z[i], confounds[i, ..], 1]`, `z` the residual
    /// on `[confounds, 1]` of the tested residual `e` shuffled by
    /// `draw_permutation` (`e[perm[i]]`). With the intercept tested: the
    /// rows sign-flipped by `commonstats::resample::gen_sign_flips`.
    fn design_of_draw(&self, draw: u64, seed: u64) -> Vec<f64> {
        let (x, p) = self.design();
        let n = self.n;
        let mut out = vec![0.0f64; n * p];
        if self.tested.is_some() {
            let (nuisance, pz) = self.nuisance();
            let e = self.tested_residual();
            let mut perm = vec![0u32; n];
            draw_permutation(n, draw, seed, &mut perm).unwrap();
            let pe: Vec<f64> = perm.iter().map(|&r| e[r as usize]).collect();
            let z = fit(&nuisance, &pe, n, pz).2;
            for i in 0..n {
                out[i * p] = z[i];
                out[i * p + 1..(i + 1) * p].copy_from_slice(&x[i * p + 1..(i + 1) * p]);
            }
        } else {
            let mut signs = vec![1.0f64; n];
            if draw > 0 {
                gen_sign_flips(n, draw, seed, &mut signs).unwrap();
            }
            for i in 0..n {
                for j in 0..p {
                    out[i * p + j] = signs[i] * x[i * p + j];
                }
            }
        }
        out
    }
}

/// The t of column 0 in a least-squares fit of every column of `y`
/// (subject-major `n × n_nodes`) on `x` (row-major `n × p`):
/// `beta / sqrt(rss / (n − p) · (X'X)⁻¹[0, 0])`.
fn direct_t(x: &[f64], p: usize, y: &[f64], n: usize, n_nodes: usize) -> Vec<f64> {
    (0..n_nodes)
        .map(|v| {
            let (beta, inv, resid) = fit(x, &column(y, n, n_nodes, v), n, p);
            let sigma2 = dot(&resid, &resid) / (n - p) as f64;
            beta[0] / (sigma2 * inv[0]).sqrt()
        })
        .collect()
}

fn assert_close(label: &str, got: &[f64], want: &[f64], rel: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (v, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rel * w.abs().max(1.0),
            "{label}[{v}]: got {g}, want {w}"
        );
    }
}

/// The four designs: a tested regressor or the intercept, with and without
/// confounds.
fn models() -> Vec<(&'static str, Model)> {
    vec![
        ("regressor + confounds", Model::new(0x0A11, 16, 12, 2, true)),
        ("regressor", Model::new(0x0A12, 16, 12, 0, true)),
        (
            "intercept + confounds",
            Model::new(0x0A13, 16, 12, 2, false),
        ),
        ("intercept", Model::new(0x0A14, 16, 12, 0, false)),
    ]
}

/// O3 — the statistic of every draw equals the t of a direct fit by the
/// normal equations with that draw's design. With a tested regressor the
/// design is `[z_b, confounds, 1]` and the brain is the data as observed;
/// with the intercept tested the rows are sign-flipped and fitted to the
/// nuisance-residualised data. Draw 0 also equals the plain OLS t of the raw
/// data. With confounds the shuffled residual leaves the complement of the
/// nuisance span (tested regressor), or the nuisance part of the brain's
/// residual variance changes (sign flips), from draw to draw; a loop that
/// skipped the second projection or kept the observed denominator would fail
/// here, and the test checks that the data make that difference visible.
#[test]
fn o3_draw_statistics_match_per_draw_fits() {
    let seed = 77u64;
    let b = 24u64;
    for (label, m) in models() {
        let dom = Domain::from_volume([m.n_nodes, 1, 1], Conn::Face);
        let store = m.store();
        let mut opts = PermOpts::new(Some(EXACT), Tail::TwoSided, seed, b);
        opts.batch = 5;
        let problem = PermProblem::ols(&dom, &store, m.tested.as_deref(), &opts).unwrap();
        let mut ws = PermWorkspace::new(&problem);
        let (x, p) = m.design();
        let (n, v) = (m.n, m.n_nodes);
        let residualised = m.residualised();

        assert_close(
            &format!("{label} stat_obs vs raw fit"),
            problem.stat_obs(),
            &direct_t(&x, p, &m.y, n, v),
            1e-9,
        );
        let mut moved = 0.0f64;
        for first in (0..b).step_by(5) {
            let last = b.min(first + 5);
            let maps = stat_batch(&problem, first..last, &mut ws).to_vec();
            for draw in first..last {
                let xb = m.design_of_draw(draw, seed);
                let brain = if m.tested.is_some() {
                    &m.y
                } else {
                    &residualised
                };
                assert_close(
                    &format!("{label} draw {draw}"),
                    &maps[(draw - first) as usize * v..][..v],
                    &direct_t(&xb, p, brain, n, v),
                    1e-9,
                );
                if m.tested.is_some() {
                    // Share of the shuffled residual inside the nuisance span.
                    let e = m.tested_residual();
                    let z: Vec<f64> = xb.iter().step_by(p).copied().collect();
                    let inside = 1.0 - dot(&z, &z) / dot(&e, &e);
                    if draw == 0 {
                        assert!(inside.abs() < 1e-12, "{label}: observed {inside}");
                    } else {
                        moved = moved.max(inside);
                    }
                } else if p > 1 {
                    // Squared length of the node's store column inside the
                    // span of the draw's nuisance columns (columns 1.. of the
                    // design).
                    let nuisance: Vec<f64> = (0..n)
                        .flat_map(|i| xb[i * p + 1..(i + 1) * p].to_vec())
                        .collect();
                    let d = &store.as_slice()[..n];
                    let (_, _, resid) = fit(&nuisance, d, n, p - 1);
                    let inside = 1.0 - dot(&resid, &resid);
                    if draw == 0 {
                        assert!(inside.abs() < 1e-12, "{label}: observed {inside}");
                    } else {
                        moved = moved.max(inside);
                    }
                }
            }
        }
        if m.c() > 0 {
            assert!(moved > 0.05, "{label}: nuisance share moved {moved}");
        }
    }
}

/// `tfce_ols` on `m` against a loop written the slow way. `designs[b]` is the
/// design of draw `b` (row-major, the tested term in column 0), and the run
/// has `designs.len()` draws for the budget `n_perm`. For every draw: one
/// direct fit per node on the nuisance-residualised data, TFCE of the map and
/// of its negation, the null values of t and of TFCE and the per-node counts.
/// Maps within `rel 1e-8`, nulls compared in draw order; with them equal, the
/// p-maps are equal.
fn assert_matches_naive_loop(
    label: &str,
    dom: &Domain,
    m: &Model,
    designs: &[Vec<f64>],
    seed: u64,
    n_perm: u64,
) {
    let v = dom.n_nodes();
    let b = designs.len();
    let (x, p) = m.design();
    let residualised = m.residualised();
    // Per draw: t, TFCE(t) and TFCE(−t).
    let draws: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = designs
        .iter()
        .map(|design| {
            let t = direct_t(design, p, &residualised, m.n, v);
            let neg: Vec<f64> = t.iter().map(|s| -s).collect();
            let up = tfce(dom, &t, &EXACT).unwrap();
            let down = tfce(dom, &neg, &EXACT).unwrap();
            (t, up, down)
        })
        .collect();
    for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
        // (signed TFCE map, tested quantity) of a draw under `tail`.
        let quantity = |up: &[f64], down: &[f64]| -> (Vec<f64>, Vec<f64>) {
            match tail {
                Tail::Positive => (up.to_vec(), up.to_vec()),
                Tail::Negative => (down.to_vec(), down.to_vec()),
                Tail::TwoSided => {
                    let signed: Vec<f64> = up.iter().zip(down).map(|(a, b)| a - b).collect();
                    let abs = signed.iter().map(|s| s.abs()).collect();
                    (signed, abs)
                }
            }
        };
        // Tested quantity of a t value under `tail`.
        let t_quantity = |t: f64| match tail {
            Tail::Positive => t,
            Tail::Negative => -t,
            Tail::TwoSided => t.abs(),
        };
        let (tfce_obs, tested_obs) = quantity(&draws[0].1, &draws[0].2);
        let t_tested_obs: Vec<f64> = draws[0].0.iter().map(|&t| t_quantity(t)).collect();
        let mut maxima = Vec::new();
        let mut max_t = Vec::new();
        let mut exceed = vec![0u32; v];
        for (t, up, down) in &draws {
            let (_, q) = quantity(up, down);
            maxima.push(q.iter().fold(0.0f64, |a, &s| a.max(s)));
            max_t.push(
                t.iter()
                    .fold(f64::NEG_INFINITY, |a, &s| a.max(t_quantity(s))),
            );
            for (cnt, (qb, qo)) in exceed.iter_mut().zip(q.iter().zip(&tested_obs)) {
                if qb >= qo {
                    *cnt += 1;
                }
            }
        }
        let count_p = |null: &[f64], obs: &[f64]| -> Vec<f64> {
            obs.iter()
                .map(|t| null.iter().filter(|m| *m >= t).count() as f64 / b as f64)
                .collect()
        };
        let p_fwe = count_p(&maxima, &tested_obs);
        let p_fwe_t = count_p(&max_t, &t_tested_obs);
        let p_unc: Vec<f64> = exceed.iter().map(|&k| f64::from(k) / b as f64).collect();

        let opts = PermOpts::new(Some(EXACT), tail, seed, n_perm);
        let r = tfce_ols(dom, &m.y, m.n, m.tested.as_deref(), &m.confounds, &opts).unwrap();
        let name = format!("{label} {tail:?}");
        assert_eq!(r.null.max_t.len(), b, "{name}: number of draws");
        assert_close(
            &format!("{name} stat_obs"),
            &r.stat_obs,
            &direct_t(&x, p, &m.y, m.n, v),
            1e-9,
        );
        assert_close(
            &format!("{name} tfce_obs"),
            &r.null.tfce_obs,
            &tfce_obs,
            1e-8,
        );
        assert_close(&format!("{name} max_tfce"), &r.null.max_tfce, &maxima, 1e-8);
        assert_close(&format!("{name} max_t"), &r.null.max_t, &max_t, 1e-9);
        assert_eq!(r.p_fwe, p_fwe, "{name} p_fwe");
        assert_eq!(r.p_fwe_t, p_fwe_t, "{name} p_fwe_t");
        assert_eq!(r.p_unc, p_unc, "{name} p_unc");
        assert_eq!(r.null.exceed, exceed, "{name} exceed");
        assert_eq!(
            (r.null.seed, r.null.n, r.null.n_nodes, r.null.tail),
            (seed, m.n, v, tail)
        );
        assert_eq!(r.null.q, m.c() + usize::from(m.tested.is_some()));
        assert!(
            r.p_fwe
                .iter()
                .chain(&r.p_unc)
                .chain(&r.p_fwe_t)
                .all(|&p| p >= 1.0 / b as f64)
        );
    }
}

/// O4 — Monte Carlo draws: a tested regressor with confounds (row shuffles)
/// and the intercept with confounds (sign flips), 60 draws each.
/// O3 with the row mean as a nuisance term (`PermOpts::mean_last`): the
/// statistic of every draw equals the t of a direct fit of the raw data on
/// `[z_b, confounds, row mean, 1]`, where `z_b` is the residual on
/// `[confounds, row mean, 1]` of the tested residual on `[confounds, 1]`
/// alone, shuffled. Draw 0 is then the plain fit with the row mean as a
/// design column. A loop that shuffled the residual on
/// `[confounds, row mean, 1]` instead (the row mean passed as a confound)
/// fails here: the tested column follows the row mean in these models.
#[test]
fn mean_last_draws_match_per_draw_fits() {
    let (seed, b) = (77u64, 24u64);
    for (label, m) in models().into_iter().filter(|(_, m)| m.tested.is_some()) {
        let (n, v, c) = (m.n, m.n_nodes, m.c());
        let row = |i: usize| &m.y[i * v..(i + 1) * v];
        let row_mean: Vec<f64> = (0..n)
            .map(|i| row(i).iter().sum::<f64>() / v as f64)
            .collect();
        let scale = (0..v)
            .map(|j| (0..n).map(|i| row(i)[j] * row(i)[j]).sum::<f64>().sqrt())
            .fold(0.0, f64::max);
        let basis = with_row_mean(
            &nuisance_basis(&m.confounds, n, true).unwrap(),
            &row_mean,
            scale,
        )
        .unwrap();
        let rows: Vec<usize> = (0..n).collect();
        let store = Store::from_f64(&m.y, n, v, &rows, &basis).unwrap();
        let dom = Domain::from_volume([v, 1, 1], Conn::Face);
        let mut opts = PermOpts::new(None, Tail::TwoSided, seed, b);
        opts.batch = b as usize;
        opts.mean_last = true;
        let problem = PermProblem::ols(&dom, &store, m.tested.as_deref(), &opts).unwrap();
        assert_eq!(store.q(), c + 2, "{label}: the basis holds the row mean");
        let mut ws = PermWorkspace::new(&problem);
        let maps = stat_batch(&problem, 0..b, &mut ws).to_vec();

        // Nuisance columns with the row mean, row-major `[confounds, mean, 1]`.
        let pn = c + 2;
        let nuisance: Vec<f64> = (0..n)
            .flat_map(|i| {
                let mut r = m.confounds[i * c..(i + 1) * c].to_vec();
                r.extend([row_mean[i], 1.0]);
                r
            })
            .collect();
        let e = m.tested_residual();
        let mut perm = vec![0u32; n];
        for draw in 0..b {
            draw_permutation(n, draw, seed, &mut perm).unwrap();
            let pe: Vec<f64> = perm.iter().map(|&r| e[r as usize]).collect();
            let z = fit(&nuisance, &pe, n, pn).2;
            let xb: Vec<f64> = (0..n)
                .flat_map(|i| {
                    let mut r = vec![z[i]];
                    r.extend_from_slice(&nuisance[i * pn..(i + 1) * pn]);
                    r
                })
                .collect();
            assert_close(
                &format!("{label} mean_last draw {draw}"),
                &maps[draw as usize * v..][..v],
                &direct_t(&xb, pn + 1, &m.y, n, v),
                1e-9,
            );
        }
    }
}

#[test]
fn o4_inference_matches_a_naive_loop() {
    let dom = Domain::from_volume([3, 2, 2], Conn::Face);
    let (seed, b) = (2026u64, 60u64);
    for (label, with_tested) in [
        ("regressor + confounds", true),
        ("intercept + confounds", false),
    ] {
        let m = Model::new(
            0x0B02 + u64::from(with_tested),
            13,
            dom.n_nodes(),
            2,
            with_tested,
        );
        let designs: Vec<Vec<f64>> = (0..b).map(|draw| m.design_of_draw(draw, seed)).collect();
        assert_matches_naive_loop(label, &dom, &m, &designs, seed, b);
    }
}

/// O4 — exhaustive enumeration on a tiny `n`: the intercept with one confound,
/// `n = 5`, so a budget of 100 runs all `2^5 = 32` sign patterns. The naive
/// loop builds pattern `k` from the bits of `k` (bit `i` set flips subject
/// `i`), which needs no random draw at all.
#[test]
fn o4_exhaustive_sign_enumeration_matches_a_naive_loop() {
    let dom = Domain::from_volume([3, 2, 1], Conn::Face);
    let m = Model::new(0x0B10, 5, dom.n_nodes(), 1, false);
    let (x, p) = m.design();
    let designs: Vec<Vec<f64>> = (0..32u32)
        .map(|k| {
            let mut design = x.clone();
            for (i, row) in design.chunks_exact_mut(p).enumerate() {
                if (k >> i) & 1 == 1 {
                    row.iter_mut().for_each(|value| *value = -*value);
                }
            }
            design
        })
        .collect();
    // Draw k of the enumerated run is pattern k (bit i of k flips subject i;
    // draw 0 is the identity), map by map through the public `stat_batch`.
    let v = dom.n_nodes();
    let store = m.store();
    let problem = PermProblem::ols(
        &dom,
        &store,
        None,
        &PermOpts::new(Some(EXACT), Tail::Positive, 9, 100),
    )
    .unwrap();
    assert_eq!(problem.draws(), 0..32);
    let mut ws = PermWorkspace::new(&problem);
    let residualised = m.residualised();
    let k = problem.batch() as u64;
    for first in (0..32u64).step_by(k as usize) {
        let last = 32.min(first + k);
        let maps = stat_batch(&problem, first..last, &mut ws).to_vec();
        for draw in first..last {
            assert_close(
                &format!("exhaustive draw {draw}"),
                &maps[(draw - first) as usize * v..][..v],
                &direct_t(&designs[draw as usize], p, &residualised, m.n, v),
                1e-9,
            );
        }
    }
    assert_matches_naive_loop("exhaustive", &dom, &m, &designs, 9, 100);
}

/// O5 — a design the model cannot be fitted with is refused.
#[test]
fn o5_degenerate_designs_are_refused() {
    let m = Model::new(0x0C01, 10, 6, 2, true);
    let dom = Domain::from_volume([m.n_nodes, 1, 1], Conn::Face);
    let opts = PermOpts::new(Some(EXACT), Tail::TwoSided, 1, 20);
    let (n, c) = (m.n, m.c());
    let run = |tested: Option<&[f64]>, confounds: &[f64]| {
        tfce_ols(&dom, &m.y, n, tested, confounds, &opts).map(|r| r.null.q)
    };
    assert_eq!(run(m.tested.as_deref(), &m.confounds), Ok(3));

    // Tested regressor in the span of the confounds and the intercept.
    let in_span: Vec<f64> = (0..n)
        .map(|i| 2.0 * m.confounds[i * c] - m.confounds[i * c + 1] + 4.0)
        .collect();
    assert_eq!(
        run(Some(&in_span), &m.confounds),
        Err(NeuroError::DegenerateDesign)
    );
    // A constant tested regressor is the intercept.
    assert_eq!(
        run(Some(&vec![3.0; n]), &[]),
        Err(NeuroError::DegenerateDesign)
    );
    assert_eq!(
        run(Some(&vec![0.0; n]), &[]),
        Err(NeuroError::DegenerateDesign)
    );
    // The intercept is tested and a confound is constant.
    let with_constant: Vec<f64> = (0..n).flat_map(|i| [m.confounds[i * c], 2.0]).collect();
    assert_eq!(run(None, &with_constant), Err(NeuroError::DegenerateDesign));
    // The same confounds are fine when a regressor is tested: the constant
    // column is dropped next to the intercept.
    assert_eq!(run(m.tested.as_deref(), &with_constant), Ok(2));

    // A duplicated confound column changes nothing, bit for bit.
    let doubled: Vec<f64> = (0..n)
        .flat_map(|i| {
            [
                m.confounds[i * c],
                m.confounds[i * c],
                m.confounds[i * c + 1],
            ]
        })
        .collect();
    assert_eq!(
        tfce_ols(&dom, &m.y, n, m.tested.as_deref(), &doubled, &opts),
        tfce_ols(&dom, &m.y, n, m.tested.as_deref(), &m.confounds, &opts)
    );

    // n too small: n − q − 1 must be at least 1.
    let small_dom = Domain::from_volume([2, 1, 1], Conn::Face);
    let small = |n: usize, tested: Option<&[f64]>, confounds: &[f64]| {
        let y: Vec<f64> = (0..2 * n).map(|k| (k * k % 7) as f64).collect();
        tfce_ols(&small_dom, &y, n, tested, confounds, &opts).map(|r| r.null.q)
    };
    assert_eq!(small(1, None, &[]), Err(NeuroError::TooFewSubjects));
    assert_eq!(small(2, None, &[]), Ok(0));
    assert_eq!(
        small(2, Some(&[1.0, 2.0]), &[]),
        Err(NeuroError::TooFewSubjects)
    );
    assert_eq!(small(3, Some(&[1.0, 2.0, 4.0]), &[]), Ok(1));
    assert_eq!(
        small(3, Some(&[1.0, 2.0, 4.0]), &[0.0, 1.0, 0.0]),
        Err(NeuroError::TooFewSubjects)
    );
    assert_eq!(small(0, None, &[]), Err(NeuroError::TooFewSubjects));
}

/// O5 — wrong lengths and non-finite values are errors, never a panic in the
/// draw loop.
#[test]
fn o5_bad_inputs_are_errors() {
    let m = Model::new(0x0C02, 8, 4, 1, true);
    let dom = Domain::from_volume([m.n_nodes, 1, 1], Conn::Face);
    let opts = PermOpts::new(Some(EXACT), Tail::Positive, 1, 20);
    let tested = m.tested.clone().unwrap();
    let n = m.n;
    let run = |y: &[f64], tested: Option<&[f64]>, confounds: &[f64], opts: &PermOpts| {
        tfce_ols(&dom, y, n, tested, confounds, opts).map(|_| ())
    };
    assert_eq!(run(&m.y, Some(&tested), &m.confounds, &opts), Ok(()));
    assert_eq!(
        run(&m.y[1..], Some(&tested), &m.confounds, &opts),
        Err(NeuroError::MismatchedLengths {
            expected: n * m.n_nodes,
            got: n * m.n_nodes - 1
        })
    );
    assert_eq!(
        run(&m.y, Some(&tested[1..]), &m.confounds, &opts),
        Err(NeuroError::MismatchedLengths {
            expected: n,
            got: n - 1
        })
    );
    assert_eq!(
        run(&m.y, Some(&tested), &m.confounds[1..], &opts),
        Err(NeuroError::MismatchedLengths {
            expected: n,
            got: n - 1
        })
    );
    for bad in [f64::NAN, f64::INFINITY] {
        let mut y = m.y.clone();
        y[5] = bad;
        assert_eq!(
            run(&y, Some(&tested), &m.confounds, &opts),
            Err(NeuroError::NonFiniteStat)
        );
        let mut t = tested.clone();
        t[2] = bad;
        assert_eq!(
            run(&m.y, Some(&t), &m.confounds, &opts),
            Err(NeuroError::NonFiniteStat)
        );
        let mut z = m.confounds.clone();
        z[3] = bad;
        assert_eq!(
            run(&m.y, Some(&tested), &z, &opts),
            Err(NeuroError::NonFiniteStat)
        );
    }
    // A draw budget of 0 or above u32::MAX, a batch of 0 (which would never
    // advance the draw loop).
    for bad in [
        PermOpts { n_perm: 0, ..opts },
        PermOpts { batch: 0, ..opts },
        PermOpts {
            n_perm: u64::from(u32::MAX) + 1,
            ..opts
        },
    ] {
        assert_eq!(
            run(&m.y, Some(&tested), &m.confounds, &bad),
            Err(NeuroError::InvalidParams)
        );
    }
    let bad_params = TfceParams { h: -2.0, ..EXACT };
    assert_eq!(
        run(
            &m.y,
            Some(&tested),
            &m.confounds,
            &PermOpts::new(Some(bad_params), Tail::Positive, 1, 20)
        ),
        Err(NeuroError::InvalidParams)
    );
    // A store for another domain.
    let other = Domain::from_volume([m.n_nodes + 1, 1, 1], Conn::Face);
    assert_eq!(
        PermProblem::ols(&other, &m.store(), Some(&tested), &opts).map(|_| ()),
        Err(NeuroError::MismatchedLengths {
            expected: m.n_nodes + 1,
            got: m.n_nodes
        })
    );
}

/// O5 — maps with nothing to find: a constant node gets statistic 0 and
/// p = 1 with a tested regressor (the store zeroes it) and `+∞` when the
/// intercept is tested (a perfect fit); an all-zero node gets 0 and p = 1;
/// a run of one draw is the identity alone; a domain with no nodes gives
/// empty maps and a null of zeros.
#[test]
fn o5_empty_and_constant_data_give_defined_results() {
    let (n, v) = (9usize, 5usize);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let mut rng = Lcg(0x0C03);
    let tested = rng.vec(n);
    // Node 2 is constant, node 4 all zero, the others noise.
    let mut y = rng.vec(n * v);
    for i in 0..n {
        y[i * v + 2] = 7.5;
        y[i * v + 4] = 0.0;
    }
    for tested in [None, Some(&tested[..])] {
        for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
            let r = tfce_ols(
                &dom,
                &y,
                n,
                tested,
                &[],
                &PermOpts::new(Some(EXACT), tail, 3, 50),
            )
            .unwrap();
            let zero_nodes: &[usize] = if tested.is_some() { &[2, 4] } else { &[4] };
            for &node in zero_nodes {
                assert_eq!(r.stat_obs[node], 0.0, "{tail:?} node {node}");
                assert_eq!(r.null.tfce_obs[node], 0.0);
                assert_eq!((r.p_fwe[node], r.p_unc[node]), (1.0, 1.0));
            }
            if tested.is_none() {
                assert_eq!(r.stat_obs[2], f64::INFINITY, "{tail:?}");
            }
            assert!(r.stat_obs.iter().all(|s| !s.is_nan()));
        }
    }
    // Every node constant. With a tested regressor the intercept is a nuisance
    // term and the store holds zeros: every draw is a map of zeros and p is 1.
    // When the intercept is tested a constant is a perfect fit, and a
    // sign-flipped constant is `±∞` only in the identity and a draw that
    // flips every subject the same way.
    let flat = vec![1.25f64; n * v];
    let opts = PermOpts::new(Some(EXACT), Tail::TwoSided, 3, 50);
    let r = tfce_ols(&dom, &flat, n, Some(&tested), &[], &opts).unwrap();
    assert_eq!(r.stat_obs, vec![0.0; v]);
    assert_eq!(r.null.max_tfce, vec![0.0; 50]);
    assert_eq!(r.null.max_t, vec![0.0; 50]);
    assert_eq!(r.p_fwe, vec![1.0; v]);
    let r = tfce_ols(&dom, &flat, n, None, &[], &opts).unwrap();
    assert_eq!(r.stat_obs, vec![f64::INFINITY; v]);
    assert_eq!(r.null.max_tfce[0], f64::INFINITY);
    let at_inf = r.null.max_t.iter().filter(|&&m| m == f64::INFINITY).count() as f64 / 50.0;
    assert_eq!(r.p_fwe, vec![at_inf; v]);
    assert_eq!(r.p_unc, vec![at_inf; v]);

    // One draw, and a batch larger than the run.
    let mut opts = PermOpts::new(Some(EXACT), Tail::Positive, 3, 1);
    opts.batch = 64;
    let one = tfce_ols(&dom, &y, n, Some(&tested), &[], &opts).unwrap();
    assert_eq!(one.null.max_t.len(), 1);
    assert_eq!(one.p_fwe, vec![1.0; v]);
    assert_eq!(one.p_unc, vec![1.0; v]);

    // No nodes.
    let none = Domain::from_mask(&[false; 4], [4, 1, 1], Conn::Face).unwrap();
    let r = tfce_ols(
        &none,
        &[],
        n,
        Some(&tested),
        &[],
        &PermOpts::new(Some(EXACT), Tail::TwoSided, 3, 12),
    )
    .unwrap();
    assert!(r.stat_obs.is_empty() && r.p_fwe.is_empty() && r.p_unc.is_empty());
    assert_eq!(r.null.max_tfce, vec![0.0; 12]);
    assert_eq!(r.null.max_t, vec![0.0; 12]);
}

/// O7 — the behaviour shuffle written out. For every draw: `e` the
/// least-squares residual of the tested regressor on `[confounds, 1]`,
/// `pe[i] = e[perm[i]]` with `perm` the engine's permutation, then the raw
/// brain fitted on `[pe, confounds, 1]` and the t of column 0 read off.
/// Keeping the nuisance columns in the fit is the projection of `pe` off
/// them (Frisch–Waugh–Lovell), so this route does not share
/// `design_of_draw`.
#[test]
fn o7_behaviour_shuffle_matches_a_loop_written_out() {
    let (seed, b) = (404u64, 16u64);
    for (label, m) in models().into_iter().filter(|(_, m)| m.tested.is_some()) {
        let dom = Domain::from_volume([m.n_nodes, 1, 1], Conn::Face);
        let store = m.store();
        let opts = PermOpts::new(Some(EXACT), Tail::TwoSided, seed, b);
        let problem = PermProblem::ols(&dom, &store, m.tested.as_deref(), &opts).unwrap();
        let mut ws = PermWorkspace::new(&problem);
        let (n, v, c) = (m.n, m.n_nodes, m.c());
        let (nuisance, pz) = m.nuisance();
        let e = fit(&nuisance, m.tested.as_ref().unwrap(), n, pz).2;
        let mut perm = vec![0u32; n];
        for first in (0..b).step_by(problem.batch()) {
            let last = b.min(first + problem.batch() as u64);
            let maps = stat_batch(&problem, first..last, &mut ws).to_vec();
            for draw in first..last {
                draw_permutation(n, draw, seed, &mut perm).unwrap();
                let x: Vec<f64> = (0..n)
                    .flat_map(|i| {
                        let mut row = vec![e[perm[i] as usize]];
                        row.extend_from_slice(&m.confounds[i * c..(i + 1) * c]);
                        row.push(1.0);
                        row
                    })
                    .collect();
                assert_close(
                    &format!("{label} draw {draw}"),
                    &maps[(draw - first) as usize * v..][..v],
                    &direct_t(&x, c + 2, &m.y, n, v),
                    1e-9,
                );
            }
        }
    }
}

/// O8 — TFCE off: the same problem with `params = None` and `Some` gives the
/// same observed t, max-t null, voxel FWE, FDR and `df`, bit for bit, and no
/// TFCE output at all. Row shuffles with confounds and sign flips, three
/// tails.
#[test]
fn tfce_off_gives_the_same_t_fwe_and_fdr() {
    let dom = Domain::from_volume([3, 2, 2], Conn::Face);
    for with_tested in [true, false] {
        let m = Model::new(
            0x0D01 + u64::from(with_tested),
            13,
            dom.n_nodes(),
            2,
            with_tested,
        );
        for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
            let run = |params: Option<TfceParams>| {
                let opts = PermOpts::new(params, tail, 808, 40);
                tfce_ols(&dom, &m.y, m.n, m.tested.as_deref(), &m.confounds, &opts).unwrap()
            };
            let (on, off) = (run(Some(EXACT)), run(None));
            let name = format!("tested {with_tested} {tail:?}");
            assert_eq!(off.stat_obs, on.stat_obs, "{name} stat_obs");
            assert_eq!(off.null.max_t, on.null.max_t, "{name} max_t");
            assert_eq!(off.p_fwe_t, on.p_fwe_t, "{name} p_fwe_t");
            assert_eq!(off.q_fdr, on.q_fdr, "{name} q_fdr");
            assert_eq!(off.df, on.df, "{name} df");
            assert_eq!(off.null.params, None);
            assert!(
                off.p_fwe.is_empty()
                    && off.p_unc.is_empty()
                    && off.null.max_tfce.is_empty()
                    && off.null.exceed.is_empty()
                    && off.null.tfce_obs.is_empty(),
                "{name}: TFCE output without TFCE"
            );
            assert_eq!(on.null.max_tfce.len(), 40, "{name}");
        }
    }
}

/// O8 — `df = n − rank(design)`: with a tested regressor the design is
/// `[1, Z, x]`, with the intercept tested `[1, Z]`. The rank is counted as the
/// columns `nuisance_basis` keeps plus the tested term, which is how the
/// engine's `q` is defined, and pinned by hand. `Z` holds a collinear column
/// (`a + 2b`) and, for the tested regressor, a constant one; a constant
/// confound with the intercept tested is refused as degenerate.
#[test]
fn df_is_n_minus_rank() {
    let (n, v) = (10usize, 4usize);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let mut rng = Lcg(0x0D10);
    let a = rng.vec(n);
    let b = rng.vec(n);
    let x = rng.vec(n);
    let y = rng.vec(n * v);
    let rows = |cols: &[&[f64]]| -> Vec<f64> {
        (0..n)
            .flat_map(|i| cols.iter().map(move |col| col[i]))
            .collect()
    };
    let five = vec![5.0; n];
    let combo: Vec<f64> = (0..n).map(|i| a[i] + 2.0 * b[i]).collect();
    let opts = PermOpts::new(None, Tail::TwoSided, 1, 20);

    // [1, a, b, 5, a + 2b, x]: rank 1 + 2 + 1 = 4.
    let z = rows(&[&a, &b, &five, &combo]);
    let kept = nuisance_basis(&z, n, true).unwrap().len() / n;
    let r = tfce_ols(&dom, &y, n, Some(&x), &z, &opts).unwrap();
    assert_eq!(r.df, n - (kept + 1));
    assert_eq!(r.df, 6);

    // [1, a, b, a + 2b]: rank 1 + 2 = 3.
    let z = rows(&[&a, &b, &combo]);
    let kept = nuisance_basis(&z, n, false).unwrap().len() / n;
    let r = tfce_ols(&dom, &y, n, None, &z, &opts).unwrap();
    assert_eq!(r.df, n - (kept + 1));
    assert_eq!(r.df, 7);

    let z = rows(&[&a, &five]);
    assert_eq!(
        tfce_ols(&dom, &y, n, None, &z, &opts).map(|r| r.df),
        Err(NeuroError::DegenerateDesign)
    );
}

/// O8 — one node whose data are each subject's mean over the nodes, no TFCE:
/// the per-draw max-t null is the tested t quantity of that node in each
/// draw, and `p_fwe_t[0]` is the count of draws at or above the observed
/// one. The naive side refits the nuisance-residualised mean on
/// `[z_b, confounds, 1]` for every draw, `z_b` the residual on
/// `[confounds, 1]` of the tested residual shuffled by `draw_permutation`
/// (`design_of_draw`; without confounds that is shuffling the centred `y`).
#[test]
fn o8_one_node_store_matches_a_naive_permutation_loop() {
    let (seed, b) = (2809u64, 50u64);
    let dom = Domain::from_csr(vec![0, 0], vec![]).unwrap();
    for c in [0usize, 2] {
        let brain = Model::new(0x0D20 + c as u64, 15, 9, c, true);
        let mean: Vec<f64> = brain
            .y
            .chunks_exact(brain.n_nodes)
            .map(|row| row.iter().sum::<f64>() / brain.n_nodes as f64)
            .collect();
        let m = Model {
            n: brain.n,
            n_nodes: 1,
            y: mean,
            tested: brain.tested,
            confounds: brain.confounds,
        };
        let (_, p) = m.design();
        let residualised = m.residualised();
        let naive: Vec<f64> = (0..b)
            .map(|draw| direct_t(&m.design_of_draw(draw, seed), p, &residualised, m.n, 1)[0])
            .collect();
        for tail in [Tail::Positive, Tail::Negative, Tail::TwoSided] {
            let quantity = |t: f64| match tail {
                Tail::Positive => t,
                Tail::Negative => -t,
                Tail::TwoSided => t.abs(),
            };
            let want: Vec<f64> = naive.iter().map(|&t| quantity(t)).collect();
            let opts = PermOpts::new(None, tail, seed, b);
            let r = tfce_ols(&dom, &m.y, m.n, m.tested.as_deref(), &m.confounds, &opts).unwrap();
            let name = format!("c {c} {tail:?}");
            assert_eq!(r.null.max_t.len(), b as usize, "{name}");
            assert_close(&format!("{name} max_t"), &r.null.max_t, &want, 1e-9);
            let count = want.iter().filter(|&&x| x >= want[0]).count();
            assert_eq!(r.p_fwe_t, vec![count as f64 / b as f64], "{name} p_fwe_t");
        }
    }
}

/// The run that `scripts/gen_ols_golden.py` saved: inputs and outputs of
/// the Python `Volume.glm(...).tfce(...)` without confounds.
#[derive(Deserialize)]
struct OlsFixture {
    shape: [usize; 3],
    n: usize,
    seed: u64,
    n_perm: u64,
    y: Vec<f64>,
    x: Vec<f64>,
    t: Vec<f64>,
    tfce: Vec<f64>,
    null_max_t: Vec<f64>,
    null_max_tfce: Vec<f64>,
}

/// O9 — without confounds, the observed maps and both nulls equal a saved run
/// of neurostats's own output (not an outside oracle), a regression pin;
/// `rel 1e-12`, not bitwise, because results are bit-near across platforms.
#[test]
fn ols_without_confounds_matches_the_saved_run() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ols_no_confounds.json"
    );
    let txt = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("missing fixture {path}: {e} — run scripts/gen_ols_golden.py"));
    let fx: OlsFixture = serde_json::from_str(&txt).expect("fixture parse");
    let dom = Domain::from_volume(fx.shape, Conn::Face);
    let opts = PermOpts::new(Some(EXACT), Tail::TwoSided, fx.seed, fx.n_perm);
    let r = tfce_ols(&dom, &fx.y, fx.n, Some(&fx.x), &[], &opts).unwrap();
    assert_eq!(r.null.max_t.len(), 50);
    assert_close("t", &r.stat_obs, &fx.t, 1e-12);
    assert_close("tfce", &r.null.tfce_obs, &fx.tfce, 1e-12);
    assert_close("null_max_t", &r.null.max_t, &fx.null_max_t, 1e-12);
    assert_close("null_max_tfce", &r.null.max_tfce, &fx.null_max_tfce, 1e-12);
}

/// CommonStats `Ols::test` with `Method::Permutation` (the Smith method,
/// Winkler et al. 2014) on one node, one tested column and confounds:
/// neurostats's `max_t` (with one node, the tested t of each draw) equals
/// CommonStats's `perm.null` (every draw's t, oriented by the side): both
/// NaN, equal (which covers `±∞`), or within `rel 1e-12`; the failed count
/// is the same number, and so is the p-value for the first two designs. Not bitwise: CommonStats projects
/// with Householder QR, neurostats with modified Gram–Schmidt. Three
/// designs: random data; data equal to draw 5's shuffled behaviour residual,
/// so draw 5 is a perfect fit (`±∞`); and the zero-draw design of
/// [`zero_draw_design`], whose failed draws are NaN in both.
#[test]
fn ols_one_node_matches_commonstats_ols_permutation() {
    let m = Model::new(0x0E01, 20, 1, 3, true);
    let dom = Domain::from_csr(vec![0, 0], vec![]).unwrap();
    let (seed, b) = (2809u64, 200u64);
    let tested = m.tested.clone().unwrap();
    // e: the residual of `tested` on `[1, confounds]`; the floor node's data
    // are e shuffled by draw 5's permutation.
    let (n, c) = (m.n, m.c());
    let mut z = vec![1.0; n];
    for j in 0..c {
        z.extend((0..n).map(|i| m.confounds[i * c + j]));
    }
    let mut e = tested.clone();
    qr(&z, n, c + 1).unwrap().project_out(&mut e).unwrap();
    let mut perm = vec![0u32; n];
    draw_permutation(n, 5, seed, &mut perm).unwrap();
    let floor_y: Vec<f64> = perm.iter().map(|&r| e[r as usize]).collect();
    let (zero_tested, zero_conf, zero_y) = zero_draw_design(1);
    let cases = [
        ("random", &tested, &m.confounds, &m.y),
        ("floor", &tested, &m.confounds, &floor_y),
        ("zero", &zero_tested, &zero_conf, &zero_y),
    ];
    let mut checks = 0;
    for (label, tested, confounds, y) in cases {
        let n = tested.len();
        let c = confounds.len() / n;
        let mut x = tested.clone();
        for j in 0..c {
            x.extend((0..n).map(|i| confounds[i * c + j]));
        }
        x.extend(std::iter::repeat_n(1.0, n));
        let fit = Ols::fit(&x, n, c + 2, y).unwrap();
        for (tail, side) in [
            (Tail::Positive, Sidedness::Greater),
            (Tail::Negative, Sidedness::Less),
            (Tail::TwoSided, Sidedness::TwoSided),
        ] {
            let cs = fit
                .test(
                    OlsH::Columns(&[0]),
                    side,
                    Method::Permutation { n_perm: b, seed },
                )
                .unwrap();
            let info = cs.perm.unwrap();
            let opts = PermOpts::new(None, tail, seed, b);
            let r = tfce_ols(&dom, y, n, Some(tested), confounds, &opts).unwrap();
            assert_eq!(r.null.max_t.len(), info.null.len(), "{label} {tail:?}");
            for (k, (&g, &w)) in r.null.max_t.iter().zip(&info.null).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan())
                        || g == w
                        || (g - w).abs() <= 1e-12 * w.abs().max(1.0),
                    "{label} {tail:?} draw {k}: got {g}, want {w}"
                );
            }
            match label {
                "random" => assert_eq!(info.failed, 0),
                "floor" => {
                    let inf = if tail == Tail::Negative {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                    assert_eq!(r.null.max_t[5], inf, "{tail:?}");
                    assert_eq!(info.null[5], inf, "{tail:?}");
                    let finite = |k: &usize| *k != 5;
                    assert!(
                        (0..b as usize)
                            .filter(finite)
                            .all(|k| r.null.max_t[k].is_finite())
                    );
                }
                _ => assert!(info.failed > 0, "{tail:?}"),
            }
            assert_eq!(r.null.failed, info.failed, "{label} {tail:?}");
            // CommonStats 0.4.1 rounds one draw that ties the observed t of
            // the zero design 1 ulp low and does not count it, so its p is
            // 1/B lower. Restore this check for "zero" once CommonStats counts
            // that tie.
            if label != "zero" {
                assert_eq!(r.p_fwe_t, vec![cs.p_value], "{label} {tail:?} p");
            }
            checks += 1;
        }
    }
    assert_eq!(checks, 9);
}

/// The zero-draw design: `n = 8`, a balanced binary behaviour orthogonal to a
/// binary confound, so a shuffle that moves the behaviour onto the confound
/// (or one minus it) lies in the span of `[1, confound]`; `v` nodes of data
/// from `Lcg(0x6A30)`. Returns `(tested, confound, y)`.
fn zero_draw_design(v: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let tested = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let conf = vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let y = Lcg(0x6A30).vec(8 * v);
    (tested, conf, y)
}

/// The draws `b` in `1..b_end` whose shuffled `tested` equals `conf` or
/// `1 − conf`: the failed draws of [`zero_draw_design`], found directly.
fn zero_draws(tested: &[f64], conf: &[f64], seed: u64, b_end: u64) -> Vec<usize> {
    let n = tested.len();
    let mut perm = vec![0u32; n];
    (1..b_end)
        .filter(|&b| {
            draw_permutation(n, b, seed, &mut perm).unwrap();
            let shuffled: Vec<f64> = perm.iter().map(|&r| tested[r as usize]).collect();
            shuffled == conf || shuffled.iter().zip(conf).all(|(s, c)| *s == 1.0 - c)
        })
        .map(|b| b as usize)
        .collect()
}

/// A node that the design fits exactly: its observed t is `±∞` by the sign
/// of the fit, its `p_fwe_t` is `1/B`, and no draw fails (CommonStats
/// `tests/htest_ols_oracle.rs::permutation_of_an_exact_fit_is_at_the_floor`).
#[test]
fn exact_fit_is_at_the_floor() {
    let n = 12;
    let dom = Domain::from_volume([1, 1, 1], Conn::Face);
    let mut rng = Lcg(0x0F10);
    let tested = rng.vec(n);
    let conf = rng.vec(n);
    let opts = PermOpts::new(None, Tail::TwoSided, 2809, 100);
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 2.0 * tested[i] - 0.7 * conf[i])
        .collect();
    let r = tfce_ols(&dom, &y, n, Some(&tested), &conf, &opts).unwrap();
    assert_eq!(r.stat_obs[0], f64::INFINITY);
    assert_eq!(r.p_fwe_t[0], 1.0 / 100.0);
    assert_eq!(r.null.failed, 0);
    assert!(r.null.max_t[1..].iter().all(|m| m.is_finite()));
    let y: Vec<f64> = (0..n).map(|i| 1.5 - 2.0 * tested[i]).collect();
    let opts = PermOpts::new(None, Tail::Negative, 2809, 100);
    let r = tfce_ols(&dom, &y, n, Some(&tested), &conf, &opts).unwrap();
    assert_eq!(r.stat_obs[0], f64::NEG_INFINITY);
    assert_eq!(r.p_fwe_t[0], 0.01);
}

/// A draw whose shuffled behaviour lies in the span of the confounds is a
/// failed draw: NaN in `max_t` and `max_tfce`, counted in `null.failed`, and
/// extreme in every p, which equals a direct count.
#[test]
fn zero_draw_is_a_failed_draw() {
    let (n, v, seed, b) = (8usize, 10usize, 2809u64, 200u64);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let (tested, conf, y) = zero_draw_design(v);
    let d = zero_draws(&tested, &conf, seed, b);
    assert!(!d.is_empty());
    let opts = PermOpts::new(Some(EXACT), Tail::TwoSided, seed, b);
    let r = tfce_ols(&dom, &y, n, Some(&tested), &conf, &opts).unwrap();
    assert_eq!(r.null.failed, d.len() as u64);
    for k in 0..b as usize {
        assert_eq!(r.null.max_t[k].is_nan(), d.contains(&k), "draw {k}");
        assert_eq!(r.null.max_tfce[k].is_nan(), d.contains(&k), "draw {k}");
    }
    let ok = |k: &usize| !d.contains(k);
    let mut exceed = vec![d.len() as u32; v];
    let basis = nuisance_basis(&conf, n, true).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let store = Store::from_f64(&y, n, v, &rows, &basis).unwrap();
    let problem = PermProblem::ols(&dom, &store, Some(&tested), &opts).unwrap();
    let mut ws = PermWorkspace::new(&problem);
    let mut tws = TfceWorkspace::new(v);
    let mut tfce_b = vec![0.0; v];
    for k in (0..b as usize).filter(ok) {
        let map = stat_batch(&problem, k as u64..k as u64 + 1, &mut ws).to_vec();
        tfce_tail_into(&dom, &map, &EXACT, Tail::TwoSided, &mut tws, &mut tfce_b).unwrap();
        for j in 0..v {
            if tfce_b[j].abs() >= r.null.tfce_obs[j].abs() {
                exceed[j] += 1;
            }
        }
    }
    assert_eq!(r.null.exceed, exceed);
    for j in 0..v {
        let (t, tf) = (r.stat_obs[j].abs(), r.null.tfce_obs[j].abs());
        let n_t = (0..b as usize)
            .filter(ok)
            .filter(|&k| r.null.max_t[k] >= t)
            .count();
        let n_tf = (0..b as usize)
            .filter(ok)
            .filter(|&k| r.null.max_tfce[k] >= tf)
            .count();
        assert_eq!(r.p_fwe_t[j], (d.len() + n_t) as f64 / b as f64, "node {j}");
        assert_eq!(r.p_fwe[j], (d.len() + n_tf) as f64 / b as f64, "node {j}");
    }
}

/// A run with failed draws split into unequal ranges, run on threads, or
/// extended from 60 draws gives the bits of one serial run, NaN maxima and
/// the failed count included.
#[test]
fn failed_draws_split_thread_and_extend_bitwise() {
    let (n, v, seed, b) = (8usize, 10usize, 2809u64, 200u64);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let (tested, conf, y) = zero_draw_design(v);
    let opts = PermOpts::new(Some(EXACT), Tail::TwoSided, seed, b);
    let serial = tfce_ols(&dom, &y, n, Some(&tested), &conf, &opts).unwrap();
    assert!(serial.null.failed >= 2);
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let same = |label: &str, r: &Inference| {
        assert_eq!(bits(&r.null.max_t), bits(&serial.null.max_t), "{label}");
        assert_eq!(
            bits(&r.null.max_tfce),
            bits(&serial.null.max_tfce),
            "{label}"
        );
        assert_eq!(r.null.exceed, serial.null.exceed, "{label}");
        assert_eq!(r.null.failed, serial.null.failed, "{label}");
        assert_eq!(r.p_fwe, serial.p_fwe, "{label}");
        assert_eq!(r.p_unc, serial.p_unc, "{label}");
        assert_eq!(r.p_fwe_t, serial.p_fwe_t, "{label}");
        assert_eq!(r.q_fdr, serial.q_fdr, "{label}");
    };
    let basis = nuisance_basis(&conf, n, true).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let store = Store::from_f64(&y, n, v, &rows, &basis).unwrap();
    let problem = PermProblem::ols(&dom, &store, Some(&tested), &opts).unwrap();
    let mut ws = PermWorkspace::new(&problem);
    let mut null = run_range(&problem, 0..37, &mut ws).unwrap();
    null.merge(&run_range(&problem, 37..101, &mut ws).unwrap());
    null.merge(&run_range(&problem, 101..200, &mut ws).unwrap());
    same("split", &finalize(&problem, &null).unwrap());
    #[cfg(feature = "parallel")]
    {
        let threaded =
            neurostats::tfce_ols_threads(&dom, &y, n, Some(&tested), &conf, &opts, 3).unwrap();
        same("threads", &threaded);
    }
    let short_opts = PermOpts::new(Some(EXACT), Tail::TwoSided, seed, 60);
    let short = tfce_ols(&dom, &y, n, Some(&tested), &conf, &short_opts).unwrap();
    let mut ext = opts;
    ext.extend = Some(&short.null);
    same(
        "extend",
        &tfce_ols(&dom, &y, n, Some(&tested), &conf, &ext).unwrap(),
    );
}

/// A sign-flip node with `b = 0` at the floor keeps `t = 0`, not `±∞`:
/// `n = 4`, confound `(1, 1, −1, −1)`, node `(1, −1, −1, 1)`, orthogonal to
/// the confound and the intercept. The flips `(1, −1, 1, −1)` (draw 10 of
/// the enumeration: subjects 1 and 3) map the node onto the confound, so
/// `Σa² = 1` and `b = 0` exactly.
#[test]
fn sign_flip_floor_with_no_tested_part_is_zero() {
    let n = 4;
    let dom = Domain::from_volume([1, 1, 1], Conn::Face);
    let conf = [1.0, 1.0, -1.0, -1.0];
    let y = [1.0, -1.0, -1.0, 1.0];
    let opts = PermOpts::new(None, Tail::TwoSided, 2809, 16);
    let r = tfce_ols(&dom, &y, n, None, &conf, &opts).unwrap();
    assert_eq!(r.stat_obs[0], 0.0);
    assert!(r.stat_obs[0].is_sign_positive());
    let basis = nuisance_basis(&conf, n, false).unwrap();
    let store = Store::from_f64(&y, n, 1, &[0, 1, 2, 3], &basis).unwrap();
    let problem = PermProblem::ols(&dom, &store, None, &opts).unwrap();
    let mut ws = PermWorkspace::new(&problem);
    let map = stat_batch(&problem, 10..11, &mut ws);
    assert_eq!(map[0], 0.0);
    assert!(map[0].is_sign_positive());
    assert_eq!(r.null.max_t[10], 0.0);
}
