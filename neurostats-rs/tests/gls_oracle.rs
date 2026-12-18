#![cfg(feature = "std")]
//! GLS and ridge engine gates (`PermProblem::gls`). The oracle is a dense
//! computation written here: `G = D D'` from the store's columns, `M` the
//! Gauss–Jordan inverse of `G + λI`, residuals from the normal equations on
//! the raw confounds, and the statistic of every draw from those.
//!   G1 — `Store::gram` equals `D D'`, symmetric bit for bit
//!   G2 — GLS and ridge t of every draw ≈ the dense statistic
//!   G3 — without confounds, GLS `sqrt(n − 1) · r` is OSCA's Wald `b / se`
//!   G4 — degenerate draws (GLS, ridge and OLS), zeroed nodes, tiny `λ`,
//!        refused inputs
//!   G5 — thread count, batch size and `extend` leave every bit unchanged
//!   G6 — OLS is the `λ → ∞` limit of GLS
//!   G7 — with the row mean last in the basis (`mean_last`), every draw ≈
//!        the dense statistic on `[π(e), confounds, mean, 1]`
use commonstats::resample::draw_permutation;
use neurostats::{
    Conn, Domain, Kernel, NeuroError, PermOpts, PermProblem, PermWorkspace, Store, Tail,
    nuisance_basis, stat_batch, with_row_mean,
};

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

/// Inverse of the `n × n` row-major `a` by Gauss–Jordan elimination with
/// partial pivoting.
fn inverse(a: &[f64], n: usize) -> Vec<f64> {
    let w = 2 * n;
    let mut m = vec![0.0f64; n * w];
    for i in 0..n {
        m[i * w..i * w + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        m[i * w + n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&r, &s| m[r * w + col].abs().total_cmp(&m[s * w + col].abs()))
            .unwrap();
        for k in 0..w {
            m.swap(col * w + k, pivot * w + k);
        }
        let d = m[col * w + col];
        for k in 0..w {
            m[col * w + k] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = m[r * w + col];
                for k in 0..w {
                    m[r * w + k] -= f * m[col * w + k];
                }
            }
        }
    }
    (0..n * n).map(|k| m[(k / n) * w + n + k % n]).collect()
}

/// `a x` for the `n × n` row-major `a`.
fn mat_vec(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n).map(|i| dot(&a[i * n..(i + 1) * n], x)).collect()
}

/// Residual of `y` after the least-squares fit on the columns of `x`
/// (row-major `n × p`), from the normal equations.
fn ls_resid(x: &[f64], p: usize, y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let xtx: Vec<f64> = (0..p * p)
        .map(|k| (0..n).map(|i| x[i * p + k / p] * x[i * p + k % p]).sum())
        .collect();
    let xty: Vec<f64> = (0..p)
        .map(|j| (0..n).map(|i| x[i * p + j] * y[i]).sum())
        .collect();
    let beta = mat_vec(&inverse(&xtx, p), p, &xty);
    (0..n)
        .map(|i| y[i] - (0..p).map(|j| x[i * p + j] * beta[j]).sum::<f64>())
        .collect()
}

/// Largest `|got − want| / max(|want|, 1)`.
fn max_rel(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0, f64::max)
}

/// Data for one GLS problem: brain data with an effect of `tested` on the
/// first third of the nodes, confounds with a non-zero mean, and a tested
/// column correlated with them.
struct Case {
    n: usize,
    v: usize,
    y: Vec<f64>,
    tested: Vec<f64>,
    confounds: Vec<f64>,
}

impl Case {
    fn new(seed: u64, n: usize, v: usize, c: usize) -> Self {
        let mut rng = Lcg(seed);
        let confounds: Vec<f64> = rng.vec(n * c).iter().map(|x| 1.0 + x).collect();
        let tested: Vec<f64> = (0..n)
            .map(|i| rng.next() + 0.3 * confounds[i * c..(i + 1) * c].iter().sum::<f64>())
            .collect();
        let slopes = rng.vec(c * v);
        let shared = rng.vec(n);
        let mut y = vec![0.0f64; n * v];
        for i in 0..n {
            for node in 0..v {
                let nuisance: f64 = (0..c)
                    .map(|j| confounds[i * c + j] * slopes[j * v + node])
                    .sum();
                let effect = if node < v / 3 { 0.8 * tested[i] } else { 0.0 };
                // A component shared by all nodes gives G structure beyond noise.
                y[i * v + node] = 2.0 + nuisance + effect + 0.7 * shared[i] + rng.next();
            }
        }
        Self {
            n,
            v,
            y,
            tested,
            confounds,
        }
    }

    fn c(&self) -> usize {
        self.confounds.len() / self.n
    }

    fn store(&self) -> Store {
        let basis = nuisance_basis(&self.confounds, self.n, true).unwrap();
        let rows: Vec<usize> = (0..self.n).collect();
        Store::from_f64(&self.y, self.n, self.v, &rows, &basis).unwrap()
    }

    /// Each row's mean over the nodes.
    fn row_mean(&self) -> Vec<f64> {
        self.y
            .chunks_exact(self.v)
            .map(|r| r.iter().sum::<f64>() / self.v as f64)
            .collect()
    }

    /// The store whose basis ends with the row mean, as `mean_last` needs.
    fn store_with_mean(&self) -> Store {
        let (n, v) = (self.n, self.v);
        let scale = (0..v)
            .map(|j| {
                (0..n)
                    .map(|i| self.y[i * v + j].powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0, f64::max);
        let basis = with_row_mean(
            &nuisance_basis(&self.confounds, n, true).unwrap(),
            &self.row_mean(),
            scale,
        )
        .unwrap();
        let rows: Vec<usize> = (0..n).collect();
        Store::from_f64(&self.y, n, v, &rows, &basis).unwrap()
    }

    /// `[confounds, 1]`, row-major `n × (c + 1)`.
    fn nuisance(&self) -> Vec<f64> {
        let c = self.c();
        (0..self.n)
            .flat_map(|i| {
                let mut row = self.confounds[i * c..(i + 1) * c].to_vec();
                row.push(1.0);
                row
            })
            .collect()
    }
}

/// The dense statistic of one draw: `z = (I − Q Q') π(e)` by least squares,
/// `M = (G + λI)⁻¹` explicit, `r` of the kernel, `t = r sqrt(df / (1 − r²))`.
/// With `row_mean`, `e` is still the residual on `[confounds, 1]` and `z` is
/// projected off `[confounds, mean, 1]`.
fn dense_t(
    case: &Case,
    store: &Store,
    lam: f64,
    kernel: Kernel,
    perm: &[u32],
    row_mean: Option<&[f64]>,
) -> Vec<f64> {
    let (n, c) = (case.n, case.c());
    let x = case.nuisance();
    let e = ls_resid(&x, c + 1, &case.tested);
    let pe: Vec<f64> = perm.iter().map(|&r| e[r as usize]).collect();
    let (xz, pz) = match row_mean {
        None => (x, c + 1),
        Some(m) => {
            let xm = (0..n)
                .flat_map(|i| {
                    let mut row = case.confounds[i * c..(i + 1) * c].to_vec();
                    row.extend([m[i], 1.0]);
                    row
                })
                .collect();
            (xm, c + 2)
        }
    };
    let z = ls_resid(&xz, pz, &pe);
    let d = store.as_slice();
    let mut a = vec![0.0f64; n * n];
    for col in d.chunks_exact(n) {
        for i in 0..n {
            for k in 0..n {
                a[i * n + k] += col[i] * col[k];
            }
        }
    }
    for i in 0..n {
        a[i * n + i] += lam;
    }
    let m = inverse(&a, n);
    let mz = mat_vec(&m, n, &z);
    let df = (n - pz - 1) as f64;
    d.chunks_exact(n)
        .map(|dj| {
            let md = mat_vec(&m, n, dj);
            let r = match kernel {
                Kernel::Gls => dot(&mz, dj) / (dot(&z, &mz) * dot(dj, &md)).sqrt(),
                Kernel::Ridge => dot(&mz, dj) / (dot(&z, &z).sqrt() * dot(&md, &md).sqrt()),
            };
            r * (df / (1.0 - r * r)).sqrt()
        })
        .collect()
}

/// G1 — `Store::gram` against `D D'` from the store's columns, and symmetric
/// bit for bit.
#[test]
fn gram_matches_dense() {
    let mut worst = 0.0f64;
    for c in [0usize, 2] {
        let case = Case::new(0x6A01 + c as u64, 12, 30, c);
        let store = case.store();
        let (n, d) = (case.n, store.as_slice());
        let g = store.gram();
        assert_eq!(g.len(), n * n);
        let want: Vec<f64> = (0..n * n)
            .map(|k| d.chunks_exact(n).map(|col| col[k / n] * col[k % n]).sum())
            .collect();
        for (a, b) in g.iter().zip(&want) {
            let err = (a - b).abs() / b.abs().max(1e-300);
            assert!(err <= 1e-12, "{a} vs {b}");
            worst = worst.max(err);
        }
        for i in 0..n {
            for k in 0..n {
                assert_eq!(g[i * n + k].to_bits(), g[k * n + i].to_bits());
            }
        }
        // Columns orthogonal to Q: G times the constant vector is 0.
        for i in 0..n {
            assert!(g[i * n..(i + 1) * n].iter().sum::<f64>().abs() < 1e-12);
        }
    }
    eprintln!("gram_matches_dense: worst rel error {worst:.3e}");
}

/// G2 — the t of every draw, both kernels, with and without confounds, three
/// values of `λ`, against the dense statistic of the same shuffle.
#[test]
fn gls_and_ridge_t_match_dense_per_draw() {
    let (n, v, seed, b) = (12usize, 30usize, 2809u64, 8u64);
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let mut worst = 0.0f64;
    let mut checks = 0;
    for c in [0usize, 2] {
        let case = Case::new(0x6A10 + c as u64, n, v, c);
        let store = case.store();
        let gram = store.gram();
        for lam in [0.1, v as f64 / n as f64, 100.0] {
            for kernel in [Kernel::Gls, Kernel::Ridge] {
                let mut opts = PermOpts::new(None, Tail::TwoSided, seed, 100);
                opts.batch = 3;
                let problem =
                    PermProblem::gls(&dom, &store, &gram, &case.tested, lam, kernel, &opts)
                        .unwrap();
                let mut ws = PermWorkspace::new(&problem);
                let mut perm = vec![0u32; n];
                for first in (0..b).step_by(3) {
                    let last = b.min(first + 3);
                    let maps = stat_batch(&problem, first..last, &mut ws).to_vec();
                    for draw in first..last {
                        draw_permutation(n, draw, seed, &mut perm).unwrap();
                        let want = dense_t(&case, &store, lam, kernel, &perm, None);
                        let got = &maps[(draw - first) as usize * v..][..v];
                        let err = max_rel(got, &want);
                        assert!(
                            err <= 1e-10,
                            "c {c} lam {lam} {kernel:?} draw {draw}: rel {err:e}"
                        );
                        worst = worst.max(err);
                        checks += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checks, 2 * 3 * 2 * 8);
    eprintln!("gls_and_ridge_t_match_dense_per_draw: worst rel error {worst:.3e}");
}

/// G7 — with `mean_last`, the t of every draw, both kernels, with and without
/// confounds, against the dense statistic with the row mean in the nuisance.
#[test]
fn mean_last_gls_and_ridge_match_dense_per_draw() {
    let (n, v, seed, b) = (12usize, 30usize, 2809u64, 8u64);
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let lam = v as f64 / n as f64;
    let mut worst = 0.0f64;
    let mut checks = 0;
    for c in [0usize, 2] {
        let case = Case::new(0x6A70 + c as u64, n, v, c);
        let (store, row_mean) = (case.store_with_mean(), case.row_mean());
        assert_eq!(store.q(), c + 2, "c {c}: the basis holds the row mean");
        let gram = store.gram();
        for kernel in [Kernel::Gls, Kernel::Ridge] {
            let mut opts = PermOpts::new(None, Tail::TwoSided, seed, b);
            opts.batch = b as usize;
            opts.mean_last = true;
            let problem =
                PermProblem::gls(&dom, &store, &gram, &case.tested, lam, kernel, &opts).unwrap();
            let mut ws = PermWorkspace::new(&problem);
            let maps = stat_batch(&problem, 0..b, &mut ws).to_vec();
            let mut perm = vec![0u32; n];
            for draw in 0..b {
                draw_permutation(n, draw, seed, &mut perm).unwrap();
                let want = dense_t(&case, &store, lam, kernel, &perm, Some(&row_mean));
                let err = max_rel(&maps[draw as usize * v..][..v], &want);
                assert!(err <= 1e-10, "c {c} {kernel:?} draw {draw}: rel {err:e}");
                worst = worst.max(err);
                checks += 1;
            }
        }
    }
    assert_eq!(checks, 2 * 2 * 8);
    eprintln!("mean_last_gls_and_ridge_match_dense_per_draw: worst rel error {worst:.3e}");
}

/// G3 — without confounds, GLS draw 0: `sqrt(n − 1) · r_j` equals OSCA's
/// Wald `b / se` with `V = κ (G + λI)`, `κ = z'M z / (n − 1)`,
/// `se² = 1 / (d_j' V⁻¹ d_j)`, `b = se² z' V⁻¹ d_j`, with `r_j` recovered
/// from the engine's t as `t / sqrt(df + t²)`.
#[test]
fn osca_identity_without_confounds() {
    let (n, v) = (12usize, 30usize);
    let lam = v as f64 / n as f64;
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let case = Case::new(0x6A20, n, v, 0);
    let store = case.store();
    let gram = store.gram();
    let opts = PermOpts::new(None, Tail::TwoSided, 1, 10);
    let problem =
        PermProblem::gls(&dom, &store, &gram, &case.tested, lam, Kernel::Gls, &opts).unwrap();
    let df = (n - 2) as f64;
    let got: Vec<f64> = problem
        .stat_obs()
        .iter()
        .map(|&t| (n as f64 - 1.0).sqrt() * t / (df + t * t).sqrt())
        .collect();

    let mean = case.tested.iter().sum::<f64>() / n as f64;
    let z: Vec<f64> = case.tested.iter().map(|x| x - mean).collect();
    let mut a = gram.clone();
    for i in 0..n {
        a[i * n + i] += lam;
    }
    let m = inverse(&a, n);
    let kappa = dot(&z, &mat_vec(&m, n, &z)) / (n as f64 - 1.0);
    let vinv: Vec<f64> = m.iter().map(|x| x / kappa).collect();
    let want: Vec<f64> = store
        .as_slice()
        .chunks_exact(n)
        .map(|d| {
            let vd = mat_vec(&vinv, n, d);
            let se2 = 1.0 / dot(d, &vd);
            let b = se2 * dot(&z, &vd);
            b / se2.sqrt()
        })
        .collect();
    let err = max_rel(&got, &want);
    eprintln!("osca_identity_without_confounds: worst rel error {err:.3e}");
    assert!(err <= 1e-10, "rel {err:e}");
}

/// G4 — a binary behaviour with a binary confound: a shuffle that turns the
/// behaviour into the confound (or one minus it) puts `z` in the span of
/// `[1, Z]`, and that draw's map is NaN at every node, a failed draw, for
/// GLS and ridge.
#[test]
fn zero_draw_gives_a_nan_map() {
    let (n, v, seed) = (8usize, 10usize, 2809u64);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let conf = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let mut rng = Lcg(0x6A30);
    let data = rng.vec(n * v);
    let basis = nuisance_basis(&conf, n, true).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let store = Store::from_f64(&data, n, v, &rows, &basis).unwrap();
    let gram = store.gram();
    let mut perm = vec![0u32; n];
    let found = (1..200u64)
        .find(|&b| {
            draw_permutation(n, b, seed, &mut perm).unwrap();
            let shuffled: Vec<f64> = perm.iter().map(|&r| y[r as usize]).collect();
            shuffled == conf || shuffled.iter().zip(&conf).all(|(s, c)| *s == 1.0 - c)
        })
        .expect("a draw that lands in the confound span");
    for kernel in [Kernel::Gls, Kernel::Ridge] {
        let opts = PermOpts::new(None, Tail::TwoSided, seed, 200);
        let problem = PermProblem::gls(&dom, &store, &gram, &y, 2.0, kernel, &opts).unwrap();
        let mut ws = PermWorkspace::new(&problem);
        let map = stat_batch(&problem, found..found + 1, &mut ws);
        assert!(
            map.iter().all(|t| t.is_nan()),
            "{kernel:?} draw {found}: {map:?}"
        );
        // The observed map is not degenerate.
        assert!(problem.stat_obs().iter().any(|&t| t != 0.0));
    }
}

/// G4 — every node constant, so the store zeroes all of them and every map is
/// `t = 0`: a draw whose `z` lies in the span of `[1, Z]` is still a failed
/// draw, counted from `z` and not from the map.
#[test]
fn failed_draw_is_counted_when_every_node_is_zeroed() {
    use neurostats::{finalize, run_range};
    let (n, v, seed, b) = (8usize, 10usize, 2809u64, 200u64);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let conf = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let data = vec![3.5; n * v];
    let basis = nuisance_basis(&conf, n, true).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let store = Store::from_f64(&data, n, v, &rows, &basis).unwrap();
    let gram = store.gram();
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
    for kernel in [Kernel::Gls, Kernel::Ridge] {
        let opts = PermOpts::new(None, Tail::TwoSided, seed, b);
        let p = PermProblem::gls(&dom, &store, &gram, &y, 2.0, kernel, &opts).unwrap();
        let mut ws = PermWorkspace::new(&p);
        let r = finalize(&p, &run_range(&p, p.draws(), &mut ws).unwrap()).unwrap();
        assert_eq!(r.null.failed, in_span.len() as u64, "{kernel:?}");
        for &d in &in_span {
            assert!(r.null.max_t[d].is_nan(), "{kernel:?} draw {d}");
        }
    }
}

/// G4 — a constant node is zeroed by the store (the intercept is in the
/// basis) and gets `t = 0` in every draw; the other nodes do not.
#[test]
fn zeroed_voxel_has_t_zero() {
    let (n, v, b) = (12usize, 30usize, 24u64);
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let mut case = Case::new(0x6A40, n, v, 2);
    for i in 0..n {
        case.y[i * v + 4] = 3.5;
    }
    let store = case.store();
    assert!(store.as_slice()[4 * n..5 * n].iter().all(|&x| x == 0.0));
    let gram = store.gram();
    for kernel in [Kernel::Gls, Kernel::Ridge] {
        let mut opts = PermOpts::new(None, Tail::TwoSided, 5, b);
        opts.batch = b as usize;
        let problem =
            PermProblem::gls(&dom, &store, &gram, &case.tested, 2.5, kernel, &opts).unwrap();
        let mut ws = PermWorkspace::new(&problem);
        let maps = stat_batch(&problem, 0..b, &mut ws);
        for map in maps.chunks_exact(v) {
            assert_eq!(map[4], 0.0, "{kernel:?}");
            assert!(map.iter().all(|t| t.is_finite()));
            assert!(
                map.iter().filter(|&&t| t != 0.0).count() == v - 1,
                "{kernel:?}"
            );
        }
    }
}

/// G4 — `V = 5 < n = 12`, so `G` has rank at most 5, and `λ = 1e-8 ·
/// trace(G) / n`: the factor of `G + λI` exists and every t is finite.
#[test]
fn tiny_lambda_rank_deficient_is_finite() {
    let (n, v, b) = (12usize, 5usize, 40u64);
    let dom = Domain::from_volume([v, 1, 1], Conn::Face);
    let case = Case::new(0x6A50, n, v, 0);
    let store = case.store();
    let gram = store.gram();
    let trace: f64 = (0..n).map(|i| gram[i * n + i]).sum();
    let lam = 1e-8 * trace / n as f64;
    for kernel in [Kernel::Gls, Kernel::Ridge] {
        let mut opts = PermOpts::new(None, Tail::TwoSided, 9, b);
        opts.batch = b as usize;
        let problem =
            PermProblem::gls(&dom, &store, &gram, &case.tested, lam, kernel, &opts).unwrap();
        let mut ws = PermWorkspace::new(&problem);
        let maps = stat_batch(&problem, 0..b, &mut ws);
        assert!(maps.iter().all(|t| t.is_finite()), "{kernel:?}");
        assert!(maps.iter().any(|&t| t != 0.0), "{kernel:?}");
    }
}

/// G4 — inputs `PermProblem::gls` refuses.
#[test]
fn gls_errors() {
    let (n, v) = (12usize, 30usize);
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let case = Case::new(0x6A60, n, v, 2);
    let store = case.store();
    let gram = store.gram();
    let opts = PermOpts::new(None, Tail::TwoSided, 1, 10);
    let run = |gram: &[f64], tested: &[f64], lam: f64| {
        PermProblem::gls(&dom, &store, gram, tested, lam, Kernel::Gls, &opts).map(|_| ())
    };
    for lam in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(&gram, &case.tested, lam),
            Err(NeuroError::InvalidParams)
        );
    }
    assert_eq!(
        run(&gram[1..], &case.tested, 1.0),
        Err(NeuroError::MismatchedLengths {
            expected: n * n,
            got: n * n - 1
        })
    );
    let mut bad = gram.clone();
    bad[3] = f64::NAN;
    assert_eq!(run(&bad, &case.tested, 1.0), Err(NeuroError::NonFiniteStat));
    // 2 · confound 0 + 3: in the span of [1, Z].
    let in_span: Vec<f64> = (0..n).map(|i| 2.0 * case.confounds[i * 2] + 3.0).collect();
    assert_eq!(run(&gram, &in_span, 1.0), Err(NeuroError::DegenerateDesign));
    assert_eq!(
        run(&gram, &case.tested[1..], 1.0),
        Err(NeuroError::MismatchedLengths {
            expected: n,
            got: n - 1
        })
    );
    // A matrix that is not positive definite even after adding λ.
    let neg: Vec<f64> = gram.iter().map(|x| -x).collect();
    assert_eq!(run(&neg, &case.tested, 0.1), Err(NeuroError::InvalidParams));
}

/// G5 — `run_threads` at 1, 2 and 3 threads and batch sizes 1, 3 and 8 give
/// the serial `Inference` bit for bit, and extending a null of 50 draws to
/// 120 equals one run of 120. A null of one kernel or `λ` does not continue
/// another.
#[cfg(feature = "parallel")]
#[test]
fn gls_threads_batch_extend_invariance() {
    use neurostats::{TfceParams, Weighting, finalize, run_range, run_threads};
    const EXACT: TfceParams = TfceParams {
        e: 0.5,
        h: 2.0,
        start: 0.0,
        step: 1.0,
        weighting: Weighting::Exact,
    };
    let (n, v) = (14usize, 30usize);
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let case = Case::new(0x6A70, n, v, 2);
    let store = case.store();
    let gram = store.gram();
    for kernel in [Kernel::Gls, Kernel::Ridge] {
        let make = |n_perm: u64, batch: usize, lam: f64, kernel: Kernel, extend| {
            let mut opts = PermOpts::new(Some(EXACT), Tail::TwoSided, 31, n_perm);
            opts.batch = batch;
            opts.extend = extend;
            PermProblem::gls(&dom, &store, &gram, &case.tested, lam, kernel, &opts)
        };
        let serial = {
            let p = make(120, 8, 2.0, kernel, None).unwrap();
            let mut ws = PermWorkspace::new(&p);
            finalize(&p, &run_range(&p, p.draws(), &mut ws).unwrap()).unwrap()
        };
        for threads in [1usize, 2, 3] {
            for batch in [1usize, 3, 8] {
                let p = make(120, batch, 2.0, kernel, None).unwrap();
                let r = finalize(&p, &run_threads(&p, p.draws(), threads).unwrap()).unwrap();
                assert_eq!(r, serial, "{kernel:?} threads {threads} batch {batch}");
            }
        }
        let first = {
            let p = make(50, 8, 2.0, kernel, None).unwrap();
            finalize(&p, &run_threads(&p, p.draws(), 2).unwrap()).unwrap()
        };
        let p = make(120, 3, 2.0, kernel, Some(&first.null)).unwrap();
        assert_eq!(p.draws(), 50..120);
        let extended = finalize(&p, &run_threads(&p, p.draws(), 2).unwrap()).unwrap();
        assert_eq!(extended, serial, "{kernel:?} extend");
        let other = match kernel {
            Kernel::Gls => Kernel::Ridge,
            Kernel::Ridge => Kernel::Gls,
        };
        assert_eq!(
            make(120, 8, 2.5, kernel, Some(&first.null)).map(|_| ()),
            Err(NeuroError::InvalidParams)
        );
        assert_eq!(
            make(120, 8, 2.0, other, Some(&first.null)).map(|_| ()),
            Err(NeuroError::InvalidParams)
        );
    }
}

/// Only the upper triangle of `gram` is read: adding to every entry below the
/// diagonal changes no result, for either kernel.
#[test]
fn gls_reads_only_the_upper_triangle_of_gram() {
    use neurostats::{finalize, run_range};
    let case = Case::new(0x6A80, 12, 30, 2);
    let n = case.n;
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let store = case.store();
    let g = store.gram();
    let mut g_low = g.clone();
    for i in 0..n {
        for j in 0..i {
            g_low[i * n + j] += 0.5;
        }
    }
    let opts = PermOpts::new(None, Tail::TwoSided, 7, 20);
    for kernel in [Kernel::Gls, Kernel::Ridge] {
        let run = |gram: &[f64]| {
            let p = PermProblem::gls(&dom, &store, gram, &case.tested, 1.0, kernel, &opts).unwrap();
            let mut ws = PermWorkspace::new(&p);
            finalize(&p, &run_range(&p, p.draws(), &mut ws).unwrap()).unwrap()
        };
        assert_eq!(run(&g_low), run(&g), "{kernel:?}");
    }
}

/// G6 — at `λ = 1e12 · trace(G)`, `M` is `I / λ` to about `1e-12`, and both
/// kernels reduce to `r_j = z'd_j / ‖z‖` (`‖d_j‖ = 1`): the OLS t of every
/// draw equals the GLS t to `rel 1e-6`, with confounds.
#[test]
fn ols_is_the_large_lambda_limit_of_gls() {
    let case = Case::new(0x6A40, 12, 30, 2);
    let (n, v) = (case.n, case.v);
    let dom = Domain::from_volume([5, 3, 2], Conn::Face);
    let store = case.store();
    let gram = store.gram();
    let lam = 1e12 * (0..n).map(|i| gram[i * n + i]).sum::<f64>();
    let opts = PermOpts::new(None, Tail::TwoSided, 2809, 40);
    let gls = PermProblem::gls(&dom, &store, &gram, &case.tested, lam, Kernel::Gls, &opts).unwrap();
    let ols = PermProblem::ols(&dom, &store, Some(&case.tested), &opts).unwrap();
    let (mut ws_gls, mut ws_ols) = (PermWorkspace::new(&gls), PermWorkspace::new(&ols));
    let k = gls.batch() as u64;
    assert_eq!(k, ols.batch() as u64);
    let mut checks = 0;
    for first in (0..40u64).step_by(k as usize) {
        let last = 40.min(first + k);
        let g = stat_batch(&gls, first..last, &mut ws_gls).to_vec();
        let o = stat_batch(&ols, first..last, &mut ws_ols);
        for (j, (om, gm)) in o.chunks_exact(v).zip(g.chunks_exact(v)).enumerate() {
            let err = max_rel(om, gm);
            assert!(err <= 1e-6, "draw {}: rel {err:e}", first + j as u64);
            checks += 1;
        }
    }
    assert_eq!(checks, 40);
}
