//! Dense setup routines of BCA on faer: the row-mean direction, the top-`k`
//! eigenvectors of a symmetric matrix, and the setup of the two BCA engines
//! of `permute` (shared patterns and the searchlight); and the z of an F and
//! of a t that the searchlight engine maps its statistics to. All run on one thread
//! (`Par::Seq`; `self_adjoint_eigen` takes faer's global parallelism, which
//! is sequential since faer is built without its `rayon` feature).

use alloc::vec::Vec;

use commonstats::dist::ContinuousCdf;
use commonstats::dist::continuous::{FisherF, StudentT};
use commonstats::linalg::tridiag_top_k;
use commonstats::special::erfc_inv;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::tridiag::{tridiag_in_place, tridiag_in_place_scratch};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::linalg::qr::no_pivoting::factor::recommended_block_size;
use faer::{Accum, Conj, Mat, MatRef, Par, Side};

use crate::error::NeuroError;
use crate::layout::Layout;
use crate::permute::stat_err;
use crate::store::{SPAN_TOL, Store, dot, norm, residualise};

/// Store columns gathered per Gram product in [`patterns_setup`].
const TILE: usize = 256;

/// Adds `T' T` to the lower triangle of `out`, `T` a tile with one column per
/// row.
fn tile_gram_add(out: &mut Mat<f64>, t: MatRef<'_, f64>) {
    matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Add,
        t.transpose(),
        BlockStructure::Rectangular,
        t,
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
}

/// The `n × k` eigenvectors of the `k` largest eigenvalues of the symmetric
/// `n × n` matrix `g` (only its lower triangle is read), as columns in
/// ascending order of eigenvalue. `k ≤ n`; `k = 0` gives an `n × 0` matrix.
///
/// Errors: [`NeuroError::InvalidParams`] when `g` has a non-finite entry or
/// `k > n` (from `commonstats::linalg::tridiag_top_k`).
pub(crate) fn top_k(g: &Mat<f64>, k: usize) -> Result<Mat<f64>, NeuroError> {
    let n = g.nrows();
    if k == 0 {
        return Ok(Mat::zeros(n, 0));
    }
    if n == 1 {
        // No reflector to store: the one eigenvector is e₁.
        if k > 1 || !g[(0, 0)].is_finite() {
            return Err(NeuroError::InvalidParams);
        }
        return Ok(Mat::from_fn(1, 1, |_, _| 1.0));
    }
    // teacher: Householder tridiagonalisation G = Q T Q' (faer), the top-k
    // eigenvectors Z of T by bisection and inverse iteration (CommonStats),
    // then G's eigenvectors are Q Z. Q = H₁ ⋯ H_{n−2} acts on rows 1..n only,
    // so the back-transform applies the stored block reflectors to Z[1.., :].
    let mut a = Mat::<f64>::zeros(n, n);
    a.copy_from_triangular_lower(g);
    let bs = recommended_block_size::<f64>(n, n);
    let mut h = Mat::<f64>::zeros(bs, n - 1);
    let mut mem = MemBuffer::new(tridiag_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Default::default(),
    ));
    tridiag_in_place(
        a.as_mut(),
        h.as_mut(),
        Par::Seq,
        MemStack::new(&mut mem),
        Default::default(),
    );
    let d: Vec<f64> = (0..n).map(|i| a[(i, i)]).collect();
    let e: Vec<f64> = (0..n - 1).map(|i| a[(i + 1, i)]).collect();
    let eig = tridiag_top_k(&d, &e, k).map_err(stat_err)?;
    let mut z = Mat::from_fn(n, k, |i, j| eig.vectors[j * n + i]);
    let mut mem = MemBuffer::new(
        apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(n - 1, bs, k),
    );
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        a.as_ref().submatrix(1, 0, n - 1, n - 1),
        h.as_ref(),
        Conj::No,
        z.as_mut().subrows_mut(1, n - 1),
        Par::Seq,
        MemStack::new(&mut mem),
    );
    Ok(z)
}

/// The row-mean direction `g` that BCA projects out of the data and the
/// behaviour: the row mean residualised against the store's basis, at unit
/// norm, and `true`. When that residual is at most `1e-10` of
/// `max(‖row_mean‖, data_scale)` the row mean carries no direction beyond
/// the basis (rows each centred, or row means that are a combination of the
/// intercept and confounds): `g = 0` and `false`, and nothing is projected.
pub(crate) fn row_mean_direction(
    store: &Store,
    row_mean: &[f64],
    data_scale: f64,
) -> (Vec<f64>, bool) {
    let mut g = row_mean.to_vec();
    let before = norm(&g);
    residualise(&mut g, store.basis());
    residualise(&mut g, store.basis());
    let after = norm(&g);
    let projected = after > SPAN_TOL * before.max(data_scale);
    let g_scale = if projected { 1.0 / after } else { 0.0 };
    for x in &mut g {
        *x *= g_scale;
    }
    (g, projected)
}

/// Per store node, `a_v = g'd_v` and `1 / n_v` with
/// `n_v = ‖d_v − a_v g‖` (0 when `n_v ≤ 1e-10`: a zero column or one along
/// `g`), `g` unit norm or zero: the demeaned column is
/// `(d_v − a_v g) / n_v`.
fn demeaned_scales(store: &Store, g: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = store.n();
    let (a, inv_n) = store
        .as_slice()
        .chunks_exact(n)
        .map(|d| {
            let c = dot(g, d);
            let ss: f64 = d
                .iter()
                .zip(g)
                .map(|(&x, &y)| (x - c * y) * (x - c * y))
                .sum();
            let nv = libm::sqrt(ss);
            (c, if nv > SPAN_TOL { 1.0 / nv } else { 0.0 })
        })
        .unzip();
    (a, inv_n)
}

/// Eigenvectors, weights and per-node scales of shared patterns.
type PatternsSetup = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Setup of `PermProblem::bca_patterns`. Returns `(u, h, inv_den)`: `u` the
/// eigenvectors of `G = Σ_v d̃_v d̃_v'`, column-major `n × n`;
/// `h_k = e_k / (e_k + lam)` for every component; per store node
/// `inv_den_v = 1 / (n_v · sqrt(Σ_k h_k P_kv²))` with `P = U'd̃`, 0 when
/// `n_v ≤ 1e-10`. `d̃_v = (d_v − g g'd_v) / n_v`, `n_v` its norm before
/// scaling, `g` from [`row_mean_direction`].
///
/// Errors: [`NeuroError::InvalidParams`] when the eigendecomposition fails.
pub(crate) fn patterns_setup(
    store: &Store,
    g: &[f64],
    lam: f64,
) -> Result<PatternsSetup, NeuroError> {
    // teacher: r_v is the correlation in the inner product of
    // G (G + λI)⁻¹ = U diag(h) U'; w_b = U diag(h) U' z_b lies in the span of
    // the d̃_v, all orthogonal to g, so per draw the store column needs only
    // the scale 1 / n_v (see the `Blocks::Patterns` arm of `fill_stats`).
    let (n, v) = (store.n(), store.n_nodes());
    let data = store.as_slice();
    let (a, inv_n) = demeaned_scales(store, g);
    // Tile rows are the columns d̃_v of nodes `first..first + w` (zero for a
    // degenerate node), so each subject's values are contiguous and `T' T`
    // sums along contiguous memory.
    let fill = |tile: &mut Mat<f64>, first: usize, w: usize| {
        for r in 0..w {
            let k = first + r;
            for (i, (&x, &y)) in data[k * n..(k + 1) * n].iter().zip(g).enumerate() {
                tile[(r, i)] = (x - a[k] * y) * inv_n[k];
            }
        }
    };
    let mut tile = Mat::<f64>::zeros(TILE.min(v), n);
    let mut gm = Mat::<f64>::zeros(n, n);
    for first in (0..v).step_by(TILE) {
        let w = TILE.min(v - first);
        fill(&mut tile, first, w);
        tile_gram_add(&mut gm, tile.as_ref().subrows(0, w));
    }
    let eig = gm
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| NeuroError::InvalidParams)?;
    let (u, e) = (eig.U(), eig.S().column_vector());
    let h: Vec<f64> = (0..n).map(|k| e[k] / (e[k] + lam)).collect();
    let mut pm = Mat::<f64>::zeros(n, TILE.min(v));
    let mut inv_den = alloc::vec![0.0f64; v];
    for first in (0..v).step_by(TILE) {
        let w = TILE.min(v - first);
        fill(&mut tile, first, w);
        faer::linalg::matmul::matmul(
            pm.as_mut().subcols_mut(0, w),
            Accum::Replace,
            u.transpose(),
            tile.as_ref().subrows(0, w).transpose(),
            1.0,
            Par::Seq,
        );
        for r in 0..w {
            let k = first + r;
            let ss: f64 = pm
                .col_as_slice(r)
                .iter()
                .zip(&h)
                .map(|(&p, &hk)| hk * p * p)
                .sum();
            inv_den[k] = if inv_n[k] > 0.0 {
                inv_n[k] / libm::sqrt(ss)
            } else {
                0.0
            };
        }
    }
    let u: Vec<f64> = (0..n)
        .flat_map(|j| (0..n).map(move |i| u[(i, j)]))
        .collect();
    Ok((u, h, inv_den))
}

/// Per-centre components and per-node scales of the searchlight engine.
type SearchlightSetup = (Vec<f64>, Vec<f64>);

/// Setup of `PermProblem::bca_searchlight`. Returns `(u, inv_s)`: per centre
/// of `layout`, `n_comp` rows of `n` values (`u[(c · n_comp + j) · n + i]`),
/// the top left singular vectors of the sphere's demeaned columns, with a
/// zero row for each component that is not there; and per store node
/// `1 / s_v`, `s_v = ‖d_v − (g'd_v) g‖`, 0 when `s_v ≤ 1e-10`.
///
/// With `X` (`n × m`) the sphere's columns `x_v = (d_v − (g'd_v) g) / s_v`
/// (a zero column for `s_v ≤ 1e-10`), the components come from the smaller
/// Gram matrix: for `n ≥ m` the top eigenvectors `w_j` of `X'X` give
/// `u_j = X w_j / ‖X w_j‖`; for `n < m` they are the top eigenvectors of
/// `XX'` directly, both by [`top_k`]. At most `min(n_comp, m, n)` components
/// exist; one whose eigenvalue (`‖X w_j‖²`, or `‖X' u_j‖²`) is at most
/// `1e-10` of the largest is dropped (its row stays zero), as is every one
/// of a sphere whose columns are all zero.
///
/// Errors: those of [`top_k`].
pub(crate) fn searchlight_setup(
    layout: &Layout,
    store: &Store,
    g: &[f64],
    n_comp: usize,
) -> Result<SearchlightSetup, NeuroError> {
    let n = store.n();
    let data = store.as_slice();
    let (a, inv_s) = demeaned_scales(store, g);
    let n_centres = layout.centres().len();
    let mut u = alloc::vec![0.0f64; n_centres * n_comp * n];
    for (c, uc) in u.chunks_exact_mut(n_comp * n).enumerate() {
        let sphere = layout.sphere(c);
        let m = sphere.len();
        let x = Mat::from_fn(n, m, |i, col| {
            let v = sphere[col] as usize;
            (data[v * n + i] - a[v] * g[i]) * inv_s[v]
        });
        let k = n_comp.min(m).min(n);
        // Columns: the candidate components (unit norm or not yet scaled),
        // and their eigenvalues.
        let (cand, e): (Mat<f64>, Vec<f64>) = if n >= m {
            let mut gm = Mat::<f64>::zeros(m, m);
            tile_gram_add(&mut gm, x.as_ref());
            let w = top_k(&gm, k)?;
            let xw = &x * &w;
            let e = (0..k)
                .map(|j| dot(xw.col_as_slice(j), xw.col_as_slice(j)))
                .collect();
            (xw, e)
        } else {
            let mut gm = Mat::<f64>::zeros(n, n);
            tile_gram_add(&mut gm, x.as_ref().transpose());
            let uu = top_k(&gm, k)?;
            let xtu = x.transpose() * &uu;
            let e = (0..k)
                .map(|j| dot(xtu.col_as_slice(j), xtu.col_as_slice(j)))
                .collect();
            (uu, e)
        };
        let e_max = e.iter().copied().fold(0.0f64, f64::max);
        for (j, (row, &ej)) in uc.chunks_exact_mut(n).zip(&e).enumerate() {
            if ej <= SPAN_TOL * e_max || ej == 0.0 {
                continue;
            }
            let col = cand.col_as_slice(j);
            let scale = if n >= m { 1.0 / libm::sqrt(ej) } else { 1.0 };
            for (r, &x) in row.iter_mut().zip(col) {
                *r = x * scale;
            }
        }
    }
    Ok((u, inv_s))
}

/// The one-sided normal z of the upper tail of `F(k, df2)` at the F of a
/// fit with in-sample `R² = r2`: `F = (r2 / k) / ((1 − r2) / df2)`, then
/// `Φ⁻¹(1 − p) = √2 · erfc_inv(2p)` with `p = P(F(k, df2) > F)`. The smaller
/// tail is computed directly (`FisherF::sf` when `p ≤ ½`, otherwise
/// `−√2 · erfc_inv(2 · cdf)`). `r2 = 0` gives `−∞`; `p` that underflows to
/// 0 gives `+∞`, and so does `1 − r2 ≤ 4ε · df2` (a perfect fit, no residual
/// left to rounding). Matches `−scipy.special.ndtri_exp(scipy.stats.f.logsf(F,
/// k, df2))` (`tests::f_z_matches_scipy`). `k ≥ 1`, `df2 > 0`.
pub(crate) fn f_z(r2: f64, k: usize, df2: f64) -> f64 {
    let rss = 1.0 - r2;
    if rss <= 4.0 * f64::EPSILON * df2 {
        return f64::INFINITY;
    }
    let f = (r2 / k as f64) / (rss / df2);
    let dist = FisherF::new(k as f64, df2).expect("k ≥ 1 and df2 > 0 by construction");
    let p = dist.sf(f);
    if p <= 0.5 {
        core::f64::consts::SQRT_2 * erfc_inv(2.0 * p)
    } else {
        -core::f64::consts::SQRT_2 * erfc_inv(2.0 * dist.cdf(f))
    }
}

/// Signed normal z of Student t values: per `t`, `sign(t) · Φ⁻¹(1 − p)` with
/// `p = P(T_df > |t|)`, the one-sided upper tail of `|t|` computed directly,
/// `Φ⁻¹(1 − p) = √2 · erfc_inv(2p)`. So `z` has the sign of `t` and the
/// same one-sided tail probability under N(0, 1) as `|t|` under `t(df)`.
/// `t = 0` gives 0, `t = ±∞` gives `±∞`, and `p` that underflows gives `±∞`.
/// Matches `sign(t) · −scipy.special.ndtri_exp(scipy.stats.t.logsf(|t|, df))`
/// (`tests::signed_t_z_matches_scipy`).
///
/// `t`: t values, any length. `df`: degrees of freedom, finite and `> 0`.
///
/// Errors: [`NeuroError::InvalidParams`] if `df` is not finite and `> 0`;
/// [`NeuroError::NonFiniteStat`] if `t` holds a NaN.
pub fn signed_t_z(t: &[f64], df: f64) -> Result<Vec<f64>, NeuroError> {
    let dist = StudentT::new(df).map_err(|_| NeuroError::InvalidParams)?;
    if t.iter().any(|x| x.is_nan()) {
        return Err(NeuroError::NonFiniteStat);
    }
    Ok(t.iter()
        .map(|&x| {
            if x == 0.0 {
                0.0
            } else {
                let z = core::f64::consts::SQRT_2 * erfc_inv(2.0 * dist.sf(libm::fabs(x)));
                libm::copysign(z, x)
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform draws in `[−0.5, 0.5)` from a 64-bit LCG.
    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    #[test]
    fn top_k_matches_the_full_decomposition() {
        let (n, m, k) = (30, 200, 8);
        let mut r = lcg(7);
        // Rows scaled by 0.9^i: plain LCG rows give a Gram whose eigenvalues
        // crowd together, with no gap at k; graded rows give one.
        let a = Mat::<f64>::from_fn(n, m, |i, _| libm::pow(0.9, i as f64) * r());
        let g = &a * a.transpose();
        let full = g.self_adjoint_eigen(Side::Lower).unwrap();
        let vals = full.S().column_vector();
        // Ascending: the k largest are the last k.
        assert!(vals[n - k] / vals[n - k - 1] >= 1.1, "no spectral gap at k");
        let v = full.U().subcols(n - k, k);
        let u = top_k(&g, k).unwrap();
        assert_eq!((u.nrows(), u.ncols()), (n, k));
        // Eigenvalues as Rayleigh quotients u_j' G u_j.
        let ray = u.transpose() * &g * &u;
        for j in 0..k {
            let want = vals[n - k + j];
            assert!((ray[(j, j)] - want).abs() <= 1e-12 * want, "value {j}");
        }
        let pu = &u * u.transpose();
        let pv = v * v.transpose();
        let utu = u.transpose() * &u;
        let (mut dp, mut di) = (0.0f64, 0.0f64);
        for i in 0..n {
            for j in 0..n {
                dp = dp.max((pu[(i, j)] - pv[(i, j)]).abs());
            }
        }
        for i in 0..k {
            for j in 0..k {
                let id = if i == j { 1.0 } else { 0.0 };
                di = di.max((utu[(i, j)] - id).abs());
            }
        }
        assert!(dp <= 1e-10, "subspace {dp:e}");
        assert!(di <= 1e-12, "orthonormality {di:e}");
        let z = top_k(&g, 0).unwrap();
        assert_eq!((z.nrows(), z.ncols()), (n, 0));
    }

    fn fixture_rows(key: &str) -> Vec<Vec<f64>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bca_small.json");
        let fx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        fx[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn f_z_matches_scipy() {
        // Rows: [r2, k, df2, z].
        let rows = fixture_rows("f_z");
        assert_eq!(rows.len(), 9);
        for r in &rows {
            let got = f_z(r[0], r[1] as usize, r[2]);
            assert!((got - r[3]).abs() <= 1e-10 * r[3].abs(), "{r:?}: {got}");
        }
        assert_eq!(f_z(0.0, 5, 67.0), f64::NEG_INFINITY);
        assert_eq!(f_z(1.0, 5, 67.0), f64::INFINITY);
        // F so large that p underflows.
        assert_eq!(f_z(1.0 - 1e-12, 5, 916.0), f64::INFINITY);
    }

    #[test]
    fn signed_t_z_matches_scipy() {
        // Rows: [t, df, z].
        let rows = fixture_rows("t_z");
        assert_eq!(rows.len(), 8);
        for r in &rows {
            let got = signed_t_z(&[r[0]], r[1]).unwrap()[0];
            assert!((got - r[2]).abs() <= 1e-10 * r[2].abs(), "{r:?}: {got}");
        }
        let edge = signed_t_z(&[0.0, f64::INFINITY, f64::NEG_INFINITY], 70.0).unwrap();
        assert_eq!(edge, [0.0, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(signed_t_z(&[1.0], 0.0), Err(NeuroError::InvalidParams));
        assert_eq!(signed_t_z(&[f64::NAN], 5.0), Err(NeuroError::NonFiniteStat));
    }

    #[test]
    fn top_k_of_a_1_by_1_matrix_is_one() {
        let g = Mat::from_fn(1, 1, |_, _| 3.0);
        assert_eq!(top_k(&g, 1).unwrap()[(0, 0)], 1.0);
    }
}
