//! Permutation driver: a statistic map per draw → max-statistic null of the
//! statistic and, optionally, of its TFCE map → voxel FWE p-map, TFCE FWE and
//! uncorrected p-maps, and Benjamini–Hochberg FDR q-map.
//!
//! Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate:
//! a practical and powerful approach to multiple testing. JRSS B 57:289–300.
//!
//! The loop does not know which model made the statistic. A [`PermProblem`]
//! holds what is fixed across draws: the [`Store`], the [`Domain`], the TFCE
//! settings (or none, to skip TFCE), the tail and the observed maps. Its
//! constructor is the
//! engine-specific part. [`PermProblem::ols`] is the linear model
//! `brain ~ tested + confounds + intercept`, or, with no tested regressor, the
//! test of the intercept, which without confounds is the one-sample t-test.
//!
//! For a draw the engine supplies an `n × p` block of coefficients, the
//! product kernel takes the `p` dot products of that block with every node's
//! column of the store, and a finishing step turns them into one statistic.
//! No model is refitted: the store and the design are orthonormalised once,
//! and the t of a draw follows from the dot products in closed form. Draws
//! are grouped in batches of [`PermOpts::batch`] so that the store is read
//! once per batch.
//!
//! The loop is draw-addressable (draw `b` depends only on `(seed, b)`),
//! allocation-free after the workspace is built, and splittable: any
//! partition of the draws into [`run_range`] calls merged through
//! [`NullPartial`] finalizes bit-identically to one serial pass, for every
//! batch size. Under the `parallel` feature (on by default) `run_threads`
//! performs that split over a rayon pool.
//!
//! Concretely: [`run_range`] rebuilds each draw's block from `(seed, draw)`
//! alone, so no two ranges share state; every dot product is one sequential
//! sum over the subjects, so its bits do not depend on the batch it is
//! computed in; [`NullPartial`] merges by appending the other partial's
//! per-draw maxima after its own and adding per-node counts, so partials
//! merged in draw order give the per-draw nulls in draw order; and the p
//! functions ([`p_fwe_t`], [`p_fwe_tfce`]) sort a copy of a null before
//! reading p-values off it. [`tfce_ols`] is those steps run serially.
//!
//! The p-value rules are public functions of the stored null and observed
//! maps: [`p_fwe_t`], [`p_fwe_tfce`], [`q_fdr_bh`], and [`crate::min_p_value`] for
//! the min-p combination of several nulls drawn with the same draws.
//!
//! A finished run returns its [`NullState`]. A later run that is given the
//! state in [`PermOpts::extend`] and a larger budget runs only the draws the
//! state does not hold and merges, which gives the bits of one run with the
//! larger budget (`tests/perm_oracle.rs::g14_extending_a_null_equals_one_run`).
//!
//! [`PermProblem::gls`] is the second engine: GLS and ridge t maps that weight
//! the subjects by their whole-brain similarity through `M = (G + λI)⁻¹`, `G`
//! the subject Gram matrix of the store. Without confounds its GLS statistic
//! is the Wald Z of OSCA `--moa`:
//!
//! Couvy-Duchesne, B. et al. (2022). Ultra-high-dimensional mixed models for
//! brain-wide association studies. J Med Imaging 9:052404.
//! Zhang, F. et al. (2019). OSCA: a tool for omic-data-based complex trait
//! analysis. Genome Biol 20:107.
//!
//! Oracles. The t of every draw is checked against one least-squares fit per
//! node from the normal equations, and the p-maps against a per-draw loop on
//! the same draws (`tests/ols_oracle.rs::o3_draw_statistics_match_per_draw_fits`,
//! `::o4_inference_matches_a_naive_loop`). The one-sample case is checked
//! against MNE-Python 1.12.1
//! `permutation_cluster_1samp_test(..., threshold=dict(...), tail=1)`, frozen
//! into `tests/fixtures/perm_*.json` by `scripts/gen_perm_golden.py`: the two
//! exact-enumeration fixtures are RNG-independent and are compared map for map
//! (`tests/perm_oracle.rs::g5_exact_enumeration_matches_mne`); the Monte Carlo
//! fixture is compared statistically
//! (`::g6_monte_carlo_matches_mne_statistically`). Split, batch and thread
//! determinism have no external oracle and are checked against the serial run
//! (`::g7_split_merge_is_deterministic`,
//! `::g12_threaded_driver_matches_serial_bitwise`).

use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};

use commonstats::accum::Mergeable;
use commonstats::dist::ContinuousCdf;
use commonstats::dist::continuous::StudentT;
use commonstats::linalg::{cholesky, solve_lower, solve_lower_t};
use commonstats::resample::{draw_permutation, draw_sign_flips, p_fwe, sign_flip_draws};
use commonstats::{StatError, p_adjust_bh};

use crate::bca::{f_z, patterns_setup, searchlight_setup, signed_t_z};
use crate::domain::Domain;
use crate::error::NeuroError;
use crate::layout::Layout;
use crate::store::{
    SPAN_TOL, Store, dot, norm, nuisance_basis, orthonormalise, residualise, row_mean_direction,
};
use crate::tfce::{Tail, TfceParams, TfceWorkspace, tfce_tail_into};

/// Draws per batch that [`PermOpts::new`] sets.
const DEFAULT_BATCH: usize = 8;

/// Settings of a permutation run. Every convention is stated by the caller:
/// there is no default tail, weighting, seed, or choice of running TFCE.
#[derive(Clone, Copy)]
pub struct PermOpts<'a> {
    /// TFCE settings, applied to the statistic map of every draw; `None` skips
    /// the TFCE stage, so the run gives the voxel FWE and FDR maps only.
    pub params: Option<TfceParams>,
    /// Which sign of the statistic counts as evidence (see [`Tail`] and
    /// [`Inference`]).
    pub tail: Tail,
    /// Run seed. Draw `b ≥ 1` is a pure function of `(seed, b)`.
    pub seed: u64,
    /// Draw budget `≥ 1`, the identity draw included, at most `u32::MAX`.
    /// With sign flips, all `2^n` patterns are enumerated when
    /// `2^n ≤ n_perm`, and the run then has `2^n` draws.
    pub n_perm: u64,
    /// Batch size `K ≥ 1`: how many draws share one pass over the store. It
    /// changes speed and memory (`K` statistic maps per thread), never a
    /// result.
    pub batch: usize,
    /// A null to continue, from the `null` field of an earlier
    /// [`Inference`] of the same test; `None` for a fresh run. `n_perm`
    /// is then the new total: only the draws from the stored count up to
    /// `n_perm` are run. The rules are on [`NullState`].
    pub extend: Option<&'a NullState>,
    /// Says whether to stop (`true`); `None` for a run that cannot be
    /// stopped. It is called before each batch of draws, on the thread that
    /// runs the batch, and during the set-up of [`PermProblem::bca_patterns`]
    /// (before each tile of 256 nodes, twice over the nodes) and
    /// [`PermProblem::bca_searchlight`] (before each centre). At the first
    /// `true` the call returns [`NeuroError::Cancelled`]. It never changes
    /// the result of a run that is not stopped.
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
    /// A counter the run adds its finished draws to, after each batch, for a
    /// progress display; `None` for no count. Several runs may share one
    /// counter. It never changes a result.
    pub progress: Option<&'a AtomicUsize>,
    /// The store's last basis vector is the row mean, appended by
    /// [`with_row_mean`](crate::store::with_row_mean): the row mean is one
    /// more nuisance term, and the residual that is shuffled is taken against
    /// the basis without it, so the draws are those of the model without the
    /// row mean (see [`PermProblem::ols`]). Read by [`PermProblem::ols`] with
    /// a tested column and by [`PermProblem::gls`]; the other constructors
    /// return [`NeuroError::InvalidParams`] when it is set. A null continues
    /// only a run with the same value.
    pub mean_last: bool,
}

impl PermOpts<'_> {
    /// Options for a fresh run with the default batch size (8 draws).
    /// `params`: `None` runs no TFCE.
    pub fn new(params: Option<TfceParams>, tail: Tail, seed: u64, n_perm: u64) -> Self {
        Self {
            params,
            tail,
            seed,
            n_perm,
            batch: DEFAULT_BATCH,
            extend: None,
            cancel: None,
            progress: None,
            mean_last: false,
        }
    }
}

/// [`NeuroError::Cancelled`] when `cancel` ([`PermOpts::cancel`]) says stop.
pub(crate) fn check_cancel(cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<(), NeuroError> {
    if cancel.is_some_and(|stop| stop()) {
        return Err(NeuroError::Cancelled);
    }
    Ok(())
}

/// Maps a CommonStats error to [`NeuroError`]: `MismatchedLengths` keeps its
/// two lengths (`a` is the expected one in every call here), every other
/// failure (`NotPositiveDefinite`, `DomainError`, ...) is `InvalidParams`.
pub(crate) fn stat_err(e: StatError) -> NeuroError {
    match e {
        StatError::MismatchedLengths { a, b } => NeuroError::MismatchedLengths {
            expected: a,
            got: b,
        },
        _ => NeuroError::InvalidParams,
    }
}

/// The model behind a null, recorded in [`NullState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Engine {
    /// The linear model of [`PermProblem::ols`], statistic t.
    Ols {
        /// [`PermOpts::mean_last`] of the run.
        mean_last: bool,
    },
    /// The GLS t map of [`PermProblem::gls`] with [`Kernel::Gls`] at `lam`.
    Gls {
        /// The `λ` of `G + λI`.
        lam: f64,
        /// [`PermOpts::mean_last`] of the run.
        mean_last: bool,
    },
    /// The ridge t map of [`PermProblem::gls`] with [`Kernel::Ridge`] at
    /// `lam`.
    Ridge {
        /// The `λ` of `G + λI`.
        lam: f64,
        /// [`PermOpts::mean_last`] of the run.
        mean_last: bool,
    },
    /// The shared-patterns t map of [`PermProblem::bca_patterns`] at `lam`.
    BcaPatterns {
        /// The `λ` of the weights `e / (e + λ)`.
        lam: f64,
    },
    /// The centre map of [`PermProblem::bca_searchlight`].
    BcaSearchlight {
        /// Components per sphere.
        n_comp: usize,
        /// Centres every `stride` voxels per axis.
        stride: usize,
        /// Sphere radius in world units.
        radius_mm: f64,
    },
}

/// Which statistic [`PermProblem::gls`] computes from `M = (G + λI)⁻¹`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// `r_j = z'M d_j / (sqrt(z'M z) · sqrt(d_j'M d_j))`: the correlation of
    /// `z` and `d_j` in the inner product of `M`.
    Gls,
    /// `r_j = z'M d_j / (‖z‖ · ‖M d_j‖)`: the correlation of `z` with
    /// `M d_j`.
    Ridge,
}

/// The engine-specific part of a [`PermProblem`]: how the coefficient block
/// of a draw is made and how a node's dot products become a statistic.
#[derive(Debug, Clone)]
enum Blocks {
    /// The intercept is tested, rows sign-flipped. `w`: the design block
    /// `[intercept column, Q]`, row-major `n × p` with orthonormal columns.
    /// `exact`: every sign pattern is enumerated. `dof = n − q − 1`.
    Flip { w: Vec<f64>, exact: bool, dof: f64 },
    /// A regressor is tested, its residual shuffled. `e`: the tested column
    /// residualised against `Q` and scaled to unit norm. `weight`: `None`
    /// for OLS (`M = I`), the GLS or ridge weighting otherwise.
    /// `dof = n − q − 1`. `mean_last`: [`PermOpts::mean_last`], `e` then
    /// residualised against the basis without its last vector.
    Shuffle {
        e: Vec<f64>,
        weight: Option<Weight>,
        dof: f64,
        mean_last: bool,
    },
    /// Shared patterns of [`PermProblem::bca_patterns`]. `e` as for
    /// `Shuffle`. `u`: the eigenvectors of the pattern Gram matrix,
    /// column-major `n × n`; `h`: their weights `e_k / (e_k + λ)`;
    /// `inv_den`: per node `1 / (n_v · sqrt(Σ_k h_k P_kv²))`, 0 for a
    /// degenerate node. `dof = n − q − 2`, or `n − q − 1` when the row mean
    /// is not projected out.
    Patterns {
        e: Vec<f64>,
        u: Vec<f64>,
        h: Vec<f64>,
        inv_den: Vec<f64>,
        lam: f64,
        dof: f64,
    },
    /// The centre map of [`PermProblem::bca_searchlight`]. `e` as for
    /// `Shuffle`. `g`: the row-mean direction (unit norm, or zero when not
    /// projected). `u`: per centre `n_comp` rows of `n` values (zero rows
    /// for missing components); `inv_s`: per store node `1 / s_v`.
    /// `dof = n − q − 1 − n_comp` (`n − q − n_comp` with the row mean not
    /// projected out): the denominator df of the F.
    Searchlight {
        e: Vec<f64>,
        g: Vec<f64>,
        u: Vec<f64>,
        inv_s: Vec<f64>,
        n_comp: usize,
        stride: usize,
        radius_mm: f64,
        dof: f64,
    },
}

/// The weighting `M = (G + λI)⁻¹` of a GLS or ridge map. `chol`: lower
/// Cholesky factor `L` of `G + λI`, column-major `n × n`
/// (`commonstats::linalg::cholesky`). `den`: per node, `‖L⁻¹ d_j‖` (GLS) or
/// `‖L'⁻¹ L⁻¹ d_j‖` (ridge), 0 for a node the store zeroed.
#[derive(Debug, Clone)]
struct Weight {
    chol: Vec<f64>,
    den: Vec<f64>,
    kernel: Kernel,
    lam: f64,
}

/// Everything fixed across draws: the store, the domain, the TFCE settings
/// (if TFCE runs), the tail, the draws to run, the null being continued (if
/// any), and the observed statistic and TFCE maps (draw 0, computed once at
/// construction; the TFCE map is empty without TFCE), and for the BCA
/// searchlight the observed per-voxel `local_z`.
#[derive(Clone)]
pub struct PermProblem<'a> {
    domain: &'a Domain,
    store: &'a Store,
    params: Option<TfceParams>,
    tail: Tail,
    seed: u64,
    batch: usize,
    p: usize,
    blocks: Blocks,
    draws: Range<u64>,
    prior: Option<&'a NullState>,
    cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
    progress: Option<&'a AtomicUsize>,
    stat_obs: Vec<f64>,
    tfce_obs: Vec<f64>,
    local_z: Vec<f64>,
}

impl<'a> PermProblem<'a> {
    /// The OLS engine: one linear model per node with the same design,
    /// `brain ~ tested + confounds + intercept`, statistic t of `tested`; or
    /// with `tested = None` the model `brain ~ intercept + confounds`,
    /// statistic t of the intercept.
    ///
    /// Statistic with `tested` given: with `Q` the store's nuisance basis
    /// (intercept and confounds), `d_j` the node's store column (residualised
    /// against `Q`, unit norm) and `z_b` the draw's residualised tested column,
    /// `b_j = z_b'd_j / ‖z_b‖` and `t_j = b_j · sqrt((n − q − 1) / (1 − b_j²))`.
    /// `z_b ⟂ Q`, so this is the t of `z_b` in the fit of the raw data on
    /// `[z_b, Q]` (Frisch–Waugh–Lovell); for draw 0 it is the ordinary OLS t.
    /// It is the statistic of [`PermProblem::gls`] with `M = I`, the limit
    /// `λ → ∞` of both its kernels.
    ///
    /// Statistic with `tested = None`: with `x` the intercept column
    /// (residualised against `Q`, unit norm) and `R` the draw's sign flip,
    /// `b = (R x)' d`, `a² = Σ ((R Q)' d)²`, `rss = 1 − b² − a²` and
    /// `t = b · sqrt((n − q − 1) / rss)`: the t of the full model fitted to
    /// the nuisance-residualised data with the design rows flipped. Without
    /// confounds it is the one-sample t, `mean / sqrt(var / n)` with
    /// `ddof = 1`. nilearn 0.14.1 `t_score_with_covars_and_normalized_design`
    /// has the same formula.
    ///
    /// Degenerate cases: a node with `1 − b_j² ≤ 4ε · (n − q − 1)` (or
    /// `rss ≤ 4ε · (n − q − 1)`; ε = f64 epsilon: no residual variance is
    /// left to rounding) is a perfect fit, the strongest evidence, and gets
    /// `t = ±∞` by the sign of `b`; a sign-flip node with `b = 0` there gets
    /// `t = 0`. A node the store zeroed gets `t = 0`. A draw whose shuffled
    /// residual lies in the span of `Q` (`‖z_b‖ ≤ 1e-10 ‖e‖`, the store's
    /// span tolerance; a binary behaviour and a binary confound can do that)
    /// is a failed draw: its map is NaN, it is counted in
    /// [`NullState::failed`] and it counts as extreme in every p, as in
    /// CommonStats `Ols`.
    ///
    /// Draws: with `tested` given, the behaviour residual is shuffled and
    /// the brain data stay fixed: `e = (I − Q Q') tested`, draw `b` takes
    /// `z_b = (I − Q Q') π_b(e)`, `z_b[i] = e[π_b[i]]`, with `π_b` from
    /// `commonstats::resample::draw_permutation`; the Smith method of
    /// Winkler et al. (2014, NeuroImage 92:381), the scheme of
    /// [`PermProblem::gls`]. With `tested = None` the rows are sign-flipped by
    /// `commonstats::resample::draw_sign_flips`, or every one of the `2^n`
    /// patterns is enumerated when `2^n ≤ opts.n_perm`
    /// (`commonstats::resample::sign_flip_draws`)
    /// (draw `k` then flips subject `i` when bit `i` of `k` is set). Draw 0
    /// is the identity in each case.
    ///
    /// Row mean as a nuisance term ([`PermOpts::mean_last`], a tested column
    /// only): the store is built on [`with_row_mean`](crate::store::with_row_mean),
    /// so `Q = [Q₀, g]` with `Q₀` the basis of the intercept and confounds and
    /// `g` the row mean residualised against `Q₀` at unit norm, and `q` counts
    /// `g`. The shuffled residual is `e = (I − Q₀ Q₀') tested`, the one of the
    /// model without the row mean, and draw `b` takes `z_b = (I − Q Q') π_b(e)
    /// = (I − g g')(I − Q₀ Q₀') π_b(e)`. So the draws are those of the run
    /// without the row mean for the same seed and subjects, projected off `g`,
    /// and draw 0 is the t of `tested` in the fit with the row mean as one
    /// more column. Checked per draw against direct fits
    /// (`tests/ols_oracle.rs::mean_last_draws_match_per_draw_fits`).
    ///
    /// Checked to `rel 1e-9` against one normal-equations fit per node and
    /// draw (`tests/ols_oracle.rs::o3_draw_statistics_match_per_draw_fits`);
    /// on one node, to `rel 1e-12` with the same p, against CommonStats
    /// `Ols::test` with `Method::Permutation`
    /// (`tests/ols_oracle.rs::ols_one_node_matches_commonstats_ols_permutation`);
    /// and, for the one-sample case, against MNE-Python
    /// (`tests/perm_oracle.rs::g5_exact_enumeration_matches_mne`).
    ///
    /// `store`: built with `nuisance_basis(confounds, n, tested.is_some())`,
    /// so that the intercept is a nuisance term exactly when a regressor is
    /// tested. `tested`: one value per subject, `len == store.n()`.
    ///
    /// Errors: [`NeuroError::InvalidParams`] if `opts.n_perm` is 0 or above
    /// `u32::MAX`, `opts.batch == 0`, `opts.params` is `Some` and invalid,
    /// `opts.extend` holds a null this run cannot continue (see
    /// [`NullState`]), or `opts.mean_last` is set with `tested = None` or an
    /// empty basis;
    /// [`NeuroError::MismatchedLengths`] if `store.n_nodes()` differs from
    /// `domain.n_nodes()` or `tested.len()` from `store.n()`;
    /// [`NeuroError::TooFewSubjects`] if `n − q − 1 < 1`;
    /// [`NeuroError::NonFiniteStat`] if `tested` holds a NaN or ±∞;
    /// [`NeuroError::DegenerateDesign`] if the tested column is in the span
    /// of the nuisance basis (norm after residualising at most `1e-10` of the
    /// norm before); with `opts.mean_last` the basis holds `g`.
    pub fn ols(
        domain: &'a Domain,
        store: &'a Store,
        tested: Option<&[f64]>,
        opts: &PermOpts<'a>,
    ) -> Result<Self, NeuroError> {
        check_run(domain.n_nodes(), store, opts)?;
        let (n, q) = (store.n(), store.q());
        if let Some(t) = tested {
            if t.len() != n {
                return Err(NeuroError::MismatchedLengths {
                    expected: n,
                    got: t.len(),
                });
            }
        }
        if n < q + 2 {
            return Err(NeuroError::TooFewSubjects);
        }
        if opts.mean_last && tested.is_none() {
            return Err(NeuroError::InvalidParams);
        }
        let x = match tested {
            Some(t) => shuffled_residual(t, store, opts.mean_last)?,
            None => {
                let mut x = alloc::vec![1.0f64; n];
                if !orthonormalise(&mut x, store.basis())? {
                    return Err(NeuroError::DegenerateDesign);
                }
                x
            }
        };
        let dof = (n - q - 1) as f64;
        if tested.is_some() {
            let blocks = Blocks::Shuffle {
                e: x,
                weight: None,
                dof,
                mean_last: opts.mean_last,
            };
            return Self::start(domain, store, opts, 1, blocks, opts.n_perm);
        }
        let p = q + 1;
        let mut w = alloc::vec![0.0f64; n * p];
        for (i, row) in w.chunks_exact_mut(p).enumerate() {
            row[0] = x[i];
            for (k, slot) in row[1..].iter_mut().enumerate() {
                *slot = store.basis()[k * n + i];
            }
        }
        let (b, exact) = sign_flip_draws(n, opts.n_perm);
        // An enumerated draw id is a bit pattern, not a seeded draw: such a
        // run cannot continue a Monte Carlo null.
        if exact && opts.extend.is_some() {
            return Err(NeuroError::InvalidParams);
        }
        let blocks = Blocks::Flip { w, exact, dof };
        Self::start(domain, store, opts, p, blocks, b)
    }

    /// The GLS and ridge engine: per node a t map of `tested` that weights
    /// the subjects by their whole-brain similarity, through
    /// `M = (G + λI)⁻¹` with `G = D D'` the subject Gram matrix of the store.
    ///
    /// Statistic: with `Q` the store's nuisance basis (intercept and
    /// confounds), `d_j` the node's store column (residualised against `Q`,
    /// unit norm) and `z` the draw's residualised tested column,
    /// [`Kernel::Gls`] takes `r_j = z'M d_j / (sqrt(z'M z) · sqrt(d_j'M d_j))`
    /// and [`Kernel::Ridge`] `r_j = z'M d_j / (‖z‖ · ‖M d_j‖)`; both report
    /// `t_j = r_j · sqrt(df / (1 − r_j²))`, `df = n − q − 1` (`n − 2` without
    /// confounds). Every store column is orthogonal to `Q`, so `G Q = 0`,
    /// `M Q = Q / λ`, and `M` maps the complement of `Q` to itself: `M z` and
    /// `M d_j` stay orthogonal to the confounds and the intercept. With
    /// `L L' = G + λI`, `z'M d_j = (L⁻¹ z)'(L⁻¹ d_j)`, so the statistic needs
    /// two triangular solves per draw and one product with the store per
    /// batch. Without confounds, `sqrt(n − 1) · r_j` of [`Kernel::Gls`] is
    /// OSCA's `--moa` Wald Z `b / se` with `cov(y) = κ (G + λI)`,
    /// `κ = z'M z / (n − 1)` (Couvy-Duchesne et al. 2022; Zhang et al. 2019).
    ///
    /// Draws: the behaviour residual is shuffled, `e = (I − Q Q') tested`;
    /// draw `b` takes `z_b = (I − Q Q') π_b(e)`, `z_b[i] = e[π_b[i]]`, with
    /// `π_b` from `commonstats::resample::draw_permutation` (draw 0 the
    /// identity): the scheme and the shuffles of [`PermProblem::ols`] for the
    /// same seed and subjects, [`PermOpts::mean_last`] included: with it the
    /// store columns, and so `G`, are residualised against the row mean too.
    ///
    /// Degenerate cases: a node the store zeroed (`d_j = 0`) gets `t = 0`
    /// in every draw. A node with `1 − r_j² ≤ 4ε · df` is a perfect fit and
    /// gets `t = ±∞` by the sign of `r`, the rule of [`PermProblem::ols`]. A
    /// draw whose shuffled behaviour lies in the span of `Q`
    /// (`‖z_b‖ ≤ 1e-10 ‖e‖`, the store's span tolerance; a binary behaviour
    /// and a binary confound can do that) is a failed draw: its map is NaN,
    /// counted in
    /// [`NullState::failed`] and extreme in every p.
    ///
    /// `store`: built with `nuisance_basis(confounds, n, true)`, the
    /// intercept a nuisance term. `gram`: `store.gram()` of this very store,
    /// row-major `n × n`, symmetric; only its upper triangle (`gram[i·n + j]`,
    /// `j ≥ i`) is read; a caller that
    /// keeps it can pass it to several calls. `tested`: one value per
    /// subject, `len == n`. `lam`: the `λ`, finite and `> 0`; there is no
    /// default here. `opts` as for [`PermProblem::ols`].
    ///
    /// Checked against a dense computation with `M` inverted by
    /// Gauss–Jordan, per draw, rel 1e-10
    /// (`tests/gls_oracle.rs::gls_and_ridge_t_match_dense_per_draw`), and
    /// against OSCA's `b / se` written out
    /// (`tests/gls_oracle.rs::osca_identity_without_confounds`).
    ///
    /// Errors: [`NeuroError::InvalidParams`] if `lam` is not finite or
    /// `≤ 0`, `G + λI` is not positive definite in floating point (a `gram`
    /// that is not a Gram matrix), or as for [`PermProblem::ols`] (`opts`);
    /// [`NeuroError::MismatchedLengths`] if `gram.len() != n²`,
    /// `tested.len() != n` or `store.n_nodes() != domain.n_nodes()`;
    /// [`NeuroError::NonFiniteStat`] if `gram` or `tested` holds a NaN or
    /// ±∞; [`NeuroError::TooFewSubjects`] if `n − q − 1 < 1`;
    /// [`NeuroError::DegenerateDesign`] if `tested` is in the span of `Q`,
    /// `g` included with `opts.mean_last`.
    pub fn gls(
        domain: &'a Domain,
        store: &'a Store,
        gram: &[f64],
        tested: &[f64],
        lam: f64,
        kernel: Kernel,
        opts: &PermOpts<'a>,
    ) -> Result<Self, NeuroError> {
        check_run(domain.n_nodes(), store, opts)?;
        let (n, q) = (store.n(), store.q());
        if !(lam.is_finite() && lam > 0.0) {
            return Err(NeuroError::InvalidParams);
        }
        if tested.len() != n {
            return Err(NeuroError::MismatchedLengths {
                expected: n,
                got: tested.len(),
            });
        }
        if gram.len() != n * n {
            return Err(NeuroError::MismatchedLengths {
                expected: n * n,
                got: gram.len(),
            });
        }
        if gram.iter().any(|x| !x.is_finite()) {
            return Err(NeuroError::NonFiniteStat);
        }
        if n < q + 2 {
            return Err(NeuroError::TooFewSubjects);
        }
        let e = shuffled_residual(tested, store, opts.mean_last)?;
        let mut chol = gram.to_vec();
        for i in 0..n {
            chol[i * n + i] += lam;
        }
        cholesky(&mut chol, n).map_err(stat_err)?;
        // s_j = sqrt(d_j' M d_j) = ‖L⁻¹ d_j‖ (GLS) or ‖M d_j‖ = ‖L'⁻¹ L⁻¹ d_j‖
        // (ridge); a zeroed column stays exactly 0.
        let mut x = alloc::vec![0.0f64; n];
        let den = store
            .as_slice()
            .chunks_exact(n)
            .map(|d| {
                x.copy_from_slice(d);
                solve_lower(&chol, n, &mut x).expect("factor and vector have length n");
                if kernel == Kernel::Ridge {
                    solve_lower_t(&chol, n, &mut x).expect("factor and vector have length n");
                }
                norm(&x)
            })
            .collect();
        let blocks = Blocks::Shuffle {
            e,
            weight: Some(Weight {
                chol,
                den,
                kernel,
                lam,
            }),
            dof: (n - q - 1) as f64,
            mean_last: opts.mean_last,
        };
        Self::start(domain, store, opts, 1, blocks, opts.n_perm)
    }

    /// Shared patterns, the second test of BCA: per node the correlation of
    /// the behaviour with the node's data in the inner product of the
    /// brain-wide shared patterns, beyond the whole-brain shift.
    ///
    /// Statistic: `d_v` the node's store column (residualised against the
    /// nuisance basis `Q`, unit norm), `g` the row mean residualised against
    /// `Q` at unit norm, `d̃_v = (d_v − g g'd_v) / n_v` with
    /// `n_v = ‖d_v − g g'd_v‖`, and `G = Σ_v d̃_v d̃_v' = U diag(e) U'` (every
    /// component, no cut), weights `h_k = e_k / (e_k + λ)`. With `a = U'z_b`
    /// and `P = U'd̃`,
    /// `r_v = Σ_k h_k a_k P_kv / sqrt(Σ_k h_k a_k² · Σ_k h_k P_kv²)`: the
    /// correlation of `z_b` and `d̃_v` in the inner product of
    /// `G (G + λI)⁻¹ = U diag(h) U'`. The map is
    /// `t_v = r_v · sqrt(dof / (1 − r_v²))` with `dof = n − q − 2` (the row
    /// mean is one more fitted column). The per-draw statistic is
    /// `Σ_v r_v² / (1 − r_v²) = Σ_v t_v² / dof`, kept in
    /// [`NullState::sum_t`]; `max_t` holds the usual maximum of the tested
    /// `t` quantity.
    ///
    /// Draws: those of [`PermProblem::ols`] with a tested regressor, for the
    /// same seed and rows.
    ///
    /// Degenerate cases: a node whose column is zero or lies along `g`
    /// (`n_v ≤ 1e-10`) gets `t = 0` in every draw. A node with
    /// `1 − r_v² ≤ 4ε · dof` gets `t = ±∞` by the sign of `r`, and a draw
    /// whose shuffled behaviour lies in the span of `Q` is a failed draw
    /// (NaN map, NaN sum), as for [`PermProblem::ols`]. Row means that carry
    /// no direction beyond `Q` are not projected out and `dof = n − q − 1`:
    /// those whose residual against `Q` is at most `1e-10` of
    /// `max(‖row_mean‖, data_scale)` (rows each centred or z-scored, whose
    /// means are rounding noise; or row means that are a combination of the
    /// intercept and confounds). The map is then the same correlation with
    /// `d̃_v = d_v`.
    ///
    /// `store`: built with `nuisance_basis(confounds, n, true)`. `row_mean`:
    /// each used row's mean over all nodes of the raw data, `len == n`.
    /// `data_scale`: the largest norm of a raw data column over the used rows
    /// (`max_v ‖y_v‖`), the scale against which the row means are judged,
    /// finite and `≥ 0`. `tested`: one value per subject, `len == n`. `lam`:
    /// the `λ`, finite and `> 0`. `opts.params` must be `None` (no TFCE).
    ///
    /// Checked against NumPy's `eigh` route (map to rel 1e-10, `dof`, the sum
    /// of draw 0) in `tests/bca_oracle.rs::patterns_matches_numpy`; the row
    /// means left in, against a dense `G (G + λI)⁻¹` route, in
    /// `::equal_row_means_are_a_degenerate_design`.
    ///
    /// Errors: [`NeuroError::InvalidParams`] if `lam` is not finite and
    /// `> 0`, `data_scale` is negative, `opts.params` is `Some`, the
    /// eigendecomposition fails, or as for [`PermProblem::ols`] (`opts`);
    /// [`NeuroError::MismatchedLengths`] if `row_mean` or `tested` is not `n`
    /// long, or `store.n_nodes() != domain.n_nodes()`;
    /// [`NeuroError::NonFiniteStat`] if `row_mean`, `data_scale` or `tested`
    /// holds a NaN or ±∞; [`NeuroError::TooFewSubjects`] if `n < q + 3`;
    /// [`NeuroError::DegenerateDesign`] if `tested` is in the span of `Q`;
    /// [`NeuroError::Cancelled`] when `opts.cancel` says stop.
    pub fn bca_patterns(
        domain: &'a Domain,
        store: &'a Store,
        row_mean: &[f64],
        data_scale: f64,
        tested: &[f64],
        lam: f64,
        opts: &PermOpts<'a>,
    ) -> Result<Self, NeuroError> {
        check_run(domain.n_nodes(), store, opts)?;
        let (n, q) = (store.n(), store.q());
        if !(lam.is_finite() && lam > 0.0)
            || data_scale < 0.0
            || opts.params.is_some()
            || opts.mean_last
        {
            return Err(NeuroError::InvalidParams);
        }
        for x in [row_mean, tested] {
            if x.len() != n {
                return Err(NeuroError::MismatchedLengths {
                    expected: n,
                    got: x.len(),
                });
            }
        }
        if !data_scale.is_finite() || row_mean.iter().any(|x| !x.is_finite()) {
            return Err(NeuroError::NonFiniteStat);
        }
        if n < q + 3 {
            return Err(NeuroError::TooFewSubjects);
        }
        let mut e = tested.to_vec();
        if !orthonormalise(&mut e, store.basis())? {
            return Err(NeuroError::DegenerateDesign);
        }
        let (g, projected) = row_mean_direction(store.basis(), row_mean, data_scale);
        let (u, h, inv_den) = patterns_setup(store, &g, lam, opts.cancel)?;
        let blocks = Blocks::Patterns {
            e,
            u,
            h,
            inv_den,
            lam,
            dof: (n - q - 1 - usize::from(projected)) as f64,
        };
        Self::start(domain, store, opts, 1, blocks, opts.n_perm)
    }

    /// The local test of BCA: a searchlight over sphere centres on the data
    /// with the row mean projected out. The problem's domain is
    /// [`Layout::centre_domain`]: its maps have one value per centre.
    ///
    /// Statistic: `d_v` the node's store column (residualised against `Q`,
    /// unit norm), `g` the row mean residualised against `Q` at unit norm
    /// (as in [`PermProblem::bca_patterns`]), and the demeaned column
    /// `x_v = (d_v − (g'd_v) g) / s_v`, `s_v = ‖d_v − (g'd_v) g‖`. Per centre,
    /// `U_k` the top `n_comp` left singular vectors of the sphere's columns
    /// `X` (`n × m`; zero for a component whose eigenvalue is at most `1e-10`
    /// of the largest, or that a sphere of fewer than `n_comp` voxels does not
    /// have). Per draw, `ẑ_b` the shuffled behaviour (`z_b`, unit norm) with
    /// `g` projected out and renormalised, `R² = ‖U_k'ẑ_b‖²`, the in-sample
    /// R² of `ẑ_b` on the components (rows are centred: `X ⟂ 1`), and
    /// `F = (R² / k) / ((1 − R²) / df2)` with `k = n_comp` and
    /// `df2 = n − q − 1 − k` (`n − q − k` when the row mean is not projected
    /// out).
    /// The map is the one-sided normal z of the F upper tail p,
    /// `√2 · erfc_inv(2p)` (`p` that underflows gives `+∞`, `R² = 0` gives
    /// `−∞`). The map has no direction: `opts.tail` must be
    /// [`Tail::Positive`]. `opts.params` `Some` runs TFCE over the centre
    /// graph (per-draw statistic the max TFCE); `None` scores the map by its
    /// maximum.
    ///
    /// [`PermProblem::local_z`] gives, per voxel, the signed normal z of the
    /// t of `r_v = ẑ_0'x_v` with `df = n − q − 2` (`n − q − 1` without the
    /// projection): `t = r sqrt(df / (1 − r²))`, then
    /// [`crate::signed_t_z`].
    ///
    /// Draws: those of [`PermProblem::ols`] with a tested regressor, for the
    /// same seed and rows; `ẑ_b` is never stored, each draw's dot products
    /// with the components are sums over the subjects in row order.
    ///
    /// Degenerate cases: a voxel with `s_v ≤ 1e-10` (a zero store column, a
    /// column along `g`) has a zero column in every sphere and `local_z = 0`.
    /// A draw whose shuffled behaviour lies in the span of `Q`, or of `Q` and
    /// `g`, is a failed draw (NaN map), as for [`PermProblem::ols`].
    /// `Inference::q_fdr` is empty: the map is a normal z, not a t.
    /// `Inference::df` is `df2`.
    ///
    /// Memory: the components of every centre, `centres × n_comp × n` f64,
    /// kept for the run.
    ///
    /// `layout`: built from the same mask as the store. `store`: built with
    /// `nuisance_basis(confounds, n, true)`. `row_mean`, `data_scale`: as for
    /// [`PermProblem::bca_patterns`]. `tested`: one value per subject,
    /// `len == n`. `n_comp ≥ 1`, at most `n − q − 2` (`n − q − 1` without the
    /// projection) so that `df2 ≥ 1`.
    ///
    /// Checked against NumPy (centre map, TFCE and `local_z` to rel 1e-9) in
    /// `tests/bca_oracle.rs::searchlight_matches_numpy`; draws in
    /// `::searchlight_draw_is_the_observed_draw_of_the_shuffled_behaviour`.
    ///
    /// Errors: [`NeuroError::InvalidParams`] if `opts.tail` is not
    /// [`Tail::Positive`], `n_comp == 0`, `data_scale` is negative, or as for
    /// [`PermProblem::ols`] (`opts`); [`NeuroError::TooManyComponents`] if
    /// `n_comp` is above its maximum; [`NeuroError::MismatchedLengths`] if
    /// `store.n_nodes() != layout.n_nodes()`, or `row_mean` or `tested` is not
    /// `n` long; [`NeuroError::NonFiniteStat`] if `row_mean`, `data_scale` or
    /// `tested` holds a NaN or ±∞; [`NeuroError::TooFewSubjects`] if
    /// `n < q + 3`; [`NeuroError::DegenerateDesign`] if `tested` is in the
    /// span of `Q` and `g`; [`NeuroError::Cancelled`] when `opts.cancel` says
    /// stop.
    pub fn bca_searchlight(
        layout: &'a Layout,
        store: &'a Store,
        row_mean: &[f64],
        data_scale: f64,
        tested: &[f64],
        n_comp: usize,
        opts: &PermOpts<'a>,
    ) -> Result<Self, NeuroError> {
        check_run(layout.n_nodes(), store, opts)?;
        let (n, q) = (store.n(), store.q());
        if opts.tail != Tail::Positive || n_comp == 0 || data_scale < 0.0 || opts.mean_last {
            return Err(NeuroError::InvalidParams);
        }
        for x in [row_mean, tested] {
            if x.len() != n {
                return Err(NeuroError::MismatchedLengths {
                    expected: n,
                    got: x.len(),
                });
            }
        }
        if !data_scale.is_finite() || row_mean.iter().any(|x| !x.is_finite()) {
            return Err(NeuroError::NonFiniteStat);
        }
        if n < q + 3 {
            return Err(NeuroError::TooFewSubjects);
        }
        let mut e = tested.to_vec();
        if !orthonormalise(&mut e, store.basis())? {
            return Err(NeuroError::DegenerateDesign);
        }
        let (g, projected) = row_mean_direction(store.basis(), row_mean, data_scale);
        let max = n - q - 1 - usize::from(projected);
        if n_comp > max {
            return Err(NeuroError::TooManyComponents { max, got: n_comp });
        }
        // e has unit norm, so the span tolerance applies to its part off g.
        let c = dot(&e, &g);
        let off: f64 = e
            .iter()
            .zip(&g)
            .map(|(&x, &y)| (x - c * y) * (x - c * y))
            .sum();
        if libm::sqrt(off) <= SPAN_TOL {
            return Err(NeuroError::DegenerateDesign);
        }
        let (u, inv_s) = searchlight_setup(layout, store, &g, n_comp, opts.cancel)?;
        let blocks = Blocks::Searchlight {
            e,
            g,
            u,
            inv_s,
            n_comp,
            stride: layout.stride(),
            radius_mm: layout.radius_mm(),
            dof: (max - n_comp + 1) as f64,
        };
        Self::start(layout.centre_domain(), store, opts, 1, blocks, opts.n_perm)
    }

    /// The problem of `blocks` with `b` draws: the observed maps, then the
    /// null of `opts.extend` checked and continued, if any.
    fn start(
        domain: &'a Domain,
        store: &'a Store,
        opts: &PermOpts<'a>,
        p: usize,
        blocks: Blocks,
        b: u64,
    ) -> Result<Self, NeuroError> {
        let mut problem = Self {
            domain,
            store,
            params: opts.params,
            tail: opts.tail,
            seed: opts.seed,
            batch: opts.batch.min(b as usize),
            p,
            blocks,
            draws: 0..b,
            prior: None,
            cancel: opts.cancel,
            progress: opts.progress,
            stat_obs: Vec::new(),
            tfce_obs: Vec::new(),
            local_z: Vec::new(),
        };
        problem.observe()?;
        if let Some(state) = opts.extend {
            problem.resume(state)?;
        }
        Ok(problem)
    }

    /// Draw 0 through the kernel and, when TFCE runs, TFCE: the observed maps.
    fn observe(&mut self) -> Result<(), NeuroError> {
        let v = self.domain.n_nodes();
        let mut ws = PermWorkspace::sized(self, 1);
        fill_stats(self, 0..1, &mut ws);
        if let Some(params) = &self.params {
            let mut tfce_obs = alloc::vec![0.0f64; v];
            tfce_tail_into(
                self.domain,
                &ws.stat[..v],
                params,
                self.tail,
                &mut ws.ws,
                &mut tfce_obs,
            )?;
            self.tfce_obs = tfce_obs;
        }
        if let Blocks::Searchlight {
            inv_s, n_comp, dof, ..
        } = &self.blocks
        {
            // teacher: ẑ_0 lies off g, so ẑ_0'x_v = ẑ_0'd_v / s_v: the
            // correlation of the behaviour with the demeaned column, as a t
            // with df = df2 + k − 1, then its signed normal z.
            let n = self.n();
            let df = dof + (*n_comp - 1) as f64;
            let floor = 4.0 * f64::EPSILON * df;
            let z0 = &ws.zs[..n];
            let t: Vec<f64> = self
                .store
                .as_slice()
                .chunks_exact(n)
                .zip(inv_s)
                .map(|(d, &is)| finish_r(dot(z0, d) * is, df, floor))
                .collect();
            self.local_z = signed_t_z(&t, df).expect("df ≥ 1 and draw 0 never fails");
        }
        self.stat_obs = ws.stat;
        Ok(())
    }

    /// Continue `state`: check that it is a null of this very test with fewer
    /// draws than the budget, and start the run after its last draw.
    fn resume(&mut self, state: &'a NullState) -> Result<(), NeuroError> {
        let v = self.n_nodes();
        let b_old = state.max_t.len() as u64;
        let bits_equal = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        // The stored null `s` of a map with `v` nodes, observed `stat`, `tfce`.
        let fits =
            |s: &NullState, tail: Tail, v: usize, engine: Engine, stat: &[f64], tfce: &[f64]| {
                let tfce_fits = if self.params.is_some() {
                    s.max_tfce.len() as u64 == b_old
                        && s.exceed.len() == v
                        && s.exceed.iter().all(|&c| u64::from(c) <= b_old)
                        && bits_equal(&s.tfce_obs, tfce)
                } else {
                    s.max_tfce.is_empty() && s.exceed.is_empty() && s.tfce_obs.is_empty()
                };
                let sum_fits = if let Blocks::Patterns { .. } = self.blocks {
                    s.sum_t.len() as u64 == b_old
                } else {
                    s.sum_t.is_empty()
                };
                s.seed == self.seed
                    && s.params == self.params
                    && s.tail == tail
                    && s.n == self.n()
                    && s.n_nodes == v
                    && s.q == self.store.q()
                    && s.engine == engine
                    && s.max_t.len() as u64 == b_old
                    && bits_equal(&s.stat_obs, stat)
                    && tfce_fits
                    && sum_fits
            };
        let same = fits(
            state,
            self.tail,
            v,
            self.engine(),
            &self.stat_obs,
            &self.tfce_obs,
        );
        // Draw 0 is the observed data and never fails.
        if !same || b_old == 0 || b_old >= self.draws.end || state.failed >= b_old {
            return Err(NeuroError::InvalidParams);
        }
        self.draws.start = b_old;
        self.batch = self.batch.min((self.draws.end - b_old) as usize);
        self.prior = Some(state);
        Ok(())
    }

    fn engine(&self) -> Engine {
        match &self.blocks {
            Blocks::Flip { .. } => Engine::Ols { mean_last: false },
            Blocks::Shuffle {
                weight: None,
                mean_last,
                ..
            } => Engine::Ols {
                mean_last: *mean_last,
            },
            Blocks::Shuffle {
                weight: Some(w),
                mean_last,
                ..
            } => match w.kernel {
                Kernel::Gls => Engine::Gls {
                    lam: w.lam,
                    mean_last: *mean_last,
                },
                Kernel::Ridge => Engine::Ridge {
                    lam: w.lam,
                    mean_last: *mean_last,
                },
            },
            Blocks::Patterns { lam, .. } => Engine::BcaPatterns { lam: *lam },
            Blocks::Searchlight {
                n_comp,
                stride,
                radius_mm,
                ..
            } => Engine::BcaSearchlight {
                n_comp: *n_comp,
                stride: *stride,
                radius_mm: *radius_mm,
            },
        }
    }

    /// Residual degrees of freedom of the t: the `dof` of the engine
    /// (`n − q − 1`, or `n − q − 2` for shared patterns with the row mean
    /// projected out; the F's `df2` for the searchlight; at least 1 by
    /// construction).
    fn df(&self) -> usize {
        match self.blocks {
            Blocks::Flip { dof, .. }
            | Blocks::Shuffle { dof, .. }
            | Blocks::Patterns { dof, .. }
            | Blocks::Searchlight { dof, .. } => dof as usize,
        }
    }

    /// Observed statistic per node (draw 0), signed.
    pub fn stat_obs(&self) -> &[f64] {
        &self.stat_obs
    }

    /// Per voxel of the store, the signed normal z of the behaviour's
    /// correlation with the demeaned column, for a problem of
    /// [`PermProblem::bca_searchlight`] (`len ==` the store's node count; 0
    /// for a voxel with a zero column); empty for every other engine.
    pub fn local_z(&self) -> &[f64] {
        &self.local_z
    }

    /// Number of subjects `n`.
    pub fn n(&self) -> usize {
        self.store.n()
    }

    /// Number of nodes `V` of the domain: the length of every map (the
    /// centre count for [`PermProblem::bca_searchlight`]).
    pub fn n_nodes(&self) -> usize {
        self.domain.n_nodes()
    }

    /// The draws this run adds: `0..B`, or `B_old..B` when it continues a
    /// null of `B_old` draws. `B` is the budget `opts.n_perm`, or `2^n` when
    /// every sign pattern is enumerated.
    pub fn draws(&self) -> Range<u64> {
        self.draws.clone()
    }

    /// Batch size in use: `opts.batch`, capped at the number of draws.
    pub fn batch(&self) -> usize {
        self.batch
    }
}

/// Per-thread scratch for [`run_range`]: the row index, sign and shuffled
/// behaviour buffers (`n` each), the batch matrix (`n × K·p`), the dot products of one node
/// (`K·p`), `K` statistic maps, one TFCE map, and a [`TfceWorkspace`]. For
/// the BCA engines also `zs`: the batch's `K` projected behaviours
/// (searchlight, `n · K`, draw-major) or `U'z` of one draw (shared patterns,
/// `n`); empty for the other engines.
#[derive(Debug, Clone)]
pub struct PermWorkspace {
    perm: Vec<u32>,
    signs: Vec<f64>,
    z: Vec<f64>,
    batch: Vec<f64>,
    acc: Vec<f64>,
    stat: Vec<f64>,
    tfce: Vec<f64>,
    zs: Vec<f64>,
    failed: Vec<bool>,
    ws: TfceWorkspace,
}

impl PermWorkspace {
    /// Workspace for `problem`, sized by its batch.
    pub fn new(problem: &PermProblem<'_>) -> Self {
        Self::sized(problem, problem.batch)
    }

    fn sized(problem: &PermProblem<'_>, batch: usize) -> Self {
        let (n, v) = (problem.n(), problem.n_nodes());
        let width = batch * problem.p;
        let zs = match problem.blocks {
            Blocks::Patterns { .. } => n,
            Blocks::Searchlight { .. } => n * batch,
            _ => 0,
        };
        Self {
            perm: alloc::vec![0; n],
            signs: alloc::vec![1.0; n],
            z: alloc::vec![0.0; n],
            batch: alloc::vec![0.0; n * width],
            acc: alloc::vec![0.0; width],
            stat: alloc::vec![0.0; batch * v],
            tfce: alloc::vec![0.0; v],
            zs: alloc::vec![0.0; zs],
            failed: alloc::vec![false; batch],
            ws: TfceWorkspace::new(v),
        }
    }
}

/// The product kernel: for every node, the dot products of its store column
/// with the `width` columns of `batch` (row-major `n × width`), handed to
/// `finish` as `(node, dots)`. Each dot product is one sum over the subjects
/// in row order, so its value does not depend on `width` or on which thread
/// runs it; the inner loop runs across the columns, which is what lets the
/// compiler vectorise it without reordering any single sum.
fn product(store: &Store, batch: &[f64], acc: &mut [f64], mut finish: impl FnMut(usize, &[f64])) {
    let (n, width) = (store.n(), acc.len());
    let data = store.as_slice();
    for node in 0..store.n_nodes() {
        acc.fill(0.0);
        for (&d, row) in data[node * n..(node + 1) * n]
            .iter()
            .zip(batch.chunks_exact(width))
        {
            for (a, &x) in acc.iter_mut().zip(row) {
                *a += d * x;
            }
        }
        finish(node, acc);
    }
}

/// The residual `e` that the draws shuffle, at unit norm: `tested`
/// residualised against the store's basis, or with `mean_last` against the
/// basis without its last vector (the row mean), so the draws are those of
/// the model without the row mean; each draw is then projected off the whole
/// basis in [`draw_z`]. With `mean_last` the tested column must also lie off
/// the whole basis, since draw 0 is its residual against it.
///
/// Errors: [`NeuroError::DegenerateDesign`] if `tested` is in the span of
/// the basis; [`NeuroError::NonFiniteStat`] if it holds a NaN or ±∞.
fn shuffled_residual(
    tested: &[f64],
    store: &Store,
    mean_last: bool,
) -> Result<Vec<f64>, NeuroError> {
    let n = store.n();
    let basis = store.basis();
    let mut e = tested.to_vec();
    if mean_last {
        if basis.len() < n {
            return Err(NeuroError::InvalidParams);
        }
        if !orthonormalise(&mut e.clone(), basis)? {
            return Err(NeuroError::DegenerateDesign);
        }
        if !orthonormalise(&mut e, &basis[..basis.len() - n])? {
            return Err(NeuroError::DegenerateDesign);
        }
    } else if !orthonormalise(&mut e, basis)? {
        return Err(NeuroError::DegenerateDesign);
    }
    Ok(e)
}

/// The shuffled behaviour residual of `draw` into `z`: `z[i] = e[π[i]]` with
/// `π` from `commonstats::resample::draw_permutation(n, draw, seed)`, then
/// projected off `basis`. Returns `‖z‖`. `perm` and `z` are `n = e.len()`
/// long.
fn draw_z(e: &[f64], basis: &[f64], seed: u64, draw: u64, perm: &mut [u32], z: &mut [f64]) -> f64 {
    draw_permutation(e.len(), draw, seed, perm).expect("workspace sized for n rows");
    for (zi, &r) in z.iter_mut().zip(perm.iter()) {
        *zi = e[r as usize];
    }
    // The shuffled behaviour residual leaves the complement of Q and is
    // projected back, with a second pass as in `orthonormalise`, since z can
    // be nearly in the span of Q.
    residualise(z, basis);
    residualise(z, basis);
    norm(z)
}

/// The t of a correlation `r` with `dof` degrees of freedom,
/// `r · sqrt(dof / (1 − r²))`; `±∞` by the sign of `r` when
/// `1 − r² ≤ floor`, a perfect fit with no residual variance left to
/// rounding (the floor forces `|r| > 0`). NaN stays NaN.
fn finish_r(r: f64, dof: f64, floor: f64) -> f64 {
    let rss = 1.0 - r * r;
    if rss <= floor {
        libm::copysign(f64::INFINITY, r)
    } else {
        r * libm::sqrt(dof / rss)
    }
}

/// The per-draw statistic of shared patterns: `Σ_v t_v² / dof`, which
/// equals `Σ_v r_v² / (1 − r_v²)`. NaN if any `t` is NaN, `+∞` if any is
/// `±∞`.
fn patterns_sum(t: &[f64], dof: f64) -> f64 {
    t.iter().map(|&x| x * x).sum::<f64>() / dof
}

/// Draw budget, batch size and node count: the checks every engine shares.
/// `n_nodes`: the node count the store must have (the domain's, or the
/// layout's for [`PermProblem::bca_searchlight`], whose domain is over
/// centres).
fn check_run(n_nodes: usize, store: &Store, opts: &PermOpts<'_>) -> Result<(), NeuroError> {
    if opts.n_perm == 0 || opts.n_perm > u64::from(u32::MAX) || opts.batch == 0 {
        return Err(NeuroError::InvalidParams);
    }
    if store.n_nodes() != n_nodes {
        return Err(NeuroError::MismatchedLengths {
            expected: n_nodes,
            got: store.n_nodes(),
        });
    }
    Ok(())
}

/// Statistic maps of `draws` into `ws.stat`, map `j` at `[j · V, (j + 1) · V)`,
/// and `ws.failed[j]`: draw `j`'s z lies in the span of Q. A failed draw's map
/// is NaN at every node, the nodes the store zeroed included.
fn fill_stats(problem: &PermProblem<'_>, draws: Range<u64>, ws: &mut PermWorkspace) {
    let k = (draws.end - draws.start) as usize;
    let (n, p, v) = (problem.n(), problem.p, problem.n_nodes());
    let width = k * p;
    assert!(
        width <= ws.acc.len() && k * v <= ws.stat.len(),
        "more draws than the workspace's batch"
    );
    if k == 0 {
        return;
    }
    let batch = &mut ws.batch[..n * width];
    let stat = &mut ws.stat[..k * v];
    let failed = &mut ws.failed[..k];
    failed.fill(false);
    match &problem.blocks {
        Blocks::Flip { w, exact, dof } => {
            for (j, draw) in draws.enumerate() {
                draw_sign_flips(n, draw, problem.seed, *exact, &mut ws.signs)
                    .expect("sign buffer has length n and draw < 2^n when exact");
                let rows = batch.chunks_exact_mut(width);
                for ((row, src), &s) in rows.zip(w.chunks_exact(p)).zip(&ws.signs) {
                    for (slot, &x) in row[j * p..(j + 1) * p].iter_mut().zip(src) {
                        *slot = s * x;
                    }
                }
            }
            // No residual variance left to rounding: a perfect fit, `±∞` by
            // the sign of b. With b = 0 the flipped data lie in the span of
            // the confounds, so the node has no tested part and stays 0.
            let floor = 4.0 * f64::EPSILON * dof;
            product(problem.store, batch, &mut ws.acc[..width], |node, dots| {
                for (j, d) in dots.chunks_exact(p).enumerate() {
                    let b = d[0];
                    let mut ss = b * b;
                    for &a in &d[1..] {
                        ss += a * a;
                    }
                    let rss = 1.0 - ss;
                    stat[j * v + node] = if rss > floor {
                        b * libm::sqrt(dof / rss)
                    } else if b == 0.0 {
                        0.0
                    } else {
                        libm::copysign(f64::INFINITY, b)
                    };
                }
            });
        }
        Blocks::Shuffle { e, weight, dof, .. } => {
            let basis = problem.store.basis();
            let z = &mut ws.z;
            for (j, draw) in draws.enumerate() {
                let z_norm = draw_z(e, basis, problem.seed, draw, &mut ws.perm, z);
                failed[j] = z_norm <= SPAN_TOL;
                // Column j of the batch is w = z / ‖z‖ (OLS), M z / sqrt(z'M z)
                // (GLS) or M z / ‖z‖ (ridge), so that w'd_j / s_j = r_j with
                // s_j = 1 for OLS. z'M z is ‖L⁻¹ z‖², read between the two
                // solves. ‖e‖ = 1, so the span tolerance applies to ‖z‖
                // directly. A z in the span of Q has no t: the column is NaN,
                // so the draw's map is NaN, a failed draw.
                let scale = if failed[j] {
                    f64::NAN
                } else if let Some(w) = weight {
                    solve_lower(&w.chol, n, z).expect("factor and vector have length n");
                    let s = match w.kernel {
                        Kernel::Gls => norm(z),
                        Kernel::Ridge => z_norm,
                    };
                    solve_lower_t(&w.chol, n, z).expect("factor and vector have length n");
                    1.0 / s
                } else {
                    1.0 / z_norm
                };
                for (row, &w) in batch.chunks_exact_mut(width).zip(z.iter()) {
                    row[j] = scale * w;
                }
            }
            let floor = 4.0 * f64::EPSILON * dof;
            product(problem.store, batch, &mut ws.acc[..width], |node, dots| {
                let s = weight.as_ref().map_or(1.0, |w| w.den[node]);
                for (j, &d) in dots.iter().enumerate() {
                    stat[j * v + node] = if s == 0.0 {
                        0.0
                    } else {
                        finish_r(d / s, *dof, floor)
                    };
                }
            });
        }
        Blocks::Patterns {
            e,
            u,
            h,
            inv_den,
            dof,
            ..
        } => {
            let basis = problem.store.basis();
            let (z, a) = (&mut ws.z, &mut ws.zs);
            for (j, draw) in draws.enumerate() {
                let z_norm = draw_z(e, basis, problem.seed, draw, &mut ws.perm, z);
                // A z in the span of Q has no correlation: a failed draw.
                failed[j] = z_norm <= SPAN_TOL;
                if failed[j] {
                    for row in batch.chunks_exact_mut(width) {
                        row[j] = f64::NAN;
                    }
                    continue;
                }
                // teacher: with ẑ = z / ‖z‖ and a = U'ẑ, column j is
                // w = U diag(h) a / sqrt(Σ_k h_k a_k²), so that
                // w'd̃_v / sqrt(Σ_k h_k P_kv²) = r_v. w lies off g (U diag(h) U'
                // maps into the span of the d̃_v, all orthogonal to g), so
                // w'd̃_v = w'd_v / n_v and the store column needs only the
                // scale inv_den_v = 1 / (n_v · sqrt(Σ_k h_k P_kv²)).
                let mut ss = 0.0;
                for ((ak, uk), &hk) in a.iter_mut().zip(u.chunks_exact(n)).zip(h) {
                    let c = dot(uk, z) / z_norm;
                    ss += hk * c * c;
                    *ak = hk * c;
                }
                z.fill(0.0);
                for (&ak, uk) in a.iter().zip(u.chunks_exact(n)) {
                    for (zi, &x) in z.iter_mut().zip(uk) {
                        *zi += ak * x;
                    }
                }
                let scale = 1.0 / libm::sqrt(ss);
                for (row, &w) in batch.chunks_exact_mut(width).zip(z.iter()) {
                    row[j] = scale * w;
                }
            }
            let floor = 4.0 * f64::EPSILON * dof;
            product(problem.store, batch, &mut ws.acc[..width], |node, dots| {
                let s = inv_den[node];
                for (j, &d) in dots.iter().enumerate() {
                    stat[j * v + node] = if s == 0.0 {
                        0.0
                    } else {
                        finish_r(d * s, *dof, floor)
                    };
                }
            });
        }
        Blocks::Searchlight {
            e,
            g,
            u,
            n_comp,
            dof,
            ..
        } => {
            let basis = problem.store.basis();
            let zs = &mut ws.zs[..n * k];
            // teacher: ẑ_j = (ẑ − (ẑ'g) g) / ‖·‖ with ẑ = z_j / ‖z_j‖. A z in
            // the span of Q, or of Q and g, is a failed draw, its NaN reaches
            // every centre of its map.
            for (j, (z, draw)) in zs.chunks_exact_mut(n).zip(draws).enumerate() {
                let z_norm = draw_z(e, basis, problem.seed, draw, &mut ws.perm, z);
                let mut scale = 1.0 / z_norm;
                if z_norm > SPAN_TOL {
                    let c = dot(z, g) * scale;
                    for (x, &y) in z.iter_mut().zip(g) {
                        *x = *x * scale - c * y;
                    }
                    let off = norm(z);
                    scale = 1.0 / off;
                    failed[j] = off <= SPAN_TOL;
                } else {
                    failed[j] = true;
                }
                if failed[j] {
                    scale = f64::NAN;
                }
                for x in z.iter_mut() {
                    *x *= scale;
                }
            }
            // teacher: R² = ‖U_k'ẑ_j‖², each centre's U_k read once per
            // batch; every dot product is one sum over the subjects.
            for (c, uc) in u.chunks_exact(n_comp * n).enumerate() {
                for (j, z) in zs.chunks_exact(n).enumerate() {
                    let r2: f64 = uc
                        .chunks_exact(n)
                        .map(|row| {
                            let d = dot(row, z);
                            d * d
                        })
                        .sum();
                    stat[j * v + c] = f_z(r2, *n_comp, *dof);
                }
            }
        }
    }
    for (map, _) in stat
        .chunks_exact_mut(v.max(1))
        .zip(&*failed)
        .filter(|(_, f)| **f)
    {
        map.fill(f64::NAN);
    }
}

/// Statistic maps of the draws `draws`, without TFCE: the product and the
/// finishing step of the problem's engine (for [`PermProblem::ols`], the t
/// defined there). Returns `k = draws.len()` maps one after another: map `j`,
/// of draw `draws.start + j`, is `out[j · V .. (j + 1) · V]`. The bits of a
/// map do not depend on which other draws share the call. A failed draw's
/// map is NaN (see [`PermProblem::ols`]).
///
/// `draws`: at most [`PermProblem::batch`] draw ids. `ws`: built by
/// [`PermWorkspace::new`] for this `problem`.
///
/// Panics if `draws` holds more draws than the batch.
pub fn stat_batch<'w>(
    problem: &PermProblem<'_>,
    draws: Range<u64>,
    ws: &'w mut PermWorkspace,
) -> &'w [f64] {
    let k = (draws.end - draws.start) as usize;
    fill_stats(problem, draws, ws);
    &ws.stat[..k * problem.n_nodes()]
}

/// Mergeable null partial over a range of draws, in draw order: per draw the
/// maximum over nodes of the tested t quantity (`max_t`) and, when TFCE runs,
/// of the tested TFCE quantity (`max_tfce`); and per node the count of draws
/// whose tested TFCE quantity reached the observed one (`≥`, `exceed`); and
/// the number of failed draws (a NaN map; its `max_t` and `max_tfce` are NaN
/// and it adds 1 to every `exceed`); for [`PermProblem::bca_patterns`] also
/// the per-draw sum of [`NullState::sum_t`]. The tested quantities are those of
/// [`Inference`]. [`Mergeable::merge`] appends the other partial's maxima
/// after its own and adds counts, so merging the
/// partials of consecutive draw ranges in order gives the maxima in draw
/// order, and any such partition finalizes identically. Counts are `u32`,
/// which is why a run holds at most `u32::MAX` draws.
#[derive(Debug, Clone, PartialEq)]
pub struct NullPartial {
    max_t: Vec<f64>,
    max_tfce: Vec<f64>,
    sum_t: Vec<f64>,
    exceed: Vec<u32>,
    failed: u64,
}

impl NullPartial {
    /// The identity partial for `n_nodes` nodes: no draws, and `n_nodes` zero
    /// counts when `tfce` (the run has a TFCE stage), no counts otherwise.
    pub fn empty(n_nodes: usize, tfce: bool) -> Self {
        Self {
            max_t: Vec::new(),
            max_tfce: Vec::new(),
            sum_t: Vec::new(),
            exceed: if tfce {
                alloc::vec![0; n_nodes]
            } else {
                Vec::new()
            },
            failed: 0,
        }
    }
}

impl Mergeable for NullPartial {
    /// Panics if the count vectors differ in length (partials from different
    /// problems, or one with TFCE and one without).
    fn merge(&mut self, other: &Self) {
        assert_eq!(
            self.exceed.len(),
            other.exceed.len(),
            "NullPartial::merge: node count mismatch"
        );
        self.max_t.extend_from_slice(&other.max_t);
        self.max_tfce.extend_from_slice(&other.max_tfce);
        self.sum_t.extend_from_slice(&other.sum_t);
        for (a, &b) in self.exceed.iter_mut().zip(&other.exceed) {
            *a += b;
        }
        self.failed += other.failed;
    }
}

/// The tested quantity of a t value under `tail`: `t`, `−t` or `|t|`.
fn tested_t(t: f64, tail: Tail) -> f64 {
    match tail {
        Tail::Positive => t,
        Tail::Negative => -t,
        Tail::TwoSided => libm::fabs(t),
    }
}

/// The tested quantity of a TFCE value as [`tfce_tail_into`] returns it under
/// `tail`: the value itself for the one-sided tails (under [`Tail::Negative`]
/// it is already the TFCE of the negated map), `|tfce|` for
/// [`Tail::TwoSided`].
fn tested_tfce(tfce: f64, tail: Tail) -> f64 {
    if tail == Tail::TwoSided {
        libm::fabs(tfce)
    } else {
        tfce
    }
}

/// Run the draws `draws` and return their [`NullPartial`]. Per batch of
/// [`PermProblem::batch`] draws: the statistic maps ([`stat_batch`]), then
/// per draw the maximum over nodes of the tested t quantity (taken from
/// `f64::NEG_INFINITY`, so a one-sided map of negative values keeps its true
/// maximum; `0` when the domain has no node) and, with TFCE,
/// [`tfce_tail_into`], the maximum of the tested TFCE quantity and the
/// per-node `≥` count. A draw with no TFCE above `start` has TFCE null value
/// `0`. A failed draw (see [`PermProblem::ols`]; its map is NaN) has
/// `max_t` NaN and is counted in the partial's failed draws; with TFCE it
/// skips [`tfce_tail_into`], its `max_tfce` is NaN and every node's count
/// goes up by one, so it counts as extreme in every p. For
/// [`PermProblem::bca_patterns`] each draw also adds its
/// `Σ_v t_v² / dof` to the partial's sums (NaN for a failed draw). No
/// allocation inside the loop (after the workspace has grown to the
/// longest threshold grid seen). `draws` must lie within
/// [`PermProblem::draws`] (`debug_assert`); the caller splits that range
/// across threads as it likes.
///
/// # Errors
/// [`NeuroError::Cancelled`] when [`PermOpts::cancel`] says stop before a
/// batch; the draws already run are dropped.
pub fn run_range(
    problem: &PermProblem<'_>,
    draws: Range<u64>,
    ws: &mut PermWorkspace,
) -> Result<NullPartial, NeuroError> {
    debug_assert!(
        problem.draws.start <= draws.start && draws.end <= problem.draws.end,
        "draw range outside the problem's draws"
    );
    let v = problem.n_nodes();
    let tail = problem.tail;
    let params = problem.params.as_ref();
    let mut null = NullPartial::empty(v, params.is_some());
    let n_draws = draws.end.saturating_sub(draws.start) as usize;
    null.max_t.reserve(n_draws);
    if params.is_some() {
        null.max_tfce.reserve(n_draws);
    }
    let mut start = draws.start;
    while start < draws.end {
        check_cancel(problem.cancel)?;
        let end = draws.end.min(start + problem.batch as u64);
        fill_stats(problem, start..end, ws);
        for j in 0..(end - start) as usize {
            let stat = &ws.stat[j * v..(j + 1) * v];
            if let Blocks::Patterns { dof, .. } = problem.blocks {
                null.sum_t.push(patterns_sum(stat, dof));
            }
            Tally {
                params,
                failed: ws.failed[j],
            }
            .add(
                &mut null,
                problem.domain,
                stat,
                tail,
                &problem.tfce_obs,
                &mut ws.ws,
                &mut ws.tfce,
            );
        }
        if let Some(done) = problem.progress {
            done.fetch_add((end - start) as usize, Ordering::Relaxed);
        }
        start = end;
    }
    Ok(null)
}

/// One draw's entry in a [`NullPartial`]: the TFCE settings of the run and
/// whether the draw failed.
#[derive(Clone, Copy)]
struct Tally<'p> {
    params: Option<&'p TfceParams>,
    failed: bool,
}

impl Tally<'_> {
    /// Add the draw's map `stat` (over `domain`) to `null`: see [`run_range`].
    #[allow(clippy::too_many_arguments)]
    fn add(
        self,
        null: &mut NullPartial,
        domain: &Domain,
        stat: &[f64],
        tail: Tail,
        tfce_obs: &[f64],
        ws: &mut TfceWorkspace,
        tfce: &mut [f64],
    ) {
        // `f64::max` drops NaN, so a NaN node ends the fold with NaN. An
        // empty map has no node to carry the NaN of a failed draw.
        let max_t = if stat.is_empty() {
            if self.failed { f64::NAN } else { 0.0 }
        } else {
            stat.iter()
                .try_fold(f64::NEG_INFINITY, |m, &t| {
                    (!t.is_nan()).then(|| m.max(tested_t(t, tail)))
                })
                .unwrap_or(f64::NAN)
        };
        null.max_t.push(max_t);
        if max_t.is_nan() {
            null.failed += 1;
            if self.params.is_some() {
                null.max_tfce.push(f64::NAN);
                for cnt in &mut null.exceed {
                    *cnt += 1;
                }
            }
            return;
        }
        let Some(params) = self.params else {
            return;
        };
        tfce_tail_into(domain, stat, params, tail, ws, tfce)
            .expect("params validated; only a failed draw holds NaN");
        let mut max = 0.0f64;
        for ((&tb, &to), cnt) in tfce.iter().zip(tfce_obs).zip(&mut null.exceed) {
            let (tb, to) = (tested_tfce(tb, tail), tested_tfce(to, tail));
            if tb > max {
                max = tb;
            }
            if tb >= to {
                *cnt += 1;
            }
        }
        null.max_tfce.push(max);
    }
}

/// A finished null and what it was computed for: enough to check that a later
/// run continues the same test.
///
/// Continuing: pass the state in [`PermOpts::extend`] together with the same
/// data, design, seed, TFCE settings (or none) and tail, and a larger
/// `n_perm`. The run recomputes the observed maps, runs draws `B..n_perm`
/// only and appends them after the stored draws. The result equals, bit for
/// bit, one run with budget `n_perm`
/// (`tests/perm_oracle.rs::g14_extending_a_null_equals_one_run`).
///
/// The call fails with [`NeuroError::InvalidParams`] when
/// - `n_perm` is not larger than the stored `B`;
/// - the draws are sign flips and `2^n ≤ n_perm`: a budget that large
///   enumerates every pattern, an enumerated draw is not a seeded draw, and
///   an enumerated null is already complete;
/// - the recomputed observed statistic differs from `stat_obs` in any bit,
///   or (with TFCE) the observed TFCE map from `tfce_obs`, or `seed`,
///   `params` (`None` against `Some`, or any field, also one the weighting
///   does not use), `tail`, `n`, `n_nodes`, `q` or `engine` differ;
/// - the state is not a null at all: no draws; `failed ≥ B`; with TFCE,
///   `max_tfce` of another length than `max_t`, `exceed` of another length
///   than `V`, a count above `B`; without TFCE, a non-empty `max_tfce`,
///   `exceed` or `tfce_obs`; `sum_t` of another length than `max_t` for
///   [`Engine::BcaPatterns`], or not empty for another engine;
///
/// The crate does no I/O: a caller that stores a state writes these fields
/// and builds the struct again from them.
#[derive(Debug, Clone, PartialEq)]
pub struct NullState {
    /// Run seed.
    pub seed: u64,
    /// The voxel FWE null: per draw, in draw order (draw 0, the observed data,
    /// first), the maximum over nodes of the tested t quantity. Its length is
    /// `B`, the number of draws, identity included.
    pub max_t: Vec<f64>,
    /// The TFCE FWE null: per draw, in draw order, the maximum over nodes of
    /// the tested TFCE quantity; `len == B`. Empty without TFCE.
    pub max_tfce: Vec<f64>,
    /// The shared-patterns null of [`PermProblem::bca_patterns`]: per draw,
    /// in draw order, `Σ_v r_v² / (1 − r_v²) = Σ_v t_v² / dof`; `len == B`.
    /// NaN for a failed draw. Empty for every other engine.
    pub sum_t: Vec<f64>,
    /// Per node: number of draws whose tested TFCE quantity is `≥` the
    /// observed one, identity included; `len == V`. Empty without TFCE.
    pub exceed: Vec<u32>,
    /// Number of failed draws among `1..B`: draws whose shuffled behaviour
    /// lies in the span of the nuisance basis, so their map is NaN. Their
    /// entries of `max_t` and `max_tfce` are NaN and each counts as extreme
    /// in every p (as CommonStats `Ols`). Draw 0 never fails.
    pub failed: u64,
    /// Observed statistic per node, signed; `len == V`.
    pub stat_obs: Vec<f64>,
    /// TFCE of the observed statistic under `tail`, as [`tfce_tail_into`]
    /// returns it: signed for [`Tail::TwoSided`], the TFCE of the negated map
    /// for [`Tail::Negative`]; `len == V`. Empty without TFCE.
    pub tfce_obs: Vec<f64>,
    /// TFCE settings of the run; `None` when it ran no TFCE.
    pub params: Option<TfceParams>,
    /// Tail of the run.
    pub tail: Tail,
    /// Number of subjects `n`.
    pub n: usize,
    /// Number of nodes `V`.
    pub n_nodes: usize,
    /// Number of vectors in the nuisance basis of the store.
    pub q: usize,
    /// Which model made the statistic.
    pub engine: Engine,
}

/// Observed maps, permutation p-maps and FDR q-map. `B = null.max_t.len()` is
/// the number of draws, identity included.
///
/// The tested quantity follows the tail of the run. Of the t map: `t` for
/// [`Tail::Positive`], `−t` for [`Tail::Negative`], `|t|` for
/// [`Tail::TwoSided`]. Of the TFCE map: `tfce_obs` for [`Tail::Positive`]
/// (TFCE of the map) and [`Tail::Negative`] (TFCE of the negated map),
/// `|tfce_obs|` for [`Tail::TwoSided`] (TFCE of the map minus TFCE of the
/// negated map). The null value of a draw is the maximum of its tested
/// quantity over the nodes. The permutation p-maps count with `≥` and include
/// the identity draw, so every p is at least `1/B` and never 0. nilearn's
/// `(1 + #{null ≥ observed}) / (n_perm + 1)` is the same rule with
/// `B = n_perm + 1`. A failed draw ([`NullState::failed`]) counts as extreme
/// in every p.
#[derive(Debug, Clone, PartialEq)]
pub struct Inference {
    /// Observed statistic per node, signed under every tail; `len == V`.
    pub stat_obs: Vec<f64>,
    /// TFCE FWE-corrected p per node, [`p_fwe_tfce`] over the max-TFCE null.
    /// For the one-sample test under [`Tail::Positive`] this matches MNE
    /// `permutation_cluster_1samp_test(..., threshold=dict(...), tail=1)`
    /// `cluster_pv` (`tests/perm_oracle.rs::g5_exact_enumeration_matches_mne`,
    /// exact enumeration). Empty without TFCE.
    pub p_fwe: Vec<f64>,
    /// TFCE uncorrected p per node: `#{b : T_b(v) ≥ T(v)} / B` — the node's
    /// own null, not the max null, so it carries no multiplicity correction.
    /// FSL `randomise` `_tfce_p` semantics; checked against a naive per-draw
    /// loop (`tests/ols_oracle.rs::o4_inference_matches_a_naive_loop`). Empty
    /// without TFCE.
    pub p_unc: Vec<f64>,
    /// Voxel FWE-corrected p per node, [`p_fwe_t`] over the max-t null
    /// (nilearn `permuted_ols` `logp_max_t` is `−log10` of the two-sided
    /// case); `len == V`.
    pub p_fwe_t: Vec<f64>,
    /// Benjamini–Hochberg q per node over all `V` nodes, from the parametric
    /// p of the observed t with `df` degrees of freedom ([`q_fdr_bh`]);
    /// `len == V`. Empty for [`PermProblem::bca_searchlight`], whose map is a
    /// normal z.
    pub q_fdr: Vec<f64>,
    /// Residual degrees of freedom of the t, `n − q − 1`: `n − rank([1, Z, x])`
    /// with a tested regressor `x`, `n − rank([1, Z])` when the intercept is
    /// tested; `n − q − 2` for [`PermProblem::bca_patterns`] with the row
    /// mean projected out; the F's `df2` for
    /// [`PermProblem::bca_searchlight`].
    pub df: usize,
    /// The null and its settings: the per-draw maxima in draw order
    /// (`null.max_t`, `null.max_tfce`, `len == B`), the observed maps, the
    /// per-node counts, the failed count, the seed, the TFCE settings and the
    /// tail.
    pub null: NullState,
}

/// Turn the null of a run (every draw of [`PermProblem::draws`] accounted for
/// once, in draw order) into p-maps, after the per-draw maxima of the null the
/// run continues, if any. The maxima are stored in draw order, unsorted; the
/// p functions sort a copy. `p_fwe_t` and `p_fwe` by [`p_fwe_t`] and
/// [`p_fwe_tfce`], `q_fdr` by [`q_fdr_bh`]. Errors with
/// [`NeuroError::InvalidParams`] when the number of draws `null` holds
/// differs from the number of draws the problem still needs (it does not
/// check which draws they are), and with
/// [`NeuroError::MismatchedLengths`] when its counts have another length than
/// `V` (with TFCE) or 0 (without).
pub fn finalize(problem: &PermProblem<'_>, null: &NullPartial) -> Result<Inference, NeuroError> {
    let main = Map {
        n_nodes: problem.n_nodes(),
        tail: problem.tail,
        stat_obs: &problem.stat_obs,
        tfce_obs: &problem.tfce_obs,
        engine: problem.engine(),
        sums: matches!(problem.blocks, Blocks::Patterns { .. }),
        q: !matches!(problem.blocks, Blocks::Searchlight { .. }),
    };
    infer(problem, &main, problem.prior, null)
}

/// The map a run draws a null for. `sums`: the null holds `sum_t`; `q`: the
/// map is a t, so it gets a parametric `q_fdr`.
struct Map<'p> {
    n_nodes: usize,
    tail: Tail,
    stat_obs: &'p [f64],
    tfce_obs: &'p [f64],
    engine: Engine,
    sums: bool,
    q: bool,
}

/// [`finalize`] of one map: `null` after the per-draw maxima of `prior`.
fn infer(
    problem: &PermProblem<'_>,
    map: &Map<'_>,
    prior: Option<&NullState>,
    null: &NullPartial,
) -> Result<Inference, NeuroError> {
    let v = map.n_nodes;
    let tfce = problem.params.is_some();
    let n_counts = if tfce { v } else { 0 };
    if null.exceed.len() != n_counts {
        return Err(NeuroError::MismatchedLengths {
            expected: n_counts,
            got: null.exceed.len(),
        });
    }
    let n_draws = problem.draws.end - problem.draws.start;
    let n_tfce = if tfce { n_draws } else { 0 };
    let n_sum = if map.sums { n_draws } else { 0 };
    if null.max_t.len() as u64 != n_draws
        || null.max_tfce.len() as u64 != n_tfce
        || null.sum_t.len() as u64 != n_sum
    {
        return Err(NeuroError::InvalidParams);
    }
    let (mut max_t, mut max_tfce, mut sum_t, mut exceed) = match prior {
        Some(prior) => (
            prior.max_t.clone(),
            prior.max_tfce.clone(),
            prior.sum_t.clone(),
            prior.exceed.clone(),
        ),
        None => (Vec::new(), Vec::new(), Vec::new(), alloc::vec![0; n_counts]),
    };
    max_t.extend_from_slice(&null.max_t);
    max_tfce.extend_from_slice(&null.max_tfce);
    sum_t.extend_from_slice(&null.sum_t);
    for (a, &b) in exceed.iter_mut().zip(&null.exceed) {
        *a += b;
    }
    let tail = map.tail;
    let b = max_t.len() as f64;
    let df = problem.df();
    let p_fwe_t = p_fwe_t(&max_t, map.stat_obs, tail)?;
    let q_fdr = if map.q {
        q_fdr_bh(map.stat_obs, df, tail)?
    } else {
        Vec::new()
    };
    let (p_fwe, p_unc) = if tfce {
        (
            p_fwe_tfce(&max_tfce, map.tfce_obs, tail)?,
            exceed.iter().map(|&c| f64::from(c) / b).collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(Inference {
        stat_obs: map.stat_obs.to_vec(),
        p_fwe,
        p_unc,
        p_fwe_t,
        q_fdr,
        df,
        null: NullState {
            seed: problem.seed,
            max_t,
            max_tfce,
            sum_t,
            exceed,
            stat_obs: map.stat_obs.to_vec(),
            tfce_obs: map.tfce_obs.to_vec(),
            params: problem.params,
            tail,
            n: problem.n(),
            n_nodes: v,
            q: problem.store.q(),
            engine: map.engine,
            failed: prior.map_or(0, |s| s.failed) + null.failed,
        },
    })
}

/// Voxel FWE-corrected p per node from a max-t null: with `T_j` the tested
/// quantity of `stat[j]` (`t` for [`Tail::Positive`], `−t` for
/// [`Tail::Negative`], `|t|` for [`Tail::TwoSided`]),
/// `p_j = #{b : max_t[b] ≥ T_j} / B`, `B = max_t.len()`. With `max_t` holding
/// the identity draw, as [`NullState::max_t`] does, every p is at least `1/B`.
/// The rule of nilearn 0.14.1 `permuted_ols` `logp_max_t`
/// (`10^−logp_max_t`, two-sided only there); checked against a per-draw
/// naive loop (`tests/ols_oracle.rs::o4_inference_matches_a_naive_loop`) and
/// on a hand-made null (`tests/pvalue_oracle.rs`).
///
/// Calls `commonstats::resample::p_fwe` on the tail-oriented values.
///
/// `max_t`: per-draw maxima in any order, `len == B ≥ 1`. `stat`: the
/// signed observed statistic, any length `V`. Returns `V` p-values.
///
/// # Errors
/// [`NeuroError::InvalidParams`] if `max_t` is empty.
pub fn p_fwe_t(max_t: &[f64], stat: &[f64], tail: Tail) -> Result<Vec<f64>, NeuroError> {
    let tested: Vec<f64> = stat.iter().map(|&t| tested_t(t, tail)).collect();
    p_fwe(max_t, &tested).map_err(stat_err)
}

/// TFCE FWE-corrected p per node from a max-TFCE null: with `T_j` the tested
/// quantity of `tfce[j]` (the value itself for [`Tail::Positive`] and
/// [`Tail::Negative`], whose map [`tfce_tail_into`] already returns as the
/// TFCE of the negated statistic; `|tfce|` for [`Tail::TwoSided`]),
/// `p_j = #{b : max_tfce[b] ≥ T_j} / B`, `B = max_tfce.len()`. Checked
/// against MNE (`tests/perm_oracle.rs::g5_exact_enumeration_matches_mne`), a
/// per-draw naive loop (`tests/ols_oracle.rs::o4_inference_matches_a_naive_loop`)
/// and a hand-made null (`tests/pvalue_oracle.rs`).
///
/// Calls `commonstats::resample::p_fwe` on the tail-oriented values.
///
/// `max_tfce`: per-draw maxima in any order, `len == B ≥ 1`. `tfce`: the
/// observed TFCE map as [`tfce_tail_into`] returns it under `tail`, any
/// length `V`. Returns `V` p-values.
///
/// # Errors
/// [`NeuroError::InvalidParams`] if `max_tfce` is empty.
pub fn p_fwe_tfce(max_tfce: &[f64], tfce: &[f64], tail: Tail) -> Result<Vec<f64>, NeuroError> {
    let tested: Vec<f64> = tfce.iter().map(|&t| tested_tfce(t, tail)).collect();
    p_fwe(max_tfce, &tested).map_err(stat_err)
}

/// Benjamini–Hochberg adjusted p-values (q-values) over all nodes, from the
/// parametric p of a t map (Benjamini & Hochberg 1995).
///
/// Per node, with `sf` the upper tail of Student t with `df` degrees of
/// freedom (`commonstats::dist::continuous::StudentT`, computed directly,
/// never as `1 − cdf`): `p = min(2·sf(|t|), 1)` for [`Tail::TwoSided`],
/// `sf(t)` for [`Tail::Positive`], `sf(−t)` for [`Tail::Negative`]. A node
/// with `t == 0.0` exactly gets `p = 1` under every tail: that is the value
/// [`PermProblem::ols`] gives a node with no tested part (a node the store
/// zeroed), which carries no evidence. `±∞` gives p exactly 0 or 1 (a
/// perfect-fit node). Then, with `p_(1) ≤ … ≤ p_(V)` the p-values sorted ascending (stable, so
/// ties keep node order), `q_(i) = min(1, min_{k ≥ i} p_(k) · V / k)`, mapped
/// back to node order; equal p give equal q. The step is
/// `commonstats::p_adjust_bh`. Matches
/// `scipy.stats.false_discovery_control(p, method="bh")` on p from
/// `scipy.stats.t.sf`, rel 1e-12 (`tests/pvalue_oracle.rs::q_fdr_matches_scipy`,
/// fixture `tests/fixtures/fdr_bh.json`).
///
/// `stat`: the signed observed t per node, any length `V` (empty gives an
/// empty result). `df ≥ 1`. Returns `V` q-values in `[0, 1]`.
///
/// # Errors
/// [`NeuroError::InvalidParams`] if `df == 0`; [`NeuroError::NonFiniteStat`]
/// if `stat` holds a NaN.
pub fn q_fdr_bh(stat: &[f64], df: usize, tail: Tail) -> Result<Vec<f64>, NeuroError> {
    if df == 0 {
        return Err(NeuroError::InvalidParams);
    }
    if stat.iter().any(|t| t.is_nan()) {
        return Err(NeuroError::NonFiniteStat);
    }
    let dist = StudentT::new(df as f64).expect("df ≥ 1 checked above");
    let p: Vec<f64> = stat
        .iter()
        .map(|&t| {
            if t == 0.0 {
                return 1.0;
            }
            match tail {
                Tail::TwoSided => (2.0 * dist.sf(libm::fabs(t))).min(1.0),
                Tail::Positive => dist.sf(t),
                Tail::Negative => dist.sf(-t),
            }
        })
        .collect();
    p_adjust_bh(&p).map_err(stat_err)
}

/// The store of [`tfce_ols`]: every row of `y`, residualised against the
/// confounds and, when a regressor is tested, the intercept.
fn ols_store(
    domain: &Domain,
    y: &[f64],
    n: usize,
    tested: Option<&[f64]>,
    confounds: &[f64],
) -> Result<Store, NeuroError> {
    let basis = nuisance_basis(confounds, n, tested.is_some())?;
    let rows: Vec<usize> = (0..n).collect();
    Store::from_f64(y, n, domain.n_nodes(), &rows, &basis)
}

/// Permutation inference for the linear model
/// `brain ~ tested + confounds + intercept` fitted at every node: voxel FWE
/// from the max-t null, Benjamini–Hochberg FDR from the parametric p, and,
/// when `opts.params` is `Some`, TFCE with max-TFCE FWE correction — the
/// serial reference path:
/// [`nuisance_basis`] + [`Store::from_f64`] + [`PermProblem::ols`] + one
/// [`run_range`] over [`PermProblem::draws`] + [`finalize`].
///
/// Convention: statistic t of `tested` per node; with `tested = None` the
/// model is `brain ~ intercept + confounds` and the statistic is the t of the
/// intercept (the one-sample t, `ddof = 1`, when there are no confounds).
/// Statistic, degenerate nodes and draws are those of [`PermProblem::ols`];
/// the tail, the tested quantity and the p-values those of
/// [`Inference`]. The run is reproducible from `opts.seed` and
/// independent of the batch size and of how the draws are split. Matches a
/// naive loop that refits every node by the normal equations for every draw
/// (`tests/ols_oracle.rs::o4_inference_matches_a_naive_loop`), and for
/// `tested = None`, no confounds, [`Tail::Positive`] it matches MNE 1.12.1
/// `permutation_cluster_1samp_test(X, threshold=dict(start, step, e_power,
/// h_power), tail=1, adjacency)` under `Weighting::MneStep`
/// (`tests/perm_oracle.rs::g5_exact_enumeration_matches_mne`: exact
/// enumeration, `null.max_tfce` set-equal within `rel 1e-12` once MNE's
/// enumeration is corrected — it counts the identity twice and skips the
/// full-negation pattern — and `|p_fwe − p_mne| ≤ 1/B`;
/// `::g6_monte_carlo_matches_mne_statistically`: Monte Carlo within a 4σ
/// band).
///
/// `y`: brain data, subject-major, `y[i · V + v]` is subject `i` at node `v`,
/// `len == n · domain.n_nodes()`; every row is used. `n`: number of subjects,
/// `n − q − 1 ≥ 1` with `q` the number of nuisance columns kept (so `n ≥ 2`
/// for the one-sample test). `tested`: the tested regressor, one value per
/// subject, or `None` to test the intercept. `confounds`: row-major `n × c`,
/// no constant column needed; empty for none. `opts`: TFCE settings (or none), tail,
/// seed, draw budget, batch size and an optional null to continue (see
/// [`PermOpts`] and [`NullState`]); `Weighting::Exact` with `start = 0` is
/// the recommended TFCE rule.
///
/// Errors: those of [`nuisance_basis`], [`Store::from_f64`] and
/// [`PermProblem::ols`]: [`NeuroError::TooFewSubjects`],
/// [`NeuroError::MismatchedLengths`], [`NeuroError::NonFiniteStat`],
/// [`NeuroError::DegenerateDesign`], [`NeuroError::InvalidParams`]; and
/// [`NeuroError::Cancelled`] when `opts.cancel` says stop.
///
/// ```
/// use neurostats::{Conn, Domain, PermOpts, Tail, TfceParams, Weighting, tfce_ols};
/// let dom = Domain::from_volume([3, 1, 1], Conn::Face);
/// // 4 subjects × 3 nodes, subject-major; node 0 carries a consistent effect.
/// let y = [2.0, 0.3, 0.0, 2.5, -0.4, 0.0, 1.8, 0.1, 0.0, 2.2, -0.2, 0.0];
/// let p = TfceParams { e: 0.5, h: 2.0, start: 0.0, step: 1.0, weighting: Weighting::Exact };
/// let opts = PermOpts::new(Some(p), Tail::Positive, 42, 1000);
/// // No tested regressor and no confounds: the one-sample test.
/// let r = tfce_ols(&dom, &y, 4, None, &[], &opts).unwrap();
/// assert_eq!(r.null.max_t.len(), 16); // 2^4 ≤ 1000: exact enumeration
/// assert_eq!(r.df, 3); // n − 1 for the one-sample test
/// assert!(r.p_fwe[0] <= 2.0 / 16.0 && r.p_fwe[2] == 1.0);
/// ```
pub fn tfce_ols(
    domain: &Domain,
    y: &[f64],
    n: usize,
    tested: Option<&[f64]>,
    confounds: &[f64],
    opts: &PermOpts<'_>,
) -> Result<Inference, NeuroError> {
    let store = ols_store(domain, y, n, tested, confounds)?;
    let problem = PermProblem::ols(domain, &store, tested, opts)?;
    let mut ws = PermWorkspace::new(&problem);
    let null = run_range(&problem, problem.draws(), &mut ws)?;
    finalize(&problem, &null)
}

/// Split `draws` into at most `4 · threads` contiguous ranges, each a whole
/// number of batches of `batch` draws (the last range takes the remainder),
/// with batch counts differing by at most one. Whole batches, so that a batch
/// is not cut short at a range boundary. Four chunks per thread, not one:
/// draws differ in cost (a draw whose statistic map has more suprathreshold
/// nodes does more union-find work), so the extra chunks let rayon re-balance
/// to the end of the run. `batch ≥ 1` and `threads ≥ 1`.
#[cfg(feature = "parallel")]
fn chunk_ranges(draws: Range<u64>, batch: usize, threads: usize) -> Vec<Range<u64>> {
    let k = batch as u64;
    let batches = (draws.end - draws.start).div_ceil(k);
    let chunks = batches.min((threads as u64).saturating_mul(4)).max(1);
    let (base, rem) = (batches / chunks, batches % chunks);
    let mut out = Vec::with_capacity(chunks as usize);
    let mut start = draws.start;
    for i in 0..chunks {
        let end = draws.end.min(start + (base + u64::from(i < rem)) * k);
        out.push(start..end);
        start = end;
    }
    out
}

/// [`run_range`] with the draws spread over `threads` OS threads.
/// **Bit-identical to [`run_range`] for any `threads`**, the per-draw maxima
/// in draw order included: a draw depends only on `(seed, draw)`, the chunks
/// are contiguous draw ranges in draw order, and rayon's `try_reduce` on this
/// indexed iterator combines a left part before a right part (it relies on
/// associativity, never commutativity), while [`NullPartial`]'s merge appends
/// the right part's maxima after the left's. So the split cannot move a
/// single bit of the result.
///
/// `threads == 0` means every core rayon can see
/// (`std::thread::available_parallelism`, falling back to 1). `threads == 1`,
/// a single draw, or a pool that fails to build all run the serial path — a
/// pool build failure is a fallback, not an error to the caller. Each thread
/// owns one [`PermWorkspace`].
///
/// The pool is built per call and sized by `threads`, so `RAYON_NUM_THREADS`
/// and rayon's global pool have no effect here and two concurrent callers do
/// not fight over one setting.
///
/// # Errors
/// [`NeuroError::Cancelled`] as for [`run_range`]; the first thread
/// told to stop stops the others.
///
/// Checked on every permutation fixture and thread count by
/// `tests/perm_oracle.rs::g12_threaded_driver_matches_serial_bitwise`.
#[cfg(feature = "parallel")]
pub fn run_threads(
    problem: &PermProblem<'_>,
    draws: Range<u64>,
    threads: usize,
) -> Result<NullPartial, NeuroError> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    let serial = || {
        let mut ws = PermWorkspace::new(problem);
        run_range(problem, draws.clone(), &mut ws)
    };
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(1, |t| t.get())
    } else {
        threads
    };
    if threads == 1 || draws.end.saturating_sub(draws.start) <= 1 {
        return serial();
    }
    // A pool per call rather than rayon's global one: `threads` then means
    // exactly what this caller passed, and two concurrent callers (Python
    // threads, say) cannot overwrite each other's thread count. Building it
    // costs milliseconds — nothing against a permutation run.
    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Err(_) => serial(),
        Ok(pool) => pool.install(|| {
            chunk_ranges(draws.clone(), problem.batch, threads)
                .into_par_iter()
                .map_init(
                    || PermWorkspace::new(problem),
                    |ws, r| run_range(problem, r, ws),
                )
                .try_reduce(
                    || NullPartial::empty(problem.n_nodes(), problem.params.is_some()),
                    |mut a, b| {
                        a.merge(&b);
                        Ok(a)
                    },
                )
        }),
    }
}

/// [`tfce_ols`] with the draws spread over `threads` OS threads by
/// `run_threads`. **Bit-identical to [`tfce_ols`] for any `threads`.**
/// `threads == 0` means every core. Arguments, conventions and errors are
/// [`tfce_ols`]'s.
///
/// ```
/// use neurostats::{Conn, Domain, PermOpts, Tail, TfceParams, Weighting, tfce_ols, tfce_ols_threads};
/// let dom = Domain::from_volume([3, 1, 1], Conn::Face);
/// let y = [2.0, 0.3, 0.0, 2.5, -0.4, 0.0, 1.8, 0.1, 0.0, 2.2, -0.2, 0.0];
/// let tested = [0.5, 1.5, -1.0, 2.0];
/// let p = TfceParams { e: 0.5, h: 2.0, start: 0.0, step: 1.0, weighting: Weighting::Exact };
/// let opts = PermOpts::new(Some(p), Tail::TwoSided, 42, 200);
/// let serial = tfce_ols(&dom, &y, 4, Some(&tested), &[], &opts).unwrap();
/// let threaded = tfce_ols_threads(&dom, &y, 4, Some(&tested), &[], &opts, 0).unwrap();
/// assert_eq!(serial, threaded);
/// ```
#[cfg(feature = "parallel")]
pub fn tfce_ols_threads(
    domain: &Domain,
    y: &[f64],
    n: usize,
    tested: Option<&[f64]>,
    confounds: &[f64],
    opts: &PermOpts<'_>,
    threads: usize,
) -> Result<Inference, NeuroError> {
    let store = ols_store(domain, y, n, tested, confounds)?;
    let problem = PermProblem::ols(domain, &store, tested, opts)?;
    let null = run_threads(&problem, problem.draws(), threads)?;
    finalize(&problem, &null)
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;

    // The split covers the draws exactly once, in contiguous pieces of whole
    // batches: at least one chunk per thread while batches last, and at most
    // the documented `4 · threads`.
    #[test]
    fn chunk_ranges_partition_the_draws_in_whole_batches() {
        for first in [0u64, 37] {
            for b in [1u64, 2, 5, 16, 17, 200, 1000] {
                for batch in [1usize, 3, 8, 64] {
                    for threads in [1usize, 2, 3, 7, 64] {
                        let label = alloc::format!("b {b} batch {batch} threads {threads}");
                        let r = chunk_ranges(first..first + b, batch, threads);
                        let batches = b.div_ceil(batch as u64);
                        let (min, max) =
                            (batches.min(threads as u64), batches.min(4 * threads as u64));
                        assert!(
                            (min..=max).contains(&(r.len() as u64)),
                            "{label}: {} chunks",
                            r.len()
                        );
                        assert_eq!(r[0].start, first);
                        assert_eq!(r[r.len() - 1].end, first + b);
                        for w in r.windows(2) {
                            assert_eq!(w[0].end, w[1].start, "{label}: gap/overlap");
                            assert_eq!((w[0].end - w[0].start) % batch as u64, 0, "{label}");
                        }
                        let counts: Vec<u64> = r
                            .iter()
                            .map(|x| (x.end - x.start).div_ceil(batch as u64))
                            .collect();
                        let (lo, hi) =
                            (*counts.iter().min().unwrap(), *counts.iter().max().unwrap());
                        assert!(hi - lo <= 1, "{label}: batches per chunk {counts:?}");
                    }
                }
            }
        }
    }
}
