//! `neurostats._neurostats` — the compiled half of the `neurostats` wheel:
//! `Domain`, `Layout`, `tfce`, `extent`, `ols`, `gls`, `bca`,
//! `signed_t_z`
//! and the p-value rules (`p_fwe_t`, `p_fwe_tfce`, `q_fdr_bh`,
//! `min_p_value`, `null_z`, `p_adjust_bh`) over the `neurostats` crate.
//! Every user-facing convention lives in the Python layer
//! (`neurostats/`); this crate is a thin numpy-in / numpy-out shim.
//! Arrays are float64 / uint32 and C-contiguous (the Python layer converts);
//! the brain data of `ols` and `gls` may also be float32 and are read in place.
//! The sweeps run with the GIL released. Errors map `NeuroError` and
//! `StatError` to `ValueError` with the Rust message.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use neurostats::{
    Conn, Engine, Inference, Kernel, NeuroError, NullState, PermOpts, PermProblem, Store, Tail,
    TfceParams, TfceWorkspace, Weighting, finalize, nuisance_basis, run_threads, with_row_mean,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyKeyboardInterrupt, PyValueError};
use pyo3::prelude::*;

fn err(e: NeuroError) -> PyErr {
    match e {
        NeuroError::Cancelled => PyKeyboardInterrupt::new_err(()),
        e => PyValueError::new_err(e.to_string()),
    }
}

/// How often a run looks for a signal and reports its progress, at most.
const POLL: Duration = Duration::from_millis(50);

/// What `stoppable` hands `run`: the thread count of the draws, the function
/// that stops them (`Run::cancel`), and the progress counts. `run` sets
/// `total` to the draws it will run once its problems are built, and its
/// problems add to `done` (`PermOpts::progress`).
struct Run<'t> {
    threads: usize,
    done: AtomicUsize,
    total: AtomicUsize,
    tick: Option<&'t Py<PyAny>>,
    /// When `cancel` last polled, with one thread; one clock for all problems
    /// of the run, which may each be shorter than `POLL`.
    polled: Mutex<Instant>,
    /// The `done` last given to `tick`; `usize::MAX` before the first call.
    shown: AtomicUsize,
    /// The first error of a signal handler or of `tick`.
    raised: Mutex<Option<PyErr>>,
    /// Set once `raised` holds an error: the run must stop.
    stop: AtomicBool,
}

impl Run<'_> {
    /// Sets `total` to the draws `problems` will run, once all are built.
    fn start(&self, problems: &[&PermProblem<'_>]) {
        let total = problems
            .iter()
            .map(|p| p.draws().end - p.draws().start)
            .sum::<u64>();
        self.total.store(total as usize, Ordering::Relaxed);
    }

    /// Runs the signal handlers that wait, and `tick` when `done` has changed
    /// and `total` is set. Sets `stop` once one of them has raised, and then
    /// does nothing more. Called on the thread that called Python's `ols`,
    /// `gls` or `bca`, with the GIL released.
    fn poll(&self) {
        if self.stop.load(Ordering::Relaxed) {
            return;
        }
        let total = self.total.load(Ordering::Relaxed);
        let now = self.done.load(Ordering::Relaxed);
        let polled = Python::attach(|py| {
            py.check_signals()?;
            match self.tick {
                Some(tick) if total > 0 && self.shown.swap(now, Ordering::Relaxed) != now => {
                    tick.call1(py, (now, total)).map(drop)
                }
                _ => Ok(()),
            }
        });
        if let Err(e) = polled {
            *self.raised.lock().unwrap() = Some(e);
            self.stop.store(true, Ordering::Relaxed);
        }
    }

    /// `PermOpts::cancel` of every problem of the run. With one thread it
    /// runs on the calling thread and polls, at most every `POLL`.
    fn cancel(&self) -> bool {
        if self.threads == 1 {
            let mut polled = self.polled.lock().unwrap();
            if polled.elapsed() >= POLL {
                self.poll();
                *polled = Instant::now();
            }
        }
        self.stop.load(Ordering::Relaxed)
    }
}

/// Runs `run` with the GIL released, so that Ctrl+C (or
/// `_thread.interrupt_main`) stops it. Python runs signal handlers only on the
/// main thread and only while Python code runs there, so the calling thread
/// has to look for a signal (`Run::poll`), at most every 50 ms. When a handler
/// raises, the run stops where it next calls `PermOpts::cancel`, and the
/// handler's error is returned in place of the result.
///
/// `threads`: as in `ols`. With 1, `run` runs on the calling thread and
/// `Run::cancel` polls. Otherwise `run` runs on a second thread while the
/// calling thread polls. Emscripten has no threads, so there it is always 1.
///
/// `tick`: `None`, or a Python callable that the same poll calls as
/// `tick(done, total)` when `done` has changed and `total` is set; an error
/// it raises stops the run as a signal does.
fn stoppable<T: Send>(
    py: Python<'_>,
    tick: Option<&Py<PyAny>>,
    threads: usize,
    run: impl FnOnce(&Run<'_>) -> T + Send,
) -> PyResult<T> {
    let threads = if cfg!(target_os = "emscripten") {
        1
    } else {
        threads
    };
    let state = Run {
        threads,
        done: AtomicUsize::new(0),
        total: AtomicUsize::new(0),
        tick,
        polled: Mutex::new(Instant::now()),
        shown: AtomicUsize::new(usize::MAX),
        raised: Mutex::new(None),
        stop: AtomicBool::new(false),
    };
    let out = py.detach(|| {
        if state.threads == 1 {
            return run(&state);
        }
        std::thread::scope(|scope| {
            // Nothing is sent: the sender is dropped when `run` ends, which
            // wakes the wait below at once.
            let (done, wait) = channel::<()>();
            let state = &state;
            let worker = scope.spawn(move || {
                let _done = done;
                run(state)
            });
            while let Err(RecvTimeoutError::Timeout) = wait.recv_timeout(POLL) {
                state.poll();
            }
            worker
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    });
    state.raised.into_inner().unwrap().map_or(Ok(out), Err)
}

fn conn_of(conn: u32) -> PyResult<Conn> {
    match conn {
        6 => Ok(Conn::Face),
        18 => Ok(Conn::Edge),
        26 => Ok(Conn::Vertex),
        c => Err(PyValueError::new_err(format!(
            "conn must be 6, 18 or 26, got {c}"
        ))),
    }
}

fn weighting_of(name: &str) -> PyResult<Weighting> {
    match name {
        "smith_nichols" => Ok(Weighting::SmithNichols),
        "mne" => Ok(Weighting::MneStep),
        "exact" => Ok(Weighting::Exact),
        "nilearn" => Ok(Weighting::Nilearn),
        "fsl" => Ok(Weighting::Fsl),
        "palm" => Ok(Weighting::Palm),
        w => Err(PyValueError::new_err(format!(
            "weighting must be 'smith_nichols', 'mne', 'exact', 'nilearn', 'fsl' or 'palm', got {w:?}"
        ))),
    }
}

fn tail_of(name: &str) -> PyResult<Tail> {
    match name {
        "positive" => Ok(Tail::Positive),
        "negative" => Ok(Tail::Negative),
        "two_sided" => Ok(Tail::TwoSided),
        t => Err(PyValueError::new_err(format!(
            "tail must be 'positive', 'negative' or 'two_sided', got {t:?}"
        ))),
    }
}

/// `TfceParams` from the resolved Python settings. `start` and `step` are
/// `None` for a weighting that does not use them; the crate validates both
/// fields under every weighting, so a value that passes is filled in.
fn params_of(
    e: f64,
    h: f64,
    start: Option<f64>,
    step: Option<f64>,
    weighting: &str,
) -> PyResult<TfceParams> {
    Ok(TfceParams {
        e,
        h,
        start: start.unwrap_or(0.0),
        step: step.unwrap_or(1.0),
        weighting: weighting_of(weighting)?,
    })
}

/// Adjacency over in-mask nodes (see `neurostats::Domain`). Node order is
/// C-order over the mask; the Python `Domain` wrapper owns shape and mask.
#[pyclass(frozen, name = "Domain")]
pub struct PyDomain {
    inner: neurostats::Domain,
}

#[pymethods]
impl PyDomain {
    #[staticmethod]
    fn from_volume(shape: (usize, usize, usize), conn: u32) -> PyResult<Self> {
        let n = shape
            .0
            .checked_mul(shape.1)
            .and_then(|v| v.checked_mul(shape.2));
        if !n.is_some_and(|v| u32::try_from(v).is_ok()) {
            return Err(err(NeuroError::TooManyNodes));
        }
        Ok(Self {
            inner: neurostats::Domain::from_volume([shape.0, shape.1, shape.2], conn_of(conn)?),
        })
    }

    /// `mask`: bool, 1-D, length `nx*ny*nz`, C-order over `shape`.
    #[staticmethod]
    fn from_mask(
        mask: PyReadonlyArray1<'_, bool>,
        shape: (usize, usize, usize),
        conn: u32,
    ) -> PyResult<Self> {
        let m = mask.as_slice()?;
        let inner = neurostats::Domain::from_mask(m, [shape.0, shape.1, shape.2], conn_of(conn)?)
            .map_err(err)?;
        Ok(Self { inner })
    }

    /// CSR `indptr` (`n+1`) and `indices`; symmetric, no self-loops or repeats.
    #[staticmethod]
    fn from_csr(
        indptr: PyReadonlyArray1<'_, u32>,
        indices: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Self> {
        let inner =
            neurostats::Domain::from_csr(indptr.as_slice()?.to_vec(), indices.as_slice()?.to_vec())
                .map_err(err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }

    #[getter]
    fn n_edges(&self) -> usize {
        self.inner.n_edges()
    }
}

/// Searchlight centres, spheres and blocks of a masked grid (see
/// `neurostats::Layout`).
#[pyclass(frozen, name = "Layout")]
pub struct PyLayout {
    inner: neurostats::Layout,
}

#[pymethods]
impl PyLayout {
    /// `mask`: bool, 1-D, length `nx*ny*nz`, C-order over `dims`. `affine`:
    /// 12 values, the first three rows of the 4 × 4 voxel-to-world matrix,
    /// row-major.
    #[staticmethod]
    fn from_affine(
        mask: PyReadonlyArray1<'_, bool>,
        dims: (usize, usize, usize),
        affine: PyReadonlyArray1<'_, f64>,
        radius_mm: f64,
        stride: usize,
    ) -> PyResult<Self> {
        let affine: &[f64; 12] = affine.as_slice()?.try_into().map_err(|_| {
            PyValueError::new_err(format!("affine must have 12 values, got {}", affine.len()))
        })?;
        let inner = neurostats::Layout::from_affine(
            mask.as_slice()?,
            [dims.0, dims.1, dims.2],
            affine,
            radius_mm,
            stride,
        )
        .map_err(err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_centres(&self) -> usize {
        self.inner.centres().len()
    }

    /// int64, the store node id of each centre, ascending.
    #[getter]
    fn centres<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_iter(py, self.inner.centres().iter().map(|&c| i64::from(c)))
    }

    /// int64, per node the index of its block's centre, -1 for none.
    #[getter]
    fn voxel_centre<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, self.inner.voxel_centre())
    }
}

/// `neurostats::signed_t_z`: the signed normal z of each t with `df`
/// degrees of freedom.
#[pyfunction]
fn signed_t_z<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    df: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = neurostats::signed_t_z(t.as_slice()?, df).map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// `neurostats::Domain::extent`: 2 on seeds, 1 on weak nodes joined to a
/// seed through seed or weak nodes, 0 elsewhere.
#[pyfunction]
fn extent<'py>(
    py: Python<'py>,
    domain: &PyDomain,
    seed: PyReadonlyArray1<'py, bool>,
    weak: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let out = domain
        .inner
        .extent(seed.as_slice()?, weak.as_slice()?)
        .map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// `neurostats::tfce_tail_into` over numpy arrays with a fresh workspace; GIL
/// released for the sweep. `weighting` and `tail` are the Python names.
#[pyfunction]
#[pyo3(signature = (domain, stat, e, h, start, step, weighting, tail))]
#[allow(clippy::too_many_arguments)]
fn tfce<'py>(
    py: Python<'py>,
    domain: &PyDomain,
    stat: PyReadonlyArray1<'py, f64>,
    e: f64,
    h: f64,
    start: Option<f64>,
    step: Option<f64>,
    weighting: &str,
    tail: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = stat.as_slice()?;
    let dom = &domain.inner;
    let p = params_of(e, h, start, step, weighting)?;
    let tail = tail_of(tail)?;
    let out = py
        .detach(|| {
            let mut ws = TfceWorkspace::new(dom.n_nodes());
            let mut out = vec![0.0f64; dom.n_nodes()];
            neurostats::tfce_tail_into(dom, s, &p, tail, &mut ws, &mut out).map(|()| out)
        })
        .map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// The TFCE settings as the Python layer hands them over:
/// `(e, h, start, step, weighting)`, see [`params_of`].
type TfceArgs = (f64, f64, Option<f64>, Option<f64>, String);

/// [`params_of`] of the settings when TFCE runs.
fn tfce_params(params: Option<TfceArgs>) -> PyResult<Option<TfceParams>> {
    params
        .map(|(e, h, start, step, w)| params_of(e, h, start, step, &w))
        .transpose()
}

/// A null to continue, as the Python layer hands it over:
/// `(max_t, max_tfce, exceed, stat_obs, tfce_obs, n, q, failed, sum_t)`; the
/// three TFCE entries are `None` for a null made without TFCE, `sum_t` is
/// `None` but for shared patterns.
type StoredNull<'py> = (
    PyReadonlyArray1<'py, f64>,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<PyReadonlyArray1<'py, u32>>,
    PyReadonlyArray1<'py, f64>,
    Option<PyReadonlyArray1<'py, f64>>,
    usize,
    usize,
    u64,
    Option<PyReadonlyArray1<'py, f64>>,
);

/// What an inference function returns:
/// `(stat_obs, tfce_obs, max_t, max_tfce, exceed, n, q, df, failed, sum_t)`;
/// the three TFCE entries are `None` for a run without TFCE, `sum_t` (the
/// per-draw sum of `NullState::sum_t`) is `None` but for shared patterns.
type InferenceOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<u32>>>,
    usize,
    usize,
    usize,
    u64,
    Option<Bound<'py, PyArray1<f64>>>,
);

/// An optional array as an owned vector, empty for `None`.
fn owned<T: numpy::Element + Copy>(a: &Option<PyReadonlyArray1<'_, T>>) -> PyResult<Vec<T>> {
    match a {
        Some(a) => Ok(a.as_slice()?.to_vec()),
        None => Ok(Vec::new()),
    }
}

/// The `NullState` of a stored null. The Python layer has already checked
/// that the run has the stored seed, settings and tail, so those are the
/// run's own; the crate still compares the observed maps bit for bit.
fn null_state(
    stored: &StoredNull<'_>,
    seed: u64,
    params: Option<TfceParams>,
    tail: Tail,
    engine: Engine,
) -> PyResult<NullState> {
    let (max_t, max_tfce, exceed, stat_obs, tfce_obs, n, q, failed, sum_t) = stored;
    let stat_obs = stat_obs.as_slice()?.to_vec();
    Ok(NullState {
        seed,
        max_t: max_t.as_slice()?.to_vec(),
        max_tfce: owned(max_tfce)?,
        sum_t: owned(sum_t)?,
        exceed: owned(exceed)?,
        n_nodes: stat_obs.len(),
        stat_obs,
        tfce_obs: owned(tfce_obs)?,
        params,
        tail,
        n: *n,
        q: *q,
        engine,
        failed: *failed,
    })
}

/// `tfce`: whether the run had a TFCE stage. It decides `None` against an
/// array, so a run with TFCE on a domain with no nodes returns empty arrays.
fn inference_out(py: Python<'_>, r: Inference, tfce: bool) -> InferenceOut<'_> {
    let null = r.null;
    let patterns = matches!(null.engine, Engine::BcaPatterns { .. });
    (
        PyArray1::from_vec(py, r.stat_obs),
        tfce.then(|| PyArray1::from_vec(py, null.tfce_obs)),
        PyArray1::from_vec(py, null.max_t),
        tfce.then(|| PyArray1::from_vec(py, null.max_tfce)),
        tfce.then(|| PyArray1::from_vec(py, null.exceed)),
        null.n,
        null.q,
        r.df,
        null.failed,
        patterns.then(|| PyArray1::from_vec(py, null.sum_t)),
    )
}

/// The brain data as numpy holds them, borrowed without a copy.
enum Source<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

/// The model inputs every permutation method shares, checked and borrowed:
/// the source, the rows used (`m` of them), the tested column and the
/// confounds (`m × c`, empty for none).
struct Inputs<'a> {
    n_source: usize,
    source: Source<'a>,
    rows: Vec<usize>,
    tested: Option<&'a [f64]>,
    conf: &'a [f64],
}

/// `y` as a float32 or float64 readonly view, whichever it is.
type Views<'py> = (
    Option<PyReadonlyArray2<'py, f32>>,
    Option<PyReadonlyArray2<'py, f64>>,
);

fn views<'py>(y: &Bound<'py, PyAny>) -> Views<'py> {
    (
        y.cast::<PyArray2<f32>>().ok().map(|a| a.readonly()),
        y.cast::<PyArray2<f64>>().ok().map(|a| a.readonly()),
    )
}

fn inputs<'a>(
    y: &'a Views<'_>,
    rows: &Option<PyReadonlyArray1<'_, u64>>,
    tested: Option<&'a PyReadonlyArray1<'_, f64>>,
    confounds: &'a Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Inputs<'a>> {
    let (n_source, source) = match y {
        (Some(a), _) if a.is_c_contiguous() => (a.shape()[0], Source::F32(a.as_slice()?)),
        (_, Some(a)) if a.is_c_contiguous() => (a.shape()[0], Source::F64(a.as_slice()?)),
        _ => {
            return Err(PyValueError::new_err(
                "y must be a 2-D C-contiguous float32 or float64 array",
            ));
        }
    };
    let rows: Vec<usize> = match rows {
        Some(r) => r.as_slice()?.iter().map(|&i| i as usize).collect(),
        None => (0..n_source).collect(),
    };
    let m = rows.len();
    let tested = tested.map(|t| t.as_slice()).transpose()?;
    if let Some(t) = tested {
        if t.len() != m {
            return Err(PyValueError::new_err(format!(
                "y has {} values, the model has {m} subjects",
                t.len()
            )));
        }
    }
    let conf: &[f64] = match confounds {
        Some(c) if c.shape()[0] != m => {
            return Err(PyValueError::new_err(format!(
                "confounds has {} rows, the model has {m} subjects",
                c.shape()[0]
            )));
        }
        Some(c) if !c.is_c_contiguous() => {
            return Err(PyValueError::new_err("confounds must be C-contiguous"));
        }
        Some(c) => c.as_slice()?,
        None => &[],
    };
    Ok(Inputs {
        n_source,
        source,
        rows,
        tested,
        conf,
    })
}

impl Inputs<'_> {
    /// The store of these rows, residualised against the confounds and,
    /// when `intercept`, the constant column; with `row_mean` (one value per
    /// model row) against the row mean too, as the last basis vector
    /// (`with_row_mean`, judged against `max_column_norm`).
    fn store(
        &self,
        dom: &neurostats::Domain,
        intercept: bool,
        row_mean: Option<&[f64]>,
    ) -> PyResult<Store> {
        let mut basis = nuisance_basis(self.conf, self.rows.len(), intercept).map_err(err)?;
        if let Some(rm) = row_mean {
            if rm.len() != self.rows.len() {
                return Err(PyValueError::new_err(format!(
                    "row_mean has {} values, the model has {} subjects",
                    rm.len(),
                    self.rows.len()
                )));
            }
            let scale = self.max_column_norm(dom.n_nodes());
            basis = with_row_mean(&basis, rm, scale).map_err(|e| match e {
                NeuroError::DegenerateDesign => PyValueError::new_err(
                    "the brain mean lies in the span of the intercept and the confounds",
                ),
                e => err(e),
            })?;
        }
        match self.source {
            Source::F32(s) => Store::from_f32(s, self.n_source, dom.n_nodes(), &self.rows, &basis),
            Source::F64(s) => Store::from_f64(s, self.n_source, dom.n_nodes(), &self.rows, &basis),
        }
        .map_err(err)
    }

    /// The largest norm of a raw data column over the rows used,
    /// `max_v ‖y_v‖`: the scale shared patterns judge the row means against.
    fn max_column_norm(&self, n_nodes: usize) -> f64 {
        let mut ss = vec![0.0f64; n_nodes];
        for &r in &self.rows {
            let row = r * n_nodes..(r + 1) * n_nodes;
            match self.source {
                Source::F32(s) => ss
                    .iter_mut()
                    .zip(&s[row])
                    .for_each(|(a, &x)| *a += f64::from(x) * f64::from(x)),
                Source::F64(s) => ss.iter_mut().zip(&s[row]).for_each(|(a, &x)| *a += x * x),
            }
        }
        ss.iter().copied().fold(0.0, f64::max).sqrt()
    }
}

/// A problem constructor's error; with a null to continue, `InvalidParams`
/// is the crate refusing to continue it (the settings were checked before
/// the call).
fn problem_err(e: NeuroError, opts: &PermOpts<'_>) -> PyErr {
    PyValueError::new_err(problem_msg(e, opts))
}

fn problem_msg(e: NeuroError, opts: &PermOpts<'_>) -> String {
    match e {
        NeuroError::InvalidParams if opts.extend.is_some() => "the stored null cannot be \
             continued: it does not belong to this data, design, seed, tail and TFCE \
             settings, or the new budget would enumerate every sign pattern"
            .to_string(),
        NeuroError::DegenerateDesign if opts.mean_last => "degenerate design: the tested \
             column is in the span of the confounds, the intercept and the brain mean"
            .to_string(),
        e => e.to_string(),
    }
}

/// `e` as a `ValueError` that names the column when the call has several.
fn column_err(py: Python<'_>, k: usize, j: usize, e: PyErr) -> PyErr {
    if k == 1 {
        e
    } else {
        PyValueError::new_err(format!("column {j}: {}", e.value(py)))
    }
}

/// Permutation inference for `brain ~ tested + confounds + intercept`
/// (`neurostats::PermProblem::ols`): the max-t null, and with `params` the
/// TFCE stage, built from the pieces of the crate so that the source is read
/// in place.
///
/// `y`: 2-D, C-contiguous, float32 or float64, `(source rows, n_nodes)`; an
/// `np.memmap` is read through the page cache. `rows`: the source rows that
/// enter the model, in model order; `None` for every row. `tested`: `(k, m)`
/// C-contiguous, one row per tested column and one value per model row, or
/// `None` to test the intercept (one column). `confounds`: `(model rows, c)`
/// or `None`. `params`: `None` for no TFCE stage. `threads == 0` means every
/// core rayon can see; results are bit-identical for any `threads`.
/// `extend`: one stored null per column to continue; `n_perm` is then the
/// new total.
/// `row_mean`: `None`, or each used row's mean over all nodes, one value per
/// model row: the row mean is then one more nuisance term, with the draws of
/// the model without it (`PermOpts::mean_last`); `ValueError` when it lies in
/// the span of the intercept and the confounds.
/// `tick`: `None`, or `tick(done, total)` called as the draws run (see
/// `stoppable`), `total` the draws of every column; here and in `gls` and
/// `bca`, where `total` is the draws of both tests.
///
/// Returns one tuple per column, in column order. One store serves every
/// column. Every problem is built before any draw runs, so an error in any
/// column comes first; with `k > 1` its message starts `column j:`.
///
/// The store is built on one thread; the store, the draws and the TFCE sweeps
/// all run with the GIL released; Ctrl+C stops the draws (see `stoppable`),
/// here and in `gls` and `bca`, and the set-up of `bca`.
#[pyfunction]
#[pyo3(signature = (domain, y, rows, tested, confounds, params, tail, seed, n_perm, threads, extend, row_mean=None, tick=None))]
#[allow(clippy::too_many_arguments)]
fn ols<'py>(
    py: Python<'py>,
    domain: &PyDomain,
    y: &Bound<'py, PyAny>,
    rows: Option<PyReadonlyArray1<'py, u64>>,
    tested: Option<PyReadonlyArray2<'py, f64>>,
    confounds: Option<PyReadonlyArray2<'py, f64>>,
    params: Option<TfceArgs>,
    tail: &str,
    seed: u64,
    n_perm: u64,
    threads: usize,
    extend: Option<Vec<StoredNull<'py>>>,
    row_mean: Option<PyReadonlyArray1<'py, f64>>,
    tick: Option<Py<PyAny>>,
) -> PyResult<Vec<InferenceOut<'py>>> {
    let dom = &domain.inner;
    let p = tfce_params(params)?;
    let tail = tail_of(tail)?;
    let y = views(y);
    let inp = inputs(&y, &rows, None, &confounds)?;
    let m = inp.rows.len();
    let columns: Vec<Option<&[f64]>> = match &tested {
        None => vec![None],
        Some(t) if !t.is_c_contiguous() => {
            return Err(PyValueError::new_err("tested must be C-contiguous"));
        }
        Some(t) if t.shape()[0] == 0 => return Err(PyValueError::new_err("y has no columns")),
        Some(t) if t.shape()[1] != m => {
            return Err(PyValueError::new_err(format!(
                "y has {} values, the model has {m} subjects",
                t.shape()[1]
            )));
        }
        Some(t) => {
            let s = t.as_slice()?;
            (0..t.shape()[0])
                .map(|j| Some(&s[j * m..(j + 1) * m]))
                .collect()
        }
    };
    let k = columns.len();
    let intercept = tested.is_some();
    let row_mean = row_mean.as_ref().map(|r| r.as_slice()).transpose()?;
    let mean_last = row_mean.is_some();
    let states = match &extend {
        None => None,
        Some(e) if e.len() != k => {
            return Err(PyValueError::new_err(format!(
                "extend has {} nulls, y has {k} columns",
                e.len()
            )));
        }
        Some(e) => Some(
            e.iter()
                .enumerate()
                .map(|(j, s)| {
                    null_state(s, seed, p, tail, Engine::Ols { mean_last })
                        .map_err(|e| column_err(py, k, j, e))
                })
                .collect::<PyResult<Vec<_>>>()?,
        ),
    };
    let r = stoppable(py, tick.as_ref(), threads, |run| {
        let cancel = || run.cancel();
        let store = inp.store(dom, intercept, row_mean).map_err(|e| (None, e))?;
        let mut problems = Vec::with_capacity(k);
        for (j, t) in columns.iter().enumerate() {
            let mut opts = PermOpts::new(p, tail, seed, n_perm);
            opts.mean_last = mean_last;
            opts.extend = states.as_ref().map(|s| &s[j]);
            opts.cancel = Some(&cancel);
            opts.progress = Some(&run.done);
            problems.push(
                PermProblem::ols(dom, &store, *t, &opts)
                    .map_err(|e| (Some(j), problem_err(e, &opts)))?,
            );
        }
        run.start(&problems.iter().collect::<Vec<_>>());
        problems
            .iter()
            .enumerate()
            .map(|(j, problem)| {
                run_threads(problem, problem.draws(), run.threads)
                    .and_then(|null| finalize(problem, &null))
                    .map_err(|e| (Some(j), err(e)))
            })
            .collect::<Result<Vec<_>, _>>()
    })?
    .map_err(|(j, e)| match j {
        Some(j) => column_err(py, k, j, e),
        None => e,
    })?;
    Ok(r.into_iter()
        .map(|r| inference_out(py, r, p.is_some()))
        .collect())
}

/// What `gls` returns: the tuple of `ols`, and the Gram matrix used.
type GlsOut<'py> = (InferenceOut<'py>, Bound<'py, PyArray2<f64>>);

/// GLS or ridge t maps (`neurostats::PermProblem::gls`) of `tested` against
/// `brain`, with the confounds and the intercept as nuisance terms.
///
/// Arguments as `ols`, with `tested` required, and: `lam`: the `λ` of
/// `G + λI`, finite and `> 0`. `kernel`: `"gls"` or `"ridge"`. `gram`:
/// `None` to compute `G` from the store, or an `(m, m)` float64
/// C-contiguous array, `m` the rows used: the `G` an earlier call returned
/// for the same rows and confounds. Returns the tuple of `ols` followed by
/// the `(m, m)` `G` that was used.
#[pyfunction]
#[pyo3(signature = (domain, y, rows, tested, confounds, lam, kernel, gram, params, tail, seed, n_perm, threads, extend, row_mean=None, tick=None))]
#[allow(clippy::too_many_arguments)]
fn gls<'py>(
    py: Python<'py>,
    domain: &PyDomain,
    y: &Bound<'py, PyAny>,
    rows: Option<PyReadonlyArray1<'py, u64>>,
    tested: PyReadonlyArray1<'py, f64>,
    confounds: Option<PyReadonlyArray2<'py, f64>>,
    lam: f64,
    kernel: &str,
    gram: Option<PyReadonlyArray2<'py, f64>>,
    params: Option<TfceArgs>,
    tail: &str,
    seed: u64,
    n_perm: u64,
    threads: usize,
    extend: Option<StoredNull<'py>>,
    row_mean: Option<PyReadonlyArray1<'py, f64>>,
    tick: Option<Py<PyAny>>,
) -> PyResult<GlsOut<'py>> {
    let dom = &domain.inner;
    let row_mean = row_mean.as_ref().map(|r| r.as_slice()).transpose()?;
    let mean_last = row_mean.is_some();
    let (kernel, engine) = match kernel {
        "gls" => (Kernel::Gls, Engine::Gls { lam, mean_last }),
        "ridge" => (Kernel::Ridge, Engine::Ridge { lam, mean_last }),
        k => {
            return Err(PyValueError::new_err(format!(
                "kernel must be 'gls' or 'ridge', got {k:?}"
            )));
        }
    };
    let p = tfce_params(params)?;
    let tail = tail_of(tail)?;
    let y = views(y);
    let inp = inputs(&y, &rows, Some(&tested), &confounds)?;
    let m = inp.rows.len();
    let gram_in = match &gram {
        Some(g) if g.shape() != [m, m] || !g.is_c_contiguous() => {
            return Err(PyValueError::new_err(format!(
                "gram must be a C-contiguous ({m}, {m}) array, got shape {:?}",
                g.shape()
            )));
        }
        Some(g) => Some(g.as_slice()?),
        None => None,
    };
    let state = extend
        .as_ref()
        .map(|s| null_state(s, seed, p, tail, engine))
        .transpose()?;
    let tested = inp.tested.expect("tested is given");
    let (r, g) = stoppable(py, tick.as_ref(), threads, |run| {
        let cancel = || run.cancel();
        let mut opts = PermOpts::new(p, tail, seed, n_perm);
        opts.extend = state.as_ref();
        opts.cancel = Some(&cancel);
        opts.progress = Some(&run.done);
        opts.mean_last = mean_last;
        let store = inp.store(dom, true, row_mean)?;
        let g = gram_in.map_or_else(|| store.gram(), <[f64]>::to_vec);
        let problem = PermProblem::gls(dom, &store, &g, tested, lam, kernel, &opts)
            .map_err(|e| problem_err(e, &opts))?;
        run.start(&[&problem]);
        run_threads(&problem, problem.draws(), run.threads)
            .and_then(|null| finalize(&problem, &null))
            .map_err(err)
            .map(|r| (r, g))
    })??;
    let g = PyArray1::from_vec(py, g).reshape([m, m])?;
    Ok((inference_out(py, r, p.is_some()), g))
}

/// What `bca` returns: the shared-patterns tuple, the local tuple (maps over
/// centres) and `local_z` (one value per voxel).
type BcaOut<'py> = (
    InferenceOut<'py>,
    InferenceOut<'py>,
    Bound<'py, PyArray1<f64>>,
);

/// The shared-patterns and local tests of BCA
/// (`neurostats::PermProblem::bca_patterns` and `bca_searchlight`) on one
/// store: the data residualised against the confounds and the intercept.
///
/// Arguments as `ols`, with `tested` required, and: `row_mean`: each used
/// row's mean over all nodes of the raw data, one value per model row.
/// `layout`: the `Layout` of the same mask. `n_comp`: components per sphere.
/// `lam`: the shared-patterns `λ`, finite and `> 0`. `params`: the TFCE of
/// the local test, or `None` to score its map by the maximum. `extend`:
/// `None` or `(patterns, local)` stored nulls.
///
/// Shared patterns run under `two_sided` with no TFCE, the local test under
/// `positive`. Both problems are built before any draw runs; their errors
/// start `shared patterns: ` and `local: `. The store, the setups and the
/// draws run with the GIL released.
#[pyfunction]
#[pyo3(signature = (domain, y, rows, tested, confounds, row_mean, layout, n_comp, lam, params, seed, n_perm, threads, extend, tick=None))]
#[allow(clippy::too_many_arguments)]
fn bca<'py>(
    py: Python<'py>,
    domain: &PyDomain,
    y: &Bound<'py, PyAny>,
    rows: Option<PyReadonlyArray1<'py, u64>>,
    tested: PyReadonlyArray1<'py, f64>,
    confounds: Option<PyReadonlyArray2<'py, f64>>,
    row_mean: PyReadonlyArray1<'py, f64>,
    layout: &PyLayout,
    n_comp: usize,
    lam: f64,
    params: Option<TfceArgs>,
    seed: u64,
    n_perm: u64,
    threads: usize,
    extend: Option<(StoredNull<'py>, StoredNull<'py>)>,
    tick: Option<Py<PyAny>>,
) -> PyResult<BcaOut<'py>> {
    let (dom, lay) = (&domain.inner, &layout.inner);
    let p = tfce_params(params)?;
    let y = views(y);
    let inp = inputs(&y, &rows, Some(&tested), &confounds)?;
    let row_mean = row_mean.as_slice()?;
    let local_engine = Engine::BcaSearchlight {
        n_comp,
        stride: lay.stride(),
        radius_mm: lay.radius_mm(),
    };
    let (pattern_state, local_state) = match &extend {
        Some((a, b)) => (
            Some(null_state(
                a,
                seed,
                None,
                Tail::TwoSided,
                Engine::BcaPatterns { lam },
            )?),
            Some(null_state(b, seed, p, Tail::Positive, local_engine)?),
        ),
        None => (None, None),
    };
    let tested = inp.tested.expect("tested is given");
    let (pat, loc, local_z) = stoppable(py, tick.as_ref(), threads, |run| {
        let cancel = || run.cancel();
        let store = inp.store(dom, true, None)?;
        let scale = inp.max_column_norm(dom.n_nodes());
        let mut opts = PermOpts::new(None, Tail::TwoSided, seed, n_perm);
        opts.extend = pattern_state.as_ref();
        opts.cancel = Some(&cancel);
        opts.progress = Some(&run.done);
        let pat = PermProblem::bca_patterns(dom, &store, row_mean, scale, tested, lam, &opts)
            .map_err(|e| {
                PyValueError::new_err(format!("shared patterns: {}", problem_msg(e, &opts)))
            })?;
        let mut opts = PermOpts::new(p, Tail::Positive, seed, n_perm);
        opts.extend = local_state.as_ref();
        opts.cancel = Some(&cancel);
        opts.progress = Some(&run.done);
        let loc = PermProblem::bca_searchlight(lay, &store, row_mean, scale, tested, n_comp, &opts)
            .map_err(|e| PyValueError::new_err(format!("local: {}", problem_msg(e, &opts))))?;
        run.start(&[&pat, &loc]);
        let draws = |problem: &PermProblem<'_>| {
            run_threads(problem, problem.draws(), run.threads)
                .and_then(|null| finalize(problem, &null))
                .map_err(err)
        };
        Ok::<_, PyErr>((draws(&pat)?, draws(&loc)?, loc.local_z().to_vec()))
    })??;
    Ok((
        inference_out(py, pat, false),
        inference_out(py, loc, p.is_some()),
        PyArray1::from_vec(py, local_z),
    ))
}

/// `neurostats::null_z`: `(s_0 − mean_{b≥1} s_b) / sd_{b≥1} s_b` of a
/// per-draw statistic in draw order, the sd with divisor `B − 1`.
#[pyfunction]
fn null_z(null: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    neurostats::null_z(null.as_slice()?).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// `neurostats::p_adjust_bh`: Benjamini–Hochberg q of each p, in input order.
#[pyfunction]
fn p_adjust_bh<'py>(
    py: Python<'py>,
    p: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let q =
        neurostats::p_adjust_bh(p.as_slice()?).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(py, q))
}

/// `neurostats::p_fwe_t`: voxel FWE p of `stat` from the max-t null `max_t`
/// (any order), under the Python tail name.
#[pyfunction]
fn p_fwe_t<'py>(
    py: Python<'py>,
    max_t: PyReadonlyArray1<'py, f64>,
    stat: PyReadonlyArray1<'py, f64>,
    tail: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (m, s, tail) = (max_t.as_slice()?, stat.as_slice()?, tail_of(tail)?);
    let out = py.detach(|| neurostats::p_fwe_t(m, s, tail)).map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// `neurostats::p_fwe_tfce`: TFCE FWE p of `tfce` (the observed TFCE under
/// the tail) from the max-TFCE null `max_tfce` (any order).
#[pyfunction]
fn p_fwe_tfce<'py>(
    py: Python<'py>,
    max_tfce: PyReadonlyArray1<'py, f64>,
    tfce: PyReadonlyArray1<'py, f64>,
    tail: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (m, s, tail) = (max_tfce.as_slice()?, tfce.as_slice()?, tail_of(tail)?);
    let out = py
        .detach(|| neurostats::p_fwe_tfce(m, s, tail))
        .map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// `neurostats::q_fdr_bh`: Benjamini–Hochberg q over every node, from the
/// parametric Student-t p of `stat` with `df` degrees of freedom.
#[pyfunction]
fn q_fdr_bh<'py>(
    py: Python<'py>,
    stat: PyReadonlyArray1<'py, f64>,
    df: usize,
    tail: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (s, tail) = (stat.as_slice()?, tail_of(tail)?);
    let out = py
        .detach(|| neurostats::q_fdr_bh(s, df, tail))
        .map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// `neurostats::min_p_value`: the p of the smallest per-draw p over several
/// nulls of equal length, each in draw order with draw 0 the observed.
#[pyfunction]
fn min_p_value<'py>(py: Python<'py>, nulls: Vec<PyReadonlyArray1<'py, f64>>) -> PyResult<f64> {
    let slices = nulls
        .iter()
        .map(|a| a.as_slice())
        .collect::<Result<Vec<_>, _>>()?;
    py.detach(|| neurostats::min_p_value(&slices))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn _neurostats(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDomain>()?;
    m.add_class::<PyLayout>()?;
    m.add_function(wrap_pyfunction!(extent, m)?)?;
    m.add_function(wrap_pyfunction!(bca, m)?)?;
    m.add_function(wrap_pyfunction!(signed_t_z, m)?)?;
    m.add_function(wrap_pyfunction!(null_z, m)?)?;
    m.add_function(wrap_pyfunction!(p_adjust_bh, m)?)?;
    m.add_function(wrap_pyfunction!(tfce, m)?)?;
    m.add_function(wrap_pyfunction!(ols, m)?)?;
    m.add_function(wrap_pyfunction!(gls, m)?)?;
    m.add_function(wrap_pyfunction!(p_fwe_t, m)?)?;
    m.add_function(wrap_pyfunction!(p_fwe_tfce, m)?)?;
    m.add_function(wrap_pyfunction!(q_fdr_bh, m)?)?;
    m.add_function(wrap_pyfunction!(min_p_value, m)?)?;
    Ok(())
}
