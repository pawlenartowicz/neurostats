"""``BrainData``: brain data masked once, and the methods that test a
behaviour against them. Every method shares :meth:`BrainData._run`, which
checks the common arguments, applies the rules of ``extend`` and wraps what
the compiled module returns in a ``Result``."""

from __future__ import annotations

import math
import numbers
import operator
from functools import cached_property

from . import _arrays, _io
from . import _neurostats as _core
from ._arrays import Array
from ._result import Result
from ._tfce import Domain, check_tail, resolve_params

# The per-node draw counts are 32-bit.
_MAX_DRAWS = 2**32 - 1
# Default seed of every method.
SEED = 2809


def _counts(seed, n_perm, n_jobs):
    """``(seed, n_perm, threads)`` checked; ``threads`` is what the compiled
    module takes (0 for every core)."""
    try:
        seed, n_perm, n_jobs = operator.index(seed), operator.index(n_perm), operator.index(n_jobs)
    except TypeError as e:
        raise ValueError(f"seed, n_perm and n_jobs must be integers: {e}") from e
    if not 1 <= n_perm <= _MAX_DRAWS:
        raise ValueError(f"n_perm must be in [1, {_MAX_DRAWS}], got {n_perm}")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError(f"n_jobs must be -1 (all cores) or a positive integer, got {n_jobs}")
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed must be in [0, 2**64), got {seed}")
    return seed, n_perm, 0 if n_jobs == -1 else n_jobs


def _stored(extend: Result, method: str, settings: dict, rows, seed: int, n_perm: int):
    """The null of ``extend`` as the compiled module takes it, after the
    checks that it is a null of this call: same method, settings, rows and
    seed, and fewer draws than ``n_perm``."""
    if extend.method != method:
        raise ValueError(f"extend is a result of {extend.method}, not of {method}")
    if extend.settings != settings:
        keys = sorted(k for k in settings.keys() | extend.settings.keys()
                      if settings.get(k) != extend.settings.get(k))
        raise ValueError("settings are not those of extend: " + "; ".join(
            f"{k} is {settings.get(k)!r} here and {extend.settings.get(k)!r} in extend" for k in keys))
    if not _arrays.same(rows, extend.rows):
        raise ValueError(
            f"rows are not those of extend: this call uses {len(rows)} rows, extend used "
            f"{len(extend.rows)}" + (", other ones" if len(rows) == len(extend.rows) else "")
        )
    if seed != extend.seed:
        raise ValueError(f"seed {seed} is not the seed of extend ({extend.seed})")
    if n_perm <= extend.n_perm:
        raise ValueError(
            f"extend already has {extend.n_perm} draws; n_perm is the total number of draws "
            f"and must be larger, got {n_perm}"
        )
    if method == "one_sample" and n_perm >= 2 ** len(rows):
        raise ValueError(
            f"n_perm {n_perm} >= 2**{len(rows)} would enumerate every sign pattern, which is "
            "another null than the random sign flips of extend; run it without extend"
        )
    return (
        _arrays.f64(extend.null_max_t),
        None if extend.null_max_tfce is None else _arrays.f64(extend.null_max_tfce),
        None if extend.exceed_tfce is None else _arrays.u32(extend.exceed_tfce),
        _arrays.f64(extend.t),
        None if extend.tfce is None else _arrays.f64(extend.tfce),
        len(rows),
        extend.q,
        extend.failed,
        None if extend.null_sum is None else _arrays.f64(extend.null_sum),
    )


def _check_lam(lam):
    """``lam`` checked: ``None`` (the default, resolved once the rows used are
    known) or a finite number ``> 0``, returned as a float."""
    if lam is None:
        return None
    if isinstance(lam, bool) or not isinstance(lam, numbers.Real) or not (
            math.isfinite(lam) and lam > 0):
        raise ValueError(f"lam must be a finite number > 0, or None for n_nodes / n_used; got {lam!r}")
    return float(lam)


def _stored_each(extend, method: str, settings: dict, rows, seed: int, n_perm: int, k: int):
    """``extend`` of a call with ``k`` columns: a list of ``k`` Results, each
    checked by :func:`_stored`; a failure names the column."""
    if not isinstance(extend, list):
        raise ValueError(f"extend must be a list of {k} Results, got {type(extend).__name__}")
    if len(extend) != k:
        raise ValueError(f"extend has {len(extend)} results, y has {k} columns")
    out = []
    for j, e in enumerate(extend):
        try:
            if not isinstance(e, Result):
                raise ValueError(f"extend must be a Result, got {type(e).__name__}")
            out.append(_stored(e, method, settings, rows, seed, n_perm))
        except ValueError as exc:
            raise ValueError(f"column {j}: {exc}") from exc
    return out


def _require_y(y) -> None:
    """``None`` is how ``one_sample`` asks for the intercept; a method that
    tests ``y`` refuses it."""
    if y is None:
        raise ValueError("y must be 1-D, one value per row of data, got None")


class BrainData:
    """Brain data and their space, masked once, with the methods that test a
    behaviour against them. Each method returns a new ``Result`` (``bca`` a ``BcaResult``).

    ``data`` and ``space``:

    - a ``Domain`` and an ``(n, V)`` array: used as they are; ``origin`` is
      ``None``;
    - a fitted masker and images: ``masker.transform(images)``;
    - a fitted masker and an ``(n, V)`` array: the array as it is;
    - a mask image and images: masked with a nilearn ``NiftiMasker`` built on
      that mask (the only case that imports nilearn);
    - a mask image and an ``(n, V)`` array: the array as it is.

    With a masker or a mask image the ``Domain`` is built from the mask
    (``masker.mask_img_``, or the mask image): a voxel is in the mask when its
    value is non-zero and finite, which is nilearn's rule. Node order is
    C-order over the mask, the column order of ``NiftiMasker.transform``
    (checked against nilearn 0.14.1 in
    ``tests/test_io.py::test_node_order_is_the_column_order_of_niftimasker_transform``).

    A masker is an object with ``transform`` and ``inverse_transform``; it is
    fitted when it also has ``mask_img_``. An image is an object with
    ``affine`` and ``dataobj``. Images as ``data`` are one image, one file
    name, or a list of them: whatever the masker's ``transform`` takes and
    turns into ``(n, V)``. An array is 2-D, one row per subject and one
    column per node. A C-contiguous float32 or float64 array (a NumPy memory
    map too) is kept as it is, with no copy, and read in place by every
    method; anything else is converted to float64.

    ``conn``: 6, 18 or 26, the voxel connectivity of the ``Domain`` built
    from a masker or a mask image; ``None`` is 6. It must be left as ``None``
    with a ``Domain``.

    Attributes:

    - ``y``: the ``(n, V)`` brain data, as given (no NaN handling);
    - ``domain``: the ``Domain``;
    - ``origin``: the masker or mask image given as ``space``, or ``None``;
    - ``n``, ``n_nodes``: the number of rows and of nodes;
    - ``mean``: ``(n,)`` float64, each row's mean over all ``V`` nodes,
      computed in float64 when first read and kept.

    ``mean`` and other values derived from ``y`` are computed once and kept.
    Changing ``y`` in place after construction makes them wrong; this is not
    checked.

    Raises ``ValueError`` for images with no ``space`` or with a ``Domain``,
    a masker that is not fitted, a masker whose ``mask_img_`` is not an image
    (a surface masker), a ``space`` of another kind, a mask that is not 3-D,
    and data that are not ``(n, V)``.

    Arguments every method shares:

    - ``y``: the behaviour, one value per row of the data, 1-D. ``ols``
      also takes a 2-D ``(n, k)``, one tested regressor per column, and
      returns a list of ``k`` ``Result``s.
    - ``confounds``: ``(n, c)``, ``(n,)`` for one column, or ``None``; no
      constant column is needed. A column that is a combination of earlier
      ones is dropped, and so is a constant column when a regressor is
      tested. A row whose ``y`` value or any confound value is NaN is left
      out, with a ``UserWarning`` that states how many; ``Result.rows`` holds
      the rows used, and those rows of the data are read without a copy. An
      infinite value in ``y`` or ``confounds`` raises ``ValueError``.
    - ``tail``: ``"positive"``, ``"negative"`` or ``"two_sided"``: which
      direction of ``t`` (and of its TFCE) counts as evidence; see
      ``Result``.
    - ``seed``: an integer in ``[0, 2**64)``, 2809 by default. Two calls with
      the same seed, ``n_perm`` and rows draw the same shuffles, which is what
      ``min_p_value`` needs.
    - ``n_perm``: the number of draws, the identity draw included, at most
      ``2**32 - 1``.
    - ``n_jobs``: ``1`` (the default) uses one thread, ``-1`` uses every core,
      a positive integer ``k`` uses ``k`` threads, ``0`` or any other negative
      value raises ``ValueError``. A result has the same bits for every
      ``n_jobs``.
    - ``extend``: an earlier ``Result`` of the same method, ``settings``,
      rows and seed. ``n_perm`` is then the new total: only the draws the
      stored null lacks are run, and the result equals one run of ``n_perm``
      draws bit for bit. ``extend`` itself is not changed. Each mismatch
      raises ``ValueError`` naming the field and both values. For a 2-D
      ``y`` of ``ols`` it is a list of ``k`` ``Result``s in column order, and
      the message names the column.

    Every problem with the inputs raises ``ValueError``. The settings
    (``tfce``, ``params``, ``tail``, ``seed``, ``n_perm``, ``n_jobs``) are
    checked before the behaviour is read, and every argument before the
    permutation run starts.
    """

    def __init__(self, data, space=None, *, conn: int | None = None):
        self.y, self.domain, self.origin = _io.masked(data, space, conn)
        # Gram matrices of the data, one per set of rows and confounds.
        self._gram: dict = {}

    @property
    def n(self) -> int:
        return self.y.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.domain.n_nodes

    @cached_property
    def mean(self) -> Array:
        return _arrays.row_mean(self.y)

    @cached_property
    def _mean_domain(self) -> Domain:
        """One node and no edges: the domain of ``mean_test``."""
        return Domain.from_csr([0, 0], [])

    def __repr__(self) -> str:
        return f"BrainData(n={self.n}, n_nodes={self.n_nodes}, origin={type(self.origin).__name__})"

    def _run(self, method: str, call, y, confounds, *, tfce, params, tail, seed, n_perm, n_jobs,
             extend, multi: bool = False, **extra) -> Result | list[Result]:
        """Check the shared arguments, run ``call`` and wrap its output.

        ``call(rows, tested, confounds, params, tail, seed, n_perm, threads,
        extend)`` runs the compiled method and returns the tuple of
        ``_core.ols``: ``(t, tfce, max_t, max_tfce, exceed, n, q, df,
        failed, sum_t)``.
        ``rows`` is ``None`` or the uint64 rows kept; ``params`` is ``None``
        or ``(e, h, start, step, weighting)``. ``y`` is ``None`` when the
        intercept is tested. ``extra`` are method settings that go into
        ``Result.settings`` beside ``tail``, ``tfce``, ``params`` and ``c``,
        and are passed to ``call`` as keywords; a callable value is a default
        that depends on the rows, replaced by its value at ``n_used``.

        With ``multi``, ``y`` is 2-D ``(n, k)``, ``call`` gets the tested
        columns as ``(n_used, k)`` and returns a list of ``k`` such tuples,
        ``extend`` is a list of ``k`` Results, and the return is a list of
        ``k`` Results.
        """
        if not isinstance(tfce, bool):
            raise ValueError(f"tfce must be True or False, got {tfce!r}")
        p = resolve_params(params) if tfce else None
        check_tail(tail)
        seed, n_perm, threads = _counts(seed, n_perm, n_jobs)
        if not multi and extend is not None and not isinstance(extend, Result):
            raise ValueError(f"extend must be a Result, got {type(extend).__name__}")
        if y is not None:
            y = _arrays.columns(y, "y") if multi else _arrays.column(y, "y")
            if y.shape[1:] == (0,):
                raise ValueError("y has no columns")
        rows, y, confounds = _arrays.complete_rows(
            self.n,
            y,
            None if confounds is None else _arrays.columns(confounds, "confounds"),
        )
        used = _arrays.row_index(rows, self.n)
        extra = {k: v(len(used)) if callable(v) else v for k, v in extra.items()}
        settings = {"tail": tail, "tfce": tfce, "params": p,
                    "c": 0 if confounds is None else confounds.shape[1], **extra}
        if extend is None:
            stored = None
        elif multi:
            stored = _stored_each(extend, method, settings, used, seed, n_perm, y.shape[1])
        else:
            stored = _stored(extend, method, settings, used, seed, n_perm)
        args = None if p is None else (p["e"], p["h"], p.get("start"), p.get("step"), p["weighting"])
        out = call(rows, y, confounds, args, tail, seed, n_perm, threads, stored, **extra)
        results = [
            Result(method, settings, used, seed, len(max_t), df, q, failed, t, tfce_map, max_t,
                   max_tfce, exceed, sum_t, self.origin)
            for t, tfce_map, max_t, max_tfce, exceed, _, q, df, failed, sum_t in (out if multi else [out])
        ]
        return results if multi else results[0]

    def _ols_call(self, rows, tested, *args):
        return self._core_ols(self.domain._core, self.y, rows, tested, *args)

    @staticmethod
    def _core_ols(domain, source, rows, tested, *args):
        """``_core.ols`` with the tested array of ``_run`` (``None``, 1-D or
        2-D ``(n_used, k)``): the list of ``k`` tuples for a 2-D one, else the
        one tuple."""
        many = tested is not None and tested.ndim == 2
        *rest, stored = args
        if not many and stored is not None:
            stored = [stored]
        out = _core.ols(domain, source, rows, None if tested is None else _arrays.by_column(tested),
                        *rest, stored)
        return out if many else out[0]

    def ols(self, y, confounds=None, *, tfce: bool = True, params="exact", tail: str = "two_sided",
            seed: int = SEED, n_perm: int = 5000, n_jobs: int = 1,
            extend: Result | list[Result] | None = None) -> Result | list[Result]:
        """Permutation inference for one linear model per node: the t map,
        voxel FWE, FDR and, with ``tfce=True``, TFCE with max-TFCE FWE.

        Model: ``brain ~ y + confounds + intercept``, the same design at every
        node; the statistic is the t of ``y``. The t is
        ``b * sqrt((n - q - 1) / (1 - b**2))``, with ``b`` the dot product of
        the node's residualised unit-length data and the draw's
        ``z_b / norm(z_b)``, and ``q`` the number of nuisance columns (the
        confounds kept, plus the intercept). For the unpermuted data this is
        the ordinary least-squares t. A node with no residual variance is a
        perfect fit and gets ``t = ±inf`` by the sign of ``b``. ``df = n_used - q - 1 = n_used - rank([1, confounds, y])``:
        ``n_used - 2`` without confounds.

        Draws: with ``Q`` the orthonormal basis of ``[1, confounds]``,
        ``e = y - Q Q'y`` is the part of ``y`` outside that span; draw ``b``
        uses ``z_b = (I - Q Q') e[perm_b]``, and the brain data stay fixed
        (the Smith method; Winkler et al. 2014, NeuroImage 92:381). A draw
        with ``z_b`` in that span is a failed draw: its map is NaN, counted
        in ``Result.failed`` and as extreme in every p. Draw 0 is the data as
        observed; draw ``b >= 1`` is permutation ``b`` of
        ``gen_resample_indices`` of the Rust crate commonstats over the rows
        used, so every method with the same seed, ``n_perm`` and rows draws
        the same shuffles.

        GM-adjusted OLS is ``bd.ols(y, confounds=np.c_[Z, bd.mean])``: each
        row's mean over the mask as one more confound.

        A 2-D ``y`` of shape ``(n, k)`` tests ``k`` regressors and returns a
        list of ``k`` ``Result``s in column order; ``(n, 1)`` gives a list of
        one, ``k = 0`` raises ``ValueError``. Column ``j`` is fitted as
        ``brain ~ y[:, j] + confounds + intercept``: the other columns are not
        confounds of it. A row with a NaN in any column of ``y`` or in the
        confounds is left out of every column, so all results have the same
        ``rows``. Result ``j`` equals ``bd.ols(y[:, j], confounds, ...)`` bit
        for bit, and every column gets the same shuffle per draw. FWE is per
        regressor: the null of column ``j`` is the per-draw maximum over the
        nodes of its own map, with no correction across regressors;
        ``min_p_value(rs)`` gives one whole-brain p across the ``k``
        regressors. Errors of any column are raised before any draw and name
        the column.

        ``tfce``: ``False`` skips the TFCE stage; ``tfce``,
        ``null_max_tfce``, ``exceed_tfce``, ``p_fwe_tfce`` and ``p_tfce`` of
        the result are then ``None``, and ``params`` is not read.
        ``params``: the TFCE settings, a preset name or a dict (see
        :func:`tfce`). The other
        arguments are described on ``BrainData``.

        Checked against nilearn 0.14.1 ``permuted_ols(..., tfce=True)``: under
        ``params="nilearn"`` the t map and the TFCE map agree to a relative
        1e-10, and ``p_fwe_tfce`` and ``p_fwe`` (nilearn's ``logp_max_tfce``
        and ``logp_max_t``) agree within the 4-sigma Monte Carlo band of two
        runs (``tests/test_ols.py::test_matches_nilearn_permuted_ols``).
        With a 2-D ``y`` the same holds per column against ``permuted_ols``
        with an ``(n, 2)`` ``tested_vars``
        (``tests/test_ols.py::test_two_columns_match_nilearn_permuted_ols``).
        nilearn's ``n_perm`` does not count the unpermuted data, so
        ``n_perm=B`` here corresponds to ``n_perm=B - 1`` there. The engine's
        t is checked against one normal-equations fit per node and per draw
        (``tests/ols_oracle.rs::o3_draw_statistics_match_per_draw_fits``),
        and its max-t null against a naive loop over those fits
        (``tests/ols_oracle.rs::o4_inference_matches_a_naive_loop``).
        ``q_fdr`` is checked against scipy
        (``tests/test_ols.py::test_q_fdr_matches_scipy``).
        """
        _require_y(y)
        return self._run("ols", self._ols_call, y, confounds, tfce=tfce, params=params, tail=tail,
                         seed=seed, n_perm=n_perm, n_jobs=n_jobs, extend=extend,
                         multi=_arrays.ndim(y) >= 2)

    def one_sample(self, confounds=None, *, tfce: bool = True, params="exact",
                   tail: str = "two_sided", seed: int = SEED, n_perm: int = 5000, n_jobs: int = 1,
                   extend: Result | None = None) -> Result:
        """Permutation inference for the intercept of one linear model per
        node: the one-sample test, with the outputs of :meth:`ols`.

        Model: ``brain ~ intercept + confounds``; the statistic is the t of
        the intercept, which without confounds is the one-sample t
        ``mean / sqrt(var / n)`` with ``ddof = 1``. The t is
        ``b * sqrt((n - q - 1) / (1 - b**2 - a2))``, with ``b`` the dot
        product of the node's residualised unit-length data and the
        residualised, sign-flipped intercept column, ``a2`` the part of the
        node's variance the sign-flipped nuisance columns take in that draw,
        and ``q`` the confounds kept.
        ``df = n_used - q - 1 = n_used - rank([1, confounds])``:
        ``n_used - 1`` without confounds. A constant confound makes the
        tested intercept degenerate and raises ``ValueError``.

        Draws: the rows are sign-flipped (``gen_sign_flips`` of the Rust crate commonstats).
        When ``2**n_used <= n_perm`` every one of the ``2**n_used`` sign
        patterns is enumerated instead, and ``Result.n_perm`` is
        ``2**n_used``; such a null is complete and ``extend`` cannot
        continue it, nor continue a random null into an enumeration. Draw 0
        is the data as observed. Sign flips are another family of draws than
        the permutations of every other method, so ``min_p_value`` does not
        combine a one-sample result with them.

        Arguments as :meth:`ols`, with no ``y``.

        Checked against nilearn 0.14.1 ``permuted_ols`` with a column of ones
        as the tested variable
        (``tests/test_ols.py::test_matches_nilearn_permuted_ols``, the
        intercept cases) and against MNE-Python 1.12.1 for the enumeration
        (``tests/perm_oracle.rs::g5_exact_enumeration_matches_mne``).
        """
        return self._run("one_sample", self._ols_call, None, confounds, tfce=tfce, params=params,
                         tail=tail, seed=seed, n_perm=n_perm, n_jobs=n_jobs, extend=extend)

    def mean_test(self, y, confounds=None, *, tail: str = "two_sided", seed: int = SEED,
                  n_perm: int = 5000, n_jobs: int = 1, extend: Result | None = None) -> Result:
        """Permutation test of each row's mean over the brain against the
        behaviour: one whole-brain p, no map.

        Model: ``bd.mean ~ y + confounds + intercept``; the statistic is the t
        of ``y``. It is the engine of :meth:`ols` on one node whose data are
        ``bd.mean`` over the rows used, with no TFCE, so ``t``, ``p_fwe`` and
        ``q_fdr`` have one value, ``p`` is ``p_fwe[0]`` (on one node the
        max-t null is the null of the node), and ``null_max_t`` holds the
        tested t quantity of each draw. ``df = n_used - rank([1, confounds,
        y])``. Without confounds the test is that of ``|r|``, the correlation
        of ``y`` with the row mean, which is monotone in ``|t|``.

        Draws: those of :meth:`ols` for the same seed, ``n_perm`` and rows, so
        ``min_p_value([bd.ols(y), bd.mean_test(y)])`` combines them exactly.

        ``Result.to_nilearn`` refuses a mean test: there is no map. The
        arguments are described on ``BrainData``.

        Checked: the t against ``scipy.stats.linregress`` and least squares
        (``tests/test_mean_test.py``); the draws against :meth:`ols` on a
        one-node ``BrainData`` of ``bd.mean``
        (``tests/test_mean_test.py::test_mean_test_shares_draws_with_ols``).
        """
        def call(*args):
            # The (n, 1) store of one node; built here so that the settings
            # are checked before the mean is first computed.
            return self._core_ols(self._mean_domain._core, _arrays.columns(self.mean, "mean"), *args)

        _require_y(y)
        return self._run("mean_test", call, y, confounds, tfce=False, params=None, tail=tail,
                         seed=seed, n_perm=n_perm, n_jobs=n_jobs, extend=extend)

    def _gls_run(self, kernel: str, y, confounds, lam, **kw) -> Result:
        """``gls`` or ``ridge``: the shared checks, then ``_core.gls`` with the
        Gram matrix of these rows and confounds, built once and kept in
        ``self._gram``."""
        _require_y(y)
        lam = _check_lam(lam)

        def call(rows, tested, conf, *args, lam):
            # G changes with the rows and with the confounds (each voxel is
            # residualised and rescaled), so both are in the key; lam is not.
            key = (None if rows is None else rows.tobytes(),
                   None if conf is None else (conf.shape, conf.tobytes()))
            out, gram = _core.gls(self.domain._core, self.y, rows, tested, conf, lam, kernel,
                                  self._gram.get(key), *args)
            self._gram.setdefault(key, gram)
            return out

        if lam is None:
            lam = lambda n_used: self.n_nodes / n_used  # noqa: E731
        return self._run(kernel, call, y, confounds, lam=lam, **kw)

    def gls(self, y, confounds=None, *, lam: float | None = None, tfce: bool = True,
            params="exact", tail: str = "two_sided", seed: int = SEED, n_perm: int = 5000,
            n_jobs: int = 1, extend: Result | None = None) -> Result:
        """Permutation inference for the GLS t map of ``y``: each node's
        association with ``y``, with the subjects weighted by their
        whole-brain similarity; voxel FWE, FDR and, with ``tfce=True``, TFCE
        with max-TFCE FWE, as :meth:`ols`.

        Statistic: ``Q`` the orthonormal basis of ``[1, confounds]``, ``d_j``
        node ``j`` residualised against ``Q`` and scaled to unit length,
        ``G = D D'`` the subject Gram matrix of those columns,
        ``M = inv(G + lam I)``, ``z`` the residualised (shuffled) ``y``.
        ``r_j = z'M d_j / sqrt(z'M z * d_j'M d_j)``, the correlation of ``z``
        and ``d_j`` in the inner product of ``M``, and
        ``t_j = r_j * sqrt(df / (1 - r_j**2))``. A node with no variance left
        after the confounds gets ``t = 0``; a node with ``1 - r_j**2`` at
        rounding level is a perfect fit and gets ``t = ±inf`` by the sign of
        ``r_j``. ``df = n_used - rank([1, confounds]) - 1``: ``n_used - 2``
        without confounds. Without confounds ``sqrt(n_used - 1) * r_j`` is the
        Wald Z of OSCA ``--moa`` (Couvy-Duchesne et al. 2022, J Med Imaging
        9:052404; Zhang et al. 2019, Genome Biol 20:107) with
        ``cov(y) = kappa (G + lam I)``, ``kappa`` the REML scale at ``lam``.

        ``lam``: the ``lam`` of ``G + lam I``, a finite number ``> 0``;
        ``None`` (the default) is ``n_nodes / n_used``. It is fixed for the
        call, not estimated, and ``settings["lam"]`` holds the value used.

        Draws: the scheme of :meth:`ols`, ``e = y - Q Q'y``; draw ``b`` takes
        ``z = (I - Q Q') e[perm_b]`` with the permutation ``perm_b`` of
        :meth:`ols` for the same seed, ``n_perm`` and rows, so
        ``min_p_value`` combines this result with ``ols``, ``ridge`` and
        ``mean_test`` results of the same draws. A draw whose shuffled ``y``
        lies in the span of ``[1, confounds]`` (a binary ``y`` and a binary
        confound can do that) is a failed draw: its map is NaN (a node with
        no variance left stays 0), counted in ``Result.failed`` and as
        extreme in every p.

        ``q_fdr`` uses the Student-t p of ``t`` with ``df``. That p is a
        convention here: the null of the GLS ``t`` is not exactly Student t.
        The permutation p-values (``p_fwe``, ``p_fwe_tfce``, ``p_tfce``) are
        the test.

        ``G`` is built from the data once per set of rows and confounds and
        kept on the ``BrainData``; ``gls`` and ``ridge`` calls on the same
        rows and confounds reuse it, whatever ``lam``. Other arguments as
        :meth:`ols`.

        Checked in the Rust crate against a dense computation with
        ``inv(G + lam I)``, per draw, and against OSCA's ``b / se`` written
        out (``tests/gls_oracle.rs``); the observed ``t`` against NumPy here
        (``tests/test_gls.py``).
        """
        return self._gls_run("gls", y, confounds, lam, tfce=tfce, params=params, tail=tail,
                             seed=seed, n_perm=n_perm, n_jobs=n_jobs, extend=extend)

    def ridge(self, y, confounds=None, *, lam: float | None = None, tfce: bool = True,
              params="exact", tail: str = "two_sided", seed: int = SEED, n_perm: int = 5000,
              n_jobs: int = 1, extend: Result | None = None) -> Result:
        """Permutation inference for the ridge t map of ``y``: the outputs of
        :meth:`gls`, with another statistic from the same ``M``.

        Statistic: with ``Q``, ``d_j``, ``G``, ``M`` and ``z`` as in
        :meth:`gls`, ``r_j = z'M d_j / (||z|| * ||M d_j||)``, the correlation
        of ``z`` with ``M d_j``, and ``t_j = r_j * sqrt(df / (1 - r_j**2))``
        with ``df`` as in :meth:`gls`. ``lam``, the draws, the zero maps, the
        convention status of ``q_fdr`` and the cache of ``G`` are those of
        :meth:`gls`; ``Result.method`` is ``"ridge"``, so a ``ridge`` result
        does not ``extend`` a ``gls`` one.

        Checked as :meth:`gls` (``tests/gls_oracle.rs``,
        ``tests/test_gls.py``).
        """
        return self._gls_run("ridge", y, confounds, lam, tfce=tfce, params=params, tail=tail,
                             seed=seed, n_perm=n_perm, n_jobs=n_jobs, extend=extend)

    def bca(self, y, confounds=None, *, radius_mm: float = 6.0, stride: int = 2,
            n_comp: int = 5, lam: float | None = None, params="exact",
            seed: int = SEED, n_perm: int = 5000, n_jobs: int = 1, extend=None):
        """BCA (brain component analysis): the behaviour ``y`` tested against
        the brain in three parts on the same draws, and which part carries the
        effect. Returns a ``BcaResult``.

        The three tests, each a ``Result`` in ``BcaResult.tests``:

        - ``"shift"``, a shift of the whole brain: :meth:`mean_test`,
          two-sided.
        - ``"patterns"``, brain-wide shared patterns beyond that shift: with
          ``d_v`` each voxel residualised against the confounds and the
          intercept, the row mean projected out and unit norm, and
          ``G = D D' = U diag(e) U'``, the map is the correlation of ``y``
          and ``d_v`` in the inner product of ``G (G + lam I)^-1`` (weights
          ``e / (e + lam)`` on every component), as a t with
          ``df = n_used - q - 2``. Per-draw statistic: the sum over voxels of
          ``t**2 / df`` (``Result.null_sum``). No direction: run two-sided.
        - ``"local"``, a local effect, by a searchlight on the same demeaned
          data: sphere centres every ``stride`` voxels per axis; per centre,
          the top ``n_comp`` principal components of the mask voxels within
          ``radius_mm`` (world mm); ``R^2`` of ``y`` (residualised the same
          way) on them, as the one-sided normal z of its F upper tail p with
          ``n_comp`` and ``n_used - q - 1 - n_comp`` df. TFCE of that map
          over the centre grid (6 neighbours) under ``params``, positive
          tail. Per-draw statistic: the max TFCE. Its maps hold one value
          per centre.

        Draws: those of :meth:`ols` for the same seed, ``n_perm`` and rows,
        shared by the three tests, so ``BcaResult.p`` is ``min_p_value`` of
        the three, and each combines with other methods' results.

        ``radius_mm``: sphere radius, 6 mm. ``stride``: centres every
        ``stride`` voxels, 2 (1 = every voxel). ``n_comp``: components per
        sphere (default 5), at most ``n_used - q - 2``. ``lam``: the
        shared-patterns ``lam``, ``None`` for ``n_nodes / n_used``. The
        other arguments are described on ``BrainData``; ``extend`` is an
        earlier ``BcaResult`` of the same settings.

        Memory: the components of every centre are kept for the run,
        ``n_centres * n_comp * n_used`` float64 (about 1 GB for 26,000
        centres, 5 components and 926 subjects).

        ``BrainData`` must come from a fitted masker or a mask image: the
        spheres need the affine. Every check runs before any draw.

        Checked in the Rust crate against NumPy and SciPy
        (``tests/bca_oracle.rs::patterns_matches_numpy``,
        ``::searchlight_matches_numpy``, the draws in
        ``::bca_draw_is_the_observed_draw_of_the_shuffled_behaviour``); here
        the combination, the voxel maps, the extent map, ``extend``, saving
        and the print (``tests/test_bca.py``).
        """
        from . import _bca

        return _bca.run(self, y, confounds, radius_mm=radius_mm, stride=stride, n_comp=n_comp,
                        lam=lam, params=params, seed=seed, n_perm=n_perm, n_jobs=n_jobs,
                        extend=extend)
