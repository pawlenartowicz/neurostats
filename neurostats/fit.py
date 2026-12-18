"""``Fit``: a model fitted to the observed data, and the inference run after
it. The fit runs the compiled method on one draw, the data as observed; its
``fwe`` and ``tfce`` run the same method again on every draw."""

from __future__ import annotations

import operator

import numpy as np

from . import _arrays, _progress
from .behavior import Behavior, aligned
from .methods.tfce import check_tail, resolve_params
from .results.results import Results

# The per-node draw counts are 32-bit.
_MAX_DRAWS = 2**32 - 1
# Default seed of every inference.
SEED = 2809


def counts(seed, n_perm, n_jobs):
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


def stored(extend, method: str, settings: dict, rows, seed: int, n_perm: int):
    """The null of ``extend`` as the compiled module takes it, after the
    checks that it is a null of this call: a ``Results`` with draws, of the
    same method, settings, rows and seed, and fewer draws than ``n_perm``."""
    if not isinstance(extend, Results):
        raise ValueError(f"extend must be a Results, got {type(extend).__name__}")
    if extend.seed is None:
        raise ValueError("extend has no draws: it is the result of fdr()")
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
        _arrays.f64(extend._null_t),
        None if extend._null_tfce is None else _arrays.f64(extend._null_tfce),
        None if extend._exceed is None else _arrays.u32(extend._exceed),
        _arrays.f64(extend.stat),
        None if extend._tfce_map is None else _arrays.f64(extend._tfce_map),
        len(rows),
        extend.n_nuisance,
        extend.failed,
        None if extend._null_sum is None else _arrays.f64(extend._null_sum),
    )


def design(volume, behavior, method: str, *, score: bool, multi: bool = False):
    """``(rows, tested, confounds)`` of ``behavior`` against the rows of
    ``volume``: the rows paired (see ``behavior.aligned``), the rows with a
    missing value left out. ``rows`` is ``None`` (every row) or the uint64
    rows kept; ``tested`` is ``None`` when ``score`` is false, else 1-D, or
    2-D ``(n_used, k)`` with ``multi``."""
    if behavior is None:
        if score:
            raise ValueError(f"{method} needs a Behavior with a score")
        return None, None, None
    if not isinstance(behavior, Behavior):
        raise ValueError(f"behavior must be a Behavior, got {type(behavior).__name__}")
    if score and behavior.score is None:
        raise ValueError(f"{method} needs a Behavior with a score; this one has confounds only")
    if not score and behavior.score is not None:
        raise ValueError(f"{method} tests the intercept and takes confounds only; "
                         "this Behavior has a score")
    y, conf, absent = aligned(behavior, volume.n, volume.ids)
    if score:
        if y.ndim == 2 and not multi:
            raise ValueError(f"{method} takes one score; this Behavior has {y.shape[1]}")
        y = _arrays.columns(y, "score") if multi else _arrays.column(y, "score")
        if y.shape[1:] == (0,):
            raise ValueError("the Behavior has no score columns")
    return _arrays.complete_rows(volume.n, y, conf, absent)


class Fit:
    """A model fitted to the observed data, made by a method of a data class
    (``Volume.glm``, ``one_sample``, ``gls``, ``ridge``).
    Every problem with the data or the design was raised when it was made.

    Attributes:

    - ``method``: the name of the method.
    - ``settings``: ``c``, the number of confound columns given, and ``lam``
      for ``gls`` and ``ridge``, the float used; ``mean_as_confound: True``
      when that option is on (the key is absent when it is off).
    - ``stat``: the observed t map, signed, ``(V,)``; ``(k, V)`` with ``k``
      scores.
    - ``df``: degrees of freedom of the parametric p of ``stat``.
    - ``rows``: ``(n_used,)`` int64, the rows of the brain data used.
    - ``volume``: the data class it was fitted on.

    Inference runs after the fit and returns a new ``Results`` each call
    (with ``k`` scores a list of ``k``, in column order); the fit does not
    change:

    - :meth:`fwe`: voxel FWE from the max-t null; fills ``fwe`` and ``fdr``.
    - :meth:`tfce`: TFCE with max-TFCE FWE and voxel FWE from the same
      draws; fills ``tfce``, ``fwe`` and ``fdr``.
    - :meth:`fdr`: no shuffles; fills ``fdr``.

    Arguments of the inference:

    - ``n_perm``: the number of draws, the identity draw included, at most
      ``2**32 - 1``.
    - ``tail``: ``"positive"``, ``"negative"`` or ``"two_sided"``: which
      direction of ``stat`` (and of its TFCE) counts as evidence.
    - ``seed``: an integer in ``[0, 2**64)``, 2809 by default. Two calls with
      the same seed, ``n_perm`` and rows draw the same shuffles, which is what
      ``min_p_value`` needs.
    - ``n_jobs``: ``1`` (the default) uses one thread, ``-1`` uses every core,
      a positive integer ``k`` uses ``k`` threads, ``0`` or any other negative
      value raises ``ValueError``. A result has the same bits for every
      ``n_jobs``.
    - ``extend``: an earlier ``Results`` of the same method, settings,
      inference, rows and seed. ``n_perm`` is then the new total: only the
      draws the stored null lacks are run, and the result equals one run of
      ``n_perm`` draws bit for bit. ``extend`` itself is not changed. Each
      mismatch raises ``ValueError`` naming the field and both values. With
      ``k`` scores it is a list of ``k`` ``Results`` in column order, and the
      message names the column.
    - ``params`` (``tfce`` only): the TFCE settings, a preset name or a
      dict (see ``neurostats.tfce``).

    Every argument is checked before the draws start.

    With ``mean_as_confound`` each inference also tests the row mean
    against the score, into ``Results.mean``: after ``fwe`` and ``tfce`` it
    is ``volume.mean_test(behavior)`` with the same ``n_perm``, ``tail``,
    ``seed`` and ``n_jobs``; after ``fdr`` the same test with no shuffles
    (``fdr`` only). With ``extend`` the mean test runs
    all its draws again, so it equals one run of ``n_perm`` draws.
    """

    def __init__(self, volume, method: str, call, rows, tested, confounds, extra: dict,
                 multi: bool = False, mean: Fit | None = None):
        self.volume = volume
        self.method = method
        self._call = call
        self._rows = rows
        self._tested = tested
        self._conf = confounds
        self._extra = extra
        self._multi = multi
        self._mean = mean
        self.rows = _arrays.row_index(rows, volume.n)
        self.settings = {"c": 0 if confounds is None else confounds.shape[1], **extra}
        out = self._run(None, "two_sided", SEED, 1, 1, None, None)
        if multi:
            self.stat = np.stack([o[0] for o in out])
            # Every column has the design [1, confounds, score_j] of full rank.
            self.df = out[0][7]
            self._q = out[0][6]
        else:
            self.stat, self.df, self._q = out[0], out[7], out[6]

    def __repr__(self) -> str:
        return f"Fit(method={self.method!r}, n_used={len(self.rows)}, settings={self.settings})"

    def _run(self, args, tail, seed, n_perm, threads, stored_, tick):
        return self._call(self._rows, self._tested, self._conf, args, tail, seed, n_perm, threads,
                          stored_, tick=tick, **self._extra)

    def _infer(self, p, tail, seed, n_perm, n_jobs, extend):
        check_tail(tail)
        seed, n_perm, threads = counts(seed, n_perm, n_jobs)
        settings = {"tail": tail, "tfce": p is not None, "params": p, **self.settings}
        if extend is None:
            stored_ = None
        elif self._multi:
            stored_ = self._stored_each(extend, settings, seed, n_perm)
        else:
            stored_ = stored(extend, self.method, settings, self.rows, seed, n_perm)
        args = None if p is None else (p["e"], p["h"], p.get("start"), p.get("step"), p["weighting"])
        with _progress.draws("tfce" if p is not None else "fwe", 0.01) as tick:
            out = self._run(args, tail, seed, n_perm, threads, stored_, tick)
            mean = None if self._mean is None else self._mean.fwe(n_perm=n_perm, tail=tail, seed=seed, n_jobs=n_jobs)
        results = [
            Results(self.method, settings, self.rows, df, q, t, seed, len(max_t), failed, max_t, tfce_map,
                    max_tfce, exceed, sum_t, self.volume.origin, mean)
            for t, tfce_map, max_t, max_tfce, exceed, _, q, df, failed, sum_t in (out if self._multi else [out])
        ]
        return results if self._multi else results[0]

    def _stored_each(self, extend, settings, seed, n_perm):
        k = len(self.stat)
        if not isinstance(extend, list):
            raise ValueError(f"extend must be a list of {k} Results, got {type(extend).__name__}")
        if len(extend) != k:
            raise ValueError(f"extend has {len(extend)} results, the Behavior has {k} scores")
        out = []
        for j, e in enumerate(extend):
            try:
                out.append(stored(e, self.method, settings, self.rows, seed, n_perm))
            except ValueError as exc:
                raise ValueError(f"column {j}: {exc}") from exc
        return out

    def fwe(self, *, n_perm: int = 5000, tail: str = "two_sided", seed: int = SEED, n_jobs: int = 1,
            extend=None):
        """Voxel FWE from the max-t null over ``n_perm`` draws; also FDR.
        Returns ``Results`` with ``fwe`` and ``fdr``."""
        return self._infer(None, tail, seed, n_perm, n_jobs, extend)

    def tfce(self, *, params="exact", n_perm: int = 5000, tail: str = "two_sided", seed: int = SEED,
             n_jobs: int = 1, extend=None):
        """TFCE with max-TFCE FWE, and voxel FWE from the same draws; also
        FDR. Returns ``Results`` with ``tfce``, ``fwe`` and ``fdr``."""
        return self._infer(resolve_params(params), tail, seed, n_perm, n_jobs, extend)

    def fdr(self, *, tail: str = "two_sided"):
        """FDR from the parametric p of ``stat``, with no shuffles. Returns
        ``Results`` with ``fdr`` only."""
        check_tail(tail)
        settings = {"tail": tail, "tfce": False, "params": None, **self.settings}
        stats = self.stat if self._multi else [self.stat]
        mean = None if self._mean is None else self._mean.fdr(tail=tail)
        results = [Results(self.method, settings, self.rows, self.df, self._q, t, origin=self.volume.origin,
                           mean=mean)
                   for t in stats]
        return results if self._multi else results[0]
