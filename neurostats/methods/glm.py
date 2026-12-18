"""``glm``, ``one_sample`` and ``mean_test``: the linear model of every node,
its intercept, and the linear model of each row's mean over the brain. The
first two return a ``Fit``, ``mean_test`` its ``Results``; the docs are on the
``Volume`` methods."""

from __future__ import annotations

import warnings

from .. import _arrays
from .. import _neurostats as _core
from ..fit import Fit, design


def core_ols(domain, source, rows, tested, *args, row_mean=None, tick=None):
    """``_core.ols`` with the tested array of ``Fit`` (``None``, 1-D or 2-D
    ``(n_used, k)``): the list of ``k`` tuples for a 2-D one, else the one
    tuple."""
    many = tested is not None and tested.ndim == 2
    *rest, stored = args
    if not many and stored is not None:
        stored = [stored]
    out = _core.ols(domain, source, rows, None if tested is None else _arrays.by_column(tested),
                    *rest, stored, row_mean=row_mean, tick=tick)
    return out if many else out[0]


def check_mean_as_confound(mean_as_confound, behavior) -> dict:
    """The ``extra`` settings of ``Fit`` for ``mean_as_confound``, checked:
    ``{"mean_as_confound": True}`` when it is on, ``{}`` when it is off, so a
    plain fit keeps its settings."""
    if not isinstance(mean_as_confound, bool):
        raise ValueError(f"mean_as_confound must be True or False, got {mean_as_confound!r}")
    score = getattr(behavior, "score", None)
    if mean_as_confound and score is not None and score.ndim == 2:
        raise ValueError(f"mean_as_confound takes one score; this Behavior has {score.shape[1]}")
    return {"mean_as_confound": True} if mean_as_confound else {}


def row_mean(volume, rows, mean_as_confound):
    """``volume.mean`` over the rows used, or ``None`` without the option."""
    if not mean_as_confound:
        return None
    return volume.mean if rows is None else volume.mean[rows]


def glm(volume, behavior, mean_as_confound=False) -> Fit:
    extra = check_mean_as_confound(mean_as_confound, behavior)
    multi = behavior is not None and getattr(behavior, "score", None) is not None and behavior.score.ndim == 2
    rows, y, conf = design(volume, behavior, "glm", score=True, multi=multi)

    def call(rows, tested, *args, mean_as_confound=False, tick=None):
        return core_ols(volume.domain._core, volume.y, rows, tested, *args,
                        row_mean=row_mean(volume, rows, mean_as_confound), tick=tick)

    return Fit(volume, "glm", call, rows, y, conf, extra, multi=multi,
               mean=mean_fit(volume, behavior, quiet=True) if mean_as_confound else None)


def one_sample(volume, behavior=None) -> Fit:
    rows, _, conf = design(volume, behavior, "one_sample", score=False)

    def call(rows, tested, *args, tick=None):
        return core_ols(volume.domain._core, volume.y, rows, tested, *args, tick=tick)

    return Fit(volume, "one_sample", call, rows, None, conf, {})


def mean_fit(volume, behavior, quiet: bool = False) -> Fit:
    """The one-node ``Fit`` of ``mean_test``; ``Results.mean`` of a fit with
    ``mean_as_confound`` runs ``fwe`` or ``fdr`` on it. ``quiet`` drops the
    row warnings, which that fit's own ``design`` has already shown."""
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore", UserWarning)
        rows, y, conf = design(volume, behavior, "mean_test", score=True)

    def call(*args, tick=None):
        # The (n, 1) store of one node.
        return core_ols(volume._mean_domain._core, _arrays.columns(volume.mean, "mean"), *args, tick=tick)

    return Fit(volume, "mean_test", call, rows, y, conf, {})


def mean_test(volume, behavior, n_perm, tail, seed, n_jobs, extend):
    # On one node the max-t null of ``fwe`` is the null of the node.
    return mean_fit(volume, behavior).fwe(n_perm=n_perm, tail=tail, seed=seed, n_jobs=n_jobs, extend=extend)
