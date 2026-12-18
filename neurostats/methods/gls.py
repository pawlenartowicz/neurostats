"""``gls`` and ``ridge``: t maps with the subjects weighted by their
whole-brain similarity. Each returns a ``Fit``; the docs are on the
``Volume`` methods."""

from __future__ import annotations

import math
import numbers

from .. import _neurostats as _core
from ..fit import Fit, design
from .glm import check_mean_as_confound, mean_fit, row_mean


def check_lam(lam):
    """``lam`` checked: ``None`` (the default, resolved once the rows used are
    known) or a finite number ``> 0``, returned as a float."""
    if lam is None:
        return None
    if isinstance(lam, bool) or not isinstance(lam, numbers.Real) or not (
            math.isfinite(lam) and lam > 0):
        raise ValueError(f"lam must be a finite number > 0, or None for n_nodes / n_used; got {lam!r}")
    return float(lam)


def run(volume, behavior, kernel: str, lam, mean_as_confound=False) -> Fit:
    """``gls`` or ``ridge``: ``_core.gls`` with the Gram matrix of these rows
    and confounds, built once and kept on the ``Volume``."""
    lam = check_lam(lam)
    extra = check_mean_as_confound(mean_as_confound, behavior)
    rows, y, conf = design(volume, behavior, kernel, score=True)
    if lam is None:
        lam = volume.n_nodes / (volume.n if rows is None else len(rows))

    def call(rows, tested, conf, *args, lam, mean_as_confound=False, tick=None):
        # G changes with the rows, the confounds and the row mean (each voxel
        # is residualised and rescaled), so all are in the key; lam is not.
        key = (None if rows is None else rows.tobytes(),
               None if conf is None else (conf.shape, conf.tobytes()), mean_as_confound)
        out, gram = _core.gls(volume.domain._core, volume.y, rows, tested, conf, lam, kernel,
                              volume._gram.get(key), *args,
                              row_mean=row_mean(volume, rows, mean_as_confound), tick=tick)
        volume._gram.setdefault(key, gram)
        return out

    return Fit(volume, kernel, call, rows, y, conf, {"lam": lam, **extra},
               mean=mean_fit(volume, behavior, quiet=True) if mean_as_confound else None)


def gls(volume, behavior, lam=None, mean_as_confound=False) -> Fit:
    return run(volume, behavior, "gls", lam, mean_as_confound)


def ridge(volume, behavior, lam=None, mean_as_confound=False) -> Fit:
    return run(volume, behavior, "ridge", lam, mean_as_confound)
