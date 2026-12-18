"""``bca``: a score tested against the brain in three parts on the same
draws: a whole-brain shift, shared patterns and a local effect found by a
searchlight. The docs are on ``Volume.bca``."""

from __future__ import annotations

import numbers
import warnings

import numpy as np

from .. import _arrays, _io, _progress
from .. import _neurostats as _core
from ..fit import counts, design, stored
from ..results.bca import LEVEL, WEAK, BcaResult, BcaTest, block_p, shared_z
from ..results.results import Results
from .gls import check_lam
from .tfce import _number, resolve_params

_NAMES = {"shared": "shared patterns", "local": "local"}


def run(volume, behavior, *, radius_mm, stride, n_comp, lam, params, seed, n_perm, n_jobs,
        extend) -> BcaResult:
    """Every check, the layout, the two map tests in one compiled call, the
    extent map, then the shift test (which gives the warnings of the rows
    left out)."""
    if volume.origin is None:
        raise ValueError("bca needs the affine: build the Volume from a fitted masker or a mask image")
    radius_mm = _number(radius_mm, "radius_mm")
    if radius_mm <= 0:
        raise ValueError(f"radius_mm must be > 0, got {radius_mm}")
    for name, k, low in (("stride", stride, 1), ("n_comp", n_comp, 1)):
        if isinstance(k, bool) or not isinstance(k, numbers.Integral) or k < low:
            raise ValueError(f"{name} must be a positive integer; got {k!r}")
    stride, n_comp = int(stride), int(n_comp)
    lam = check_lam(lam)
    p = resolve_params(params)
    seed, n_perm, threads = counts(seed, n_perm, n_jobs)
    if extend is not None and not isinstance(extend, BcaResult):
        raise ValueError(f"extend must be a BcaResult, got {type(extend).__name__}")
    with warnings.catch_warnings():
        # The warnings come from the shift test, run last.
        warnings.simplefilter("ignore", UserWarning)
        rows, y_used, conf_used = design(volume, behavior, "bca", score=True)
    used = _arrays.row_index(rows, volume.n)
    n_used = len(used)
    c = 0 if conf_used is None else conf_used.shape[1]
    lam = volume.n_nodes / n_used if lam is None else lam
    settings = {
        "shared": {"tail": "two_sided", "tfce": False, "params": None, "c": c, "lam": lam},
        "local": {"tail": "positive", "tfce": True, "params": p, "c": c, "radius_mm": radius_mm,
                  "stride": stride, "n_comp": n_comp},
    }
    method = {"shared": "bca_shared", "local": "bca_local"}
    nulls = {}
    if extend is not None:
        for name in ("shared", "local"):
            try:
                nulls[name] = stored(getattr(extend, name)._res, method[name], settings[name], used,
                                     seed, n_perm)
            except ValueError as exc:
                raise ValueError(f"{_NAMES[name]}: {exc}") from exc

    affine = np.asarray(_io._mask_image(volume.origin, "origin").affine[:3], np.float64).ravel()
    layout = _core.Layout.from_affine(np.ascontiguousarray(volume.domain.mask.ravel()),
                                      volume.domain.shape, affine, radius_mm, stride)
    if layout.n_centres == 0:
        raise ValueError(f"no sphere centre: no mask voxel has every grid index a multiple of "
                         f"stride={stride}")

    args = (p["e"], p["h"], p.get("start"), p.get("step"), p["weighting"])
    with _progress.draws("bca", 0.02) as tick:
        *out, local_z = _core.bca(volume.domain._core, volume.y, rows, y_used, conf_used,
                                  _arrays.f64(volume.mean[used]), layout, n_comp, lam, args, seed, n_perm,
                                  threads, None if extend is None else (nulls["shared"], nulls["local"]),
                                  tick=tick)
        # Inside the bar, so the shift test shows no bar of its own.
        shift = volume.mean_test(
            behavior, n_perm=n_perm, tail="two_sided", seed=seed, n_jobs=n_jobs,
            extend=None if extend is None else extend.shift._res)
    res = {}
    for name, (t, tfce_map, max_t, max_tfce, exceed, _, q, df, failed, sum_t) in zip(
            ("shared", "local"), out):
        res[name] = Results(method[name], settings[name], used, df, q, t, seed, len(max_t), failed, max_t,
                            tfce_map, max_tfce, exceed, sum_t, volume.origin)

    voxel_centre = layout.voxel_centre
    p_vox = block_p(res["local"].tfce.p_fwe, voxel_centre)
    extent = _core.extent(volume.domain._core, np.ascontiguousarray(p_vox <= LEVEL),
                          np.ascontiguousarray(p_vox <= WEAK))

    return BcaResult(
        shift=BcaTest.of_shift(shift),
        shared=BcaTest.of_shared(res["shared"], shared_z(res["shared"])),
        local=BcaTest.of_local(res["local"], local_z, layout.centres, voxel_centre, extent),
        settings={"params": p, "c": c, "radius_mm": radius_mm, "stride": stride,
                  "n_comp": n_comp, "lam": lam},
        rows=used,
        seed=seed,
        n_perm=n_perm,
        n_rows=volume.n,
        origin=volume.origin,
    )
