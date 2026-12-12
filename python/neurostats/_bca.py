"""``BrainData.bca`` (its body, :func:`run`) and ``BcaResult``: a behaviour
tested against the brain in three parts on the same draws, a whole-brain
shift, shared patterns and a local effect found by a searchlight, combined
into one p; and the voxel maps that say where the shared and the local
effects lie."""

from __future__ import annotations

import json
import numbers
import warnings
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import _arrays, _io
from . import _neurostats as _core
from ._arrays import Array
from ._brain import _check_lam, _counts, _require_y, _stored
from ._result import _FORMAT, Result, _fmt_n, _fmt_p, _fmt_z, _read, min_p_value
from ._tfce import _number, resolve_params

_TESTS = ("shift", "patterns", "local")
_NAMES = {"shift": "whole-brain shift", "patterns": "shared patterns", "local": "local"}
# Level of the seeds of the extent map, of the FWE column and of `found`; and
# the weak level the extent grows through.
_LEVEL = 0.05
_WEAK = 0.2
_PLOT_TYPES = ("significant", "both", "shared", "local")
_FILE_ARRAYS = ("centres", "voxel_centre", "local_z", "extent")


def run(bd, y, confounds, *, radius_mm, stride, n_comp, lam, params, seed, n_perm, n_jobs,
        extend) -> BcaResult:
    """The body of ``BrainData.bca``: every check, the layout, the two map
    tests in one compiled call, the extent map, then the shift test (which
    gives the one NaN-row warning)."""
    if bd.origin is None:
        raise ValueError("bca needs the affine: build BrainData from a fitted masker or a mask image")
    radius_mm = _number(radius_mm, "radius_mm")
    if radius_mm <= 0:
        raise ValueError(f"radius_mm must be > 0, got {radius_mm}")
    for name, k, low in (("stride", stride, 1), ("n_comp", n_comp, 1)):
        if isinstance(k, bool) or not isinstance(k, numbers.Integral) or k < low:
            raise ValueError(f"{name} must be a positive integer; got {k!r}")
    stride, n_comp = int(stride), int(n_comp)
    lam = _check_lam(lam)
    p = resolve_params(params)
    seed, n_perm, threads = _counts(seed, n_perm, n_jobs)
    if extend is not None and not isinstance(extend, BcaResult):
        raise ValueError(f"extend must be a BcaResult, got {type(extend).__name__}")
    _require_y(y)
    y_col = _arrays.column(y, "y")
    conf = None if confounds is None else _arrays.columns(confounds, "confounds")
    for name, a in (("y", y_col), ("confounds", conf)):
        if a is not None and a.shape[0] != bd.n:
            raise ValueError(f"{name} has {a.shape[0]} rows, the data have {bd.n}")
    with warnings.catch_warnings():
        # The one warning comes from the shift test, run last.
        warnings.simplefilter("ignore", UserWarning)
        rows, y_used, conf_used = _arrays.complete_rows(bd.n, y_col, conf)
    used = _arrays.row_index(rows, bd.n)
    n_used = len(used)
    c = 0 if conf is None else conf.shape[1]
    lam = bd.n_nodes / n_used if lam is None else lam
    settings = {
        "shift": {"tail": "two_sided", "tfce": False, "params": None, "c": c},
        "patterns": {"tail": "two_sided", "tfce": False, "params": None, "c": c, "lam": lam},
        "local": {"tail": "positive", "tfce": True, "params": p, "c": c, "radius_mm": radius_mm,
                  "stride": stride, "n_comp": n_comp},
    }
    method = {"shift": "mean_test", "patterns": "bca_patterns", "local": "bca_local"}
    stored = {}
    if extend is not None:
        for name in ("patterns", "local"):
            try:
                stored[name] = _stored(extend.tests[name], method[name], settings[name], used, seed,
                                       n_perm)
            except ValueError as exc:
                raise ValueError(f"{_NAMES[name]}: {exc}") from exc

    affine = np.asarray(_io._mask_image(bd.origin, "origin").affine[:3], np.float64).ravel()
    layout = _core.Layout.from_affine(np.ascontiguousarray(bd.domain.mask.ravel()), bd.domain.shape,
                                      affine, radius_mm, stride)
    if layout.n_centres == 0:
        raise ValueError(f"no sphere centre: no mask voxel has every grid index a multiple of "
                         f"stride={stride}")

    args = (p["e"], p["h"], p.get("start"), p.get("step"), p["weighting"])
    *out, local_z = _core.bca(bd.domain._core, bd.y, rows, y_used, conf_used,
                              _arrays.f64(bd.mean[used]), layout, n_comp, lam, args, seed, n_perm,
                              threads,
                              None if extend is None else (stored["patterns"], stored["local"]))
    tests = {}
    for name, (t, tfce_map, max_t, max_tfce, exceed, _, q_, df, failed, sum_t) in zip(
            ("patterns", "local"), out):
        tests[name] = Result(method[name], settings[name], used, seed, len(max_t), df, q_, failed,
                             t, tfce_map, max_t, max_tfce, exceed, sum_t, bd.origin)

    voxel_centre = layout.voxel_centre
    p_vox = _block_p(tests["local"].p_fwe_tfce, voxel_centre)
    extent = _core.extent(bd.domain._core, np.ascontiguousarray(p_vox <= _LEVEL),
                          np.ascontiguousarray(p_vox <= _WEAK))

    shift = bd.mean_test(y, confounds, tail="two_sided", seed=seed, n_perm=n_perm, n_jobs=n_jobs,
                         extend=None if extend is None else extend.tests["shift"])
    return BcaResult(
        tests={"shift": shift, **tests},
        settings={"params": p, "c": c, "radius_mm": radius_mm, "stride": stride,
                  "n_comp": n_comp, "lam": lam},
        rows=used,
        seed=seed,
        n_perm=n_perm,
        n_rows=bd.n,
        centres=layout.centres,
        voxel_centre=voxel_centre,
        local_z=local_z,
        extent=extent,
        origin=bd.origin,
    )


def _block_p(p_centre, voxel_centre) -> Array:
    """Each voxel's block centre's p, 1 for a voxel in no block."""
    out = np.ones(len(voxel_centre))
    inside = voxel_centre >= 0
    out[inside] = p_centre[voxel_centre[inside]]
    return out


def render(head: dict, rows: list[dict]) -> str:
    """The print of a ``BcaResult``. ``head``: ``n_used``, ``n_rows``,
    ``seed``, ``n_perm``, ``c``, ``radius_mm``, ``stride``, ``n_centres``,
    ``n_comp``, ``V`` and ``p``. ``rows``: the dicts of
    :meth:`BcaResult.table`."""
    c = head["c"]
    confounds = "" if c == 0 else f" + {c} confound{'s' if c > 1 else ''}"
    every = "at every voxel" if head["stride"] == 1 else f"every {head['stride']} voxels"
    lines = [
        f"BCA  brain ~ y{confounds} + intercept",
        f"n = {head['n_used']} ({head['n_rows'] - head['n_used']} left out) · seed {head['seed']} · "
        f"{head['n_perm']} permutations",
        f"searchlight {head['radius_mm']:g} mm · centres {every} ({head['n_centres']:,}) · "
        f"{head['n_comp']} components",
        "",
        f"p = {_fmt_p(head['p'])}",
    ]
    width = 2 + 17 + 3 * 9 + 2 * 11
    lines.append(f"voxels (of {head['V']:,})".rjust(width))
    lines.append("  " + "test".ljust(17) + "".join(h.rjust(9) for h in "pqz")
                 + "FWE .05".rjust(11) + "extent".rjust(11))
    for r in rows:
        lines.append(("* " if r["found"] else "  ") + _NAMES[r["test"]].ljust(17)
                     + _fmt_p(r["p"]).rjust(9) + _fmt_p(r["q"]).rjust(9) + _fmt_z(r["z"]).rjust(9)
                     + _fmt_n(r["fwe_voxels"]).rjust(11) + _fmt_n(r["extent_voxels"]).rjust(11))
    found = [_NAMES[r["test"]] for r in rows if r["found"]]
    lines.append("")
    if found:
        lines.append("* q ≤ 0.05 (Benjamini–Hochberg over the three tests)")
    lines += [
        "  voxels: local searchlight TFCE; FWE .05 = extent 2, "
        "extent = FWE .2 clusters that reach FWE .05",
        f"found by: {', '.join(found) if found else 'none'}",
    ]
    return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class BcaResult:
    """What ``BrainData.bca`` returns: three tests of one behaviour on the
    same draws, and the voxel maps of the shared and the local effects.

    Stored (what :meth:`save` writes):

    - ``tests``: ``{"shift", "patterns", "local"}`` to ``Result``.
      ``"shift"`` is a ``mean_test`` result. ``"patterns"`` has method
      ``"bca_patterns"``: its ``t`` is the shared-patterns map and its
      per-draw statistic is ``null_sum``. ``"local"`` has method
      ``"bca_local"``: its maps hold one value per sphere centre (centre
      ``k`` is voxel ``centres[k]``), not per voxel.
    - ``settings``: ``params`` (the resolved TFCE settings of the local
      test), ``c`` (confound columns given), ``radius_mm``, ``stride``,
      ``n_comp`` and ``lam`` as used.
    - ``rows``, ``seed``, ``n_perm``: as on ``Result``, shared by the three
      tests.
    - ``n_rows``: the number of rows of the data, used and left out.
    - ``centres``: ``(n_centres,)`` int64, the voxel index of each centre.
    - ``voxel_centre``: ``(V,)`` int64, the index of the centre of each
      voxel's block (the voxels at grid indices ``centre ... centre +
      stride - 1`` per axis), ``-1`` for a voxel whose block centre is
      outside the mask.
    - ``local_z``: ``(V,)``, each voxel's signed normal z of the correlation
      of the behaviour with its demeaned column (``df = n_used - c - 3``;
      ``n_used - c - 2`` when the rows are each centred or z-scored, so their
      means are not projected out).
    - ``extent``: ``(V,)`` uint8, 2 where ``local_p_fwe <= 0.05``, 1 on the
      voxels joined to a 2 through voxels with ``local_p_fwe <= 0.2``, 0
      elsewhere.
    - ``origin``: the masker or mask image of the data, ``None`` for a
      loaded result. Not saved.

    Computed when first read:

    - ``shared_z``: ``(V,)``, the shared-patterns ``t`` as a signed normal z
      with that test's ``df``.
    - ``local_p_fwe``: ``(V,)``, the TFCE p_FWE of each voxel's block centre,
      1 for a voxel in no block.
    - ``p``: BCA's one p, ``min_p_value`` over the three tests.
    - ``q``: ``{name: q}``, Benjamini-Hochberg over the three tests' own
      ``p``.
    - ``found``: the names with ``q <= 0.05``, in the order shift, patterns,
      local.

    ``print(r)`` shows one table: per test ``p``, ``q``, ``z``, and for the
    local test the voxels with ``extent == 2`` and ``extent > 0``.
    """

    tests: dict
    settings: dict
    rows: Array
    seed: int
    n_perm: int
    n_rows: int
    centres: Array
    voxel_centre: Array
    local_z: Array
    extent: Array
    origin: object = field(default=None, repr=False)

    @cached_property
    def shared_z(self) -> Array:
        pat = self.tests["patterns"]
        return _core.signed_t_z(_arrays.f64(pat.t), float(pat.df))

    @cached_property
    def local_p_fwe(self) -> Array:
        return _block_p(self.tests["local"].p_fwe_tfce, self.voxel_centre)

    @cached_property
    def p(self) -> float:
        return min_p_value([self.tests[k] for k in _TESTS])

    @cached_property
    def q(self) -> dict:
        q = _core.p_adjust_bh(_arrays.f64([self.tests[k].p for k in _TESTS]))
        return {k: float(v) for k, v in zip(_TESTS, q)}

    @cached_property
    def found(self) -> list[str]:
        return [k for k in _TESTS if self.q[k] <= _LEVEL]

    def table(self) -> list[dict]:
        """One dict per test, in the order shift, patterns, local: ``test``,
        ``p``, ``q``, ``z``, ``fwe_voxels`` and ``extent_voxels`` (voxels with
        ``extent == 2`` and with ``extent > 0``; ``None`` but for the local
        test) and ``found``."""
        local = {
            "fwe_voxels": int((self.extent == 2).sum()),
            "extent_voxels": int((self.extent > 0).sum()),
        }
        return [
            {"test": k, "p": self.tests[k].p, "q": self.q[k], "z": self.tests[k].z,
             **(local if k == "local" else {"fwe_voxels": None, "extent_voxels": None}),
             "found": k in self.found}
            for k in _TESTS
        ]

    def _head(self) -> dict:
        s = self.settings
        return {"n_used": len(self.rows), "n_rows": self.n_rows, "seed": self.seed,
                "n_perm": self.n_perm, "c": s["c"], "radius_mm": s["radius_mm"],
                "stride": s["stride"], "n_centres": len(self.centres), "n_comp": s["n_comp"],
                "V": len(self.local_z), "p": self.p}

    def __str__(self) -> str:
        return render(self._head(), self.table())

    def to_nilearn(self, target=None) -> dict:
        """The voxel maps as images: ``local_z``, ``shared_z``,
        ``local_logp_max_tfce`` (``-log10`` of ``local_p_fwe``) and
        ``local_extent``. Every image is 0 outside the mask. ``target`` and
        the errors are those of ``Result.to_nilearn``."""
        maps = {
            "local_z": self.local_z,
            "shared_z": self.shared_z,
            "local_logp_max_tfce": _arrays.neg_log10(self.local_p_fwe),
            "local_extent": self.extent,
        }
        return _io.to_images(maps, self.origin if target is None else target)

    def plot(self, type: str = "significant", outline: bool = True, target=None):
        """Glass-brain projections of BCA's answer, as a plotly figure.

        Rows: ``shared`` (``shared_z`` on every mask voxel when
        ``"patterns"`` is found; with only ``"shift"`` found, the shift
        test's ``z`` on every mask voxel), then ``local`` (``local_z`` on
        the voxels with ``extent > 0``). Each row: sagittal, coronal and
        axial projections, the value of largest ``|z|`` along each ray with
        its sign, on the grid reoriented to RAS (left hemisphere on the
        left). Colour red (positive) to blue (negative), ``-5`` to ``5``,
        white at 0. Grey: the brain outline. Black (``outline=True``): the
        outline of ``extent == 2`` (local TFCE p_FWE <= .05) on every panel.

        ``type``: ``"significant"`` (the rows of the parts in ``found``;
        none found gives one row titled "no part significant"), ``"both"``,
        ``"shared"`` or ``"local"``. A requested row whose part is not found
        holds the brain outline only. ``target``: as for ``to_nilearn``.

        Needs plotly (``pip install neurostats[plot]``) and nibabel.
        """
        if type not in _PLOT_TYPES:
            raise ValueError(f"type must be one of {', '.join(map(repr, _PLOT_TYPES))}, got {type!r}")
        try:
            import plotly  # noqa: F401
        except ImportError as exc:
            raise ImportError("BcaResult.plot needs plotly: pip install neurostats[plot]") from exc
        from . import _plot

        mask_img, domain = _io.target_mask(self.origin if target is None else target, len(self.local_z))
        found = set(self.found)
        p = {k: _fmt_p(self.tests[k].p) for k in _TESTS}
        shared_on = bool(found & {"shift", "patterns"})
        local_on = "local" in found
        shared_title = f"shared: patterns p = {p['patterns']}, shift p = {p['shift']}"
        if shared_on:
            if "patterns" in found:
                shared_title, shared = shared_title + " · shared-patterns z", self.shared_z
            else:
                shared_title, shared = (shared_title + " · whole-brain shift z",
                                        np.full(len(self.local_z), self.tests["shift"].z))
        rows = {
            "shared": {"title": shared_title,
                       "vol": _arrays.scatter(shared, domain, np.nan) if shared_on else None},
            "local": {"title": f"local: p = {p['local']}",
                      "vol": (_arrays.scatter(np.where(self.extent > 0, self.local_z, np.nan), domain, np.nan)
                              if local_on else None)},
        }
        if type == "significant":
            picked = [k for k, on in (("shared", shared_on), ("local", local_on)) if on]
            drawn = [rows[k] for k in picked] or [{"title": "no part significant", "vol": None}]
        else:
            drawn = [rows[k] for k in (("shared", "local") if type == "both" else (type,))]
        edge = _arrays.scatter(self.extent == 2, domain, 0.0) > 0 if outline else None
        return _plot.figure(drawn, domain.mask, np.asarray(mask_img.affine), edge)

    def save(self, path) -> None:
        """Write the stored fields to ``path`` as one ``.npz`` file: each
        test's arrays as ``"{name}.{field}"``, then ``centres``,
        ``voxel_centre``, ``local_z`` and ``extent``. ``origin`` is not
        written."""
        arrays = {k: getattr(self, k) for k in _FILE_ARRAYS}
        tests = {}
        for name in _TESTS:
            sub, tests[name] = self.tests[name]._parts()
            arrays.update({f"{name}.{k}": v for k, v in sub.items()})
        meta = {"format": _FORMAT, "kind": "bca", "settings": self.settings, "seed": self.seed,
                "n_perm": self.n_perm, "n_rows": self.n_rows, "tests": tests}
        _arrays.save_npz(path, arrays, json.dumps(meta))

    @classmethod
    def load(cls, path) -> BcaResult:
        """Read a result written by :meth:`save`. ``origin`` is ``None``; the
        result can be passed as ``extend=``. Raises ``ValueError`` for a file
        that is not a saved ``BcaResult``."""
        arrays, meta = _read(path, _FILE_ARRAYS)
        if meta.get("kind") != "bca":
            raise ValueError(f"{path} is not a saved BcaResult")
        tests = {}
        for name in _TESTS:
            sub = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.startswith(f"{name}.")}
            tests[name] = Result._from_parts(sub, meta["tests"][name], path)
        return cls(tests=tests, settings=meta["settings"], rows=tests["shift"].rows,
                   seed=meta["seed"], n_perm=meta["n_perm"], n_rows=meta["n_rows"],
                   **{k: arrays[k] for k in _FILE_ARRAYS}, origin=None)
