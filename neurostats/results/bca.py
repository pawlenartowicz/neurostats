"""``BcaResult`` and ``BcaTest``: three tests of one score on the same draws,
combined into one p, and the voxel maps that say where the shared and the
local effects lie."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .. import _arrays, _io
from .. import _neurostats as _core
from .._arrays import Array
from .results import _FORMAT, Results, _fmt_n, _fmt_p, _fmt_z, _Null, _read, min_p_value

TESTS = ("shift", "shared", "local")
_NAMES = {"shift": "whole-brain shift", "shared": "shared patterns", "local": "local"}
# Level of the seeds of the extent map, of the FWE column and of `found`; and
# the weak level the extent grows through.
LEVEL = 0.05
WEAK = 0.2
_PLOT_TYPES = ("significant", "both", "shared", "local")
_LOCAL_ARRAYS = ("centres", "voxel_centre", "local_z", "extent")


def block_p(p_centre, voxel_centre) -> Array:
    """Each voxel's block centre's p, 1 for a voxel in no block."""
    out = np.ones(len(voxel_centre))
    inside = voxel_centre >= 0
    out[inside] = p_centre[voxel_centre[inside]]
    return out


def shared_z(res: Results) -> Array:
    """The shared-patterns t map as a signed normal z with its ``df``."""
    return _core.signed_t_z(_arrays.f64(res.stat), float(res.df))


@dataclass(frozen=True, eq=False)
class BcaTest(_Null):
    """One of the three tests of a ``BcaResult``.

    - ``stat``: the t of the brain mean for ``shift`` (one number); the
      signed normal z per voxel for ``shared`` (the shared-patterns t with
      its ``df``) and ``local`` (each voxel's correlation of the score with
      its demeaned column, ``df = n_used - c - 3``; ``n_used - c - 2`` when
      the rows are each centred or z-scored, so their means are not
      projected out).
    - ``null``: ``(B,)``, the per-draw statistic of the test, in draw order:
      the max ``|t|`` of the shift, the sum over voxels of ``t**2 / df`` of
      the shared patterns, the max TFCE over the centres of the local test.
      NaN for a failed draw.
    - ``p``: the permutation p of ``null``; ``z``: how far the observed
      value lies past the shuffles, as on ``Fwe``. ``z`` is not the map.

    On ``local`` only (``None`` on the others):

    - ``p_fwe``: ``(V,)``, the TFCE p_FWE of each voxel's block centre, 1
      for a voxel in no block.
    - ``extent``: ``(V,)`` uint8, 2 where ``p_fwe <= 0.05``, 1 on the voxels
      joined to a 2 through voxels with ``p_fwe <= 0.2``, 0 elsewhere.
    - ``centres``: ``(n_centres,)`` int64, the voxel index of each centre.
    - ``voxel_centre``: ``(V,)`` int64, the index of the centre of each
      voxel's block (the voxels at grid indices ``centre ... centre +
      stride - 1`` per axis), ``-1`` for a voxel whose block centre is
      outside the mask.
    - ``centre_results``: the ``Results`` of the searchlight, method
      ``"bca_local"``: its maps hold one value per sphere centre (centre
      ``k`` is voxel ``centres[k]``), not per voxel.
    """

    stat: object
    null: Array
    _res: Results = field(repr=False)
    p_fwe: Array | None = field(default=None, repr=False)
    extent: Array | None = field(default=None, repr=False)
    centres: Array | None = field(default=None, repr=False)
    voxel_centre: Array | None = field(default=None, repr=False)
    centre_results: Results | None = field(default=None, repr=False)

    @classmethod
    def of_shift(cls, res: Results) -> BcaTest:
        return cls(float(res.stat[0]), res._null_t, res)

    @classmethod
    def of_shared(cls, res: Results, z: Array) -> BcaTest:
        return cls(z, res._null_sum, res)

    @classmethod
    def of_local(cls, res: Results, z: Array, centres, voxel_centre, extent) -> BcaTest:
        return cls(z, res._null_tfce, res, block_p(res.tfce.p_fwe, voxel_centre), extent, centres,
                   voxel_centre, res)


def render(head: dict, rows: list[dict]) -> str:
    """The print of a ``BcaResult``. ``head``: ``n_used``, ``n_rows``,
    ``seed``, ``n_perm``, ``c``, ``radius_mm``, ``stride``, ``n_centres``,
    ``n_comp``, ``V`` and ``p``. ``rows``: the dicts of
    :meth:`BcaResult.table`."""
    c = head["c"]
    confounds = "" if c == 0 else f" + {c} confound{'s' if c > 1 else ''}"
    every = "at every voxel" if head["stride"] == 1 else f"every {head['stride']} voxels"
    lines = [
        f"BCA  brain ~ score{confounds} + intercept",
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
    """What ``Volume.bca`` returns: three tests of one score on the same
    draws, and the voxel maps of the shared and the local effects.

    - ``shift``, ``shared``, ``local``: the three ``BcaTest`` objects.
    - ``settings``: ``params`` (the resolved TFCE settings of the local
      test), ``c`` (confound columns given), ``radius_mm``, ``stride``,
      ``n_comp`` and ``lam`` as used.
    - ``rows``, ``seed``, ``n_perm``: as on ``Results``, shared by the three
      tests.
    - ``n_rows``: the number of rows of the data, used and left out.
    - ``origin``: the masker or mask image of the data, ``None`` for a
      loaded result. Not saved.
    - ``p``: BCA's one p, ``min_p_value`` over the three tests.
    - ``q``: ``{name: q}``, Benjamini-Hochberg over the three tests' own
      ``p``.
    - ``found``: the names with ``q <= 0.05``, in the order shift, shared,
      local.

    ``print(r)`` shows one table: per test ``p``, ``q``, ``z``, and for the
    local test the voxels with ``extent == 2`` and ``extent > 0``.
    """

    shift: BcaTest
    shared: BcaTest
    local: BcaTest
    settings: dict
    rows: Array
    seed: int
    n_perm: int
    n_rows: int
    origin: object = field(default=None, repr=False)

    @cached_property
    def p(self) -> float:
        return min_p_value([self.shift, self.shared, self.local])

    @cached_property
    def q(self) -> dict:
        q = _core.p_adjust_bh(_arrays.f64([getattr(self, k).p for k in TESTS]))
        return {k: float(v) for k, v in zip(TESTS, q)}

    @cached_property
    def found(self) -> list[str]:
        return [k for k in TESTS if self.q[k] <= LEVEL]

    def table(self) -> list[dict]:
        """One dict per test, in the order shift, shared, local: ``test``,
        ``p``, ``q``, ``z``, ``fwe_voxels`` and ``extent_voxels`` (voxels with
        ``extent == 2`` and with ``extent > 0``; ``None`` but for the local
        test) and ``found``."""
        extent = self.local.extent
        local = {"fwe_voxels": int((extent == 2).sum()), "extent_voxels": int((extent > 0).sum())}
        return [
            {"test": k, "p": getattr(self, k).p, "q": self.q[k], "z": getattr(self, k).z,
             **(local if k == "local" else {"fwe_voxels": None, "extent_voxels": None}),
             "found": k in self.found}
            for k in TESTS
        ]

    def _head(self) -> dict:
        s = self.settings
        return {"n_used": len(self.rows), "n_rows": self.n_rows, "seed": self.seed,
                "n_perm": self.n_perm, "c": s["c"], "radius_mm": s["radius_mm"],
                "stride": s["stride"], "n_centres": len(self.local.centres), "n_comp": s["n_comp"],
                "V": len(self.local.stat), "p": self.p}

    def __str__(self) -> str:
        return render(self._head(), self.table())

    def to_nilearn(self, target=None) -> dict:
        """The voxel maps as images: ``local_z`` (``local.stat``),
        ``shared_z`` (``shared.stat``), ``local_logp_max_tfce`` (``-log10`` of
        ``local.p_fwe``) and ``local_extent``. Every image is 0 outside the
        mask. ``target`` and the errors are those of ``Results.to_nilearn``."""
        maps = {
            "local_z": self.local.stat,
            "shared_z": self.shared.stat,
            "local_logp_max_tfce": _arrays.neg_log10(self.local.p_fwe),
            "local_extent": self.local.extent,
        }
        return _io.to_images(maps, self.origin if target is None else target)

    def view(self, background=None, target=None) -> None:
        """Opens the result on the brain in the browser: ``local.stat`` with its
        ``p_fwe``, and ``shared.stat``.

        ``background``: one value per node drawn under the maps, such as
        ``volume.background_map``; ``None`` for none. ``target`` and the
        errors are those of ``to_nilearn``.

        In an interactive session it returns at once and the viewer works
        until Python ends; in a script it waits for Ctrl+C. The viewer
        ships with the package and works offline.
        """
        from ..view import open_view

        open_view(self, background, target)

    def plot(self, type: str = "significant", outline: bool = True, target=None):
        """Glass-brain projections of BCA's answer, as a plotly figure.

        Rows: ``shared`` (``shared.stat`` on every mask voxel when
        ``"shared"`` is found; with only ``"shift"`` found, the shift
        test's ``z`` on every mask voxel), then ``local`` (``local.stat`` on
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
        from .. import _plot

        n_vox = len(self.local.stat)
        mask_img, domain = _io.target_mask(self.origin if target is None else target, n_vox)
        found = set(self.found)
        p = {k: _fmt_p(getattr(self, k).p) for k in TESTS}
        shared_on = bool(found & {"shift", "shared"})
        local_on = "local" in found
        shared_title = f"shared: patterns p = {p['shared']}, shift p = {p['shift']}"
        if shared_on:
            if "shared" in found:
                shared_title, shared = shared_title + " · shared-patterns z", self.shared.stat
            else:
                shared_title, shared = (shared_title + " · whole-brain shift z",
                                        np.full(n_vox, self.shift.z))
        extent = self.local.extent
        rows = {
            "shared": {"title": shared_title,
                       "vol": _arrays.scatter(shared, domain, np.nan) if shared_on else None},
            "local": {"title": f"local: p = {p['local']}",
                      "vol": (_arrays.scatter(np.where(extent > 0, self.local.stat, np.nan), domain, np.nan)
                              if local_on else None)},
        }
        if type == "significant":
            picked = [k for k, on in (("shared", shared_on), ("local", local_on)) if on]
            drawn = [rows[k] for k in picked] or [{"title": "no part significant", "vol": None}]
        else:
            drawn = [rows[k] for k in (("shared", "local") if type == "both" else (type,))]
        edge = _arrays.scatter(extent == 2, domain, 0.0) > 0 if outline else None
        return _plot.figure(drawn, domain.mask, np.asarray(mask_img.affine), edge)

    def save(self, path) -> None:
        """Write the stored fields to ``path`` as one ``.npz`` file (file
        format 4): each test's arrays as ``"{name}.{field}"``, then the
        local test's ``centres``, ``voxel_centre``, ``local_z`` and
        ``extent``. ``origin`` is not written."""
        loc = self.local
        arrays = {"centres": loc.centres, "voxel_centre": loc.voxel_centre, "local_z": loc.stat,
                  "extent": loc.extent}
        tests = {}
        for name in TESTS:
            sub, tests[name] = getattr(self, name)._res._parts()
            arrays.update({f"{name}.{k}": v for k, v in sub.items()})
        meta = {"format": _FORMAT, "kind": "bca", "settings": self.settings, "seed": self.seed,
                "n_perm": self.n_perm, "n_rows": self.n_rows, "tests": tests}
        _arrays.save_npz(path, arrays, json.dumps(meta))

    @classmethod
    def load(cls, path) -> BcaResult:
        """Read a result written by :meth:`save`. ``origin`` is ``None``; the
        result can be passed as ``extend=``. Raises ``ValueError`` for a file
        that is not a saved ``BcaResult``."""
        arrays, meta = _read(path, _LOCAL_ARRAYS)
        if meta.get("kind") != "bca":
            raise ValueError(f"{path} is not a saved BcaResult")
        res = {}
        for name in TESTS:
            sub = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.startswith(f"{name}.")}
            res[name] = Results._from_parts(sub, meta["tests"][name], path)
        return cls(
            shift=BcaTest.of_shift(res["shift"]),
            shared=BcaTest.of_shared(res["shared"], shared_z(res["shared"])),
            local=BcaTest.of_local(res["local"], arrays["local_z"], arrays["centres"],
                                   arrays["voxel_centre"], arrays["extent"]),
            settings=meta["settings"], rows=res["shift"].rows, seed=meta["seed"],
            n_perm=meta["n_perm"], n_rows=meta["n_rows"], origin=None,
        )
