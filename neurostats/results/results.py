"""``Results``, what the inference of a ``Fit`` returns; ``Fwe``, ``Tfce`` and
``Fdr``, the maps of each correction; and the functions over several
results: ``min_p_value`` and ``summary``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property

from .. import _arrays, _io
from .. import _neurostats as _core
from .._arrays import Array

# Version of the file `Results.save` writes; `Results.load` reads this one only.
_FORMAT = 4
_META = ("method", "settings", "seed", "n_perm", "df", "n_nuisance", "failed")
# Stored arrays: file key to field.
_ARRAYS = {"stat": "stat", "rows": "rows", "null_t": "_null_t", "tfce_map": "_tfce_map",
           "null_tfce": "_null_tfce", "exceed_tfce": "_exceed", "null_sum": "_null_sum"}
_REQUIRED = ("stat", "rows")
# Level of the node counts of `summary` and of the FWE column of the print.
_LEVEL = 0.05
# Width of the print's table: prefix, label, three counts.
_WIDTH = 2 + 7 + 2 * 10


class _Null:
    """A test with a per-draw statistic ``null`` (``(B,)``, draw 0 the
    observed data) and the ``Results`` it belongs to, ``_res``, which holds
    the draws: seed, ``n_perm``, rows and method."""

    null: Array
    _res: Results

    @cached_property
    def p(self) -> float:
        """The permutation p of the per-draw statistic:
        ``#{b : null[b] >= null[0]} / B``."""
        return _core.min_p_value([_arrays.f64(self.null)])

    @cached_property
    def z(self) -> float:
        """The margin of the observed ``null[0]`` past the shuffled draws,
        ``(null[0] - mean(null[1:])) / std(null[1:])``, the sd with divisor
        ``B - 1``; NaN when ``n_perm == 1`` or when a draw failed."""
        return math.nan if self._res.n_perm == 1 else _core.null_z(_arrays.f64(self.null))


class Fwe(_Null):
    """Voxel FWE from the max-t null.

    - ``null``: ``(B,)``, per draw the maximum over nodes of the tested t
      quantity: ``t`` (``"positive"``), ``-t`` (``"negative"``) or ``|t|``
      (``"two_sided"``). In draw order: entry 0 is the observed data; NaN
      for a failed draw.
    - ``p_fwe``: the map, ``#{b : null[b] >= T_j} / B`` with ``T_j`` the
      tested t quantity of node ``j``; nilearn's ``logp_max_t`` is ``-log10``
      of it.
    - ``p``, ``z``: the whole-brain p and the margin past the shuffles of
      ``null``. ``p`` is ``min(p_fwe)``; for ``mean_test`` it is its one
      ``p_fwe``.
    """

    def __init__(self, res: Results):
        self._res = res
        self.null = res._null_t

    @cached_property
    def p_fwe(self) -> Array:
        return _core.p_fwe_t(self.null, self._res.stat, self._res.settings["tail"])

    def __repr__(self) -> str:
        return f"Fwe(p={self.p:.4g}, n_perm={self._res.n_perm})"


class Tfce(_Null):
    """TFCE with max-TFCE FWE.

    - ``map``: the TFCE of ``stat`` under ``tail``: of the map
      (``"positive"``), of the negated map (``"negative"``), or the first
      minus the second, signed (``"two_sided"``).
    - ``null``: ``(B,)``, per draw the maximum over nodes of ``map``
      (``|map|`` under ``"two_sided"``), in draw order.
    - ``p_fwe``: TFCE FWE p map, the count of ``p_fwe`` of ``Fwe`` over this
      ``null``.
    - ``p_unc``: per node the share of draws whose TFCE at that node is at
      least the observed one: the TFCE p of each node against its own null,
      not corrected for the number of nodes.
    - ``q_fdr``: Benjamini-Hochberg q over every node of ``p_unc``, checked
      against scipy ``false_discovery_control(..., method="bh")``
      (``tests/test_result.py::test_q_fdr_tfce_is_bh_of_p_unc``).
    - ``p``, ``z``: the whole-brain p (``min(p_fwe)``) and the margin of
      ``null``.
    """

    def __init__(self, res: Results):
        self._res = res
        self.map = res._tfce_map
        self.null = res._null_tfce

    @cached_property
    def p_fwe(self) -> Array:
        return _core.p_fwe_tfce(self.null, self.map, self._res.settings["tail"])

    @cached_property
    def p_unc(self) -> Array:
        return _arrays.share(self._res._exceed, self._res.n_perm)

    @cached_property
    def q_fdr(self) -> Array:
        return _core.p_adjust_bh(self.p_unc)

    def __repr__(self) -> str:
        return f"Tfce(p={self.p:.4g}, n_perm={self._res.n_perm})"


class Fdr:
    """FDR from the parametric p of ``stat``, with no shuffles.

    ``q``: Benjamini-Hochberg q (Benjamini & Hochberg 1995, JRSS B 57:289)
    over every node of the Student-t p of ``stat`` with ``df``:
    ``2 * sf(|t|)`` (``"two_sided"``), ``sf(t)`` (``"positive"``),
    ``sf(-t)`` (``"negative"``); a node with ``t == 0`` has p = 1, and
    ``t = ±inf`` (a perfect-fit node) gives p exactly 0 or 1. Checked
    against scipy ``false_discovery_control(..., method="bh")``
    (``tests/test_glm.py::test_q_fdr_matches_scipy``). For ``gls`` and
    ``ridge`` the Student-t p is a convention: their null is not exactly
    Student t.
    """

    def __init__(self, res: Results):
        self._res = res

    @cached_property
    def q(self) -> Array:
        return _core.q_fdr_bh(self._res.stat, self._res.df, self._res.settings["tail"])

    def __repr__(self) -> str:
        return "Fdr()"


@dataclass(frozen=True, eq=False)
class Results:
    """What ``Fit.fwe``, ``Fit.tfce`` and ``Fit.fdr`` return. Maps are 1-D
    float64, one value per node of the ``Domain`` (one value for
    ``mean_test``).

    - ``method``: ``"glm"``, ``"one_sample"``, ``"mean_test"``, ``"gls"``,
      ``"ridge"``, or ``"bca_local"`` (``BcaTest.centre_results`` of the
      local test of ``bca``, whose maps hold one value per sphere centre).
    - ``settings``: every argument that changes numbers: ``tail``, ``tfce``
      (bool), ``params`` (the resolved TFCE settings, ``None`` without TFCE)
      and ``c`` (the number of confound columns given, 0 for none); for
      ``gls`` and ``ridge`` also ``lam``, the float used.
    - ``rows``: ``(n_used,)`` int64, the rows of the brain data used.
    - ``df``: degrees of freedom of the parametric p of ``stat``, ``n_used``
      minus the rank of the design (intercept, tested column, confounds
      kept).
    - ``n_nuisance``: the number of nuisance columns the model kept.
    - ``stat``: the observed t map, signed under every tail.
    - ``seed``, ``n_perm``: the seed and the number of draws ``B``, the
      identity draw included; for ``one_sample`` ``2**n_used`` when every
      sign pattern was enumerated. ``None`` after ``Fit.fdr``.
    - ``failed``: the number of failed draws, those whose shuffled score
      lies in the span of the confounds and the intercept; their entries of
      the nulls are NaN and each counts as extreme in every p. ``None``
      after ``Fit.fdr``.
    - ``fwe``: a ``Fwe``, ``None`` after ``Fit.fdr``.
    - ``tfce``: a ``Tfce``, filled by ``Fit.tfce`` only.
    - ``fdr``: an ``Fdr``; ``None`` for ``"bca_local"``, whose map is a
      normal z, not a t with ``df``.
    - ``origin``: the masker or mask image the data came through, or
      ``None`` for a ``Domain`` and for a loaded result. Not saved.
    - ``mean``: with ``mean_as_confound``, the ``Results`` of
      ``volume.mean_test(behavior)`` on the same rows and draws (see
      ``Volume.glm``); ``None`` otherwise. It is reported alone:
      ``min_p_value([res.tfce, res.mean.fwe])`` combines the two when wanted.
      Not saved: ``res.mean.save`` writes it on its own.

    ``print(res)`` shows the method, the rows used, the draws and the tail;
    ``p`` and ``z`` of ``tfce`` (else of ``fwe``), and ``p mean``, the ``p``
    of ``mean``, when there is one; and, but for
    ``mean_test``, the number of nodes at ``p_fwe <= 0.05`` and ``<= 0.2``
    on a TFCE row and a max t row. What was not computed is left out. After
    ``Fit.fdr`` it shows instead the number of nodes at ``fdr.q <= 0.05``.

    Every permutation p counts the identity draw, so none is below ``1/B``.
    A result also keeps what a later call with ``extend=`` needs to continue
    its null. Results do not change: a call with ``extend=`` returns a new
    one.
    """

    method: str
    settings: dict
    rows: Array
    df: int
    n_nuisance: int
    stat: Array
    seed: int | None = None
    n_perm: int | None = None
    failed: int | None = None
    _null_t: Array | None = field(default=None, repr=False)
    _tfce_map: Array | None = field(default=None, repr=False)
    _null_tfce: Array | None = field(default=None, repr=False)
    _exceed: Array | None = field(default=None, repr=False)
    _null_sum: Array | None = field(default=None, repr=False)
    origin: object = field(default=None, repr=False)
    mean: Results | None = field(default=None, repr=False)

    @cached_property
    def fwe(self) -> Fwe | None:
        return None if self._null_t is None else Fwe(self)

    @cached_property
    def tfce(self) -> Tfce | None:
        return None if self._tfce_map is None else Tfce(self)

    @cached_property
    def fdr(self) -> Fdr | None:
        return None if self.method == "bca_local" else Fdr(self)

    def _main(self) -> _Null | None:
        """The test whose ``p`` stands for the result: TFCE when it ran, else
        FWE, else none."""
        return self.tfce if self.tfce is not None else self.fwe

    def __str__(self) -> str:
        tail = self.settings["tail"].replace("_", "-")
        draws = "" if self.seed is None else f" · seed {self.seed} · {self.n_perm} {_family(self)}"
        lines = [f"{self.method} · n = {len(self.rows)}{draws} · {tail}"]
        main = self._main()
        if main is not None:
            mean = "" if self.mean is None else f"   p mean = {_fmt_p(self.mean.fwe.p)}"
            lines.append(f"p = {_fmt_p(main.p)}   z = {_fmt_z(main.z)}{mean}")
        if main is None:
            lines.append(f"nodes at FDR q ≤ .05: {_count(self.fdr.q, _LEVEL):,} (of {len(self.stat):,})")
            return "\n".join(lines)
        if self.method == "mean_test":
            return "\n".join(lines)
        rows = [("max t", self.fwe.p_fwe)]
        if self.tfce is not None:
            rows.insert(0, ("TFCE", self.tfce.p_fwe))
        lines.append(f"nodes (of {len(self.stat):,})".rjust(_WIDTH))
        lines.append("  " + "map".ljust(7) + "".join(h.rjust(10) for h in ("FWE .05", "FWE .2")))
        for label, fwe in rows:
            counts = [_count(fwe, _LEVEL), _count(fwe, 0.2)]
            lines.append("  " + label.ljust(7) + "".join(_fmt_n(k).rjust(10) for k in counts))
        return "\n".join(lines)

    def to_nilearn(self, target=None) -> dict:
        """The maps as images, with the keys of nilearn 0.14.1
        ``non_parametric_inference``: ``"t"``, ``"logp_max_t"``
        (``-log10(fwe.p_fwe)``), ``"logq_fdr"`` (``-log10(fdr.q)``), and when
        TFCE ran ``"tfce"`` and ``"logp_max_tfce"``
        (``-log10(tfce.p_fwe)``). A map that was not computed is left out.

        Every image is 0 outside the mask, so a p-map reads 0 there as
        ``p = 1``. No permutation p is 0, so ``logp_max_t`` and
        ``logp_max_tfce`` are finite; ``logq_fdr`` is infinite where the
        parametric p underflows to 0.

        ``target``: a fitted masker or a mask image. Left as ``None``, the maps
        go back through ``origin``. It is required when ``origin`` is
        ``None`` and replaces the origin when given. Through a masker each
        map is ``masker.inverse_transform(map)``; through a mask image each
        map is an image of the mask's class on the mask's affine, float64.

        Raises ``ValueError`` for a ``mean_test`` result (it has no map), when
        there is neither an origin nor a target, when the target is not a
        fitted masker or a mask image, and when its mask does not have one
        voxel per node.
        """
        self._need_map()
        maps = {"t": self.stat}
        if self.fwe is not None:
            maps["logp_max_t"] = _arrays.neg_log10(self.fwe.p_fwe)
        maps["logq_fdr"] = _arrays.neg_log10(self.fdr.q)
        if self.tfce is not None:
            maps["tfce"] = self.tfce.map
            maps["logp_max_tfce"] = _arrays.neg_log10(self.tfce.p_fwe)
        return _io.to_images(maps, self.origin if target is None else target)

    def _need_map(self) -> None:
        """``ValueError`` for a result without one value per voxel."""
        if self.method == "mean_test":
            raise ValueError("a mean test has no map: its result is the one p-value fwe.p")
        if self.method == "bca_local":
            raise ValueError(
                "the local test of bca has one value per sphere centre, not per voxel; "
                "use the BcaResult for its voxel maps"
            )

    def view(self, background=None, target=None) -> None:
        """Opens the result on the brain in the browser: ``stat``, and the p and
        q maps of the corrections that ran, which can threshold it.

        ``background``: one value per node drawn under the maps, such as
        ``volume.background_map``; ``None`` for none. ``target`` and the
        errors are those of ``to_nilearn``.

        In an interactive session it returns at once and the viewer works
        until Python ends; in a script it waits for Ctrl+C. The viewer
        ships with the package and works offline.
        """
        from ..view import open_view

        open_view(self, background, target)

    def _parts(self) -> tuple[dict, dict]:
        """``(arrays, meta)``: the stored fields as :meth:`save` writes them,
        without the file format."""
        arrays = {k: getattr(self, f) for k, f in _ARRAYS.items() if getattr(self, f) is not None}
        return arrays, {k: getattr(self, k) for k in _META}

    @classmethod
    def _from_parts(cls, arrays: dict, meta: dict, path) -> Results:
        """The result of :meth:`_parts`, checked: ``ValueError`` naming
        ``path`` for an entry that is missing."""
        missing = [k for k in _META if k not in meta]
        if missing:
            raise ValueError(f"{path} is not a saved result: no meta entry {missing}")
        need = [*_REQUIRED, *(("null_t",) if meta["seed"] is not None else ()),
                *(("tfce_map", "null_tfce", "exceed_tfce") if meta["settings"].get("tfce") and meta["seed"] is not None
                  else ()),
                *(("null_sum",) if meta["method"] == "bca_shared" else ())]
        missing = [k for k in need if k not in arrays]
        if missing:
            raise ValueError(f"{path} is not a saved result: no entry {missing}")
        return cls(**{k: meta[k] for k in _META},
                   **{f: arrays[k] for k, f in _ARRAYS.items() if k in arrays}, origin=None)

    def save(self, path) -> None:
        """Write the stored fields to ``path`` as an ``.npz`` file (file
        format 4). The name is used as given. ``origin`` is not written."""
        arrays, meta = self._parts()
        _arrays.save_npz(path, arrays, json.dumps({"format": _FORMAT, **meta}))

    @classmethod
    def load(cls, path) -> Results:
        """Read a result written by :meth:`save`. ``origin`` is ``None``; the
        result can be passed as ``extend=`` like the one that was saved.
        Raises ``ValueError`` for a file that is not a saved result (a saved
        ``BcaResult`` too) and for a result saved in another file format
        than 4 (neurostats 0.3 wrote format 3)."""
        arrays, meta = _read(path, _REQUIRED)
        return cls._from_parts(arrays, meta, path)


def _read(path, keys) -> tuple[dict, dict]:
    """``(arrays, meta)`` of a file written by ``save``, with the meta parsed
    and its file format checked; ``ValueError`` otherwise."""
    arrays, meta = _arrays.load_npz(path, keys)
    try:
        meta = json.loads(meta)
    except ValueError:
        meta = None
    if not isinstance(meta, dict) or "format" not in meta:
        raise ValueError(f"{path} is not a saved result: its meta has no format")
    if meta["format"] != _FORMAT:
        raise ValueError(
            f"{path} holds a result of file format {meta['format']!r}; "
            f"this version reads format {_FORMAT} only"
        )
    return arrays, meta


def _count(a, level: float) -> int | None:
    return None if a is None else _arrays.count_at_most(a, level)


def _fmt_p(x: float) -> str:
    """A p for the print: ``< 0.001`` below 0.001, else 2 significant digits."""
    return "< 0.001" if x < 0.001 else f"{x:.2g}"


def _fmt_z(x: float) -> str:
    """A z for the print: one decimal, a true minus sign, ``–`` for NaN."""
    return "–" if math.isnan(x) else f"{x:.1f}".replace("-", "−")


def _fmt_n(k: int | None) -> str:
    """A count for the print, with thousands separators; ``–`` for none."""
    return "–" if k is None else f"{k:,}"


def _family(r: Results) -> str:
    return "sign flips" if r.method == "one_sample" else "permutations"


def min_p_value(tests) -> float:
    """One p for several tests of the same subjects and draws: the
    permutation p of the smallest of their per-draw p-values.

    ``tests``: ``res.fwe``, ``res.tfce`` and the ``BcaTest`` objects of a
    ``BcaResult``, in any mix. Per test ``k`` the per-draw statistic is its
    ``null``; ``p_k(b) = #{b' : null_k(b') >= null_k(b)} / B``. The
    combined statistic of draw ``b`` is ``m(b) = min_k p_k(b)``, and the
    returned p is ``#{b : m(b) <= m(0)} / B``, with draw 0 the observed data.
    Because every test saw the same draws, this p accounts for the choice of
    the smallest one. For one test it is that test's ``p``.

    Raises ``ValueError`` for an empty list, for an object that is not one
    of those tests; unless every test has the same ``seed``, ``n_perm`` and
    ``rows`` (named in the message); and when the tests mix the two
    families of draws: sign flips (``one_sample``) and row permutations
    (every other method), which are not the same shuffles.
    """
    tests = list(tests)
    if not tests:
        raise ValueError("tests is empty")
    for t in tests:
        if not isinstance(t, _Null):
            raise ValueError(
                f"min_p_value takes res.fwe, res.tfce or a BcaTest, got {type(t).__name__}")
    runs = [t._res for t in tests]
    if len({_family(r) for r in runs}) > 1:
        raise ValueError(
            "the tests mix sign flips (one_sample) and permutations (every other method); "
            "their draws are not the same shuffles"
        )
    first = runs[0]
    for r in runs[1:]:
        for name in ("seed", "n_perm"):
            if getattr(r, name) != getattr(first, name):
                raise ValueError(f"{name} differs between the tests: {getattr(first, name)} and {getattr(r, name)}")
        if not _arrays.same(r.rows, first.rows):
            raise ValueError(
                f"rows differ between the tests ({len(first.rows)} and {len(r.rows)} rows used): "
                "they do not share the same subjects"
            )
    return _core.min_p_value([_arrays.f64(t.null) for t in tests])


def summary(results) -> list[dict]:
    """One dict per ``Results``: ``method``, ``settings``, ``n_used`` (rows
    used), ``seed``, ``n_perm``, ``p`` (of ``tfce`` when it ran, else of
    ``fwe``, else ``None``), and the number of nodes at ``<= 0.05`` of
    ``tfce.p_fwe`` (``n_fwe_tfce``), of ``fwe.p_fwe`` (``n_fwe``) and of
    ``fdr.q`` (``n_fdr``); ``None`` for what was not computed.
    ``pl.DataFrame(summary(rs))`` makes it a polars table."""
    rows = []
    for r in results:
        if not isinstance(r, Results):
            raise ValueError(f"summary takes Results, got {type(r).__name__}")
        main = r._main()
        rows.append({
            "method": r.method,
            "settings": r.settings,
            "n_used": len(r.rows),
            "seed": r.seed,
            "n_perm": r.n_perm,
            "p": None if main is None else main.p,
            "n_fwe_tfce": None if r.tfce is None else _count(r.tfce.p_fwe, _LEVEL),
            "n_fwe": None if r.fwe is None else _count(r.fwe.p_fwe, _LEVEL),
            "n_fdr": None if r.fdr is None else _count(r.fdr.q, _LEVEL),
        })
    return rows
