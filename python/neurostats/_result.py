"""``Result``, the one result class of every ``BrainData`` method, and the
functions over several results: ``min_p_value`` and ``summary``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property

from . import _arrays, _io
from . import _neurostats as _core
from ._arrays import Array

# Version of the file `Result.save` writes; `Result.load` reads this one only.
_FORMAT = 3
_TFCE_ARRAYS = ("tfce", "null_max_tfce", "exceed_tfce")
_META = ("method", "settings", "seed", "n_perm", "df", "q", "failed")
_KEYS = ("t", "rows", "null_max_t")
# Level of the node counts of `summary` and of the FWE column of the print.
_LEVEL = 0.05
# Width of the print's table of a plain `Result`: prefix, label, three counts.
_WIDTH = 2 + 7 + 2 * 10


@dataclass(frozen=True, eq=False)
class Result:
    """What a ``BrainData`` method returns. Maps are 1-D float64, one value
    per node of the ``Domain`` (one value for ``mean_test``). A field a
    method does not produce is ``None``.

    Stored (what :meth:`save` writes):

    - ``method``: ``"ols"``, ``"one_sample"``, ``"mean_test"``, ``"gls"``,
      ``"ridge"``, or one of the maps of ``bd.bca``: ``"bca_patterns"``
      (shared patterns) and ``"bca_local"`` (the local searchlight test,
      whose maps hold one value per sphere centre, not per voxel).
    - ``settings``: every argument that changes numbers: ``tail``, ``tfce``
      (bool), ``params`` (the resolved TFCE settings, ``None`` without TFCE)
      and ``c`` (the number of confound columns given, 0 for none); for
      ``gls`` and ``ridge`` also ``lam``, the float used.
    - ``rows``: ``(n_used,)`` int64, the rows of the behaviour used, all of
      them when no row had a NaN.
    - ``seed``: the seed of the draws.
    - ``n_perm``: ``B``, the number of draws in the null, the identity draw
      included. For ``one_sample`` it is ``2**n_used`` when every sign
      pattern was enumerated.
    - ``df``: degrees of freedom of the parametric p of ``t``, ``n_used``
      minus the rank of the design (intercept, tested column, confounds
      kept).
    - ``q``: the number of nuisance columns the model kept.
    - ``failed``: the number of failed draws, those whose shuffled ``y`` lies
      in the span of the confounds and the intercept; their entries of
      ``null_max_t`` and ``null_max_tfce`` are NaN and each counts as
      extreme in every p.
    - ``t``: the observed t map, signed under every tail.
    - ``tfce``: its TFCE under ``tail``: of the map (``"positive"``), of the
      negated map (``"negative"``), or the first minus the second, signed
      (``"two_sided"``).
    - ``null_max_t``: ``(B,)``, per draw the maximum over nodes of the tested
      t quantity: ``t`` (``"positive"``), ``-t`` (``"negative"``) or ``|t|``
      (``"two_sided"``). In draw order: entry 0 is the observed data.
    - ``null_max_tfce``: ``(B,)``, per draw the maximum over nodes of
      ``tfce`` (``|tfce|`` under ``"two_sided"``), in draw order.
    - ``exceed_tfce``: ``(V,)`` uint32, per node the number of draws whose
      TFCE at that node is at least the observed one.
    - ``null_sum``: ``(B,)``, for ``"bca_patterns"`` only (``None`` for every
      other method): per draw the sum over nodes of ``t**2 / df``, in draw
      order, NaN for a failed draw. It is that test's per-draw statistic.
    - ``origin``: the masker or mask image the data came through, or
      ``None`` for a ``Domain`` and for a loaded result. Not saved.

    Computed when first read (from the stored fields, by the compiled
    module):

    - ``p_fwe``: voxel FWE p, ``#{b : null_max_t[b] >= T_j} / B`` with
      ``T_j`` the tested t quantity of node ``j``; nilearn's ``logp_max_t``
      is ``-log10`` of it.
    - ``p_fwe_tfce``: TFCE FWE p, the same count over ``null_max_tfce``.
    - ``p_tfce``: ``exceed_tfce / B``, the TFCE p of each node against its
      own null, with no correction for the number of nodes.
    - ``q_fdr``: Benjamini-Hochberg q (Benjamini & Hochberg 1995, JRSS B
      57:289) over every node, from the parametric p of ``t`` under Student
      t with ``df``: ``2 * sf(|t|)`` (``"two_sided"``), ``sf(t)``
      (``"positive"``), ``sf(-t)`` (``"negative"``); a node with ``t == 0``
      has p = 1, and ``t = ±inf`` (a perfect-fit node) gives p exactly 0
      or 1. Checked against scipy
      ``false_discovery_control(..., method="bh")``
      (``tests/test_ols.py::test_q_fdr_matches_scipy``). ``None`` for
      ``"bca_local"``, whose map is a normal z, not a t with ``df``.
    - ``q_fdr_tfce``: Benjamini-Hochberg q over every node of ``p_tfce``;
      ``None`` without TFCE. Checked against scipy
      ``false_discovery_control(..., method="bh")``
      (``tests/test_result.py::test_q_fdr_tfce_is_bh_of_p_tfce``).
    - ``p``: the whole-brain p, the permutation p of the result's per-draw
      statistic ``s``: ``#{b : s[b] >= s[0]} / B``. ``s`` is ``null_sum``
      for ``"bca_patterns"``, else ``null_max_tfce`` when TFCE ran, else
      ``null_max_t``. This is the single ``p_fwe`` of ``mean_test``,
      ``min(p_fwe_tfce)`` with TFCE and ``min(p_fwe)`` without
      (``tests/test_result.py::test_p_is_the_own_permutation_p``).
    - ``z``: the margin of the observed ``s[0]`` past the shuffled draws,
      ``(s[0] - mean(s[1:])) / std(s[1:])``, the sd with divisor ``B - 1``
      (numpy's ``std``); NaN when ``n_perm == 1`` or when a draw failed
      (``tests/test_result.py::test_z_is_the_margin_over_the_shuffles``).

    ``print(r)`` shows the method, the rows used, the seed, the draws and the
    tail; ``p`` and ``z``; and, but for ``mean_test``, the number of nodes at
    ``p_fwe <= 0.05`` and ``<= 0.2``, on a TFCE row (``p_fwe_tfce``; left out
    without TFCE) and a max t row (``p_fwe``). A map the result does not have
    shows ``–``.

    Every permutation p counts the identity draw, so none is below ``1/B``.
    A result also keeps what a later call with ``extend=`` needs to continue
    its null. Results do not change: a call with ``extend=`` returns a new
    one.
    """

    method: str
    settings: dict
    rows: Array
    seed: int
    n_perm: int
    df: int
    q: int
    failed: int
    t: Array
    tfce: Array | None
    null_max_t: Array
    null_max_tfce: Array | None
    exceed_tfce: Array | None
    null_sum: Array | None
    origin: object = field(default=None, repr=False)

    @cached_property
    def p_fwe(self) -> Array:
        return _core.p_fwe_t(self.null_max_t, self.t, self.settings["tail"])

    @cached_property
    def p_fwe_tfce(self) -> Array | None:
        if self.tfce is None:
            return None
        return _core.p_fwe_tfce(self.null_max_tfce, self.tfce, self.settings["tail"])

    @cached_property
    def p_tfce(self) -> Array | None:
        return None if self.exceed_tfce is None else _arrays.share(self.exceed_tfce, self.n_perm)

    @cached_property
    def q_fdr(self) -> Array | None:
        if self.method == "bca_local":
            return None
        return _core.q_fdr_bh(self.t, self.df, self.settings["tail"])

    @cached_property
    def q_fdr_tfce(self) -> Array | None:
        return None if self.p_tfce is None else _core.p_adjust_bh(self.p_tfce)

    @cached_property
    def p(self) -> float:
        return _core.min_p_value([_arrays.f64(_per_draw(self))])

    @cached_property
    def z(self) -> float:
        return math.nan if self.n_perm == 1 else _core.null_z(_arrays.f64(_per_draw(self)))

    def __str__(self) -> str:
        tail = self.settings["tail"].replace("_", "-")
        lines = [
            f"{self.method} · n = {len(self.rows)} · seed {self.seed} · {self.n_perm} {_family(self)} · {tail}",
            f"p = {_fmt_p(self.p)}   z = {_fmt_z(self.z)}",
        ]
        if self.method == "mean_test":
            return "\n".join(lines)
        rows = [("max t", self.p_fwe)]
        if self.tfce is not None:
            rows.insert(0, ("TFCE", self.p_fwe_tfce))
        lines.append(f"nodes (of {len(self.t):,})".rjust(_WIDTH))
        lines.append("  " + "map".ljust(7) + "".join(h.rjust(10) for h in ("FWE .05", "FWE .2")))
        for label, fwe in rows:
            counts = [_count(fwe, _LEVEL), _count(fwe, 0.2)]
            lines.append("  " + label.ljust(7) + "".join(_fmt_n(k).rjust(10) for k in counts))
        return "\n".join(lines)

    def to_nilearn(self, target=None) -> dict:
        """The maps as images, with the keys of nilearn 0.14.1
        ``non_parametric_inference``: ``"t"``, ``"logp_max_t"``
        (``-log10(p_fwe)``), ``"logq_fdr"`` (``-log10(q_fdr)``), and when
        TFCE ran ``"tfce"`` and ``"logp_max_tfce"`` (``-log10(p_fwe_tfce)``).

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
        if self.method == "mean_test":
            raise ValueError("a mean test has no map: its result is the one p-value p")
        if self.method == "bca_local":
            raise ValueError(
                "the local test of bca has one value per sphere centre, not per voxel; "
                "use BcaResult.to_nilearn for its voxel maps"
            )
        maps = {
            "t": self.t,
            "logp_max_t": _arrays.neg_log10(self.p_fwe),
            "logq_fdr": _arrays.neg_log10(self.q_fdr),
        }
        if self.tfce is not None:
            maps["tfce"] = self.tfce
            maps["logp_max_tfce"] = _arrays.neg_log10(self.p_fwe_tfce)
        return _io.to_images(maps, self.origin if target is None else target)

    def _parts(self) -> tuple[dict, dict]:
        """``(arrays, meta)``: the stored fields as :meth:`save` writes them,
        without the file format."""
        arrays = {k: getattr(self, k) for k in _KEYS}
        for name in (*_TFCE_ARRAYS, "null_sum"):
            if getattr(self, name) is not None:
                arrays[name] = getattr(self, name)
        return arrays, {k: getattr(self, k) for k in _META}

    @classmethod
    def _from_parts(cls, arrays: dict, meta: dict, path) -> Result:
        """The result of :meth:`_parts`, checked: ``ValueError`` naming
        ``path`` for an entry that is missing."""
        missing = [k for k in _META if k not in meta]
        if missing:
            raise ValueError(f"{path} is not a saved result: no meta entry {missing}")
        tfce = meta["settings"]["tfce"]
        sums = meta["method"] == "bca_patterns"
        missing = [k for k in (*_KEYS, *(_TFCE_ARRAYS if tfce else ()), *(("null_sum",) if sums else ()))
                   if k not in arrays]
        if missing:
            raise ValueError(f"{path} is not a saved result: no entry {missing}")
        return cls(
            **{k: meta[k] for k in _META},
            **{k: arrays[k] for k in _KEYS},
            **{k: arrays[k] if tfce else None for k in _TFCE_ARRAYS},
            null_sum=arrays["null_sum"] if sums else None,
            origin=None,
        )

    def save(self, path) -> None:
        """Write the stored fields to ``path`` as an ``.npz`` file (file
        format 3). The name is used as given. ``origin`` is not written."""
        arrays, meta = self._parts()
        _arrays.save_npz(path, arrays, json.dumps({"format": _FORMAT, **meta}))

    @classmethod
    def load(cls, path) -> Result:
        """Read a result written by :meth:`save`. ``origin`` is ``None``; the
        result can be passed as ``extend=`` like the one that was saved.
        Raises ``ValueError`` for a file that is not a saved result (a saved
        ``BcaResult`` too) and for a result saved in another file format
        than 3."""
        arrays, meta = _read(path, _KEYS)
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


def _per_draw(r: Result) -> Array:
    """The per-draw statistic of ``r``'s whole-map p, in draw order:
    ``null_sum`` for shared patterns, else ``null_max_tfce`` when TFCE ran,
    else ``null_max_t``."""
    if r.null_sum is not None:
        return r.null_sum
    return r.null_max_t if r.null_max_tfce is None else r.null_max_tfce


def _count(a, level: float) -> int | None:
    return None if a is None else _arrays.count_at_most(a, level)


def _fmt_p(x: float) -> str:
    """A p for the print: ``< 0.001`` below 0.001, else 2 significant digits."""
    return "< 0.001" if x < 0.001 else f"{x:.2g}"


def _fmt_z(x: float) -> str:
    """A z for the print: one decimal, a true minus sign, ``–`` for NaN."""
    return "–" if math.isnan(x) else f"{x:.1f}".replace("-", "\u2212")


def _fmt_n(k: int | None) -> str:
    """A count for the print, with thousands separators; ``–`` for none."""
    return "–" if k is None else f"{k:,}"


def _family(r: Result) -> str:
    return "sign flips" if r.method == "one_sample" else "permutations"


def min_p_value(results) -> float:
    """One p for several results of the same subjects and draws: the
    permutation p of the smallest of their per-draw p-values.

    Per result ``k`` the per-draw statistic ``s_k`` is that of its ``p``:
    ``null_sum`` for ``"bca_patterns"``, else ``null_max_tfce`` when TFCE
    ran, else ``null_max_t``; ``p_k(b) = #{b' : s_k(b') >= s_k(b)}
    / B``. The combined statistic of draw ``b`` is ``m(b) = min_k p_k(b)``,
    and the returned p is ``#{b : m(b) <= m(0)} / B``, with draw 0 the
    observed data. Because every result saw the same draws, this p accounts
    for the choice of the smallest one. For one result it is that result's
    ``p``.

    Raises ``ValueError`` for an empty list; unless every result has the
    same ``seed``, ``n_perm`` and ``rows`` (named in the message); and when
    the results mix the two families of draws: sign flips (``one_sample``)
    and row permutations (every other method), which are not the same
    shuffles.
    """
    results = list(results)
    if not results:
        raise ValueError("results is empty")
    families = sorted({_family(r) for r in results})
    if len(families) > 1:
        raise ValueError(
            "the results mix sign flips (one_sample) and permutations (every other method); "
            "their draws are not the same shuffles"
        )
    first = results[0]
    for r in results[1:]:
        for name in ("seed", "n_perm"):
            if getattr(r, name) != getattr(first, name):
                raise ValueError(f"{name} differs between the results: {getattr(first, name)} and {getattr(r, name)}")
        if not _arrays.same(r.rows, first.rows):
            raise ValueError(
                f"rows differ between the results ({len(first.rows)} and {len(r.rows)} rows used): "
                "they do not share the same subjects"
            )
    return _core.min_p_value([_arrays.f64(_per_draw(r)) for r in results])


def summary(results) -> list[dict]:
    """One dict per result: ``method``, ``settings``, ``n_used`` (rows used),
    ``seed``, ``n_perm``, ``p``, and the number of nodes at ``<= 0.05`` of
    ``p_fwe_tfce`` (``n_fwe_tfce``, ``None`` without TFCE), of ``p_fwe``
    (``n_fwe``) and of ``q_fdr`` (``n_fdr``, ``None`` without it). A
    ``BcaResult`` gives three rows, one per test, in the order shift, shared
    patterns, local; the local row counts sphere centres.
    ``pl.DataFrame(summary(rs))`` makes it a polars table."""
    from ._bca import BcaResult

    rows = []
    for r in results:
        if isinstance(r, BcaResult):
            rows += summary(r.tests.values())
            continue
        rows.append({
            "method": r.method,
            "settings": r.settings,
            "n_used": len(r.rows),
            "seed": r.seed,
            "n_perm": r.n_perm,
            "p": r.p,
            "n_fwe_tfce": _count(r.p_fwe_tfce, _LEVEL),
            "n_fwe": _count(r.p_fwe, _LEVEL),
            "n_fdr": _count(r.q_fdr, _LEVEL),
        })
    return rows
