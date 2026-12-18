"""``Behavior``: the score or scores tested against the brain, the confounds
and the subject ids; and the pairing of its rows with the rows of the brain
data."""

from __future__ import annotations

import warnings

import numpy as np

from ._arrays import Array, user_level


def check_ids(ids, n: int, owner: str) -> list | None:
    """``ids`` as a list of ``n`` strings or integers with no duplicate and
    none missing, or ``None``. ``owner`` names the object in the errors."""
    if ids is None:
        return None
    # Not through np.asarray: it would turn a list of strings and numbers into strings.
    if isinstance(ids, np.ndarray):
        if ids.ndim != 1:
            raise ValueError(f"{owner} ids must be 1-D, one per row, got shape {ids.shape}")
        out = ids.tolist()
    else:
        out = [int(v) if isinstance(v, np.integer) else v for v in ids]
    if len(out) != n:
        raise ValueError(f"{owner} ids must be one per row ({n}), got {len(out)}")
    for v in out:
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            raise ValueError(f"{owner} ids must be strings or integers, got {v!r}")
    if len(set(out)) != n:
        seen, dup = set(), []
        for v in out:
            if v in seen:
                dup.append(v)
            seen.add(v)
        raise ValueError(f"{owner} ids hold duplicates: {sorted(set(dup), key=str)[:5]}")
    return out


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _score(score) -> tuple[Array, tuple | None]:
    """``(score as float64, levels)``. A 1-D score of strings or booleans
    with two levels becomes 0 and 1 in sorted order of the levels."""
    a = np.asarray(score)
    if a.dtype.kind in "iuf":
        out = np.ascontiguousarray(a, dtype=np.float64)
        if out.ndim not in (1, 2):
            raise ValueError(f"score must be 1-D or 2-D, one row per subject, got shape {a.shape}")
        return out, None
    if a.dtype.kind == "O":
        values = [v for v in a.ravel().tolist() if not _missing(v)]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return _score(np.array([np.nan if _missing(v) else v for v in a.ravel().tolist()],
                                   dtype=np.float64).reshape(a.shape))
    if a.dtype.kind not in "USbO":
        raise ValueError(f"score must hold numbers, strings or booleans, got dtype {a.dtype}")
    if a.ndim != 1:
        raise ValueError(f"a score of groups must be 1-D, got shape {a.shape}")
    values = a.tolist()
    try:
        levels = sorted({v for v in values if not _missing(v)})
    except TypeError:
        raise ValueError("a score of groups must hold one kind of value: all strings or all booleans") from None
    if len(levels) != 2:
        raise ValueError(f"a score of groups needs exactly two levels, got {len(levels)}: {levels}")
    code = {levels[0]: 0.0, levels[1]: 1.0}
    return np.array([np.nan if _missing(v) else code[v] for v in values]), tuple(levels)


def _confounds(confounds) -> tuple[Array, dict]:
    """``(confounds as float64 (n, c), {column as given: levels})``. A text
    column of ``k`` levels becomes ``k - 1`` columns of 0 and 1."""
    columns = _text_columns(confounds)
    if columns is None:
        return _numbers(confounds), {}
    if len({len(c) for c in columns}) > 1:
        raise ValueError(f"the confound columns differ in length: {[len(c) for c in columns]}")
    out, levels = [], {}
    for j, column in enumerate(columns):
        if not any(isinstance(v, str) for v in column):
            out.append(_numbers([np.nan if v is None else v for v in column])[:, 0])
            continue
        if not all(isinstance(v, str) or _missing(v) for v in column):
            raise ValueError(f"confound column {j} mixes text and numbers")
        names = sorted({v for v in column if not _missing(v)})
        if len(names) == 1:
            raise ValueError(f"confound column {j} is text with one level, {names[0]!r}")
        levels[j] = tuple(names)
        out += [np.array([np.nan if _missing(v) else float(v == name) for v in column]) for name in names[1:]]
    return np.ascontiguousarray(np.column_stack(out)), levels


def _text_columns(confounds) -> list[list] | None:
    """The columns of confounds that hold text, or ``None`` when all are
    numbers. A list of columns is read one by one: ``np.asarray`` of text and
    number columns together would turn the numbers into text."""
    if isinstance(confounds, (list, tuple)) and confounds and not isinstance(confounds[0], str) \
            and np.ndim(confounds[0]) == 1:
        columns = [np.asarray(c, dtype=object).tolist() for c in confounds]
    else:
        a = np.asarray(confounds, dtype=object)
        if a.ndim not in (1, 2):
            return None
        columns = [a.tolist()] if a.ndim == 1 else a.T.tolist()
    return columns if any(isinstance(v, str) for c in columns for v in c) else None


def _numbers(confounds) -> Array:
    a = np.asarray(confounds)
    if a.dtype.kind not in "iufb":
        try:
            a = np.asarray(a, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("confounds must hold numbers or text") from None
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"confounds must be 1-D or 2-D, one row per subject, got shape {a.shape}")
    # The compiled methods read C-contiguous rows; a column slice is not.
    return np.ascontiguousarray(a)


class Behavior:
    """The behaviour side of a test: a score or scores, the confounds and the
    subject ids.

    ``score``: ``(n,)`` numbers, or ``(n, k)`` for ``k`` separate tests (only
    ``Volume.glm`` takes more than one). A 1-D score of strings or booleans
    is a group: it needs exactly two levels, which become 0 and 1 in sorted
    order of the levels, and ``levels["score"]`` holds them, so a positive
    statistic means higher in ``levels["score"][1]``. Another number of levels raises
    ``ValueError`` naming them. Numbers are used as they are.

    ``confounds``: ``(n,)`` or ``(n, c)`` numbers, or with text a 2-D array
    or a list of columns. No constant column is needed. A text column is a
    factor: its ``k`` levels in sorted order become ``k - 1`` columns of 0 and
    1, the first level being the reference. One level raises ``ValueError``.
    A nested list of numbers only is read as rows, as numpy reads it.

    ``ids``: one string or integer per row, no duplicates and none missing.
    With ids on both the ``Behavior`` and the ``Volume``, the rows are paired
    by id; see ``Volume``.

    Missing values are NaN, or ``None`` in text. Such a row is left
    out when the model is fitted, with a ``UserWarning`` that states how
    many rows.

    ``ValueError`` when built, for: an infinite value, lengths that differ,
    duplicate ids, and neither a score nor confounds.

    Attributes: ``score`` (float64, ``(n,)`` or ``(n, k)``, or ``None``),
    ``confounds`` (float64 ``(n, c)``, the coded columns in order, or
    ``None``), ``ids`` (a list or ``None``), ``levels`` (``None``, or a dict
    with the levels of a group score under ``"score"`` and those of each text
    confound under its position among the columns given), ``n`` (the number
    of rows).
    """

    def __init__(self, score=None, *, confounds=None, ids=None):
        if score is None and confounds is None:
            raise ValueError("Behavior needs a score, confounds, or both")
        self.score, groups = (None, None) if score is None else _score(score)
        self.confounds, factors = (None, {}) if confounds is None else _confounds(confounds)
        self.levels = {**({} if groups is None else {"score": groups}), **factors} or None
        lengths = {name: a.shape[0] for name, a in (("score", self.score), ("confounds", self.confounds))
                   if a is not None}
        if len(set(lengths.values())) > 1:
            raise ValueError("score and confounds have different numbers of rows: "
                             + ", ".join(f"{k} {v}" for k, v in lengths.items()))
        self.n = next(iter(lengths.values()))
        for name, a in (("score", self.score), ("confounds", self.confounds)):
            if a is not None and np.isinf(a).any():
                raise ValueError(f"{name} holds an infinite value; a NaN marks a missing value")
        self.ids = check_ids(ids, self.n, "Behavior")

    def __repr__(self) -> str:
        k = None if self.score is None else (1 if self.score.ndim == 1 else self.score.shape[1])
        c = 0 if self.confounds is None else self.confounds.shape[1]
        return f"Behavior(n={self.n}, scores={k}, confounds={c}, ids={self.ids is not None})"


def _pairing(behavior: Behavior, n: int, ids: list | None):
    """``(order, absent, unused)`` of the ``n`` brain rows with ``ids``:
    ``order[i]`` the behaviour row of brain row ``i`` (``None`` when the rows
    pair one to one by position), ``absent`` the bool ``(n,)`` mask of brain
    rows with no behaviour row (or ``None``), ``unused`` the behaviour rows
    with no brain row. Ids on one side only and no common id raise
    ``ValueError``."""
    if (ids is None) != (behavior.ids is None):
        side = "Volume" if behavior.ids is None else "Behavior"
        raise ValueError(f"only the {side} has ids; give ids on both sides, or on neither "
                         "to pair rows by position")
    if ids is None:
        if behavior.n == n:
            return None, None, []
        # By position, only the rows both sides have are pairs.
        order = np.arange(n, dtype=np.int64)
        order[behavior.n:] = -1
        return order, order < 0, list(range(n, behavior.n))
    where = {v: i for i, v in enumerate(behavior.ids)}
    order = np.array([where.get(v, -1) for v in ids], dtype=np.int64)
    absent = order < 0
    if absent.all():
        raise ValueError("the Volume and the Behavior have no id in common")
    paired = set(order[~absent].tolist())
    return order, absent, [j for j in range(behavior.n) if j not in paired]


def aligned(behavior: Behavior, n: int, ids: list | None):
    """``(score, confounds, absent)``: the behaviour in the order of the ``n``
    rows of brain data with ``ids``.

    With ids on both sides the rows pair by id; with ids on neither side they
    pair by position. Only full pairs are used: a brain row with no behaviour
    row gets NaN and is marked in ``absent`` (bool ``(n,)``), behaviour rows
    with no brain row are dropped, and one ``UserWarning`` gives both counts.
    ``absent`` is ``None`` when every row has its pair. Ids on one side only
    and no common id raise ``ValueError``."""
    order, absent, unused = _pairing(behavior, n, ids)
    if order is None:
        return behavior.score, behavior.confounds, None
    if absent.any() or unused:
        how = "" if ids is not None else " (rows paired by position)"
        warnings.warn(
            f"{int(absent.sum())} of {n} brain rows have no Behavior row and are left out; "
            f"{len(unused)} of {behavior.n} Behavior rows have no brain row and are not used{how}",
            UserWarning,
            stacklevel=user_level(),
        )

    def take(a):
        if a is None:
            return None
        out = a[np.where(absent, 0, order)]
        out[absent] = np.nan
        return out

    return take(behavior.score), take(behavior.confounds), (absent if absent.any() else None)


_SHOWN = 10


def _names(rows, ids) -> list:
    return [ids[i] for i in rows] if ids is not None else [int(i) for i in rows]


class DataCheck:
    """What :func:`check_data` returns: how the rows of a ``Volume`` and a
    ``Behavior`` pair up, before any model is fitted.

    - ``paired_by``: ``"ids"`` or ``"position"``.
    - ``n_brain``, ``n_behavior``: the rows of each side.
    - ``no_behavior``: the brain rows with no behaviour row, as ids (or row
      numbers when there are no ids).
    - ``no_brain``: the behaviour rows with no brain row, the same way.
    - ``missing``: the paired brain rows with a missing score or confound.
    - ``rows``: ``(n_used,)`` int64, the brain rows left for the analysis;
      equal to ``Fit.rows`` of a method fitted on the same pair.
    - ``n_used``, ``n_dropped``: ``len(rows)`` and ``n_brain - n_used``.
    - ``error``: the message a method would raise for this pair (ids on one
      side only, no common id), or ``None``. With an error ``rows`` is empty.

    ``print(check)`` shows the counts and the first ids of each list.
    """

    def __init__(self, paired_by, n_brain, n_behavior, no_behavior, no_brain, missing, rows, error):
        self.paired_by = paired_by
        self.n_brain = n_brain
        self.n_behavior = n_behavior
        self.no_behavior = no_behavior
        self.no_brain = no_brain
        self.missing = missing
        self.rows = rows
        self.n_used = len(rows)
        self.n_dropped = n_brain - len(rows)
        self.error = error

    def __repr__(self) -> str:
        return f"DataCheck(n_used={self.n_used}, n_dropped={self.n_dropped}, error={self.error!r})"

    def __str__(self) -> str:
        def listed(label, items):
            head = ", ".join(map(str, items[:_SHOWN])) + (", …" if len(items) > _SHOWN else "")
            return f"{label:<17}{len(items):>6}" + (f": {head}" if items else "")

        lines = [f"rows paired by {self.paired_by} · {self.n_brain} brain rows · "
                 f"{self.n_behavior} Behavior rows"]
        if self.error is not None:
            return "\n".join(lines + [f"error: {self.error}"])
        lines += [
            listed("no Behavior row", self.no_behavior),
            listed("no brain row", self.no_brain),
            listed("missing values", self.missing),
            f"used {self.n_used} of {self.n_brain} brain rows ({self.n_dropped} left out)",
        ]
        return "\n".join(lines)


def check_data(volume, behavior: Behavior) -> DataCheck:
    """How the rows of ``volume`` and ``behavior`` pair up, and how many are
    left for the analysis, by the rules every method uses (see ``Volume``).
    A pairing a method would refuse is reported in ``error``, not raised.
    Returns a ``DataCheck``. Raises ``ValueError`` only when ``behavior`` is
    not a ``Behavior``."""
    from ._arrays import complete_rows, row_index

    if not isinstance(behavior, Behavior):
        raise ValueError(f"behavior must be a Behavior, got {type(behavior).__name__}")
    ids = volume.ids
    paired_by = "ids" if ids is not None or behavior.ids is not None else "position"
    try:
        order, absent, unused = _pairing(behavior, volume.n, ids)
    except ValueError as exc:
        return DataCheck(paired_by, volume.n, behavior.n, [], [], [], np.zeros(0, np.int64), str(exc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        score, conf, gone = aligned(behavior, volume.n, ids)
        kept, _, _ = complete_rows(volume.n, score, conf, gone)
    rows = row_index(kept, volume.n)
    none = np.zeros(volume.n, bool) if absent is None else absent
    left = np.ones(volume.n, bool)
    left[rows] = False
    return DataCheck(paired_by, volume.n, behavior.n,
                     _names(np.flatnonzero(none), ids), _names(unused, behavior.ids),
                     _names(np.flatnonzero(left & ~none), ids), rows, None)
