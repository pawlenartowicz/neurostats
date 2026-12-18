"""Data from files: ``volume``, the maps of a folder as a ``Volume``, and
``behavior``, the columns of a table as a ``Behavior``. nibabel is imported
inside ``volume``, so ``import neurostats`` needs numpy only."""

from __future__ import annotations

import csv
import os
import re
import warnings

import numpy as np

from . import _arrays, _progress
from .behavior import Behavior
from .volume import Volume


def _paths(root, stop=None) -> list[str]:
    """Every file below ``root``, as sorted paths relative to it with ``/`` as
    the separator. ``stop()`` is asked at each folder; when it returns true,
    ``InterruptedError`` is raised."""
    base = os.path.expanduser(root)
    paths = []
    for folder, _, names in os.walk(base):
        if stop is not None and stop():
            raise InterruptedError("a newer search has started")
        rel = os.path.relpath(folder, base).replace(os.sep, "/")
        prefix = "" if rel == "." else rel + "/"
        paths += [prefix + name for name in names]
    return sorted(paths)


def _find(root, pattern: str, paths: list[str] | None = None) -> dict[str, str]:
    """``{id: path relative to root}`` of the files that match ``pattern``
    (see :func:`volume`), in the order of the sorted paths. ``paths``: those
    of :func:`_paths`, read here when ``None``."""
    if "<id>" not in pattern:
        raise ValueError("the pattern needs <id> where the subject id is")
    rule, seen = "", False
    for part in re.split(r"(\*\*/|\*|<id>)", pattern):
        if part == "**/":
            rule += r"(?:[^/]+/)*"
        elif part == "*":
            rule += r"[^/]*"
        elif part == "<id>":
            rule += r"(?P=id)" if seen else r"(?P<id>[^/]+?)"
            seen = True
        else:
            rule += re.escape(part)
    if not pattern.endswith((".nii", ".nii.gz")):
        rule += r"\.nii(?:\.gz)?"
    regex = re.compile(rule)
    found, twice = {}, []
    for path in _paths(root) if paths is None else paths:
        m = regex.fullmatch(path)
        if m is None:
            continue
        if m["id"] in found:
            twice.append(m["id"])
        else:
            found[m["id"]] = path
    if not found:
        raise ValueError(f"no image in {root} fits the pattern {pattern}")
    if twice:
        raise ValueError(f"more than one image for the ids {', '.join(dict.fromkeys(twice[:5]))}; "
                         "make the pattern more exact")
    return found


def _image(path, first):
    """The image at ``path`` and its 3-D values. ``first``: the image whose
    grid it must have, or ``None``."""
    import nibabel as nib

    img = nib.load(path)
    vol = np.asarray(img.dataobj)
    if vol.ndim == 4 and vol.shape[3] == 1:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"{path} is not one 3-D image, its shape is {vol.shape}")
    if first is not None:
        _same_grid(path, img, first)
    return img, vol


def _same_grid(name, img, first) -> None:
    if img.shape[:3] != first.shape[:3] or not np.allclose(img.affine, first.affine):
        raise ValueError(f"{name} is not on the grid of the first image: shape {img.shape[:3]} and "
                         f"{first.shape[:3]}, or another affine")


def volume(root, pattern: str, *, mask=None, mean_above: float | None = None,
           conn: int | None = None) -> Volume:
    """The maps of a folder as a ``Volume``, one row per subject, with the
    subject ids from the file paths.

    ``pattern`` is relative to ``root``: ``*`` is any text within one folder
    level, ``**/`` any number of folder levels, and ``<id>`` the subject id.
    Where ``<id>`` stands more than once, every copy must hold the same text.
    ``.nii`` and ``.nii.gz`` are added when the pattern has neither. Rows are
    in the order of the sorted paths.

    The voxels kept are given by exactly one of:

    - ``mask``: a file name or a nibabel image on the grid of the maps; a
      voxel is in the mask when its value is non-zero and finite;
    - ``mean_above``: the voxels where the mean over subjects is above this
      value.

    A voxel that is not finite in some subject is left out too, with a
    ``UserWarning`` that gives their number. ``conn`` is that of ``Volume``.

    The maps are float32 when the first file stores float32, else float64.
    The ``origin`` of the ``Volume`` is a nibabel image of the mask. Node
    order is C-order over the mask, the column order of
    ``NiftiMasker.transform``
    (``tests/test_files.py::test_node_order_equals_niftimasker``).

    Raises ``ValueError`` for a pattern without ``<id>``, no matching file,
    two files for one id, a file or mask on another grid, and both or neither
    of ``mask`` and ``mean_above``.
    """
    if (mask is None) == (mean_above is None):
        raise ValueError("give exactly one of mask and mean_above")
    import nibabel as nib

    found = _find(root, pattern)
    base = os.path.expanduser(root)
    paths = [os.path.join(base, p) for p in found.values()]
    n = len(paths)
    first, vol = _image(paths[0], None)
    dtype = np.float32 if first.get_data_dtype() == np.float32 else np.float64

    with _progress.bar(n if mask is not None else 2 * n, "reading maps") as show:
        if mask is None:
            # The files are read twice, so that only the voxels kept are ever held
            # for every subject.
            total, finite = np.zeros(vol.shape), np.ones(vol.shape, dtype=bool)
            with np.errstate(invalid="ignore"):
                for k, path in enumerate(paths, 1):
                    vol = _image(path, first)[1]
                    total += vol
                    finite &= np.isfinite(vol)
                    show(k)
                in_mask = finite & (total / n > mean_above)
            lost = int((~finite).sum())
        else:
            img = nib.load(os.path.expanduser(mask)) if isinstance(mask, (str, os.PathLike)) else mask
            _same_grid("mask", img, first)
            in_mask, lost = _arrays.image_mask(img), 0
        if not in_mask.any():
            raise ValueError("the mask has no voxel" if mask is not None
                             else f"no voxel has a mean above {mean_above}")

        y = np.empty((n, int(in_mask.sum())), dtype=dtype)
        done = 0 if mask is not None else n
        for k, (row, path) in enumerate(zip(y, paths), 1):
            row[:] = _image(path, first)[1][in_mask]
            show(done + k)
    if mask is not None:
        keep = np.isfinite(y).all(axis=0)
        lost = int((~keep).sum())
        if lost:
            in_mask[in_mask] = keep
            y = np.ascontiguousarray(y[:, keep])
    if lost:
        warnings.warn(f"{lost} voxels are not finite in at least one image and are left out",
                      UserWarning, stacklevel=2)
    return Volume(y, nib.Nifti1Image(in_mask.astype(np.uint8), first.affine), ids=list(found), conn=conn)


_NA = ("", "NA", "NaN")


def _read_table(path, sep: str | None = None) -> tuple[list[str], list[list[str]]]:
    """``(column names, rows)`` of a table as text."""
    path = os.path.expanduser(path)
    if sep is None:
        sep = "\t" if str(path).endswith(".tsv") else ","
    # Excel starts a CSV with a byte order mark, which utf-8-sig drops.
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [row for row in csv.reader(f, delimiter=sep) if row]
    if not rows:
        raise ValueError(f"{path} is empty")
    header = rows[0]
    for k, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValueError(f"row {k} of {path} has {len(row)} cells, the header has {len(header)}")
    return header, rows[1:]


def _column(cells: list[str]):
    """Float64 when every cell that is not missing is a number, else the text
    with ``None`` for an empty cell."""
    try:
        return np.array([np.nan if c in _NA else float(c) for c in cells])
    except ValueError:
        return [c or None for c in cells]


def behavior(path, *, id: str, score: str | None = None, confounds=(), sep: str | None = None) -> Behavior:
    """Columns of a table as a ``Behavior``.

    ``path``: a text table with one row per subject and the column names in
    the first row. ``sep=None`` takes a tab for ``.tsv`` and a comma for any
    other name. ``id``, ``score`` and ``confounds`` (a list) are column names.

    The ``id`` column stays text, so ``007`` keeps its zeros and matches the
    ids of :func:`volume`. Another column is float64 when every cell that is
    not empty, ``NA`` or ``NaN`` is a number; those three are then missing
    values. Any other column is text, with an empty cell missing, and
    ``Behavior`` codes it: a score of two groups as 0 and 1, a confound of
    ``k`` levels as ``k - 1`` columns.

    Raises ``ValueError`` for a column the table does not have and for a row
    with another number of cells than the header.
    """
    header, rows = _read_table(path, sep)
    names = [id, *([] if score is None else [score]), *confounds]
    unknown = [c for c in names if c not in header]
    if unknown:
        raise ValueError(f"no column {', '.join(map(repr, unknown))}; the columns are {', '.join(header)}")

    def cells(name):
        k = header.index(name)
        return [row[k] for row in rows]

    columns = [_column(cells(c)) for c in confounds]
    # An (n, c) object array holds numbers and text side by side.
    return Behavior(None if score is None else _column(cells(score)),
                    confounds=np.array(columns, dtype=object).T if columns else None,
                    ids=[c or None for c in cells(id)])
