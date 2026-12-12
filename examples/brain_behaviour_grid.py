"""The standard brain-behaviour analysis of a study with several map types
and several behaviours: for each map type and behaviour, OLS, GM-adjusted
OLS, the mean test, GLS and ridge, all on the same permutations.

Inputs:

- ``--subjects``: a CSV with one row per subject, in the order of the map
  images, with the behaviour and confound columns. An empty cell is a
  missing value; that subject is left out of the analyses that use the column.
- ``--mask``: the mask image (non-zero, finite voxels are in the mask).
- ``--maps NAME=PATH``, once per map type: ``PATH`` is a 4-D image or a
  folder of 3-D images, read in file-name order. The number of images must
  equal the number of CSV rows.
- ``--behaviours``, ``--confounds``: column names of the CSV.
- ``--n-perm`` (default 10000), ``--seed`` (default 2809), ``--n-jobs``.

Outputs, under ``--out``:

- ``<map>/<behaviour>/<label>.npz``: the saved ``Result`` of each method
  (labels ``ols``, ``ols_gm``, ``mean_test``, ``gls``, ``ridge``);
- ``<map>/<behaviour>/<label>_<key>.nii.gz``: each image of
  ``Result.to_nilearn`` (t maps, ``-log10`` p and q maps);
- ``summary.csv``: one row per map, behaviour and method with the keys of
  ``neurostats.summary`` (``settings`` as JSON) and ``min_p``, the
  ``neurostats.min_p_value`` of the five methods of that map and behaviour.

GM-adjusted OLS adds each subject's mean over the mask as one more confound.

Example::

    python brain_behaviour_grid.py --subjects subjects.csv --mask mask.nii.gz \\
        --maps gm=gm_maps/ --maps wm=wm_4d.nii.gz \\
        --behaviours iq memory --confounds age sex --out results/
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from nilearn.image import load_img

import neurostats as ns

LABELS = ("ols", "ols_gm", "mean_test", "gls", "ridge")


def read_subjects(path, columns):
    """``{column: (n,) float array}``; an empty cell is NaN."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in columns if rows and c not in rows[0]]
    if not rows or missing:
        raise SystemExit(f"{path}: no rows, or no column {missing}")
    return {c: np.array([float(r[c]) if r[c].strip() else math.nan for r in rows]) for c in columns}


def map_images(path):
    """A 4-D image path, or the sorted 3-D image files of a folder."""
    p = Path(path)
    if p.is_dir():
        files = sorted(str(f) for f in p.iterdir() if f.name.endswith((".nii", ".nii.gz")))
        if not files:
            raise SystemExit(f"{path}: no .nii or .nii.gz files")
        return files
    return str(p)


def run_cell(bd, y, z, kw):
    """The five results of one map type and behaviour, by label."""
    gm = bd.mean[:, None] if z is None else np.c_[z, bd.mean]
    return {
        "ols": bd.ols(y, z, **kw),
        "ols_gm": bd.ols(y, gm, **kw),
        "mean_test": bd.mean_test(y, z, **kw),
        "gls": bd.gls(y, z, **kw),
        "ridge": bd.ridge(y, z, **kw),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--maps", required=True, action="append", metavar="NAME=PATH",
                    help="a 4-D image or a folder of 3-D images (read in file-name order)")
    ap.add_argument("--behaviours", required=True, nargs="+")
    ap.add_argument("--confounds", nargs="+", default=[])
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2809)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cols = read_subjects(args.subjects, [*args.behaviours, *args.confounds])
    n_rows = len(cols[args.behaviours[0]])
    z = np.column_stack([cols[c] for c in args.confounds]) if args.confounds else None
    mask = load_img(args.mask)
    kw = dict(seed=args.seed, n_perm=args.n_perm, n_jobs=args.n_jobs)
    out = Path(args.out)
    table = []
    for spec in args.maps:
        name, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--maps takes NAME=PATH, got {spec!r}")
        bd = ns.BrainData(map_images(path), mask)
        if bd.n != n_rows:
            raise SystemExit(f"map {name}: {bd.n} images, {args.subjects} has {n_rows} rows")
        for b in args.behaviours:
            results = run_cell(bd, cols[b], z, kw)
            cell = out / name / b
            cell.mkdir(parents=True, exist_ok=True)
            for label, r in results.items():
                r.save(cell / f"{label}.npz")
                if r.method != "mean_test":
                    for key, img in r.to_nilearn().items():
                        img.to_filename(cell / f"{label}_{key}.nii.gz")
            min_p = ns.min_p_value(list(results.values()))
            for label, row in zip(results, ns.summary(list(results.values()))):
                table.append({"map": name, "behaviour": b, "label": label, **row,
                              "settings": json.dumps(row["settings"]), "min_p": min_p})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    main()
