"""The example grid script runs end to end on a small synthetic study."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("nilearn")

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "brain_behaviour_grid.py"
N = 30


def _study(tmp_path):
    rng = np.random.default_rng(2809)
    affine = np.eye(4)
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[1:7, 1:7, 1:7] = 1
    nib.Nifti1Image(mask, affine).to_filename(tmp_path / "mask.nii.gz")
    vols = rng.standard_normal((N, 8, 8, 8)).astype(np.float32)
    nib.Nifti1Image(np.moveaxis(vols, 0, -1), affine).to_filename(tmp_path / "a.nii.gz")
    folder = tmp_path / "b"
    folder.mkdir()
    for i, v in enumerate(rng.standard_normal((N, 8, 8, 8)).astype(np.float32)):
        nib.Nifti1Image(v, affine).to_filename(folder / f"s{i:02d}.nii.gz")
    beh = rng.standard_normal((N, 3))
    with open(tmp_path / "subjects.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iq", "memory", "age"])
        for i, (iq, mem, age) in enumerate(beh):
            w.writerow([iq, "" if i == 3 else mem, age])
    return tmp_path


def _run(tmp_path, *extra):
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--subjects", str(tmp_path / "subjects.csv"),
         "--mask", str(tmp_path / "mask.nii.gz"), "--n-perm", "50", "--out", str(out), *extra],
        check=True,
    )
    with open(out / "summary.csv", newline="") as f:
        return out, list(csv.DictReader(f))


def test_grid_script_writes_every_output(tmp_path):
    study = _study(tmp_path)
    out, rows = _run(study, "--maps", f"a={study / 'a.nii.gz'}", "--maps", f"b={study / 'b'}",
                     "--behaviours", "iq", "memory", "--confounds", "age")
    assert len(rows) == 2 * 2 * 5
    for m in ("a", "b"):
        for b in ("iq", "memory"):
            cell = out / m / b
            for label in ("ols", "ols_gm", "mean_test", "gls", "ridge"):
                assert (cell / f"{label}.npz").is_file()
            for label in ("ols", "ols_gm", "gls", "ridge"):
                for key in ("t", "logp_max_t", "logq_fdr", "tfce", "logp_max_tfce"):
                    assert (cell / f"{label}_{key}.nii.gz").is_file(), (cell, label, key)
    for r in rows:
        assert 0 < float(r["min_p"]) <= 1
    # The NaN cell of memory leaves that subject out of every method of the cell.
    assert {r["n_used"] for r in rows if r["behaviour"] == "memory"} == {str(N - 1)}


def test_grid_script_without_confounds(tmp_path):
    study = _study(tmp_path)
    _, rows = _run(study, "--maps", f"a={study / 'a.nii.gz'}", "--behaviours", "iq")
    assert len(rows) == 5
