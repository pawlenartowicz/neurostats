"""Writes a small study into the folder named by the first argument: twelve
maps, eleven of them with a row in the table, and a score that moves one block."""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def main(root: Path) -> None:
    rng = np.random.default_rng(11)
    score = rng.standard_normal(12)
    for k in range(12):
        data = (rng.standard_normal((14, 14, 14)) * 0.3 + 3).astype(np.float32)
        data[4:8, 4:8, 4:8] += score[k]
        data[:2] = 0
        folder = root / "mri" / f"sub-{k:02d}"
        folder.mkdir(parents=True)
        nib.save(nib.Nifti1Image(data, np.diag([3.0, 3, 3, 1])), folder / f"sub-{k:02d}_gm.nii.gz")
    rows = [f"{k:02d},{score[k]},{20 + k % 5}" for k in range(1, 12)]
    (root / "table.csv").write_text("id,score,age\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
