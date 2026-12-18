"""Results of simulated data as folders for `viewer.test.js`, written with
`neurostats.view.write` into `fixtures/` beside this file."""

import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

import neurostats as ns
from neurostats.view import write

HERE = Path(__file__).parent / "fixtures"
SHAPE = (20, 24, 18)
# Left and right are flipped, as in many images.
AFFINE = np.array([[-4.0, 0, 0, 38], [0, 4, 0, -46], [0, 0, 4, -34], [0, 0, 0, 1]])
N = 30


def main():
    rng = np.random.default_rng(2809)
    i, j, k = np.indices(SHAPE)
    mask = ((i - 9.5) / 8) ** 2 + ((j - 11.5) / 10) ** 2 + ((k - 8.5) / 7) ** 2 <= 1
    img = nib.Nifti1Image(mask.astype(np.uint8), AFFINE)
    x = rng.standard_normal(N)
    y = rng.standard_normal((N, int(mask.sum()))) + 5
    blob = ((i >= 4) & (i <= 7) & (j >= 8) & (j <= 12) & (k >= 6) & (k <= 10))[mask]
    other = ((i >= 13) & (i <= 15) & (j >= 12) & (j <= 15) & (k >= 8) & (k <= 10))[mask]
    noise = ns.Volume(y, img)
    y = y + 1.5 * np.outer(x, blob) - 1.5 * np.outer(x, other)
    vol, beh = ns.Volume(y, img), ns.Behavior(x, confounds=rng.standard_normal(N))
    fit, background = vol.glm(beh), vol.background_map
    results = {
        "fdr": (fit.fdr(), background),
        "fwe": (fit.fwe(n_perm=200), None),
        "tfce": (fit.tfce(n_perm=200), background),
        "bca": (vol.bca(beh, n_perm=200), background),
        "nothing": (noise.glm(beh).fwe(n_perm=200), background),
    }
    shutil.rmtree(HERE, ignore_errors=True)
    for name, (res, bg) in results.items():
        (HERE / name).mkdir(parents=True)
        write(res, HERE / name, bg)
    nib.save(nib.Nifti1Image(np.ones((5, 5, 5), np.float32), np.eye(4)), HERE / "other_grid.nii.gz")
    nib.save(nib.Nifti1Image((mask * 100).astype(np.int16), AFFINE), HERE / "own.nii.gz")


if __name__ == "__main__":
    main()
