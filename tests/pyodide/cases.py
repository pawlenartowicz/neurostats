"""A run of every model with TFCE on one small simulated brain, for the same
run natively and in Pyodide (`run.mjs`).

`python cases.py FILE.npz` writes the maps, p-values and nulls.
"""

import sys

import nibabel as nib
import numpy as np

import neurostats as ns

N = 30
N_PERM = 200


def run() -> dict:
    """`{"model.test.field": array}`."""
    rng = np.random.default_rng(2809)
    i, j, k = np.indices((12, 10, 8))
    mask = ((i - 5.5) / 5.5) ** 2 + ((j - 4.5) / 4.5) ** 2 + ((k - 3.5) / 3.5) ** 2 <= 1
    parcel = ((i >= 7) & (i <= 9) & (j >= 3) & (j <= 6) & (k >= 2) & (k <= 5))[mask]
    x, conf = rng.standard_normal(N), rng.standard_normal((N, 2))
    y = rng.standard_normal((N, len(parcel))) + np.outer(x, parcel)
    # Not `@`: the BLAS of the two numpys would give other data.
    for _ in range(3):
        y += np.outer(rng.standard_normal(N), rng.standard_normal(len(parcel)))
    vol = ns.Volume(y, nib.Nifti1Image(mask.astype(np.uint8), np.diag([2.0, 2, 2, 1])))
    beh = ns.Behavior(x, confounds=conf)

    out = {"data.y": y}
    for name in ("glm", "gls", "ridge"):
        fit = getattr(vol, name)(beh)
        res = fit.tfce(n_perm=N_PERM)
        out |= {f"{name}.stat": res.stat, f"{name}.fdr.q": fit.fdr().fdr.q,
                f"{name}.fwe.null": res.fwe.null, f"{name}.fwe.p_fwe": res.fwe.p_fwe,
                f"{name}.tfce.map": res.tfce.map, f"{name}.tfce.null": res.tfce.null,
                f"{name}.tfce.p_fwe": res.tfce.p_fwe, f"{name}.tfce.p_unc": res.tfce.p_unc}
    bca = vol.bca(beh, n_perm=N_PERM)
    for name in ("shift", "shared", "local"):
        test = getattr(bca, name)
        out |= {f"bca.{name}.stat": test.stat, f"bca.{name}.null": test.null, f"bca.{name}.p": test.p}
    centres = bca.local.centre_results
    return out | {"bca.local.centres.stat": centres.stat, "bca.local.centres.tfce": centres.tfce.map,
                  "bca.local.p_fwe": bca.local.p_fwe, "bca.local.extent": bca.local.extent}


def compare(native: dict, here: dict) -> None:
    """Prints, per array, `equal` (the same bits) or the largest difference:
    absolute, and relative to the larger of the two values."""
    if native.keys() != here.keys():
        raise ValueError(f"not the same arrays: {sorted(native.keys() ^ here.keys())}")
    for name, a in native.items():
        a, b = np.asarray(a), np.asarray(here[name])
        if (a.shape, a.dtype) != (b.shape, b.dtype):
            raise ValueError(f"{name}: {a.dtype}{a.shape} native, {b.dtype}{b.shape} in Pyodide")
        if a.tobytes() == b.tobytes():
            print(f"{name:24} equal")
            continue
        a, b = a.astype(float), b.astype(float)
        d, size = np.abs(a - b), np.maximum(np.abs(a), np.abs(b))
        rel = np.divide(d, size, out=np.zeros_like(d), where=size > 0)
        print(f"{name:24} {(d != 0).sum()} of {d.size} differ, "
              f"absolute {d.max():.2g}, relative {rel.max():.2g}")


if __name__ == "__main__":
    np.savez(sys.argv[1], **run())
