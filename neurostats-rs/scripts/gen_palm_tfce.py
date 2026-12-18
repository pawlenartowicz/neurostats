#!/usr/bin/env python3
"""Generate tests/fixtures/tfce_palm.json: TFCE maps from FSL `fslmaths -tfce`
and from PALM's `palm_tfce`, on the same inputs.

    PATH=$PATH:$HOME/opt/PALM:$HOME/opt/micromamba/envs/fsl/bin \\
    python scripts/gen_palm_tfce.py --fsl-bin ~/opt/micromamba/envs/fsl/bin \\
        --palm ~/opt/PALM --out tests/fixtures/tfce_palm.json

numpy, scipy and nibabel are generation-time tools only (CI runs `cargo test`
against the committed fixture). FSL and PALM are never CI dependencies.

Settings: H = 2, E = 0.5, connectivity 6, one 3-D image per map.

What each tool does (read from source, checked against the output below)

FSL: `fslmaths <in> -tfce H E C` calls `tfce(im, H, E, C, minT=0, deltaT=0)`
(fsl/avwutils `fslmaths.cc`), the template `tfce` in fsl/newimage
`newimagefns.h`.
  * Step: `deltaT = max/100` (float32; `maxT = data.max()`), thresholds
    `curThr = minT, minT+deltaT, ...` accumulated in float32 by `curThr += deltaT`
    while `curThr < maxT + deltaT`. The threshold list is therefore not
    `i * deltaT`: the float32 additions drift, and whether the top threshold
    lands below or above `max` decides if the largest voxel gets a last band.
    The generator reproduces the loop in float32 and stores the list.
  * Membership: strict, `value > curThr`.
  * Weight of a band: `size^E * curThr^H`, with NO factor for the step.
    The `curThr = 0` pass has weight 0.
  * Voxels: only the interior `1 .. n-2` along each axis is scanned, so the
    outer one-voxel frame of the image is always 0. Every map here is padded
    with a zero frame for that reason. Needs at least 3 voxels per axis.
  * Output: float32 image.

PALM: `palm_tfce.m`, called directly (the command line cannot run TFCE on one
3-D image, since one image is one subject). Settings `opts.tfce.deltah = 0`
is PALM's "auto".
  * Step: `dh = max(X)/100` (double), thresholds `h = dh, 2dh, ..., max`
    (Octave `for h = dh:dh:max(D(:))`, the last element of the range is the
    limit itself).
  * Membership: non-strict, `bwconncomp(D >= h, conn)`.
  * Weight of a band: `size^E * h^H`, and the whole sum is multiplied by `dh`
    at the end (`tfcestat * dh`), so PALM includes the step factor.
  * The result equals `Weighting::Nilearn` of the crate (100 steps, `>=`,
    weight `h^H`, top threshold = max) times `dh`.
  * Voxels: all of the mask; no border exclusion.

PALM's and FSL's maps are different quantities (step factor, membership, grid),
so each is compared with its own rule in `tests/tfce_oracle.rs`.
"""
import argparse
import glob
import json
import os
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from scipy import ndimage

H, E, CONN = 2.0, 0.5, 6
HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "..", "tests", "fixtures")

OCTAVE_SCRIPT = """\
addpath('{palm}');
pkg load image;
dims = load('{d}/dims.txt')';
mask = reshape(logical(load('{d}/mask.txt')), dims);
X = load('{d}/x.txt')';
opts.npcmod = false; opts.MV = false; opts.forcemaskinter = false;
opts.tfce.deltah = 0; opts.tfce.H = {H}; opts.tfce.E = {E}; opts.tfce.conn = {conn};
plm.nmasks = 1; plm.masks{{1}}.data = mask; plm.Yisvol = true;
t = palm_tfce(X, 1, opts, plm);
out = zeros(dims); out(mask) = t;
dlmwrite('{d}/out.txt', out(:), 'precision', '%.17g');
"""


def fixture_map(name):
    """(stat on in-mask nodes in C order, mask, dims) of a tfce_<name>.json fixture."""
    with open(os.path.join(FIX, f"tfce_{name}.json")) as f:
        fx = json.load(f)
    mask = np.array([c == "1" for c in fx["mask"]]).reshape(fx["dims"])
    vol = np.zeros(fx["dims"])
    vol[mask] = fx["stat"]
    return vol


def smooth_map():
    rng = np.random.default_rng(2809)
    vol = ndimage.gaussian_filter(rng.standard_normal((20, 20, 20)), sigma=2)
    return vol * (5.0 / vol.max())


def fsl_thresholds(vmax):
    """The thresholds `fslmaths -tfce` visits (float32 loop, see module docstring)."""
    f = np.float32
    dt = f(float(vmax) / 100.0)
    lim = f(vmax) + dt
    ths, cur = [], f(0)
    while cur < lim:
        ths.append(cur)
        cur = f(cur + dt)
    return ths


def band_sum(vol, mask, ths, weights, strict):
    """Reference sum by scipy labelling, 6-connectivity. Used only to cross-check."""
    out = np.zeros(vol.shape)
    st = ndimage.generate_binary_structure(3, 1)
    for h, w in zip(ths, weights):
        mem = (vol > h) if strict else (vol >= h)
        mem &= mask
        lab, n = ndimage.label(mem, structure=st)
        if n:
            sizes = np.bincount(lab.ravel())
            out += np.where(lab > 0, sizes[lab] ** E, 0.0) * w
    return out


def version_of(env, pkg):
    for p in glob.glob(os.path.join(env, "conda-meta", f"{pkg}-*.json")):
        with open(p) as f:
            m = json.load(f)
        if m["name"] == pkg:
            return m["version"]
    return None


def run_palm(palm, vol, mask, tmp):
    for name, arr in (("dims", np.array(vol.shape, float)),
                      ("mask", mask.ravel(order="F").astype(float)),
                      ("x", vol.ravel(order="F")[mask.ravel(order="F")])):
        np.savetxt(os.path.join(tmp, name + ".txt"), arr, fmt="%.17g")
    script = os.path.join(tmp, "run.m")
    with open(script, "w") as f:
        f.write(OCTAVE_SCRIPT.format(palm=palm, d=tmp, H=H, E=E, conn=CONN))
    subprocess.run(["/usr/bin/octave", "--no-gui", "--norc", "-q", script],
                   check=True, timeout=550)
    return np.loadtxt(os.path.join(tmp, "out.txt")).reshape(vol.shape, order="F")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsl-bin", required=True)
    ap.add_argument("--palm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fsl_bin, palm = os.path.expanduser(a.fsl_bin), os.path.expanduser(a.palm)
    env = os.path.dirname(os.path.normpath(fsl_bin))
    versions = {
        "fsl-avwutils": version_of(env, "fsl-avwutils"),
        "fsl-newimage": version_of(env, "fsl-newimage"),
        "palm_git_commit": subprocess.run(
            ["git", "-C", palm, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip(),
        "octave": subprocess.run(["/usr/bin/octave", "--version"], capture_output=True,
                                 text=True, check=True).stdout.splitlines()[0],
    }
    cases = []
    maps = [(n, fixture_map(n)) for n in ("grid4", "blob", "ties")] + [("smooth20", smooth_map())]
    with tempfile.TemporaryDirectory() as tmp:
        for name, inner in maps:
            # Zero frame: fslmaths scans the interior only.
            vol = np.pad(inner, 1).astype(np.float32)
            mask = np.pad(np.ones(inner.shape, bool) if name == "smooth20"
                          else fixture_mask(name), 1)
            vol = np.where(mask, vol, np.float32(0))
            vol64 = vol.astype(np.float64)  # float32-rounded values, what both tools read
            vmax = float(vol.max())
            src = os.path.join(tmp, f"{name}.nii")
            nib.save(nib.Nifti1Image(vol, np.eye(4)), src)
            dst = os.path.join(tmp, f"{name}_fsl.nii")
            subprocess.run([os.path.join(fsl_bin, "fslmaths"), src, "-tfce", str(int(H)), str(E),
                            str(CONN), dst], check=True, timeout=550,
                           env={**os.environ, "FSLOUTPUTTYPE": "NIFTI"})
            fsl = np.asarray(nib.load(dst).dataobj, dtype=np.float64)
            pal = run_palm(palm, vol64, mask, tmp)

            ths = [float(t) for t in fsl_thresholds(vmax)]
            ref_fsl = band_sum(vol64, mask, ths, [t ** H for t in ths], True)
            dh = vmax / 100.0
            pth = [k * dh for k in range(1, 100)] + [vmax]
            ref_palm = band_sum(vol64, mask, pth, [h ** H * dh for h in pth], False)
            for tool, got, ref in (("fsl", fsl, ref_fsl), ("palm", pal, ref_palm)):
                err = np.abs(got - ref)[mask].max() / max(np.abs(ref).max(), 1e-300)
                print(f"{name:9s} {tool:5s} max|diff|/max|ref| vs scipy check = {err:.3e}")

            cases.append({
                "name": name,
                "dims": list(vol.shape),
                "conn": CONN,
                "mask": "".join("1" if m else "0" for m in mask.ravel()),
                "stat": vol64[mask].tolist(),
                "e": E,
                "h": H,
                "fsl": {"thresholds": ths, "expected": fsl[mask].tolist()},
                "palm": {"dh": dh, "expected": pal[mask].tolist()},
            })
    with open(a.out, "w") as f:
        json.dump({"versions": versions, "cases": cases}, f)
    print("wrote", a.out, versions)


def fixture_mask(name):
    with open(os.path.join(FIX, f"tfce_{name}.json")) as f:
        fx = json.load(f)
    return np.array([c == "1" for c in fx["mask"]]).reshape(fx["dims"])


if __name__ == "__main__":
    main()
