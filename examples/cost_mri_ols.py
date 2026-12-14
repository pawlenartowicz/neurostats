"""neurostats on the COST MRI R2* maps.

`subjects.csv`, next to this file, is a template with made-up data: one row
per subject with an id, the path of the subject's R2* map relative to the
COST_mri folder, age, sex and a score. Replace the rows with the real ids,
map paths and measures, set COST_MRI to your copy of the COST_mri folder,
then run the rest.
"""

import csv
from pathlib import Path

import numpy as np
import neurostats as ns
from nilearn.maskers import NiftiMasker

COST_MRI = Path("path/to/COST_mri")
CSV = Path(__file__).with_name("subjects.csv")

with open(CSV, newline="") as fh:
    subjects = list(csv.DictReader(fh))
maps = [str(COST_MRI / s["map"]) for s in subjects]
score = np.array([float(s["score"]) for s in subjects])
confounds = np.array([[float(s["age"]), s["sex"] == "m"] for s in subjects], dtype=float)

masker = NiftiMasker(mask_img=str(COST_MRI / "MPM_DARTEL/waps/GM_296_DARTEL_4mm.nii")).fit()
bd = ns.BrainData(maps, masker)

# brain ~ score + age + sex + intercept: TFCE, voxel FWE and FDR from one run
r = bd.ols(score, confounds=confounds, n_perm=1000)
print(r)
r.to_nilearn()["logp_max_tfce"].to_filename("score_logp_fwe_tfce.nii.gz")
