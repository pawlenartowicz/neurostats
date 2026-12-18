"""White matter (FA) in epilepsy surgery: left against right resection.

Data, in `data/ideas/`: the IDEAS dataset (Imaging Database for Epilepsy And
Surgery; Taylor et al. 2025, Epilepsia; on OpenNeuro). 295 FA maps from
diffusion MRI in MNI space, averaged from 2 mm to 4 mm: 197 people with
drug-resistant focal epilepsy before surgery and 98 controls.
`participants.csv` holds id, group (patient, control), sex, age_bin (age at
scan in 5-year bins) and, for patients, op_side (L, R), op_lobe (T, F, P, O)
and pathology.

The model is FA ~ op_side + sex + intercept, among patients: controls have
no op_side and are left out. op_side is coded L 0, R 1. A side effect points
one way in one hemisphere and the other way in the other, so it does not
shift the whole brain; BCA tests it in three parts, TFCE voxel by voxel.
For patients against controls, use score="group". The two results open one
after the other in the viewer: Ctrl+C closes the first and opens the second.
"""

from pathlib import Path

import neurostats as ns

DATA = Path(__file__).with_name("data") / "ideas"

brain = ns.files.volume(DATA / "maps", "sub-<id>_fa", mean_above=0.2)
behavior = ns.files.behavior(DATA / "participants.csv", id="id", score="op_side", confounds=["sex"])
print(ns.check_data(brain, behavior))

res = brain.glm(behavior).tfce()
print(res)
bca = brain.bca(behavior)
print(bca)

res.view(background=brain.background_map)
bca.view(background=brain.background_map)
