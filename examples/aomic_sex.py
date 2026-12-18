"""Grey matter against sex in 250 healthy young adults.

Data, in `data/aomic250/`: 250 people drawn at random from AOMIC ID1000
(Snoek et al. 2021, Scientific Data 8:85; licence CC0), their grey-matter
VBM maps averaged from 2 mm to 4 mm, and `participants.csv` with id, age,
sex, handedness, BMI, education_level and IST_intelligence_total.

The model is brain ~ sex + age + intercept. sex is coded female 0, male 1.
TFCE gives the voxels where grey matter differs; BCA says whether the
difference is a shift of the whole brain, shared brain-wide patterns, or
local. The two results open one after the other in the viewer: Ctrl+C
closes the first and opens the second.
"""

from pathlib import Path

import neurostats as ns

DATA = Path(__file__).with_name("data") / "aomic250"

brain = ns.files.volume(DATA / "maps", "sub-<id>_gm", mean_above=0.2)
behavior = ns.files.behavior(DATA / "participants.csv", id="id", score="sex", confounds=["age"])
print(ns.check_data(brain, behavior))

res = brain.glm(behavior).tfce()
print(res)
bca = brain.bca(behavior)
print(bca)

res.view(background=brain.background_map)
bca.view(background=brain.background_map)
