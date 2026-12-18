"""A GLM with TFCE on the COST MRI data, in the neurostats app.

Run this file and the app opens in the browser. In it:

- Brain data: folder `COST_mri/MPM_DARTEL/waps/wap_4mm`, pattern
  `<id>/Results/wap2_wsub-<id>_R2s_WLS1`, mask
  `COST_mri/MPM_DARTEL/waps/GM_296_DARTEL_4mm.nii`;
- Behaviour: `subjects.csv`, id `id`, score `score`, confounds `age` and `sex`;
- Analysis: GLM / OLS, with TFCE.

Stop it with Ctrl+C.
"""

import neurostats as ns

ns.app()
