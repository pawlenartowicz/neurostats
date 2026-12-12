# neurostats

**Threshold-free cluster enhancement (TFCE) and permutation tests for brain images, on a Rust core.**

- Permutation inference for a linear model fitted at every voxel: the t map, voxel family-wise error (FWE) p-values, voxel false discovery rate (FDR) q-values and, optionally, TFCE with max-TFCE FWE p-values. The one-sample test and a whole-brain mean test are included, and so are GLS and ridge t maps with a fixed lambda.
- BCA: a behaviour tested against the brain as a whole-brain shift, shared patterns and a local effect, in one call.
- Takes nilearn maskers and images as they are and gives images back. nilearn is not needed to install or import the package; the only runtime dependency is numpy.
- The `"nilearn"` preset reproduces nilearn `calculate_tfce` to a relative tolerance of 1e-12, and `BrainData.ols` reproduces the t and TFCE maps of nilearn `permuted_ols` to 1e-10. The `"mne"` weighting reproduces MNE-Python TFCE to 1e-12.
- Methods called with the same seed, draw count and subjects use the same shuffles, so `min_p_value` combines their results exactly.
- Results are the same, bit for bit, for every number of threads, and a result can be extended with more permutations.

## Install

```bash
pip install neurostats
```

## Quick start

```python
import numpy as np
import neurostats as ns
from nilearn.maskers import NiftiMasker

masker = NiftiMasker(mask_img="mask.nii.gz").fit()
bd = ns.BrainData(subject_files, masker)                  # mask once, keep the data

# brain ~ age + sex + tiv + intercept, t of age at every voxel
Z = np.column_stack([sex, tiv])
r_ols = bd.ols(age, confounds=Z, n_perm=5000)             # TFCE, voxel FWE and FDR from one run
r_gm = bd.ols(age, confounds=np.c_[Z, bd.mean], n_perm=5000)  # GM-adjusted
r_mt = bd.mean_test(age, confounds=Z, n_perm=5000)        # one whole-brain p
r_gls = bd.gls(age, confounds=Z, n_perm=5000)             # lam = V / n_used

r_ols.to_nilearn()["logp_max_tfce"].to_filename("age_logp_fwe_tfce.nii.gz")
ns.min_p_value([r_ols, r_gm, r_mt])                       # same seed, draws and subjects, so exact
ns.summary([r_ols, r_gm, r_mt, r_gls])                    # one dict per result

# brain ~ intercept: the one-sample test
one = bd.one_sample(n_perm=5000)
```

## Documentation

- [API guide](https://github.com/pawlenartowicz/neurostats/blob/main/Documentation/python/api.md) — `BrainData`, `Result`, every method, parameter, default and field.
- [neurostats and nilearn](https://github.com/pawlenartowicz/neurostats/blob/main/Documentation/python/nilearn_io.md) — maskers and images in, images out, and what matches nilearn.

## License

GPL-3.0-or-later.

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
