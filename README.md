# neurostats

[![crates.io](https://img.shields.io/crates/v/neurostats.svg)](https://crates.io/crates/neurostats)
[![PyPI](https://img.shields.io/pypi/v/neurostats.svg)](https://pypi.org/project/neurostats/)
[![CI](https://github.com/pawlenartowicz/neurostats/actions/workflows/ci.yml/badge.svg)](https://github.com/pawlenartowicz/neurostats/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/neurostats.svg)](#license)

**Threshold-free cluster enhancement (TFCE) and TFCE permutation tests for brain images, in Rust and Python.**

## What it does

- **TFCE** of a statistic map over a masked brain volume or any graph (for example a surface mesh).
- **Permutation inference** for a linear model fitted at every voxel, `brain ~ tested + confounds + intercept`. One run gives the t map, voxel family-wise error (FWE) p-values from the max-t null, voxel false discovery rate (FDR) q-values, and, optionally, TFCE with max-TFCE FWE p-values. With no tested regressor it runs the one-sample test.
- **Mean test.** One whole-brain p-value for each subject's mean over the brain against a behaviour.
- **GLS and ridge t maps** that weight subjects by whole-brain similarity, with a fixed λ.
- **BCA:** a behaviour tested against the brain as a whole-brain shift, shared patterns and a local effect, in one call.
- **Several methods, one answer.** Methods called with the same seed, draw count and subjects use the same shuffles, so `min_p_value` combines their results exactly.
- **Matches the reference tools.** TFCE reproduces MNE-Python and nilearn to a relative tolerance of 1e-12, and the permutation engine reproduces the t and TFCE maps of nilearn `permuted_ols` to 1e-10.
- **Reproducible.** Results are bit-identical for every thread count, and a finished run can be extended with more permutations.
- **Portable.** The core has no I/O, no `unsafe`, needs no standard library, and builds for WebAssembly. The Python package takes nilearn maskers and images directly.

## Install

```toml
[dependencies]
neurostats = "0.3"
```

```bash
pip install neurostats
```

Minimum supported Rust version: **1.85**.

## Example

```rust
use neurostats::{Conn, Domain, PermOpts, Tail, TfceParams, Weighting, tfce_ols};

// y: subject-major, y[i * V + v] = subject i at node v; n subjects.
let dom = Domain::from_volume([3, 1, 1], Conn::Face);
let y = [2.0, 0.3, 0.0, 2.5, -0.4, 0.0, 1.8, 0.1, 0.0, 2.2, -0.2, 0.0];
let age = [31.0, 45.0, 28.0, 52.0]; // tested regressor, one value per subject
let sex = [0.0, 1.0, 1.0, 0.0]; // confounds, row-major n × c
let p = TfceParams { e: 0.5, h: 2.0, start: 0.0, step: 1.0, weighting: Weighting::Exact };
let opts = PermOpts::new(Some(p), Tail::TwoSided, 42, 5000); // TFCE on, seed 42, 5000 draws

// brain ~ age + sex + intercept, t of age:
let r = tfce_ols(&dom, &y, 4, Some(&age), &sex, &opts).unwrap();
// brain ~ intercept, t of the intercept: the one-sample test.
let one = tfce_ols(&dom, &y, 4, None, &[], &opts).unwrap();
// r.stat_obs, r.p_fwe_t (voxel FWE), r.q_fdr, r.p_fwe (max-TFCE FWE), r.p_unc
```

The Python package (`pip install neurostats`):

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

For more on Python, see [`python/README.md`](python/README.md).

## Documentation

- [Rust crate guide](Documentation/rust/README.md) — domains, TFCE weightings, the permutation engine, reproducibility, features, how it is checked
- [Python API guide](Documentation/python/api.md) — `BrainData`, `Result`, every method, parameter, default and field
- [neurostats and nilearn](Documentation/python/nilearn_io.md) — maskers and images in, images out, and what matches nilearn

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

[GPL-3.0-or-later](LICENSE).

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
