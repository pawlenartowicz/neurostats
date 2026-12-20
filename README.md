# neurostats

**Threshold-free cluster enhancement (TFCE) and permutation tests for brain images, on a Rust core.**

- Permutation inference for a linear model fitted at every voxel: the t map, voxel family-wise error (FWE) p-values, voxel false discovery rate (FDR) q-values and, optionally, TFCE with max-TFCE FWE p-values. The one-sample test and a whole-brain mean test are included, and so are GLS and ridge t maps with a fixed lambda.
- BCA: a behaviour tested against the brain as a whole-brain shift, shared patterns and a local effect, in one call.
- Takes nilearn maskers and images as they are and gives images back. nilearn is not needed to install or import the package; the runtime dependencies are numpy, tqdm and nibabel.
- The `"nilearn"` preset reproduces nilearn `calculate_tfce` to a relative tolerance of 1e-12, and `Volume.glm` reproduces the t and TFCE maps of nilearn `permuted_ols` to 1e-10. The `"mne"` weighting reproduces MNE-Python TFCE to 1e-12.
- Methods called with the same seed, draw count and subjects use the same shuffles, so `min_p_value` combines their results exactly.
- Results are the same, bit for bit, for every number of threads, and a result can be extended with more permutations.
- `res.view()` shows the maps in the browser. `ns.app()` runs the whole analysis as a page in the browser, also on a server over SSH.
- The [web app](https://pawlenartowicz.pl/neurostats/) is the same page with nothing to install. The data stay on your computer.

## Install

```bash
pip install neurostats
```

## Quick start

```python
import neurostats as ns

brain = ns.files.volume("mri", "sub-<id>_gm", mean_above=0.2)    # mri/sub-001_gm.nii.gz, ...
behavior = ns.files.behavior("participants.csv", id="id", score="age", confounds=["sex"])
print(ns.check_data(brain, behavior))                             # how the rows pair up

res = brain.glm(behavior).tfce()                                  # TFCE, voxel FWE and FDR
print(res)
res.view(background=brain.background_map)                         # the maps in the browser
```

The same steps without code:

```python
ns.app()
```

Or without installing anything: https://pawlenartowicz.pl/neurostats/

## Documentation

- [API guide](https://github.com/pawlenartowicz/neurostats/blob/main/Documentation/python/api.md) — `Volume`, `Behavior`, `Fit`, `Results`, every method, parameter, default and field.
- [The app](https://github.com/pawlenartowicz/neurostats/blob/main/Documentation/python/app.md) — `ns.app()`, the same steps as a page in the browser, also on a server over SSH, and the web app with its limits.
- [neurostats and nilearn](https://github.com/pawlenartowicz/neurostats/blob/main/Documentation/python/nilearn_io.md) — maskers and images in, images out, and what matches nilearn.

## License

GPL-3.0-or-later.

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
