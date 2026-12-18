# Changelog

## 0.4.0

A new Python API, a viewer and an app. 0.3.x Python scripts need changes; the numbers are the same as in 0.3.1.

- `Volume` (brain data) and `Behavior` (score, confounds, ids) replace `BrainData`; rows pair up by id.
- Group scores and text confounds are coded as 0/1 columns, with `Behavior.levels` naming the levels.
- Fit first, inference after: `volume.glm(behavior).tfce()`; `fit.fwe()` and `fit.fdr()` likewise.
- `ols` is renamed `glm`.
- `Results` keeps each correction apart: `res.fwe`, `res.tfce`, `res.fdr`.
- `mean_test` returns `Results` directly.
- `BcaResult` has `shift`, `shared` and `local`; `patterns` is renamed `shared`.
- `mean_as_confound=True` on `glm`, `gls` and `ridge` adds the brain mean as a confound and tests it on the same draws.
- `ns.check_data(brain, behavior)` shows how the rows pair up before fitting.
- `ns.files.volume` and `ns.files.behavior` read the maps from a folder and the behaviour from a CSV.
- Progress bars for long runs.
- `Results.save` writes file format 4; 0.3 files are refused.
- tqdm and nibabel are now required.
- `Domain.from_csr` refuses a graph that is not symmetric or repeats a neighbour within a row (`ValueError` in Python, `NeuroError::InvalidAdjacency` in Rust).
- `res.view()` shows the maps on the brain in the browser.
- `ns.app()` (or `python -m neurostats`) runs the whole analysis as a page in the browser, also on a server over SSH.
- The Rust crate is in `neurostats-rs/` and the Python package at the repository root.
