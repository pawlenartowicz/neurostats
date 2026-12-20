# Changelog

## 0.5.0

The app on the web, with nothing to install. Results of the Python package are the same as in 0.4.0, bit for bit.

- The app runs at https://pawlenartowicz.pl/neurostats/, with Python inside the browser tab. The data stay on your computer. Its limits are in the app guide.
- The local app lists scikit-learn under Libraries.
- Stop in the app ends the whole chain of steps that a click started, not only the one that runs.
- Stop and Ctrl+C also end the set-up of `bca`, before its first shuffle.
- A step of the app that runs out of memory says so.
- The popups of the app write strings with double quotes and read back only code laid out as they write it. Code from the 0.4.0 app, and the same call on one line, count as custom code.
- A script that the 0.4.0 app kept in the browser is not brought back. Export it before the update.
- An app on a server whose saved script is damaged starts with an empty one, and keeps the old file as `script.broken.json`.
- The viewer's `?data=` takes the address of `view.json`, not of its folder, and `background` in that file is an entry `{"file": ...}`, not a name.
- With `n_jobs=1` a fit runs on the calling thread and starts no second one.
- Rust: `PermOpts::cancel` is a function that returns `true` to stop the run, in place of an `AtomicBool`. It also stops the set-up of BCA.
- Rust: `PermOpts` and `PermProblem` no longer implement `Debug`.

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
