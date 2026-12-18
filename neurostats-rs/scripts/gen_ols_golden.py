"""Saved OLS run for `tests/ols_oracle.rs::ols_without_confounds_matches_the_saved_run`.

Writes `tests/fixtures/ols_no_confounds.json`: neurostats's own output, not an
outside oracle. Data: 16 subjects on a 4 × 3 × 1 volume (12 nodes),
`numpy.random.default_rng(2809)`, `x = rng.standard_normal(16)`,
`y = rng.standard_normal((16, 12))`, `y[:, :4] += 0.8 * x[:, None]`. Run:
`Volume(y, Domain.from_volume((4, 3, 1))).glm(Behavior(x)).tfce(params="exact",
tail="two_sided", seed=2809, n_perm=50)`, no confounds.

Provenance: regenerated on 2026-12-17 from the kernel that shuffles the
behaviour residual (neurostats 0.4.0 working tree). The earlier file, recorded
from the design-row shuffle (Freedman–Lane) kernel, differed from it by at
most 2.5e-15 relative. The Rust test checks the run at `rel 1e-12`.

Keys: `source`, `shape`, `n`, `seed`, `n_perm`, `y` (subject-major `n × 12`,
flat), `x` (`n`), `t`, `tfce`, `null_max_t`, `null_max_tfce`.

Run from the repo root: `venv/bin/python neurostats-rs/scripts/gen_ols_golden.py [OUT]` (default OUT is the fixture path
above, relative to the repo).
"""

import json
import pathlib
import sys

import numpy as np

import neurostats as ns

SEED = 2809
N = 16
SHAPE = (4, 3, 1)
N_PERM = 50


def floats(a) -> list[float]:
    # json writes each float with repr, which round-trips every f64 exactly.
    return [float(v) for v in np.asarray(a).ravel()]


def main() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal(N)
    y = rng.standard_normal((N, 12))
    y[:, :4] += 0.8 * x[:, None]
    r = ns.Volume(y, ns.Domain.from_volume(SHAPE)).glm(ns.Behavior(x)).tfce(
        params="exact", tail="two_sided", seed=SEED, n_perm=N_PERM
    )
    out = {
        "source": (
            "neurostats's own output (scripts/gen_ols_golden.py), not an outside oracle; "
            "recorded 2026-12-17 from the behaviour-residual shuffle kernel."
        ),
        "neurostats_version": ns.__version__,
        "shape": list(SHAPE),
        "n": N,
        "seed": SEED,
        "n_perm": N_PERM,
        "y": floats(y),
        "x": floats(x),
        "t": floats(r.stat),
        "tfce": floats(r.tfce.map),
        "null_max_t": floats(r.fwe.null),
        "null_max_tfce": floats(r.tfce.null),
    }
    default = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ols_no_confounds.json"
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
