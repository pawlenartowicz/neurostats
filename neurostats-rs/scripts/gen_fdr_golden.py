"""Benjamini–Hochberg golden for `tests/pvalue_oracle.rs::q_fdr_matches_scipy`.

Writes `tests/fixtures/fdr_bh.json`: 50 t values drawn from Student t with
df = 17 (numpy `default_rng(2809).standard_t`), the first 10 shifted by +3,
two exact ties (node 21 = node 20, node 31 = node 30) and one exact 0
(node 40). For each tail the per-node p from `scipy.stats.t.sf` (two-sided
`2·sf(|t|)` capped at 1, positive `sf(t)`, negative `sf(−t)`) and the q from
`scipy.stats.false_discovery_control(p, method="bh")`.

A node with `t == 0` exactly gets `p = 1` under every tail. That is the
crate's rule, not scipy's (scipy would give 0.5 one-sided): the permutation
engine gives a node the store zeroed `t = 0`, and such a node carries no evidence.

Run: `python scripts/gen_fdr_golden.py [OUT]` (default OUT is the fixture path
above, relative to the repo).
"""

import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import stats

SEED = 2809
DF = 17
V = 50


def main() -> None:
    rng = np.random.default_rng(SEED)
    t = rng.standard_t(DF, size=V)
    t[:10] += 3.0
    t[21] = t[20]
    t[31] = t[30]
    t[40] = 0.0
    tails = {}
    for name, p in [
        ("two_sided", np.minimum(2.0 * stats.t.sf(np.abs(t), DF), 1.0)),
        ("positive", stats.t.sf(t, DF)),
        ("negative", stats.t.sf(-t, DF)),
    ]:
        p = np.where(t == 0.0, 1.0, p)
        q = stats.false_discovery_control(p, method="bh")
        tails[name] = {"p": p.tolist(), "q": q.tolist()}
    out = {
        "generator": "scripts/gen_fdr_golden.py",
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "seed": SEED,
        "df": DF,
        "t": t.tolist(),
        "tails": tails,
    }
    default = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "fdr_bh.json"
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
