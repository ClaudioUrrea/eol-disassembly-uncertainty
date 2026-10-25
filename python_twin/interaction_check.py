"""
interaction_check.py -- Direct check of the inspection-sensitivity x retry-budget
interaction reported in the Results (RQ2): the gain from raising sigma from 0.20 to
0.998 at theta = 0.20 (other factors at baseline), for each retry budget r_max.
Writes interaction_check.json. 100,000 products per point, seed 7.
"""
import json
import numpy as np
from simulate_cell import simulate, outputs_from_sim, default_params

base = default_params()
out = {}
for r in (0, 1, 2, 3):
    lo = outputs_from_sim(simulate(dict(base, r_max=r, sigma=0.20), 100_000, np.random.default_rng(7)))
    hi = outputs_from_sim(simulate(dict(base, r_max=r, sigma=0.998), 100_000, np.random.default_rng(7)))
    out[f"r_max={r}"] = {
        "intervention_sigma_0.20": lo["intervention_rate"], "intervention_sigma_0.998": hi["intervention_rate"],
        "intervention_reduction_points": 100 * (lo["intervention_rate"] - hi["intervention_rate"]),
        "cycle_time_reduction_s": lo["cycle_time_mean"] - hi["cycle_time_mean"],
    }
    print(r, {k: round(float(v), 4) for k, v in out[f"r_max={r}"].items()})
json.dump(out, open("interaction_check.json", "w"), indent=2, default=float)
