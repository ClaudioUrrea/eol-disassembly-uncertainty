"""
run_all.py -- Full pipeline: baseline Monte Carlo, Sobol convergence check
(N=2^12 vs 2^13), design frontier, and figure generation. Produces
results.json consumed by the manuscript's Results section.
"""
import json
import numpy as np
from simulate_cell import simulate, outputs_from_sim, default_params
from run_sobol import run, FACTOR_NAMES, BOUNDS, N_PRODUCTS_PER_EVAL

OUT = {}

# ---------- 1. Baseline behaviour ----------
rng = np.random.default_rng(1000)
base = default_params()
sim_base = simulate(base, 20000, rng)
out_base = outputs_from_sim(sim_base)
OUT["baseline"] = {k: float(v) for k, v in out_base.items()}
print("Baseline:", OUT["baseline"])

# ---------- 2. Propagation of theta (RQ1) ----------
thetas = np.linspace(0.05, 0.50, 10)
prop = {"theta": thetas.tolist(), "cycle_time_mean": [], "cycle_time_p95": [],
        "yield_nondestructive": [], "intervention_rate": []}
for th in thetas:
    p = dict(base, theta=float(th))
    o = outputs_from_sim(simulate(p, 20000, rng))
    prop["cycle_time_mean"].append(o["cycle_time_mean"])
    prop["cycle_time_p95"].append(o["cycle_time_p95"])
    prop["yield_nondestructive"].append(o["yield_nondestructive"])
    prop["intervention_rate"].append(o["intervention_rate"])
OUT["propagation"] = prop
print("Propagation (theta sweep) computed.")

# ---------- 3. Sobol convergence: N=4096 vs 8192 ----------
res_4096 = run(N=4096, n_products=N_PRODUCTS_PER_EVAL, seed=42)
res_8192 = run(N=8192, n_products=N_PRODUCTS_PER_EVAL, seed=43)


def to_serializable(res):
    out = {}
    for k, v in res.items():
        out[k] = {
            "S": v["S"].tolist(), "ST": v["ST"].tolist(),
            "S_ci_lo": v["S_ci"][0].tolist(), "S_ci_hi": v["S_ci"][1].tolist(),
            "ST_ci_lo": v["ST_ci"][0].tolist(), "ST_ci_hi": v["ST_ci"][1].tolist(),
        }
    return out


OUT["sobol_N4096"] = to_serializable(res_4096)
OUT["sobol_N8192"] = to_serializable(res_8192)
OUT["factor_names"] = FACTOR_NAMES

# Convergence metric: max abs difference in total-effect indices between N levels
max_diff = {}
for out_name in res_4096:
    d = np.max(np.abs(res_4096[out_name]["ST"] - res_8192[out_name]["ST"]))
    max_diff[out_name] = float(d)
OUT["sobol_convergence_max_ST_diff"] = max_diff
print("Sobol convergence (max |ST_4096 - ST_8192|):", max_diff)

# ---------- 4. Design frontier (RQ3): minimum sigma for target intervention rate ----------
target_rates = [0.05, 0.10, 0.15]
theta_grid = np.linspace(0.05, 0.50, 12)
sigma_grid = np.linspace(0.20, 0.998, 25)
frontier = {str(t): [] for t in target_rates}
rng_f = np.random.default_rng(777)
for th in theta_grid:
    interv_by_sigma = []
    for sg in sigma_grid:
        p = dict(base, theta=float(th), sigma=float(sg))
        o = outputs_from_sim(simulate(p, 8000, rng_f))
        interv_by_sigma.append(o["intervention_rate"])
    interv_by_sigma = np.array(interv_by_sigma)
    for t in target_rates:
        feasible = np.where(interv_by_sigma <= t)[0]
        min_sigma = float(sigma_grid[feasible[0]]) if feasible.size > 0 else float("nan")
        frontier[str(t)].append(min_sigma)
OUT["frontier"] = {"theta_grid": theta_grid.tolist(), "sigma_by_target": frontier}
print("Design frontier computed.")

# ---------- 5. Directional validation against literature archetypes ----------
# Full reproduction of Ueda et al. 2024 (smartphones, 88.3% success, Wilson 95% CI
# 86.4-90.0, n = 1213) and Ishikura et al. 2026 (air-conditioning units, 78.3%,
# Wilson 95% CI 70.1-84.8, n = 120) is not attempted: those figures mix robot
# execution, retry policy and inspection accuracy, and the two products are
# different archetypes, not two theta levels of one archetype (Section 4.6).
# The check is directional: the higher-degradation archetype must show a lower
# model completion rate (1 - intervention rate) than the lower-degradation one,
# compared with the 10.0-point gap between the two sources.
low_theta, high_theta = 0.10, 0.40
rng_v = np.random.default_rng(555)  # independent seed; do not reuse the advanced shared rng
completion_low = 1.0 - outputs_from_sim(simulate(dict(base, theta=low_theta, sigma=0.95), 20000, rng_v))["intervention_rate"]
completion_high = 1.0 - outputs_from_sim(simulate(dict(base, theta=high_theta, sigma=0.95), 20000, rng_v))["intervention_rate"]
OUT["validation_direction"] = {
    "low_degradation_theta": low_theta, "completion_low_degradation": completion_low,
    "high_degradation_theta": high_theta, "completion_high_degradation": completion_high,
    "model_gap_points": 100 * (completion_low - completion_high),
    "literature_gap_points_ueda_minus_ishikura": 10.0,
}
print("Validation (direction):", OUT["validation_direction"])

# ---------- 6. Jansen noise floor (intrinsic Monte Carlo noise of each output) ----------
from run_sobol import sobol_sequence, model_batch
U_nf = sobol_sequence(2048, len(FACTOR_NAMES), np.random.default_rng(99))
y1 = model_batch(U_nf, np.random.default_rng(1))
y2 = model_batch(U_nf, np.random.default_rng(2))
OUT["jansen_noise_floor"] = {
    k: float(0.5 * np.mean((y1[k] - y2[k]) ** 2) / np.var(np.concatenate([y1[k], y2[k]])))
    for k in y1}
OUT["n_products_per_sobol_eval"] = N_PRODUCTS_PER_EVAL
print("Jansen noise floor (Var_noise / Var_Y):", OUT["jansen_noise_floor"])

with open("results.json", "w") as f:
    json.dump(OUT, f, indent=2)
print("\nSaved results.json")
