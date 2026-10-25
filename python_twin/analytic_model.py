"""
analytic_model.py -- Closed-form expectations of the disassembly-cell model and
their use as an independent check on the Monte Carlo results.

Because joints are independent and each retry is an independent Bernoulli trial,
the per-joint escalation probability, the human-intervention rate, the
non-destructive yield and the mean cycle time have exact closed forms
(manuscript, Section 3.6, Equations (1)-(5)):

    q_c   = (1 - p_c)^(r_max + 1)                        escalation prob., class c
    q     = (1-theta) q_nom + 0.9 theta [sigma q_inf + (1-sigma) q_unin]
    I     = 1 - (1 - q)^J                                  intervention rate
    Y     = (1 - (1 - h) q)^J                              non-destructive yield
    E[T]  = J [ A t_task + 0.1 theta t_ver + q * 180 eta ] mean cycle time
    A     = (1-theta) a(p_nom) + 0.9 theta [sigma a(p_inf) + (1-sigma) a(p_unin)],
    a(p)  = (1 - (1-p)^(r_max+1)) / p                      mean attempts
    sigma*(theta) = [(1-theta) q_nom + 0.9 theta q_unin - q*] / [0.9 theta (q_unin - q_inf)],
    q*    = 1 - (1 - I*)^(1/J)                             design frontier

Inspection specificity psi does not appear anywhere, and eta enters only E[T]:
these are the structural zeros that the Sobol analysis recovers numerically.

The script compares the closed forms with results.json and interaction_check.json,
recomputes the frontier exactly, and repeats the Sobol analysis on the noise-free
closed forms (same Saltelli design as run_all.py at N = 8192, and N = 2^16 with
bootstrap intervals). Output: analytic_check.json. Runtime: about one minute.

Author: Claudio Urrea (USACH).
"""
import json
import os

import numpy as np

from simulate_cell import (MOTION_TIME_PARAMS, J_PER_PRODUCT, MISSING_FRACTION,
                           HUMAN_TIME_LOW, HUMAN_TIME_HIGH,
                           HUMAN_SUCCESS_NONDESTRUCTIVE, default_params)
from run_sobol import saltelli_sample, sobol_indices, scale_unit_to_params, FACTOR_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
T_TASK = sum(a * s for a, s in MOTION_TIME_PARAMS.values())                 # 1.4676 s
T_VER = MOTION_TIME_PARAMS["Approach"][0] * MOTION_TIME_PARAMS["Approach"][1] * 0.5
H_MEAN = 0.5 * (HUMAN_TIME_LOW + HUMAN_TIME_HIGH)                            # 180 s


def closed_form(theta, sigma, p_nominal, p_deg_uninformed, p_deg_informed,
                r_max, human_time_scale, psi=None, J=J_PER_PRODUCT):
    """Exact expectations; accepts scalars or NumPy arrays (psi is ignored by design)."""
    r = np.asarray(r_max)
    d = (1.0 - MISSING_FRACTION) * theta
    q_c = lambda p: (1.0 - p) ** (r + 1)
    a_c = lambda p: (1.0 - (1.0 - p) ** (r + 1)) / p
    q = (1 - theta) * q_c(p_nominal) + d * (sigma * q_c(p_deg_informed) + (1 - sigma) * q_c(p_deg_uninformed))
    A = (1 - theta) * a_c(p_nominal) + d * (sigma * a_c(p_deg_informed) + (1 - sigma) * a_c(p_deg_uninformed))
    I = 1 - (1 - q) ** J
    Y = (1 - (1 - HUMAN_SUCCESS_NONDESTRUCTIVE) * q) ** J
    T = J * (A * T_TASK + MISSING_FRACTION * theta * T_VER + q * H_MEAN * human_time_scale)
    return dict(q=q, intervention_rate=I, yield_nondestructive=Y, cycle_time_mean=T)


def sigma_star(theta, target, p):
    """Minimum sigma for intervention rate <= target (closed-form design frontier)."""
    r = p["r_max"]
    qn, qi, qu = [(1 - p[k]) ** (r + 1) for k in ("p_nominal", "p_deg_informed", "p_deg_uninformed")]
    d = (1.0 - MISSING_FRACTION) * np.asarray(theta, float)
    q_star = 1 - (1 - target) ** (1 / J_PER_PRODUCT)
    return ((1 - np.asarray(theta)) * qn + d * qu - q_star) / (d * (qu - qi))


def closed_form_batch(U):
    P = scale_unit_to_params(U)
    P["p_nominal"] = np.maximum(P["p_nominal"], P["p_deg_informed"])  # as in run_sobol.model_batch
    out = closed_form(**{k: P[k] for k in FACTOR_NAMES})
    return {k: out[k] for k in ("cycle_time_mean", "intervention_rate", "yield_nondestructive")}


def sobol_closed_form(N, seed, n_boot=0):
    A, B, AB = saltelli_sample(np.random.default_rng(seed), N, len(FACTOR_NAMES))
    yA, yB = closed_form_batch(A), closed_form_batch(B)
    yAB = [closed_form_batch(AB[i]) for i in range(len(FACTOR_NAMES))]
    res = {}
    rng = np.random.default_rng(seed + 2)
    for k in yA:
        Y_AB = np.stack([y[k] for y in yAB], axis=1)
        S, ST = sobol_indices(yA[k], yB[k], Y_AB)
        entry = dict(S=S.tolist(), ST=ST.tolist(), interaction_share=float(1 - S.sum()))
        if n_boot:
            sh = np.empty(n_boot)
            for b in range(n_boot):
                idx = rng.integers(0, N, N)
                Sb, _ = sobol_indices(yA[k][idx], yB[k][idx], Y_AB[idx])
                sh[b] = 1 - Sb.sum()
            entry["interaction_share_ci"] = np.percentile(sh, [2.5, 97.5]).tolist()
        res[k] = entry
    return res


if __name__ == "__main__":
    base = default_params()
    res = json.load(open(os.path.join(HERE, "results.json")))
    out = {"t_task_s": T_TASK, "t_verification_s": T_VER}

    cf = closed_form(**base)
    out["baseline"] = {"closed_form": {k: float(v) for k, v in cf.items()},
                       "simulated": res["baseline"]}

    th = np.asarray(res["propagation"]["theta"])
    cfp = closed_form(**dict(base, theta=th))
    out["propagation_closed_form"] = {k: np.asarray(cfp[k]).tolist()
                                      for k in ("intervention_rate", "yield_nondestructive", "cycle_time_mean")}

    out["theta_equals_1_cycle_time_closed_form"] = float(closed_form(**dict(base, theta=1.0))["cycle_time_mean"])

    inter = {}
    for r in range(4):
        lo = closed_form(**dict(base, r_max=r, sigma=0.20))
        hi = closed_form(**dict(base, r_max=r, sigma=0.998))
        inter[f"r_max={r}"] = {
            "intervention_reduction_points": float(100 * (lo["intervention_rate"] - hi["intervention_rate"])),
            "cycle_time_reduction_s": float(lo["cycle_time_mean"] - hi["cycle_time_mean"])}
    out["interaction_closed_form"] = inter

    v_lo = 1 - closed_form(**dict(base, theta=0.10, sigma=0.95))["intervention_rate"]
    v_hi = 1 - closed_form(**dict(base, theta=0.40, sigma=0.95))["intervention_rate"]
    out["validation_closed_form"] = {"completion_low": float(v_lo), "completion_high": float(v_hi),
                                     "gap_points": float(100 * (v_lo - v_hi))}

    grid = np.asarray(res["frontier"]["theta_grid"])
    out["frontier_closed_form"] = {"theta_grid": grid.tolist(),
                                   "sigma_star": {str(t): sigma_star(grid, t, base).tolist()
                                                  for t in (0.05, 0.10, 0.15)},
                                   "sigma_star_theta_0.35": {str(t): float(sigma_star(0.35, t, base))
                                                             for t in (0.05, 0.10, 0.15)}}

    out["sobol_closed_form_N8192_same_design"] = sobol_closed_form(8192, seed=43)
    out["sobol_closed_form_N65536"] = sobol_closed_form(2 ** 16, seed=2026, n_boot=1000)

    json.dump(out, open(os.path.join(HERE, "analytic_check.json"), "w"), indent=2)
    b = out["baseline"]
    print("Baseline closed form vs simulated:",
          {k: (round(b["closed_form"][k], 5), round(b["simulated"][k], 5))
           for k in ("intervention_rate", "yield_nondestructive", "cycle_time_mean")})
    print("Frontier sigma* at theta = 0.50:",
          {t: round(v[-1], 3) for t, v in out["frontier_closed_form"]["sigma_star"].items()})
    print("Saved analytic_check.json")
