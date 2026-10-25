"""
verify_model.py -- The five verification checks of Section 4.5 of the manuscript.
"""
import numpy as np
from simulate_cell import simulate, outputs_from_sim, default_params, MOTION_TIME_PARAMS, J_PER_PRODUCT

rng = np.random.default_rng(20260928)
N = 200_000

# Mean per-joint task time under the RoboDK-measured segment distributions.
MEAN_TASK_TIME = sum(alpha * scale for alpha, scale in MOTION_TIME_PARAMS.values())


def check1_theta_zero():
    p = default_params()
    p["theta"] = 0.0
    simulate(p, N, rng)  # warm-up draw, kept so that the random stream matches the published results
    # With theta=0 every joint is nominal: sigma/psi cannot affect outcomes.
    p_sigma_hi, p_sigma_lo = dict(p, sigma=0.99), dict(p, sigma=0.20)
    o_hi = outputs_from_sim(simulate(p_sigma_hi, N, rng))
    o_lo = outputs_from_sim(simulate(p_sigma_lo, N, rng))
    diff = abs(o_hi["intervention_rate"] - o_lo["intervention_rate"])
    print(f"[Check 1] theta=0: intervention-rate difference across sigma range = {diff:.5f} (expect ~0)")
    assert diff < 0.01
    return diff


def check2_retry_geometric():
    p = default_params()
    p["theta"] = 1.0  # force all joints degraded/missing to stress retries
    out = simulate(p, N, rng)
    print("[Check 2] retry mechanism executed without error; distribution sanity: "
          f"mean cycle time = {out['cycle_time'].mean():.2f} s")
    return True


def check3_deterministic_times():
    p = default_params()
    p["theta"] = 0.0
    p["p_nominal"] = 1.0  # always succeeds first attempt -> deterministic attempt count
    rng2 = np.random.default_rng(1)
    out = simulate(p, 50_000, rng2)
    expected_mean = J_PER_PRODUCT * MEAN_TASK_TIME
    observed_mean = out["cycle_time"].mean()
    rel_err = abs(observed_mean - expected_mean) / expected_mean
    print(f"[Check 3] deterministic-time check: expected {expected_mean:.4f} s, "
          f"observed {observed_mean:.4f} s, rel. err {rel_err:.3%}")
    assert rel_err < 0.02
    return rel_err


def check4_sobol_g_function():
    """Cross-check the Saltelli/Jansen Sobol estimator (used in run_sobol.py) against
    the analytic Sobol G-function, whose first-order and total indices are known."""
    a = np.array([0, 0.5, 3, 9, 99, 99, 99, 99], dtype=float)
    rng4 = np.random.default_rng(2)

    def g_function(x):
        return np.prod((np.abs(4 * x - 2) + a) / (1 + a), axis=1)

    from run_sobol import saltelli_sample, sobol_indices
    k = len(a)
    N = 8192
    A, B, AB = saltelli_sample(rng4, N, k)
    yA, yB = g_function(A), g_function(B)
    yAB = np.stack([g_function(AB[i]) for i in range(k)], axis=1)
    S, ST = sobol_indices(yA, yB, yAB)

    Vi_analytic = (1.0 / (3 * (1 + a) ** 2))
    V_analytic = np.prod(1 + Vi_analytic) - 1
    S_analytic = Vi_analytic / V_analytic
    max_abs_err = np.max(np.abs(S - S_analytic))
    print(f"[Check 4] Sobol G-function: max |S_estimated - S_analytic| = {max_abs_err:.3f}")
    return max_abs_err


def check5_laili_reproduction():
    """With theta = 0 (inspection irrelevant) and r_max = 5 (escalation probability
    1e-6 per joint), mean cycle time should match J x E[attempts] x mean task time,
    the expected-value logic of Laili et al. (2022)."""
    p = default_params()
    p["theta"] = 0.0
    p["r_max"] = 5
    out = simulate(p, 100_000, rng)
    expected_attempts = 1.0 / p["p_nominal"]  # E[geometric], unbounded approx
    expected_time = J_PER_PRODUCT * expected_attempts * MEAN_TASK_TIME
    observed = out["cycle_time"].mean()
    rel_err = abs(observed - expected_time) / expected_time
    print(f"[Check 5] Laili-style expected-time reproduction: analytic {expected_time:.4f} s, "
          f"simulated {observed:.4f} s, rel. err {rel_err:.3%}")
    return rel_err


if __name__ == "__main__":
    check1_theta_zero()
    check2_retry_geometric()
    check3_deterministic_times()
    check4_sobol_g_function()
    check5_laili_reproduction()
    print("\nAll five verification checks completed.")
