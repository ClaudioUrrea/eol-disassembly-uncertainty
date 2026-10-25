"""
run_sobol.py -- Variance-based (Sobol) global sensitivity analysis of the
disassembly-cell model, using the Saltelli sampling scheme and the Jansen
(1999) total-index estimator. k = 8 factors; N*(k+2) model evaluations.

No SALib dependency; matlab/runSobol.m mirrors this analysis with sobolset,
Matousek affine-Owen scrambling and common random numbers.
"""
import numpy as np
from simulate_cell import simulate, default_params

FACTOR_NAMES = ["theta", "sigma", "psi", "p_nominal",
                "p_deg_uninformed", "p_deg_informed", "r_max", "human_time_scale"]

# Factor ranges (Table 1 of the manuscript)
BOUNDS = {
    "theta": (0.05, 0.50),
    "sigma": (0.20, 0.998),
    "psi": (0.80, 0.99),
    "p_nominal": (0.78, 1.00),
    "p_deg_uninformed": (0.20, 0.60),
    "p_deg_informed": (0.60, 0.95),
    "r_max": (0, 3),          # rounded after scaling: P(0)=P(3)=1/6, P(1)=P(2)=1/3
    "human_time_scale": (0.6, 1.6),  # scales 60-300s base draw -> 36-480s effective
}


def sobol_sequence(n, d, rng):
    """Scrambled Sobol quasi-random points (scipy.stats.qmc); plain uniform draws if unavailable."""
    try:
        rng.integers(1 << 31)  # kept so that the random stream matches the published results
        from scipy.stats import qmc
        eng = qmc.Sobol(d=d, scramble=True, seed=rng.integers(1 << 31))
        return eng.random(n)
    except Exception:
        return rng.random((n, d))


def saltelli_sample(rng, N, k):
    """Return matrices A, B (N x k) and AB[i] (N x k, i-th column from A replaced by B's)."""
    raw = sobol_sequence(N, 2 * k, rng)
    A, B = raw[:, :k], raw[:, k:]
    AB = np.empty((k, N, k))
    for i in range(k):
        AB[i] = A.copy()
        AB[i][:, i] = B[:, i]
    return A, B, AB


def scale_unit_to_params(U):
    """U: (N, 8) in [0,1]^8 -> dict of physical parameter arrays."""
    out = {}
    for j, name in enumerate(FACTOR_NAMES):
        lo, hi = BOUNDS[name]
        col = lo + U[:, j] * (hi - lo)
        if name == "r_max":
            col = np.round(col).astype(int)
        out[name] = col
    return out


N_PRODUCTS_PER_EVAL = 3000  # products averaged per model evaluation (noise-floor control)


def model_batch(U, rng, n_products=N_PRODUCTS_PER_EVAL):
    """Evaluate the three system outputs for each row of U (N,8)."""
    params = scale_unit_to_params(U)
    N = U.shape[0]
    out_ct_mean = np.empty(N)
    out_ct_var = np.empty(N)
    out_yield = np.empty(N)
    out_interv = np.empty(N)
    for i in range(N):
        p = {name: params[name][i] for name in FACTOR_NAMES}
        p["p_nominal"] = max(p["p_nominal"], p["p_deg_informed"])  # keep physically ordered
        sim = simulate(p, n_products, rng)
        out_ct_mean[i] = sim["cycle_time"].mean()
        out_ct_var[i] = sim["cycle_time"].var(ddof=1)
        out_yield[i] = sim["nondestructive"].mean()
        out_interv[i] = sim["human_intervened"].mean()
    return dict(cycle_time_mean=out_ct_mean, cycle_time_var=out_ct_var,
                yield_nondestructive=out_yield, intervention_rate=out_interv)


def sobol_indices(yA, yB, yAB):
    """Jansen (1999) estimators. yAB: (N, k)."""
    N, k = yAB.shape
    f0 = np.concatenate([yA, yB]).mean()
    varY = np.concatenate([yA, yB]).var()
    S = np.empty(k)
    ST = np.empty(k)
    for i in range(k):
        S[i] = (varY - 0.5 * np.mean((yB - yAB[:, i]) ** 2)) / varY
        ST[i] = 0.5 * np.mean((yA - yAB[:, i]) ** 2) / varY
    return S, ST


def bootstrap_ci(yA, yB, yAB, n_boot=1000, rng=None):
    N, k = yAB.shape
    rng = rng or np.random.default_rng(0)
    S_boot = np.empty((n_boot, k))
    ST_boot = np.empty((n_boot, k))
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        S_boot[b], ST_boot[b] = sobol_indices(yA[idx], yB[idx], yAB[idx])
    # 95% percentile bootstrap intervals: each returned array has shape (k,)
    lo, hi = np.percentile(S_boot, [2.5, 97.5], axis=0)
    loT, hiT = np.percentile(ST_boot, [2.5, 97.5], axis=0)
    return lo, hi, loT, hiT


def run(N, n_products, seed):
    rng = np.random.default_rng(seed)
    k = len(FACTOR_NAMES)
    A, B, AB = saltelli_sample(rng, N, k)
    sim_rng = np.random.default_rng(seed + 1)
    resA = model_batch(A, sim_rng, n_products)
    resB = model_batch(B, sim_rng, n_products)
    resAB = {out: np.empty((N, k)) for out in resA}
    for i in range(k):
        r = model_batch(AB[i], sim_rng, n_products)
        for out in r:
            resAB[out][:, i] = r[out]

    results = {}
    for out_name in resA:
        S, ST = sobol_indices(resA[out_name], resB[out_name], resAB[out_name])
        lo, hi, loT, hiT = bootstrap_ci(resA[out_name], resB[out_name], resAB[out_name],
                                         n_boot=1000, rng=np.random.default_rng(seed + 2))
        results[out_name] = dict(S=S, ST=ST, S_ci=(lo, hi), ST_ci=(loT, hiT))
    return results


if __name__ == "__main__":
    import json
    # Quick smoke test at small N; the manuscript results come from run_all.py
    for N in (256, 512):
        print(f"\n=== N = {N} ({N*(len(FACTOR_NAMES)+2)} evaluations) ===")
        res = run(N, n_products=N_PRODUCTS_PER_EVAL, seed=42)
        for out_name, r in res.items():
            print(f"\n-- {out_name} --")
            for i, name in enumerate(FACTOR_NAMES):
                print(f"  {name:20s}  S={r['S'][i]:+.3f}  ST={r['ST'][i]:+.3f}")
