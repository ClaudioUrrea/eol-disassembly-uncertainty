"""
simulate_cell.py -- Stochastic discrete-event model of a human-robot disassembly cell
(Python reference implementation; matlab/simulateCell.m mirrors it term by term).

Each product has J = 5 joints. Each joint is nominal, degraded or missing; it is
non-nominal with probability theta, and non-nominal joints are degraded (90%) or
missing (10%). An imperfect inspection (sensitivity sigma, specificity psi) flags
joints; the robot attempts each joint with a success probability that depends on
the true state and on the strategy chosen from the inspection outcome, retries up
to r_max times, and escalates to a human operator if every attempt fails. The
operator takes U(60, 300) s x human_time_scale and succeeds without damage with
probability 0.97. See Section 3 of the manuscript.

Author: Claudio Urrea (USACH). Companion code to "End-of-Life Uncertainty and
Inspection Accuracy in Human-Robot Disassembly Cells: A Stochastic Systems Model
with Variance-Based Sensitivity Analysis".
"""
import numpy as np

J_PER_PRODUCT = 5
MISSING_FRACTION = 0.10  # fraction of non-nominal joints that are missing vs degraded

# UR10e motion timing: method-of-moments Gamma fits to the RoboDK measurements
# (robodk/fit_motion_distributions.py -> robodk/motion_distribution_fits.json;
# RoboDK at real-time simulation speed, 3 runs x 5 joints x 20 repetitions =
# 300 samples per segment).
# (shape alpha, scale in seconds) for Approach, Grasp, Extract, Retract.
MOTION_TIME_PARAMS = {
    "Approach": (3572.51, 0.000142997),   # mean 0.5109 s
    "Grasp": (2427.35, 0.000150703),      # mean 0.3658 s
    "Extract": (939.061, 0.000247821),    # mean 0.2327 s
    "Retract": (2139.83, 0.000167405),    # mean 0.3582 s
}

# The task time of a joint is the sum of the four segment times (generate_task_times);
# every retry repeats the joint's sampled task time.

HUMAN_TIME_LOW, HUMAN_TIME_HIGH = 60.0, 300.0  # s, operator time before scaling by human_time_scale
HUMAN_SUCCESS_NONDESTRUCTIVE = 0.97  # assumed operator success without damage


def generate_task_times(rng, n_samples):
    """
    Generate task times by summing segment times (Approach + Grasp + Extract + Retract).
    Each segment is drawn from its fitted Gamma distribution.
    Returns array of length n_samples with total task time per joint (seconds).
    """
    total_time = np.zeros(n_samples)
    for seg_name in ["Approach", "Grasp", "Extract", "Retract"]:
        alpha, scale = MOTION_TIME_PARAMS[seg_name]
        total_time += rng.gamma(shape=alpha, scale=scale, size=n_samples)
    return total_time


def default_params():
    """Baseline (mid-point) parameter set; ranges in Table 1 of the manuscript."""
    return dict(
        theta=0.20,           # EoL degradation prevalence
        sigma=0.85,           # inspection sensitivity
        psi=0.90,             # inspection specificity
        p_nominal=0.90,       # success prob, nominal joint, nominal strategy
        p_deg_uninformed=0.38,  # success prob, degraded joint, uninformed strategy (anchor: Li et al. 2026, Symmetry 18, 981)
        p_deg_informed=0.88,    # success prob, degraded joint, informed strategy (same anchor)
        r_max=2,              # retry budget
        human_time_scale=1.0,  # scales the 60-300s human intervention time draw
    )


def simulate(params, n_products, rng):
    """
    Vectorized Monte Carlo simulation of n_products disassembly cycles.

    Returns a dict of per-product arrays: cycle_time, nondestructive (bool),
    human_intervened (bool), n_human_tasks (int).
    """
    theta = params["theta"]
    sigma = params["sigma"]
    psi = params["psi"]
    p_nom = params["p_nominal"]
    p_deg_u = params["p_deg_uninformed"]
    p_deg_i = params["p_deg_informed"]
    r_max = int(round(params["r_max"]))
    hscale = params["human_time_scale"]

    n_joints = n_products * J_PER_PRODUCT

    # True hidden state: 0 = nominal, 1 = degraded, 2 = missing
    non_nominal = rng.random(n_joints) < theta
    is_missing = non_nominal & (rng.random(n_joints) < MISSING_FRACTION)
    is_degraded = non_nominal & ~is_missing
    true_nonnominal = is_degraded | is_missing  # union used for inspection accuracy

    # Inspection: flags joint as "needs informed strategy"
    flag = np.empty(n_joints, dtype=bool)
    # true non-nominal -> detected with prob sigma (sensitivity)
    flag[true_nonnominal] = rng.random(true_nonnominal.sum()) < sigma
    # true nominal -> correctly cleared with prob psi (specificity); flagged (false positive) otherwise
    nominal_mask = ~true_nonnominal
    flag[nominal_mask] = rng.random(nominal_mask.sum()) >= psi

    cycle_time = np.zeros(n_joints)
    nondestructive = np.ones(n_joints, dtype=bool)
    human_intervened = np.zeros(n_joints, dtype=bool)

    # Missing joints: no removal task, only a verification pass (Approach-segment
    # distribution with its scale halved); nothing to damage.
    n_missing = is_missing.sum()
    if n_missing > 0:
        cycle_time[is_missing] = rng.gamma(
            MOTION_TIME_PARAMS["Approach"][0],
            MOTION_TIME_PARAMS["Approach"][1] * 0.5,
            n_missing
        )

    active = ~is_missing  # joints requiring an execution attempt

    # Success probability per joint given true state and chosen (flagged) strategy
    p_success = np.empty(n_joints)
    p_success[nominal_mask] = p_nom  # a false positive does not change a nominal joint's success probability
    deg_flagged = is_degraded & flag
    deg_unflagged = is_degraded & ~flag
    p_success[deg_flagged] = p_deg_i
    p_success[deg_unflagged] = p_deg_u

    idx_active = np.where(active)[0]
    n_active = idx_active.size
    p_active = p_success[idx_active]

    # Number of attempts until success, truncated at r_max+1 (geometric, vectorized)
    max_attempts = r_max + 1
    u = rng.random((max_attempts, n_active))
    success_matrix = u < p_active  # shape (max_attempts, n_active)
    any_success = success_matrix.any(axis=0)
    first_success = np.argmax(success_matrix, axis=0)  # index of first True (0 if none True -> 0)
    n_attempts = np.where(any_success, first_success + 1, max_attempts)

    task_time = generate_task_times(rng, n_active)
    cycle_time[idx_active] = task_time * n_attempts

    needs_human = idx_active[~any_success]
    human_intervened[needs_human] = True
    n_h = needs_human.size
    if n_h > 0:
        h_time = rng.uniform(HUMAN_TIME_LOW, HUMAN_TIME_HIGH, n_h) * hscale
        cycle_time[needs_human] += h_time
        h_success = rng.random(n_h) < HUMAN_SUCCESS_NONDESTRUCTIVE
        nondestructive[needs_human] = h_success

    # Aggregate per product
    cycle_time_p = cycle_time.reshape(n_products, J_PER_PRODUCT).sum(axis=1)
    nondestructive_p = nondestructive.reshape(n_products, J_PER_PRODUCT).all(axis=1)
    human_p = human_intervened.reshape(n_products, J_PER_PRODUCT).any(axis=1)
    n_human_tasks_p = human_intervened.reshape(n_products, J_PER_PRODUCT).sum(axis=1)

    return dict(
        cycle_time=cycle_time_p,
        nondestructive=nondestructive_p,
        human_intervened=human_p,
        n_human_tasks=n_human_tasks_p,
    )


def outputs_from_sim(sim_out):
    """Reduce a simulate() result to the three scalar system outputs used in RQ1-RQ3."""
    ct = sim_out["cycle_time"]
    yield_nd = sim_out["nondestructive"].mean()
    intervention_rate = sim_out["human_intervened"].mean()
    return dict(
        cycle_time_mean=ct.mean(),
        cycle_time_var=ct.var(ddof=1),
        cycle_time_p95=np.percentile(ct, 95),
        yield_nondestructive=yield_nd,
        intervention_rate=intervention_rate,
    )
