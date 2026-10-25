"""
make_figures.py -- Generates the simulation-result figures of the manuscript
from results.json (produced by run_all.py):

  Figure_Propagation.png     -- RQ1: outputs vs degradation prevalence theta
  Figure_Sobol_Combined.png  -- RQ2: first-order and total Sobol indices
                                (N = 8192, 95% bootstrap CIs), three outputs
  Figure_Frontier.png        -- RQ3: minimum inspection sensitivity vs theta
                                (closed form, Eq. (5), and simulation grid)

Typography: Palatino Linotype if installed, otherwise TeX Gyre Pagella
(metric-compatible clone) -- see palatino_style.py. The RoboDK figures are
produced by robodk/make_motion_timing_figure.py and
robodk/annotate_robodk_figure.py.

Author: Claudio Urrea (USACH).
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from palatino_style import apply_palatino
from analytic_model import closed_form, sigma_star
from simulate_cell import default_params
from scipy.optimize import brentq

font = apply_palatino(base_size=11)
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "..", "figures")
os.makedirs(OUTDIR, exist_ok=True)

d = json.load(open(os.path.join(HERE, "results.json")))
names = d["factor_names"]
SYMBOL = {
    "theta": r"$\theta$", "sigma": r"$\sigma$", "psi": r"$\psi$",
    "p_nominal": r"$p_{\mathrm{nom}}$", "p_deg_uninformed": r"$p_{\mathrm{deg}}^{\mathrm{unin}}$",
    "p_deg_informed": r"$p_{\mathrm{deg}}^{\mathrm{inf}}$", "r_max": r"$r_{\max}$",
    "human_time_scale": r"$\eta$",
}
C1, C2, C3, C4 = "#4C72B0", "#55A868", "#C44E52", "#DD8452"

# ---------------- Figure: propagation of theta (RQ1) ----------------
prop = d["propagation"]
th = np.asarray(prop["theta"])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
axes[0].plot(th, prop["cycle_time_mean"], "o-", color=C1, label="Mean")
axes[0].plot(th, prop["cycle_time_p95"], "s--", color=C4, label="95th percentile")
# theta at which the closed-form intervention rate, Eq. (2), reaches 5 %
base = default_params()
theta_5 = brentq(lambda x: closed_form(**dict(base, theta=x))["intervention_rate"] - 0.05, 0.05, 0.50)
axes[0].axvline(theta_5, color="0.5", lw=0.8, ls=":")
axes[0].set_yscale("log")
axes[0].set_ylabel("Cycle time per product (s)")
axes[0].legend(frameon=False, loc="upper left")
axes[1].plot(th, 100 * np.asarray(prop["yield_nondestructive"]), "o-", color=C2)
axes[1].set_ylabel("Non-destructive yield (%)")
axes[2].plot(th, 100 * np.asarray(prop["intervention_rate"]), "o-", color=C3)
axes[2].set_ylabel("Human-intervention rate (%)")
for ax, lab in zip(axes, "abc"):
    ax.set_xlabel(r"Degradation prevalence, $\theta$")
    ax.grid(alpha=0.3, lw=0.5)
    ax.set_title(f"({lab})", loc="left")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "Figure_Propagation.png"), dpi=600)
plt.close()

# ---------------- Figure: Sobol indices, three outputs (RQ2) ----------------
OUTPUTS = [("cycle_time_mean", "Mean cycle time"),
           ("intervention_rate", "Human-intervention rate"),
           ("yield_nondestructive", "Non-destructive yield")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for ax, (key, title), lab in zip(axes, OUTPUTS, "abc"):
    r = d["sobol_N8192"][key]
    S, ST = np.asarray(r["S"]), np.asarray(r["ST"])
    S_err = np.vstack([S - np.asarray(r["S_ci_lo"]), np.asarray(r["S_ci_hi"]) - S])
    ST_err = np.vstack([ST - np.asarray(r["ST_ci_lo"]), np.asarray(r["ST_ci_hi"]) - ST])
    order = np.argsort(-ST)
    x = np.arange(len(names))
    ax.bar(x - 0.2, S[order], 0.4, yerr=np.clip(S_err[:, order], 0, None), capsize=2,
           color=C1, label=r"First order, $S_i$", error_kw=dict(lw=0.8))
    ax.bar(x + 0.2, ST[order], 0.4, yerr=np.clip(ST_err[:, order], 0, None), capsize=2,
           color=C4, label=r"Total effect, $S_{T_i}$", error_kw=dict(lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels([SYMBOL[names[i]] for i in order], fontsize=11)
    ax.set_title(f"({lab}) {title}", loc="left")
    ax.axhline(0, color="black", lw=0.6)
    ax.grid(axis="y", alpha=0.3, lw=0.5)
axes[0].set_ylabel("Sobol index")
axes[0].legend(frameon=False, loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "Figure_Sobol_Combined.png"), dpi=600)
plt.close()

# ---------------- Figure: design frontier (RQ3) ----------------
front = d["frontier"]
fig, ax = plt.subplots(figsize=(6, 4.3))
th_fine = np.linspace(0.02, 0.50, 400)
for (t, sig), mk, col in zip(front["sigma_by_target"].items(), "osD", [C3, C4, C2]):
    s_cf = sigma_star(th_fine, float(t), base)
    keep = s_cf >= 0.20                      # below 0.20 the lowest examined sigma suffices
    ax.plot(th_fine[keep], s_cf[keep], "-", color=col, lw=1.6,
            label=f"Target rate = {float(t):.0%}")
    ax.plot(front["theta_grid"], sig, linestyle="none", marker=mk, color=col, ms=6,
            markerfacecolor="white", markeredgewidth=1.4)
ax.plot([], [], "k-", lw=1.6, label="Closed form, Eq. (5)")
ax.plot([], [], "ko", ls="none", markerfacecolor="white", markeredgewidth=1.4,
        label="Simulation grid")
ax.set_xlabel(r"Degradation prevalence, $\theta$")
ax.set_ylabel(r"Minimum inspection sensitivity, $\sigma$")
ax.grid(alpha=0.3, lw=0.5)
ax.set_xlim(0.03, 0.52)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "Figure_Frontier.png"), dpi=600)
plt.close()

print("Figures written to", os.path.abspath(OUTDIR), "| font:", font)
