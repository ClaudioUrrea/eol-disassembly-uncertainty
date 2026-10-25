"""
make_motion_timing_figure.py -- Figure_RoboDK_MotionTiming.png: histograms of
the pooled EMPIRICAL RoboDK segment times (robodk/data/robodk_motion_times_run*.json)
overlaid with the fitted Gamma densities (motion_distribution_fits.json).

Run fit_motion_distributions.py first. Output goes to ../figures/.
Font: Palatino Linotype if installed, otherwise TeX Gyre Pagella (metric clone).

Author: Claudio Urrea (USACH).
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gamma as gamma_dist

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_twin"))
from palatino_style import apply_palatino  # noqa: E402

apply_palatino()

SEGMENTS = ["Approach", "Grasp", "Extract", "Retract"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

files = sorted(glob.glob(os.path.join(HERE, "data", "robodk_motion_times_run*.json")))
pooled = {s: [] for s in SEGMENTS}
for fpath in files:
    raw = json.load(open(fpath))["raw_segment_times"]
    for s in SEGMENTS:
        for j in range(1, 6):
            pooled[s].extend(raw.get(f"{s}_Joint{j}", []))
fits = json.load(open(os.path.join(HERE, "motion_distribution_fits.json")))["segments"]

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, s, c in zip(axes, SEGMENTS, COLORS):
    t = np.asarray(pooled[s])
    edges = np.linspace(t.min(), t.max(), 30)
    ax.hist(t, bins=edges, density=True, color=c, alpha=0.65, edgecolor="white",
            linewidth=0.4, label=f"Empirical ($n$ = {t.size})")
    a, sc = fits[s]["alpha"], fits[s]["scale"]
    x = np.linspace(t.min(), t.max(), 400)
    ax.plot(x, gamma_dist.pdf(x, a=a, scale=sc), color="black", lw=1.5,
            label=rf"Gamma ($\alpha$ = {a:.0f})")
    lo, hi = np.percentile(t, [0.5, 99])
    pad = 0.15 * (hi - lo)
    ax.set_xlim(max(0.0, lo - pad), hi + pad)
    ax.set_title(f"{s}  ($\\mu$ = {a * sc:.4f} s)")
    ax.set_xlabel("Segment time (s)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)   # headroom for the legend
    ax.legend(loc="upper right", frameon=False)
axes[0].set_ylabel("Probability density")
plt.tight_layout()
out = os.path.join(HERE, "..", "figures", "Figure_RoboDK_MotionTiming.png")
plt.savefig(out, dpi=600)
print("Wrote", os.path.abspath(out))
