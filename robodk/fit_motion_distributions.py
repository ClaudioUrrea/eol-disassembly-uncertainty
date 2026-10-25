"""
fit_motion_distributions.py -- Fits Gamma distributions to the real UR10e
motion-timing data measured in RoboDK by extract_motion_times.py.

Reads every raw measurement file in robodk/data/ (robodk_motion_times_run*.json),
pools the raw_segment_times of each segment type (Approach, Grasp, Extract,
Retract) over all 5 joints x 20 repetitions x N runs, and fits Gamma(alpha, scale)
by the method of moments:
    alpha = (mu / sd)^2,   scale = sd^2 / mu   (mean = alpha*scale)

Writes motion_distribution_fits.json next to this script and prints the
MOTION_TIME_PARAMS block used in python_twin/simulate_cell.py (and mirrored
in matlab/simulateCell.m).

Usage (from the robodk/ folder):
    python fit_motion_distributions.py                 # uses data/robodk_motion_times_run*.json
    python fit_motion_distributions.py a.json b.json   # explicit file list

Author: Claudio Urrea (USACH).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEGMENTS = ["Approach", "Grasp", "Extract", "Retract"]
N_JOINTS = 5


def load_segments(json_files):
    pooled = {s: [] for s in SEGMENTS}
    for fpath in json_files:
        with open(fpath, "r") as f:
            raw = json.load(f)["raw_segment_times"]
        for s in SEGMENTS:
            for j in range(1, N_JOINTS + 1):
                pooled[s].extend(raw.get(f"{s}_Joint{j}", []))
        print(f"  loaded {os.path.basename(fpath)}")
    return {s: np.asarray(v, dtype=float) for s, v in pooled.items()}


def fit_gamma_mom(times):
    mu, sd = float(np.mean(times)), float(np.std(times))
    return mu, sd, (mu / sd) ** 2, sd ** 2 / mu


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "data", "robodk_motion_times_run*.json")))
    if not files:
        sys.exit("No robodk_motion_times_run*.json files found in robodk/data/.")
    print(f"Pooling {len(files)} measurement run(s):")
    pooled = load_segments(files)

    fits = {}
    for s in SEGMENTS:
        t = pooled[s]
        mu, sd, alpha, scale = fit_gamma_mom(t)
        fits[s] = dict(n_samples=int(t.size), mean=mu, std=sd, min=float(t.min()),
                       max=float(t.max()), alpha=alpha, scale=scale)
        print(f"{s:9s} n={t.size:4d}  mean={mu:.4f} s  sd={sd:.4f} s  "
              f"alpha={alpha:.6g}  scale={scale:.6g} s")

    total = sum(f["mean"] for f in fits.values())
    print(f"Mean per-joint task time (sum of segment means): {total:.4f} s")

    print("\nMOTION_TIME_PARAMS = {")
    for s in SEGMENTS:
        print(f'    "{s}": ({fits[s]["alpha"]:.6g}, {fits[s]["scale"]:.6g}),')
    print("}")

    out = {
        "description": (f"Method-of-moments Gamma fits to UR10e motion timing measured in "
                        f"RoboDK at real-time simulation speed ({len(files)} runs, "
                        f"{fits['Approach']['n_samples']} samples per segment)"),
        "source_files": [os.path.basename(f) for f in files],
        "segments": fits,
    }
    out_path = os.path.join(HERE, "motion_distribution_fits.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
