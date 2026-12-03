# eol-disassembly-uncertainty

Code and data for the manuscript **"End-of-Life Uncertainty and Inspection Accuracy in Human–Robot Disassembly Cells: A Stochastic Systems Model with Variance-Based Sensitivity Analysis"** (C. Urrea, University of Santiago of Chile).

Archived release (Figshare, version 2): https://doi.org/10.6084/m9.figshare.34028541.v2

A later model, with new code and data, is at https://github.com/ClaudioUrrea/ev-pack-fastener-retry (https://doi.org/10.6084/m9.figshare.34028541.v3).

## Contents

| Folder | Content |
|---|---|
| `python_twin/` | Reference implementation of the stochastic discrete-event cell model (`simulate_cell.py`); closed-form expectations and design frontier, Eqs. (1)–(5) of the manuscript, with their comparison against the simulation (`analytic_model.py` → `analytic_check.json`); the five verification checks (`verify_model.py`); Saltelli/Jansen Sobol analysis with bootstrap confidence intervals (`run_sobol.py`); the full pipeline (`run_all.py` → `results.json`); the inspection × retry-budget check (`interaction_check.py` → `interaction_check.json`); figure scripts (`make_figures.py`, `palatino_style.py`). |
| `matlab/` | Independent MATLAB R2026b implementation: `simulateCell.m`, `verifyModel.m`, `runMonteCarlo.m`, `runSobol.m` (sobolset, Matoušek affine–Owen scrambling, `parfor`, common random numbers), `designFrontier.m`, `validateLiterature.m`, `params_baseline.m`, and `runCrossCheck.m`, which runs all of them and writes `matlab_crosscheck.json` (included, with its log). |
| `robodk/` | RoboDK 5.9.2 scripts: `build_cell_station.py` (builds `cell_station_disassembly.rdk`), `extract_motion_times.py` (UR10e segment timing at real-time simulation speed), `fit_motion_distributions.py` (method-of-moments Gamma fits → `motion_distribution_fits.json`), `make_motion_timing_figure.py`, `annotate_robodk_figure.py`; raw measurements in `data/` (3 runs × 5 joints × 20 repetitions × 4 segments = 1200 samples); source screenshot in `screenshots/`. |
| `figures/` | The five figures of the manuscript (600 dpi). |

## Reproducing the results

Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `pillow` (`pip install -r requirements.txt`).

```
cd python_twin
python verify_model.py        # five verification checks (seconds)
python run_all.py             # results.json (~10 min): baseline, theta sweep, Sobol N=4096/8192, frontier, validation, noise floor
python interaction_check.py   # interaction_check.json
python analytic_model.py      # analytic_check.json (~1 min): closed forms vs simulation, exact frontier, noise-free Sobol
python make_figures.py        # Figure_Propagation, Figure_Sobol_Combined, Figure_Frontier

cd ../robodk
python fit_motion_distributions.py
python make_motion_timing_figure.py
python annotate_robodk_figure.py
```

RoboDK measurement (Windows, RoboDK 5.9.2): `python build_cell_station.py`, then
`python extract_motion_times.py cell_station_disassembly.rdk data/robodk_motion_times_runN.json` for each run.
The script sets the RoboDK simulation speed to 1 (real time) before timing; RoboDK's default speed of 5 would make wall-clock times five times shorter than real motion.

MATLAB cross-check (R2026b, Statistics and Machine Learning and Parallel Computing toolboxes): run `runCrossCheck` from the `matlab/` folder.

## Key results

* Robot motion timing (RoboDK, real-time speed, 300 samples per segment): Approach 0.511 s, Grasp 0.366 s, Extract 0.233 s, Retract 0.358 s; 1.468 s per joint.
* Baseline (θ = 0.20, σ = 0.85, r_max = 2, 20,000 products): mean cycle time 15.49 s (47 % operator time), 95th percentile 11.78 s, non-destructive yield 99.87 %, human-intervention rate 3.96 %. Closed form: 14.96 s, 99.89 %, 3.69 %.
* θ sweep: the 95th-percentile cycle time stays at 10.3–13.2 s while intervention is below 5 % and jumps to 93 s at θ = 0.30.
* Sobol (N = 8192, 3000 products per evaluation): retry-budget total effect 0.681 / 0.697 / 0.743 (mean cycle time / intervention rate / yield); noise floor 0.001 / 0.001 / 0.034.
* Design frontier at θ = 0.50 (closed form, Eq. (5)): σ* = 0.916 (5 % target), 0.816 (10 %), 0.712 (15 %).

## License

Code: MIT License (see `LICENSE`). Data, results and figures: CC BY 4.0.

## Citation

See `CITATION.cff`.
