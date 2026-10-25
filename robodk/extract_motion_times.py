"""
extract_motion_times.py -- Measures the per-joint motion times (Approach, Grasp,
Extract, Retract) of a UR10e in the reference disassembly cell with the RoboDK
Python API.

Requirements: RoboDK v5.9.2 (build 5.9.2.25240, 2025-08-05) and the station
cell_station_disassembly.rdk produced by build_cell_station.py. If the station is
not open, pass its path as the first argument and the script loads it.

Timing method. Each MoveJ is executed in simulation mode and timed with the
wall clock (time.perf_counter). RoboDK's default simulation speed is 5, i.e. one
second of simulation corresponds to five seconds of real motion, so the script
sets the simulation speed to 1 (real time) before measuring and records the value
in the output file. Times measured this way inherit the update period of the
RoboDK simulation loop (about 1/60 s), which appears as discrete modes in the
histograms.

Usage (Windows, RoboDK installed):
    python extract_motion_times.py [station.rdk] [output.json]
Default output: robodk_motion_times.json in the current folder. Copy each run to
data/robodk_motion_times_runN.json before fitting.

Author: Claudio Urrea (USACH).
"""
import json
import os
import sys
import time

import numpy as np
from robolink import Robolink
try:
    from robolink import RUNMODE_SIMULATE
except ImportError:  # constant value in the RoboDK API
    RUNMODE_SIMULATE = 1

ROBOT_NAME = "UR10e"
SAFE_HOME_NAME = "Safe_Home"
SEGMENTS = ("Approach", "Grasp", "Extract", "Retract")
N_JOINTS = 5
N_REPEATS = 20          # repetitions of the full sequence per run
SPEED_MM_S = 250        # linear speed setting (MoveJ itself uses the robot's joint speed)
SIMULATION_SPEED = 1.0  # real time; RoboDK's default is 5

RDK = Robolink()


def timed_move(robot, target_item, label):
    print(f"  -> {label}", flush=True)
    t0 = time.perf_counter()
    robot.MoveJ(target_item)
    return time.perf_counter() - t0


def main():
    station = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = sys.argv[2] if len(sys.argv) > 2 else "robodk_motion_times.json"

    RDK.setRunMode(RUNMODE_SIMULATE)
    RDK.setSimulationSpeed(SIMULATION_SPEED)
    sim_speed = float(RDK.SimulationSpeed())
    if abs(sim_speed - SIMULATION_SPEED) > 1e-6:
        raise RuntimeError(f"Simulation speed is {sim_speed}, expected {SIMULATION_SPEED}.")
    print(f"  [info] RoboDK simulation speed set to {sim_speed:g} (real time).")

    # The stylized meshes of the station are not collision-certified geometry,
    # and only motion timing is measured here, so collision checking is disabled.
    try:
        RDK.setCollisionActive(False)
    except Exception as e:  # older API versions
        print(f"  [warn] could not disable collision checking: {e}")

    robot = RDK.Item(ROBOT_NAME)
    if not robot.Valid() and station:
        RDK.AddFile(os.path.abspath(station))
        robot = RDK.Item(ROBOT_NAME)
    if not robot.Valid():
        raise RuntimeError(f"Robot '{ROBOT_NAME}' not found. Open cell_station_disassembly.rdk first.")
    robot.setSpeed(SPEED_MM_S)

    safe_home = RDK.Item(SAFE_HOME_NAME)
    if not safe_home.Valid():
        raise RuntimeError(f"Target '{SAFE_HOME_NAME}' not found. Re-run build_cell_station.py.")

    timed_move(robot, safe_home, f"{SAFE_HOME_NAME} (initial)")

    names_all = [f"{s}_Joint{j}" for j in range(1, N_JOINTS + 1) for s in SEGMENTS]
    segment_times = {name: [] for name in names_all}
    for rep in range(N_REPEATS):
        for j in range(1, N_JOINTS + 1):
            # Route through Safe_Home before every joint so that consecutive
            # joints never swing directly through each other's airspace.
            timed_move(robot, safe_home, f"{SAFE_HOME_NAME} (before joint {j}, rep {rep + 1})")
            for seg in SEGMENTS:
                name = f"{seg}_Joint{j}"
                target = RDK.Item(name)
                if not target.Valid():
                    raise RuntimeError(f"Target '{name}' not found in the station.")
                segment_times[name].append(timed_move(robot, target, f"{name} (rep {rep + 1}/{N_REPEATS})"))
        timed_move(robot, safe_home, f"{SAFE_HOME_NAME} (end of rep {rep + 1})")

    per_joint_totals = [
        [sum(segment_times[f"{s}_Joint{j}"][r] for s in SEGMENTS) for r in range(N_REPEATS)]
        for j in range(1, N_JOINTS + 1)]

    summary = {
        "per_joint_mean_s": [float(np.mean(t)) for t in per_joint_totals],
        "per_joint_std_s": [float(np.std(t)) for t in per_joint_totals],
        "raw_segment_times": segment_times,
        "simulation_speed": sim_speed,
        "linear_speed_setting_mm_s": SPEED_MM_S,
        "n_repeats": N_REPEATS,
        "robodk_version": "5.9.2 (build 5.9.2.25240, 2025-08-05)",
        "license": "Educational, University of Santiago of Chile",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
    # The robolink socket thread is not a daemon thread; force a clean exit.
    os._exit(0)
