#!/usr/bin/env python3
"""Run reproducible Monte Carlo validation trials for KATA-MPC.

This driver imports the plant model, guidance phases, MPC solver, noise models,
and landing criteria from KATA_Base_Framework_MPC.py. It does not duplicate the
controller, so every trial exercises the same implementation as the simulator.

Run from the repository root:
    python run_kata_monte_carlo.py --runs 10 --seed 20261206
    python run_kata_monte_carlo.py --runs 100 --seed 20261206 --plot

The existing entry-state distributions are retained:
    x0 = 4000 +/- 50 m, y0 = 25000 +/- 50 m
    vx0 = -140 +/- 2 m/s, vy0 = -90 +/- 2 m/s
Wind and sensor disturbances use the controller's existing stochastic models.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import KATA_Base_Framework_MPC as kata


CSV_FIELDS = [
    "trial", "trial_seed", "status", "landed", "success",
    "landing_x_m", "absolute_landing_offset_m",
    "touchdown_vx_m_s", "absolute_touchdown_vx_m_s",
    "touchdown_vy_m_s", "absolute_touchdown_vy_m_s",
    "fuel_remaining_kg", "fuel_consumed_kg", "flight_time_s",
    "final_altitude_m", "optimizer_nonconvergence_flags",
    "error_type", "error_message",
]


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided 95% Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return None
    p_hat = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    centre = (p_hat + z2 / (2.0 * trials)) / denominator
    half_width = (
        z * math.sqrt(p_hat * (1.0 - p_hat) / trials + z2 / (4.0 * trials * trials))
        / denominator
    )
    return [max(0.0, centre - half_width), min(1.0, centre + half_width)]


def trial_seed_for(base_seed: int, trial_index: int) -> int:
    """Create a deterministic independent seed for one zero-based trial."""
    sequence = np.random.SeedSequence(base_seed, spawn_key=(trial_index,))
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def result_to_row(trial: int, seed: int, result: kata.SimulationResult) -> dict[str, Any]:
    initial_fuel = kata.MAIN_FUEL_START + kata.RESERVE_FUEL_START
    fuel_remaining = float(result.fuel_remaining)
    return {
        "trial": trial,
        "trial_seed": seed,
        "status": "completed",
        "landed": int(bool(result.landed)),
        "success": int(bool(result.success)),
        "landing_x_m": float(result.landing_x),
        "absolute_landing_offset_m": abs(float(result.landing_x)),
        "touchdown_vx_m_s": float(result.landing_vx),
        "absolute_touchdown_vx_m_s": abs(float(result.landing_vx)),
        "touchdown_vy_m_s": float(result.landing_vy),
        "absolute_touchdown_vy_m_s": abs(float(result.landing_vy)),
        "fuel_remaining_kg": fuel_remaining,
        "fuel_consumed_kg": max(0.0, initial_fuel - fuel_remaining),
        "flight_time_s": float(result.flight_time),
        "final_altitude_m": float(result.final_altitude),
        "optimizer_nonconvergence_flags": int(result.optimizer_failures),
        "error_type": "",
        "error_message": "",
    }


def error_row(trial: int, seed: int, exc: Exception) -> dict[str, Any]:
    """Keep software errors separate from simulated landing failures."""
    row = {field: "" for field in CSV_FIELDS}
    row.update({
        "trial": trial,
        "trial_seed": seed,
        "status": "simulation_error",
        "error_type": type(exc).__name__,
        "error_message": str(exc).replace("\n", " ")[:500],
    })
    return row


def metric_summary(values: list[float]) -> dict[str, float | None]:
    values_array = np.asarray(values, dtype=float)
    values_array = values_array[np.isfinite(values_array)]
    if values_array.size == 0:
        return {
            "mean": None, "standard_deviation": None, "median": None,
            "p95": None, "maximum": None,
        }
    return {
        "mean": float(np.mean(values_array)),
        "standard_deviation": float(np.std(values_array, ddof=1)) if values_array.size > 1 else 0.0,
        "median": float(np.median(values_array)),
        "p95": float(np.percentile(values_array, 95)),
        "maximum": float(np.max(values_array)),
    }


def experiment_metadata(base_seed: int, requested_runs: int) -> dict[str, Any]:
    """Record the parameter ranges and disturbances used by this experiment."""
    return {
        "controller": "KATA_Base_Framework_MPC.py",
        "driver": "run_kata_monte_carlo.py",
        "base_random_seed": base_seed,
        "requested_trials": requested_runs,
        "initial_conditions": {
            "x_m": {"mean": 4000.0, "standard_deviation": 50.0},
            "altitude_m": {"mean": 25000.0, "standard_deviation": 50.0},
            "vx_m_s": {"mean": -140.0, "standard_deviation": 2.0},
            "vy_m_s": {"mean": -90.0, "standard_deviation": 2.0},
        },
        "disturbances": {
            "wind_stationary_std_m_s": kata.WIND_STD,
            "wind_correlation_time_s": kata.WIND_CORRELATION_TIME,
            "sensor_position_std_m": kata.SENSOR_POSITION_STD,
            "sensor_velocity_std_m_s": kata.SENSOR_VELOCITY_STD,
        },
        "simulation": {
            "time_step_s": kata.SIMULATION_DT,
            "maximum_flight_time_s": kata.MAX_FLIGHT_TIME,
            "prediction_horizon_s": kata.PREDICTION_STEPS * kata.PREDICTION_DT,
            "prediction_steps": kata.PREDICTION_STEPS,
            "control_blocks": kata.MPC_CONTROL_COUNT,
        },
        "success_criteria": {
            "absolute_landing_offset_m_less_than": kata.LANDING_X_TOL,
            "absolute_touchdown_vx_m_s_less_than": kata.LANDING_VX_TOL,
            "absolute_touchdown_vy_m_s_less_than": kata.LANDING_VY_TOL,
        },
        "scope_note": (
            "The entry-state distributions above are the narrow variations currently "
            "hard-coded in the controller; they do not represent a broad rocket entry envelope."
        ),
    }


def build_summary(
    rows: list[dict[str, Any]], base_seed: int, requested_runs: int, elapsed_s: float
) -> dict[str, Any]:
    completed = [row for row in rows if row["status"] == "completed"]
    errors = [row for row in rows if row["status"] == "simulation_error"]
    n = len(completed)
    successes = sum(int(row["success"]) for row in completed)
    landed = sum(int(row["landed"]) for row in completed)
    solver_flags = [int(row["optimizer_nonconvergence_flags"]) for row in completed]
    trials_with_flags = sum(value > 0 for value in solver_flags)

    def values(field: str) -> list[float]:
        return [float(row[field]) for row in completed]

    ci = wilson_interval(successes, n)
    return {
        "experiment": experiment_metadata(base_seed, requested_runs),
        "execution": {
            "completed_trials": n,
            "simulation_errors": len(errors),
            "elapsed_wall_time_s": elapsed_s,
            "mean_wall_time_per_completed_trial_s": elapsed_s / n if n else None,
        },
        "mission_success": {
            "successful_trials": successes,
            "completed_trials_denominator": n,
            "probability_percent": 100.0 * successes / n if n else None,
            "wilson_95_percent_confidence_interval_percent": (
                [100.0 * ci[0], 100.0 * ci[1]] if ci is not None else None
            ),
            "landed_trials": landed,
            "landed_but_outside_success_criteria": landed - successes,
            "trials_not_landed": n - landed,
        },
        "performance_metrics": {
            "absolute_landing_offset_m": metric_summary(values("absolute_landing_offset_m")),
            "absolute_touchdown_vx_m_s": metric_summary(values("absolute_touchdown_vx_m_s")),
            "absolute_touchdown_vy_m_s": metric_summary(values("absolute_touchdown_vy_m_s")),
            "fuel_consumed_kg": metric_summary(values("fuel_consumed_kg")),
            "fuel_remaining_kg": metric_summary(values("fuel_remaining_kg")),
            "flight_time_s": metric_summary(values("flight_time_s")),
        },
        "optimizer_diagnostics": {
            "total_nonconvergence_flags": int(sum(solver_flags)),
            "mean_flags_per_completed_trial": float(np.mean(solver_flags)) if solver_flags else None,
            "trials_with_one_or_more_flags": int(trials_with_flags),
            "percent_trials_with_one_or_more_flags": 100.0 * trials_with_flags / n if n else None,
        },
        "simulation_errors": [
            {
                "trial": int(row["trial"]),
                "seed": int(row["trial_seed"]),
                "error_type": row["error_type"],
                "error_message": row["error_message"],
            }
            for row in errors
        ],
        "interpretation_warning": (
            "Report success probability with its confidence interval and solver diagnostics. "
            "Simulation errors are excluded from the completed-trial denominator and listed "
            "separately. These are simulation results, not flight validation."
        ),
    }


def save_histograms(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Save distributions for completed trials; plotting is optional."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Matplotlib is required for --plot. Install it with: "
            "python -m pip install matplotlib"
        ) from exc

    completed = [row for row in rows if row["status"] == "completed"]
    if not completed:
        print("No completed trials; histograms were not generated.")
        return

    offsets = [float(row["absolute_landing_offset_m"]) for row in completed]
    vxs = [float(row["absolute_touchdown_vx_m_s"]) for row in completed]
    vys = [float(row["absolute_touchdown_vy_m_s"]) for row in completed]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].hist(offsets, bins=25)
    axes[0].axvline(kata.LANDING_X_TOL, linestyle="--", label=f"{kata.LANDING_X_TOL:g} m limit")
    axes[0].set(title="Absolute landing offset", xlabel="m", ylabel="Trials")
    axes[0].legend()

    axes[1].hist(vxs, bins=25)
    axes[1].axvline(kata.LANDING_VX_TOL, linestyle="--", label=f"{kata.LANDING_VX_TOL:g} m/s limit")
    axes[1].set(title="Absolute horizontal touchdown velocity", xlabel="m/s", ylabel="Trials")
    axes[1].legend()

    axes[2].hist(vys, bins=25)
    axes[2].axvline(kata.LANDING_VY_TOL, linestyle="--", label=f"{kata.LANDING_VY_TOL:g} m/s limit")
    axes[2].set(title="Absolute vertical touchdown velocity", xlabel="m/s", ylabel="Trials")
    axes[2].legend()

    fig.suptitle("KATA-MPC Monte Carlo results")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Saved histograms: {output_path.resolve()}")


def run_experiment(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    summary_path = Path(args.summary)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    interrupted = False

    print("KATA-MPC Monte Carlo validation")
    print(f"Trials requested: {args.runs}; base seed: {args.seed}")
    print("Entry state: x=4000±50 m, y=25000±50 m, vx=-140±2 m/s, vy=-90±2 m/s")
    print(
        f"Disturbances: wind std={kata.WIND_STD:g} m/s, "
        f"position noise={kata.SENSOR_POSITION_STD:g} m, "
        f"velocity noise={kata.SENSOR_VELOCITY_STD:g} m/s"
    )
    print(
        f"Success limits: |x|<{kata.LANDING_X_TOL:g} m, "
        f"|vx|<{kata.LANDING_VX_TOL:g} m/s, |vy|<{kata.LANDING_VY_TOL:g} m/s"
    )
    print("Using run_single_simulation() from the existing controller module.\n")

    # Flush after every completed trial so partial experiments remain usable.
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        handle.flush()
        try:
            for index in range(args.runs):
                trial = index + 1
                seed = trial_seed_for(args.seed, index)
                rng = np.random.default_rng(seed)
                trial_start = time.perf_counter()
                try:
                    result = kata.run_single_simulation(rng, keep_trajectory=False)
                    row = result_to_row(trial, seed, result)
                    outcome = (
                        "SUCCESS" if result.success else
                        "LANDED - OUTSIDE LIMITS" if result.landed else "NO TOUCHDOWN"
                    )
                    print(
                        f"Trial {trial:>4}/{args.runs}: {outcome:<26} "
                        f"offset={abs(result.landing_x):8.3f} m  "
                        f"|Vx|={abs(result.landing_vx):7.3f} m/s  "
                        f"|Vy|={abs(result.landing_vy):7.3f} m/s  "
                        f"solver flags={result.optimizer_failures:3d}  "
                        f"({time.perf_counter() - trial_start:.1f} s)"
                    )
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    row = error_row(trial, seed, exc)
                    print(
                        f"Trial {trial:>4}/{args.runs}: SIMULATION ERROR "
                        f"({type(exc).__name__}: {exc})",
                        file=sys.stderr,
                    )

                rows.append(row)
                writer.writerow(row)
                handle.flush()
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted; completed trial rows have been retained.", file=sys.stderr)

    elapsed = time.perf_counter() - start
    summary = build_summary(rows, args.seed, args.runs, elapsed)
    summary["execution"]["interrupted"] = interrupted
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print("\n" + "=" * 66)
    print("KATA-MPC MONTE CARLO SUMMARY")
    print("=" * 66)
    success = summary["mission_success"]
    if success["probability_percent"] is None:
        print("Mission success probability: unavailable (no completed trials)")
    else:
        low, high = success["wilson_95_percent_confidence_interval_percent"]
        print(
            f"Mission success probability: {success['probability_percent']:.2f}% "
            f"(95% Wilson CI: {low:.2f}%–{high:.2f}%; "
            f"n={success['completed_trials_denominator']})"
        )
    print(f"Completed trials: {summary['execution']['completed_trials']}")
    print(f"Simulation errors: {summary['execution']['simulation_errors']}")
    print(
        "Trials with optimiser non-convergence flags: "
        f"{summary['optimizer_diagnostics']['trials_with_one_or_more_flags']}"
    )
    print(f"Total optimiser non-convergence flags: {summary['optimizer_diagnostics']['total_nonconvergence_flags']}")
    print(f"CSV: {csv_path.resolve()}")
    print(f"Summary JSON: {summary_path.resolve()}")
    print("=" * 66)

    if args.plot:
        save_histograms(rows, Path(args.figure))

    completed_count = summary["execution"]["completed_trials"]
    return 130 if interrupted else (1 if completed_count == 0 or summary["execution"]["simulation_errors"] > 0 else 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Monte Carlo trials using KATA_Base_Framework_MPC.py."
    )
    parser.add_argument("--runs", type=int, default=100, help="Number of trials (default: 100).")
    parser.add_argument("--seed", type=int, default=20261206, help="Base random seed.")
    parser.add_argument("--csv", default="results/kata_mpc_monte_carlo.csv", help="Per-trial CSV path.")
    parser.add_argument("--summary", default="results/kata_mpc_monte_carlo_summary.json", help="Summary JSON path.")
    parser.add_argument("--plot", action="store_true", help="Save histograms as a PNG.")
    parser.add_argument("--figure", default="results/kata_mpc_monte_carlo.png", help="Histogram PNG path.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run_experiment(parse_args()))
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
