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
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import cvxpy

# Select a non-interactive backend before the controller imports pyplot.
import matplotlib
matplotlib.use("Agg")

import KATA_Base_Framework_MPC as kata


CSV_FIELDS = [
    "trial", "trial_seed", "status",
    "initial_x_m", "initial_altitude_m", "initial_vx_m_s", "initial_vy_m_s",
    "landed", "success",
    "landing_x_m", "absolute_landing_offset_m",
    "touchdown_vx_m_s", "absolute_touchdown_vx_m_s",
    "touchdown_vy_m_s", "absolute_touchdown_vy_m_s",
    "touchdown_attitude_error_deg",
    "fuel_remaining_kg", "fuel_consumed_kg", "flight_time_s",
    "wind_estimation_rmse_m_s", "wind_estimation_max_abs_error_m_s",
    "final_altitude_m", "optimizer_nonconvergence_flags",
    "optimizer_solve_count", "optimizer_successful_solves",
    "optimizer_total_nfev", "optimizer_total_nit", "optimizer_total_solver_time_s",
    "optimizer_status_counts",
    "optimizer_finite_candidates", "optimizer_fallback_count",
    "optimizer_invalid_candidates",
    "optimizer_replan_requests", "optimizer_usable_plans",
    "optimizer_failed_replans", "optimizer_strict_terminal_plans",
    "optimizer_relaxed_terminal_plans",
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
        "initial_x_m": float(result.initial_x),
        "initial_altitude_m": float(result.initial_y),
        "initial_vx_m_s": float(result.initial_vx),
        "initial_vy_m_s": float(result.initial_vy),
        "landed": int(bool(result.landed)),
        "success": int(bool(result.success)),
        "landing_x_m": float(result.landing_x),
        "absolute_landing_offset_m": abs(float(result.landing_x)),
        "touchdown_vx_m_s": float(result.landing_vx),
        "absolute_touchdown_vx_m_s": abs(float(result.landing_vx)),
        "touchdown_vy_m_s": float(result.landing_vy),
        "absolute_touchdown_vy_m_s": abs(float(result.landing_vy)),
        "touchdown_attitude_error_deg": abs(
            float(result.landing_theta) - math.pi / 2.0
        ) * 180.0 / math.pi,
        "fuel_remaining_kg": fuel_remaining,
        "fuel_consumed_kg": max(0.0, initial_fuel - fuel_remaining),
        "flight_time_s": float(result.flight_time),
        "wind_estimation_rmse_m_s": float(result.wind_estimation_rmse),
        "wind_estimation_max_abs_error_m_s": float(result.wind_estimation_max_abs_error),
        "final_altitude_m": float(result.final_altitude),
        "optimizer_nonconvergence_flags": int(result.optimizer_failures),
        "optimizer_solve_count": int(result.optimizer_solve_count),
        "optimizer_successful_solves": int(result.optimizer_successful_solves),
        "optimizer_total_nfev": int(result.optimizer_total_nfev),
        "optimizer_total_nit": int(result.optimizer_total_nit),
        "optimizer_total_solver_time_s": float(result.optimizer_total_solver_time_s),
        "optimizer_status_counts": json.dumps(result.optimizer_status_counts, sort_keys=True),
        "optimizer_finite_candidates": int(result.optimizer_finite_candidates),
        "optimizer_fallback_count": int(result.optimizer_fallback_count),
        "optimizer_invalid_candidates": int(result.optimizer_invalid_candidates),
        "optimizer_replan_requests": int(result.optimizer_replan_requests),
        "optimizer_usable_plans": int(result.optimizer_usable_plans),
        "optimizer_failed_replans": int(result.optimizer_failed_replans),
        "optimizer_strict_terminal_plans": int(result.optimizer_strict_terminal_plans),
        "optimizer_relaxed_terminal_plans": int(result.optimizer_relaxed_terminal_plans),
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


def source_revision() -> str | None:
    """Return the checked-out Git commit when the runner is inside a repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def experiment_metadata(base_seed: int, requested_runs: int) -> dict[str, Any]:
    """Record the parameter ranges and disturbances used by this experiment."""
    return {
        "controller": "KATA_Base_Framework_MPC.py",
        "source_revision": source_revision(),
        "runtime_environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
            "cvxpy_version": cvxpy.__version__,
        },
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
            "wind_observation_model": "noisy scalar wind sensor plus first-order low-pass estimate",
            "wind_sensor_measurement_std_m_s": kata.WIND_SENSOR_STD,
            "wind_estimator_time_constant_s": kata.WIND_ESTIMATOR_TIME_CONSTANT,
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
        "guidance_configuration": {
            "terminal_control_handover": "none; SOCP planner remains active to ground contact",
            "target_touchdown_speed_m_s": kata.TARGET_TOUCHDOWN_SPEED,
            "maximum_reference_descent_speed_m_s": kata.MAX_REFERENCE_DESCENT_SPEED,
            "braking_safety_fraction_backup_only": kata.BRAKING_SAFETY_FRACTION,
            "backup_terminal_vertical_gain": kata.TERMINAL_VERTICAL_GAIN,
            "backup_lateral_position_coefficient": kata.TERMINAL_HORIZONTAL_POSITION_COEFFICIENT,
            "backup_lateral_velocity_coefficient": kata.TERMINAL_HORIZONTAL_VELOCITY_COEFFICIENT,
            "backup_lateral_authority_fraction": 0.20,
            "reserve_is_soft_target": True,
            "touchdown_attitude_error_limit_deg": kata.LANDING_ATTITUDE_TOL_DEG,
        },
        "optimizer_configuration": {
            "method": "G-FOLD-inspired sequential convex programming (SOCP)",
            "convex_model": "CVXPY with CLARABEL when available; SCS fallback",
            "minimum_horizon_intervals": 16,
            "horizon_mesh": "adaptive; number of intervals increases to keep each first control interval no longer than the selected replanning interval",
            "successive_convexification_iterations": 2,
            "replanning_interval_schedule_s": {"above_5000m": 3.0, "1000m_to_5000m": 1.5, "below_1000m": 1.0},
            "maximum_path_speed_m_s": 250.0,
            "initial_time_of_flight_search_multipliers": [1.35, 1.65, 1.95],
            "thrust_margin_fraction": 0.98,
            "glideslope_half_angle_deg": 10.0,
            "terminal_guidance": "SOCP planner through touchdown; actuator-aware state-feedback only on solver fallback",
            "wind_estimation": "noisy sensor measurement, first-order filtered; true plant wind is not passed to guidance",
            "mass_model": "variable mass with local affine T/m linearization and altitude-frozen Isp per interval",
            "aerodynamic_model": "drag/lift frozen on sequential-convexification reference trajectory",
            "terminal_feasibility": "strict landing bounds first, then minimum-terminal-error relaxation with vehicle/path constraints retained",
            "function_evaluations": "not exposed by the selected conic solver API; solver iterations and wall time are recorded instead",
            "note": "This adaptation is not the original JPL G-FOLD and has no lossless-convexification/global-optimality guarantee for the nonlinear drag, variable-Isp, and actuator-coupled model.",
        },
        "success_criteria": {
            "absolute_landing_offset_m_less_than": kata.LANDING_X_TOL,
            "absolute_touchdown_vx_m_s_less_than": kata.LANDING_VX_TOL,
            "absolute_touchdown_vy_m_s_less_than": kata.LANDING_VY_TOL,
            "touchdown_attitude_error_deg_less_than_or_equal_to": kata.LANDING_ATTITUDE_TOL_DEG,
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
    attempted = len(rows)
    not_attempted = max(0, requested_runs - attempted)
    successes = sum(int(row["success"]) for row in completed)
    landed = sum(int(row["landed"]) for row in completed)
    # Operational success counts simulation exceptions as unsuccessful attempts,
    # while the conditional metric below describes only completed simulations.
    operational_ci = wilson_interval(successes, attempted)
    # Failed replans are flight-level events. Conic subproblem status and
    # candidate validity are counted separately because one replan can solve
    # several time-of-flight candidates plus SCP refinements.
    solver_flags = [int(row["optimizer_failed_replans"]) for row in completed]
    trials_with_flags = sum(value > 0 for value in solver_flags)
    total_solver_calls = sum(int(row["optimizer_solve_count"]) for row in completed)
    total_successful_solver_calls = sum(
        int(row["optimizer_successful_solves"]) for row in completed
    )
    total_replan_requests = sum(int(row["optimizer_replan_requests"]) for row in completed)
    total_usable_plans = sum(int(row["optimizer_usable_plans"]) for row in completed)
    total_failed_replans = sum(int(row["optimizer_failed_replans"]) for row in completed)
    total_strict_terminal_plans = sum(
        int(row["optimizer_strict_terminal_plans"]) for row in completed
    )
    total_relaxed_terminal_plans = sum(
        int(row["optimizer_relaxed_terminal_plans"]) for row in completed
    )
    total_nit = sum(int(row["optimizer_total_nit"]) for row in completed)
    total_solver_time_s = sum(
        float(row["optimizer_total_solver_time_s"]) for row in completed
    )
    total_finite_candidates = sum(int(row["optimizer_finite_candidates"]) for row in completed)
    total_fallbacks = sum(int(row["optimizer_fallback_count"]) for row in completed)
    total_invalid_candidates = sum(
        int(row["optimizer_invalid_candidates"]) for row in completed
    )
    total_nonoptimal_subproblems = max(
        0, total_solver_calls - total_successful_solver_calls
    )
    total_solver_subproblems_accounted = (
        total_finite_candidates + total_invalid_candidates
    )
    solver_status_counts: dict[str, int] = {}
    for row in completed:
        try:
            run_counts = json.loads(row.get("optimizer_status_counts") or "{}")
        except (TypeError, json.JSONDecodeError):
            run_counts = {}
        for message, count in run_counts.items():
            solver_status_counts[str(message)] = (
                solver_status_counts.get(str(message), 0) + int(count)
            )

    def values(field: str) -> list[float]:
        return [float(row[field]) for row in completed]

    ci = wilson_interval(successes, n)
    return {
        "experiment": experiment_metadata(base_seed, requested_runs),
        "execution": {
            "requested_trials": requested_runs,
            "attempted_trials": attempted,
            "completed_trials": n,
            "simulation_errors": len(errors),
            "not_attempted_trials": not_attempted,
            "elapsed_wall_time_s": elapsed_s,
            "mean_wall_time_per_completed_trial_s": elapsed_s / n if n else None,
        },
        "mission_success": {
            "successful_trials": successes,
            "attempted_trials_denominator": attempted,
            "probability_percent": 100.0 * successes / attempted if attempted else None,
            "wilson_95_percent_confidence_interval_percent": (
                [100.0 * operational_ci[0], 100.0 * operational_ci[1]]
                if operational_ci is not None else None
            ),
            "conditional_on_completed_probability_percent": (
                100.0 * successes / n if n else None
            ),
            "conditional_on_completed_denominator": n,
            "conditional_on_completed_wilson_95_percent_confidence_interval_percent": (
                [100.0 * ci[0], 100.0 * ci[1]] if ci is not None else None
            ),
            "landed_trials": landed,
            "landed_but_outside_success_criteria": landed - successes,
            "trials_not_landed": n - landed,
            "simulation_errors_counted_as_operational_failures": len(errors),
            "not_attempted_trials_excluded_from_both_rates": not_attempted,
        },
        "performance_metrics": {
            "absolute_landing_offset_m": metric_summary(values("absolute_landing_offset_m")),
            "absolute_touchdown_vx_m_s": metric_summary(values("absolute_touchdown_vx_m_s")),
            "absolute_touchdown_vy_m_s": metric_summary(values("absolute_touchdown_vy_m_s")),
            "touchdown_attitude_error_deg": metric_summary(values("touchdown_attitude_error_deg")),
            "wind_estimation_rmse_m_s": metric_summary(values("wind_estimation_rmse_m_s")),
            "wind_estimation_max_abs_error_m_s": metric_summary(values("wind_estimation_max_abs_error_m_s")),
            "fuel_consumed_kg": metric_summary(values("fuel_consumed_kg")),
            "fuel_remaining_kg": metric_summary(values("fuel_remaining_kg")),
            "flight_time_s": metric_summary(values("flight_time_s")),
        },
        "optimizer_diagnostics": {
            "replan_requests": int(total_replan_requests),
            "usable_replans": int(total_usable_plans),
            "failed_replans": int(total_failed_replans),
            "replan_success_rate_percent": (
                100.0 * total_usable_plans / total_replan_requests
                if total_replan_requests else None
            ),
            "strict_terminal_plans": int(total_strict_terminal_plans),
            "relaxed_terminal_plans": int(total_relaxed_terminal_plans),
            "total_solver_calls": int(total_solver_calls),
            "successful_solver_calls": int(total_successful_solver_calls),
            "solver_calls_with_success_false": int(total_nonoptimal_subproblems),
            "exact_optimal_status_rate_percent": (
                100.0 * total_successful_solver_calls / total_solver_calls
                if total_solver_calls else None
            ),
            "total_nonconvergence_flags": int(total_failed_replans),
            "mean_flags_per_completed_trial": float(np.mean(solver_flags)) if solver_flags else None,
            "trials_with_one_or_more_flags": int(trials_with_flags),
            "percent_trials_with_one_or_more_flags": 100.0 * trials_with_flags / n if n else None,
            "total_function_evaluations": None,
            "function_evaluation_count_available": False,
            "total_optimizer_iterations": int(total_nit),
            "total_solver_time_s": float(total_solver_time_s),
            "mean_solver_time_per_subproblem_s": (
                total_solver_time_s / total_solver_calls if total_solver_calls else None
            ),
            "mean_solver_time_per_replan_s": (
                total_solver_time_s / total_replan_requests if total_replan_requests else None
            ),
            "finite_candidate_calls": int(total_finite_candidates),
            "fallback_calls": int(total_fallbacks),
            "invalid_candidate_calls": int(total_invalid_candidates),
            "solver_subproblems_accounted": int(total_solver_subproblems_accounted),
            "solver_subproblem_accounting_gap": int(
                total_solver_calls - total_solver_subproblems_accounted
            ),
            "finite_candidate_rate_percent": (
                100.0 * total_finite_candidates / total_solver_calls
                if total_solver_calls else None
            ),
            "invalid_candidate_rate_percent": (
                100.0 * total_invalid_candidates / total_solver_calls
                if total_solver_calls else None
            ),
            "fallback_rate_percent": (
                100.0 * total_fallbacks / total_replan_requests
                if total_replan_requests else None
            ),
            "termination_message_counts": dict(sorted(solver_status_counts.items())),
            "note": (
                "A replan request may evaluate multiple conic subproblems. Replan failure, "
                "solver status, physical candidate acceptance, and terminal relaxation are "
                "reported separately. Fallback calls are a subset of failed replans. A relaxed "
                "terminal plan is usable for continuation but does not mean its predicted landing "
                "meets the mission acceptance bounds."
            ),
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
            "The primary operational success rate uses all attempted trials; simulation errors "
            "count as unsuccessful operational outcomes. A separate conditional success rate is "
            "reported for completed simulations only. Trials not attempted after interruption are "
            "excluded from both denominators. These are simulation results, not flight validation."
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


def save_average_trajectory_plot(
    trajectories: list[np.ndarray],
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Save the ensemble-mean trajectory and averaged flight/performance metrics.

    Each trajectory is resampled onto a common 0-to-100% flight-progress grid.
    This handles different trial durations without pretending the arithmetic
    mean path is itself a dynamically simulated vehicle trajectory.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Matplotlib is required for the average trajectory plot. "
            "Install it with: python -m pip install matplotlib"
        ) from exc

    valid_paths = [
        np.asarray(path, dtype=float)
        for path in trajectories
        if isinstance(path, np.ndarray)
        and path.ndim == 2
        and path.shape[0] >= 2
        and path.shape[1] >= 6
        and np.all(np.isfinite(path[:, :6]))
    ]
    if not valid_paths:
        raise ValueError("No valid stored trajectories are available to average.")

    progress = np.linspace(0.0, 1.0, 301)
    resampled_paths = []
    for path in valid_paths:
        # The simulator records the exact initial state and the interpolated
        # ground-contact state. The final integration interval can be shorter,
        # so normalized progress is used for ensemble alignment.
        individual_progress = np.linspace(0.0, 1.0, path.shape[0])
        resampled = np.column_stack([
            np.interp(progress, individual_progress, path[:, column])
            for column in range(6)
        ])
        resampled_paths.append(resampled)

    ensemble = np.stack(resampled_paths, axis=0)
    mean_state = np.mean(ensemble, axis=0)
    std_state = np.std(ensemble, axis=0, ddof=1 if len(valid_paths) > 1 else 0)

    mean_altitude = mean_state[:, kata.STATE_Y]
    mean_x = mean_state[:, kata.STATE_X]
    mean_vx = mean_state[:, kata.STATE_VX]
    mean_vy = mean_state[:, kata.STATE_VY]
    mean_fuel = np.maximum(0.0, mean_state[:, kata.STATE_M] - kata.DRY_MASS)
    mean_theta_deg = np.degrees(mean_state[:, kata.STATE_THETA])
    mean_flight_time = float(np.mean([
        float(row["flight_time_s"])
        for row in rows if row.get("status") == "completed"
    ])) if any(row.get("status") == "completed" for row in rows) else float("nan")
    mean_elapsed = progress * mean_flight_time

    success_data = summary["mission_success"]
    optimizer_data = summary["optimizer_diagnostics"]
    performance = summary["performance_metrics"]
    interval = success_data["wilson_95_percent_confidence_interval_percent"]
    interval_text = (
        f"{interval[0]:.2f}%–{interval[1]:.2f}%"
        if interval is not None else "not available"
    )

    def metric_line(label: str, key: str, unit: str) -> str:
        value = performance[key]["mean"]
        return f"{label}: {'n/a' if value is None else f'{value:.3f}'} {unit}".rstrip()

    fig, axes = plt.subplots(3, 2, figsize=(15, 15))
    fig.suptitle(
        f"KATA-MPC ensemble-average trajectory and flight statistics "
        f"(N={len(valid_paths)} trajectories)",
        fontsize=15,
        fontweight="bold",
    )

    # Panel 1: Mean downrange/altitude trajectory with one-standard-deviation
    # envelope across trials at each normalized flight-progress point.
    ax = axes[0, 0]
    ax.fill_betweenx(
        mean_altitude,
        mean_x - std_state[:, kata.STATE_X],
        mean_x + std_state[:, kata.STATE_X],
        alpha=0.20,
        label="Downrange position ±1 SD",
    )
    ax.plot(mean_x, mean_altitude, linewidth=2.2, label="Ensemble mean path")
    ax.scatter([0.0], [0.0], marker="x", s=90, linewidths=2, label="Landing pad")
    landing_offsets = [
        float(row["landing_x_m"])
        for row in rows if row.get("status") == "completed"
    ]
    if landing_offsets:
        ax.scatter(
            landing_offsets,
            np.zeros(len(landing_offsets)),
            marker="o",
            s=18,
            alpha=0.45,
            label="Individual touchdown points",
        )
    ax.set(title="Mean rocket trajectory", xlabel="Downrange position x (m)", ylabel="Altitude y (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Horizontal velocity profile.
    ax = axes[0, 1]
    ax.fill_betweenx(
        mean_altitude,
        mean_vx - std_state[:, kata.STATE_VX],
        mean_vx + std_state[:, kata.STATE_VX],
        alpha=0.20,
        label="Horizontal velocity ±1 SD",
    )
    ax.plot(mean_vx, mean_altitude, linewidth=2.0, label="Mean vx")
    ax.axvline(0.0, linewidth=0.8, linestyle="--")
    ax.set(title="Mean horizontal velocity profile", xlabel="Horizontal velocity vx (m/s)", ylabel="Mean altitude (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Vertical velocity profile.
    ax = axes[1, 0]
    ax.fill_betweenx(
        mean_altitude,
        mean_vy - std_state[:, kata.STATE_VY],
        mean_vy + std_state[:, kata.STATE_VY],
        alpha=0.20,
        label="Vertical velocity ±1 SD",
    )
    ax.plot(mean_vy, mean_altitude, linewidth=2.0, label="Mean vy")
    ax.axvline(0.0, linewidth=0.8, linestyle="--")
    ax.set(title="Mean vertical velocity profile", xlabel="Vertical velocity vy (m/s)", ylabel="Mean altitude (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Propellant remaining profile.
    ax = axes[1, 1]
    ax.fill_betweenx(
        mean_altitude,
        np.maximum(0.0, mean_fuel - std_state[:, kata.STATE_M]),
        mean_fuel + std_state[:, kata.STATE_M],
        alpha=0.20,
        label="Propellant remaining ±1 SD",
    )
    ax.plot(mean_fuel, mean_altitude, linewidth=2.0, label="Mean propellant remaining")
    ax.set(title="Mean propellant profile", xlabel="Propellant remaining (kg)", ylabel="Mean altitude (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 5: Mean body/thrust-axis angle as a function of average elapsed time.
    ax = axes[2, 0]
    ax.fill_between(
        mean_elapsed,
        mean_theta_deg - np.degrees(std_state[:, kata.STATE_THETA]),
        mean_theta_deg + np.degrees(std_state[:, kata.STATE_THETA]),
        alpha=0.20,
        label="Attitude ±1 SD",
    )
    ax.plot(mean_elapsed, mean_theta_deg, linewidth=2.0, label="Mean attitude")
    ax.set(title="Mean attitude history", xlabel="Average elapsed time (s)", ylabel="Body / thrust-axis angle (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 6: A compact summary of all run-level averages and reliability data.
    ax = axes[2, 1]
    ax.axis("off")
    text_lines = [
        f"Attempted trials: {success_data['attempted_trials_denominator']}",
        f"Successful landings: {success_data['successful_trials']}",
        f"Mission success: {success_data['probability_percent']:.2f}%"
        if success_data["probability_percent"] is not None else "Mission success: n/a",
        f"95% Wilson interval: {interval_text}",
        "",
        metric_line("Mean |landing offset|", "absolute_landing_offset_m", "m"),
        metric_line("Mean |touchdown vx|", "absolute_touchdown_vx_m_s", "m/s"),
        metric_line("Mean |touchdown vy|", "absolute_touchdown_vy_m_s", "m/s"),
        metric_line("Mean touchdown attitude error", "touchdown_attitude_error_deg", "deg"),
        metric_line("Wind estimation RMSE", "wind_estimation_rmse_m_s", "m/s"),
        metric_line("Mean fuel consumed", "fuel_consumed_kg", "kg"),
        metric_line("Mean fuel remaining", "fuel_remaining_kg", "kg"),
        metric_line("Mean flight duration", "flight_time_s", "s"),
        "",
        f"Failed guidance replans: {optimizer_data['total_nonconvergence_flags']}",
        f"Finite candidate calls: {optimizer_data.get('finite_candidate_calls', 0)}",
        f"Fallback command calls: {optimizer_data.get('fallback_calls', 0)}",
        f"Trials with one or more failed replans: {optimizer_data['trials_with_one_or_more_flags']}",
        f"Mean failed replans per trial: {optimizer_data['mean_flags_per_completed_trial']:.2f}"
        if optimizer_data["mean_flags_per_completed_trial"] is not None
        else "Mean failed replans per trial: n/a",
        "",
        f"Mean final altitude: {np.mean([float(r['final_altitude_m']) for r in rows if r.get('status') == 'completed']):.3f} m"
        if any(r.get("status") == "completed" for r in rows)
        else "Mean final altitude: n/a",
        f"Trajectory spread shown as ±1 standard deviation (N={len(valid_paths)}).",
    ]
    ax.text(
        0.02, 0.98, "\n".join(text_lines),
        va="top", ha="left", fontsize=10,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.7", "alpha": 0.08},
    )

    fig.text(
        0.5, 0.015,
        "Ensemble mean over normalized flight progress; this arithmetic mean is a statistical summary, "
        "not a separately simulated dynamically feasible trajectory.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved average trajectory and flight-statistics plot: {output_path.resolve()}")


def run_experiment(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    summary_path = Path(args.summary)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    trajectories: list[np.ndarray] = []
    trajectory_dir = Path(args.trajectory_dir) if args.save_trajectories else None
    if trajectory_dir is not None:
        trajectory_dir.mkdir(parents=True, exist_ok=True)
    trial_numbers = (
        args.trial_indices_list
        if args.trial_indices_list is not None
        else list(range(1, args.runs + 1))
    )
    requested_trials = len(trial_numbers)
    start = time.perf_counter()
    interrupted = False

    print("KATA-MPC Monte Carlo validation")
    print(f"Trials requested: {requested_trials}; base seed: {args.seed}")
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
            for trial in trial_numbers:
                seed = trial_seed_for(args.seed, trial - 1)
                rng = np.random.default_rng(seed)
                trial_start = time.perf_counter()
                try:
                    result = kata.run_single_simulation(rng, keep_trajectory=True)
                    if result.trajectory is not None:
                        trajectories.append(result.trajectory)
                        if trajectory_dir is not None:
                            trajectory_path = trajectory_dir / f"trial_{trial:04d}.npz"
                            np.savez_compressed(
                                trajectory_path,
                                time_s=np.linspace(
                                    0.0, result.flight_time, result.trajectory.shape[0]
                                ),
                                state=result.trajectory,
                                state_columns=np.array(
                                    ["x_m", "altitude_m", "vx_m_s", "vy_m_s", "mass_kg", "theta_rad"]
                                ),
                            )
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
    summary = build_summary(rows, args.seed, requested_trials, elapsed)
    summary["execution"]["interrupted"] = interrupted
    summary["execution"]["trial_indices"] = trial_numbers
    summary["trajectory_logging"] = {
        "enabled": trajectory_dir is not None,
        "directory": str(trajectory_dir) if trajectory_dir is not None else None,
        "files_written": (
            len(list(trajectory_dir.glob("trial_*.npz")))
            if trajectory_dir is not None else 0
        ),
        "state_columns": ["x_m", "altitude_m", "vx_m_s", "vy_m_s", "mass_kg", "theta_rad"],
    }
    average_figure_path = Path(args.average_figure)
    try:
        save_average_trajectory_plot(trajectories, rows, summary, average_figure_path)
        summary["average_trajectory_plot"] = {
            "file": str(average_figure_path),
            "trajectories_included": len(trajectories),
            "alignment": "normalized flight progress from 0 to 100 percent",
            "spread": "plus/minus one standard deviation across trials",
        }
    except Exception as exc:
        summary["average_trajectory_plot"] = {
            "file": str(average_figure_path),
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(f"Could not generate average trajectory plot: {exc}", file=sys.stderr)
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
            f"n={success['attempted_trials_denominator']})"
        )
    print(f"Completed trials: {summary['execution']['completed_trials']}")
    print(f"Simulation errors: {summary['execution']['simulation_errors']}")
    print(
        "Trials with one or more failed guidance replans: "
        f"{summary['optimizer_diagnostics']['trials_with_one_or_more_flags']}"
    )
    print(f"Failed replans: {summary['optimizer_diagnostics']['failed_replans']}")
    print(f"Strict terminal plans: {summary['optimizer_diagnostics']['strict_terminal_plans']}")
    print(f"Relaxed terminal plans: {summary['optimizer_diagnostics']['relaxed_terminal_plans']}")
    print(f"Conic subproblem accounting gap: {summary['optimizer_diagnostics']['solver_subproblem_accounting_gap']}")
    print("Conic solver status counts:")
    for message, count in summary["optimizer_diagnostics"]["termination_message_counts"].items():
        print(f"  {count:>6}  {message}")
    print(
        "Exact OPTIMAL conic status rate: "
        f"{summary['optimizer_diagnostics']['exact_optimal_status_rate_percent']:.2f}%"
        if summary["optimizer_diagnostics"]["exact_optimal_status_rate_percent"] is not None
        else "Exact OPTIMAL conic status rate: n/a"
    )
    print(f"CSV: {csv_path.resolve()}")
    print(f"Summary JSON: {summary_path.resolve()}")
    if summary.get("average_trajectory_plot", {}).get("error"):
        print(f"Average trajectory plot error: {summary['average_trajectory_plot']['error']}")
    else:
        print(f"Average trajectory plot: {average_figure_path.resolve()}")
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
    parser.add_argument("--average-figure", default="results/kata_mpc_average_trajectory.png", help="Ensemble-average trajectory and telemetry PNG path.")
    parser.add_argument(
        "--trial-indices",
        help="Optional comma-separated 1-based trial indices to replay with their original derived seeds.",
    )
    parser.add_argument(
        "--save-trajectories",
        action="store_true",
        help="Save each completed trial's full state history as a compressed NPZ file.",
    )
    parser.add_argument(
        "--trajectory-dir",
        default="results/trajectories",
        help="Directory for per-trial NPZ files when --save-trajectories is enabled.",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.trial_indices:
        try:
            trial_indices = [int(item.strip()) for item in args.trial_indices.split(",")]
        except ValueError:
            parser.error("--trial-indices must be a comma-separated list of positive integers")
        if not trial_indices or any(index < 1 for index in trial_indices):
            parser.error("--trial-indices must contain positive 1-based indices")
        if len(set(trial_indices)) != len(trial_indices):
            parser.error("--trial-indices must not contain duplicates")
        args.trial_indices_list = trial_indices
    else:
        args.trial_indices_list = None
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run_experiment(parse_args()))
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
