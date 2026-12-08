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
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import cvxpy as cp

# Select a non-interactive backend before the controller imports pyplot.
import matplotlib
matplotlib.use("Agg")

import KATA_Base_Framework_MPC as kata
import gfold_mpc


CSV_FIELDS = [
    "trial", "trial_seed", "status",
    "initial_x_m", "initial_altitude_m", "initial_vx_m_s", "initial_vy_m_s",
    "landed", "success",
    "landing_x_m", "absolute_landing_offset_m",
    "touchdown_vx_m_s", "absolute_touchdown_vx_m_s",
    "touchdown_vy_m_s", "absolute_touchdown_vy_m_s",
    "landing_theta_rad", "landing_tilt_deg",
    "terminal_x_m", "terminal_offset_m",
    "terminal_vx_m_s", "terminal_vy_m_s", "terminal_theta_rad", "terminal_tilt_deg",
    "fuel_remaining_kg", "fuel_consumed_kg", "flight_time_s",
    "final_altitude_m", "optimizer_nonconvergence_flags",
    "optimizer_solve_count", "optimizer_successful_solves",
    "optimizer_total_nfev", "optimizer_total_nit", "optimizer_status_counts",
    "optimizer_finite_candidates", "optimizer_fallback_count",
    "optimizer_invalid_candidates",
    "conic_solver_calls", "conic_solver_optimal_calls",
    "conic_solver_failure_calls", "conic_solver_status_counts",
    "recovery_mpc_plan_calls", "recovery_mpc_finite_candidates",
    "recovery_mpc_invalid_candidates",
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
    """Record touchdown metrics only for actual ground-contact events."""
    initial_fuel = kata.MAIN_FUEL_START + kata.RESERVE_FUEL_START
    fuel_remaining = float(result.fuel_remaining)
    terminal_x = float(result.landing_x)
    terminal_vx = float(result.landing_vx)
    terminal_vy = float(result.landing_vy)
    terminal_theta = float(result.landing_theta)
    landed = bool(result.landed)

    # run_single_simulation stores the final simulated state in the historical
    # landing_* result fields even when the time limit expires above ground.
    # Preserve that state under terminal_* and only populate touchdown fields
    # when the simulator actually interpolated a y=0 ground crossing.
    return {
        "trial": trial,
        "trial_seed": seed,
        "status": "completed",
        "initial_x_m": float(result.initial_x),
        "initial_altitude_m": float(result.initial_y),
        "initial_vx_m_s": float(result.initial_vx),
        "initial_vy_m_s": float(result.initial_vy),
        "landed": int(landed),
        "success": int(bool(result.success)),
        "landing_x_m": terminal_x if landed else "",
        "absolute_landing_offset_m": abs(terminal_x) if landed else "",
        "touchdown_vx_m_s": terminal_vx if landed else "",
        "absolute_touchdown_vx_m_s": abs(terminal_vx) if landed else "",
        "touchdown_vy_m_s": terminal_vy if landed else "",
        "absolute_touchdown_vy_m_s": abs(terminal_vy) if landed else "",
        "landing_theta_rad": terminal_theta if landed else "",
        "landing_tilt_deg": (
            abs(math.degrees(terminal_theta - math.pi / 2.0)) if landed else ""
        ),
        "terminal_x_m": terminal_x,
        "terminal_offset_m": abs(terminal_x),
        "terminal_vx_m_s": terminal_vx,
        "terminal_vy_m_s": terminal_vy,
        "terminal_theta_rad": terminal_theta,
        "terminal_tilt_deg": abs(math.degrees(terminal_theta - math.pi / 2.0)),
        "fuel_remaining_kg": fuel_remaining,
        "fuel_consumed_kg": max(0.0, initial_fuel - fuel_remaining),
        "flight_time_s": float(result.flight_time),
        "final_altitude_m": float(result.final_altitude),
        "optimizer_nonconvergence_flags": int(result.optimizer_failures),
        "optimizer_solve_count": int(result.optimizer_solve_count),
        "optimizer_successful_solves": int(result.optimizer_successful_solves),
        "optimizer_total_nfev": int(result.optimizer_total_nfev),
        "optimizer_total_nit": int(result.optimizer_total_nit),
        "optimizer_status_counts": json.dumps(result.optimizer_status_counts, sort_keys=True),
        "optimizer_finite_candidates": int(result.optimizer_finite_candidates),
        "optimizer_fallback_count": int(result.optimizer_fallback_count),
        "optimizer_invalid_candidates": int(result.optimizer_invalid_candidates),
        "conic_solver_calls": int(result.conic_solver_calls),
        "conic_solver_optimal_calls": int(result.conic_solver_optimal_calls),
        "conic_solver_failure_calls": int(result.conic_solver_failure_calls),
        "conic_solver_status_counts": json.dumps(result.conic_solver_status_counts, sort_keys=True),
        "recovery_mpc_plan_calls": int(getattr(result, "recovery_mpc_plan_calls", 0)),
        "recovery_mpc_finite_candidates": int(getattr(result, "recovery_mpc_finite_candidates", 0)),
        "recovery_mpc_invalid_candidates": int(getattr(result, "recovery_mpc_invalid_candidates", 0)),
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


QUALIFICATION_MANIFEST_SCHEMA = 1
QUALIFICATION_MANIFEST_DEFAULT = "results/KATA_MPC_500_RUN_GO.json"
GENERATED_REPOSITORY_DIRECTORIES = {
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "node_modules", ".ipynb_checkpoints",
}
GENERATED_REPOSITORY_SUFFIXES = {".pyc", ".pyo", ".pyd"}


def is_generated_repository_path(relative_path: str) -> bool:
    """Return True for result files, interpreter caches, and local build artefacts."""
    normalized = relative_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    parts = normalized.split("/")
    name = parts[-1] if parts else ""
    return (
        normalized.startswith("results/")
        or any(part in GENERATED_REPOSITORY_DIRECTORIES for part in parts)
        or Path(name).suffix.lower() in GENERATED_REPOSITORY_SUFFIXES
        or name in {".coverage", ".DS_Store"}
    )


def source_fingerprint() -> str:
    """Hash repository contents while excluding generated results.

    The fingerprint is intentionally content-based rather than commit-based:
    a GitHub pull_request workflow checks out a synthetic merge commit, while
    a researcher will usually run from the feature-branch commit. Identical
    repository contents must produce the same qualification fingerprint.
    """
    root = Path(__file__).resolve().parent
    try:
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=root, stderr=subprocess.DEVNULL
        ).split(b"\0")
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        ).split(b"\0")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "A Git-managed repository is required to calculate the 500-trial qualification fingerprint."
        ) from exc

    relative_paths = {
        os.fsdecode(raw_path)
        for raw_path in tracked + untracked
        if raw_path
        and not is_generated_repository_path(os.fsdecode(raw_path))
    }
    if not relative_paths:
        raise RuntimeError("The repository contains no fingerprintable source files.")

    digest = hashlib.sha256()
    for relative_path in sorted(relative_paths):
        path = root / relative_path
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        if path.is_file():
            digest.update(path.read_bytes())
        else:
            # A tracked source file deleted in the working tree also changes
            # the fingerprint; it must not be treated as the old version.
            digest.update(b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()


def load_qualification_manifest(
    manifest_path: Path,
    expected_fingerprint: str,
) -> dict[str, Any]:
    """Validate the machine-generated GO certificate before a 500-trial run."""
    if not manifest_path.is_file():
        raise ValueError(
            f"500-trial execution is blocked: qualification manifest not found at {manifest_path}. "
            "Obtain it from a successful latest-commit 10-trial plus six-seed diagnostic artifact."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read qualification manifest {manifest_path}: {exc}") from exc

    if manifest.get("schema_version") != QUALIFICATION_MANIFEST_SCHEMA:
        raise ValueError("Qualification manifest schema version is unsupported.")
    if manifest.get("status") != "GO":
        raise ValueError("Qualification manifest does not contain a GO decision.")
    if manifest.get("code_fingerprint") != expected_fingerprint:
        raise ValueError(
            "Qualification manifest belongs to different repository contents. "
            "Re-run the 10+6 acceptance gate after any source, dependency, test, or workflow change."
        )

    acceptance = manifest.get("acceptance", {})
    expected_cases = {
        "ten_trial": 10,
        "six_seed_replay": 6,
    }
    for case_name, expected_count in expected_cases.items():
        case = acceptance.get(case_name, {})
        if (
            case.get("attempted_trials") != expected_count
            or case.get("completed_trials") != expected_count
            or case.get("successful_trials") != expected_count
            or case.get("simulation_errors") != 0
            or case.get("backup_guidance_calls") != 0
            or case.get("all_touchdown_limits_passed") is not True
        ):
            raise ValueError(
                f"Qualification manifest failed acceptance requirements for {case_name}."
            )

    return manifest


def source_revision() -> str | None:
    """Return the commit plus a hash of tracked source changes, excluding result outputs."""
    root = Path(__file__).resolve().parent
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        diff = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD", "--", ".", ":!results/**"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        if diff:
            digest = hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16]
            return f"{head}-dirty-{digest}"
        return head
    except (OSError, subprocess.CalledProcessError):
        return None


def experiment_metadata(base_seed: int, requested_runs: int) -> dict[str, Any]:
    """Record the parameter ranges and disturbances used by this experiment."""
    return {
        "controller": "gfold_mpc.py (G-FOLD-inspired successive-convexification SOCP)",
        "source_revision": source_revision(),
        "source_fingerprint": source_fingerprint(),
        "runtime_environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "cvxpy_version": cp.__version__,
            "matplotlib_version": matplotlib.__version__,
            "conic_solver": "CLARABEL",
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
            "wind_sensor_measurement_std_m_s": kata.WIND_SENSOR_STD,
            "wind_sensor_delay_s": kata.WIND_SENSOR_DELAY,
            "wind_estimator_filter_time_constant_s": 1.0,
            "sensor_position_std_m": kata.SENSOR_POSITION_STD,
            "sensor_velocity_std_m_s": kata.SENSOR_VELOCITY_STD,
            "wind_truth_directly_exposed_to_guidance": False,
            "wind_sensor_parameters_are_assumed_stress_test_values": True,
        },
        "simulation": {
            "time_step_s": kata.SIMULATION_DT,
            "maximum_flight_time_s": kata.MAX_FLIGHT_TIME,
            "socp_target_interval_s": gfold_mpc.SOCP_INTERVAL_TARGET_S,
            "socp_min_intervals": gfold_mpc.SOCP_MIN_INTERVALS,
            "socp_max_intervals": gfold_mpc.SOCP_MAX_INTERVALS,
        },
        "gimbal_actuator": {
            "model": "rate-saturated first-order response",
            "time_constant_s": kata.GIMBAL_ACTUATOR_TIME_CONSTANT_S,
            "maximum_rate_deg_s": kata.MAX_GIMBAL_RATE_DEG_S,
            "first_stage_control": "time-averaged thrust direction with actuator-gain compensation",
            "future_stage_control": "direction-rate approximation; not a full attitude-state optimisation",
        },
        "guidance_configuration": {
            "architecture": "G-FOLD-inspired fuel-optimal receding-horizon powered descent",
            "transcription": "fixed-time multiple-shooting SOCP with sequential aerodynamic linearisation",
            "mass_state": "log mass; z_dot = -||T/m||/(Isp*g0)",
            "control": "two-axis inertial thrust acceleration",
            "constraints": [
                "dry-mass lower bound",
                "maximum thrust",
                "4.5-g acceleration cap",
                "35-degree thrust pointing cone",
                "rate-limited direction reachability",
                "above-ground path constraint",
                "fixed-time terminal position and velocity",
            ],
            "success_criteria_include_touchdown_tilt": True,
            "terminal_control_altitude_m": kata.TERMINAL_CONTROL_ALTITUDE,
            "target_touchdown_speed_m_s": kata.TARGET_TOUCHDOWN_SPEED,
            "touchdown_tilt_limit_deg": kata.LANDING_TILT_TOL_DEG,
            "reserve_is_soft_target": True,
            "emergency_backup": "state-based, vertical-braking-priority feedback; not flight-certified",
        },
        "optimizer_configuration": {
            "method": "CVXPY disciplined convex SOCP",
            "solver": "CLARABEL",
            "successive_convexification_iterations": gfold_mpc.SCVX_ITERATIONS,
            "aerodynamic_reference_convergence_tolerance_m_s2": gfold_mpc.SCVX_AERO_CONVERGENCE_TOL_M_S2,
            "initial_reference": "quintic Hermite coast-to-brake seed with iterative plant aerodynamics and log-mass",
            "objective": "integral thrust-acceleration norm plus small control-smoothing and reserve-shortfall penalties",
            "fuel_model": "convex log-mass dynamics with thrust-acceleration epigraph",
            "time_of_flight_search_factors": list(gfold_mpc.TIME_OF_FLIGHT_FACTORS),
        },
        "success_criteria": {
            "absolute_landing_offset_m_less_than": kata.LANDING_X_TOL,
            "absolute_touchdown_vx_m_s_less_than": kata.LANDING_VX_TOL,
            "absolute_touchdown_vy_m_s_less_than": kata.LANDING_VY_TOL,
            "absolute_touchdown_tilt_deg_less_than": kata.LANDING_TILT_TOL_DEG,
        },
        "scope_note": (
            "G-FOLD-inspired 2-D simulation only. The aerodynamic model is frozen and "
            "updated by successive convexification; no original G-FOLD losslessness/global-"
            "optimality proof is claimed for this additional model. Initial-condition "
            "variations remain narrow and are not a broad vehicle entry envelope."
        ),
    }


def build_summary(
    rows: list[dict[str, Any]], base_seed: int, requested_runs: int, elapsed_s: float
) -> dict[str, Any]:
    completed = [row for row in rows if row["status"] == "completed"]
    errors = [row for row in rows if row["status"] == "simulation_error"]
    landed_rows = [
        row for row in completed if int(row.get("landed", 0) or 0) == 1
    ]
    n = len(completed)
    attempted = len(rows)
    not_attempted = max(0, requested_runs - attempted)
    successes = sum(int(row["success"]) for row in completed)
    landed = len(landed_rows)
    operational_ci = wilson_interval(successes, attempted)
    solver_flags = [int(row["optimizer_nonconvergence_flags"]) for row in completed]
    trials_with_flags = sum(value > 0 for value in solver_flags)
    total_plan_attempts = sum(int(row["optimizer_solve_count"]) for row in completed)
    total_successful_plans = sum(int(row["optimizer_successful_solves"]) for row in completed)
    total_conic_calls = sum(int(row["conic_solver_calls"]) for row in completed)
    total_conic_optimal = sum(int(row["conic_solver_optimal_calls"]) for row in completed)
    total_conic_failures = sum(int(row["conic_solver_failure_calls"]) for row in completed)
    total_nfev = sum(int(row["optimizer_total_nfev"]) for row in completed)
    total_nit = sum(int(row["optimizer_total_nit"]) for row in completed)
    total_finite_candidates = sum(int(row["optimizer_finite_candidates"]) for row in completed)
    total_fallbacks = sum(int(row["optimizer_fallback_count"]) for row in completed)
    total_invalid_candidates = sum(int(row["optimizer_invalid_candidates"]) for row in completed)
    total_recovery_plan_calls = sum(int(row.get("recovery_mpc_plan_calls", 0) or 0) for row in completed)
    total_recovery_candidates = sum(int(row.get("recovery_mpc_finite_candidates", 0) or 0) for row in completed)
    total_recovery_invalid = sum(int(row.get("recovery_mpc_invalid_candidates", 0) or 0) for row in completed)
    emergency_feedback_calls = max(0, total_fallbacks - total_recovery_candidates)

    solver_status_counts: dict[str, int] = {}
    conic_status_counts: dict[str, int] = {}
    for row in completed:
        try:
            run_counts = json.loads(row.get("optimizer_status_counts") or "{}")
        except (TypeError, json.JSONDecodeError):
            run_counts = {}
        for message, count in run_counts.items():
            solver_status_counts[str(message)] = solver_status_counts.get(str(message), 0) + int(count)
        try:
            conic_counts = json.loads(row.get("conic_solver_status_counts") or "{}")
        except (TypeError, json.JSONDecodeError):
            conic_counts = {}
        for status, count in conic_counts.items():
            conic_status_counts[str(status)] = conic_status_counts.get(str(status), 0) + int(count)

    def values(
        field: str, source_rows: list[dict[str, Any]]
    ) -> list[float]:
        output: list[float] = []
        for row in source_rows:
            value = row.get(field)
            if value in ("", None):
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric):
                output.append(numeric)
        return output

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
            "landing_metric_sample_count": landed,
            "absolute_landing_offset_m": metric_summary(values("absolute_landing_offset_m", landed_rows)),
            "absolute_touchdown_vx_m_s": metric_summary(values("absolute_touchdown_vx_m_s", landed_rows)),
            "absolute_touchdown_vy_m_s": metric_summary(values("absolute_touchdown_vy_m_s", landed_rows)),
            "landing_tilt_deg": metric_summary(values("landing_tilt_deg", landed_rows)),
            "fuel_consumed_kg": metric_summary(values("fuel_consumed_kg", completed)),
            "fuel_remaining_kg": metric_summary(values("fuel_remaining_kg", completed)),
            "flight_time_s": metric_summary(values("flight_time_s", completed)),
        },
        "terminal_state_metrics": {
            "terminal_state_sample_count": n,
            "absolute_terminal_offset_m": metric_summary(values("terminal_offset_m", completed)),
            "terminal_vx_m_s": metric_summary(values("terminal_vx_m_s", completed)),
            "terminal_vy_m_s": metric_summary(values("terminal_vy_m_s", completed)),
            "terminal_altitude_m": metric_summary(values("final_altitude_m", completed)),
            "terminal_tilt_deg": metric_summary(values("terminal_tilt_deg", completed)),
        },
        "optimizer_diagnostics": {
            "total_guidance_plan_attempts": int(total_plan_attempts),
            "successful_guidance_plans": int(total_successful_plans),
            "guidance_plan_success_rate_percent": (
                100.0 * total_successful_plans / total_plan_attempts if total_plan_attempts else None
            ),
            "total_conic_solver_calls": int(total_conic_calls),
            "optimal_conic_solver_calls": int(total_conic_optimal),
            "failed_conic_solver_calls": int(total_conic_failures),
            "conic_solver_optimal_rate_percent": (
                100.0 * total_conic_optimal / total_conic_calls if total_conic_calls else None
            ),
            "conic_solver_status_counts": dict(sorted(conic_status_counts.items())),
            "total_nonconvergence_flags": int(sum(solver_flags)),
            "mean_flags_per_completed_trial": float(np.mean(solver_flags)) if solver_flags else None,
            "trials_with_one_or_more_flags": int(trials_with_flags),
            "percent_trials_with_one_or_more_flags": 100.0 * trials_with_flags / n if n else None,
            "total_function_evaluations": int(total_nfev),
            "total_optimizer_iterations": int(total_nit),
            "finite_candidate_calls": int(total_finite_candidates),
            "fallback_calls": int(total_fallbacks),
            "invalid_candidate_calls": int(total_invalid_candidates),
            "recovery_mpc_plan_calls": int(total_recovery_plan_calls),
            "recovery_mpc_finite_candidates": int(total_recovery_candidates),
            "recovery_mpc_invalid_candidates": int(total_recovery_invalid),
            "emergency_feedback_calls": int(emergency_feedback_calls),
            "finite_candidate_rate_percent": (
                100.0 * total_finite_candidates / total_plan_attempts if total_plan_attempts else None
            ),
            "fallback_rate_percent": (
                100.0 * total_fallbacks / total_plan_attempts if total_plan_attempts else None
            ),
            "termination_message_counts": dict(sorted(solver_status_counts.items())),
            "solver_backend": "CLARABEL via CVXPY",
            "note": (
                "Guidance-plan attempts and individual CLARABEL conic solves are reported separately. "
                "Only actual y=0 ground-crossing events contribute touchdown metrics; non-landed cases "
                "are reported under terminal_state_metrics. A plan is successful only after terminal, "
                "physical-thrust, log-mass, path, slew, aerodynamic-reference and actuator-gain checks. "
                "Failed conic statuses are counted individually. After the first SOCP rejection, the independent "
                "nonlinear receding-horizon recovery MPC is used for subsequent guidance updates. The "
                "fallback_calls field counts every update not served by a newly accepted SOCP plan; "
                "recovery attempts, accepted recovery candidates, and invalid recovery candidates are "
                "reported separately. Emergency state-feedback guidance is used only when recovery MPC "
                "cannot provide a finite bounded candidate. Operational landing success describes the "
                "complete hybrid controller, not the SOCP layer alone."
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
            "count as unsuccessful operational outcomes. Touchdown metrics include only actual ground "
            "crossings, while terminal-state metrics include every completed simulation. Trials not "
            "attempted after interruption are excluded from both reliability denominators. These are "
            "simulation results, not flight validation."
        ),
    }


def checkpoint_signature(
    metadata: dict[str, Any],
    trial_numbers: list[int],
    save_trajectories: bool,
    trajectory_dir: Path | None,
    csv_path: Path,
    summary_path: Path,
    average_figure_path: Path,
    save_histograms: bool,
    histogram_path: Path,
) -> dict[str, Any]:
    """Fields that must match exactly before a Monte Carlo checkpoint can resume."""
    return {
        "experiment": metadata,
        "trial_indices": list(trial_numbers),
        "save_trajectories": bool(save_trajectories),
        "trajectory_dir": str(trajectory_dir) if trajectory_dir is not None else None,
        "output_paths": {
            "csv": str(csv_path),
            "summary": str(summary_path),
            "average_figure": str(average_figure_path),
            "histograms_enabled": bool(save_histograms),
            "histogram_figure": str(histogram_path),
        },
    }


def write_checkpoint(
    checkpoint_path: Path,
    signature: dict[str, Any],
    elapsed_wall_time_s: float,
    completed_trial_indices: set[int] | list[int] | tuple[int, ...] = (),
) -> None:
    """Atomically persist experiment identity, completed rows and elapsed time."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "signature": signature,
        "elapsed_wall_time_s": max(0.0, float(elapsed_wall_time_s)),
        "completed_trial_indices": sorted(int(index) for index in completed_trial_indices),
    }
    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(checkpoint_path)


def load_resume_checkpoint(
    csv_path: Path,
    checkpoint_path: Path,
    signature: dict[str, Any],
    trial_numbers: list[int],
    base_seed: int,
) -> tuple[list[dict[str, Any]], set[int], float]:
    """Load and strictly validate an interrupted run before appending more trials."""
    payload: dict[str, Any] | None = None
    if checkpoint_path.exists():
        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot read Monte Carlo checkpoint {checkpoint_path}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or payload.get("signature") != signature:
            raise ValueError(
                "Checkpoint settings do not match this run. Refusing to mix source "
                "revisions, repository contents, random seeds, solver settings, or trial-index sets."
            )
    elif csv_path.exists():
        raise ValueError(
            f"Existing CSV {csv_path} has no matching checkpoint. "
            "Do not resume an unverified results file."
        )

    elapsed = float(payload.get("elapsed_wall_time_s", 0.0)) if payload else 0.0
    checkpoint_trials = set(
        int(index) for index in (payload.get("completed_trial_indices", []) if payload else [])
    )
    if not csv_path.exists():
        if checkpoint_trials:
            raise ValueError(
                "Checkpoint says completed trials exist, but the CSV is missing. "
                "Refusing to restart and lose recorded results."
            )
        return [], set(), elapsed

    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    expected_trials = set(trial_numbers)
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError("Existing Monte Carlo CSV has an unexpected column schema.")
        for row in reader:
            try:
                trial = int(row["trial"])
                seed = int(row["trial_seed"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Existing Monte Carlo CSV contains an invalid trial identifier."
                ) from exc
            if trial not in expected_trials:
                raise ValueError(f"Checkpoint CSV contains unexpected trial index {trial}.")
            if trial in seen:
                raise ValueError(f"Checkpoint CSV contains duplicate trial index {trial}.")
            if seed != trial_seed_for(base_seed, trial - 1):
                raise ValueError(
                    f"Trial {trial} has a seed inconsistent with base seed {base_seed}."
                )
            if row.get("status") not in {"completed", "simulation_error"}:
                raise ValueError(f"Trial {trial} has an unknown status {row.get('status')!r}.")
            seen.add(trial)
            rows.append(row)

    # Recover a CSV row flushed just before a process stopped ahead of the
    # atomic sidecar update. Never discard a row claimed by the checkpoint.
    if not checkpoint_trials.issubset(seen):
        missing = sorted(checkpoint_trials - seen)
        raise ValueError(f"Checkpoint CSV is missing previously completed trials: {missing}")
    order = {trial: index for index, trial in enumerate(trial_numbers)}
    rows.sort(key=lambda row: order[int(row["trial"])])
    return rows, seen, elapsed


def save_histograms(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Save distributions for completed trials; plotting is optional."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Matplotlib is required for --plot. Install it with: "
            "python -m pip install matplotlib"
        ) from exc

    landed_rows = [
        row for row in rows
        if row.get("status") == "completed" and int(row.get("landed", 0) or 0) == 1
    ]
    if not landed_rows:
        print("No actual ground-contact events; touchdown histograms were not generated.")
        return

    offsets = [float(row["absolute_landing_offset_m"]) for row in landed_rows]
    vxs = [float(row["absolute_touchdown_vx_m_s"]) for row in landed_rows]
    vys = [float(row["absolute_touchdown_vy_m_s"]) for row in landed_rows]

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
        # The endpoint is an interpolated ground-contact state for landed
        # trials, but is the last simulated state for time-limited failures.
        # Normalized progress aligns differing durations without relabelling
        # those terminal states as touchdown locations.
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
    terminal_metrics = summary["terminal_state_metrics"]
    interval = success_data["wilson_95_percent_confidence_interval_percent"]
    interval_text = (
        f"{interval[0]:.2f}%–{interval[1]:.2f}%"
        if interval is not None else "not available"
    )

    def metric_line(label: str, key: str, unit: str) -> str:
        value = performance[key]["mean"]
        return f"{label}: {'n/a' if value is None else f'{value:.3f}'} {unit}".rstrip()

    def terminal_metric_line(label: str, key: str, unit: str) -> str:
        value = terminal_metrics[key]["mean"]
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
    landing_rows = [
        row for row in rows
        if row.get("status") == "completed" and int(row.get("landed", 0) or 0) == 1
    ]
    landing_offsets = [float(row["landing_x_m"]) for row in landing_rows]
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
        f"Completed simulations: {summary['execution']['completed_trials']}",
        f"Actual touchdowns: {performance.get('landing_metric_sample_count', len(landing_rows))}",
        f"Successful landings: {success_data['successful_trials']}",
        f"Mission success: {success_data['probability_percent']:.2f}%"
        if success_data["probability_percent"] is not None else "Mission success: n/a",
        f"95% Wilson interval: {interval_text}",
        "",
        metric_line("Mean |landing offset|", "absolute_landing_offset_m", "m"),
        metric_line("Mean |touchdown vx|", "absolute_touchdown_vx_m_s", "m/s"),
        metric_line("Mean |touchdown vy|", "absolute_touchdown_vy_m_s", "m/s"),
        metric_line("Mean fuel consumed", "fuel_consumed_kg", "kg"),
        metric_line("Mean fuel remaining", "fuel_remaining_kg", "kg"),
        metric_line("Mean flight duration", "flight_time_s", "s"),
        "",
        "Terminal state (all completed simulations)",
        terminal_metric_line("Mean |terminal offset|", "absolute_terminal_offset_m", "m"),
        terminal_metric_line("Mean terminal vx", "terminal_vx_m_s", "m/s"),
        terminal_metric_line("Mean terminal vy", "terminal_vy_m_s", "m/s"),
        terminal_metric_line("Mean terminal altitude", "terminal_altitude_m", "m"),
        terminal_metric_line("Mean terminal tilt", "terminal_tilt_deg", "deg"),
        "",
        f"Guidance-plan success: {optimizer_data['successful_guidance_plans']}/{optimizer_data['total_guidance_plan_attempts']}",
        f"Plan success rate: {'n/a' if optimizer_data['guidance_plan_success_rate_percent'] is None else f'{optimizer_data['guidance_plan_success_rate_percent']:.2f}%'}",
        f"Conic optimal calls: {optimizer_data['optimal_conic_solver_calls']}/{optimizer_data['total_conic_solver_calls']}",
        f"Conic failures: {optimizer_data['failed_conic_solver_calls']}",
        f"Non-SOCP fallback updates: {optimizer_data['fallback_calls']}",
        f"Recovery MPC accepted candidates: {optimizer_data.get('recovery_mpc_finite_candidates', 0)}",
        f"Emergency feedback calls: {optimizer_data.get('emergency_feedback_calls', optimizer_data['fallback_calls'])}",
        f"Plan status counts: {optimizer_data['termination_message_counts']}",
        f"Conic status counts: {optimizer_data['conic_solver_status_counts']}",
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
    checkpoint_path = Path(str(summary_path) + ".checkpoint.json")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    trajectory_dir = Path(args.trajectory_dir) if args.save_trajectories else None
    if trajectory_dir is not None:
        trajectory_dir.mkdir(parents=True, exist_ok=True)
    trial_numbers = (
        args.trial_indices_list
        if args.trial_indices_list is not None
        else list(range(1, args.runs + 1))
    )
    requested_trials = len(trial_numbers)
    current_metadata = experiment_metadata(args.seed, requested_trials)
    qualification_manifest: dict[str, Any] | None = None
    qualification_manifest_path = Path(args.qualification_manifest)
    if requested_trials >= 500:
        try:
            qualification_manifest = load_qualification_manifest(
                qualification_manifest_path,
                current_metadata["source_fingerprint"],
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        qualification_bytes = qualification_manifest_path.read_bytes()
        current_metadata["qualification_manifest"] = {
            "path": str(qualification_manifest_path),
            "sha256": hashlib.sha256(qualification_bytes).hexdigest(),
            "qualified_source_revision": qualification_manifest.get("source_revision"),
            "qualification_workflow_run_id": qualification_manifest.get("workflow", {}).get("run_id"),
        }
    signature = checkpoint_signature(
        current_metadata,
        trial_numbers,
        args.save_trajectories,
        trajectory_dir,
        csv_path,
        summary_path,
        Path(args.average_figure),
        args.plot,
        Path(args.figure),
    )

    if args.resume:
        try:
            rows, existing_trials, elapsed_before_resume = load_resume_checkpoint(
                csv_path, checkpoint_path, signature, trial_numbers, args.seed
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        pending_trials = [trial for trial in trial_numbers if trial not in existing_trials]
        # Reconcile a flushed CSV row if an interruption occurred before the
        # previous process could update the sidecar checkpoint.
        write_checkpoint(checkpoint_path, signature, elapsed_before_resume, existing_trials)
    else:
        if (
            (csv_path.exists() or checkpoint_path.exists() or summary_path.exists())
            and not args.overwrite
        ):
            raise SystemExit(
                f"Experiment output already exists for {csv_path}. Use --resume to continue "
                "the same checked experiment, or --overwrite to deliberately replace it."
            )
        rows = []
        existing_trials = set()
        elapsed_before_resume = 0.0
        pending_trials = list(trial_numbers)
        write_checkpoint(checkpoint_path, signature, 0.0, existing_trials)
        if trajectory_dir is not None:
            for old_trajectory in trajectory_dir.glob("trial_*.npz"):
                old_trajectory.unlink()

    trials_loaded_from_checkpoint = len(existing_trials)
    rows_by_trial = {int(row["trial"]): row for row in rows}
    trajectories: list[np.ndarray] = []
    if trajectory_dir is not None and args.resume:
        for trial in trial_numbers:
            existing_row = rows_by_trial.get(trial)
            trajectory_path = trajectory_dir / f"trial_{trial:04d}.npz"
            if (
                existing_row is not None
                and existing_row.get("status") == "completed"
            ):
                if not trajectory_path.exists():
                    raise SystemExit(
                        f"Saved trajectory for completed trial {trial} is missing. "
                        "Refusing to resume with an incomplete trajectory archive."
                    )
                try:
                    with np.load(trajectory_path) as data:
                        state_history = np.asarray(data["state"], dtype=float)
                    if state_history.ndim != 2 or state_history.shape[1] < 6:
                        raise ValueError("trajectory has an unexpected shape")
                    trajectories.append(state_history)
                except (OSError, KeyError, ValueError) as exc:
                    raise SystemExit(
                        f"Cannot load saved trajectory for trial {trial}: {exc}"
                    ) from exc

    run_start = time.perf_counter()
    interrupted = False

    print("KATA-MPC Monte Carlo validation")
    print(f"Trials requested: {requested_trials}; base seed: {args.seed}")
    print(f"Completed checkpoint rows: {len(existing_trials)}; remaining trials: {len(pending_trials)}")
    print(f"Resume mode: {'yes' if args.resume else 'no'}")
    print("Entry state: x=4000±50 m, y=25000±50 m, vx=-140±2 m/s, vy=-90±2 m/s")
    print(
        f"Disturbances: wind std={kata.WIND_STD:g} m/s, "
        f"position noise={kata.SENSOR_POSITION_STD:g} m, "
        f"velocity noise={kata.SENSOR_VELOCITY_STD:g} m/s"
    )
    print(
        f"Success limits: |x|<{kata.LANDING_X_TOL:g} m, "
        f"|vx|<{kata.LANDING_VX_TOL:g} m/s, |vy|<{kata.LANDING_VY_TOL:g} m/s, "
        f"tilt<{kata.LANDING_TILT_TOL_DEG:g} deg"
    )
    print("Using run_single_simulation() from the existing controller module.\n")

    append_mode = bool(args.resume and csv_path.exists())
    with csv_path.open(
        "a" if append_mode else "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not append_mode:
            writer.writeheader()
            handle.flush()
        try:
            for trial in pending_trials:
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
                    if result.landed:
                        outcome_metrics = (
                            f"touchdown x={result.landing_x:8.3f} m  "
                            f"Vx={result.landing_vx:7.3f} m/s  "
                            f"Vy={result.landing_vy:7.3f} m/s"
                        )
                    else:
                        outcome_metrics = (
                            f"terminal x={result.landing_x:8.3f} m  "
                            f"h={result.final_altitude:7.2f} m  "
                            f"Vx={result.landing_vx:7.3f} m/s  "
                            f"Vy={result.landing_vy:7.3f} m/s"
                        )
                    print(
                        f"Trial {trial:>4}/{args.runs}: {outcome:<26} "
                        f"{outcome_metrics}  "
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
                rows_by_trial[trial] = row
                existing_trials.add(trial)
                writer.writerow(row)
                handle.flush()
                cumulative_elapsed = elapsed_before_resume + (
                    time.perf_counter() - run_start
                )
                write_checkpoint(
                    checkpoint_path, signature, cumulative_elapsed, existing_trials
                )
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted; completed trial rows and checkpoint have been retained.", file=sys.stderr)

    elapsed = elapsed_before_resume + (time.perf_counter() - run_start)
    write_checkpoint(checkpoint_path, signature, elapsed, existing_trials)
    summary = build_summary(rows, args.seed, requested_trials, elapsed)
    summary["execution"]["interrupted"] = interrupted
    summary["execution"]["resumed"] = bool(args.resume)
    summary["execution"]["trials_loaded_from_checkpoint"] = trials_loaded_from_checkpoint
    summary["execution"]["trial_indices"] = trial_numbers
    summary["checkpoint"] = {
        "file": str(checkpoint_path),
        "validated_source_revision": current_metadata.get("source_revision"),
        "resume_requires_exact_configuration_match": True,
    }
    summary["qualification"] = (
        {
            "status": "GO",
            "manifest_file": str(qualification_manifest_path),
            "code_fingerprint": current_metadata["source_fingerprint"],
            "workflow": qualification_manifest.get("workflow", {}),
        }
        if qualification_manifest is not None else
        {"status": "NOT_REQUIRED_FOR_SCREENING_RUN"}
    )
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
    summary_tmp = summary_path.with_name(summary_path.name + ".tmp")
    summary_tmp.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary_tmp.replace(summary_path)

    print("\n" + "=" * 66)
    print("KATA-MPC MONTE CARLO SUMMARY")
    print("=" * 66)
    success = summary["mission_success"]
    if success["probability_percent"] is None:
        print("Mission success probability: unavailable (no completed trials)")
    else:
        low, high = success["wilson_95_percent_confidence_interval_percent"]
        print(
            f"Operational mission success: {success['successful_trials']}/"
            f"{success['attempted_trials_denominator']} "
            f"({success['probability_percent']:.2f}%; "
            f"95% Wilson CI: {low:.2f}%–{high:.2f}%)"
        )
    print(f"Completed trials: {summary['execution']['completed_trials']}")
    print(f"Simulation errors: {summary['execution']['simulation_errors']}")
    print(
        "Trials with optimiser non-convergence flags: "
        f"{summary['optimizer_diagnostics']['trials_with_one_or_more_flags']}"
    )
    print(f"Total optimiser non-convergence flags: {summary['optimizer_diagnostics']['total_nonconvergence_flags']}")
    print("Solver termination messages:")
    for message, count in summary["optimizer_diagnostics"]["termination_message_counts"].items():
        print(f"  {count:>6}  {message}")
    plan_rate = summary["optimizer_diagnostics"]["guidance_plan_success_rate_percent"]
    conic_rate = summary["optimizer_diagnostics"]["conic_solver_optimal_rate_percent"]
    print(
        "Guidance-plan success rate: "
        f"{plan_rate:.2f}%" if plan_rate is not None
        else "Guidance-plan success rate: n/a"
    )
    print(
        "Conic optimal-call rate: "
        f"{conic_rate:.2f}%" if conic_rate is not None
        else "Conic optimal-call rate: n/a"
    )
    print("Guidance-plan status counts:")
    for message, count in summary["optimizer_diagnostics"]["termination_message_counts"].items():
        print(f"  {count:>6}  {message}")
    print("Conic solver status counts:")
    for status, count in summary["optimizer_diagnostics"]["conic_solver_status_counts"].items():
        print(f"  {count:>6}  {status}")
    print(f"Non-SOCP fallback updates: {summary['optimizer_diagnostics']['fallback_calls']}")
    print(f"Recovery MPC accepted candidates: {summary['optimizer_diagnostics']['recovery_mpc_finite_candidates']}")
    print(f"Emergency feedback calls: {summary['optimizer_diagnostics']['emergency_feedback_calls']}")
    print(f"CSV: {csv_path.resolve()}")
    print(f"Summary JSON: {summary_path.resolve()}")
    print(f"Checkpoint: {checkpoint_path.resolve()}")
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
    parser.add_argument("--runs", type=int, default=100, help="Number of trials (use --runs 500 for the qualified study).")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing run only when the checkpoint, source revision, seed, settings and trial indices match exactly.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start a fresh run and overwrite the selected CSV/checkpoint outputs.",
    )
    parser.add_argument(
        "--qualification-manifest",
        default=QUALIFICATION_MANIFEST_DEFAULT,
        help="Machine-generated GO manifest required for experiments with 500 or more trials.",
    )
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
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be used together")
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
