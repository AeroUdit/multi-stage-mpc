
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from scipy.optimize import minimize
except ImportError as exc:  # pragma: no cover - gives a useful setup message
    raise SystemExit(
        "SciPy is required for the MPC optimiser. Install dependencies with:\n"
        "python -m pip install numpy scipy matplotlib"
    ) from exc

# ---------------------------------------------------------------------------
# 1. VEHICLE AND ENVIRONMENT PARAMETERS
# ---------------------------------------------------------------------------

G0 = 9.80665
G = 9.81

F_MAX = 1_500_000.0             # N
DRY_MASS = 25_600.0             # kg
MAIN_FUEL_START = 22_000.0      # kg
RESERVE_FUEL_START = 2_000.0    # kg

ISP_VAC = 380.0                 # s
ISP_SEA = 330.0                 # s
RHO0 = 1.225                    # kg/m^3
H_SCALE = 8_500.0               # m

CD_SIDE = 0.8
CD_TIP = 0.2
AREA_SIDE = 45.0                # m^2
AREA_TIP = 10.0                 # m^2

TARGET_MAX_G = 4.5
MAX_TILT_DEG = 35.0
MAX_GIMBAL_RATE_DEG_S = 20.0

WIND_STD = 15.0                 # horizontal wind velocity standard deviation (m/s)
WIND_CORRELATION_TIME = 5.0     # s, Ornstein-Uhlenbeck gust correlation time
WIND_SENSOR_STD = 5.0           # m/s, assumed wind-sensor measurement noise for stress tests
WIND_SENSOR_DELAY = 0.4         # s, assumed wind-sensor/estimator latency
SENSOR_POSITION_STD = 0.5       # m
SENSOR_VELOCITY_STD = 0.05      # m/s

# MPC prediction grid. Twelve prediction intervals share three optimised controls.
PREDICTION_STEPS = 12
CONTROL_BLOCK_STEPS = 4
MPC_CONTROL_COUNT = PREDICTION_STEPS // CONTROL_BLOCK_STEPS
PREDICTION_DT = 0.5             # s
MPC_UPDATE_INTERVAL = 3.0       # s, high-altitude baseline; reduced near touchdown

# L-BFGS-B settings. The former maxiter=10 cap caused most MPC solves to stop
# before convergence. A larger iteration budget, the library-default line
# search allowance, and a more useful forward-difference step are used here.
MPC_OPTIMIZER_MAXITER = 30
MPC_OPTIMIZER_FTOL = 1e-3
MPC_OPTIMIZER_GTOL = 1e-5
MPC_OPTIMIZER_EPS = 1e-4
MPC_OPTIMIZER_MAXLS = 20
MPC_INVALID_OBJECTIVE = 1e12

SIMULATION_DT = 0.2             # s
MAX_FLIGHT_TIME = 240.0         # s

# Requested landing acceptance limits.
LANDING_X_TOL = 2.0              # m
LANDING_VX_TOL = 3.0             # m/s
LANDING_VY_TOL = 5.0             # m/s
LANDING_TILT_TOL_DEG = 5.0        # deg from vertical at touchdown (2-D attitude proxy)

# Landing guidance: use a thrust-aware braking envelope instead of a slow
# low-altitude descent schedule that can demand prolonged propellant use.
TERMINAL_CONTROL_ALTITUDE = 100.0
TARGET_TOUCHDOWN_SPEED = 1.8
MAX_REFERENCE_DESCENT_SPEED = 45.0
BRAKING_SAFETY_FRACTION = 0.45
TERMINAL_VERTICAL_GAIN = 3.5
TERMINAL_HORIZONTAL_POSITION_COEFFICIENT = 0.20
TERMINAL_HORIZONTAL_VELOCITY_COEFFICIENT = 0.85
FUEL_BURN_COST_WEIGHT = 0.002
FUEL_RESERVE_COST_WEIGHT = 250.0

# State vector: [x, y, vx, vy, mass, body/thrust-axis angle]
STATE_X = 0
STATE_Y = 1
STATE_VX = 2
STATE_VY = 3
STATE_M = 4
STATE_THETA = 5

MAX_TILT = math.radians(MAX_TILT_DEG)
MAX_GIMBAL_RATE = math.radians(MAX_GIMBAL_RATE_DEG_S)
GIMBAL_ACTUATOR_TIME_CONSTANT_S = 1.0


@dataclass
class SimulationResult:
    initial_x: float
    initial_y: float
    initial_vx: float
    initial_vy: float
    landing_x: float
    landing_vx: float
    landing_vy: float
    landing_theta: float
    fuel_remaining: float
    flight_time: float
    final_altitude: float
    landed: bool
    success: bool
    optimizer_failures: int
    optimizer_solve_count: int
    optimizer_successful_solves: int
    optimizer_total_nfev: int
    optimizer_total_nit: int
    optimizer_status_counts: dict[str, int]
    optimizer_finite_candidates: int
    optimizer_fallback_count: int
    optimizer_invalid_candidates: int
    conic_solver_calls: int
    conic_solver_optimal_calls: int
    conic_solver_failure_calls: int
    conic_solver_status_counts: dict[str, int]
    recovery_mpc_plan_calls: int
    recovery_mpc_finite_candidates: int
    recovery_mpc_invalid_candidates: int
    trajectory: Optional[np.ndarray] = None


def get_isp(altitude: float) -> float:
    """Interpolate specific impulse using an exponential density profile."""
    density_ratio = math.exp(-max(0.0, altitude) / H_SCALE)
    return ISP_VAC - (ISP_VAC - ISP_SEA) * density_ratio


def air_density(altitude: float) -> float:
    return RHO0 * math.exp(-max(0.0, altitude) / H_SCALE)


def get_aero_forces(
    vx: float, vy: float, altitude: float, theta: float, wind_x: float
) -> np.ndarray:
    """Return 2-D aerodynamic force using velocity relative to the air.

    The body-axis angle is measured counter-clockwise from +x.  Angle of
    attack is computed against the incoming airflow (-relative-velocity),
    avoiding the 180-degree error that occurs if descent velocity is used
    directly as the airflow direction.
    """
    v_rel = np.array([vx - wind_x, vy], dtype=float)
    speed = float(np.linalg.norm(v_rel))
    if speed < 0.1:
        return np.zeros(2, dtype=float)

    v_hat = v_rel / speed
    airflow_hat = -v_hat
    body_axis = np.array([math.cos(theta), math.sin(theta)], dtype=float)

    dot = float(np.clip(np.dot(body_axis, airflow_hat), -1.0, 1.0))
    cross = body_axis[0] * airflow_hat[1] - body_axis[1] * airflow_hat[0]
    aoa = math.atan2(cross, dot)
    aoa = float(np.clip(aoa, -0.35, 0.35))

    q = 0.5 * air_density(altitude) * speed * speed
    cl = float(np.clip(2.0 * aoa, -0.8, 0.8))
    cd = CD_TIP + (CD_SIDE - CD_TIP) * (math.sin(abs(aoa)) ** 2)
    area = AREA_TIP + (AREA_SIDE - AREA_TIP) * (math.sin(abs(aoa)) ** 2)

    drag = -q * cd * area * v_hat
    lift_direction = np.array([-v_hat[1], v_hat[0]])
    lift = q * cl * area * 0.3 * lift_direction
    return drag + lift


def gimbal_angle_response(theta: float, theta_target: float, elapsed_s: float) -> float:
    """Exact response of the rate-saturated first-order gimbal actuator.

    The plant has a 1 s first-order response time constant and a hard
    MAX_GIMBAL_RATE angular-rate limit. This makes the previously implicit
    actuator lag explicit and gives guidance one shared response model.
    """
    angle = float(theta)
    target = float(np.clip(
        theta_target,
        math.pi / 2.0 - MAX_TILT,
        math.pi / 2.0 + MAX_TILT,
    ))
    elapsed = max(0.0, float(elapsed_s))
    if not all(math.isfinite(value) for value in (angle, target, elapsed)):
        raise ValueError("Gimbal response inputs must be finite.")
    if elapsed <= 0.0:
        return angle

    tau = GIMBAL_ACTUATOR_TIME_CONSTANT_S
    error = target - angle
    distance = abs(error)
    if distance <= 1e-12:
        return target

    rate_tau = MAX_GIMBAL_RATE * tau
    if distance > rate_tau:
        saturation_time = (distance - rate_tau) / MAX_GIMBAL_RATE
        if elapsed <= saturation_time:
            travel = MAX_GIMBAL_RATE * elapsed
        else:
            travel = (
                distance - rate_tau
                + rate_tau * (1.0 - math.exp(-(elapsed - saturation_time) / tau))
            )
    else:
        travel = distance * (1.0 - math.exp(-elapsed / tau))
    return angle + math.copysign(min(distance, travel), error)


def gimbal_average_thrust_vector(
    theta_start: float,
    theta_target: float,
    duration_s: float,
    samples: int = 48,
) -> np.ndarray:
    """Time-average inertial thrust direction over a held gimbal setpoint."""
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("Gimbal averaging duration must be finite and positive.")
    if samples < 4:
        raise ValueError("Gimbal averaging requires at least four samples.")
    times = (np.arange(samples, dtype=float) + 0.5) * duration / samples
    angles = np.fromiter(
        (
            gimbal_angle_response(theta_start, theta_target, float(time_s))
            for time_s in times
        ),
        dtype=float,
        count=samples,
    )
    return np.array([float(np.mean(np.cos(angles))), float(np.mean(np.sin(angles)))])


def gimbal_target_for_average_direction(
    theta_start: float,
    desired_average_angle: float,
    duration_s: float,
) -> tuple[float, float]:
    """Invert the actuator response for a requested average thrust direction.

    Returns the commanded body-axis target angle and the norm of the average
    unit-thrust vector. The latter is the acceleration attenuation caused by
    gimbal motion during the interval.
    """
    desired = math.pi / 2.0 + math.atan2(
        math.sin(float(desired_average_angle) - math.pi / 2.0),
        math.cos(float(desired_average_angle) - math.pi / 2.0),
    )
    lower_target = math.pi / 2.0 - MAX_TILT
    upper_target = math.pi / 2.0 + MAX_TILT
    lower_vector = gimbal_average_thrust_vector(
        theta_start, lower_target, duration_s
    )
    upper_vector = gimbal_average_thrust_vector(
        theta_start, upper_target, duration_s
    )
    lower_angle = math.atan2(lower_vector[1], lower_vector[0])
    upper_angle = math.atan2(upper_vector[1], upper_vector[0])
    tolerance = 1e-5
    if desired < lower_angle - tolerance or desired > upper_angle + tolerance:
        raise ValueError("Requested average thrust direction is not reachable in this interval.")

    lo = lower_target
    hi = upper_target
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        mean_vector = gimbal_average_thrust_vector(theta_start, mid, duration_s)
        mean_angle = math.atan2(mean_vector[1], mean_vector[0])
        if mean_angle < desired:
            lo = mid
        else:
            hi = mid
    target = 0.5 * (lo + hi)
    mean_vector = gimbal_average_thrust_vector(theta_start, target, duration_s)
    gain = float(np.linalg.norm(mean_vector))
    if not math.isfinite(gain) or gain <= 1e-6:
        raise ValueError("Gimbal response produced an invalid average thrust gain.")
    return target, gain


def max_available_thrust(mass: float, dt: float) -> float:
    """Apply engine, acceleration and propellant-availability limits."""
    isp = get_isp(0.0)
    fuel_limited = max(0.0, mass - DRY_MASS) * isp * G0 / max(dt, 1e-6)
    acceleration_limited = TARGET_MAX_G * G * mass
    return max(0.0, min(F_MAX, acceleration_limited, fuel_limited))


def state_derivative(
    state: np.ndarray,
    throttle: float,
    tilt_command: float,
    dt: float,
    wind_x: float,
) -> np.ndarray:
    """Continuous-time model used by the MPC rollout and simulation."""
    x, y, vx, vy, mass, theta = state
    del x  # position does not enter the instantaneous force model

    if mass <= DRY_MASS + 1e-9:
        thrust = 0.0
        mdot = 0.0
    else:
        thrust_limit = max_available_thrust(mass, dt)
        thrust = float(np.clip(throttle, 0.0, 1.0)) * thrust_limit
        isp = get_isp(y)
        mdot = -thrust / (isp * G0)

    theta_target = math.pi / 2.0 - float(np.clip(tilt_command, -MAX_TILT, MAX_TILT))
    theta_dot = float(np.clip(
        (theta_target - theta) / GIMBAL_ACTUATOR_TIME_CONSTANT_S,
        -MAX_GIMBAL_RATE,
        MAX_GIMBAL_RATE,
    ))

    aero = get_aero_forces(vx, vy, y, theta, wind_x)
    if mass > 1e-9:
        ax = (thrust * math.cos(theta) + aero[0]) / mass
        ay = (thrust * math.sin(theta) + aero[1]) / mass - G
    else:
        ax, ay = 0.0, -G

    return np.array([vx, vy, ax, ay, mdot, theta_dot], dtype=float)


def integrate_state(
    state: np.ndarray,
    throttle: float,
    tilt_command: float,
    dt: float,
    wind_x: float,
) -> np.ndarray:
    """Second-order midpoint integration with dry-mass protection."""
    target_theta = math.pi / 2.0 - float(np.clip(tilt_command, -MAX_TILT, MAX_TILT))
    k1 = state_derivative(state, throttle, tilt_command, dt, wind_x)
    midpoint = state + 0.5 * dt * k1
    midpoint[STATE_M] = max(DRY_MASS, midpoint[STATE_M])
    midpoint[STATE_THETA] = gimbal_angle_response(
        float(state[STATE_THETA]), target_theta, 0.5 * float(dt)
    )
    k2 = state_derivative(midpoint, throttle, tilt_command, dt, wind_x)
    updated = state + dt * k2
    updated[STATE_M] = max(DRY_MASS, updated[STATE_M])
    updated[STATE_THETA] = gimbal_angle_response(
        float(state[STATE_THETA]), target_theta, float(dt)
    )
    return updated


def estimate_ballistic_time_to_go(y: float, vy: float) -> float:
    """Positive ballistic time-to-ground estimate, used to build the reference."""
    if y <= 0.0:
        return 0.1
    discriminant = max(0.0, vy * vy + 2.0 * G * y)
    t_go = (vy + math.sqrt(discriminant)) / G
    return float(max(0.5, t_go))


def target_descent_velocity(altitude: float, mass: Optional[float] = None) -> float:
    """Return a mass- and tilt-aware descent-speed envelope for a soft landing."""
    h = max(0.0, float(altitude))
    vehicle_mass = (
        DRY_MASS + MAIN_FUEL_START + RESERVE_FUEL_START
        if mass is None else max(float(mass), DRY_MASS)
    )
    available_thrust = max_available_thrust(vehicle_mass, SIMULATION_DT)
    permitted_tilt = terminal_attitude_tilt_limit(h)
    maximum_vertical_thrust_acceleration = (
        available_thrust / max(vehicle_mass, 1.0) * math.cos(permitted_tilt)
    )
    maximum_net_deceleration = max(
        0.0, maximum_vertical_thrust_acceleration - G
    )
    safe_net_deceleration = BRAKING_SAFETY_FRACTION * maximum_net_deceleration
    braking_height = max(0.0, h - 5.0)
    envelope_speed = math.sqrt(
        TARGET_TOUCHDOWN_SPEED ** 2
        + 2.0 * safe_net_deceleration * braking_height
    )
    return -min(MAX_REFERENCE_DESCENT_SPEED, envelope_speed)


class PoweredDescentMPC:
    """Nonlinear receding-horizon controller for powered descent.

    Decision variables are future throttle fractions and commanded body/TVC
    tilt angles. The controller simulates the variable-mass nonlinear model
    over a finite horizon, minimises tracking/fuel/control costs, applies only
    the first command and re-optimises from the next observed state.
    """

    def __init__(self) -> None:
        self.previous_plan: Optional[np.ndarray] = None
        self.previous_command = np.array([0.0, 0.0], dtype=float)
        self.last_success = True
        self.solve_count = 0
        self.successful_solves = 0
        self.total_nfev = 0
        self.total_nit = 0
        self.status_counts: dict[str, int] = {}
        self.finite_candidate_count = 0
        self.fallback_count = 0
        self.invalid_candidate_count = 0

    def _initial_guess(self, state: np.ndarray, t_go: float) -> np.ndarray:
        # A deliberately conservative initial plan; the optimiser improves it.
        x = float(state[STATE_X])
        vx = float(state[STATE_VX])
        desired_vx = -x / max(1.0, t_go)
        lateral_error = desired_vx - vx
        tilt_guess = float(np.clip(0.003 * lateral_error, -MAX_TILT, MAX_TILT))
        guess = np.zeros((MPC_CONTROL_COUNT, 2), dtype=float)
        guess[:, 0] = 0.25
        guess[:, 1] = tilt_guess
        return guess.reshape(-1)

    def _rollout_cost(
        self, decision: np.ndarray, state0: np.ndarray, wind_x: float, t_go: float
    ) -> float:
        """Predictive landing cost over the finite control horizon.

        The terminal terms estimate horizontal landing position and enforce a
        vertical braking-speed envelope. This avoids pretending that a short
        six-second horizon can directly see the touchdown event from 25 km.
        """
        controls = decision.reshape(MPC_CONTROL_COUNT, 2)
        predicted = state0.copy()
        total_cost = 0.0
        previous_throttle = float(self.previous_command[0])
        previous_tilt = float(self.previous_command[1])

        for k in range(PREDICTION_STEPS):
            control_index = min(k // CONTROL_BLOCK_STEPS, MPC_CONTROL_COUNT - 1)
            throttle = float(controls[control_index, 0])
            tilt = float(controls[control_index, 1])
            before_mass = float(predicted[STATE_M])
            predicted = integrate_state(
                predicted, throttle, tilt, PREDICTION_DT, wind_x
            )

            height = max(0.0, float(predicted[STATE_Y]))
            downward_speed = max(0.0, -float(predicted[STATE_VY]))
            t_impact = estimate_ballistic_time_to_go(height, float(predicted[STATE_VY]))

            # Project the horizontal state to its ballistic impact point.
            projected_x = predicted[STATE_X] + predicted[STATE_VX] * t_impact
            x_scale = max(100.0, min(1_000.0, 0.04 * height + 100.0))
            horizontal_position_cost = 35.0 * (projected_x / x_scale) ** 2

            # A constant-velocity landing estimate provides a complementary
            # horizontal velocity target; it tends to zero as the pad is reached.
            desired_vx = -predicted[STATE_X] / max(1.0, t_impact)
            vx_scale = max(15.0, min(100.0, 0.15 * abs(predicted[STATE_VX]) + 20.0))
            horizontal_velocity_cost = 8.0 * (
                (predicted[STATE_VX] - desired_vx) / vx_scale
            ) ** 2

            # Maximum vertical braking acceleration with the current mass.
            available_thrust = max_available_thrust(predicted[STATE_M], PREDICTION_DT)
            thrust_accel = min(
                available_thrust / max(predicted[STATE_M], 1.0),
                TARGET_MAX_G * G,
            )
            max_net_deceleration = max(0.0, thrust_accel - G)
            safe_net_deceleration = BRAKING_SAFETY_FRACTION * max_net_deceleration
            speed_envelope = math.sqrt(
                TARGET_TOUCHDOWN_SPEED ** 2
                + 2.0 * safe_net_deceleration * max(0.0, height - 5.0)
            )
            overspeed = max(0.0, downward_speed - speed_envelope)
            vertical_braking_cost = 80.0 * (overspeed / 25.0) ** 2

            # Follow a staged descent-speed schedule rather than hovering
            # hundreds of metres above the surface on the final -0.8 m/s target.
            if height < 2_000.0:
                target_vy = target_descent_velocity(height, predicted[STATE_M])
                vertical_braking_cost += 45.0 * (
                    (predicted[STATE_VY] - target_vy) / max(3.0, 0.20 * abs(target_vy) + 2.0)
                ) ** 2
                low_altitude_weight = max(0.0, (500.0 - height) / 500.0)
                horizontal_velocity_cost += 80.0 * low_altitude_weight * (
                    predicted[STATE_VX] / 3.0
                ) ** 2
                horizontal_position_cost += 100.0 * low_altitude_weight * (
                    predicted[STATE_X] / 2.0
                ) ** 2

            total_cost += horizontal_position_cost + horizontal_velocity_cost + vertical_braking_cost
            total_cost += FUEL_BURN_COST_WEIGHT * max(
                0.0, before_mass - float(predicted[STATE_M])
            )
            total_cost += 0.03 * throttle * throttle
            total_cost += 0.12 * (tilt / MAX_TILT) ** 2
            total_cost += 0.15 * (throttle - previous_throttle) ** 2
            total_cost += 0.25 * ((tilt - previous_tilt) / MAX_TILT) ** 2

            if predicted[STATE_Y] < 0.0:
                total_cost += 10_000.0 * (predicted[STATE_Y] / 5.0) ** 2
            if predicted[STATE_M] <= DRY_MASS + 1e-3:
                total_cost += 250.0

            previous_throttle = throttle
            previous_tilt = tilt

        # Extra terminal penalty at the end of the MPC prediction horizon.
        height = max(0.0, float(predicted[STATE_Y]))
        t_impact = estimate_ballistic_time_to_go(height, float(predicted[STATE_VY]))
        projected_x = predicted[STATE_X] + predicted[STATE_VX] * t_impact
        total_cost += 80.0 * (projected_x / max(100.0, min(750.0, 0.05 * height + 100.0))) ** 2
        available_thrust = max_available_thrust(predicted[STATE_M], PREDICTION_DT)
        thrust_accel = min(
            available_thrust / max(predicted[STATE_M], 1.0),
            TARGET_MAX_G * G,
        )
        max_net_deceleration = max(0.0, thrust_accel - G)
        safe_net_deceleration = BRAKING_SAFETY_FRACTION * max_net_deceleration
        speed_envelope = math.sqrt(
            TARGET_TOUCHDOWN_SPEED ** 2
            + 2.0 * safe_net_deceleration * max(0.0, height - 5.0)
        )
        overspeed = max(0.0, max(0.0, -predicted[STATE_VY]) - speed_envelope)
        total_cost += 150.0 * (overspeed / 25.0) ** 2

        # Preserve the nominal reserve during the MPC phase as a soft
        # planning target. The terminal controller may still use this fuel.
        predicted_fuel = max(0.0, float(predicted[STATE_M]) - DRY_MASS)
        if height > TERMINAL_CONTROL_ALTITUDE:
            reserve_shortfall = max(
                0.0, RESERVE_FUEL_START - predicted_fuel
            ) / max(RESERVE_FUEL_START, 1.0)
            total_cost += FUEL_RESERVE_COST_WEIGHT * reserve_shortfall ** 2

        if not np.isfinite(total_cost):
            return MPC_INVALID_OBJECTIVE
        return float(total_cost)

    def solve(self, observed_state: np.ndarray, wind_estimate: float) -> tuple[float, float]:
        t_go = estimate_ballistic_time_to_go(
            observed_state[STATE_Y], observed_state[STATE_VY]
        )

        if self.previous_plan is None:
            initial = self._initial_guess(observed_state, t_go)
        else:
            old = self.previous_plan.reshape(MPC_CONTROL_COUNT, 2)
            shifted = np.vstack([old[1:], old[-1:]])
            initial = shifted.reshape(-1)

        bounds = []
        for _ in range(MPC_CONTROL_COUNT):
            bounds.extend([(0.0, 1.0), (-MAX_TILT, MAX_TILT)])

        result = minimize(
            self._rollout_cost,
            initial,
            args=(observed_state, wind_estimate, t_go),
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": MPC_OPTIMIZER_MAXITER,
                "ftol": MPC_OPTIMIZER_FTOL,
                "gtol": MPC_OPTIMIZER_GTOL,
                "eps": MPC_OPTIMIZER_EPS,
                "maxls": MPC_OPTIMIZER_MAXLS,
            },
        )

        self.solve_count += 1
        message = str(getattr(result, "message", "Unknown solver termination")).strip()
        self.status_counts[message] = self.status_counts.get(message, 0) + 1
        self.total_nfev += int(getattr(result, "nfev", 0) or 0)
        self.total_nit += int(getattr(result, "nit", 0) or 0)
        candidate = getattr(result, "x", None)
        try:
            candidate_array = np.asarray(candidate, dtype=float)
            candidate_objective = float(getattr(result, "fun", np.nan))
            controls_are_bounded = (
                candidate_array.shape == initial.shape
                and bool(np.all(candidate_array[0::2] >= -1e-9))
                and bool(np.all(candidate_array[0::2] <= 1.0 + 1e-9))
                and bool(np.all(candidate_array[1::2] >= -MAX_TILT - 1e-9))
                and bool(np.all(candidate_array[1::2] <= MAX_TILT + 1e-9))
            )
            recomputed_objective = (
                self._rollout_cost(
                    candidate_array, observed_state, wind_estimate, t_go
                )
                if candidate_array.shape == initial.shape
                and bool(np.all(np.isfinite(candidate_array)))
                else MPC_INVALID_OBJECTIVE
            )
            objective_consistent = (
                bool(np.isfinite(candidate_objective))
                and candidate_objective < MPC_INVALID_OBJECTIVE
                and bool(np.isfinite(recomputed_objective))
                and recomputed_objective < MPC_INVALID_OBJECTIVE
                and math.isclose(
                    candidate_objective,
                    recomputed_objective,
                    rel_tol=1e-7,
                    abs_tol=1e-7,
                )
            )
            candidate_is_valid = (
                controls_are_bounded
                and bool(np.all(np.isfinite(candidate_array)))
                and objective_consistent
            )
        except (TypeError, ValueError, OverflowError):
            candidate_array = np.empty(0, dtype=float)
            candidate_is_valid = False

        self.last_success = bool(result.success and candidate_is_valid)
        if candidate_is_valid:
            # A valid candidate is usable even when L-BFGS-B stops at its
            # iteration cap; keep this distinct from the solver success flag.
            self.finite_candidate_count += 1
            self.previous_plan = candidate_array.copy()
            command = self.previous_plan.reshape(MPC_CONTROL_COUNT, 2)[0]
        else:
            # Reject malformed/non-finite controls and the objective's invalid
            # sentinel. Preserve the last valid command and count the fallback.
            self.fallback_count += 1
            self.invalid_candidate_count += 1
            command = self.previous_command.copy()
            self.last_success = False

        if self.last_success:
            self.successful_solves += 1

        command = np.array(
            [
                np.clip(command[0], 0.0, 1.0),
                np.clip(command[1], -MAX_TILT, MAX_TILT),
            ],
            dtype=float,
        )
        self.previous_command = command.copy()
        return float(command[0]), float(command[1])


def coast_guidance(state: np.ndarray) -> float:
    """Aerodynamic alignment command used before the powered-descent burn."""
    t_go = estimate_ballistic_time_to_go(state[STATE_Y], state[STATE_VY])
    target_vx = -state[STATE_X] / max(1.0, t_go)
    velocity_error = target_vx - state[STATE_VX]
    # Positive tilt points the nose/thrust vector toward +x.
    return float(np.clip(0.004 * velocity_error, -MAX_TILT, MAX_TILT))


def ignition_threshold(state: np.ndarray) -> float:
    """Conservative mass/fuel-aware vertical braking distance.

    Use the actually available one-step thrust limit and assume the engine may
    need to operate at the maximum allowed tilt while also correcting downrange
    error. This triggers earlier than a vertical-only, full-tank estimate.
    """
    mass = max(float(state[STATE_M]), DRY_MASS)
    available_thrust = max_available_thrust(mass, SIMULATION_DT)
    thrust_accel = available_thrust / mass
    available_vertical_accel = thrust_accel * math.cos(MAX_TILT)
    net_deceleration = available_vertical_accel - G
    if net_deceleration <= 0.0:
        # The available thrust cannot produce positive vertical braking
        # acceleration. Trigger immediately and allow the guidance/failure
        # diagnostics to expose that the current state may be unrecoverable.
        return math.inf
    downward_speed = max(0.0, -float(state[STATE_VY]))
    stopping_distance = downward_speed**2 / (2.0 * net_deceleration)
    return 1.30 * stopping_distance + 75.0


def mpc_update_interval_for_altitude(altitude: float) -> float:
    """Use slower replanning high above the pad and faster replanning near it."""
    if altitude > 5_000.0:
        return MPC_UPDATE_INTERVAL
    if altitude > 1_000.0:
        return 1.5
    return 1.0


def terminal_lateral_acceleration(x: float, vx: float) -> float:
    """Proportional-derivative lateral position and velocity correction."""
    return (
        -TERMINAL_HORIZONTAL_POSITION_COEFFICIENT * float(x)
        -TERMINAL_HORIZONTAL_VELOCITY_COEFFICIENT * float(vx)
    )


def allocate_rate_limited_thrust(
    state: np.ndarray,
    desired_ax: float,
    desired_ay: float,
    wind_estimate: float = 0.0,
    control_period_s: float = SIMULATION_DT,
) -> tuple[float, float]:
    """Allocate thrust on the actually reachable pointing/rate-limited axis.

    Vertical braking is prioritised when the requested acceleration lies
    outside the thrust cone or the gimbal cannot reach the requested angle.
    Throttle is calculated *after* angle and rate saturation, using the
    predicted mid-step thrust direction. This avoids calculating throttle for
    a vector that the actuator cannot produce.
    """
    x, y, vx, vy, mass, theta = [float(value) for value in state]
    del x
    mass_safe = max(mass, DRY_MASS)
    aero = get_aero_forces(vx, vy, y, theta, float(wind_estimate))
    required_x = float(desired_ax) - float(aero[0]) / mass_safe
    required_y = G + float(desired_ay) - float(aero[1]) / mass_safe

    desired_tilt = math.atan2(required_x, max(required_y, 1e-6))
    commanded_tilt = float(np.clip(desired_tilt, -MAX_TILT, MAX_TILT))
    theta_target = math.pi / 2.0 - commanded_tilt
    # Match the plant's rate-saturated first-order actuator at the RK2
    # midpoint; the command is a setpoint, not an instantaneous achieved angle.
    theta_mid = gimbal_angle_response(theta, theta_target, 0.5 * SIMULATION_DT)
    vertical_direction = max(0.25, math.sin(theta_mid))
    del control_period_s

    # If the requested vector is unsaturated, this equals its magnitude.
    # Under pointing/rate saturation, it preserves the demanded vertical
    # thrust component rather than silently losing braking authority.
    required_thrust_accel = max(0.0, required_y / vertical_direction)
    available_thrust = max_available_thrust(mass_safe, SIMULATION_DT)
    available_accel = available_thrust / mass_safe
    throttle = float(np.clip(
        required_thrust_accel / max(available_accel, 1e-6), 0.0, 1.0
    ))
    return throttle, commanded_tilt


def terminal_attitude_tilt_limit(altitude: float) -> float:
    """Fade the requested thrust tilt from 35 deg at handover to 5 deg at contact."""
    fraction = float(np.clip(
        max(0.0, float(altitude)) / max(TERMINAL_CONTROL_ALTITUDE, 1.0),
        0.0,
        1.0,
    ))
    touchdown_limit = math.radians(LANDING_TILT_TOL_DEG)
    return touchdown_limit + (MAX_TILT - touchdown_limit) * fraction


def terminal_landing_controller(
    state: np.ndarray,
    wind_estimate: float = 0.0,
    control_period_s: float = SIMULATION_DT,
) -> tuple[float, float]:
    """Rate-limited terminal feedback with vertical braking and upright fade."""
    x, y, vx, vy, mass, theta = [float(value) for value in state]
    target_vy = target_descent_velocity(y, mass)
    desired_ay = TERMINAL_VERTICAL_GAIN * (target_vy - vy)
    desired_ax = terminal_lateral_acceleration(x, vx)

    # Fade lateral thrust demand with altitude so the body has time to return
    # toward vertical before contact. Account for aero before setting this cap;
    # the allocator below will apply the same aero compensation.
    mass_safe = max(mass, DRY_MASS)
    aero = get_aero_forces(vx, vy, y, theta, float(wind_estimate))
    required_vertical = max(0.5, G + desired_ay - float(aero[1]) / mass_safe)
    required_horizontal = desired_ax - float(aero[0]) / mass_safe
    lateral_limit = math.tan(terminal_attitude_tilt_limit(y)) * required_vertical
    required_horizontal = float(np.clip(
        required_horizontal, -lateral_limit, lateral_limit
    ))
    desired_ax = required_horizontal + float(aero[0]) / mass_safe

    return allocate_rate_limited_thrust(
        state, desired_ax, desired_ay, wind_estimate, control_period_s
    )


def emergency_guidance_controller(
    state: np.ndarray,
    wind_estimate: float = 0.0,
    control_period_s: float = SIMULATION_DT,
) -> tuple[float, float]:
    """Bounded backup braking law used whenever the SOCP is invalid/infeasible.

    It is not a certified abort system. It recomputes a thrust command from the
    current state and current estimated wind; it never defaults to zero thrust
    or reuses a stale optimizer command.
    """
    x, y, vx, vy, mass, theta = [float(value) for value in state]
    del theta
    target_vy = target_descent_velocity(y, mass)
    available_thrust = max_available_thrust(max(mass, DRY_MASS), SIMULATION_DT)
    available_accel = available_thrust / max(mass, DRY_MASS)
    max_net_accel = max(0.0, available_accel - G)

    desired_ay = float(np.clip(
        2.0 * (target_vy - vy),
        -G + 0.5,
        max_net_accel,
    ))
    if vy < target_vy:
        # Enforce the kinematic deceleration needed to reach the speed envelope.
        stopping_distance = max(5.0, float(y) - 5.0)
        required_deceleration = max(
            0.0, (vy * vy - target_vy * target_vy) / (2.0 * stopping_distance)
        )
        desired_ay = max(desired_ay, min(max_net_accel, required_deceleration))
    desired_ax = terminal_lateral_acceleration(x, vx)

    # Apply the same vertical-priority lateral-demand envelope used by the
    # terminal controller. Large downrange error must not force the backup
    # law to spend its entire thrust vector on lateral acceleration.
    aero = get_aero_forces(vx, vy, y, float(state[STATE_THETA]), float(wind_estimate))
    mass_safe = max(float(mass), DRY_MASS)
    required_vertical = max(
        0.5, G + desired_ay - float(aero[1]) / mass_safe
    )
    required_horizontal = desired_ax - float(aero[0]) / mass_safe
    lateral_limit = math.tan(terminal_attitude_tilt_limit(y)) * required_vertical
    required_horizontal = float(np.clip(
        required_horizontal, -lateral_limit, lateral_limit
    ))
    desired_ax = required_horizontal + float(aero[0]) / mass_safe
    return allocate_rate_limited_thrust(
        state, desired_ax, desired_ay, wind_estimate, control_period_s
    )


def update_wind(wind_x: float, dt: float, rng: np.random.Generator) -> float:
    """Ornstein-Uhlenbeck gust model with WIND_STD stationary standard deviation."""
    tau = WIND_CORRELATION_TIME
    decay = math.exp(-dt / tau)
    innovation_std = WIND_STD * math.sqrt(max(0.0, 1.0 - decay * decay))
    return decay * wind_x + innovation_std * float(rng.normal())


class DelayedWindEstimator:
    """Delayed, noisy and low-pass-filtered wind measurement model.

    The plant wind is used only to synthesize a sensor measurement. Guidance
    receives the filtered estimate, not the simulator's hidden wind state.
    Sensor noise, delay and filter time constant are configurable and recorded
    as simulation assumptions rather than claimed hardware specifications.
    """

    def __init__(
        self,
        measurement_std: float = WIND_SENSOR_STD,
        delay_s: float = WIND_SENSOR_DELAY,
        filter_time_constant_s: float = 1.0,
    ) -> None:
        if measurement_std < 0.0 or delay_s < 0.0 or filter_time_constant_s <= 0.0:
            raise ValueError("Wind estimator noise/delay must be non-negative and filter time constant positive.")
        self.measurement_std = float(measurement_std)
        self.delay_s = float(delay_s)
        self.filter_time_constant_s = float(filter_time_constant_s)
        self.history: deque[tuple[float, float]] = deque()
        self.estimate = 0.0
        self.last_update_time: Optional[float] = None

    def observe(
        self,
        time_s: float,
        true_wind_x: float,
        rng: np.random.Generator,
    ) -> float:
        """Return the latest delayed sensor estimate at the requested time."""
        now = float(time_s)
        if not math.isfinite(now) or not math.isfinite(float(true_wind_x)):
            raise ValueError("Wind measurement inputs must be finite.")
        measurement = float(true_wind_x) + float(rng.normal(0.0, self.measurement_std))
        self.history.append((now, measurement))
        delayed_time = now - self.delay_s
        while len(self.history) > 1 and self.history[1][0] <= delayed_time:
            self.history.popleft()

        if self.history and self.history[0][0] <= delayed_time:
            raw_measurement = self.history[0][1]
            dt = (
                SIMULATION_DT if self.last_update_time is None
                else max(0.0, now - self.last_update_time)
            )
            alpha = 1.0 - math.exp(-dt / self.filter_time_constant_s)
            self.estimate += alpha * (raw_measurement - self.estimate)
        self.last_update_time = now
        return float(self.estimate)


def run_single_simulation(
    rng: np.random.Generator, keep_trajectory: bool = False
) -> SimulationResult:
    """Run one stochastic landing trial."""
    # Small variations in the entry state make the Monte Carlo study meaningful.
    x = 4_000.0 + float(rng.normal(0.0, 50.0))
    y = 25_000.0 + float(rng.normal(0.0, 50.0))
    vx = -140.0 + float(rng.normal(0.0, 2.0))
    vy = -90.0 + float(rng.normal(0.0, 2.0))

    total_fuel = MAIN_FUEL_START + RESERVE_FUEL_START
    mass = DRY_MASS + total_fuel
    state = np.array([x, y, vx, vy, mass, math.pi / 2.0], dtype=float)

    from gfold_mpc import GfoldInspiredMPC

    controller = GfoldInspiredMPC()
    ignited = False
    throttle_command = 0.0
    tilt_command = 0.0
    next_mpc_update = 0.0
    wind_x = float(rng.normal(0.0, WIND_STD))
    wind_estimator = DelayedWindEstimator()
    wind_estimate = 0.0
    optimizer_failures = 0
    elapsed = 0.0
    # Include the exact initial state so ensemble trajectories share a common start.
    history: list[np.ndarray] = [state.copy()] if keep_trajectory else []

    while state[STATE_Y] > 0.0 and elapsed < MAX_FLIGHT_TIME:
        # Guidance receives only a delayed, noisy and filtered wind estimate.
        wind_estimate = wind_estimator.observe(elapsed, wind_x, rng)

        # Noisy navigation solution available to the guidance computer.
        observed = state.copy()
        observed[STATE_X] += float(rng.normal(0.0, SENSOR_POSITION_STD))
        observed[STATE_Y] += float(rng.normal(0.0, SENSOR_POSITION_STD))
        observed[STATE_VX] += float(rng.normal(0.0, SENSOR_VELOCITY_STD))
        observed[STATE_VY] += float(rng.normal(0.0, SENSOR_VELOCITY_STD))

        if not ignited:
            t_go = estimate_ballistic_time_to_go(
                observed[STATE_Y], observed[STATE_VY]
            )
            projected_downrange_miss = (
                observed[STATE_X] + observed[STATE_VX] * t_go
            )
            # Engage powered MPC early if aerodynamic steering alone cannot
            # reasonably recover the predicted horizontal impact point.
            lateral_trigger = abs(projected_downrange_miss) > 1_500.0
            vertical_trigger = observed[STATE_Y] <= ignition_threshold(observed)
            if lateral_trigger or vertical_trigger:
                ignited = True
                next_mpc_update = elapsed

        if not ignited:
            throttle_command = 0.0
            tilt_command = coast_guidance(observed)
        elif observed[STATE_Y] <= TERMINAL_CONTROL_ALTITUDE:
            throttle_command, tilt_command = terminal_landing_controller(
                observed, wind_estimate, SIMULATION_DT
            )
        elif elapsed + 1e-9 >= next_mpc_update:
            control_period = mpc_update_interval_for_altitude(observed[STATE_Y])
            estimated_tgo = estimate_ballistic_time_to_go(
                float(observed[STATE_Y]), float(observed[STATE_VY])
            )
            control_period = min(
                control_period,
                max(SIMULATION_DT, 0.25 * estimated_tgo),
            )
            throttle_command, tilt_command = controller.solve(
                observed, wind_estimate, elapsed, control_period
            )
            if not controller.last_success:
                optimizer_failures += 1
            next_mpc_update = elapsed + control_period
        else:
            # The SOCP chooses thrust acceleration. Convert the held first
            # acceleration segment back into throttle using the current mass
            # at every plant step; do not hold a stale throttle fraction.
            throttle_command, tilt_command = controller.track_command(
                observed, wind_estimate
            )

        wind_x = update_wind(wind_x, SIMULATION_DT, rng)
        previous_state = state.copy()
        state = integrate_state(
            state,
            throttle_command,
            tilt_command,
            SIMULATION_DT,
            wind_x,
        )
        elapsed += SIMULATION_DT

        # Interpolate the final state to the y=0 crossing before storing it.
        if state[STATE_Y] <= 0.0:
            y_before = previous_state[STATE_Y]
            y_after = state[STATE_Y]
            denominator = y_before - y_after
            fraction = 1.0 if abs(denominator) < 1e-12 else y_before / denominator
            fraction = float(np.clip(fraction, 0.0, 1.0))
            state = previous_state + fraction * (state - previous_state)
            state[STATE_Y] = 0.0
            elapsed -= (1.0 - fraction) * SIMULATION_DT
            if keep_trajectory:
                history.append(state.copy())
            break

        if keep_trajectory:
            history.append(state.copy())

    landed = state[STATE_Y] <= 0.0
    landing_x = float(state[STATE_X])
    landing_vx = float(state[STATE_VX])
    landing_vy = float(state[STATE_VY])
    fuel_remaining = max(0.0, float(state[STATE_M]) - DRY_MASS)
    success = bool(
        landed
        and abs(landing_x) < LANDING_X_TOL
        and abs(landing_vx) < LANDING_VX_TOL
        and abs(landing_vy) < LANDING_VY_TOL
        and abs(math.degrees(state[STATE_THETA] - math.pi / 2.0)) < LANDING_TILT_TOL_DEG
    )

    trajectory_array = np.asarray(history) if keep_trajectory else None
    return SimulationResult(
        initial_x=float(x),
        initial_y=float(y),
        initial_vx=float(vx),
        initial_vy=float(vy),
        landing_x=landing_x,
        landing_vx=landing_vx,
        landing_vy=landing_vy,
        landing_theta=float(state[STATE_THETA]),
        fuel_remaining=fuel_remaining,
        flight_time=elapsed,
        final_altitude=float(max(0.0, state[STATE_Y])),
        landed=landed,
        success=success,
        optimizer_failures=optimizer_failures,
        optimizer_solve_count=controller.solve_count,
        optimizer_successful_solves=controller.successful_solves,
        optimizer_total_nfev=controller.total_nfev,
        optimizer_total_nit=controller.total_nit,
        optimizer_status_counts=dict(controller.status_counts),
        optimizer_finite_candidates=controller.finite_candidate_count,
        optimizer_fallback_count=controller.fallback_count,
        optimizer_invalid_candidates=controller.invalid_candidate_count,
        conic_solver_calls=controller.conic_solve_count,
        conic_solver_optimal_calls=controller.conic_optimal_count,
        conic_solver_failure_calls=controller.conic_failure_count,
        conic_solver_status_counts=controller.conic_status_counts.copy(),
        recovery_mpc_plan_calls=controller.recovery_plan_calls,
        recovery_mpc_finite_candidates=controller.recovery_finite_candidates,
        recovery_mpc_invalid_candidates=controller.recovery_invalid_candidates,
        trajectory=trajectory_array,
    )


def run_monte_carlo(
    runs: int, seed: int, keep_first_trajectory: bool = False
) -> list[SimulationResult]:
    if runs < 1:
        raise ValueError("The number of Monte Carlo runs must be at least 1.")
    rng = np.random.default_rng(seed)
    results: list[SimulationResult] = []
    for i in range(runs):
        result = run_single_simulation(rng, keep_trajectory=(keep_first_trajectory and i == 0))
        results.append(result)
        print(
            f"Run {i + 1:>4}/{runs}: offset={result.landing_x:>9.2f} m, "
            f"Vx={result.landing_vx:>8.2f} m/s, Vy={result.landing_vy:>8.2f} m/s, "
            f"fuel left={result.fuel_remaining:>8.1f} kg, "
            f"altitude={result.final_altitude:>7.2f} m, "
            f"success={'YES' if result.success else 'NO'}"
        )
    return results


def save_results_csv(results: list[SimulationResult], filename: Path) -> None:
    with filename.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "run",
                "landing_offset_m",
                "touchdown_vx_m_s",
                "touchdown_vy_m_s",
                "fuel_remaining_kg",
                "flight_time_s",
                "final_altitude_m",
                "landed",
                "success",
                "optimizer_nonconvergence_flags",
            ]
        )
        for i, result in enumerate(results, start=1):
            writer.writerow(
                [
                    i,
                    result.landing_x,
                    result.landing_vx,
                    result.landing_vy,
                    result.fuel_remaining,
                    result.flight_time,
                    result.final_altitude,
                    int(result.landed),
                    int(result.success),
                    result.optimizer_failures,
                ]
            )


def print_summary(results: list[SimulationResult]) -> None:
    offsets = np.abs([r.landing_x for r in results])
    vxs = np.abs([r.landing_vx for r in results])
    vys = np.abs([r.landing_vy for r in results])
    fuel = np.array([r.fuel_remaining for r in results])
    success_count = sum(r.success for r in results)
    failure_count = len(results) - success_count
    optimizer_failures = sum(r.optimizer_failures for r in results)

    print("\n" + "=" * 58)
    print(f"KATA-MPC MONTE CARLO SUMMARY (N={len(results)})")
    print("Success criteria: |x| < 2 m, |Vx| < 3 m/s, |Vy| < 5 m/s")
    print("=" * 58)
    print(f"Mission success probability : {100.0 * success_count / len(results):.2f}%")
    print(f"Mean absolute landing offset: {np.mean(offsets):.3f} m")
    print(f"Mean |touchdown Vx|         : {np.mean(vxs):.3f} m/s")
    print(f"Mean |touchdown Vy|         : {np.mean(vys):.3f} m/s")
    print(f"Mean remaining propellant   : {np.mean(fuel):.1f} kg")
    print(f"Unique failed landings      : {failure_count}")
    print(f"MPC optimizer non-convergence flags: {optimizer_failures}")
    print("=" * 58)


def make_plots(results: list[SimulationResult], output_file: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Matplotlib is required for plotting. Install it with: python -m pip install matplotlib"
        ) from exc

    offsets = np.abs([r.landing_x for r in results])
    vxs = np.abs([r.landing_vx for r in results])
    vys = np.abs([r.landing_vy for r in results])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].hist(offsets, bins=25)
    axes[0].axvline(LANDING_X_TOL, linestyle="--", label="2 m limit")
    axes[0].set_title("Absolute landing offset")
    axes[0].set_xlabel("m")
    axes[0].legend()

    axes[1].hist(vys, bins=25)
    axes[1].axvline(LANDING_VY_TOL, linestyle="--", label="5 m/s limit")
    axes[1].set_title("Absolute vertical touchdown velocity")
    axes[1].set_xlabel("m/s")
    axes[1].legend()

    axes[2].hist(vxs, bins=25)
    axes[2].axvline(LANDING_VX_TOL, linestyle="--", label="3 m/s limit")
    axes[2].set_title("Absolute horizontal touchdown velocity")
    axes[2].set_xlabel("m/s")
    axes[2].legend()

    fig.suptitle("KATA-MPC Monte Carlo landing distributions")
    fig.tight_layout()
    fig.savefig(output_file, dpi=180)
    print(f"Saved histogram figure: {output_file.resolve()}")

    first_trajectory = next((r.trajectory for r in results if r.trajectory is not None), None)
    if first_trajectory is not None and len(first_trajectory) > 0:
        trajectory_fig, trajectory_ax = plt.subplots(figsize=(7, 7))
        trajectory_ax.plot(first_trajectory[:, STATE_X], first_trajectory[:, STATE_Y], label="Rocket path")
        trajectory_ax.scatter([0.0], [0.0], marker="x", s=90, label="Landing pad")
        trajectory_ax.set_xlabel("Downrange position x (m)")
        trajectory_ax.set_ylabel("Altitude y (m)")
        trajectory_ax.set_title("KATA-MPC first-run trajectory")
        trajectory_ax.grid(True)
        trajectory_ax.legend()
        trajectory_fig.tight_layout()
        trajectory_path = output_file.with_name("kata_mpc_first_trajectory.png")
        trajectory_fig.savefig(trajectory_path, dpi=180)
        print(f"Saved first-run trajectory: {trajectory_path.resolve()}")

    plt.show()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="KATA phased rocket recovery simulation with nonlinear MPC."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Monte Carlo run count (default: 1; increase after validating runtime and robustness).",
    )
    parser.add_argument(
        "--seed", type=int, default=20261206, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Do not display or save histograms."
    )
    parser.add_argument(
        "--csv", type=str, default="kata_mpc_results.csv", help="CSV output filename."
    )
    parser.add_argument(
        "--figure", type=str, default="kata_mpc_monte_carlo_results.png", help="Plot output filename."
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be a positive integer")

    print("KATA-MPC: phased guidance + nonlinear receding-horizon control")
    print(f"Monte Carlo runs: {args.runs}; seed: {args.seed}")
    print(
        f"MPC: {PREDICTION_STEPS * PREDICTION_DT:.1f} s horizon, "
        f"{PREDICTION_STEPS} prediction steps, {MPC_CONTROL_COUNT} control blocks; "
        "re-optimisation every 3.0 s above 5 km, 1.5 s from 1-5 km, "
        "and 1.0 s below 1 km"
    )
    print("Model: variable mass, altitude-dependent Isp/density, aerodynamics, wind, sensor noise")

    results = run_monte_carlo(
        args.runs, args.seed, keep_first_trajectory=not args.no_plot
    )
    print_summary(results)
    save_results_csv(results, Path(args.csv))
    print(f"Saved run data: {Path(args.csv).resolve()}")

    if not args.no_plot:
        make_plots(results, Path(args.figure))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
