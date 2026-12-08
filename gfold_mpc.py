"""G-FOLD-inspired 2-D successive-convexification powered-descent MPC.

The translational subproblem uses log mass z = ln(m), thrust acceleration
u = T/m, and an epigraph gamma >= ||u||_2. Minimising integral(gamma) is
equivalent to maximising terminal log mass when the epigraph is tight.
Thrust, pointing, dry-mass, and local attitude-slew constraints are represented
as convex constraints. Aerodynamic acceleration is frozen along a reference
trajectory and updated in successive-convexification iterations.

This is a research simulator implementation, not NASA/JPL G-FOLD source code.
It does not inherit the original algorithm's global-optimality proof because
the plant includes additional approximations, a rate-limited attitude state,
and sequentially updated aerodynamic terms.
"""

from __future__ import annotations

import math
from typing import Any

import cvxpy as cp
import numpy as np

import KATA_Base_Framework_MPC as kata


SOCP_INTERVAL_TARGET_S = 1.6
SOCP_MAX_INTERVALS = 64
SOCP_MIN_INTERVALS = 8
SCVX_ITERATIONS = 4
SCVX_SLEW_TOL_RAD = math.radians(0.75)
SCVX_AERO_CONVERGENCE_TOL_M_S2 = 1.0
SCVX_ACTUATOR_GAIN_TOL = 0.002
SCVX_MAX_SOLVER_ITERATIONS = 150
TIME_OF_FLIGHT_FACTORS = (2.35, 2.50, 2.65)
TERMINAL_VELOCITY_TARGET = -kata.TARGET_TOUCHDOWN_SPEED
TERMINAL_POSITION_TOL_M = 0.03
TERMINAL_VELOCITY_TOL_M_S = 0.03


def _angle_difference(a: float, b: float) -> float:
    """Smallest signed angular difference a-b."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _control_tilt(u: np.ndarray, fallback: float) -> float:
    """Thrust-vector angle measured from the local vertical."""
    if float(np.linalg.norm(u)) < 1e-5:
        return fallback
    return math.atan2(float(u[0]), float(u[1]))


class GfoldInspiredMPC:
    """Fuel-optimal receding-horizon SOCP with sequential aero linearisation."""

    def __init__(self) -> None:
        self.previous_controls: np.ndarray | None = None
        self.previous_midpoints: np.ndarray | None = None
        self.remaining_plan_time_s: float | None = None
        self.last_solve_time_s: float | None = None

        # The nonlinear receding-horizon controller is an independent recovery
        # planner. It is invoked only when the convex trajectory solve cannot
        # produce a physically admissible first action; it is not counted as an
        # accepted SOCP plan.
        self.recovery_mpc = kata.PoweredDescentMPC()
        self.recovery_command = np.array([0.0, 0.0], dtype=float)
        self.recovery_command_valid = False
        self.recovery_mode_active = False
        self.recovery_plan_calls = 0
        self.recovery_finite_candidates = 0
        self.recovery_invalid_candidates = 0

        # Names retained for compatibility with the Monte Carlo result schema.
        self.last_success = False
        self.active_acceleration = 0.0
        self.active_tilt_command = 0.0
        self.solve_count = 0
        self.successful_solves = 0
        self.total_nfev = 0
        self.total_nit = 0
        self.status_counts: dict[str, int] = {}
        self.conic_solve_count = 0
        self.conic_optimal_count = 0
        self.conic_failure_count = 0
        self.conic_status_counts: dict[str, int] = {}
        self.finite_candidate_count = 0
        self.fallback_count = 0
        self.invalid_candidate_count = 0

        self.last_objective = float("nan")
        self.last_terminal_position_error_m = float("nan")
        self.last_terminal_velocity_error_m_s = float("nan")
        self.last_selected_time_of_flight_s = float("nan")

    @staticmethod
    def _grid(time_of_flight_s: float, control_period_s: float) -> tuple[np.ndarray, np.ndarray]:
        tf = float(time_of_flight_s)
        if not math.isfinite(tf) or tf <= 0.25:
            raise ValueError("Time of flight must be finite and greater than 0.25 s.")
        n = int(np.clip(math.ceil(tf / SOCP_INTERVAL_TARGET_S), SOCP_MIN_INTERVALS, SOCP_MAX_INTERVALS))
        first_dt = min(max(0.05, float(control_period_s)), 0.45 * tf)
        remaining = tf - first_dt
        if remaining <= 0.0:
            raise ValueError("Control interval leaves no prediction horizon.")
        dt = np.full(n, remaining / (n - 1), dtype=float)
        dt[0] = first_dt
        midpoints = np.cumsum(dt) - 0.5 * dt
        return dt, midpoints

    def _warm_start(
        self, midpoints: np.ndarray, elapsed_since_last_s: float
    ) -> np.ndarray:
        n = len(midpoints)
        if self.previous_controls is None or self.previous_midpoints is None:
            return np.zeros((2, n), dtype=float)
        old_t = self.previous_midpoints
        old_u = self.previous_controls
        query = np.asarray(midpoints, dtype=float) + max(0.0, elapsed_since_last_s)
        return np.vstack([
            np.interp(query, old_t, old_u[0], left=old_u[0, 0], right=old_u[0, -1]),
            np.interp(query, old_t, old_u[1], left=old_u[1, 0], right=old_u[1, -1]),
        ])

    @staticmethod
    def _initial_reference_controls(
        state0: np.ndarray,
        dt: np.ndarray,
        wind_estimate: float,
    ) -> np.ndarray:
        """Create a non-ballistic, coast-to-brake reference for the first SCvx pass.

        A zero-control warm start can cross the ground long before the chosen
        terminal time. The old aerodynamic linearisation then continued along
        that ground-clamped, physically meaningless trajectory and often made
        the powered-descent SOCP infeasible. This seed is a quintic Hermite
        path matching the current position/velocity, a thrust-free initial
        acceleration, and a gentle terminal acceleration. Aerodynamic
        acceleration and log-mass consumption are iterated along that path.
        It is only an SCvx initial reference; the optimiser still enforces and
        validates its own dynamics and constraints.
        """
        steps = np.asarray(dt, dtype=float)
        n = len(steps)
        total_time = float(np.sum(steps))
        if n < 2 or not math.isfinite(total_time) or total_time <= 0.0:
            raise ValueError("Initial reference grid must contain at least two positive intervals.")

        times = np.cumsum(steps) - 0.5 * steps
        position0 = np.asarray(state0[:2], dtype=float)
        velocity0 = np.asarray(state0[2:4], dtype=float)
        position_f = np.zeros(2, dtype=float)
        velocity_f = np.array([0.0, TERMINAL_VELOCITY_TARGET], dtype=float)
        acceleration0 = np.array([0.0, -kata.G], dtype=float)
        acceleration_f = np.zeros(2, dtype=float)

        # p(t) = c0 + c1*t + ... + c5*t^5, satisfying endpoint p, v and a.
        coefficients = np.zeros((2, 6), dtype=float)
        coefficients[:, 0] = position0
        coefficients[:, 1] = velocity0
        coefficients[:, 2] = 0.5 * acceleration0
        t = total_time
        boundary_matrix = np.array([
            [t**3, t**4, t**5],
            [3.0*t**2, 4.0*t**3, 5.0*t**4],
            [6.0*t, 12.0*t**2, 20.0*t**3],
        ], dtype=float)
        for axis in range(2):
            rhs = np.array([
                position_f[axis] - (
                    coefficients[axis, 0]
                    + coefficients[axis, 1] * t
                    + coefficients[axis, 2] * t**2
                ),
                velocity_f[axis] - (
                    coefficients[axis, 1]
                    + 2.0 * coefficients[axis, 2] * t
                ),
                acceleration_f[axis] - 2.0 * coefficients[axis, 2],
            ], dtype=float)
            coefficients[axis, 3:] = np.linalg.solve(boundary_matrix, rhs)

        reference_position = sum(
            coefficients[:, power, None] * times**power
            for power in range(6)
        )
        reference_velocity = sum(
            power * coefficients[:, power, None] * times**(power - 1)
            for power in range(1, 6)
        )
        reference_acceleration = sum(
            power * (power - 1) * coefficients[:, power, None] * times**(power - 2)
            for power in range(2, 6)
        )

        gravity = np.array([0.0, -kata.G], dtype=float)
        mass0 = max(float(state0[kata.STATE_M]), kata.DRY_MASS)
        masses = np.full(n, mass0, dtype=float)
        controls = reference_acceleration - gravity[:, None]

        # Iterate drag/lift and mass using the prescribed reference kinematics.
        # The plant and guidance share the same aerodynamic force model.
        for _ in range(8):
            aero = np.zeros((2, n), dtype=float)
            for k in range(n):
                norm = float(np.linalg.norm(controls[:, k]))
                theta_ref = (
                    math.atan2(float(controls[1, k]), float(controls[0, k]))
                    if norm > 1e-5 else float(state0[kata.STATE_THETA])
                )
                force = kata.get_aero_forces(
                    float(reference_velocity[0, k]),
                    float(reference_velocity[1, k]),
                    max(0.0, float(reference_position[1, k])),
                    theta_ref,
                    float(wind_estimate),
                )
                aero[:, k] = force / max(float(masses[k]), kata.DRY_MASS)

            updated_controls = reference_acceleration - gravity[:, None] - aero
            norms = np.linalg.norm(updated_controls, axis=0)
            mass_profile = np.empty(n, dtype=float)
            mass_profile[0] = mass0
            for k in range(1, n):
                mass_profile[k] = mass_profile[k - 1] * math.exp(
                    -float(steps[k - 1]) * float(norms[k - 1])
                    / (kata.ISP_SEA * kata.G0)
                )
            if not np.all(np.isfinite(updated_controls)) or not np.all(np.isfinite(mass_profile)):
                raise ValueError("Initial SCvx reference became non-finite.")
            controls = updated_controls
            masses = np.maximum(kata.DRY_MASS, mass_profile)

        return controls

    @staticmethod
    def _reference_directions(
        controls: np.ndarray, current_theta: float
    ) -> list[np.ndarray]:
        current = np.array([math.cos(current_theta), math.sin(current_theta)], dtype=float)
        directions: list[np.ndarray] = []
        previous = current
        for k in range(controls.shape[1]):
            u = controls[:, k]
            norm = float(np.linalg.norm(u))
            if norm > 1e-5:
                previous = u / norm
            directions.append(previous.copy())
        return directions

    @staticmethod
    def _reference_aerodynamics(
        state0: np.ndarray,
        controls: np.ndarray,
        dt: np.ndarray,
        wind_estimate: float,
        first_stage_gain: float = 1.0,
    ) -> np.ndarray:
        """Freeze aerodynamic acceleration along the current SCvx reference."""
        n = len(dt)
        aero_accel = np.zeros((2, n), dtype=float)
        x, y, vx, vy, mass, theta = [float(value) for value in state0]
        c = kata.ISP_SEA * kata.G0
        for k in range(n):
            y_for_aero = max(0.0, y)
            u = controls[:, k]
            if float(np.linalg.norm(u)) > 1e-5:
                theta_ref = math.atan2(float(u[1]), float(u[0]))
            else:
                theta_ref = theta
            force = kata.get_aero_forces(
                vx, vy, y_for_aero, theta_ref, float(wind_estimate)
            )
            aero_accel[:, k] = force / max(mass, kata.DRY_MASS)
            acceleration = u + aero_accel[:, k] + np.array([0.0, -kata.G])
            step = float(dt[k])
            x_next = x + step * vx + 0.5 * step * step * acceleration[0]
            y_next = y + step * vy + 0.5 * step * step * acceleration[1]
            vx_next = vx + step * acceleration[0]
            vy_next = vy + step * acceleration[1]
            actuator_gain = first_stage_gain if k == 0 else 1.0
            physical_acceleration = float(np.linalg.norm(u)) / max(actuator_gain, 1e-6)
            mass_next = mass * math.exp(-step * physical_acceleration / c)
            x, y, vx, vy, mass = x_next, max(0.0, y_next), vx_next, vy_next, max(kata.DRY_MASS, mass_next)
            theta = theta_ref
        return aero_accel

    @staticmethod
    def _build_solve(
        state0: np.ndarray,
        dt: np.ndarray,
        aero_accel: np.ndarray,
        reference_controls: np.ndarray,
        first_stage_gain: float = 1.0,
    ) -> tuple[cp.Problem, dict[str, Any]]:
        n = len(dt)
        mass0 = max(float(state0[kata.STATE_M]), kata.DRY_MASS)
        z0 = math.log(mass0)
        z_dry = math.log(kata.DRY_MASS)
        z_reserve = math.log(kata.DRY_MASS + kata.RESERVE_FUEL_START)
        current_theta = float(state0[kata.STATE_THETA])
        first_stage_gain = float(first_stage_gain)
        if not math.isfinite(first_stage_gain) or not 0.0 < first_stage_gain <= 1.0:
            raise ValueError("First-stage actuator gain must lie in (0, 1].")
        ref_dirs = GfoldInspiredMPC._reference_directions(reference_controls, current_theta)

        r = cp.Variable((2, n + 1))
        v = cp.Variable((2, n + 1))
        z = cp.Variable(n + 1)
        u = cp.Variable((2, n))
        gamma = cp.Variable(n, nonneg=True)
        reserve_shortfall = cp.Variable(nonneg=True)

        constraints: list[Any] = [
            r[:, 0] == np.asarray(state0[:2], dtype=float),
            v[:, 0] == np.asarray(state0[2:4], dtype=float),
            z[0] == z0,
            z >= z_dry,
            z <= z0,
            r[1, :] >= 0.0,
        ]

        g_vec = np.array([0.0, -kata.G], dtype=float)
        dt = np.asarray(dt, dtype=float)
        thrust_slope = kata.F_MAX / mass0
        max_tilt = math.tan(kata.MAX_TILT)
        rate = kata.MAX_GIMBAL_RATE

        for k in range(n):
            h = float(dt[k])
            actuator_gain = first_stage_gain if k == 0 else 1.0
            acceleration = u[:, k] + g_vec + np.asarray(aero_accel[:, k], dtype=float)
            constraints += [
                r[:, k + 1] == r[:, k] + h * v[:, k] + 0.5 * h * h * acceleration,
                v[:, k + 1] == v[:, k] + h * acceleration,
                z[k + 1] == z[k] - h * gamma[k] / (
                    actuator_gain * kata.ISP_SEA * kata.G0
                ),
                cp.norm(u[:, k], 2) <= gamma[k],
                # u[0] is the first-stage time-averaged acceleration vector.
                # Divide by the actuator gain to recover actual thrust acceleration.
                gamma[k] <= actuator_gain * kata.TARGET_MAX_G * kata.G,
                # Tangent lower bound of exp(-z): conservative physical thrust cap.
                gamma[k] <= actuator_gain * thrust_slope * (1.0 + z0 - z[k]),
                # Two-dimensional thrust cone: upward thrust within +/- MAX_TILT.
                u[1, k] >= 0.0,
                u[0, k] <= max_tilt * u[1, k],
                -u[0, k] <= max_tilt * u[1, k],
            ]

            if k == 0:
                # The first control is an average thrust vector over the actual
                # actuator response, not the instantaneous commanded direction.
                max_positive_tilt_vector = kata.gimbal_average_thrust_vector(
                    current_theta,
                    math.pi / 2.0 - kata.MAX_TILT,
                    h,
                )
                max_negative_tilt_vector = kata.gimbal_average_thrust_vector(
                    current_theta,
                    math.pi / 2.0 + kata.MAX_TILT,
                    h,
                )
                positive_ray = max_positive_tilt_vector / max(
                    float(np.linalg.norm(max_positive_tilt_vector)), 1e-9
                )
                negative_ray = max_negative_tilt_vector / max(
                    float(np.linalg.norm(max_negative_tilt_vector)), 1e-9
                )
                constraints += [
                    positive_ray[0] * u[1, k] - positive_ray[1] * u[0, k] >= 0.0,
                    negative_ray[0] * u[1, k] - negative_ray[1] * u[0, k] <= 0.0,
                ]
            else:
                active_reference_indices = [
                    j for j in range(k)
                    if float(np.linalg.norm(reference_controls[:, j])) > 1e-5
                ]
                if not active_reference_indices:
                    centre = np.array([math.cos(current_theta), math.sin(current_theta)])
                    midpoint_separation = float(np.sum(dt[:k])) + 0.5 * h
                else:
                    last_active = active_reference_indices[-1]
                    centre = ref_dirs[last_active]
                    midpoint_separation = (
                        0.5 * float(dt[last_active])
                        + float(np.sum(dt[last_active + 1:k]))
                        + 0.5 * h
                    )
                # Future intervals retain a direction-rate approximation; the
                # first interval is constrained by the plant's exact averaged response.
                delta = float(np.clip(
                    rate * midpoint_separation,
                    math.radians(0.25),
                    math.radians(85.0),
                ))
                perpendicular = np.array([-centre[1], centre[0]])
                along = centre[0] * u[0, k] + centre[1] * u[1, k]
                across = perpendicular[0] * u[0, k] + perpendicular[1] * u[1, k]
                constraints += [
                    along >= 0.0,
                    cp.abs(across) <= math.tan(delta) * along,
                ]

        # Fixed-time pinpoint terminal boundary conditions (G-FOLD architecture).
        constraints += [
            r[:, n] == np.array([0.0, 0.0]),
            v[:, n] == np.array([0.0, TERMINAL_VELOCITY_TARGET]),
            reserve_shortfall >= z_reserve - z[n],
        ]

        stage_gains = np.ones(n, dtype=float)
        stage_gains[0] = first_stage_gain
        impulse_cost = cp.sum(cp.multiply(dt, gamma / stage_gains))
        smoothness_cost = 0.015 * cp.sum_squares(
            (u[:, 1:] - u[:, :-1]) / (kata.TARGET_MAX_G * kata.G)
        )
        reserve_cost = 3.0 * reserve_shortfall
        problem = cp.Problem(cp.Minimize(impulse_cost + smoothness_cost + reserve_cost), constraints)
        variables = {
            "r": r, "v": v, "z": z, "u": u, "gamma": gamma,
            "reserve_shortfall": reserve_shortfall,
        }
        return problem, variables

    @staticmethod
    def _slew_is_consistent(
        controls: np.ndarray,
        current_theta: float,
        dt: np.ndarray,
    ) -> bool:
        current_tilt = math.pi / 2.0 - current_theta
        previous_tilt = current_tilt
        previous_active_duration: float | None = None
        coast_duration = 0.0
        for k in range(controls.shape[1]):
            u = controls[:, k]
            if float(np.linalg.norm(u)) < 1e-4:
                # The attitude actuator may pre-position while thrust is zero.
                coast_duration += float(dt[k])
                continue
            tilt = _control_tilt(u, previous_tilt)
            if previous_active_duration is None:
                midpoint_separation = coast_duration + 0.5 * float(dt[k])
            else:
                midpoint_separation = (
                    0.5 * previous_active_duration
                    + coast_duration
                    + 0.5 * float(dt[k])
                )
            allowed = kata.MAX_GIMBAL_RATE * midpoint_separation
            if abs(_angle_difference(tilt, previous_tilt)) > allowed + SCVX_SLEW_TOL_RAD:
                return False
            previous_tilt = tilt
            previous_active_duration = float(dt[k])
            coast_duration = 0.0
        return True

    def _solve_fixed_time(
        self,
        state0: np.ndarray,
        wind_estimate: float,
        time_of_flight_s: float,
        control_period_s: float,
        elapsed_since_last_s: float,
    ) -> dict[str, Any] | None:
        dt, midpoints = self._grid(time_of_flight_s, control_period_s)
        if self.previous_controls is None or self.previous_midpoints is None:
            reference_controls = self._initial_reference_controls(
                state0, dt, wind_estimate
            )
        else:
            reference_controls = self._warm_start(midpoints, elapsed_since_last_s)
        last_solution: dict[str, Any] | None = None
        converged = False

        first_stage_gain = 1.0
        for scvx_iteration in range(1, SCVX_ITERATIONS + 1):
            aero = self._reference_aerodynamics(
                state0, reference_controls, dt, wind_estimate, first_stage_gain
            )
            problem, variables = self._build_solve(
                state0, dt, aero, reference_controls, first_stage_gain
            )
            self.conic_solve_count += 1
            try:
                variables["u"].value = reference_controls
                problem.solve(
                    solver=cp.CLARABEL,
                    warm_start=True,
                    max_iter=SCVX_MAX_SOLVER_ITERATIONS,
                    tol_gap_abs=1e-6,
                    tol_feas=1e-6,
                    tol_gap_rel=1e-6,
                    verbose=False,
                )
            except Exception as exc:
                self.conic_failure_count += 1
                key = f"exception:{type(exc).__name__}"
                self.conic_status_counts[key] = self.conic_status_counts.get(key, 0) + 1
                return None

            status = str(problem.status)
            self.conic_status_counts[status] = self.conic_status_counts.get(status, 0) + 1
            if status != cp.OPTIMAL:
                self.conic_failure_count += 1
                key = f"candidate-reject:conic-{status}:tf={time_of_flight_s:.2f}:scvx={scvx_iteration}"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            self.conic_optimal_count += 1
            nit = int(getattr(problem.solver_stats, "num_iters", 0) or 0)
            self.total_nit += nit

            controls = np.asarray(variables["u"].value, dtype=float)
            gamma = np.asarray(variables["gamma"].value, dtype=float).reshape(-1)
            z_values = np.asarray(variables["z"].value, dtype=float).reshape(-1)
            r_values = np.asarray(variables["r"].value, dtype=float)
            v_values = np.asarray(variables["v"].value, dtype=float)
            objective = float(problem.value)

            if (
                controls.shape != (2, len(dt))
                or not np.all(np.isfinite(controls))
                or not np.all(np.isfinite(gamma))
                or not np.all(np.isfinite(z_values))
                or not np.all(np.isfinite(r_values))
                or not np.all(np.isfinite(v_values))
                or not math.isfinite(objective)
            ):
                key = "candidate-reject:non-finite-solver-output"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None

            control_norms = np.linalg.norm(controls, axis=0)
            physical_control_norms = control_norms.copy()
            physical_control_norms[0] /= first_stage_gain
            if np.min(z_values) < math.log(kata.DRY_MASS) - 1e-6:
                key = "candidate-reject:dry-mass"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            if np.max(control_norms - gamma) > 1e-4:
                key = "candidate-reject:epigraph-lower"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            # A positive epigraph slack would overstate propellant consumption;
            # the fuel-optimal objective should make gamma = ||u|| numerically.
            if np.max(gamma - control_norms) > 1e-3:
                key = "candidate-reject:epigraph-tightness"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            if np.max(physical_control_norms - kata.TARGET_MAX_G * kata.G) > 1e-3:
                key = "candidate-reject:acceleration-cap"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            node_masses = np.exp(z_values[:-1])
            physical_thrust_limits = np.minimum(
                kata.TARGET_MAX_G * kata.G,
                kata.F_MAX / node_masses,
            )
            if np.max(physical_control_norms - physical_thrust_limits) > 1e-3:
                key = "candidate-reject:physical-thrust-cap"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            expected_z = math.log(max(float(state0[kata.STATE_M]), kata.DRY_MASS)) - (
                np.concatenate(([0.0], np.cumsum(dt * physical_control_norms)))
                / (kata.ISP_SEA * kata.G0)
            )
            if np.max(np.abs(z_values - expected_z)) > 2e-5:
                key = "candidate-reject:mass-flow"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            if np.min(r_values[1, :]) < -1e-4:
                key = "candidate-reject:ground-path"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            if np.min(controls[1, :]) < -1e-5:
                key = "candidate-reject:downward-thrust"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None
            if np.max(np.abs(controls[0, :]) - math.tan(kata.MAX_TILT) * controls[1, :]) > 1e-4:
                key = "candidate-reject:pointing-cone"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None

            terminal_position_error = float(np.linalg.norm(r_values[:, -1]))
            terminal_velocity_error = float(
                np.linalg.norm(v_values[:, -1] - np.array([0.0, TERMINAL_VELOCITY_TARGET]))
            )
            if (
                terminal_position_error > TERMINAL_POSITION_TOL_M
                or terminal_velocity_error > TERMINAL_VELOCITY_TOL_M_S
            ):
                key = "candidate-reject:terminal-residual"
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                return None

            updated_aero = self._reference_aerodynamics(
                state0, controls, dt, wind_estimate, first_stage_gain
            )
            aero_residual = float(np.max(
                np.linalg.norm(updated_aero - aero, axis=0)
            ))
            slew_consistent = self._slew_is_consistent(
                controls, float(state0[kata.STATE_THETA]), dt
            )
            first_control_norm = float(np.linalg.norm(controls[:, 0]))
            if first_control_norm < 1e-5:
                updated_gain = 1.0
            else:
                try:
                    _, updated_gain = kata.gimbal_target_for_average_direction(
                        float(state0[kata.STATE_THETA]),
                        math.atan2(float(controls[1, 0]), float(controls[0, 0])),
                        float(dt[0]),
                    )
                except ValueError:
                    key = "candidate-reject:first-stage-direction-unreachable"
                    self.status_counts[key] = self.status_counts.get(key, 0) + 1
                    return None
            actuator_gain_residual = abs(updated_gain - first_stage_gain)

            last_solution = {
                "controls": controls,
                "midpoints": midpoints,
                "dt": dt,
                "objective": objective,
                "z": z_values,
                "r": r_values,
                "v": v_values,
                "terminal_position_error": terminal_position_error,
                "terminal_velocity_error": terminal_velocity_error,
                "aero_reference_residual_m_s2": aero_residual,
                "first_stage_actuator_gain": float(first_stage_gain),
                "actuator_gain_residual": float(actuator_gain_residual),
                "successive_convexification_iterations": scvx_iteration,
                "time_of_flight": float(time_of_flight_s),
            }

            if (
                slew_consistent
                and aero_residual <= SCVX_AERO_CONVERGENCE_TOL_M_S2
                and actuator_gain_residual <= SCVX_ACTUATOR_GAIN_TOL
            ):
                converged = True
                return last_solution
            first_stage_gain = float(updated_gain)
            reference_controls = controls.copy()

        if last_solution is None:
            key = f"candidate-reject:no-feasible-scvx-iterate:tf={time_of_flight_s:.2f}"
            self.status_counts[key] = self.status_counts.get(key, 0) + 1
            return None
        if not converged:
            key = f"candidate-reject:scvx-not-converged:tf={time_of_flight_s:.2f}"
            self.status_counts[key] = self.status_counts.get(key, 0) + 1
            return None
        if not self._slew_is_consistent(
            last_solution["controls"], float(state0[kata.STATE_THETA]), dt
        ):
            key = "candidate-reject:final-slew-check"
            self.status_counts[key] = self.status_counts.get(key, 0) + 1
            return None
        return last_solution

    def _allocate_first_command(
        self,
        state: np.ndarray,
        controls: np.ndarray,
        first_interval_s: float,
    ) -> tuple[float, float, float, float]:
        first = controls[:, 0]
        theta_now = float(state[kata.STATE_THETA])
        coast_before_burn = float(np.linalg.norm(first)) < 1e-4

        if coast_before_burn:
            next_active = next(
                (controls[:, k] for k in range(1, controls.shape[1])
                 if float(np.linalg.norm(controls[:, k])) >= 1e-4),
                first,
            )
            desired_tilt = _control_tilt(
                next_active, math.pi / 2.0 - theta_now
            )
            theta_target = math.pi / 2.0 - float(np.clip(
                desired_tilt, -kata.MAX_TILT, kata.MAX_TILT
            ))
            return 0.0, float(math.pi / 2.0 - theta_target), 0.0, 1.0

        desired_average_angle = math.atan2(float(first[1]), float(first[0]))
        theta_target, actuator_gain = kata.gimbal_target_for_average_direction(
            theta_now, desired_average_angle, float(first_interval_s)
        )
        tilt_command = float(math.pi / 2.0 - theta_target)

        mass = max(float(state[kata.STATE_M]), kata.DRY_MASS)
        available_thrust = kata.max_available_thrust(mass, kata.SIMULATION_DT)
        available_acceleration = available_thrust / mass
        requested_acceleration = float(np.linalg.norm(first)) / actuator_gain
        if requested_acceleration > available_acceleration + 1e-3:
            raise RuntimeError(
                "First-stage actuator compensation exceeds the available physical thrust."
            )
        throttle = float(np.clip(
            requested_acceleration / max(available_acceleration, 1e-6),
            0.0,
            1.0,
        ))
        return throttle, tilt_command, requested_acceleration, actuator_gain

    def _run_recovery_mpc(
        self,
        state: np.ndarray,
        wind_estimate: float,
        control_period_s: float,
    ) -> tuple[float, float]:
        """Replan with nonlinear MPC after the SOCP has been rejected."""
        self.recovery_plan_calls += 1
        candidate_count_before = self.recovery_mpc.finite_candidate_count
        try:
            throttle, tilt = self.recovery_mpc.solve(
                state, float(wind_estimate)
            )
            generated_candidate = (
                self.recovery_mpc.finite_candidate_count > candidate_count_before
            )
            command = np.array([throttle, tilt], dtype=float)
            command_is_bounded = (
                command.shape == (2,)
                and bool(np.all(np.isfinite(command)))
                and 0.0 <= float(command[0]) <= 1.0
                and abs(float(command[1])) <= kata.MAX_TILT + 1e-9
            )
            if generated_candidate and command_is_bounded:
                self.recovery_command = command
                self.recovery_command_valid = True
                self.recovery_finite_candidates += 1
                self.status_counts["recovery-mpc:finite-candidate"] = (
                    self.status_counts.get("recovery-mpc:finite-candidate", 0) + 1
                )
                self.last_success = False
                return float(command[0]), float(command[1])
            self.recovery_invalid_candidates += 1
            self.status_counts["recovery-mpc:invalid-candidate"] = (
                self.status_counts.get("recovery-mpc:invalid-candidate", 0) + 1
            )
        except Exception as exc:
            self.recovery_invalid_candidates += 1
            message = (
                f"recovery-mpc:{type(exc).__name__}: {str(exc)[:100]}"
            )
            self.status_counts[message] = self.status_counts.get(message, 0) + 1

        self.recovery_command_valid = False
        self.last_success = False
        return kata.emergency_guidance_controller(
            state, float(wind_estimate), float(control_period_s)
        )

    def track_command(
        self,
        observed_state: np.ndarray,
        wind_estimate: float,
    ) -> tuple[float, float]:
        """Track the active acceleration plan while compensating for mass change.

        The optimiser's decision variable is thrust acceleration, not throttle
        fraction. Recompute throttle from current mass every simulation step so
        a held acceleration plan does not turn into an unintended thrust-
        acceleration ramp as propellant is consumed.
        """
        state = np.asarray(observed_state, dtype=float)
        if not self.last_success:
            if self.recovery_command_valid:
                return (
                    float(self.recovery_command[0]),
                    float(self.recovery_command[1]),
                )
            return kata.emergency_guidance_controller(
                state, float(wind_estimate), kata.SIMULATION_DT
            )
        mass = max(float(state[kata.STATE_M]), kata.DRY_MASS)
        available_thrust = kata.max_available_thrust(mass, kata.SIMULATION_DT)
        available_acceleration = available_thrust / mass
        throttle = float(np.clip(
            self.active_acceleration / max(available_acceleration, 1e-6),
            0.0,
            1.0,
        ))
        return throttle, self.active_tilt_command

    def solve(
        self,
        observed_state: np.ndarray,
        wind_estimate: float,
        current_time_s: float,
        control_period_s: float,
    ) -> tuple[float, float]:
        """Plan a fuel-efficient touchdown trajectory and apply its first segment."""
        self.solve_count += 1
        state = np.asarray(observed_state, dtype=float)
        now = float(current_time_s)
        period = max(kata.SIMULATION_DT, float(control_period_s))
        elapsed_since_last = (
            0.0 if self.last_solve_time_s is None
            else max(0.0, now - self.last_solve_time_s)
        )
        self.last_solve_time_s = now

        if self.recovery_mode_active:
            # Once the primary SOCP has failed, keep the flight in the explicit
            # nonlinear-MPC recovery mode. Do not repeatedly spend time solving
            # the same failing conic subproblem at every guidance update.
            self.fallback_count += 1
            self.status_counts["recovery-mode:replan"] = (
                self.status_counts.get("recovery-mode:replan", 0) + 1
            )
            self.last_success = False
            if state.shape == (6,) and np.all(np.isfinite(state)):
                return self._run_recovery_mpc(state, float(wind_estimate), period)
            safe_state = np.array(
                [0.0, 1000.0, 0.0, -10.0, kata.DRY_MASS + 1.0, math.pi / 2.0],
                dtype=float,
            )
            safe_wind = (
                float(wind_estimate) if math.isfinite(float(wind_estimate)) else 0.0
            )
            return kata.emergency_guidance_controller(
                safe_state, safe_wind, period
            )

        try:
            if state.shape != (6,) or not np.all(np.isfinite(state)):
                raise ValueError("Observed state must be a finite six-element vector.")
            if state[kata.STATE_M] <= kata.DRY_MASS:
                raise ValueError("Vehicle has reached dry mass.")
            ballistic_tgo = kata.estimate_ballistic_time_to_go(
                float(state[kata.STATE_Y]), float(state[kata.STATE_VY])
            )
            remaining = (
                None if self.remaining_plan_time_s is None
                else self.remaining_plan_time_s - elapsed_since_last
            )

            if remaining is not None and remaining > period + 0.25:
                candidate_times = [remaining]
            else:
                candidate_times = [
                    max(period + 0.5, factor * ballistic_tgo)
                    for factor in TIME_OF_FLIGHT_FACTORS
                ]

            candidates: list[dict[str, Any]] = []
            for tf in candidate_times:
                tf = float(min(kata.MAX_FLIGHT_TIME, tf))
                solution = self._solve_fixed_time(
                    state, float(wind_estimate), tf, period, elapsed_since_last
                )
                if solution is not None:
                    candidates.append(solution)

            # If the tracked time-to-go became infeasible after model mismatch,
            # reinitialise the time search around the current ballistic estimate.
            if not candidates and remaining is not None:
                for factor in TIME_OF_FLIGHT_FACTORS:
                    tf = float(min(
                        kata.MAX_FLIGHT_TIME,
                        max(period + 0.5, factor * ballistic_tgo),
                    ))
                    solution = self._solve_fixed_time(
                        state, float(wind_estimate), tf, period, elapsed_since_last
                    )
                    if solution is not None:
                        candidates.append(solution)

            if not candidates:
                raise RuntimeError("No feasible fixed-time G-FOLD-inspired SOCP solution.")

            selected = min(candidates, key=lambda item: item["objective"])
            controls = np.asarray(selected["controls"], dtype=float)
            command = self._allocate_first_command(
                state, controls, float(selected["dt"][0])
            )
            throttle_command, tilt_command, physical_acceleration, actuator_gain = command

            # Final command sanity check and plan bookkeeping.
            if (
                not all(math.isfinite(value) for value in command)
                or not 0.0 <= throttle_command <= 1.0
                or abs(tilt_command) > kata.MAX_TILT + 1e-9
                or not 0.0 < actuator_gain <= 1.0
            ):
                raise RuntimeError("SOCP command failed final actuator-bound validation.")

            self.previous_controls = controls.copy()
            self.previous_midpoints = np.asarray(selected["midpoints"], dtype=float).copy()
            self.active_acceleration = float(physical_acceleration)
            self.active_tilt_command = float(tilt_command)
            self.remaining_plan_time_s = float(selected["time_of_flight"])
            self.last_objective = float(selected["objective"])
            self.last_terminal_position_error_m = float(selected["terminal_position_error"])
            self.last_terminal_velocity_error_m_s = float(selected["terminal_velocity_error"])
            self.last_selected_time_of_flight_s = float(selected["time_of_flight"])
            self.last_success = True
            self.recovery_command_valid = False
            self.successful_solves += 1
            self.finite_candidate_count += 1
            self.status_counts["optimal"] = self.status_counts.get("optimal", 0) + 1
            return float(throttle_command), float(tilt_command)

        except Exception as exc:
            self.last_success = False
            self.fallback_count += 1
            self.invalid_candidate_count += 1
            message = f"SOCP-rejected: {type(exc).__name__}: {str(exc)[:120]}"
            self.status_counts[message] = self.status_counts.get(message, 0) + 1

            # Do not let one infeasible SOCP solve hand control to a purely
            # reactive law for the remainder of a multi-minute descent. Use the
            # repository's independent nonlinear MPC as a second planner. This
            # keeps the architecture receding-horizon and state-feedback based,
            # while retaining separate telemetry for SOCP rejection and
            # recovery-MPC candidate generation.
            if state.shape == (6,) and np.all(np.isfinite(state)):
                self.recovery_plan_calls += 1
                candidate_count_before = self.recovery_mpc.finite_candidate_count
                try:
                    recovery_throttle, recovery_tilt = self.recovery_mpc.solve(
                        state, float(wind_estimate)
                    )
                    generated_candidate = (
                        self.recovery_mpc.finite_candidate_count
                        > candidate_count_before
                    )
                    command = np.array(
                        [recovery_throttle, recovery_tilt], dtype=float
                    )
                    command_is_bounded = (
                        command.shape == (2,)
                        and bool(np.all(np.isfinite(command)))
                        and 0.0 <= float(command[0]) <= 1.0
                        and abs(float(command[1])) <= kata.MAX_TILT + 1e-9
                    )
                    if generated_candidate and command_is_bounded:
                        self.recovery_command = command
                        self.recovery_command_valid = True
                        self.recovery_finite_candidates += 1
                        self.status_counts["recovery-mpc:finite-candidate"] = (
                            self.status_counts.get("recovery-mpc:finite-candidate", 0) + 1
                        )
                        return float(command[0]), float(command[1])
                    self.recovery_invalid_candidates += 1
                except Exception as recovery_exc:
                    self.recovery_invalid_candidates += 1
                    recovery_message = (
                        f"recovery-mpc:{type(recovery_exc).__name__}: "
                        f"{str(recovery_exc)[:100]}"
                    )
                    self.status_counts[recovery_message] = (
                        self.status_counts.get(recovery_message, 0) + 1
                    )

            self.recovery_command_valid = False
            # Emergency feedback remains the last-resort safety path when
            # neither predictive planner produced a valid command.
            return kata.emergency_guidance_controller(
                state if state.shape == (6,) and np.all(np.isfinite(state)) else np.array(
                    [0.0, 1000.0, 0.0, -10.0, kata.DRY_MASS + 1.0, math.pi / 2.0]
                ),
                float(wind_estimate) if math.isfinite(float(wind_estimate)) else 0.0,
                period,
            )
