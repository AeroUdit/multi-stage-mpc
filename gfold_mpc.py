"""G-FOLD-inspired, receding-horizon powered-descent guidance.

This is an adaptation for KATA's 2-D point-mass model, not a reproduction of
flight-qualified G-FOLD. It uses the log-mass transformation, second-order-cone
thrust relaxation, thrust pointing cone, landing boundary conditions, and a
fuel-minimising objective. Aerodynamic acceleration is handled by a small
successive-convexification loop. The physical plant retains its rate-limited
thrust-axis state; the first command is closed-loop re-planned from measured
state at every guidance update.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np

import KATA_Base_Framework_MPC as kata


@dataclass
class GfoldSolution:
    throttle: float
    tilt: float
    flight_time_s: float
    predicted_states: np.ndarray
    thrust_acceleration: np.ndarray
    thrust_slack: np.ndarray
    solver_iterations: int
    objective: float
    terminal_position_error_m: float
    terminal_velocity_error_m_s: float
    max_slew_excess_rad: float


class GfoldPoweredDescentMPC:
    """Fuel-optimal SOCP guidance re-solved in receding-horizon fashion."""

    NODES = 36
    SCVX_ITERATIONS = 3
    SOLVER_MAX_ITER = 120
    GLIDESLOPE_DEG = 45.0
    TERMINAL_POSITION_TOL_M = 0.75
    TERMINAL_VELOCITY_TOL_M_S = 0.75
    CONSTRAINT_TOL = 2e-4
    SLEW_TOL_DEG = 1.5

    def __init__(self) -> None:
        self.previous_solution: GfoldSolution | None = None
        self.plan_time_remaining_s: float | None = None
        self.last_solve_elapsed_s: float | None = None
        self.solve_count = 0
        self.successful_solves = 0
        self.total_nfev: int | None = None  # Conic solvers do not expose SciPy-style nfev.
        self.total_nit = 0
        self.status_counts: dict[str, int] = {}
        self.conic_subproblem_status_counts: dict[str, int] = {}
        self.finite_candidate_count = 0
        self.fallback_count = 0
        self.invalid_candidate_count = 0
        self.last_success = False
        self.last_solution_status = "not_solved"
        self.last_terminal_position_error_m = math.inf
        self.last_terminal_velocity_error_m_s = math.inf
        self.last_slew_excess_rad = math.inf

    @staticmethod
    def _angle_profile(u: np.ndarray, fallback_angle: float) -> np.ndarray:
        angles = np.empty(u.shape[1], dtype=float)
        previous = float(fallback_angle)
        for k in range(u.shape[1]):
            if float(np.linalg.norm(u[:, k])) > 1e-3:
                previous = math.atan2(float(u[0, k]), float(u[1, k]))
            angles[k] = previous
        return angles

    @staticmethod
    def _average_actuator_axis(
        current_tilt: float, commanded_tilt: float, hold_time_s: float
    ) -> tuple[np.ndarray, float]:
        """Integrate the simulator's rate-saturated first-order actuator law."""
        dt = kata.SIMULATION_DT
        duration = max(float(hold_time_s), dt)
        steps = int(round(duration / dt))
        if abs(steps * dt - duration) > 1e-8:
            raise ValueError("Guidance hold time must be a multiple of SIMULATION_DT")

        theta = math.pi / 2.0 - float(current_tilt)
        theta_target = math.pi / 2.0 - float(commanded_tilt)
        integral = np.zeros(2, dtype=float)
        for _ in range(steps):
            k1 = float(np.clip(
                theta_target - theta,
                -kata.MAX_GIMBAL_RATE,
                kata.MAX_GIMBAL_RATE,
            ))
            theta_midpoint = theta + 0.5 * dt * k1
            integral += dt * np.array([
                math.cos(theta_midpoint), math.sin(theta_midpoint)
            ])
            k2 = float(np.clip(
                theta_target - theta_midpoint,
                -kata.MAX_GIMBAL_RATE,
                kata.MAX_GIMBAL_RATE,
            ))
            theta += dt * k2

        average = integral / duration
        magnitude = float(np.linalg.norm(average))
        mean_tilt = math.atan2(float(average[0]), float(average[1]))
        return average, mean_tilt

    @classmethod
    def _command_for_average_tilt(
        cls, current_tilt: float, desired_average_tilt: float, hold_time_s: float
    ) -> tuple[float, float]:
        """Invert the actual discretised actuator model for a desired mean axis."""
        lower_command = -kata.MAX_TILT
        upper_command = kata.MAX_TILT
        _, lower_average = cls._average_actuator_axis(
            current_tilt, lower_command, hold_time_s
        )
        _, upper_average = cls._average_actuator_axis(
            current_tilt, upper_command, hold_time_s
        )
        target = float(np.clip(
            desired_average_tilt, min(lower_average, upper_average),
            max(lower_average, upper_average)
        ))
        lower = lower_command
        upper = upper_command
        for _ in range(60):
            middle = 0.5 * (lower + upper)
            _, achieved = cls._average_actuator_axis(
                current_tilt, middle, hold_time_s
            )
            if achieved < target:
                lower = middle
            else:
                upper = middle
        command = 0.5 * (lower + upper)
        average_axis, _ = cls._average_actuator_axis(
            current_tilt, command, hold_time_s
        )
        return command, float(np.linalg.norm(average_axis))

    def _initial_reference(
        self,
        state: np.ndarray,
        tf: float,
        previous_solution: GfoldSolution | None = None,
        shift_time_s: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = int(self._active_nodes)
        new_times = np.linspace(0.0, tf, n + 1)
        r = np.zeros((2, n + 1), dtype=float)
        v = np.zeros((2, n + 1), dtype=float)
        mass_theta = np.zeros((n + 1, 2), dtype=float)
        u_reference = np.zeros((2, n), dtype=float)

        if previous_solution is not None:
            # Resample the prior plan at shifted physical times. This is a
            # time-aligned warm start even when the MPC update period differs
            # from the old grid interval.
            old_tf = max(previous_solution.flight_time_s, 1e-6)
            old_states = previous_solution.predicted_states
            old_state_count = old_states.shape[0]
            old_times = np.linspace(0.0, old_tf, old_state_count)
            query_times = np.minimum(
                old_tf, max(0.0, shift_time_s) + new_times
            )
            for out, column in (
                (r[0], 0), (r[1], 1), (v[0], 2), (v[1], 3),
                (mass_theta[:, 0], 4), (mass_theta[:, 1], 5),
            ):
                out[:] = np.interp(query_times, old_times, old_states[:, column])
            old_control_count = previous_solution.thrust_acceleration.shape[1]
            old_control_times = (
                np.arange(old_control_count, dtype=float)
                * old_tf / max(1, old_control_count)
            )
            new_control_times = np.minimum(
                old_tf, max(0.0, shift_time_s) + new_times[:-1]
            )
            for axis in range(2):
                u_reference[axis] = np.interp(
                    new_control_times, old_control_times,
                    previous_solution.thrust_acceleration[axis]
                )
            r[:, 0] = state[[kata.STATE_X, kata.STATE_Y]]
            v[:, 0] = state[[kata.STATE_VX, kata.STATE_VY]]
            mass_theta[0, 0] = float(state[kata.STATE_M])
            mass_theta[0, 1] = float(state[kata.STATE_THETA])
        else:
            mass = np.linspace(
                float(state[kata.STATE_M]),
                max(kata.DRY_MASS + kata.RESERVE_FUEL_START,
                    float(state[kata.STATE_M]) - 0.25 * kata.MAIN_FUEL_START),
                n + 1,
            )
            r[0] = np.linspace(float(state[kata.STATE_X]), 0.0, n + 1)
            r[1] = np.linspace(float(state[kata.STATE_Y]), 0.0, n + 1)
            v[0] = np.linspace(float(state[kata.STATE_VX]), 0.0, n + 1)
            v[1] = np.linspace(float(state[kata.STATE_VY]), 0.0, n + 1)
            mass_theta[:, 0] = mass
            mass_theta[:, 1] = float(state[kata.STATE_THETA])
            u_reference[1, :] = 1.0

        for k in range(n):
            if float(np.linalg.norm(u_reference[:, k])) < 1e-3:
                u_reference[:, k] = np.array([0.0, 1.0])
        return r, v, mass_theta, u_reference

    def _aerodynamic_acceleration(
        self,
        r: np.ndarray,
        v: np.ndarray,
        mass_theta: np.ndarray,
        u_reference: np.ndarray,
        wind_estimate: float,
    ) -> np.ndarray:
        n = int(self._active_nodes)
        accel = np.zeros((2, n), dtype=float)
        for k in range(n):
            mass = max(float(mass_theta[k, 0]), kata.DRY_MASS)
            if float(np.linalg.norm(u_reference[:, k])) > 1e-3:
                theta = math.atan2(float(u_reference[1, k]),
                                   float(u_reference[0, k]))
            else:
                theta = float(mass_theta[k, 1])
            force = kata.get_aero_forces(
                float(v[0, k]), float(v[1, k]), max(0.0, float(r[1, k])),
                theta, float(wind_estimate)
            )
            accel[:, k] = force / mass
        return accel

    def _solve_fixed_time(
        self,
        state: np.ndarray,
        tf: float,
        wind_estimate: float,
        previous_solution: GfoldSolution | None = None,
        shift_time_s: float = 0.0,
        control_hold_time_s: float = kata.MPC_UPDATE_INTERVAL,
    ) -> tuple[GfoldSolution | None, str, int]:
        hold_time = max(0.2, float(control_hold_time_s))
        # Make every prediction node exactly one guidance hold long. Without
        # this, a capped node count can make the first planned thrust vector
        # represent a different duration from the command actually held by
        # the simulator. The candidate final time is quantised upward to this
        # grid; the summary records that actual quantised time.
        n = max(6, int(math.ceil(float(tf) / hold_time)))
        n = min(96, n)
        tf = n * hold_time
        self._active_nodes = n
        dt = hold_time
        if not math.isfinite(dt) or dt <= 0.0:
            return None, "invalid_time_grid", 0

        r_ref, v_ref, mass_theta_ref, u_reference = self._initial_reference(
            state, tf, previous_solution, shift_time_s
        )
        max_accel = min(
            kata.F_MAX / max(float(state[kata.STATE_M]), kata.DRY_MASS),
            kata.TARGET_MAX_G * kata.G,
        )
        if max_accel <= 0.0:
            return None, "no_available_thrust", 0

        # The SOCP uses the sea-level Isp as a conservative lower bound on
        # this vehicle's altitude-dependent Isp.
        alpha = 1.0 / (kata.ISP_SEA * kata.G0)
        minimum_mass = kata.DRY_MASS + kata.RESERVE_FUEL_START
        minimum_log_mass = math.log(minimum_mass)
        current_tilt = float(np.clip(
            math.pi / 2.0 - float(state[kata.STATE_THETA]),
            -kata.MAX_TILT, kata.MAX_TILT
        ))
        tan_tilt = math.tan(kata.MAX_TILT)
        cos_tilt = math.cos(kata.MAX_TILT)
        glideslope_tan = math.tan(math.radians(self.GLIDESLOPE_DEG))
        max_slew = kata.MAX_GIMBAL_RATE * dt
        _, minimum_average_tilt = self._average_actuator_axis(
            current_tilt, -kata.MAX_TILT, hold_time
        )
        _, maximum_average_tilt = self._average_actuator_axis(
            current_tilt, kata.MAX_TILT, hold_time
        )
        average_positive_limit = max(0.0, maximum_average_tilt - current_tilt)
        average_negative_limit = max(0.0, current_tilt - minimum_average_tilt)
        # The mean direction of adjacent equal-duration sample-and-hold
        # intervals can differ by at most rate * interval duration.
        first_to_second_slew = kata.MAX_GIMBAL_RATE * dt

        if previous_solution is None:
            u_reference[1, :] = max(1.0, min(0.65 * max_accel, max_accel))
        elif np.max(np.linalg.norm(u_reference, axis=0)) < 1e-3:
            u_reference[1, :] = max(1.0, min(0.65 * max_accel, max_accel))
        previous_objective = math.inf
        total_iterations = 0
        latest: GfoldSolution | None = None
        last_status = "not_solved"

        for scvx_index in range(self.SCVX_ITERATIONS):
            aero_accel = self._aerodynamic_acceleration(
                r_ref, v_ref, mass_theta_ref, u_reference, wind_estimate
            )

            r = cp.Variable((2, n + 1))
            v = cp.Variable((2, n + 1))
            u = cp.Variable((2, n))
            s = cp.Variable(n, nonneg=True)
            z = cp.Variable(n + 1)

            constraints: list[Any] = [
                r[:, 0] == np.asarray(
                    [state[kata.STATE_X], state[kata.STATE_Y]], dtype=float
                ),
                v[:, 0] == np.asarray(
                    [state[kata.STATE_VX], state[kata.STATE_VY]], dtype=float
                ),
                z[0] == math.log(max(float(state[kata.STATE_M]), kata.DRY_MASS)),
                z >= minimum_log_mass,
                r[1, :] >= 0.0,
                cp.abs(r[0, :]) <= glideslope_tan * r[1, :],
            ]

            for k in range(n):
                acceleration = np.asarray([0.0, -kata.G]) + aero_accel[:, k] + u[:, k]
                constraints.extend([
                    v[:, k + 1] == v[:, k] + dt * acceleration,
                    r[:, k + 1] == (
                        r[:, k] + dt * v[:, k] + 0.5 * dt * dt * acceleration
                    ),
                    z[k + 1] == z[k] - alpha * dt * s[k],
                    cp.norm(u[:, k], 2) <= s[k],
                    u[1, k] >= cos_tilt * s[k],
                    s[k] <= max_accel,
                ])

            # The first thrust vector represents the rate-limited average
            # direction over one command hold. Later directions obey a locally
            # convexified slew constraint; exact angles are checked afterwards.
            first_ref = u_reference[:, 0]
            first_norm2 = max(float(np.dot(first_ref, first_ref)), 1e-5)
            first_angle = math.atan2(float(first_ref[0]), float(first_ref[1]))
            first_grad = np.asarray([
                first_ref[1] / first_norm2,
                -first_ref[0] / first_norm2,
            ])
            first_phi = first_angle + first_grad @ (u[:, 0] - first_ref)
            # The planner's first control represents average thrust direction
            # over the next controller hold, not an instantaneous gimbal jump.
            constraints.extend([
                first_phi <= current_tilt + average_positive_limit,
                first_phi >= current_tilt - average_negative_limit,
            ])

            phi_expr: list[Any] = [first_phi]
            for k in range(1, n):
                ref = u_reference[:, k]
                norm2 = max(float(np.dot(ref, ref)), 1e-5)
                angle = math.atan2(float(ref[0]), float(ref[1]))
                grad = np.asarray([ref[1] / norm2, -ref[0] / norm2])
                phi = angle + grad @ (u[:, k] - ref)
                phi_expr.append(phi)
                allowed_slew = first_to_second_slew if k == 1 else max_slew
                constraints.extend([
                    phi - phi_expr[k - 1] <= allowed_slew,
                    phi_expr[k - 1] - phi <= allowed_slew,
                ])

            constraints.extend([
                r[:, n] == np.zeros(2),
                v[:, n] == np.zeros(2),
            ])

            # With z = ln(m), z_dot = -s/(Isp*g0). Therefore minimising
            # integral(s dt) maximises final log-mass in this convex model.
            problem = cp.Problem(cp.Minimize(cp.sum(s) * dt), constraints)
            try:
                problem.solve(
                    solver=cp.CLARABEL,
                    max_iter=self.SOLVER_MAX_ITER,
                    tol_gap_abs=1e-5,
                    tol_feas=1e-6,
                    verbose=False,
                )
            except Exception as exc:
                last_status = f"solver_exception:{type(exc).__name__}"
                self.conic_subproblem_status_counts[last_status] = (
                    self.conic_subproblem_status_counts.get(last_status, 0) + 1
                )
                return None, last_status, total_iterations

            last_status = str(problem.status)
            stats = problem.solver_stats
            total_iterations += int(getattr(stats, "num_iters", 0) or 0)
            self.conic_subproblem_status_counts[last_status] = (
                self.conic_subproblem_status_counts.get(last_status, 0) + 1
            )
            if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return None, last_status, total_iterations
            if any(var.value is None for var in (r, v, u, s, z)):
                return None, "missing_primal_solution", total_iterations

            rv = np.asarray(r.value, dtype=float)
            vv = np.asarray(v.value, dtype=float)
            uv = np.asarray(u.value, dtype=float)
            sv = np.asarray(s.value, dtype=float).reshape(-1)
            zv = np.asarray(z.value, dtype=float).reshape(-1)
            if not all(np.all(np.isfinite(a)) for a in (rv, vv, uv, sv, zv)):
                return None, "nonfinite_primal_solution", total_iterations

            # Independently verify physical and terminal residuals before
            # converting the first conic control into an engine command.
            max_cone_violation = 0.0
            for k in range(n):
                max_cone_violation = max(
                    max_cone_violation,
                    float(np.linalg.norm(uv[:, k]) - sv[k]),
                    float(cos_tilt * sv[k] - uv[1, k]),
                    float(sv[k] - max_accel),
                    float(-sv[k]),
                )
            terminal_position_error = float(np.linalg.norm(rv[:, -1]))
            terminal_velocity_error = float(np.linalg.norm(vv[:, -1]))
            angles = self._angle_profile(uv, current_tilt)
            active = np.linalg.norm(uv, axis=0) > 0.1
            first_slew_excess = max(
                0.0,
                float(angles[0] - current_tilt - average_positive_limit),
                float(current_tilt - angles[0] - average_negative_limit),
            )
            slew_excess = first_slew_excess
            for k in range(1, n):
                if active[k] and active[k - 1]:
                    slew_excess = max(
                        slew_excess, abs(float(angles[k] - angles[k - 1])) - max_slew
                    )

            if (
                max_cone_violation > self.CONSTRAINT_TOL
                or terminal_position_error > self.TERMINAL_POSITION_TOL_M
                or terminal_velocity_error > self.TERMINAL_VELOCITY_TOL_M_S
                or np.min(zv) < minimum_log_mass - self.CONSTRAINT_TOL
            ):
                return None, "independent_residual_check_failed", total_iterations

            if slew_excess > math.radians(self.SLEW_TOL_DEG):
                # Re-linearise the angle-change constraints around this
                # candidate before rejecting it as physically unreachable.
                if scvx_index + 1 < self.SCVX_ITERATIONS:
                    u_reference = uv.copy()
                    r_ref, v_ref = rv.copy(), vv.copy()
                    mass_theta_ref = np.column_stack([
                        np.exp(zv),
                        np.r_[math.pi / 2.0 - current_tilt, angles],
                    ])
                    continue
                return None, "exact_slew_check_failed", total_iterations

            # Update the reference for the next aerodynamic and slew
            # linearisation pass.
            latest = GfoldSolution(
                throttle=0.0,
                tilt=current_tilt,
                flight_time_s=float(tf),
                predicted_states=np.vstack([
                    rv[0], rv[1], vv[0], vv[1], np.exp(zv),
                    math.pi / 2.0 - np.r_[current_tilt, angles]
                ]).T,
                thrust_acceleration=uv.copy(),
                thrust_slack=sv.copy(),
                solver_iterations=total_iterations,
                objective=float(problem.value),
                terminal_position_error_m=terminal_position_error,
                terminal_velocity_error_m_s=terminal_velocity_error,
                max_slew_excess_rad=max(0.0, float(slew_excess)),
            )
            u_reference = uv.copy()
            r_ref, v_ref = rv.copy(), vv.copy()
            mass_theta_ref = np.column_stack([
                np.exp(zv), math.pi / 2.0 - np.r_[current_tilt, angles]
            ])
            if math.isfinite(previous_objective) and abs(
                previous_objective - float(problem.value)
            ) <= 1e-4 * max(1.0, abs(previous_objective)):
                break
            previous_objective = float(problem.value)

        if latest is None:
            return None, last_status, total_iterations

        # First command is checked against the plant's instantaneous
        # actuator and thrust limits by the downstream allocator.
        first_u = latest.thrust_acceleration[:, 0]
        first_magnitude = float(np.linalg.norm(first_u))
        desired_tilt = (
            math.atan2(float(first_u[0]), float(first_u[1]))
            if first_magnitude > 1e-6 else current_tilt
        )
        desired_tilt = float(np.clip(
            desired_tilt, -kata.MAX_TILT, kata.MAX_TILT
        ))
        desired_tilt_command, average_axis_magnitude = self._command_for_average_tilt(
            current_tilt, desired_tilt, hold_time
        )
        _, achieved_average_tilt = self._average_actuator_axis(
            current_tilt, desired_tilt_command, hold_time
        )
        if average_axis_magnitude <= 1e-6:
            return None, "actuator_average_axis_degenerate", total_iterations
        if abs(achieved_average_tilt - desired_tilt) > math.radians(0.5):
            return None, "actuator_average_direction_mismatch", total_iterations
        current_mass = max(float(state[kata.STATE_M]), kata.DRY_MASS)
        requested_thrust = current_mass * first_magnitude / average_axis_magnitude
        available_thrust = kata.max_available_thrust(
            current_mass, kata.SIMULATION_DT
        )
        throttle = float(np.clip(
            requested_thrust / max(available_thrust, 1e-9), 0.0, 1.0
        ))
        latest.throttle = throttle
        latest.tilt = desired_tilt_command
        return latest, last_status, total_iterations

    def solve(
        self, observed_state: np.ndarray, wind_estimate: float = 0.0,
        elapsed_time_s: float = 0.0,
        control_hold_time_s: float = kata.MPC_UPDATE_INTERVAL,
    ) -> tuple[float, float]:
        self.solve_count += 1
        state = np.asarray(observed_state, dtype=float)
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            self.last_success = False
            self.fallback_count += 1
            self.invalid_candidate_count += 1
            self.last_solution_status = "invalid_observed_state"
            return 0.0, 0.0

        elapsed_time_s = max(0.0, float(elapsed_time_s))
        shift_time_s = 0.0
        if self.last_solve_elapsed_s is not None:
            shift_time_s = max(0.0, elapsed_time_s - self.last_solve_elapsed_s)
            if self.plan_time_remaining_s is not None:
                self.plan_time_remaining_s = max(0.5, self.plan_time_remaining_s - shift_time_s)

        if self.plan_time_remaining_s is None:
            ballistic = kata.estimate_ballistic_time_to_go(
                float(state[kata.STATE_Y]), float(state[kata.STATE_VY])
            )
            base = max(25.0, 1.6 * ballistic)
            candidates = [
                min(kata.MAX_FLIGHT_TIME - elapsed_time_s, base * scale)
                for scale in (0.95, 1.15, 1.35, 1.55)
            ]
        else:
            remaining_limit = max(1.0, kata.MAX_FLIGHT_TIME - elapsed_time_s)
            remaining = min(self.plan_time_remaining_s, remaining_limit)
            candidates = [
                min(remaining_limit, max(1.0, remaining * scale))
                for scale in (0.95, 1.0, 1.05)
            ]

        candidates = sorted({
            float(value) for value in candidates
            if math.isfinite(value) and value >= 1.0
        })
        best: GfoldSolution | None = None
        last_status = "no_feasible_duration"
        iterations = 0
        for tf in candidates:
            candidate, status, niter = self._solve_fixed_time(
                state, tf, wind_estimate=0.0,
                previous_solution=self.previous_solution,
                shift_time_s=shift_time_s,
                control_hold_time_s=control_hold_time_s,
            )
            iterations += niter
            last_status = status
            if candidate is not None and (
                best is None or candidate.objective < best.objective
            ):
                best = candidate

        self.total_nit += iterations
        self.last_solve_elapsed_s = elapsed_time_s

        if best is None:
            self.last_success = False
            self.last_solution_status = last_status
            self.status_counts[last_status] = self.status_counts.get(last_status, 0) + 1
            self.fallback_count += 1
            self.invalid_candidate_count += 1
            throttle, tilt = kata.backup_landing_controller(
                state, wind_estimate=0.0
            )
            return float(throttle), float(tilt)

        self.last_success = True
        self.last_solution_status = "optimal_feasible_candidate"
        self.status_counts[self.last_solution_status] = (
            self.status_counts.get(self.last_solution_status, 0) + 1
        )
        self.successful_solves += 1
        self.finite_candidate_count += 1
        self.plan_time_remaining_s = best.flight_time_s
        self.previous_solution = best
        self.last_terminal_position_error_m = best.terminal_position_error_m
        self.last_terminal_velocity_error_m_s = best.terminal_velocity_error_m_s
        self.last_slew_excess_rad = best.max_slew_excess_rad
        return best.throttle, best.tilt
