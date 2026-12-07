from __future__ import annotations

"""G-FOLD-inspired sequential-convex powered-descent MPC.

This is an independent, reduced-order adaptation for KATA's 2-D variable-mass
plant. It is NOT the original JPL G-FOLD implementation and does not inherit
G-FOLD's lossless-convexification/global-optimality proof. Drag, altitude-varying
Isp, and thrust-to-mass dynamics are handled by sequential convexification.
"""

import math
import time
from typing import Any

import cvxpy as cp
import numpy as np


def linearized_thrust_over_mass(
    thrust: Any,
    mass: Any,
    reference_thrust: np.ndarray,
    reference_mass: float,
) -> Any:
    """First-order Taylor model of T/m, exact at the reference point.

    f(T,m)=T/m has gradient (1/m_bar, -T_bar/m_bar**2), giving
    T/m ~= T/m_bar - T_bar*(m-m_bar)/m_bar**2.
    """
    if not math.isfinite(float(reference_mass)) or reference_mass <= 0.0:
        raise ValueError("reference_mass must be finite and positive")
    reference_vector = np.asarray(reference_thrust, dtype=float)
    if not np.all(np.isfinite(reference_vector)):
        raise ValueError("reference_thrust must contain only finite values")
    return (
        thrust / reference_mass
        - reference_vector * (mass - reference_mass) / (reference_mass * reference_mass)
    )


class GfoldInspiredMPC:
    """Receding-horizon SOCP guidance with a G-FOLD-style fuel objective."""

    def __init__(
        self,
        vehicle_module: Any,
        horizon_steps: int = 16,
        max_scp_iterations: int = 2,
    ) -> None:
        if horizon_steps < 12:
            raise ValueError("horizon_steps must be at least 12")
        self.kata = vehicle_module
        self.minimum_horizon_steps = int(horizon_steps)
        self.n = self.minimum_horizon_steps
        self.max_scp_iterations = max(1, int(max_scp_iterations))

        self.solve_count = 0
        self.successful_solves = 0
        self.total_nfev = 0  # Conic solvers do not expose a comparable nfev count.
        self.total_nit = 0
        self.total_solver_time_s = 0.0
        self.status_counts: dict[str, int] = {}
        self.finite_candidate_count = 0
        self.fallback_count = 0
        self.invalid_candidate_count = 0
        self.rejection_counts: dict[str, int] = {}
        self.replan_requests = 0
        self.usable_plan_count = 0
        self.failed_replan_count = 0
        self.strict_terminal_plan_count = 0
        self.relaxed_terminal_plan_count = 0

        self.last_success = True
        self.last_terminal_feasible = False
        self.previous_command = np.array([0.0, 0.0], dtype=float)
        self.previous_plan: dict[str, Any] | None = None
        self.previous_elapsed: float | None = None
        self.time_scale = 1.65
        self.last_solver = "CLARABEL"
        self.first_control_duration_s = 1.5
        self.requested_update_interval_s = 1.5

        # A small thrust margin is reserved for unmodelled effects and
        # low-level control error. The physical plant still retains F_MAX.
        self.thrust_margin = 0.98
        self.glideslope_half_angle = math.radians(10.0)
        self.terminal_position_tolerance = 0.5
        self.terminal_velocity_tolerance = 0.75
        # A broad path-speed ceiling, deliberately above the 166 m/s nominal
        # entry speed, prevents unconstrained intermediate velocity growth.
        self.maximum_path_speed = 250.0

    def _time_candidates(self, state: np.ndarray, elapsed: float) -> list[float]:
        k = self.kata
        t_go = k.estimate_ballistic_time_to_go(
            float(state[k.STATE_Y]), float(state[k.STATE_VY])
        )
        remaining_budget = max(2.0, k.MAX_FLIGHT_TIME - elapsed)
        if self.previous_plan is None:
            multipliers = [1.35, 1.65, 1.95]
        else:
            # Reconsider flight time at every replan, rather than locking onto
            # one ballistic-time multiplier after the first optimization.
            multipliers = [
                max(1.05, 0.90 * self.time_scale),
                self.time_scale,
                min(2.50, 1.10 * self.time_scale),
            ]
        raw = [
            float(np.clip(multiplier * t_go, 2.0, remaining_budget))
            for multiplier in multipliers
        ]
        return sorted(set(round(value, 6) for value in raw))

    @staticmethod
    def _poly_reference(
        state: np.ndarray,
        tf: float,
        n: int,
        k: Any,
        wind_estimate: float,
    ) -> dict[str, np.ndarray]:
        """Cubic Hermite seed satisfying the initial state and terminal state."""
        r0 = np.array([state[k.STATE_X], state[k.STATE_Y]], dtype=float)
        v0 = np.array([state[k.STATE_VX], state[k.STATE_VY]], dtype=float)
        rf = np.zeros(2, dtype=float)
        vf = np.array([0.0, -k.TARGET_TOUCHDOWN_SPEED], dtype=float)
        a = (3.0 * (rf - r0) - (2.0 * v0 + vf) * tf) / (tf * tf)
        b = (2.0 * (r0 - rf) + (v0 + vf) * tf) / (tf * tf * tf)

        time_grid = np.linspace(0.0, tf, n + 1)
        positions = np.column_stack([
            r0 + v0 * t + a * t * t + b * t * t * t
            for t in time_grid
        ])
        velocities = np.column_stack([
            v0 + 2.0 * a * t + 3.0 * b * t * t
            for t in time_grid
        ])

        k_count = n
        masses = np.linspace(
            float(state[k.STATE_M]),
            max(k.DRY_MASS + 5_000.0, k.DRY_MASS),
            n + 1,
        )
        thrusts = np.zeros((2, k_count), dtype=float)
        phi_ref = np.zeros(k_count, dtype=float)
        dt = tf / n

        for j in range(k_count):
            t = (j + 0.5) * dt
            tau = t / tf
            mass = max(k.DRY_MASS, float(masses[j]))
            acceleration = 2.0 * a + 6.0 * b * t
            y_ref = max(0.0, float(positions[1, j]))
            vx_ref = float(velocities[0, j])
            vy_ref = float(velocities[1, j])
            theta_ref = math.pi / 2.0
            aero = k.get_aero_forces(
                vx_ref, vy_ref, y_ref, theta_ref, wind_estimate
            )
            required = mass * np.array([
                acceleration[0] - aero[0] / mass,
                acceleration[1] + k.G - aero[1] / mass,
            ])
            if not np.all(np.isfinite(required)):
                required = np.array([0.0, mass * k.G], dtype=float)

            # Project the required acceleration vector onto the feasible
            # upward-pointing thrust cone. A negative vertical requirement
            # must produce zero thrust, not an artificial upward command.
            phi = float(np.clip(
                math.atan2(float(required[0]), float(required[1])),
                -k.MAX_TILT,
                k.MAX_TILT,
            ))
            direction = np.array([math.sin(phi), math.cos(phi)], dtype=float)
            magnitude = max(0.0, float(np.dot(required, direction)))
            magnitude = float(np.clip(magnitude, 0.0, k.F_MAX * 0.90))
            if magnitude < 1e-6:
                # A zero-thrust reference has no physically meaningful angle;
                # keep its linearization point aligned with vertical.
                phi = 0.0
                direction = np.array([0.0, 1.0], dtype=float)
            thrusts[:, j] = magnitude * direction
            phi_ref[j] = phi

        return {
            "times": time_grid,
            "position": positions,
            "velocity": velocities,
            "mass": masses,
            "thrust": thrusts,
            "phi": phi_ref,
            "dt": np.array([dt], dtype=float),
        }

    def _shifted_reference(
        self,
        state: np.ndarray,
        tf: float,
        elapsed: float,
        wind_estimate: float,
    ) -> dict[str, np.ndarray]:
        if self.previous_plan is None or self.previous_elapsed is None:
            return self._poly_reference(
                state, tf, self.n, self.kata, wind_estimate
            )

        old = self.previous_plan
        k = self.kata
        shift = max(0.0, elapsed - self.previous_elapsed)
        new_state_times = np.linspace(0.0, tf, self.n + 1) + shift
        old_state_times = np.asarray(old["times"], dtype=float)
        old_control_times = 0.5 * (
            old_state_times[:-1] + old_state_times[1:]
        )
        new_control_times = (
            (np.arange(self.n, dtype=float) + 0.5) * tf / self.n + shift
        )

        position = np.vstack([
            np.interp(t, old_state_times, old["position"][axis])
            for axis in range(2)
            for t in new_state_times
        ]).reshape(2, self.n + 1)
        velocity = np.vstack([
            np.interp(t, old_state_times, old["velocity"][axis])
            for axis in range(2)
            for t in new_state_times
        ]).reshape(2, self.n + 1)
        mass = np.interp(
            new_state_times, old_state_times, old["mass"]
        )
        thrust = np.vstack([
            np.interp(t, old_control_times, old["thrust"][axis])
            for axis in range(2)
            for t in new_control_times
        ]).reshape(2, self.n)

        # The measured state always replaces the old predicted first node.
        position[:, 0] = [state[k.STATE_X], state[k.STATE_Y]]
        velocity[:, 0] = [state[k.STATE_VX], state[k.STATE_VY]]
        mass[0] = state[k.STATE_M]

        phi = np.arctan2(thrust[0], np.maximum(thrust[1], 1e-6))
        return {
            "times": np.linspace(0.0, tf, self.n + 1),
            "position": position,
            "velocity": velocity,
            "mass": mass,
            "thrust": thrust,
            "phi": phi,
            "dt": np.array([tf / self.n], dtype=float),
        }

    def _solve_convex(
        self,
        state: np.ndarray,
        wind_estimate: float,
        tf: float,
        reference: dict[str, np.ndarray],
        soft_terminal: bool,
    ) -> dict[str, Any] | None:
        k = self.kata
        n = self.n
        dt = tf / n
        r = cp.Variable((2, n + 1))
        v = cp.Variable((2, n + 1))
        mass = cp.Variable(n + 1)
        thrust = cp.Variable((2, n))
        gamma = cp.Variable(n, nonneg=True)
        # Endpoint thrust-axis commands. The thrust vector in each interval
        # is constrained to the midpoint attitude achieved during that slew.
        phi_command = cp.Variable(n)

        constraints: list[Any] = [
            r[:, 0] == np.array([state[k.STATE_X], state[k.STATE_Y]]),
            v[:, 0] == np.array([state[k.STATE_VX], state[k.STATE_VY]]),
            mass[0] == float(state[k.STATE_M]),
        ]
        phi_affine: list[Any] = []
        phi0 = math.pi / 2.0 - float(state[k.STATE_THETA])
        tan_glide = math.tan(self.glideslope_half_angle)

        for j in range(n):
            mbar = max(
                float(reference["mass"][j]),
                float(k.DRY_MASS + 1.0),
            )
            tbar = np.asarray(reference["thrust"][:, j], dtype=float)
            if float(np.linalg.norm(tbar)) < 1e-6:
                tbar = np.array([0.0, 0.05 * k.F_MAX], dtype=float)

            # First-order Taylor model of T/m around the current SCP reference:
            # T/m ~= T_bar/m_bar + (T-T_bar)/m_bar
            #        - T_bar*(m-m_bar)/m_bar^2.
            thrust_acceleration = linearized_thrust_over_mass(
                thrust[:, j], mass[j], tbar, mbar
            )

            ref_vx = float(reference["velocity"][0, j])
            ref_vy = float(reference["velocity"][1, j])
            ref_y = max(0.0, float(reference["position"][1, j]))
            ref_phi = float(reference["phi"][j])
            ref_theta = math.pi / 2.0 - ref_phi
            aero = k.get_aero_forces(
                ref_vx, ref_vy, ref_y, ref_theta, wind_estimate
            )
            aero_acceleration = np.asarray(aero, dtype=float) / mbar
            total_acceleration = (
                thrust_acceleration
                + aero_acceleration
                + np.array([0.0, -k.G], dtype=float)
            )

            isp = k.get_isp(ref_y)
            constraints += [
                cp.norm(thrust[:, j], 2) <= gamma[j],
                gamma[j] <= self.thrust_margin * k.F_MAX,
                gamma[j] <= k.TARGET_MAX_G * k.G * mass[j],
                mass[j] >= k.DRY_MASS,
                mass[j] <= float(state[k.STATE_M]),
                cp.abs(mass[j] - mbar)
                <= 0.30 * (float(state[k.STATE_M]) - k.DRY_MASS),
                thrust[1, j] >= math.cos(k.MAX_TILT) * gamma[j],
                thrust[1, j] >= 0.0,
                mass[j + 1]
                == mass[j] - dt * gamma[j] / (isp * k.G0),
                v[:, j + 1] == v[:, j] + dt * total_acceleration,
                v[1, j + 1] <= 0.0,
                r[:, j + 1]
                == r[:, j] + dt * v[:, j]
                + 0.5 * dt * dt * total_acceleration,
                r[1, j + 1] >= 0.0,
                cp.norm(v[:, j + 1], 2) <= self.maximum_path_speed,
                cp.norm(thrust[:, j] - tbar, 2) <= 0.75 * k.F_MAX,
            ]
            # The approach corridor applies before touchdown. At the terminal
            # node use the explicit landing-error constraints below; keeping
            # the cone apex exactly at the target would silently force x_f=0
            # even in the minimum-landing-error relaxation.
            if j < n - 1:
                constraints.append(
                    cp.abs(r[0, j + 1]) <= tan_glide * r[1, j + 1]
                )

            # Sequential linearization of the thrust-vector angle. This adds
            # an explicit slew-rate constraint around the previous trajectory.
            q = max(float(np.dot(tbar, tbar)), (0.05 * k.F_MAX) ** 2)
            phi_bar = math.atan2(float(tbar[0]), max(1e-6, float(tbar[1])))
            phi_j = (
                phi_bar
                + (tbar[1] * (thrust[0, j] - tbar[0])
                   - tbar[0] * (thrust[1, j] - tbar[1])) / q
            )
            phi_affine.append(phi_j)
            phi_previous_command = phi0 if j == 0 else phi_command[j - 1]
            max_angle_step = k.MAX_GIMBAL_RATE * dt
            constraints += [
                phi_command[j] <= k.MAX_TILT,
                phi_command[j] >= -k.MAX_TILT,
                phi_command[j] - phi_previous_command <= max_angle_step,
                phi_previous_command - phi_command[j] <= max_angle_step,
                # With midpoint integration, the force orientation is the
                # average of the beginning and end actuator angles.
                phi_j == 0.5 * (phi_previous_command + phi_command[j]),
            ]

        constraints += [
            mass[n] >= k.DRY_MASS,
            r[1, n] == 0.0,
        ]

        if soft_terminal:
            sx = cp.Variable(nonneg=True)
            svx = cp.Variable(nonneg=True)
            svy = cp.Variable(nonneg=True)
            constraints += [
                cp.abs(r[0, n]) <= sx,
                cp.abs(v[0, n]) <= svx,
                cp.abs(v[1, n] + k.TARGET_TOUCHDOWN_SPEED) <= svy,
                sx <= 2_000.0,
                svx <= 200.0,
                svy <= 200.0,
            ]
            # Lexicographic approximation: prioritize normalized terminal
            # landing error by several orders of magnitude, then reduce fuel.
            # This avoids mixing metres, m/s, and kilograms with arbitrary
            # dimensional weights.
            normalized_terminal_error = (
                sx / k.LANDING_X_TOL
                + svx / k.LANDING_VX_TOL
                + svy / k.LANDING_VY_TOL
            )
            normalized_fuel_used = (
                float(state[k.STATE_M]) - mass[n]
            ) / max(float(state[k.STATE_M]) - k.DRY_MASS, 1.0)
            objective = cp.Minimize(
                10_000.0 * normalized_terminal_error
                + normalized_fuel_used
            )
        else:
            constraints += [
                cp.abs(r[0, n]) <= self.terminal_position_tolerance,
                cp.abs(v[0, n]) <= self.terminal_velocity_tolerance,
                cp.abs(v[1, n] + k.TARGET_TOUCHDOWN_SPEED)
                <= self.terminal_velocity_tolerance,
            ]
            objective = cp.Maximize(mass[n])

        problem = cp.Problem(objective, constraints)
        status = "solver_exception"
        solver_start = time.perf_counter()
        try:
            if "CLARABEL" in cp.installed_solvers():
                self.last_solver = "CLARABEL"
                problem.solve(
                    solver=cp.CLARABEL,
                    warm_start=True,
                    verbose=False,
                    max_iter=120,
                    tol_gap_abs=1e-5,
                    tol_feas=1e-5,
                    tol_gap_rel=1e-5,
                )
            else:
                self.last_solver = "SCS"
                problem.solve(
                    solver=cp.SCS,
                    warm_start=True,
                    verbose=False,
                    max_iters=20_000,
                    eps=2e-5,
                )
            status = str(problem.status)
        except Exception as exc:
            status = f"solver_exception:{type(exc).__name__}"
        finally:
            self.total_solver_time_s += time.perf_counter() - solver_start

        self.solve_count += 1
        self.status_counts[status] = self.status_counts.get(status, 0) + 1
        stats = problem.solver_stats
        iterations = int(getattr(stats, "num_iters", 0) or 0)
        self.total_nit += iterations
        self.total_nfev += iterations

        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            self.invalid_candidate_count += 1
            return None

        values = (r.value, v.value, mass.value, thrust.value, gamma.value, phi_command.value)
        if any(value is None for value in values):
            self.invalid_candidate_count += 1
            return None
        rv, vv, mv, tv, gv, phi_command_values = [
            np.asarray(value, dtype=float) for value in values
        ]
        if not all(np.all(np.isfinite(value)) for value in (rv, vv, mv, tv, gv, phi_command_values)):
            self.invalid_candidate_count += 1
            return None

        mass_min = float(np.min(mv))
        thrust_norm = np.linalg.norm(tv, axis=0)
        cone_error = np.maximum(
            0.0, math.cos(k.MAX_TILT) * gv - tv[1]
        )
        gamma_gap = float(np.max(np.maximum(0.0, gv - thrust_norm)))
        phi = np.arctan2(tv[0], np.maximum(tv[1], 1e-6))
        previous_commands = np.concatenate(([phi0], phi_command_values[:-1]))
        midpoint_angle_error = float(np.max(np.abs(
            phi - 0.5 * (previous_commands + phi_command_values)
        )))
        slew_error = float(np.max(np.maximum(
            0.0, np.abs(np.diff(np.concatenate(([phi0], phi_command_values))))
            - k.MAX_GIMBAL_RATE * dt
        )))
        command_angle_error = float(np.max(np.maximum(
            0.0, np.abs(phi_command_values) - k.MAX_TILT
        )))
        checks = {
            "dry_mass_floor": mass_min >= k.DRY_MASS - 1e-2,
            "mass_upper_bound": bool(np.all(mv <= float(state[k.STATE_M]) + 1e-2)),
            "mass_monotonicity": bool(np.all(np.diff(mv) <= 1e-2)),
            "thrust_magnitude": bool(np.max(thrust_norm) <= self.thrust_margin * k.F_MAX + 10.0),
            "gamma_magnitude": bool(np.max(gv) <= self.thrust_margin * k.F_MAX + 10.0),
            "acceleration_limit": bool(np.all(gv <= k.TARGET_MAX_G * k.G * mv[:-1] + 10.0)),
            "pointing_cone": bool(np.max(cone_error) <= 10.0),
            "gamma_nonnegative": bool(np.all(gv >= -1e-5)),
            "thrust_epigraph": gamma_gap <= 100.0,
            "gimbal_slew": slew_error <= math.radians(1.0),
            "midpoint_attitude_allocation": midpoint_angle_error <= math.radians(1.0),
            "gimbal_command_limit": command_angle_error <= math.radians(0.1),
            "nonnegative_altitude": bool(np.all(rv[1, :] >= -1e-2)),
            "monotone_descent": bool(np.all(np.diff(rv[1, :]) <= 1e-2)),
            "nonpositive_vertical_velocity": bool(np.all(vv[1, 1:] <= 1e-2)),
            "path_speed": bool(np.max(np.linalg.norm(vv, axis=0)) <= self.maximum_path_speed + 0.1),
            "terminal_position": abs(float(rv[0, -1])) <= (
                self.terminal_position_tolerance + 0.05
                if not soft_terminal else 2_000.05
            ),
            "terminal_horizontal_velocity": abs(float(vv[0, -1])) <= (
                self.terminal_velocity_tolerance + 0.05 if not soft_terminal else 200.05
            ),
            "terminal_vertical_velocity": abs(float(vv[1, -1] + k.TARGET_TOUCHDOWN_SPEED)) <= (
                self.terminal_velocity_tolerance + 0.05 if not soft_terminal else 200.05
            ),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            self.invalid_candidate_count += 1
            for name in failed_checks:
                self.rejection_counts[name] = self.rejection_counts.get(name, 0) + 1
            return None

        terminal = {
            "x_m": float(rv[0, -1]),
            "vx_m_s": float(vv[0, -1]),
            "vy_m_s": float(vv[1, -1]),
            "altitude_m": float(rv[1, -1]),
        }
        terminal_feasible = (
            abs(terminal["x_m"]) <= k.LANDING_X_TOL
            and abs(terminal["vx_m_s"]) <= k.LANDING_VX_TOL
            and abs(terminal["vy_m_s"]) <= k.LANDING_VY_TOL
        )
        plan = {
            "times": np.linspace(0.0, tf, n + 1),
            "position": rv,
            "velocity": vv,
            "mass": mv,
            "thrust": tv,
            "phi": phi,
            "phi_command": phi_command_values,
            "dt": np.array([dt], dtype=float),
            "terminal": terminal,
            "terminal_feasible": terminal_feasible,
            "final_mass_kg": float(mv[-1]),
            "fuel_used_kg": float(state[k.STATE_M] - mv[-1]),
            "solver_status": status,
            "solver": self.last_solver,
            "gamma_gap_n": gamma_gap,
            "max_slew_error_rad": slew_error,
            "max_midpoint_attitude_error_rad": midpoint_angle_error,
        }
        self.finite_candidate_count += 1
        self.successful_solves += int(status == cp.OPTIMAL)
        return plan

    def solve(
        self,
        observed_state: np.ndarray,
        wind_estimate: float,
        elapsed: float = 0.0,
        update_interval: float = 1.5,
    ) -> tuple[float, float]:
        """Solve a fuel-optimal powered-descent plan and return its first input."""
        k = self.kata
        state = np.asarray(observed_state, dtype=float)
        self.replan_requests += 1
        self.last_success = False
        self.last_terminal_feasible = False

        self.requested_update_interval_s = max(0.2, float(update_interval))
        self.first_control_duration_s = self.requested_update_interval_s
        time_candidates = self._time_candidates(state, elapsed)
        candidates: list[tuple[float, dict[str, Any]]] = []

        for tf in time_candidates:
            # Match the first optimized control interval to the actual
            # receding-horizon update schedule. The plant will replan at the
            # end of this first interval, not after a stale fixed 2-s block.
            self.n = max(
                self.minimum_horizon_steps,
                int(math.ceil(tf / self.requested_update_interval_s)),
            )
            reference = self._shifted_reference(
                state, tf, elapsed, wind_estimate
            )
            plan = self._solve_convex(
                state, wind_estimate, tf, reference, soft_terminal=False
            )
            if plan is not None:
                # All strict candidates satisfy tighter-than-mission terminal
                # limits. Select the one with the greatest final mass.
                candidates.append((tf, plan))

        # If the initial time-of-flight bracket is infeasible, widen it before
        # relaxing terminal accuracy. This is preferable to declaring the
        # original bracket's failure a vehicle-level infeasibility.
        if not candidates:
            t_go = k.estimate_ballistic_time_to_go(
                float(state[k.STATE_Y]), float(state[k.STATE_VY])
            )
            remaining_budget = max(2.0, k.MAX_FLIGHT_TIME - elapsed)
            for multiplier in (2.4, 3.0):
                tf_extra = float(np.clip(
                    multiplier * t_go, 2.0, remaining_budget
                ))
                if any(abs(tf_extra - value) < 1e-5 for value in time_candidates):
                    continue
                self.n = max(
                    self.minimum_horizon_steps,
                    int(math.ceil(tf_extra / self.requested_update_interval_s)),
                )
                reference = self._shifted_reference(
                    state, tf_extra, elapsed, wind_estimate
                )
                plan = self._solve_convex(
                    state, wind_estimate, tf_extra, reference, soft_terminal=False
                )
                time_candidates.append(tf_extra)
                if plan is not None:
                    candidates.append((tf_extra, plan))

        if candidates:
            tf, selected = max(
                candidates, key=lambda item: item[1]["final_mass_kg"]
            )
            self.n = int(selected["thrust"].shape[1])
            self.time_scale = tf / max(
                0.5, k.estimate_ballistic_time_to_go(
                    float(state[k.STATE_Y]), float(state[k.STATE_VY])
                )
            )
            # Iterate sequential convexification around the latest physical
            # solution. Every refinement re-linearizes T/m and aerodynamic
            # forces about the preceding trajectory.
            for _ in range(self.max_scp_iterations - 1):
                refined = self._solve_convex(
                    state, wind_estimate, tf, selected, soft_terminal=False
                )
                if refined is not None:
                    selected = refined
                else:
                    break
        else:
            # G-FOLD's minimum-landing-error idea: preserve the hard vehicle,
            # thrust, mass, and path constraints while softening only the
            # terminal horizontal/velocity conditions.
            tf = max(time_candidates)
            self.n = max(
                self.minimum_horizon_steps,
                int(math.ceil(tf / self.requested_update_interval_s)),
            )
            reference = self._shifted_reference(
                state, tf, elapsed, wind_estimate
            )
            selected = self._solve_convex(
                state, wind_estimate, tf, reference, soft_terminal=True
            )
            if selected is None:
                return self._fallback(state, wind_estimate)
            self.time_scale = tf / max(
                0.5, k.estimate_ballistic_time_to_go(
                    float(state[k.STATE_Y]), float(state[k.STATE_VY])
                )
            )

        self.n = int(selected["thrust"].shape[1])
        self.first_control_duration_s = float(tf / self.n)
        thrust_first = np.asarray(selected["thrust"][:, 0], dtype=float)
        thrust_magnitude = float(np.linalg.norm(thrust_first))
        max_thrust = k.max_available_thrust(
            float(state[k.STATE_M]), k.SIMULATION_DT
        )
        throttle = float(np.clip(
            thrust_magnitude / max(max_thrust, 1e-6), 0.0, 1.0
        ))
        tilt = float(np.clip(
            selected["phi_command"][0],
            -k.MAX_TILT,
            k.MAX_TILT,
        ))

        if not (math.isfinite(throttle) and math.isfinite(tilt)):
            return self._fallback(state, wind_estimate)

        self.previous_plan = selected
        self.previous_elapsed = float(elapsed)
        self.previous_command = np.array([throttle, tilt], dtype=float)
        self.last_terminal_feasible = bool(selected["terminal_feasible"])
        self.usable_plan_count += 1
        if self.last_terminal_feasible:
            self.strict_terminal_plan_count += 1
        else:
            self.relaxed_terminal_plan_count += 1
        self.last_success = True
        return throttle, tilt

    def _fallback(
        self, state: np.ndarray, wind_estimate: float
    ) -> tuple[float, float]:
        self.fallback_count += 1
        self.failed_replan_count += 1
        self.last_success = False
        self.previous_command = np.asarray(
            self.kata.backup_guidance_controller(
                state, wind_estimate, self.kata.SIMULATION_DT
            ),
            dtype=float,
        )
        return float(self.previous_command[0]), float(self.previous_command[1])
