"""Regression tests for the G-FOLD-inspired 2-D powered-descent guidance."""

from __future__ import annotations

import math
import unittest

import numpy as np

import KATA_Base_Framework_MPC as kata
from gfold_mpc import GfoldInspiredMPC


class IgnitionTriggerTests(unittest.TestCase):
    def test_ignition_threshold_uses_current_propellant_and_tilt_margin(self) -> None:
        state = np.array(
            [0.0, 500.0, 0.0, -50.0,
             kata.DRY_MASS + kata.MAIN_FUEL_START + kata.RESERVE_FUEL_START,
             math.pi / 2.0],
            dtype=float,
        )
        full_fuel_threshold = kata.ignition_threshold(state)
        state[kata.STATE_M] = kata.DRY_MASS + 1.0
        near_dry_threshold = kata.ignition_threshold(state)
        self.assertGreater(full_fuel_threshold, 0.0)
        self.assertTrue(math.isinf(near_dry_threshold))


class WindEstimatorTests(unittest.TestCase):
    def test_wind_measurement_is_delayed_and_filtered(self) -> None:
        estimator = kata.DelayedWindEstimator(
            measurement_std=0.0,
            delay_s=0.4,
            filter_time_constant_s=0.5,
        )
        rng = np.random.default_rng(17)
        self.assertEqual(estimator.observe(0.0, 10.0, rng), 0.0)
        self.assertEqual(estimator.observe(0.2, 10.0, rng), 0.0)
        estimate = estimator.observe(0.4, 10.0, rng)
        self.assertGreater(estimate, 0.0)
        self.assertLess(estimate, 10.0)
        estimator.observe(0.6, -10.0, rng)
        later_estimate = estimator.observe(0.8, -10.0, rng)
        self.assertGreater(later_estimate, estimate)
        self.assertLess(estimator.observe(1.0, -10.0, rng), later_estimate)


class DescentEnvelopeTests(unittest.TestCase):
    def test_descent_speed_envelope_uses_permitted_tilt_at_handover(self) -> None:
        mass = kata.DRY_MASS + kata.MAIN_FUEL_START + kata.RESERVE_FUEL_START
        altitude = kata.TERMINAL_CONTROL_ALTITUDE
        permitted_tilt = kata.terminal_attitude_tilt_limit(altitude)
        available_thrust = kata.max_available_thrust(mass, kata.SIMULATION_DT)
        vertical_acceleration = (
            available_thrust / mass * math.cos(permitted_tilt)
        )
        safe_net_deceleration = kata.BRAKING_SAFETY_FRACTION * max(
            0.0, vertical_acceleration - kata.G
        )
        expected_speed = min(
            kata.MAX_REFERENCE_DESCENT_SPEED,
            math.sqrt(
                kata.TARGET_TOUCHDOWN_SPEED ** 2
                + 2.0 * safe_net_deceleration * (altitude - 5.0)
            ),
        )
        actual_speed = abs(kata.target_descent_velocity(altitude, mass))
        self.assertAlmostEqual(actual_speed, expected_speed, places=10)

        # At handover the permitted 35-degree thrust tilt reduces vertical
        # braking authority relative to the old vertical-thrust assumption.
        vertical_only_deceleration = max(
            0.0, available_thrust / mass - kata.G
        ) * kata.BRAKING_SAFETY_FRACTION
        vertical_only_speed = math.sqrt(
            kata.TARGET_TOUCHDOWN_SPEED ** 2
            + 2.0 * vertical_only_deceleration * (altitude - 5.0)
        )
        self.assertLess(actual_speed, vertical_only_speed)

    def test_descent_speed_envelope_retains_touchdown_target_at_ground(self) -> None:
        mass = kata.DRY_MASS + kata.MAIN_FUEL_START + kata.RESERVE_FUEL_START
        self.assertAlmostEqual(
            abs(kata.target_descent_velocity(0.0, mass)),
            kata.TARGET_TOUCHDOWN_SPEED,
            places=12,
        )


class ActuatorAllocationTests(unittest.TestCase):
    def test_terminal_allocator_uses_setpoint_while_plant_enforces_slew(self) -> None:
        mass = 40_000.0
        state = np.array(
            [100.0, 300.0, -20.0, -35.0, mass, math.pi / 2.0],
            dtype=float,
        )
        throttle, tilt = kata.allocate_rate_limited_thrust(
            state,
            desired_ax=100.0,
            desired_ay=20.0,
            wind_estimate=0.0,
            control_period_s=kata.SIMULATION_DT,
        )
        self.assertTrue(math.isfinite(throttle))
        self.assertTrue(math.isfinite(tilt))
        self.assertGreaterEqual(throttle, 0.0)
        self.assertLessEqual(throttle, 1.0)
        self.assertLessEqual(abs(tilt), kata.MAX_TILT + 1e-10)
        self.assertGreater(
            abs(tilt), kata.MAX_GIMBAL_RATE * kata.SIMULATION_DT
        )

        updated = kata.integrate_state(
            state, throttle, tilt, kata.SIMULATION_DT, wind_x=0.0
        )
        actual_change = abs(updated[kata.STATE_THETA] - state[kata.STATE_THETA])
        self.assertLessEqual(
            actual_change,
            kata.MAX_GIMBAL_RATE * kata.SIMULATION_DT + 1e-10,
        )
        target = math.pi / 2.0 - tilt
        self.assertAlmostEqual(
            updated[kata.STATE_THETA],
            kata.gimbal_angle_response(
                state[kata.STATE_THETA], target, kata.SIMULATION_DT
            ),
            places=12,
        )

    def test_gimbal_response_is_rate_saturated_then_first_order(self) -> None:
        initial = math.pi / 2.0
        target = initial + math.radians(30.0)
        at_0_2 = kata.gimbal_angle_response(initial, target, 0.2)
        at_1_5 = kata.gimbal_angle_response(initial, target, 1.5)
        self.assertAlmostEqual(
            math.degrees(at_0_2 - initial), 4.0, places=10
        )
        expected_after_saturation = 10.0 + 20.0 * (1.0 - math.exp(-1.0))
        self.assertAlmostEqual(
            math.degrees(at_1_5 - initial),
            expected_after_saturation,
            places=8,
        )

    def test_average_direction_inverse_accounts_for_actuator_attenuation(self) -> None:
        initial = math.pi / 2.0
        desired_average = initial - math.radians(1.0)
        duration = 0.2
        target, gain = kata.gimbal_target_for_average_direction(
            initial, desired_average, duration
        )
        average_vector = kata.gimbal_average_thrust_vector(
            initial, target, duration
        )
        recovered_angle = math.atan2(average_vector[1], average_vector[0])
        self.assertAlmostEqual(recovered_angle, desired_average, places=5)
        self.assertGreater(gain, 0.0)
        self.assertLessEqual(gain, 1.0)
        self.assertAlmostEqual(gain, float(np.linalg.norm(average_vector)), places=12)

    def test_terminal_attitude_envelope_fades_to_touchdown_limit(self) -> None:
        ground_limit = kata.terminal_attitude_tilt_limit(0.0)
        handover_limit = kata.terminal_attitude_tilt_limit(
            kata.TERMINAL_CONTROL_ALTITUDE
        )
        self.assertAlmostEqual(
            ground_limit, math.radians(kata.LANDING_TILT_TOL_DEG), places=12
        )
        self.assertAlmostEqual(handover_limit, kata.MAX_TILT, places=12)
        self.assertGreater(handover_limit, ground_limit)

    def test_emergency_guidance_is_not_zero_thrust_when_braking_is_needed(self) -> None:
        mass = 40_000.0
        state = np.array(
            [1000.0, 50.0, -100.0, -60.0, mass, math.pi / 2.0],
            dtype=float,
        )
        throttle, tilt = kata.emergency_guidance_controller(
            state, wind_estimate=0.0, control_period_s=kata.SIMULATION_DT
        )
        self.assertGreater(throttle, 0.0)
        self.assertLessEqual(throttle, 1.0)
        self.assertLessEqual(
            abs(tilt),
            kata.terminal_attitude_tilt_limit(state[kata.STATE_Y]) + 1e-10,
        )


class ConvexGuidanceTests(unittest.TestCase):
    def test_soCP_formulation_is_dcp_and_has_physical_constraints(self) -> None:
        state = np.array(
            [1.0, 23.6, -0.5, -10.0, 40_000.0, math.pi / 2.0],
            dtype=float,
        )
        dt, _ = GfoldInspiredMPC._grid(4.0, 0.2)
        aero = np.zeros((2, len(dt)), dtype=float)
        reference = np.zeros((2, len(dt)), dtype=float)
        problem, variables = GfoldInspiredMPC._build_solve(
            state, dt, aero, reference
        )
        self.assertTrue(problem.is_dcp())
        self.assertIn("z", variables)
        self.assertEqual(variables["u"].shape, (2, len(dt)))
        self.assertEqual(variables["gamma"].shape, (len(dt),))

    def test_active_acceleration_tracks_mass_change(self) -> None:
        controller = GfoldInspiredMPC()
        controller.last_success = True
        controller.active_acceleration = 15.0
        controller.active_tilt_command = math.radians(2.0)
        state = np.array(
            [0.0, 100.0, 0.0, -10.0, 40_000.0, math.pi / 2.0],
            dtype=float,
        )
        throttle_at_initial_mass, tilt = controller.track_command(state, 0.0)
        state[kata.STATE_M] = 35_000.0
        throttle_after_burn, _ = controller.track_command(state, 0.0)
        self.assertGreater(throttle_at_initial_mass, throttle_after_burn)
        self.assertAlmostEqual(tilt, math.radians(2.0), places=10)

    def test_infeasible_socp_uses_recovery_mpc_command(self) -> None:
        controller = GfoldInspiredMPC()
        state = np.array(
            [1000.0, 25_000.0, -140.0, -90.0, 49_600.0, math.pi / 2.0],
            dtype=float,
        )
        socp_call_count = [0]

        def reject_socp(*args, **kwargs):
            del args, kwargs
            socp_call_count[0] += 1
            return None

        controller._solve_fixed_time = reject_socp

        def recovery_solve(observed_state: np.ndarray, wind_estimate: float) -> tuple[float, float]:
            del observed_state, wind_estimate
            controller.recovery_mpc.finite_candidate_count += 1
            controller.recovery_mpc.previous_command = np.array([0.35, math.radians(4.0)])
            return 0.35, math.radians(4.0)

        controller.recovery_mpc.solve = recovery_solve
        throttle, tilt = controller.solve(
            state, wind_estimate=0.0, current_time_s=0.0, control_period_s=3.0
        )

        self.assertAlmostEqual(throttle, 0.35)
        self.assertAlmostEqual(tilt, math.radians(4.0))
        self.assertFalse(controller.last_success)
        self.assertEqual(controller.fallback_count, 1)
        self.assertEqual(controller.recovery_plan_calls, 1)
        self.assertEqual(controller.recovery_finite_candidates, 1)
        self.assertTrue(controller.recovery_command_valid)
        self.assertTrue(controller.recovery_mode_active)
        self.assertEqual(controller.track_command(state, 0.0), (throttle, tilt))

        # A later guidance update stays in the recovery-MPC mode rather than
        # retrying the known-infeasible SOCP at every control cycle.
        throttle_next, tilt_next = controller.solve(
            state, wind_estimate=0.0, current_time_s=3.0, control_period_s=3.0
        )
        self.assertAlmostEqual(throttle_next, 0.35)
        self.assertAlmostEqual(tilt_next, math.radians(4.0))
        self.assertEqual(controller.recovery_plan_calls, 2)
        self.assertEqual(controller.recovery_finite_candidates, 2)
        self.assertEqual(controller.fallback_count, 2)
        self.assertEqual(controller.solve_count, 2)
        self.assertEqual(socp_call_count[0], 3)

    def test_initial_scvx_reference_is_a_slew_feasible_coast_to_brake_path(self) -> None:
        controller = GfoldInspiredMPC()
        state = np.array(
            [4000.0, 25000.0, -140.0, -90.0, 49_600.0, math.pi / 2.0],
            dtype=float,
        )
        dt, _ = controller._grid(150.0, 3.0)
        controls = controller._initial_reference_controls(
            state, dt, wind_estimate=0.0
        )
        self.assertEqual(controls.shape, (2, len(dt)))
        self.assertTrue(np.all(np.isfinite(controls)))
        norms = np.linalg.norm(controls, axis=0)
        self.assertGreater(float(np.min(controls[1, :])), 0.0)
        self.assertLessEqual(
            float(np.max(np.abs(controls[0, :]) - math.tan(kata.MAX_TILT) * controls[1, :])),
            1e-5,
        )
        self.assertLessEqual(float(np.max(norms)), kata.TARGET_MAX_G * kata.G)
        self.assertTrue(
            controller._slew_is_consistent(
                controls, state[kata.STATE_THETA], dt
            )
        )

    def test_initial_reference_does_not_start_from_a_ground_crossing_coast(self) -> None:
        controller = GfoldInspiredMPC()
        state = np.array(
            [4000.0, 25000.0, -140.0, -90.0, 49_600.0, math.pi / 2.0],
            dtype=float,
        )
        dt, _ = controller._grid(150.0, 3.0)
        controls = controller._initial_reference_controls(state, dt, wind_estimate=0.0)
        aero = controller._reference_aerodynamics(state, controls, dt, wind_estimate=0.0)
        # The seeded path has a nonzero, physically directed vertical thrust
        # throughout the descent; it must not be the previous all-zero coast.
        self.assertTrue(np.all(np.isfinite(aero)))
        self.assertGreater(float(np.linalg.norm(controls[:, 0])), 0.05)
        self.assertGreater(float(np.mean(controls[1, :])), 1.0)

    def test_fixed_time_socp_solves_a_local_feasible_case(self) -> None:
        controller = GfoldInspiredMPC()
        state = np.array(
            [1.0, 23.6, -0.5, -10.0, 40_000.0, math.pi / 2.0],
            dtype=float,
        )
        solution = controller._solve_fixed_time(
            state0=state,
            wind_estimate=0.0,
            time_of_flight_s=4.0,
            control_period_s=0.2,
            elapsed_since_last_s=0.0,
        )
        self.assertIsNotNone(solution)
        assert solution is not None
        self.assertLessEqual(solution["terminal_position_error"], 0.03)
        self.assertLessEqual(solution["terminal_velocity_error"], 0.03)
        self.assertTrue(
            controller._slew_is_consistent(
                solution["controls"], state[kata.STATE_THETA], solution["dt"]
            )
        )

    def test_log_mass_fuel_dynamics_match_constant_acceleration_identity(self) -> None:
        mass0 = 40_000.0
        acceleration = 12.0
        duration = 8.0
        expected_mass = mass0 * math.exp(
            -duration * acceleration / (kata.ISP_SEA * kata.G0)
        )
        z0 = math.log(mass0)
        z1 = z0 - duration * acceleration / (kata.ISP_SEA * kata.G0)
        self.assertAlmostEqual(math.exp(z1), expected_mass, places=9)
        self.assertGreater(expected_mass, kata.DRY_MASS)


if __name__ == "__main__":
    unittest.main()
