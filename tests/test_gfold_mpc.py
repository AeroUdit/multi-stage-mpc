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
        self.assertGreater(near_dry_threshold, full_fuel_threshold)
        self.assertGreater(full_fuel_threshold, 0.0)
        self.assertGreater(near_dry_threshold, full_fuel_threshold * 5.0)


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


class ActuatorAllocationTests(unittest.TestCase):
    def test_terminal_allocator_respects_angle_and_slew_limits(self) -> None:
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
        self.assertLessEqual(
            abs(tilt),
            kata.MAX_GIMBAL_RATE * kata.SIMULATION_DT + 1e-10,
        )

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
            [20.0, 100.0, -2.0, -60.0, mass, math.pi / 2.0],
            dtype=float,
        )
        throttle, tilt = kata.emergency_guidance_controller(
            state, wind_estimate=0.0, control_period_s=kata.SIMULATION_DT
        )
        self.assertGreater(throttle, 0.0)
        self.assertLessEqual(throttle, 1.0)
        self.assertLessEqual(abs(tilt), kata.MAX_TILT + 1e-10)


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
