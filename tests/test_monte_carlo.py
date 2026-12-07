"""Checkpoint and resume integrity tests for long Monte Carlo experiments."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from run_kata_monte_carlo import (
    CSV_FIELDS,
    build_summary,
    checkpoint_signature,
    error_row,
    is_generated_repository_path,
    load_qualification_manifest,
    load_resume_checkpoint,
    result_to_row,
    trial_seed_for,
    write_checkpoint,
)


class MonteCarloOutcomeReportingTests(unittest.TestCase):
    @staticmethod
    def make_result(landed: bool) -> SimpleNamespace:
        return SimpleNamespace(
            initial_x=4000.0,
            initial_y=25000.0,
            initial_vx=-140.0,
            initial_vy=-90.0,
            landed=landed,
            success=False,
            landing_x=4825.0,
            landing_vx=-112.0,
            landing_vy=-365.0,
            landing_theta=math.pi / 2.0 - math.radians(35.0),
            fuel_remaining=0.0,
            flight_time=240.0,
            final_altitude=0.0 if landed else 1234.0,
            optimizer_failures=50,
            optimizer_solve_count=50,
            optimizer_successful_solves=0,
            optimizer_total_nfev=0,
            optimizer_total_nit=0,
            optimizer_status_counts={"backup": 50},
            optimizer_finite_candidates=0,
            optimizer_fallback_count=50,
            optimizer_invalid_candidates=50,
            conic_solver_calls=100,
            conic_solver_optimal_calls=10,
            conic_solver_failure_calls=90,
            conic_solver_status_counts={"optimal": 10, "infeasible": 90},
        )

    def test_non_landed_terminal_state_is_not_recorded_as_touchdown(self) -> None:
        row = result_to_row(1, 123, self.make_result(landed=False))
        self.assertEqual(row["landed"], 0)
        self.assertEqual(row["success"], 0)
        self.assertEqual(row["landing_x_m"], "")
        self.assertEqual(row["absolute_landing_offset_m"], "")
        self.assertEqual(row["touchdown_vx_m_s"], "")
        self.assertEqual(row["absolute_touchdown_vx_m_s"], "")
        self.assertEqual(row["touchdown_vy_m_s"], "")
        self.assertEqual(row["absolute_touchdown_vy_m_s"], "")
        self.assertEqual(row["landing_theta_rad"], "")
        self.assertEqual(row["landing_tilt_deg"], "")
        self.assertEqual(row["terminal_x_m"], 4825.0)
        self.assertEqual(row["terminal_offset_m"], 4825.0)
        self.assertEqual(row["terminal_vx_m_s"], -112.0)
        self.assertEqual(row["terminal_vy_m_s"], -365.0)
        self.assertAlmostEqual(row["terminal_tilt_deg"], 35.0, places=10)
        self.assertEqual(row["final_altitude_m"], 1234.0)

    def test_landed_trial_populates_touchdown_and_terminal_metrics(self) -> None:
        row = result_to_row(1, 123, self.make_result(landed=True))
        self.assertEqual(row["landed"], 1)
        self.assertEqual(row["landing_x_m"], 4825.0)
        self.assertEqual(row["absolute_landing_offset_m"], 4825.0)
        self.assertEqual(row["touchdown_vx_m_s"], -112.0)
        self.assertEqual(row["touchdown_vy_m_s"], -365.0)
        self.assertAlmostEqual(row["landing_tilt_deg"], 35.0, places=10)
        self.assertEqual(row["terminal_offset_m"], 4825.0)

    def test_no_touchdown_trial_is_excluded_from_landing_metric_means(self) -> None:
        row = result_to_row(1, 123, self.make_result(landed=False))
        summary = build_summary([row], 20261206, 1, 1.0)
        performance = summary["performance_metrics"]
        terminal = summary["terminal_state_metrics"]
        self.assertEqual(performance["landing_metric_sample_count"], 0)
        self.assertIsNone(performance["absolute_landing_offset_m"]["mean"])
        self.assertIsNone(performance["absolute_touchdown_vx_m_s"]["mean"])
        self.assertEqual(terminal["terminal_state_sample_count"], 1)
        self.assertEqual(terminal["absolute_terminal_offset_m"]["mean"], 4825.0)
        self.assertEqual(terminal["terminal_vy_m_s"]["mean"], -365.0)
        self.assertAlmostEqual(terminal["terminal_tilt_deg"]["mean"], 35.0, places=10)


class MonteCarloResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.csv_path = self.root / "trials.csv"
        self.checkpoint_path = self.root / "summary.json.checkpoint.json"
        self.trial_numbers = [1, 2, 3]
        self.base_seed = 20261206
        self.trajectory_dir = self.root / "trajectories"
        self.signature = checkpoint_signature(
            {
                "source_revision": "abc123",
                "base_random_seed": self.base_seed,
                "solver": "CLARABEL",
            },
            self.trial_numbers,
            True,
            self.trajectory_dir,
            self.csv_path,
            self.root / "summary.json",
            self.root / "average.png",
            False,
            self.root / "histogram.png",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_rows(self, rows: list[dict[str, object]]) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_empty_resume_starts_with_no_existing_rows(self) -> None:
        rows, seen, elapsed = load_resume_checkpoint(
            self.csv_path,
            self.checkpoint_path,
            self.signature,
            self.trial_numbers,
            self.base_seed,
        )
        self.assertEqual(rows, [])
        self.assertEqual(seen, set())
        self.assertEqual(elapsed, 0.0)

    def test_resume_loads_rows_and_cumulative_elapsed_time(self) -> None:
        write_checkpoint(self.checkpoint_path, self.signature, 123.5)
        row = error_row(
            2,
            trial_seed_for(self.base_seed, 1),
            RuntimeError("preserved simulation failure"),
        )
        self._write_rows([row])

        rows, seen, elapsed = load_resume_checkpoint(
            self.csv_path,
            self.checkpoint_path,
            self.signature,
            self.trial_numbers,
            self.base_seed,
        )
        self.assertEqual(seen, {2})
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0]["trial"]), 2)
        self.assertEqual(rows[0]["status"], "simulation_error")
        self.assertEqual(elapsed, 123.5)

    def test_resume_rejects_a_different_source_revision_or_configuration(self) -> None:
        write_checkpoint(self.checkpoint_path, self.signature, 10.0)
        changed = dict(self.signature)
        changed["experiment"] = dict(self.signature["experiment"])
        changed["experiment"]["source_revision"] = "different-commit"
        with self.assertRaises(ValueError):
            load_resume_checkpoint(
                self.csv_path,
                self.checkpoint_path,
                changed,
                self.trial_numbers,
                self.base_seed,
            )

    def test_resume_rejects_wrong_trial_seed(self) -> None:
        write_checkpoint(self.checkpoint_path, self.signature, 10.0)
        row = error_row(1, 123, RuntimeError("seed mismatch"))
        self._write_rows([row])
        with self.assertRaises(ValueError):
            load_resume_checkpoint(
                self.csv_path,
                self.checkpoint_path,
                self.signature,
                self.trial_numbers,
                self.base_seed,
            )

    def test_resume_rejects_checkpoint_claims_missing_from_csv(self) -> None:
        write_checkpoint(
            self.checkpoint_path, self.signature, 10.0, completed_trial_indices={1, 2}
        )
        row = error_row(
            1, trial_seed_for(self.base_seed, 0), RuntimeError("retained row")
        )
        self._write_rows([row])
        with self.assertRaises(ValueError):
            load_resume_checkpoint(
                self.csv_path,
                self.checkpoint_path,
                self.signature,
                self.trial_numbers,
                self.base_seed,
            )

    def test_resume_allows_csv_row_flushed_before_checkpoint_update(self) -> None:
        # Simulate a process interruption after CSV.flush() but before the
        # sidecar checkpoint was atomically replaced.
        write_checkpoint(
            self.checkpoint_path, self.signature, 10.0, completed_trial_indices=set()
        )
        row = error_row(
            2, trial_seed_for(self.base_seed, 1), RuntimeError("flushed row")
        )
        self._write_rows([row])
        rows, seen, _ = load_resume_checkpoint(
            self.csv_path,
            self.checkpoint_path,
            self.signature,
            self.trial_numbers,
            self.base_seed,
        )
        self.assertEqual(seen, {2})
        self.assertEqual(int(rows[0]["trial"]), 2)

    def test_resume_rejects_a_different_output_path(self) -> None:
        write_checkpoint(self.checkpoint_path, self.signature, 10.0)
        changed = dict(self.signature)
        changed["output_paths"] = dict(self.signature["output_paths"])
        changed["output_paths"]["csv"] = str(self.root / "different.csv")
        with self.assertRaises(ValueError):
            load_resume_checkpoint(
                self.csv_path,
                self.checkpoint_path,
                changed,
                self.trial_numbers,
                self.base_seed,
            )

    def _write_go_manifest(self, fingerprint: str = "fingerprint-abc") -> Path:
        manifest_path = self.root / "KATA_MPC_500_RUN_GO.json"
        case = {
            "attempted_trials": 10,
            "completed_trials": 10,
            "successful_trials": 10,
            "simulation_errors": 0,
            "backup_guidance_calls": 0,
            "all_touchdown_limits_passed": True,
        }
        six = dict(case)
        six["attempted_trials"] = 6
        six["completed_trials"] = 6
        six["successful_trials"] = 6
        manifest_path.write_text(
            json.dumps({
                "schema_version": 1,
                "status": "GO",
                "code_fingerprint": fingerprint,
                "acceptance": {
                    "ten_trial": case,
                    "six_seed_replay": six,
                },
                "workflow": {"run_id": "12345"},
            }),
            encoding="utf-8",
        )
        return manifest_path

    def test_repository_fingerprint_excludes_machine_generated_caches(self) -> None:
        self.assertTrue(is_generated_repository_path("results/run.csv"))
        self.assertTrue(is_generated_repository_path("tests/__pycache__/test_mpc.pyc"))
        self.assertTrue(is_generated_repository_path(".pytest_cache/v/cache/nodeids"))
        self.assertTrue(is_generated_repository_path(".venv/lib/python/site-packages/package.py"))
        self.assertTrue(is_generated_repository_path(".coverage"))
        self.assertFalse(is_generated_repository_path("tests/test_monte_carlo.py"))
        self.assertFalse(is_generated_repository_path(".github/workflows/mpc-diagnostic.yml"))

    def test_qualification_manifest_accepts_only_matching_full_gate(self) -> None:
        path = self._write_go_manifest()
        manifest = load_qualification_manifest(path, "fingerprint-abc")
        self.assertEqual(manifest["status"], "GO")

    def test_qualification_manifest_rejects_different_code_fingerprint(self) -> None:
        path = self._write_go_manifest("old-fingerprint")
        with self.assertRaises(ValueError):
            load_qualification_manifest(path, "new-fingerprint")

    def test_qualification_manifest_rejects_any_fallback(self) -> None:
        path = self._write_go_manifest()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["acceptance"]["ten_trial"]["backup_guidance_calls"] = 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_qualification_manifest(path, "fingerprint-abc")

    def test_resume_rejects_duplicate_trial_rows(self) -> None:
        write_checkpoint(self.checkpoint_path, self.signature, 10.0)
        seed = trial_seed_for(self.base_seed, 0)
        self._write_rows([
            error_row(1, seed, RuntimeError("first")),
            error_row(1, seed, RuntimeError("duplicate")),
        ])
        with self.assertRaises(ValueError):
            load_resume_checkpoint(
                self.csv_path,
                self.checkpoint_path,
                self.signature,
                self.trial_numbers,
                self.base_seed,
            )


if __name__ == "__main__":
    unittest.main()
