"""Checkpoint and resume integrity tests for long Monte Carlo experiments."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from run_kata_monte_carlo import (
    CSV_FIELDS,
    checkpoint_signature,
    error_row,
    load_resume_checkpoint,
    trial_seed_for,
    write_checkpoint,
)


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
