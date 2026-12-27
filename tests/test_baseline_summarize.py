"""Saved-run analysis must rebuild the complete reference and reject mixed inputs."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from uav_city_data.baselines.io import read_json, save_json
from uav_city_data.baselines.summarize import load_runs
from test_baseline_comparison import fixture


ALGORITHMS = ("nsga2", "moead_aco", "mpmo_acs")


def saved_runs(directory):
    fixture(directory)
    for path in (directory / "evaluations").glob("*.json"):
        result = read_json(path)
        result.update(
            provenance={"instance": "instance", "environment": "city"},
            graph_options={"grid_step": 10.0},
            config={},
            budget={"max_evaluations": 1, "max_seconds": None},
        )
        save_json(path, result)


class SavedComparisonTests(unittest.TestCase):
    def test_replaced_run_rebuilds_all_sixty_metrics_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            saved_runs(directory)
            path = directory / "evaluations/moead_aco_seed0.json"
            result = read_json(path)
            result["pareto_front"] = [[0.5, 0.5, 0.5]]
            result["history"][0]["added"] = [0.5, 0.5, 0.5]
            save_json(path, result)
            untouched = directory / "evaluations/nsga2_seed0.json"
            original = untouched.read_bytes()
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uav_city_data",
                    "summarize-baselines",
                    str(directory),
                    "--plot-seeds",
                    "0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("60 saved runs", completed.stdout)
            reference = read_json(directory / "reference_front.json")
            self.assertEqual(reference["run_count"], 60)
            self.assertEqual(reference["front"], [[0.5, 0.5, 0.5]])
            source = next(
                r
                for r in reference["source_runs"]
                if r["algorithm"] == "moead_aco" and r["seed"] == 0
            )
            self.assertEqual(source["result_file"], path.relative_to(directory).as_posix())
            rows = read_json(directory / "metrics.json")["runs"]
            self.assertEqual(len(rows), 60)
            selected = next(r for r in rows if r["algorithm"] == "moead_aco" and r["seed"] == 0)
            self.assertEqual(selected["IGD"], 0)
            self.assertEqual(untouched.read_bytes(), original)
            self.assertTrue((directory / "convergence_evaluations.png").is_file())
            self.assertTrue(
                (directory / "seed_comparison/pareto_seed0_evaluations_3d.png").is_file()
            )

    def test_missing_file_fails_before_existing_summary_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            saved_runs(directory)
            previous = (directory / "reference_front.json").read_bytes()
            (directory / "evaluations/mpmo_acs_seed19.json").unlink()
            with self.assertRaisesRegex(ValueError, "Missing 1 selected result"):
                load_runs(directory, algorithms=ALGORITHMS, seeds=range(20), modes=["evaluations"])
            self.assertEqual((directory / "reference_front.json").read_bytes(), previous)

    def test_mixed_instances_budgets_configs_and_filename_identity_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            saved_runs(directory)
            path = directory / "evaluations/moead_aco_seed19.json"
            original = path.read_bytes()
            changes = [
                ({"seed": 8}, "Algorithm/seed"),
                ({"provenance": {"instance": "other", "environment": "city"}}, "Instance"),
                ({"budget": {"max_evaluations": 2, "max_seconds": None}}, "Search budgets"),
                ({"budget": {"max_evaluations": None, "max_seconds": 1}}, "Budget does not match"),
                ({"config": {"alliance_candidate_limit": 5}}, "Configs differ"),
            ]
            for change, message in changes:
                with self.subTest(change=change):
                    path.write_bytes(original)
                    result = read_json(path)
                    result.update(change)
                    save_json(path, result)
                    with self.assertRaisesRegex(ValueError, message):
                        load_runs(
                            directory, algorithms=ALGORITHMS, seeds=range(20), modes=["evaluations"]
                        )


if __name__ == "__main__":
    unittest.main()
