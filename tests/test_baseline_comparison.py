"""Selected-seed plots must retain the complete 60-run reference and scales."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from uav_city_data.baselines.experiments import summarize
from uav_city_data.baselines.io import read_json, save_json
from uav_city_data.baselines.metrics import hypervolume, igd
from uav_city_data.schema import MODEL_NAME, INSTANCE_SCHEMA_VERSION, RESULT_SCHEMA_VERSION
from uav_city_data.visualization.plot_baseline_comparison import plot_seed_comparison


def fixture(directory):
    runs = []
    for seed in range(20):
        for index, algorithm in enumerate(("nsga2", "moead_aco", "mpmo_acs")):
            values = [10 + seed + index, 30 - seed + index, 50 + index]
            if seed == 19 and algorithm == "mpmo_acs":
                values = [1, 1, 1]  # Only the last file contributes to R.
            result = {
                "algorithm": algorithm,
                "seed": seed,
                "schema_version": RESULT_SCHEMA_VERSION,
                "instance_schema_version": INSTANCE_SCHEMA_VERSION,
                "model": MODEL_NAME,
                "pareto_front": [values],
                "solutions": [{"_feasible": True}],
                "evaluations": 1,
                "feasible_evaluations": 1,
                "search_seconds": 0.01,
                "history": [
                    {"added": values, "evaluations": 1, "seconds": 0.01, "archive_size": 1}
                ],
            }
            path = directory / "evaluations" / f"{algorithm}_seed{seed}.json"
            save_json(path, result)
            runs.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "mode": "evaluations",
                    "result": result,
                    "source": {"result_file": path.relative_to(directory).as_posix()},
                }
            )
    summarize(directory, runs, make_plots=False)
    return runs


class SeedComparisonTests(unittest.TestCase):
    def test_sixty_file_reference_and_selected_seed_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            runs = fixture(directory)
            reference = read_json(directory / "reference_front.json")
            self.assertEqual(reference["run_count"], 60)
            self.assertEqual(len(reference["source_runs"]), 60)
            np.testing.assert_array_equal(reference["front"], [[1, 1, 1]])
            unchanged = {
                name: (directory / name).read_bytes()
                for name in ("reference_front.json", "metrics.json", "summary.csv")
            }
            manifest = plot_seed_comparison(
                directory, seed=0, dpi=45, formats=("png",), show_reference=True
            )
            self.assertEqual(manifest["reference_run_count"], 60)
            self.assertEqual(manifest["reference_point_count"], 1)
            self.assertEqual(len(manifest["plots"]), 2)
            lower, scale = np.array(reference["lower"]), np.array(reference["scale"])
            for run, selected in zip(runs[:3], manifest["selected_runs"]):
                front = (np.array(run["result"]["pareto_front"]) - lower) / scale
                self.assertAlmostEqual(
                    selected["metrics"]["HV"],
                    hypervolume(front, reference["hv_reference_normalized"]),
                )
                self.assertAlmostEqual(selected["metrics"]["IGD"], igd(front, [[0, 0, 0]]))
                self.assertGreater(selected["metrics"]["IGD"], 0)
            for name, content in unchanged.items():
                self.assertEqual((directory / name).read_bytes(), content)
            with (directory / "summary.csv").open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary), 3)
            self.assertTrue(all(row["runs"] == "20" for row in summary))
            for name in manifest["plots"]:
                self.assertGreater((directory / "seed_comparison" / name).stat().st_size, 100)

    def test_missing_seed_modified_results_and_stale_metrics_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fixture(directory)
            with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
                plot_seed_comparison(directory, seed=20)
            path = directory / "evaluations/nsga2_seed0.json"
            original = path.read_bytes()
            result = read_json(path)
            result["evaluations"] = 2
            save_json(path, result)
            with self.assertRaisesRegex(ValueError, "changed since"):
                plot_seed_comparison(directory)
            path.write_bytes(original)
            metrics = read_json(directory / "metrics.json")
            metrics["runs"][0]["IGD"] = 0
            save_json(directory / "metrics.json", metrics)
            with self.assertRaisesRegex(ValueError, "IGD disagrees"):
                plot_seed_comparison(directory)

    def test_cli_uses_full_reference_and_writes_seed_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fixture(directory)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uav_city_data",
                    "plot-baseline-comparison",
                    str(directory),
                    "--seed",
                    "0",
                    "--formats",
                    "png",
                    "--dpi",
                    "40",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("reference from 60 runs", completed.stdout)
            self.assertTrue((directory / "seed_comparison/seed0_evaluations_metrics.csv").exists())
            manifest = read_json(directory / "seed_comparison/seed0_evaluations_manifest.json")
            self.assertEqual(manifest["algorithms"], ["nsga2", "moead_aco", "mpmo_acs"])


if __name__ == "__main__":
    unittest.main()
