"""Selection semantics, terrain reconstruction and saved-result plotting CLI."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from uav_city_data.visualization.plot_baseline_result import (
    Scene,
    load_context,
    result_front,
    select_solutions,
)


def fixture():
    instance = {
        "Sp": [0, 0],
        "UAV": [{"Uid": 7}],
        "tasks": [{"Tid": 10, "Tp": [20, 0]}, {"Tid": 50, "Tp": [40, 0]}],
    }
    city = {
        "map_meta": {"bounds_local": {"min_x": -10, "max_x": 50, "min_y": -10, "max_y": 10}},
        "air_layers": {"low": {"z": 10}, "high": {"z": 50}},
        "building_features": [],
        "road_segments": [],
        "terrain_field": {
            "grid": {
                "shape": [2, 2],
                "x_min_m": -10,
                "x_max_m": 50,
                "y_min_m": -10,
                "y_max_m": 10,
                "spacing_x_m": 60,
                "spacing_y_m": 20,
            },
            "elevation_m": [[100, 130], [100, 130]],
        },
    }
    solution = {
        "uav_paths": {
            "7": [
                {"Start": "Sp", "End": 10, "layer": "low", "path": [[0, 0], [20, 0]]},
                {"Start": 10, "End": 50, "layer": "high", "path": [[20, 0], [40, 0]]},
            ]
        }
    }
    front = [[1, 5, 4], [2, 2, 3], [3, 4, 1]]
    result = {
        "algorithm": "fixture",
        "pareto_front": front,
        "solutions": [
            {
                "_feasible": True,
                "F1_makespan": f1,
                "F2_total_energy": f2,
                "F3_total_risk": f3,
                "solution": copy.deepcopy(solution),
            }
            for f1, f2, f3 in front
        ],
    }
    return instance, city, result


class BaselinePlotTests(unittest.TestCase):
    def test_selection_matches_saved_indices_and_deduplicates_extremes(self):
        front = np.array([[1, 5, 4], [2, 2, 3], [3, 4, 1]])
        self.assertEqual(select_solutions(front), {0: ["F1 min"], 1: ["F2 min"], 2: ["F3 min"]})
        self.assertEqual(select_solutions(front, "f2"), {1: ["F2 min"]})
        self.assertEqual(select_solutions(front, "index", index=2), {2: ["Specified"]})
        self.assertEqual(
            select_solutions(front, "random", seed=17), select_solutions(front, "random", seed=17)
        )
        self.assertEqual(
            select_solutions(np.array([[1, 1, 1], [1, 2, 3]])), {0: ["F1 min", "F2 min", "F3 min"]}
        )
        with self.assertRaises(ValueError):
            select_solutions(front, "index", index=3)
        with self.assertRaises(ValueError):
            select_solutions(front, "f1", index=0)

    def test_front_alignment_and_empty_result_errors(self):
        _, _, result = fixture()
        np.testing.assert_array_equal(result_front(result), result["pareto_front"])
        result["pareto_front"].reverse()
        with self.assertRaisesRegex(ValueError, "do not match"):
            result_front(result)
        with self.assertRaisesRegex(ValueError, "no feasible"):
            result_front({"solutions": []})

    def test_terrain_following_agl_and_separate_takeoff_landing(self):
        instance, city, result = fixture()
        scene = Scene(instance, city)
        routes = scene.routes(result["solutions"][0])
        self.assertEqual([x[0] for x in routes[7]], ["low", "high"])
        cruise, takeoff, landing = scene.lift(routes[7][0][1], "low")
        np.testing.assert_allclose(cruise[:, 2], 105 + cruise[:, 0] / 2 + 10)
        np.testing.assert_allclose(takeoff[:, 2], [105, 115])
        np.testing.assert_allclose(landing[:, 2], [125, 115])
        high, _, _ = scene.lift(routes[7][1][1], "high")
        np.testing.assert_allclose(high[[0, -1], 2], [165, 175])
        # Do not insert a diagonal flight between the separate layer segments.
        self.assertEqual(len(routes[7]), 2)
        city.pop("terrain_field")
        flat = Scene(instance, city).lift(routes[7][0][1], "low")[0]
        np.testing.assert_allclose(flat[:, 2], 10)

    def test_wrong_instance_and_invalid_paths_fail(self):
        instance, city, result = fixture()
        instance["tasks"][0]["Tp"] = [19, 0]
        with self.assertRaisesRegex(ValueError, "endpoints disagree"):
            Scene(instance, city).routes(result["solutions"][0])
        instance, city, result = fixture()
        result["solutions"][0]["solution"]["uav_paths"]["7"][0]["layer"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Invalid path or layer"):
            Scene(instance, city).routes(result["solutions"][0])

    def test_cli_all_plots_and_front_only_without_map(self):
        instance, city, result = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            instance["environment_ref"] = "city.json"
            for filename, value in (("instance.json", instance), ("city.json", city)):
                (root / filename).write_text(json.dumps(value))
            result["provenance"] = {"instance": "instance.json"}
            result_path = root / "result.json"
            result_path.write_text(json.dumps(result))
            _, _, ip, ep = load_context(result, result_path)
            self.assertEqual(ip, root / "instance.json")
            self.assertEqual(ep, root / "city.json")
            base = [sys.executable, "-m", "uav_city_data", "plot-baseline", str(result_path)]
            completed = subprocess.run(
                base + ["--dpi", "40", "--select", "f1"], capture_output=True, text=True
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            directory = root / "result_plots"
            manifest = json.loads((directory / "selected_solutions.json").read_text())
            self.assertEqual(manifest["selected_solutions"][0]["solution_index"], 0)
            self.assertEqual(len(manifest["plots"]), 3)
            for name in manifest["plots"]:
                self.assertGreater((directory / name).stat().st_size, 100)
            result.pop("provenance")
            result_path.write_text(json.dumps(result))
            completed = subprocess.run(
                base + ["--plots", "front", "--dpi", "40"], capture_output=True, text=True
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
