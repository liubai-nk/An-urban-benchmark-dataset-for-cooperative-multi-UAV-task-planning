"""Public solver contracts, extension registration and instance-driven physics."""

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import (
    SearchBudget,
    get_algorithm,
    list_algorithms,
    load_instance,
    load_result,
    register_algorithm,
    save_json,
    solve_baseline,
    validate_instance,
)
from uav_city_data.baselines.common import (
    AssignmentProblem,
    BudgetExhausted,
    Genome,
    OBJECTIVES,
    SearchRun,
)
from uav_city_data.benchmarks.generate_data import (
    Config,
    flight_energy_fields,
    make_random_instance,
)
from uav_city_data.core.muta_core import _segment_metrics_with_fixed_layer, evaluate_solution
from uav_city_data.paths import ROOT
from uav_city_data.schema import MODEL_NAME, RESULT_SCHEMA_VERSION


class PublicAPITests(unittest.TestCase):
    def setUp(self):
        self.instance, self.city = small_instance()

    def test_all_solvers_share_progress_result_schema_and_reproducibility(self):
        configs = {
            "nsga2": {"population_size": 4},
            "moead_aco": {"weight_divisions": 1, "group_divisions": 1},
            "mpmo_acs": {"colony_size": 1},
        }
        for name, config in configs.items():
            with self.subTest(name=name):
                events = []
                result = solve_baseline(
                    name,
                    self.instance,
                    self.city,
                    config=config,
                    budget=SearchBudget(30),
                    seed=19,
                    progress=events.append,
                )
                other = solve_baseline(
                    name, self.instance, self.city, config=config, budget=SearchBudget(30), seed=19
                )
                np.testing.assert_array_equal(result["pareto_front"], other["pareto_front"])
                self.assertEqual(result["schema_version"], RESULT_SCHEMA_VERSION)
                self.assertEqual(result["model"], MODEL_NAME)
                self.assertEqual(result["evaluations"], 30)
                self.assertNotIn("problem_config", result)
                self.assertEqual(len(events), 31)
                self.assertEqual(events[-1]["event"], "finished")
                self.assertEqual(events[-1]["evaluations"], 30)
                self.assertEqual(events[-1]["seconds"], result["search_seconds"])
                self.assertEqual([e["evaluations"] for e in events[:-1]], list(range(1, 31)))
                for uid, parameters in result["effective_uav_parameters"].items():
                    record = next(u for u in self.instance["UAV"] if u["Uid"] == uid)
                    self.assertEqual(parameters["climb_speed_m_s"], record["climb_speed_m_s"])
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "result.json"
                    save_json(path, result)
                    restored = load_result(path)
                    np.testing.assert_array_equal(restored["pareto_front"], result["pareto_front"])

    def test_registered_solver_uses_existing_evaluation_and_results(self):
        @dataclass(frozen=True)
        class RandomConfig:
            pass

        def random_search(
            instance,
            city_map,
            *,
            config=None,
            budget=None,
            seed=0,
            prebuilt_graphs=None,
            progress=None,
            **graph_options,
        ):
            problem = AssignmentProblem(
                instance, city_map, prebuilt_graphs=prebuilt_graphs, **graph_options
            )
            run = SearchRun(problem, budget or SearchBudget(), seed, progress)
            try:
                while True:
                    run.evaluate(problem.random_genome(run.rng))
            except BudgetExhausted:
                pass
            return run.result("test_random_search", config or RandomConfig())

        register_algorithm("test_random_search", random_search, RandomConfig)
        self.assertIn("test_random_search", list_algorithms())
        result = solve_baseline(
            "test_random_search", self.instance, self.city, config={}, budget=SearchBudget(5)
        )
        self.assertEqual(result["evaluations"], 5)
        self.assertTrue(result["solutions"])
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_algorithm("test_random_search", random_search, RandomConfig)
        with self.assertRaisesRegex(ValueError, "Unknown algorithm"):
            get_algorithm("missing_algorithm")
        with self.assertRaises(TypeError):
            solve_baseline("nsga2", self.instance, self.city, config=RandomConfig())

    def test_callbacks_propagate_errors(self):
        def fail(event):
            raise RuntimeError("callback failed")

        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            solve_baseline("nsga2", self.instance, self.city, budget=SearchBudget(1), progress=fail)

    def test_registry_import_does_not_load_optional_geometry(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from uav_city_data.baselines import list_algorithms; "
                "assert 'shapely' not in sys.modules; assert 'nsga2' in list_algorithms()",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_legacy_results_require_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.json"
            save_json(path, {"pareto_front": []})
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                load_result(path)
            self.assertEqual(load_result(path, allow_legacy=True)["pareto_front"], [])
            save_json(
                path,
                {
                    "schema_version": 1,
                    "instance_schema_version": 2,
                    "model": "joint_layers_vertical_power",
                    "pareto_front": [],
                },
            )
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                load_result(path)
            self.assertEqual(
                load_result(path, allow_legacy=True)["model"], "joint_layers_vertical_power"
            )

    def test_removed_cli_options_and_command(self):
        base = [sys.executable, "-m", "uav_city_data"]
        help_text = subprocess.run(base + ["baseline", "--help"], capture_output=True, text=True)
        self.assertEqual(help_text.returncode, 0)
        self.assertNotIn("--variant", help_text.stdout)
        self.assertNotEqual(
            subprocess.run(base + ["compare-layers"], capture_output=True).returncode, 0
        )

    def test_cli_single_and_benchmark_dispatch_registered_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.instance["environment_ref"] = "city.json"
            save_json(root / "instance.json", self.instance)
            save_json(root / "city.json", self.city)
            save_json(
                root / "configs.json",
                {
                    "nsga2": {"population_size": 2},
                    "mpmo_acs": {"colony_size": 1},
                    "moead_aco": {"weight_divisions": 1, "group_divisions": 1},
                },
            )
            base = [sys.executable, "-m", "uav_city_data"]
            completed = subprocess.run(
                base
                + [
                    "baseline",
                    "--algorithm",
                    "nsga2",
                    "--instance",
                    str(root / "instance.json"),
                    "--max-evaluations",
                    "3",
                    "--output",
                    str(root / "single.json"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(load_result(root / "single.json")["algorithm"], "nsga2")
            completed = subprocess.run(
                base
                + [
                    "benchmark-baselines",
                    "--instances",
                    str(root / "instance.json"),
                    "--algorithms",
                    "nsga2",
                    "moead_aco",
                    "mpmo_acs",
                    "--configs",
                    str(root / "configs.json"),
                    "--seeds",
                    "0",
                    "--modes",
                    "evaluations",
                    "--max-evaluations",
                    "6",
                    "--plot-seeds",
                    "0",
                    "--output-dir",
                    str(root / "benchmark"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            for name in ("nsga2", "moead_aco", "mpmo_acs"):
                result = load_result(root / "benchmark/instance/evaluations" / f"{name}_seed0.json")
                self.assertEqual(result["algorithm"], name)
                self.assertEqual(result["evaluations"], 6)
            manifest = json.loads(
                (
                    root / "benchmark/instance/seed_comparison/seed0_evaluations_manifest.json"
                ).read_text()
            )
            self.assertEqual(manifest["reference_run_count"], 3)


class VerticalModelTests(unittest.TestCase):
    def setUp(self):
        self.instance, self.city = small_instance()

    def test_generator_coefficients_and_configurable_speeds(self):
        values = flight_energy_fields(10, 1000)
        self.assertEqual(
            (values["E_horizontal"], values["E_climb"], values["E_descent"]), (100, 410, 335)
        )
        config = Config(
            m=3,
            n=2,
            l=2,
            climb_speed_m_s=5,
            descent_speed_m_s=4,
            climb_power_ratio=1.5,
            descent_power_ratio=0.8,
        )
        self.city["building_features"] = []
        self.city["risk_field"] = {
            "centers": [],
            "population_grid": {
                "bounds_local": self.city["map_meta"]["bounds_local"],
                "shape": [2, 2],
                "values": [[1, 1], [1, 1]],
            },
        }
        generated = make_random_instance(self.city, config)
        validate_instance(generated)
        for record in generated["UAV"]:
            self.assertEqual(record["E_climb"], 300)
            self.assertEqual(record["E_descent"], 200)
            self.assertEqual(record["climb_speed_m_s"], 5)
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                flight_energy_fields(10, climb_speed_m_s=value)

    def test_flat_vertical_energy_and_per_uav_time_follow_instance(self):
        self.city.pop("terrain_field")
        self.instance["UAV"][1].update(
            flight_energy_fields(12, 100, climb_speed_m_s=6, descent_speed_m_s=4)
        )
        original = copy.deepcopy(self.instance)
        problem = AssignmentProblem(self.instance, self.city)
        for uav in problem.uavs.values():
            for layer, height in (("low", 10), ("high", 30)):
                metrics = _segment_metrics_with_fixed_layer(
                    np.array([[0, 0], [20, 0]]), layer, uav, problem.graphs.environment
                )
                self.assertAlmostEqual(
                    metrics["time"],
                    20 / uav.Uv + height / uav.climb_speed_m_s + height / uav.descent_speed_m_s,
                )
                self.assertAlmostEqual(
                    metrics["energy"],
                    uav.E_horizontal * 20 + height * (uav.E_climb + uav.E_descent),
                )
        for high in ((0, 0, 0), (7, 7, 7)):
            genome = Genome((0, 1, 2), (1, 2, 3), high)
            checked = evaluate_solution(
                problem.materialize(genome),
                problem.tasks,
                problem.uavs,
                problem.graphs.environment,
                problem.sp,
            )
            np.testing.assert_allclose(problem.objectives(genome), [checked[k] for k in OBJECTIVES])
        self.assertEqual(self.instance, original)

    def test_layer_repair_keeps_actual_layer_in_genome(self):
        self.city["building_features"] = [
            {"polygon": [[-9, -9], [69, -9], [69, 9], [-9, 9]], "min_height": 15, "height": 45}
        ]
        problem = AssignmentProblem(self.instance, self.city)
        genome = Genome((0, 1, 2), (1, 2, 3), (7, 7, 7))
        fixed = problem.repair_layers(genome)
        for task, mask in enumerate(genome.masks):
            self.assertEqual(fixed.high_masks[task] & mask, 0)
        self.assertTrue(np.isfinite(problem.objectives(fixed)).all())

    def test_terrain_ascent_uses_vertical_speed_and_energy(self):
        record = self.instance["UAV"][0]
        record.update(
            flight_energy_fields(record["Uv"], 1000, climb_speed_m_s=5, descent_speed_m_s=4)
        )
        problem = AssignmentProblem(self.instance, self.city)
        uav = problem.uavs[record["Uid"]]
        metrics = _segment_metrics_with_fixed_layer(
            np.array([[0, 0], [20, 0]]), "low", uav, problem.graphs.environment
        )
        # This fixture rises 4 m along this leg, independently of its AGL.
        self.assertAlmostEqual(metrics["ascent_m"], 14)
        self.assertAlmostEqual(metrics["descent_m"], 10)
        self.assertAlmostEqual(metrics["time"], 20 / uav.Uv + 14 / 5 + 10 / 4)
        self.assertAlmostEqual(metrics["energy"], uav.E_horizontal * 20 + 14 * 246 + 10 * 167.5)

    def test_public_instance_omits_both_format_tags(self):
        public = dict(
            self.instance,
            environment_ref="city.json",
            Sp_meta={"road_id": "R1", "road_fraction": 0.0},
        )
        public.pop("schema_version")
        public.pop("model")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instance.json"
            save_json(path, public)
            save_json(path.parent / "city.json", self.city)
            loaded, _, _ = load_instance(path)
            self.assertEqual(loaded, public)
        for key in ("schema_version", "model"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_instance({**public, key: self.instance[key]})

    def test_invalid_vertical_data_and_legacy_instances_fail(self):
        for change in ({"climb_speed_m_s": 0}, {"E_climb": 1}, {"descent_power_ratio": -1}):
            instance = copy.deepcopy(self.instance)
            instance["UAV"][0].update(change)
            with self.assertRaises(ValueError):
                validate_instance(instance)
        self.instance.pop("schema_version")
        with self.assertRaisesRegex(ValueError, "regenerate"):
            validate_instance(self.instance)


if __name__ == "__main__":
    unittest.main()
