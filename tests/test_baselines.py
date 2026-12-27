"""Algorithm invariants and oracle/core agreement on small exact instances."""

from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from uav_city_data.baselines import moead_aco, mpmo_acs, nsga2
from uav_city_data.baselines.common import (
    Archive,
    AssignmentProblem,
    BudgetExhausted,
    Genome,
    Individual,
    OBJECTIVES,
    SearchBudget,
    SearchRun,
    dominates,
)
from uav_city_data.baselines.experiments import summarize
from uav_city_data.baselines.io import save_json
from uav_city_data.benchmarks.generate_data import flight_energy_fields
from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, MODEL_NAME
from uav_city_data.baselines.metrics import hypervolume, igd, nondominated
from uav_city_data.core.muta_core import evaluate_solution


def small_instance():
    instance = {
        "schema_version": INSTANCE_SCHEMA_VERSION,
        "model": MODEL_NAME,
        "Sp": [0, 0],
        "UAV": [],
        "tasks": [],
    }
    for uid, capability, speed in ((9, [1, 0], 8), (42, [0, 1], 12), (77, [1, 1], 18)):
        instance["UAV"].append(
            {"Uid": uid, "Uc": capability, "Uv": speed, **flight_energy_fields(speed, power=100)}
        )
    for tid, point, demand, parents in (
        (101, [20, 0], [1, 0], []),
        (307, [40, 0], [0, 1], []),
        (502, [60, 0], [1, 1], [101, 307]),
    ):
        instance["tasks"].append(
            {"Tid": tid, "Tp": point, "Tc": demand, "parents": parents, "Et": 5, "Ee": 30}
        )
    city = {
        "map_meta": {"bounds_local": {"min_x": -10, "min_y": -10, "max_x": 70, "max_y": 10}},
        "air_layers": {"low": {"z": 10}, "high": {"z": 30}},
        "intersection_nodes": [{"id": "a", "x": 0, "y": 0}, {"id": "b", "x": 60, "y": 0}],
        "road_segments": [
            {
                "id": "ab",
                "start_intersection_id": "a",
                "end_intersection_id": "b",
                "geometry": [[0, 0], [60, 0]],
            }
        ],
        "terrain_field": {
            "grid": {
                "shape": [3, 9],
                "x_min_m": -10,
                "y_min_m": -10,
                "x_max_m": 70,
                "y_max_m": 10,
                "spacing_x_m": 10,
                "spacing_y_m": 10,
            },
            "elevation_m": [[0, 0, 2, 4, 8, 3, 1, 0, 0]] * 3,
        },
    }
    return instance, city


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.instance, self.city = small_instance()
        self.problem = AssignmentProblem(self.instance, self.city)

    def test_cached_objectives_match_core_with_terrain_and_cooperation(self):
        rng = np.random.default_rng(12)
        for _ in range(15):
            genome = self.problem.random_genome(rng)
            values = self.problem.objectives(genome)
            solution = self.problem.materialize(genome)
            result = evaluate_solution(
                solution,
                self.problem.tasks,
                self.problem.uavs,
                self.problem.graphs.environment,
                self.problem.sp,
            )
            self.assertTrue(result["_feasible"])
            np.testing.assert_allclose(values, [result[x] for x in OBJECTIVES], rtol=1e-12)
            self.assertEqual({tid for tid, _ in solution["task_alliances"]}, {101, 307, 502})
        query_count = self.problem.route_queries
        self.problem.objectives(genome)
        self.assertEqual(self.problem.route_queries, query_count)

    def test_invalid_orders_alliances_and_cycles(self):
        self.assertTrue(
            np.isinf(self.problem.objectives(Genome((2, 0, 1), (1, 2, 3), (0, 0, 0)))).all()
        )
        self.assertTrue(
            np.isinf(self.problem.objectives(Genome((0, 1, 2), (1, 1, 3), (0, 0, 0)))).all()
        )
        self.instance["tasks"][0]["parents"] = [502]
        with self.assertRaisesRegex(ValueError, "cycle"):
            AssignmentProblem(self.instance, self.city)

    def test_all_solvers_budget_front_and_reproducibility(self):
        algorithms = [
            (nsga2.solve, nsga2.NSGA2Config(population_size=4)),
            (
                moead_aco.solve,
                moead_aco.MOEADACOConfig(
                    weight_divisions=1, group_divisions=1, neighborhood_size=3
                ),
            ),
            (mpmo_acs.solve, mpmo_acs.MPMOACSConfig(colony_size=1)),
        ]
        for solve, config in algorithms:
            with self.subTest(algorithm=solve.__module__):
                results = [
                    solve(
                        self.instance,
                        self.city,
                        config=config,
                        budget=SearchBudget(30),
                        seed=14,
                        prebuilt_graphs=self.problem.graphs,
                    )
                    for _ in range(2)
                ]
                a, b = results
                self.assertEqual(a["evaluations"], 30)
                self.assertEqual(a["stop_reason"], "evaluations")
                self.assertGreater(a["iterations"], 0)
                np.testing.assert_array_equal(a["pareto_front"], b["pareto_front"])
                self.assertTrue(a["solutions"])
                for x in a["solutions"]:
                    self.assertTrue(x["_feasible"])
                self.assertEqual(len(nondominated(a["pareto_front"])), len(a["pareto_front"]))
                for x in a["pareto_front"]:
                    self.assertFalse(any(dominates(y, x) for y in a["pareto_front"]))
                if solve is mpmo_acs.solve:
                    self.assertGreater(a["diagnostics"]["local_search_evaluations"], 0)
                if solve is moead_aco.solve:
                    self.assertEqual(
                        a["diagnostics"]["alliance_selection"], "incremental_uav_layer_v1"
                    )

    def test_budget_counts_duplicates_and_partial_initial_population(self):
        run = SearchRun(self.problem, SearchBudget(3), 0)
        genome = self.problem.random_genome(run.rng)
        for _ in range(3):
            run.evaluate(genome)
        self.assertEqual(run.evaluations, 3)
        self.assertEqual(len(run.archive.items), 1)
        with self.assertRaises(BudgetExhausted):
            run.evaluate(genome)
        for solve in (nsga2.solve, moead_aco.solve, mpmo_acs.solve):
            result = solve(
                self.instance,
                self.city,
                budget=SearchBudget(1),
                seed=5,
                prebuilt_graphs=self.problem.graphs,
            )
            self.assertEqual(result["evaluations"], 1)
            self.assertTrue(result["solutions"])

    def test_default_populations_complete_generations(self):
        for solve in (nsga2.solve, moead_aco.solve, mpmo_acs.solve):
            result = solve(
                self.instance,
                self.city,
                budget=SearchBudget(215),
                seed=3,
                prebuilt_graphs=self.problem.graphs,
            )
            self.assertEqual(result["evaluations"], 215)
            self.assertGreater(result["iterations"], 0)
            self.assertTrue(result["solutions"])

    def test_expired_time_budget_returns_empty_front(self):
        ticks = iter(range(1000))
        with patch("uav_city_data.baselines.common.perf_counter", side_effect=lambda: next(ticks)):
            result = nsga2.solve(
                self.instance,
                self.city,
                budget=SearchBudget(None, 0.01),
                prebuilt_graphs=self.problem.graphs,
            )
        self.assertEqual(result["evaluations"], 0)
        self.assertEqual(result["stop_reason"], "time")
        self.assertEqual(result["pareto_front"].shape, (0, 3))

    def test_nsga_ranking_crowding_and_elitism(self):
        values = [(1, 4, 4), (2, 3, 3), (3, 2, 2), (4, 1, 1), (5, 5, 5)]
        population = [
            Individual(Genome((0, 1, 2), (1, 2, i + 1), (0, 0, 0)), value, True)
            for i, value in enumerate(values)
        ]
        self.assertEqual(nsga2.nondominated_sort(population), [[0, 1, 2, 3], [4]])
        distances = nsga2.crowding_distance(values[:4])
        self.assertTrue(np.isinf(distances[0]) and np.isinf(distances[3]))
        selected = nsga2.environmental_selection(population, 3, np.random.default_rng(1))
        self.assertIn(population[0], selected)
        self.assertIn(population[3], selected)
        self.assertNotIn(population[4], selected)

    def test_variation_preserves_precedence_and_capability(self):
        rng = np.random.default_rng(27)
        for _ in range(50):
            a, b = (self.problem.random_genome(rng) for _ in range(2))
            children = nsga2.offspring(
                self.problem,
                a,
                b,
                rng,
                nsga2.NSGA2Config(bit_mutation_rate=0.5, order_mutation_rate=1),
            )
            children += list(mpmo_acs.fusion_crossover(a, b, self.problem, rng))
            for child in children:
                child = mpmo_acs.fusion_mutation(child, self.problem, rng)
                done = set()
                for task in child.order:
                    self.assertTrue(self.problem.parents[task] <= done)
                    self.assertTrue(self.problem.capable(task, child.masks[task]))
                    done.add(task)
                self.assertEqual(len(done), self.problem.m)

    def test_candidate_costs(self):
        from uav_city_data.baselines.alliance_candidates import CandidateAlliances

        catalogue = CandidateAlliances(self.problem, limit=7)
        for task in range(self.problem.m):
            expected = [mask for mask in range(1, 8) if self.problem.capable(task, mask)]
            np.testing.assert_array_equal(catalogue.feasible(task), expected)
            costs = catalogue.costs(task)
            for index, mask in enumerate(expected):
                metrics = np.array(
                    [self.problem.flight(-1, task, u) for u in self.problem.members(mask)]
                )
                np.testing.assert_allclose(
                    costs[index],
                    [
                        metrics[:, 0].max() + self.problem.durations[task],
                        metrics[:, 1].sum() + self.problem.execution_energy[task],
                        metrics[:, 2].sum(),
                    ],
                )

    def test_cacs_local_and_global_pheromone_rules(self):
        genome = Genome((0, 1, 2), (1, 2, 3), (0, 0, 0))
        tasks, robots = np.ones((4, 4)), np.ones((4, 3, 2))
        mpmo_acs._local_update(tasks, robots, genome, self.problem, 0.1, 0.2)
        self.assertAlmostEqual(tasks[0, 1], 0.92)
        self.assertEqual(tasks[0, 3], 1)
        self.assertAlmostEqual(robots[2, 1, 0], 0.92)
        self.assertAlmostEqual(robots[3, 1, 0], 0.92)  # independent return-layer trail
        self.assertEqual(robots[3, 2, 0], 1)  # idle UAV receives no return update
        best = Individual(genome, (2.0, 4.0, 5.0), True)
        old = tasks.copy()
        mpmo_acs._global_update(tasks, robots, best, self.problem, 0.1, 0)
        self.assertAlmostEqual(tasks[0, 1], old[0, 1] * 0.9 + 0.05)
        self.assertAlmostEqual(tasks[0, 3], old[0, 3] * 0.9)

    def test_neighbor_replacement_does_not_clone_a_new_solution(self):
        config = moead_aco.MOEADACOConfig(decomposition="weighted_sum")
        genome = Genome((0, 1, 2), (1, 2, 3), (0, 0, 0))
        current = [Individual(genome, (10, 10, 10), True)] * 3
        generated = [
            Individual(genome, values, True) for values in ((1, 1, 1), (20, 20, 20), (30, 30, 30))
        ]
        neighborhoods = np.array([[0, 1, 2]] * 3)
        updated = moead_aco.replace_neighbors(
            current, generated, neighborhoods, np.full((3, 3), 1 / 3), np.zeros(3), config
        )
        self.assertEqual(sum(x is generated[0] for x in updated), 1)

    def test_unreachable_tasks_return_empty_front_for_all_algorithms(self):
        self.city["building_features"] = [
            {"polygon": [[-9, -9], [69, -9], [69, 9], [-9, 9]], "height": 100}
        ]
        problem = AssignmentProblem(self.instance, self.city)
        for solve, config in (
            (nsga2.solve, nsga2.NSGA2Config(population_size=2)),
            (moead_aco.solve, moead_aco.MOEADACOConfig(weight_divisions=1, group_divisions=1)),
            (mpmo_acs.solve, mpmo_acs.MPMOACSConfig(colony_size=1)),
        ):
            result = solve(
                self.instance,
                self.city,
                budget=SearchBudget(7),
                config=config,
                prebuilt_graphs=problem.graphs,
            )
            self.assertEqual(result["evaluations"], 7)
            self.assertEqual(len(result["pareto_front"]), 0)
            self.assertEqual(result["feasible_evaluations"], 0)

    def test_empirical_reference_and_serialization(self):
        result = nsga2.solve(
            self.instance,
            self.city,
            config=nsga2.NSGA2Config(population_size=4),
            budget=SearchBudget(12),
            prebuilt_graphs=self.problem.graphs,
        )
        runs = [{"algorithm": "nsga2", "seed": 0, "mode": "evaluations", "result": result}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save_json(path / "run.json", result)
            restored = json.loads((path / "run.json").read_text())
            self.assertEqual(restored["evaluations"], 12)
            rows = summarize(path, runs, make_plots=False)
            self.assertAlmostEqual(rows[0]["IGD"], 0)
            self.assertGreater(rows[0]["HV"], 0)
            self.assertTrue((path / "summary.csv").is_file())


class MetricTests(unittest.TestCase):
    def test_exact_hypervolume_against_inclusion_exclusion(self):
        front = np.random.default_rng(4).uniform(0, 1, (6, 3))
        reference = np.full(3, 1.1)
        expected = 0.0
        for size in range(1, 7):
            for selected in combinations(front, size):
                expected += (-1) ** (size + 1) * np.prod(reference - np.max(selected, axis=0))
        self.assertAlmostEqual(hypervolume(front, reference), expected, places=12)
        self.assertEqual(hypervolume([]), 0)
        self.assertAlmostEqual(hypervolume([[0, 0, 0]], [1, 1, 1]), 1)

    def test_igd_and_invalid_fronts(self):
        self.assertAlmostEqual(igd([[0, 0, 0]], [[0, 0, 0], [2, 0, 0]]), 1)
        self.assertTrue(np.isinf(igd([], [[0, 0, 0]])))
        with self.assertRaises(ValueError):
            igd([], [])
        with self.assertRaises(ValueError):
            hypervolume([[float("nan"), 0, 0]])


if __name__ == "__main__":
    unittest.main()
