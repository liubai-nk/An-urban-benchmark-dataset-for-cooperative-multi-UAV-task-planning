"""Mandatory independently layered returns and conserved per-UAV accounting."""

import copy
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import solve_baseline, SearchBudget, save_json, load_result
from uav_city_data.baselines.common import (
    AssignmentProblem,
    Genome,
    OBJECTIVES,
    select_return_layers,
)
from uav_city_data.baselines import nsga2, mpmo_acs
from uav_city_data.benchmarks.generate_data import flight_energy_fields
from uav_city_data.core.muta_core import evaluate_solution
from uav_city_data.visualization.plot_baseline_result import Scene


def fixture():
    instance, city = small_instance()
    city.pop("terrain_field")
    city["risk_field"] = {"centers": [{"x": 20, "y": 0, "amplitude": 1, "sigma": 15}]}
    city["risk_field"]["population_grid"] = {
        "bounds_local": city["map_meta"]["bounds_local"],
        "shape": [2, 8],
        "values": [[1, 2, 3, 4, 5, 6, 7, 8]] * 2,
    }
    instance["tasks"] = [dict(Tid=101, Tp=[20, 0], Tc=[1, 1], parents=[], Et=5, Ee=90)]
    for uav in instance["UAV"]:
        uav["Uv"] = 10
        uav.update(flight_energy_fields(10, 1000))
    return instance, city


class ReturnToStartTests(unittest.TestCase):
    def setUp(self):
        self.instance, self.city = fixture()
        self.problem = AssignmentProblem(self.instance, self.city)
        self.genome = Genome((0,), (3,), (0,), 0)

    def evaluate(self, genome=None, solution=None):
        return evaluate_solution(
            solution if solution is not None else self.problem.materialize(genome or self.genome),
            self.problem.tasks,
            self.problem.uavs,
            self.problem.graphs.environment,
            self.problem.sp,
        )

    def test_analytic_totals_equal_split_idle_uav_and_f1_excludes_return(self):
        result = self.evaluate()
        self.assertTrue(result["_feasible"])
        one_flight_time = 20 / 10 + 10 / 3 + 10 / 2
        one_flight_energy = 1000 * 2 + 410 * 10 + 335 * 10
        self.assertAlmostEqual(result["F1_makespan"], one_flight_time + 5)
        self.assertAlmostEqual(result["F2_total_energy"], 4 * one_flight_energy + 90)
        for uid in (9, 42):
            record = result["uav_metrics"][uid]
            self.assertEqual(record["execution_energy_j"], 45)
            self.assertAlmostEqual(record["total_energy_j"], 2 * one_flight_energy + 45)
            self.assertEqual(record["return_departure_time_s"], result["F1_makespan"])
            self.assertGreater(record["return_arrival_time_s"], result["F1_makespan"])
            self.assertTrue(record["returned_to_start"])
        idle = result["uav_metrics"][77]
        self.assertFalse(idle["used"])
        self.assertTrue(idle["returned_to_start"])
        self.assertEqual(
            (idle["total_energy_j"], idle["total_risk"], idle["return_time_s"]), (0, 0, 0)
        )
        self.assertEqual(result["solution"]["uav_paths"][77], [])
        self.assertEqual(
            result["F2_total_energy"],
            sum(r["total_energy_j"] for r in result["uav_metrics"].values()),
        )
        self.assertEqual(
            result["F3_total_risk"], sum(r["total_risk"] for r in result["uav_metrics"].values())
        )
        np.testing.assert_allclose(
            self.problem.objectives(self.genome), [result[k] for k in OBJECTIVES]
        )

    def test_return_layers_are_independent_and_create_energy_risk_tradeoff(self):
        low = self.evaluate()
        high_genome = replace(self.genome, return_high_mask=3)
        high = self.evaluate(high_genome)
        self.assertEqual(low["F1_makespan"], high["F1_makespan"])
        self.assertGreater(high["F2_total_energy"], low["F2_total_energy"])
        self.assertGreater(low["F3_total_risk"], 0)
        self.assertLess(high["F3_total_risk"], low["F3_total_risk"])
        for uid in (9, 42):
            record = high["uav_metrics"][uid]
            self.assertAlmostEqual(
                record["return_risk"], 0.4 * low["uav_metrics"][uid]["return_risk"]
            )
            paths = high["solution"]["uav_paths"][uid]
            self.assertEqual([p["layer"] for p in paths], ["low", "high"])
            self.assertEqual((paths[-1]["End"], paths[-1]["kind"]), ("Sp", "return"))
        self.assertAlmostEqual(self.problem.total_length(high_genome), 80)

    def test_return_starts_after_own_last_task_not_global_completion(self):
        instance = copy.deepcopy(self.instance)
        instance["tasks"] = [
            dict(Tid=101, Tp=[20, 0], Tc=[1, 0], parents=[], Et=5, Ee=90),
            dict(Tid=307, Tp=[40, 0], Tc=[0, 1], parents=[], Et=100, Ee=30),
        ]
        problem = AssignmentProblem(instance, self.city)
        result = evaluate_solution(
            problem.materialize(Genome((0, 1), (1, 2), (0, 0))),
            problem.tasks,
            problem.uavs,
            problem.graphs.environment,
            problem.sp,
        )
        self.assertTrue(result["_feasible"])
        early = result["uav_metrics"][9]
        self.assertLess(early["return_arrival_time_s"], result["F1_makespan"])
        self.assertEqual(early["return_departure_time_s"], early["last_task_finish_time_s"])

    def test_missing_extra_wrong_endpoint_or_misplaced_returns_are_rejected(self):
        original = self.problem.materialize(self.genome)
        variants = []
        missing = copy.deepcopy(original)
        missing["uav_paths"][9].pop()
        variants.append(missing)
        extra = copy.deepcopy(original)
        extra["uav_paths"][9].append(extra["uav_paths"][9][-1])
        variants.append(extra)
        wrong = copy.deepcopy(original)
        wrong["uav_paths"][9][-1]["path"][-1] = [1, 0]
        variants.append(wrong)
        middle = copy.deepcopy(original)
        middle["uav_paths"][9].reverse()
        variants.append(middle)
        bad_kind = copy.deepcopy(original)
        bad_kind["uav_paths"][9][-1]["kind"] = "task"
        variants.append(bad_kind)
        for solution in variants:
            self.assertFalse(self.evaluate(solution=solution)["_feasible"])

    def test_return_recomputes_wind_and_is_required_for_feasibility(self):
        city = copy.deepcopy(self.city)
        city["wind_field"] = {"base": {"wx": 12, "wy": 0}}
        problem = AssignmentProblem(self.instance, city)
        self.assertTrue(np.isfinite(problem.flight(-1, 0, 0, layer="low")).all())
        self.assertTrue(np.isinf(problem.return_flight(0, 0, layer="low")).all())
        self.assertTrue(np.isinf(problem.objectives(self.genome)).all())
        self.assertFalse(
            evaluate_solution(
                problem.materialize(self.genome),
                problem.tasks,
                problem.uavs,
                problem.graphs.environment,
                problem.sp,
            )["_feasible"]
        )
        for name in ("nsga2", "moead_aco", "mpmo_acs"):
            result = solve_baseline(name, self.instance, city, budget=SearchBudget(4), seed=1)
            self.assertEqual(result["feasible_evaluations"], 0)
            self.assertEqual(len(result["solutions"]), 0)

    def test_noop_return_at_start_adds_no_takeoff_and_evaluation_does_not_leak(self):
        instance = copy.deepcopy(self.instance)
        instance["tasks"][0]["Tp"] = [0, 0]
        problem = AssignmentProblem(instance, self.city)
        solution = problem.materialize(self.genome)
        result = evaluate_solution(
            solution, problem.tasks, problem.uavs, problem.graphs.environment, problem.sp
        )
        self.assertTrue(result["_feasible"])
        for uid in (9, 42):
            self.assertEqual(result["uav_metrics"][uid]["return_energy_j"], 0)
            self.assertEqual(result["uav_metrics"][uid]["return_time_s"], 0)
        before = self.evaluate()
        self.evaluate(replace(self.genome, return_high_mask=3))
        after = self.evaluate()
        self.assertEqual(before["uav_metrics"], after["uav_metrics"])
        self.assertTrue(all(u.energy_consumed == 0 for u in self.problem.uavs.values()))

    def test_return_layer_selection_and_nsga_variation_are_independent(self):
        for weight, expected in [(np.array([0, 1, 0]), 0), (np.array([0, 0, 1]), 3)]:
            selected = select_return_layers(
                self.problem,
                self.genome,
                np.ones((3, 2)),
                np.random.default_rng(1),
                1,
                1,
                1,
                lambda: None,
                weight,
            )
            self.assertEqual(selected.high_masks, (0,))
            self.assertEqual(selected.return_high_mask, expected)
        config = nsga2.NSGA2Config(
            crossover_rate=0,
            bit_mutation_rate=0,
            order_mutation_rate=0,
            return_layer_mutation_rate=1,
        )
        children = nsga2.offspring(
            self.problem, self.genome, self.genome, np.random.default_rng(2), config
        )
        self.assertTrue(all(c.return_high_mask == 7 and c.high_masks == (0,) for c in children))

    def test_return_layer_repair_preserves_outbound_layer(self):
        from unittest.mock import patch

        return_flight = self.problem.return_flight

        def only_high(source, uav, check=None, *, layer):
            if layer == "low" and source >= 0:
                return np.full(3, np.inf)
            return return_flight(source, uav, check, layer=layer)

        with patch.object(self.problem, "return_flight", side_effect=only_high):
            repaired = self.problem.repair_layers(self.genome)
            self.assertEqual(repaired.high_masks, self.genome.high_masks)
            self.assertEqual(repaired.return_high_mask, 3)
            self.assertTrue(np.isfinite(self.problem.objectives(repaired)).all())

    def test_all_solvers_json_per_uav_totals_and_return_plot_paths(self):
        for name in ("nsga2", "moead_aco", "mpmo_acs"):
            result = solve_baseline(name, self.instance, self.city, budget=SearchBudget(25), seed=5)
            self.assertTrue(result["evaluation_policy"]["return_to_start"])
            self.assertTrue(result["solutions"])
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "result.json"
                save_json(path, result)
                restored = load_result(path)
                for item in restored["solutions"]:
                    self.assertEqual(set(item["uav_metrics"]), {"9", "42", "77"})
                    self.assertAlmostEqual(
                        sum(r["execution_energy_j"] for r in item["uav_metrics"].values()), 90
                    )
                    self.assertEqual(
                        item["F2_total_energy"],
                        sum(r["total_energy_j"] for r in item["uav_metrics"].values()),
                    )
                    self.assertEqual(
                        item["F3_total_risk"],
                        sum(r["total_risk"] for r in item["uav_metrics"].values()),
                    )
                    routes = Scene(self.instance, self.city).routes(item)
                    for uid, record in item["uav_metrics"].items():
                        if record["used"]:
                            self.assertTrue(record["returned_to_start"])
                            np.testing.assert_allclose(
                                routes[int(uid)][-1][1][-1], self.instance["Sp"]
                            )


if __name__ == "__main__":
    unittest.main()
