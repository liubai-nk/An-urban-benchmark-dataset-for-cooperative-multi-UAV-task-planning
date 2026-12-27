"""Dynamic heuristics account for actual predecessors and coalition scheduling."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import moead_aco
from uav_city_data.baselines.common import AssignmentProblem, Genome, SearchBudget, SearchRun


class DynamicHeuristicTests(unittest.TestCase):
    def setUp(self):
        instance, city = small_instance()
        self.problem = AssignmentProblem(instance, city)

    def test_alliance_costs_use_actual_predecessors_availability_and_parent_finish(self):
        problem = self.problem
        state = (
            np.array([20.0, 5.0, 0.0]),
            np.array([0, -1, -1]),
            np.array([20.0, 0.0, 0.0]),
            np.array([20.0, 100.0, 10.0]),
        )
        snapshot = [array.copy() for array in state]

        # Task 2 requires both skills. Choose UAV 0 high, then UAV 1 low.
        # Compare every available pair against the independent scalar evaluator.
        run = SearchRun(problem, SearchBudget(100), seed=0)
        trail = np.arange(6).reshape(3, 2)
        selected = []

        def flight(source, target, uav, check=None, *, layer=None):
            self.assertEqual(source, state[1][uav])
            self.assertEqual(target, 2)
            return np.array([1.0, 10.0, 3.0]) * (uav + 1 + (layer == "high"))

        def pick(trails, increments, reachable):
            remaining = [u for u in range(3) if u not in selected]
            expected = []
            for u in remaining:
                for high in (0, 1):
                    high_mask = (1 if selected else 0) | (high << u)
                    costs, _ = problem.increment(
                        2, np.array(selected + [u]), state, high_mask=high_mask
                    )
                    expected.append(costs)
            np.testing.assert_array_equal(trails, trail[remaining].ravel())
            np.testing.assert_allclose(increments, expected)
            self.assertTrue(reachable.all())
            index = 1 if not selected else 0
            selected.append(remaining[index // 2])
            return index

        with patch.object(problem, "flight", side_effect=flight):
            members, mask, high = moead_aco.select_alliance(run, 2, state, trail, pick)
        np.testing.assert_array_equal(members, [0, 1])
        self.assertEqual((mask, high), (3, 1))
        for before, after in zip(snapshot, state):
            np.testing.assert_array_equal(before, after)

    def test_normalized_increment_formula_and_infeasible_costs(self):
        scale = np.array(moead_aco.MOEADACOConfig().objective_scale)
        weight = np.array([0.2, 0.3, 0.5]) * self.problem.m / scale
        costs = np.array([scale / self.problem.m, np.zeros(3), [np.inf, 0, 0]])
        with np.errstate(invalid="raise"):
            eta = moead_aco._increment_heuristic(costs, weight)
        np.testing.assert_allclose(eta, [0.5, 1.0, 0.0])
        # A pure objective weight must also reject a nonfinite *other* cost.
        np.testing.assert_array_equal(
            moead_aco._increment_heuristic([[0, np.inf, 0]], np.array([1.0, 0, 0])), [0]
        )

    def test_construct_matches_partial_schedule_and_core_and_uses_distance(self):
        problem = self.problem
        run = SearchRun(problem, SearchBudget(100), seed=4)
        current = Genome((0, 1, 2), (1, 2, 3), (0, 0, 0))
        config = moead_aco.MOEADACOConfig()
        assign = problem.assign
        choose = moead_aco.choose
        states, options = [], []

        def record_assign(task, members, state, *args, **kwargs):
            result = assign(task, members, state, *args, **kwargs)
            states.append(state[3].copy())
            return result

        def record_choose(rng, trail, eta, *args):
            options.append(np.array(eta))
            return choose(rng, trail, eta, *args)

        first_ready = [0, 1]
        expected_eta = [1 / problem.route(-1, task)["length"] for task in first_ready]
        with (
            patch.object(problem, "assign", side_effect=record_assign),
            patch.object(moead_aco, "choose", side_effect=record_choose),
        ):
            genome = moead_aco._construct(
                run,
                np.array([0.2, 0.3, 0.5]),
                current,
                np.ones((problem.m + 1, problem.m + 1)),
                np.ones((problem.m + 1, problem.n, 2)),
                1.0,
                config,
            )
        np.testing.assert_allclose(options[0], expected_eta)
        np.testing.assert_allclose(
            states[-1] + problem.return_costs(genome), problem.objectives(genome)
        )
        self.assertEqual(run.evaluations, 0)  # No full evaluations spent on heuristics.
        # Existing result materialization independently re-evaluates with muta_core.
        run.evaluate(genome)
        result = run.result("moead_aco", config)
        self.assertTrue(result["solutions"][0]["_feasible"])

    def test_ant_weight_selects_different_member_and_layer_for_the_same_task(self):
        instance, city = small_instance()
        instance["tasks"] = instance["tasks"][:1]
        instance["tasks"][0]["Tc"] = [0, 0]  # Still requires one member.
        problem = AssignmentProblem(instance, city)
        flights = np.array(
            [[[1, 90, 9], [5, 85, 8]], [[5, 25, 7], [8, 10, 6]], [[6, 50, 1], [4, 60, 3]]],
            dtype=float,
        )

        def flight(source, target, uav, check=None, *, layer=None):
            return flights[uav, int(layer == "high")]

        with patch.object(problem, "flight", side_effect=flight):
            for weight, expected in zip(np.eye(3), [(1, 0), (2, 2), (4, 0)]):
                run = SearchRun(problem, SearchBudget(1), seed=2)
                genome = moead_aco._construct(
                    run,
                    weight,
                    None,
                    np.ones((2, 2)),
                    np.ones((2, 3, 2)),
                    1.0,
                    moead_aco.MOEADACOConfig(q0=1.0),
                )
                self.assertEqual((genome.masks[0], genome.high_masks[0]), expected)

    def test_fixed_defaults_match_example_configs(self):
        root = Path(__file__).resolve().parents[1]
        defaults = list(moead_aco.MOEADACOConfig().objective_scale)
        for name in ("benchmark.json", "moead_aco.json"):
            config = json.loads((root / "configs/baselines" / name).read_text())
            self.assertEqual(config.get("moead_aco", config)["objective_scale"], defaults)


if __name__ == "__main__":
    unittest.main()
