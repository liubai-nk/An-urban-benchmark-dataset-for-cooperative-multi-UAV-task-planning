"""MOEA/D termination checks for infeasibility, cycles and budget exits."""

from dataclasses import replace
import json
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import moead_aco
from uav_city_data.baselines.common import AssignmentProblem, SearchBudget
from uav_city_data.baselines.shortest_paths import _astar
from uav_city_data.paths import ROOT


class MOEADTerminationTests(unittest.TestCase):
    def test_all_unreachable_tasks_exit_after_initialization_and_full_generation(self):
        instance, city = small_instance()
        city["building_features"] = [
            {"polygon": [[-9, -9], [69, -9], [69, 9], [-9, 9]], "height": 100}
        ]
        # Default initialization is 45 evaluations; this enters the main loop,
        # completes its 45 ants and their update, then stops in the next round.
        result = moead_aco.solve(instance, city, budget=SearchBudget(92))
        self.assertEqual(result["evaluations"], 92)
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(result["stop_reason"], "evaluations")
        self.assertEqual(result["feasible_evaluations"], 0)
        self.assertEqual(result["pareto_front"].shape, (0, 3))

    def test_time_budget_is_checked_before_constructing_an_ant(self):
        instance, city = small_instance()
        construct = moead_aco._construct

        def expire_then_construct(run, *args, **kwargs):
            if run.evaluations == 45:
                run.started -= 10000  # Expire after initialization.
            return construct(run, *args, **kwargs)

        with patch.object(moead_aco, "_construct", side_effect=expire_then_construct) as mocked:
            result = moead_aco.solve(instance, city, budget=SearchBudget(None, 1000))
        self.assertEqual(mocked.call_count, 46)
        self.assertEqual(result["evaluations"], 45)
        self.assertEqual(result["stop_reason"], "time")

    def test_cyclic_precedence_fails_before_building_graphs(self):
        instance, city = small_instance()
        instance["tasks"][0]["parents"] = [502]
        with patch("uav_city_data.baselines.common.build_graphs") as mocked:
            with self.assertRaisesRegex(ValueError, "cycle"):
                moead_aco.solve(instance, city)
            mocked.assert_not_called()

    def test_astar_exhausts_a_cyclic_graph_with_disconnected_goal(self):
        instance, city = small_instance()
        graph = AssignmentProblem(instance, city).graphs.high
        target = graph.labels["T502"]
        adjacency = tuple(
            tuple(edge for edge in edges if edge.target != target) if index != target else ()
            for index, edges in enumerate(graph.adjacency)
        )
        self.assertIsNone(_astar(replace(graph, adjacency=adjacency), "Sp", "T502"))

    @unittest.skipUnless(
        (ROOT / "data/processed/muta/benchmark/B07_San_Francisco_m100_n20_l4.json").exists(),
        "Requires the San Francisco study area",
    )
    def test_real_sf_task_construction_advances_even_when_every_flight_is_infinite(self):
        instance = json.loads(
            (ROOT / "data/processed/muta/benchmark/B07_San_Francisco_m100_n20_l4.json").read_text()
        )
        m, n = len(instance["tasks"]), len(instance["UAV"])
        indices = {record["Tid"]: i for i, record in enumerate(instance["tasks"])}
        parents = tuple(
            frozenset(indices[p] for p in task["parents"]) for task in instance["tasks"]
        )
        calls = [0]

        def check():
            calls[0] += 1
            if calls[0] > 500000:
                self.fail("Construction is not making bounded progress")

        def flight(*args, **kwargs):
            check()
            return np.full(3, np.inf)

        # Exercise the real DAG and fleet capabilities with blocked flights.
        problem = SimpleNamespace(
            m=m,
            n=n,
            parents=parents,
            flight=flight,
            capabilities=np.array([u["Uc"] for u in instance["UAV"]]),
            demands=np.array([t["Tc"] for t in instance["tasks"]]),
            durations=np.array([t["Et"] for t in instance["tasks"]]),
            execution_energy=np.array([t["Ee"] for t in instance["tasks"]]),
            members=lambda mask: np.array([u for u in range(n) if mask & (1 << u)]),
        )
        problem.route = lambda *args, **kwargs: None
        problem.return_flight = flight
        for name in ("initial_state", "increment", "assign", "capable", "last_tasks"):
            setattr(problem, name, MethodType(getattr(AssignmentProblem, name), problem))
        run = SimpleNamespace(problem=problem, rng=np.random.default_rng(0), check=check)
        genome = moead_aco._construct(
            run,
            np.array([0.0, 0.0, 1.0]),
            None,
            np.ones((m + 1, m + 1)),
            np.ones((m + 1, n, 2)),
            1.0,
            moead_aco.MOEADACOConfig(),
        )
        self.assertEqual(set(genome.order), set(range(m)))
        self.assertEqual(len(genome.order), m)
        done = set()
        for task in genome.order:
            self.assertTrue(parents[task] <= done)
            done.add(task)


if __name__ == "__main__":
    unittest.main()
