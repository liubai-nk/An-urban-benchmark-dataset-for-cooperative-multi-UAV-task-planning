"""Demand-first bounded pools, combinatorial sampling and solver integration."""

import json
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import SearchBudget, solve_baseline
from uav_city_data.baselines.alliance_candidates import CandidateAlliances
from uav_city_data.baselines.moead_aco import MOEADACOConfig
from uav_city_data.paths import ROOT


def problem(capabilities, demands):
    capabilities, demands = np.array(capabilities, dtype=float), np.array(demands, dtype=float)
    n, m = len(capabilities), len(demands)
    return SimpleNamespace(
        n=n,
        m=m,
        capabilities=capabilities,
        demands=demands,
        task_ids=tuple(range(101, 101 + m)),
        uav_ids=tuple(range(1, n + 1)),
        durations=np.full(m, 3.0),
        execution_energy=np.full(m, 10.0),
        members=lambda mask: np.array([u for u in range(n) if int(mask) & (1 << u)], dtype=int),
        flight=lambda source, target, uav, check: np.array([2.0 + uav, 20.0 + uav, 1.0]),
    )


def priority(capacity, demand):
    return (
        (0, 0.0)
        if np.all(np.abs(capacity - demand) <= 1e-9)
        else (1, float(np.maximum(capacity - demand, 0).sum()))
    )


class CandidateAllianceTests(unittest.TestCase):
    def assert_top_priorities(self, data, limit, seed=0):
        catalogue = CandidateAlliances(data, limit, seed)
        for task, demand in enumerate(data.demands):
            expected = []
            for mask in range(1, 1 << data.n):
                capacity = data.capabilities[data.members(mask)].sum(axis=0)
                if np.all(capacity + 1e-9 >= demand):
                    expected.append(priority(capacity, demand))
            masks = list(map(int, catalogue.feasible(task)))
            self.assertEqual(len(masks), min(limit, len(expected)))
            self.assertEqual(len(set(masks)), len(masks))
            self.assertEqual(masks, sorted(masks))
            actual = []
            for mask in masks:
                capacity = data.capabilities[data.members(mask)].sum(axis=0)
                self.assertTrue(np.all(capacity + 1e-9 >= demand))
                actual.append(priority(capacity, demand))
            self.assertEqual(sorted(actual), sorted(expected)[:limit])
        return catalogue

    def test_exact_matches_then_smallest_surplus(self):
        data = problem([[1, 0], [1, 0], [0, 1], [0, 1]], [[1, 1], [1, 0], [0, 0]])
        for limit in (1, 2, 4, 6, 10, 100):
            self.assert_top_priorities(data, limit)
        catalogue = CandidateAlliances(data, 6)
        entries = catalogue.diagnostics()["candidate_alliances"][101]
        self.assertEqual(sum(item["exact"] for item in entries), 4)
        self.assertEqual(sum(item["surplus"] == 1 for item in entries), 2)

    def test_general_capability_vectors_match_exhaustive_priority(self):
        rng = np.random.default_rng(9)
        for _ in range(12):
            caps = rng.integers(0, 3, (6, 3))
            demands = rng.integers(0, caps.sum(axis=0) + 1, (2, 3))
            data = problem(caps, demands)
            for limit in (1, 3, 10, 100):
                self.assert_top_priorities(data, limit)

    def test_fractional_capabilities_and_insufficient_fleet(self):
        self.assert_top_priorities(
            problem([[0.5, 0], [0.5, 0], [0, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.7, 0.2]]), 5
        )
        with self.assertRaisesRegex(ValueError, "No feasible"):
            CandidateAlliances(problem([[1, 0]], [[0, 1]]))

    def test_independent_seed_and_unique_large_combinations(self):
        data = problem([[1, 0]] * 40 + [[0, 1]] * 40, [[20, 20]])
        first = CandidateAlliances(data, 10, 0)
        second = CandidateAlliances(data, 10, 0)
        other = CandidateAlliances(data, 10, 1)
        self.assertEqual(first.states_visited, 1)
        self.assertEqual(first.feasible(0).tolist(), second.feasible(0).tolist())
        self.assertNotEqual(first.feasible(0).tolist(), other.feasible(0).tolist())
        self.assertEqual(len(set(first.feasible(0))), 10)
        for mask in first.feasible(0):
            np.testing.assert_array_equal(
                data.capabilities[data.members(mask)].sum(axis=0), [20, 20]
            )

    @unittest.skipUnless(
        (ROOT / "data/processed/muta/benchmark/B07_San_Francisco_m100_n20_l4.json").exists(),
        "Requires the San Francisco study area",
    )
    def test_sf_pools_and_cost_tables_are_bounded(self):
        instance = json.loads(
            (ROOT / "data/processed/muta/benchmark/B07_San_Francisco_m100_n20_l4.json").read_text()
        )
        data = problem([u["Uc"] for u in instance["UAV"]], [t["Tc"] for t in instance["tasks"]])
        catalogue = CandidateAlliances(data, 10)
        self.assertLess(catalogue.states_visited, 1000)
        self.assertEqual(catalogue.diagnostics()["total_candidate_alliances"], 1000)
        self.assertFalse(hasattr(catalogue, "capacity"))
        for task in range(data.m):
            self.assertEqual(catalogue.costs(task).shape, (10, 3))
            self.assertIs(catalogue.costs(task), catalogue.costs(task))
        self.assertEqual(sum(table.nbytes for table in catalogue._costs.values()), 24000)

    def test_moead_can_select_every_uav_in_initialization_and_later_generations(self):
        instance, city = small_instance()
        instance["tasks"] = instance["tasks"][:1]
        instance["UAV"] = [dict(instance["UAV"][0], Uid=i + 1) for i in range(12)]
        selections = []

        def choose_pair(rng, trail, eta, *args):
            if len(trail) == 1:  # Only one ready task.
                return 0
            self.assertEqual(len(trail), 24)
            index = 2 * (len(selections) % 12) + 1
            selections.append(index)
            return index

        with patch("uav_city_data.baselines.moead_aco.choose", side_effect=choose_pair):
            result = solve_baseline(
                "moead_aco",
                instance,
                city,
                config={"weight_divisions": 1, "group_divisions": 1},
                budget=SearchBudget(24),
                seed=0,
            )
        self.assertEqual(selections, list(range(1, 24, 2)) * 2)
        self.assertEqual(result["feasible_evaluations"], 24)
        self.assertEqual(result["iterations"], 7)
        self.assertEqual(result["diagnostics"]["alliance_selection"], "incremental_uav_layer_v1")
        self.assertNotIn("candidate_alliances", result["diagnostics"])

    def test_obsolete_pool_settings_are_rejected(self):
        for option in ("alliance_candidate_limit", "candidate_seed"):
            with self.assertRaisesRegex(TypeError, option):
                MOEADACOConfig(**{option: 1})


if __name__ == "__main__":
    unittest.main()
