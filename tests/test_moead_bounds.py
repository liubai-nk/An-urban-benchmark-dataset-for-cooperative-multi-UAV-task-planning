"""Both MOEA/D-ACO trails use the same instance-specific pheromone bounds."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import SearchBudget, moead_aco, solve_baseline
from uav_city_data.paths import ROOT


class MOEADBoundsTests(unittest.TestCase):
    def test_shared_config_resolves_per_instance_and_clips_both_trails(self):
        config = moead_aco.MOEADACOConfig(weight_divisions=1, group_divisions=1)
        for m in (1, 3, 2):
            with self.subTest(m=m):
                instance, city = small_instance()
                instance["tasks"] = instance["tasks"][:m]
                with patch.object(np, "clip", wraps=np.clip) as clip:
                    result = moead_aco.solve(instance, city, config=config, budget=SearchBudget(7))
                self.assertIsNone(config.epsilon)
                self.assertEqual(result["config"]["epsilon"], 1 / (2 * m))
                self.assertEqual(result["diagnostics"]["epsilon_policy"], "task_count")
                self.assertEqual(result["diagnostics"]["task_count"], m)
                self.assertEqual(result["iterations"], 1)
                bounds = {}
                for args, kwargs in clip.call_args_list:
                    if args and kwargs.get("out") is args[0] and args[0].ndim in (3, 4):
                        trail, lower, upper = args
                        self.assertGreater(lower, 0)
                        self.assertGreaterEqual(trail.min(), lower)
                        self.assertLessEqual(trail.max(), upper)
                        bounds[trail.ndim] = (lower, upper)
                self.assertEqual(bounds[3], bounds[4])
                lower, upper = bounds[3]
                self.assertAlmostEqual(lower / upper, 1 / (2 * m))

    def test_fixed_coefficient_and_replay_of_resolved_config(self):
        instance, city = small_instance()
        config = dict(weight_divisions=1, group_divisions=1, epsilon=None)
        budget = SearchBudget(30)
        auto = solve_baseline("moead_aco", instance, city, config=config, budget=budget)
        for epsilon in (0.05, auto["config"]["epsilon"]):
            with self.subTest(epsilon=epsilon):
                fixed = solve_baseline(
                    "moead_aco",
                    instance,
                    city,
                    budget=budget,
                    config={**auto["config"], "epsilon": epsilon},
                )
                self.assertEqual(fixed["config"]["epsilon"], epsilon)
                self.assertEqual(fixed["diagnostics"]["epsilon_policy"], "fixed")
                if epsilon == auto["config"]["epsilon"]:
                    np.testing.assert_array_equal(fixed["pareto_front"], auto["pareto_front"])

    def test_single_and_batch_example_configs_use_task_count(self):
        for name in ("benchmark.json", "moead_aco.json"):
            config = json.loads((ROOT / "configs/baselines" / name).read_text())
            self.assertIsNone(moead_aco.MOEADACOConfig(**config.get("moead_aco", config)).epsilon)

    def test_invalid_fixed_epsilon_is_rejected(self):
        for value in (0, -0.1, 1.1, True, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "epsilon"):
                moead_aco.MOEADACOConfig(epsilon=value)


if __name__ == "__main__":
    unittest.main()
