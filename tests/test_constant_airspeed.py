"""Analytic wind triangles, infeasible tracks and solver/core agreement."""

import copy
import math
import unittest

import numpy as np

from test_baselines import small_instance
from uav_city_data.baselines import SearchBudget, solve_baseline
from uav_city_data.baselines.common import AssignmentProblem, Genome, OBJECTIVES
from uav_city_data.benchmarks.generate_data import flight_energy_fields
from uav_city_data.core.muta_core import (
    _segment_metrics_with_fixed_layer,
    evaluate_solution,
    prepare_city_map,
)
from uav_city_data.core.problem_muta import Uav


class ConstantAirspeedTests(unittest.TestCase):
    def metrics(self, wind, points=None, height=0, speed=10):
        city = {
            "air_layers": {"low": {"z": height}},
            "wind_field": {"base": dict(wx=wind[0], wy=wind[1])},
        }
        uav = Uav(1, speed, [1], **flight_energy_fields(speed, 1000))
        return _segment_metrics_with_fixed_layer(
            np.array(points if points is not None else [[0, 0], [1000, 0]], dtype=float),
            "low",
            uav,
            prepare_city_map(city),
        )

    def test_analytic_wind_triangles(self):
        for wind, ground in [
            ((0, 0), 10),
            ((3, 0), 13),
            ((-3, 0), 7),
            ((0, 3), math.sqrt(91)),
            ((2, 6), 10),
            ((3, 10), 3),
        ]:
            with self.subTest(wind=wind):
                result = self.metrics(wind)
                self.assertAlmostEqual(result["time"], 1000 / ground)
                self.assertAlmostEqual(result["energy"], 1000 * result["time"])

    def test_crosswind_heading_preserves_track_and_airspeed(self):
        # 10 m/s airspeed, 6 m/s crosswind => forward air component 8 m/s.
        wind = np.array([2.0, 6.0])
        result = self.metrics(wind)
        ground_velocity = np.array([1000 / result["time"], 0])
        air_velocity = ground_velocity - wind
        np.testing.assert_allclose(air_velocity, [8, -6])
        self.assertAlmostEqual(np.linalg.norm(air_velocity), 10)

    def test_excess_crosswind_and_nonpositive_ground_speed_are_rejected(self):
        for wind in [(0, 10.01), (1000, 10.01), (-10, 0), (-11, 0), (0, 10), (-8, 6)]:
            with self.subTest(wind=wind), self.assertRaisesRegex(ValueError, "Wind prevents"):
                self.metrics(wind)

    def test_small_positive_ground_speed_is_not_clamped(self):
        wind = (-10 + 5e-10, 0)
        result = self.metrics(wind)
        self.assertAlmostEqual(result["time"] / (1000 / (10 + wind[0])), 1)

    def test_turns_and_reverse_direction_are_measured_separately(self):
        result = self.metrics((3, 0), [[0, 0], [130, 0], [130, 100]])
        expected = 130 / 13 + 100 / math.sqrt(91)
        self.assertAlmostEqual(result["time"], expected)
        reverse = self.metrics((3, 0), [[130, 0], [0, 0]])
        self.assertAlmostEqual(reverse["time"], 130 / 7)

    def test_vertical_terms_are_wind_independent_and_no_old_penalty_is_added(self):
        for wind in [(0, 0), (-3, 0), (3, 4)]:
            flat = self.metrics(wind)
            lifted = self.metrics(wind, height=20)
            self.assertAlmostEqual(lifted["time"] - flat["time"], 20 / 3 + 20 / 2)
            self.assertAlmostEqual(lifted["energy"] - flat["energy"], 20 * (410 + 335))
        # A stationary horizontal path still performs the declared wind-free lift.
        result = self.metrics((100, 100), [[0, 0], [0, 0]], height=20)
        self.assertEqual(result["horizontal_time_s"], 0)
        self.assertEqual(result["energy"], 20 * (410 + 335))

    def test_uav_specific_feasibility_in_shared_cache(self):
        instance, city = small_instance()
        city["wind_field"] = {"base": {"wx": 0, "wy": 10}}
        problem = AssignmentProblem(instance, city)
        for u, uid in enumerate(problem.uav_ids):
            metric = problem.flight(-1, 0, u, layer="low")
            if problem.uavs[uid].Uv < 10:
                self.assertTrue(np.isinf(metric).all())
            else:
                route = problem.route(-1, 0, layer="low")
                core = _segment_metrics_with_fixed_layer(
                    route["path"], "low", problem.uavs[uid], problem.graphs.environment
                )
                np.testing.assert_allclose(metric, [core["time"], core["energy"], core["risk"]])
        blocked = Genome((0, 1, 2), (1, 2, 3), (0, 0, 0))
        self.assertTrue(np.isinf(problem.objectives(blocked)).all())
        result = evaluate_solution(
            problem.materialize(blocked),
            problem.tasks,
            problem.uavs,
            problem.graphs.environment,
            problem.sp,
        )
        self.assertFalse(result["_feasible"])

    def test_all_three_solvers_use_wind_adjusted_core_metrics(self):
        instance, city = small_instance()
        city["wind_field"] = {"base": {"wx": 2, "wy": 3}}
        snapshot = copy.deepcopy(instance)
        for name, config in [
            ("nsga2", {"population_size": 4}),
            ("moead_aco", {"weight_divisions": 1, "group_divisions": 1}),
            ("mpmo_acs", {"colony_size": 1}),
        ]:
            with self.subTest(name=name):
                result = solve_baseline(
                    name, instance, city, config=config, budget=SearchBudget(12), seed=11
                )
                self.assertTrue(result["solutions"])
                problem = AssignmentProblem(instance, city)
                for record in result["solutions"]:
                    checked = evaluate_solution(
                        record["solution"],
                        problem.tasks,
                        problem.uavs,
                        problem.graphs.environment,
                        problem.sp,
                    )
                    self.assertTrue(checked["_feasible"])
                    np.testing.assert_allclose(
                        [record[k] for k in OBJECTIVES], [checked[k] for k in OBJECTIVES]
                    )
        self.assertEqual(instance, snapshot)


if __name__ == "__main__":
    unittest.main()
