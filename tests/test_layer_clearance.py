"""Baseline obstacle selection, layer-specific clearance and evaluation budget."""

import unittest
import numpy as np
from test_baselines import small_instance
from uav_city_data.baselines.common import (
    AssignmentProblem,
    SearchBudget,
    SearchRun,
    Genome,
)
from uav_city_data.baselines.shortest_paths import _build_obstacles


class LayerClearanceTests(unittest.TestCase):
    def test_closed_slab(self):
        for bottom, top, margin, expected in (
            (0, 27.99, 2, False),
            (0, 28, 2, True),
            (0, 30, 2, True),
            (32, 60, 2, True),
            (32.01, 60, 2, False),
            (0, 30, 0, True),
            (30, 60, 0, True),
            (0, 30 - 1e-10, 0, False),
            (30 + 1e-10, 60, 0, False),
        ):
            with self.subTest(bottom=bottom, top=top, margin=margin):
                feature = dict(
                    min_height=bottom,
                    height=top,
                    polygon=[[0, 0], [1, 0], [1, 1], [0, 1]],
                )
                obs = _build_obstacles(
                    {"building_features": [feature]},
                    30,
                    [[-1, -1], [2, 2]],
                    0.0,
                    margin,
                )
                self.assertEqual(len(obs.tree.geometries), int(expected))

    def test_layer_buffers_and_clipped_footprints(self):
        instance, city = small_instance()
        city["building_features"] = [
            dict(height=40, polygon=[[8, 0.5], [9, 0.5], [9, 2], [8, 2]]),
            dict(height=40, polygon=[[-9.99, -1], [1, -1], [1, 1], [-9.99, 1]]),
        ]
        g = AssignmentProblem(instance, city).graphs
        for layer in (g.low, g.high):
            self.assertEqual(len(layer.obstacles.tree.geometries), 1)
            self.assertTrue(layer.obstacles.free_points(np.array([[0.0, 0.0]])).all())
        line = np.array([[0.0, 0.0], [20.0, 0.0]])
        self.assertTrue(g.low.obstacles.path_free(line))
        self.assertFalse(g.high.obstacles.path_free(line))
        self.assertFalse(g.low.obstacles.path_free(line + [0.0, 0.5]))
        legacy = AssignmentProblem(
            instance, city, low_building_buffer_m=1.0, exclude_boundary_buildings=False
        ).graphs
        self.assertFalse(legacy.low.obstacles.path_free(line))
        self.assertEqual(len(legacy.high.obstacles.tree.geometries), 2)

    def test_one_budget_unit_per_returned_candidate(self):
        instance, city = small_instance()
        city["building_features"] = [
            dict(height=40, polygon=[[19, -1], [21, -1], [21, 1], [19, 1]])
        ]
        problem = AssignmentProblem(instance, city)
        run = SearchRun(problem, SearchBudget(2), seed=0)
        genome = Genome((0, 1, 2), (1, 2, 3), (0, 0, 0))
        problem.repair_layers(genome)
        self.assertGreater(problem.route_queries, 1)
        self.assertEqual(run.evaluations, 0)
        for count in (1, 2):
            self.assertFalse(run.evaluate(genome).feasible)
            self.assertEqual((run.evaluations, run.feasible_evaluations), (count, 0))
        self.assertEqual(run.history, [])
