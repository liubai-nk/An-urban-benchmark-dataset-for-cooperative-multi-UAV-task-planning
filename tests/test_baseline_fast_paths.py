"""Regression checks against the scalar routing and evaluation rules."""

from dataclasses import replace
from itertools import product
import unittest

import numpy as np
from shapely import STRtree, box

from test_baselines import small_instance
from uav_city_data.baselines import shortest_paths as sp
from uav_city_data.baselines.common import AssignmentProblem, dominates
from uav_city_data.core.muta_core import EPS, _sample_path


class BaselineFastPathTests(unittest.TestCase):
    def test_turn_filter_preserves_order_and_angle_threshold(self):
        graph = AssignmentProblem(*small_instance()).graphs.high
        for angle in (44.999, 45.0, 45.001):
            adjusted = replace(graph, max_turn_deg=angle)
            for previous, incoming in enumerate(adjusted.adjacency):
                for edge in incoming:
                    current = edge.target
                    expected = tuple(
                        e
                        for e in adjusted.adjacency[current]
                        if sp._turn_allowed(adjusted.positions, previous, current, e.target, angle)
                    )
                    self.assertEqual(adjusted.turn_edges[current][previous], expected)

    def test_distance_cache_is_local_to_layer_and_solve(self):
        instance, city = small_instance()
        p = AssignmentProblem(instance, city)
        for layer in ("low", "high"):
            graph = getattr(p.graphs, layer)
            for source, label in ((-1, "Sp"), (0, "T101"), (1, "T307")):
                actual = p.oracle.route(source, 2, layer)
                expected = sp.astar_shortest_path(graph, label, "T502")
                for field in ("node_path", "path", "length", "graph_length"):
                    np.testing.assert_array_equal(actual[field], expected[field])
            self.assertEqual(list(p.oracle._heuristics[layer]), [graph.labels["T502"]])
        fresh = AssignmentProblem(instance, city, prebuilt_graphs=p.graphs)
        self.assertEqual(fresh.oracle._heuristics, {"low": {}, "high": {}})
        self.assertFalse(fresh.oracle.routes)

    def test_longest_visible_shortcut_across_multiple_batches(self):
        graph = AssignmentProblem(*small_instance()).graphs.high
        obstacles = sp._Obstacles(
            STRtree([box(4, 1, 6, 75)]), np.array([[-1.0, -1.0], [11.0, 81.0]])
        )
        graph = replace(graph, obstacles=obstacles, max_turn_deg=90)
        points = np.vstack(([[0.0, 0.0]], np.column_stack((np.full(81, 10.0), np.arange(81)))))
        # Scalar longest-first reference, including the collision and angle tests.
        reference = points
        i = 0
        while i + 2 < len(reference):
            for j in range(len(reference) - 1, i + 1, -1):
                if obstacles.path_free(reference[[i, j]]):
                    candidate = np.concatenate((reference[: i + 1], reference[j:]))
                    if sp._turn_angles_ok(candidate, graph.max_turn_deg):
                        reference = candidate
                        break
            i += 1
        np.testing.assert_array_equal(sp._shortcut_high_path(points, graph), reference)

    def test_capabilities_and_dominance_match_array_predicates(self):
        p = AssignmentProblem(*small_instance())
        for mask in range(1, 1 << p.n):
            for task in range(p.m):
                total = p.capabilities[p.members(mask)].sum(axis=0) + EPS
                self.assertEqual(p.capable(task, mask), np.all(total >= p.demands[task]))
        vectors = [
            (0.0, 1.0, 2.0),
            (1.0, 1.0, 2.0),
            (1.0, 0.0, 2.0),
            (np.inf, 1.0, 2.0),
            (np.nan, 2.0, 3.0),
        ]
        for a, b in product(vectors, repeat=2):
            expected = np.all(np.asarray(a) <= b) and np.any(np.asarray(a) < b)
            self.assertEqual(dominates(a, b), expected)

    def test_dense_path_samples_match_scalar_blocks_bitwise(self):
        points = np.array([[-0.0, -0.0], [-0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, -0.0]])
        blocks = [
            point + np.arange(1)[:, None] / 1 * delta
            for point, delta in zip(points, np.diff(points, axis=0))
        ]
        expected = np.concatenate(blocks + [points[-1:]])
        self.assertEqual(_sample_path(points, 1.0).tobytes(), expected.tobytes())
