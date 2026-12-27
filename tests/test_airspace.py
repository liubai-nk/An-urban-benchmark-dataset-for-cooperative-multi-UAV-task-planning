"""Numerical and geometric checks for the airspace experiments in Figure 6."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from airspace.layer_comparison.measure import fixed_graph, legal_turn, search
from airspace.planner_comparison.costs import Environment, Raster, evaluate, smooth_loss
from airspace.planner_comparison.curvature import check_spans
from airspace.planner_comparison.prepare import WEIGHTS
from airspace.planner_comparison.routing import assemble, astar, bidirectional


class FixedLayerTests(unittest.TestCase):
    @staticmethod
    def network():
        # A direct corridor, plus a longer open route via the midpoint.
        return dict(
            xy=np.array([[0.0, 0.0], [30.0, 0.0], [15.0, 4.0]]),
            i=np.array([0, 0, 2]),
            j=np.array([1, 2, 1]),
            lower=np.array([True, False, False]),
            upper=np.array([False, True, True]),
            costs=np.array(
                [
                    [[2.0, 2000.0, 4.0], [1.2, 1200.0, 3.0], [1.1, 1100.0, 3.0]],
                    [[2.1, 2100.0, 4.0], [1.3, 1300.0, 3.0], [1.2, 1200.0, 3.0]],
                ]
            ),
        )

    def test_direction_and_altitude_costs(self):
        net = self.network()
        for upper, height, forward, reverse, risk in [
            (False, 20, 2.0, 2.1, 4.0),
            (True, 70, 2.3, 2.5, 2.4),
        ]:
            graph = fixed_graph(net, upper)
            for start, goal, dt in [(0, 1, forward), (1, 0, reverse)]:
                expected = (dt + height * (1 / 3 + 1 / 2), 1000 * dt + 745 * height, risk)
                for metric, cost in enumerate(expected):
                    result, ids = search(graph, start, goal, metric, True)
                    self.assertAlmostEqual(result, cost)
                    self.assertEqual(ids.tolist(), [start, 2, goal] if upper else [start, goal])
                    self.assertAlmostEqual(result, search(graph, start, goal, metric, False)[0])

    def test_turn_constraints(self):
        xy = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]])
        self.assertTrue(legal_turn(xy, 0, 1, 2, False))
        self.assertFalse(legal_turn(xy, 0, 1, 2, True))
        self.assertFalse(legal_turn(xy, 0, 1, 0, False))
        self.assertFalse(legal_turn(xy / 4, 0, 1, 2, False))

    def test_preference_order(self):
        np.testing.assert_allclose(WEIGHTS[:3], np.eye(3))
        np.testing.assert_allclose(WEIGHTS[3:6], np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]) / 2)
        np.testing.assert_allclose(WEIGHTS[6], np.ones(3) / 3)


def conditions():
    risk = Raster(np.array([[1.0, 2.0], [2.0, 1.0]]), 0.0, 0.0, 100.0, 100.0)
    dem = Raster(np.zeros((0, 0)), 0.0, 0.0, 1.0, 1.0)
    return Environment(risk, dem, 3.0, 1.0, 5.0, 1.0)


class PlannerTests(unittest.TestCase):
    def test_asymmetric_bidirectional(self):
        e = conditions()
        p = np.array(
            [
                [0.0, 0.0, 20.0],
                [50.0, 0.0, 30.0],
                [0.0, 50.0, 20.0],
                [50.0, 50.0, 40.0],
                [99.0, 50.0, 50.0],
            ]
        )
        g = assemble(
            e, p, len(p), np.array([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]], np.int32)
        )
        for w in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.001, 0.05])):
            matrix = csr_matrix((g.costs @ w, g.target, g.offsets), shape=(len(p), len(p)))
            expected = dijkstra(matrix, directed=True)
            self.assertNotAlmostEqual(expected[0, 4], expected[4, 0])
            for i, j in np.ndindex(expected.shape):
                if i == j:
                    continue
                path, value, _ = bidirectional(g, i, j, w)
                self.assertAlmostEqual(value, expected[i, j])
                self.assertAlmostEqual(value, evaluate(e, p[path])[:3] @ w)

    def test_corridor_turn_limit(self):
        e = conditions()
        xyz = np.array([[0.0, 0.0, 20.0], [5.0, 0.0, 20.0], [5.0, 5.0, 20.0]])
        g = assemble(e, xyz, len(xyz), np.array([[0, 1], [1, 2]], np.int32))
        path, value, _ = astar(g, 0, 2, np.array([1.0, 0.0, 0.0]), e, True)
        self.assertFalse(len(path))
        self.assertTrue(np.isinf(value))

    def test_upper_terminal_heights(self):
        e = conditions()
        xyz = np.array(
            [
                [0.0, 0.0, 70.0],
                [40.0, 0.0, 70.0],
                [0.0, 0.0, 30.0],
                [40.0, 0.0, 30.0],
                [-2.0, 0.0, 0.0],
                [42.0, 0.0, 0.0],
            ]
        )
        g = assemble(
            e, xyz, 4, np.array([[0, 1], [2, 3], [4, 0], [4, 2], [5, 1], [5, 3]], np.int32)
        )
        w = np.array([1.0, 0.0, 0.0])
        ids, cost, _ = astar(g, 4, 5, w, e, False)
        np.testing.assert_array_equal(ids, [4, 0, 1, 5])
        voxels, free, _ = bidirectional(g, 4, 5, w)
        np.testing.assert_array_equal(voxels, [4, 2, 3, 5])
        self.assertAlmostEqual(cost - free, 40.0 / 3 + 40.0 / 2)

    def test_terrain_extremum(self):
        # A diagonal across this saddle rises and falls by 5 m within one DEM cell.
        e = conditions()._replace(
            dem=Raster(np.array([[0.0, 10.0], [10.0, 0.0]]), 0.0, 0.0, 1.0, 1.0)
        )
        v = evaluate(e, np.array([[0.0, 0.0, 20.0], [1.0, 1.0, 20.0]]))
        np.testing.assert_allclose(v[3:5], [5.0, 5.0])

    def test_gradient(self):
        e = conditions()
        p = np.array([[1.0, 1.0, 24.0], [13.0, 8.0, 36.0], [23.0, 14.0, 32.0], [27.0, 26.0, 45.0]])
        field = np.random.default_rng(0).random((6, 4, 4))

        def objective(z):
            grad = np.zeros_like(z)
            value = smooth_loss(
                e, z, np.array([0.1, 0.0002, 0.03]), np.array([4.0, 4.0, 0.0, 0.0]), field, grad
            )
            return value, grad

        _, exact = objective(p)
        for i, j in np.ndindex(p.shape):
            delta = np.zeros_like(p)
            delta[i, j] = 1e-5
            numerical = (objective(p + delta)[0] - objective(p - delta)[0]) / 2e-5
            self.assertAlmostEqual(exact[i, j], numerical, places=7)

    def test_continuous_curvature(self):
        self.assertTrue(check_spans(np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [4.0, 0.0, 1.0]])))
        self.assertFalse(check_spans(np.array([[0.0, 0.0, 1.0], [2.0, 1.0, 1.0], [4.0, 0.0, 1.0]])))


if __name__ == "__main__":
    unittest.main()
