"""Coverage must respect the planner's two-sided vertical clearance."""

import unittest

from shapely.geometry import LineString, box

from uav_city_data.visualization.plot_corridor_osm_coverage import obstacle_buildings


class CoverageHeightTests(unittest.TestCase):
    def test_clearance_boundaries_and_suspended_buildings(self):
        # At H=20, the closed safety slab is [18, 22] m AGL.
        cases = [
            (0, 17.9, False),
            (0, 18, True),
            (22, 40, True),
            (22.1, 40, False),
            (19, 21, True),
            (0, 50, True),
        ]
        footprint = [[0, 0], [1, 0], [1, 1], [0, 1]]
        for bottom, top, expected in cases:
            with self.subTest(bottom=bottom, top=top):
                tree, count = obstacle_buildings(
                    {"building_features": [dict(min_height=bottom, height=top, polygon=footprint)]},
                    box(-1, -1, 2, 2),
                    20,
                )
                self.assertEqual(count, int(expected))
                # Horizontal boundary contact also blocks a road.
                hits = tree.query(LineString([[-1, 0], [2, 0]]), predicate="intersects")
                self.assertEqual(bool(len(hits)), expected)

    def test_missing_bottom_water_holes_and_outside_features(self):
        footprint = [[0, 0], [10, 0], [10, 10], [0, 10]]
        hole = [[3, 3], [7, 3], [7, 7], [3, 7]]
        tree, count = obstacle_buildings(
            {
                "building_features": [
                    dict(height=30, polygon=footprint, holes=[hole]),
                    dict(height=30, polygon=footprint, feature_type="water"),
                    dict(height=30, polygon=[[50, 50], [51, 50], [51, 51], [50, 51]]),
                ]
            },
            box(-1, -1, 11, 11),
            20,
        )
        self.assertEqual(count, 1)
        self.assertEqual(len(tree.query(LineString([[4, 5], [6, 5]]), predicate="intersects")), 0)

    def test_invalid_height_interval_is_rejected(self):
        for bottom, top in [(40, 30), (float("nan"), 30), (0, float("inf"))]:
            with self.subTest(bottom=bottom, top=top), self.assertRaises(ValueError):
                obstacle_buildings(
                    {
                        "building_features": [
                            dict(min_height=bottom, height=top, polygon=[[0, 0], [1, 0], [0, 1]])
                        ]
                    },
                    box(-1, -1, 2, 2),
                    20,
                )


if __name__ == "__main__":
    unittest.main()
