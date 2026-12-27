"""Independent reference cases for the projection distance audit."""

import math
import unittest

from uav_city_data.validation.check_projection_distances import measure_segment, summarize


class ProjectionDistanceTests(unittest.TestCase):
    def test_equatorial_eastward_distance(self):
        # At the equator, the WGS84 equatorial radius equals the projection R.
        result = measure_segment(
            dict(id="east", geometry=[[0, 0], [1000, 0]], length=7), dict(lat=0, lon=0)
        )
        self.assertAlmostEqual(result["planar_length_m"], 1000)
        self.assertAlmostEqual(result["geodesic_length_m"], 1000, places=8)

    def test_polyline_keeps_intermediate_vertices(self):
        origin = dict(lat=1.28, lon=103.85)
        geometry = [[0, 0], [300, 400], [600, 0]]
        result = measure_segment(dict(id="bend", geometry=geometry), origin)
        self.assertEqual(result["planar_length_m"], 1000)
        # Check the sum of individual geodesic legs, not endpoint distance.
        legs = [
            measure_segment(dict(id=str(i), geometry=[a, b]), origin)
            for i, (a, b) in enumerate(zip(geometry, geometry[1:]))
        ]
        self.assertAlmostEqual(
            result["geodesic_length_m"], sum(r["geodesic_length_m"] for r in legs), places=9
        )
        self.assertAlmostEqual(
            result["absolute_relative_length_difference_percent"],
            100 * abs(1000 - result["geodesic_length_m"]) / result["geodesic_length_m"],
        )

    def test_northward_equatorial_distortion(self):
        # WGS84 meridional radius at the equator is a*(1-e^2).
        flattening = 1 / 298.257223563
        e2 = flattening * (2 - flattening)
        result = measure_segment(dict(id="north", geometry=[[0, 0], [0, 1]]), dict(lat=0, lon=0))
        self.assertAlmostEqual(result["geodesic_length_m"], 1 - e2, places=9)
        self.assertAlmostEqual(
            result["absolute_relative_length_difference_percent"], 100 * e2 / (1 - e2), places=7
        )

    def test_invalid_inputs_fail(self):
        for geometry in ([[0, 0]], [[0, 0], [0, 0]], [[0, 0], [math.nan, 1]]):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                measure_segment(dict(id="bad", geometry=geometry), dict(lat=0, lon=0))
        with self.assertRaises(ValueError):
            summarize([])


if __name__ == "__main__":
    unittest.main()
