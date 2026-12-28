"""Public evaluation must independently validate submitted polylines."""

from copy import deepcopy
import unittest

from test_baselines import small_instance
from uav_city_data.core.muta_core import (
    build_from_dataset_instance,
    evaluate_solution,
    prepare_city_map,
)


def corridor(name, a, b, xy):
    return dict(id=name, start_intersection_id=a, end_intersection_id=b, geometry=xy)


def building(x, y, roof=50, bottom=0):
    return dict(
        polygon=[[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]], height=roof, min_height=bottom
    )


class SpatialEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.mission, self.city = small_instance()
        del self.city["terrain_field"]
        self.city["building_features"] = []
        self.mission["tasks"] = self.mission["tasks"][:1]
        self.out = dict(Start="Sp", End=101, path=[[0, 0], [20, 0]], layer="low")
        self.back = dict(Start=101, End="Sp", path=[[20, 0], [0, 0]], layer="high", kind="return")
        self.plan = {"task_alliances": [[101, [9]]], "uav_paths": {"9": [self.out, self.back]}}

    def evaluate(self, env=None):
        tasks, fleet, sp = build_from_dataset_instance(self.mission)
        return evaluate_solution(self.plan, tasks, fleet, self.city if env is None else env, sp)

    def reject(self, reason, leg=0, env=None):
        r = self.evaluate(env)
        self.assertIs(r["_feasible"], False)
        self.assertIs(r["_spatial_feasible"], False)
        self.assertIsNone(r["_schedule_feasible"])
        self.assertEqual(r["_spatial_error"]["reason"], reason)
        if leg is not None:
            self.assertEqual(r["_spatial_error"]["leg_index"], leg)

    def test_clear_endpoints_do_not_excuse_an_intersecting_interior(self):
        self.city["building_features"] = [building(9, -0.5)]
        for layer in ("low", "high"):
            self.out["layer"] = layer
            self.reject("building_clearance")
            self.reject("building_clearance", env=prepare_city_map(self.city))

    def test_blocked_high_layer_return_and_closed_margins(self):
        # The upper flight is 30 m AGL. The roof just touches the 28–32 m band.
        self.city["building_features"] = [building(8, 1, 28)]
        self.reject("building_clearance", leg=1)
        self.city["building_features"][0]["height"] = 27.99
        self.assertTrue(self.evaluate()["_feasible"])

    def test_bounds_and_missing_map(self):
        self.back["path"].insert(1, [9, 11])
        self.reject("outside_bounds", leg=1)
        self.reject("missing_bounds", leg=None, env={})

    def test_landing_column_below_cruise_height(self):
        self.city["building_features"] = [building(19.5, -0.5, 5)]
        self.reject("blocked_vertical")

    def test_upper_layer_is_continuous_and_cache_tracks_vertices(self):
        self.out["layer"] = "high"
        self.out["path"].insert(1, [12.7, 2.3])
        env = prepare_city_map(self.city)
        self.assertTrue(self.evaluate(env)["_feasible"])
        self.out["layer"] = "low"
        self.reject("invalid_corridor_walk", env=env)
        self.out["path"][1][1] = 0.0
        good = self.evaluate(env)
        self.assertTrue(
            good["_feasible"] and good["_spatial_feasible"] and good["_schedule_feasible"]
        )
        self.assertIsNone(good["_spatial_error"])
        self.out["path"][1][1] = 0.1
        self.reject("invalid_corridor_walk", env=env)

    def test_connected_junction_may_be_omitted_on_a_straight(self):
        self.city["intersection_nodes"].append(dict(id="c", x=10, y=0))
        self.city["road_segments"] = [
            corridor("ac", "a", "c", [[0, 0], [3, 0], [10, 0]]),
            corridor("cb", "c", "b", [[10, 0], [60, 0]]),
        ]
        for path in ([[0, 0], [20, 0]], [[0, 0], [4, 0], [4, 0], [11.2, 0], [20, 0]]):
            self.out["path"] = path
            self.assertTrue(self.evaluate()["_feasible"])

    def test_bends_must_be_followed_even_if_all_submitted_vertices_are_on_roads(self):
        self.city["road_segments"][0]["geometry"] = [[0, 0], [10, 5], [20, 0], [60, 0]]
        self.reject("invalid_corridor_walk")
        self.out["path"] = [[0, 0], [2, 1], [10, 5], [15, 2.5], [20, 0]]
        self.assertTrue(self.evaluate()["_feasible"])

    def test_crossing_is_not_a_junction(self):
        self.city["intersection_nodes"] += [dict(id="c", x=10, y=-8), dict(id="d", x=10, y=8)]
        self.city["road_segments"].append(corridor("cd", "c", "d", [[10, -8], [10, 8]]))
        self.mission["tasks"][0]["Tp"] = [10, 5]
        self.out["path"] = [[0, 0], [10, 0], [10, 5]]
        self.back["path"] = [[10, 5], [0, 0]]
        self.reject("invalid_corridor_walk")

    def test_attachments_at_coincident_crossing_are_mission_specific(self):
        self.city["intersection_nodes"] += [dict(id="c", x=10, y=-8), dict(id="d", x=10, y=8)]
        self.city["road_segments"].append(corridor("cd", "c", "d", [[10, -8], [10, 8]]))
        t = self.mission["tasks"][0]
        t["Tp"] = [10, 0]
        self.out["path"][-1] = self.back["path"][0] = [10, 0]
        env = prepare_city_map(self.city)
        t["position_meta"] = dict(road_id="ab", road_fraction=1 / 6)
        self.assertTrue(self.evaluate(env)["_feasible"])
        t["position_meta"] = dict(road_id="cd", road_fraction=0.5)
        self.reject("invalid_corridor_walk", env=env)

    def test_schedule_cannot_be_bypassed_and_input_is_unchanged(self):
        self.plan["uav_paths"]["9"].pop()
        before = deepcopy(self.plan)
        r = self.evaluate()
        self.assertTrue(r["_spatial_feasible"])
        self.assertFalse(r["_schedule_feasible"])
        self.assertFalse(r["_feasible"])
        self.assertEqual(before, self.plan)

    def test_clipped_boundary_and_water_follow_published_policy(self):
        self.city["building_features"] = [
            dict(building(8, -0.5), feature_type="water"),
            dict(height=60, polygon=[[12, -10], [13, -10], [13, 1], [12, 1]]),
        ]
        self.assertTrue(self.evaluate()["_feasible"])
        self.reject("building_clearance", env=prepare_city_map(self.city, v1=True))

    def test_legacy_buffer_and_explicit_map_version(self):
        self.city["building_features"] = [building(8, 0.5, 16)]
        current = prepare_city_map(self.city)
        self.assertTrue(self.evaluate(current)["_feasible"])
        self.reject("building_clearance", env=prepare_city_map(self.city, v1=True))
        with self.assertRaises(ValueError):
            prepare_city_map(current, v1=True)
