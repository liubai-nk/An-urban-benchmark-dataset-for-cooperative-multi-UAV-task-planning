"""Check the workflow's plan selection, provenance and three-dimensional paths."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.analyze import figure1_plan, flight_vertices, representative
from test_baselines import small_instance
from uav_city_data.core.muta_core import prepare_city_map


class Figure1Tests(unittest.TestCase):
    def test_selection_uses_each_front_range_and_preserves_precision(self):
        front = np.array([[10, 5000, 6], [14, 3000, 4], [20, 1000, 2]])
        scaled, distances, index = representative(front)
        np.testing.assert_allclose(scaled[1], [0.4, 0.5, 0.5])
        self.assertAlmostEqual(distances[1], np.sqrt(0.66))
        self.assertEqual(index, 1)
        # These two candidates tie at ten decimal places but differ at full precision.
        close = np.array([[0, 1, 1], [0.4, 0.5, 0.5], [0.5, 0.4, 0.5 - 1e-12], [1, 0, 0]])
        self.assertEqual(representative(close)[2], 2)
        self.assertEqual(representative(close.round(10))[2], 1)

    def test_undefined_scaling_is_rejected(self):
        for x in (0, np.nan):
            with self.assertRaises(ValueError):
                representative(np.array([[0, 1, 2], [x, 0, 1]]))

    def test_source_links_follow_reference_indices_and_run_ids(self):
        fields = ["F1_makespan", "F2_total_energy", "F3_total_risk"]
        front = np.array([[1, 5, 6], [2, 2, 4], [3, 1, 3]])
        plans, rows = [], []
        for i, values in enumerate(front.tolist()):
            source = dict(algorithm="NSGA-II", seed=2, point_index=4 - i)
            plans.append(dict(reference_index=i, objectives=values, **source))
            rows.append(dict(zip(fields, values), **source))
        runs = pd.DataFrame(rows[::-1])
        with tempfile.TemporaryDirectory() as tmp:
            area = Path(tmp)
            folder = area / "baseline"
            folder.mkdir()
            archive = folder / "reference_plans.jsonl"
            archive.write_text("".join(json.dumps(p) + "\n" for p in plans))
            table, plan = figure1_plan(area, front, runs, fields)
            self.assertEqual(plan, plans[1])
            self.assertEqual(table.illustrated.tolist(), [0, 1, 0])
            self.assertEqual(table.point_index.tolist(), [4, 3, 2])
            runs.loc[0, fields[0]] += 1
            with self.assertRaises(AssertionError):
                figure1_plan(area, front, runs, fields)
            archive.write_text(json.dumps(plans[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                figure1_plan(area, front, runs, fields)

    def test_return_follows_terrain_and_includes_both_vertical_segments(self):
        _, environment = small_instance()
        leg = dict(path=[[20, 0], [0, 0]], layer="high", End="Sp", kind="return")
        xyz = flight_vertices(leg, prepare_city_map(environment))
        self.assertEqual(xyz[:2], [[20, 0, 4], [20, 0, 34]])
        self.assertIn([10, 0, 32], xyz)
        self.assertEqual(xyz[-2:], [[0, 0, 30], [0, 0, 0]])
