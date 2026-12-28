"""Version and extraction errors should be actionable before a long run."""

from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile
import unittest

from uav_city_data.validation.dataset import add_dataset_argument, check_collection, study_recipe


class DatasetTests(unittest.TestCase):
    def test_default_and_custom_dataset_paths(self):
        for allow_area in (False, True):
            parser = ArgumentParser()
            add_dataset_argument(parser, allow_area=allow_area)
            self.assertEqual(parser.parse_args([]).dataset, Path("data"))
            custom = Path("datasets") / "benchmark"
            self.assertEqual(parser.parse_args([str(custom)]).dataset, custom)

    def test_wrong_root(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "study_areas.csv"):
                check_collection(Path(root))

    def test_mission_versions(self):
        with tempfile.TemporaryDirectory() as root:
            area = Path(root) / "Paris"
            meta = area / "metadata"
            meta.mkdir(parents=True)
            path = meta / "generation_parameters.json"
            for end, seed in [(30, 100), (10, 123), (10, 100)]:
                settings = dict(duration_min_minutes=2, duration_max_minutes=end, seed=seed)
                path.write_text(json.dumps({"instances": [{"parameters": settings}]}))
                if (end, seed) == (30, 100):
                    self.assertEqual(study_recipe(area, v1=True)["parameters"], settings)
                else:
                    with self.assertRaisesRegex(ValueError, "2–30 minute release"):
                        study_recipe(area, v1=True)
                if (end, seed) == (10, 100):
                    self.assertEqual(study_recipe(area)["parameters"], settings)
                else:
                    with self.assertRaisesRegex(ValueError, "2–10 minute release"):
                        study_recipe(area)
