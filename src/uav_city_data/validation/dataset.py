"""Check the companion dataset before reproducing the reported experiments."""

import csv
import json
from pathlib import Path


def study_recipe(area: Path) -> dict:
    """Read a published study area and distinguish the two task-duration releases."""
    path = area / "metadata/generation_parameters.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Extract {area.name}.zip once into {area.parent}.")
    (recipe,) = json.loads(path.read_bytes())["instances"]
    params = recipe["parameters"]
    lo, hi, seed = (params[k] for k in ("duration_min_minutes", "duration_max_minutes", "seed"))
    if (lo, hi, seed) != (2, 10, 100):
        raise ValueError(
            f"{area.name} uses {lo}–{hi} minute tasks and seed {seed}. "
            "Reproduction requires the 2–10 minute release with seed 100. "
            "Extract matching archives into a new directory. Renaming v1 will not convert it."
        )
    return recipe


def check_collection(root: Path) -> None:
    """Check all prerequisites before creating any cross-city output files."""
    index = root / "study_areas.csv"
    if not index.is_file():
        raise ValueError(f"Missing {index}. Set DATASET to the folder containing study_areas.csv.")
    with index.open(encoding="utf-8-sig") as stream:
        areas = list(csv.DictReader(stream))
    if len(areas) != 7 or {a["instance_id"] for a in areas} != {f"B{i:02d}" for i in range(1, 8)}:
        raise ValueError(f"Expected one row for each of B01–B07 in {index}.")
    for row in areas:
        study_recipe(root / row["study_area_folder"])
    if not (root / "Cross_city_validation/baseline/figure7.csv").is_file():
        raise ValueError(f"Extract Cross_city_validation.zip into {root}.")
