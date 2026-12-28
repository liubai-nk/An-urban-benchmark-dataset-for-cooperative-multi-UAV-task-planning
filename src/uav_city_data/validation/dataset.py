"""Check the companion dataset before reproducing the reported experiments."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path


def add_dataset_argument(parser: ArgumentParser, *, allow_area: bool = False) -> None:
    """Use the repository's data directory unless the caller supplies another location."""
    description = "Dataset root or one extracted study area" if allow_area else "Dataset root"
    parser.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("data"),
        help=f"{description} (default: data/)",
    )


def study_recipe(area: Path, *, v1: bool = False) -> dict:
    """Check the mission parameters used in the benchmark experiments."""
    path = area / "metadata/generation_parameters.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Extract {area.name}.zip once into {area.parent}.")
    (recipe,) = json.loads(path.read_bytes())["instances"]
    params = recipe["parameters"]
    lo, hi, seed = (params[k] for k in ("duration_min_minutes", "duration_max_minutes", "seed"))
    end = 30 if v1 else 10
    if (lo, hi, seed) != (2, end, 100):
        raise ValueError(
            f"{area.name} uses {lo}–{hi} minute tasks and seed {seed}. "
            f"Reproduction requires the 2–{end} minute release with seed 100. "
            "Use the study-area archives with these generation parameters."
        )
    return recipe


def check_collection(root: Path) -> None:
    """Check all prerequisites before creating any cross-city output files."""
    index = root / "study_areas.csv"
    if not index.is_file():
        raise ValueError(
            f"Missing {index}. Pass the directory containing study_areas.csv as the dataset root."
        )
    with index.open(encoding="utf-8-sig") as stream:
        areas = list(csv.DictReader(stream))
    if len(areas) != 7 or {a["instance_id"] for a in areas} != {f"B{i:02d}" for i in range(1, 8)}:
        raise ValueError(f"Expected one row for each of B01–B07 in {index}.")
    for row in areas:
        study_recipe(root / row["study_area_folder"])
    if not (root / "Cross_city_validation/baseline/figure7.csv").is_file():
        raise ValueError(f"Extract Cross_city_validation.zip into {root}.")
