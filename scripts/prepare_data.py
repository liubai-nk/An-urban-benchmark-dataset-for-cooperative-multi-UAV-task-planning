"""Stage only the map and mission inputs from extracted study-area folders."""

import argparse
import csv
from pathlib import Path
import shutil

from uav_city_data.validation.dataset import study_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing the extracted study areas")
    args = parser.parse_args()
    sources = {}
    for meta in sorted(args.dataset.glob("*/metadata/study_area.csv")):
        area = meta.parents[1]
        try:
            study_recipe(area)
        except ValueError as exc:
            parser.error(str(exc))
        with meta.open(encoding="utf-8-sig") as stream:
            (record,) = csv.DictReader(stream)
        label = record["label"]
        if not label or not label.replace("_", "").isalnum():
            raise ValueError(f"Unrecognized label for {area.name}")
        data = area / "data"
        (mission,) = (data / "processed/muta/benchmark").glob("B*.json")
        if not mission.name.startswith(record["instance_id"] + "_"):
            raise ValueError(f"Unexpected instance in {area}")
        inputs = [mission, *(data / "processed" / label).glob("*")]
        for src in inputs:
            if src.is_file() and src.suffix in (".json", ".npz") and not src.name.startswith("."):
                sources[Path("data") / src.relative_to(data)] = src
        (osm,) = (data / "osm").glob("*.osm")
        sources[Path("data/raw") / label / osm.name] = osm
    if not sources:
        parser.error("Extract the study-area ZIP files under the supplied directory first.")
    for dest, source in sources.items():
        if dest.exists() and dest.read_bytes() != source.read_bytes():
            raise FileExistsError(f"Refusing to replace different data at {dest}")
    for dest, source in sources.items():
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    print(f"{len(sources)} input files ready under data/")


if __name__ == "__main__":
    main()
