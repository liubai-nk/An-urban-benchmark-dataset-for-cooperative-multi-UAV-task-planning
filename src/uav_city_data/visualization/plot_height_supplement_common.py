"""Read plotting inputs without changing maps, reports, or source datasets."""

import json
from pathlib import Path

from uav_city_data.paths import ROOT, resolve_recorded

METHODS = ("default", "osm explicit height", "level", "External", "water")
COLORS = {
    "default": "#c7c7c7",
    "osm explicit height": "#4477aa",
    "level": "#eeaa44",
    "External": "#228855",
    "water": "#88ccee",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def translated_city(directory):
    report_path = directory / "report.json"
    report = load_json(report_path)
    after = load_json(directory / f"{directory.name}.json")
    # A repeated supplement may report an already supplemented input as "before".
    # Prefer the preserved original; otherwise restore old methods from provenance.
    if report.get("backup"):
        before = load_json(resolve_recorded(report["backup"], report_path))
    else:
        before = load_json(directory / f"{directory.name}.json")
    updates = {u["id"]: u for u in report["updates"]}
    for feature in before["building_features"]:
        update = updates.get(feature["id"])
        if update and feature.get("method") in {"External", "CityGML", "SF_CSV"}:
            feature["method"] = update["old_method"]
            feature["height"] = update["old_height"]
    return before, after, report


def counts(data):
    result = dict.fromkeys(METHODS, 0)
    for feature in data["building_features"]:
        method = (
            "water"
            if feature.get("feature_type") == "water" or feature.get("building_type") == "water"
            else feature.get("method")
        )
        method = {"CityGML": "External", "SF_CSV": "External"}.get(method, method)
        if method not in result:
            raise ValueError(f"Unknown height method {method!r} for {feature['id']}")
        result[method] += 1
    if not sum(result.values()):
        raise ValueError("Map has no building/water features")
    return result
