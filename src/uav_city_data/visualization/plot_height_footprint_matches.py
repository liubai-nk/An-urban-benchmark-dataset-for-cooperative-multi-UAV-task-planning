#!/usr/bin/env python3
"""Draw original OSM buildings and external footprints for data/interim/height_supplement cities.

Grey fill: original default/level buildings before supplementation.
Green outline: external footprint adopted by the
saved report. Red outline: valid external footprint in the source search region
not adopted by any building (including sources overlapping explicit OSM heights).
Uses saved matching decisions, rather than rerunning matching with newer rules.

uav-city plot-height-matches
uav-city plot-height-matches --cities Shenzhen --dpi 300
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath
from matplotlib.patches import Patch, PathPatch
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from uav_city_data.visualization.plot_height_supplement_common import (
    ROOT,
    translated_city,
    resolve_recorded,
)
from uav_city_data.preprocessing.supplement_heights_common import polygonal

GREY, GREEN, RED = "#b7b7b7", "#159447", "#dc3545"


def read_external(city, directory, meta, report):
    path = resolve_recorded(report["external_database"], directory / "report.json")
    if city == "Japan":
        from uav_city_data.preprocessing.supplement_citygml_heights import read_sources

        return read_sources(path, meta)[0]
    if city == "Paris":
        from uav_city_data.preprocessing.supplement_bdtopo_heights import read_sources

        return read_sources(path, meta)[0]
    if city == "San_Francisco":
        from uav_city_data.preprocessing.supplement_sf_csv_heights import read_sources

        return read_sources(path, meta)[0]
    if city == "Shenzhen":
        from uav_city_data.preprocessing.supplement_shenzhen_heights import (
            read_sources,
            MAX_TRANSLATION_M,
        )

        return read_sources(path, meta, search_radius_m=MAX_TRANSLATION_M)[0]
    raise ValueError(f"No external source reader configured for {city}")


def parts(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    else:
        for part in getattr(geometry, "geoms", []):
            yield from parts(part)


def boundaries(geometry):
    for part in parts(geometry):
        yield list(part.exterior.coords)
        for ring in part.interiors:
            yield list(ring.coords)


def filled_patch(geometry):
    vertices, codes = [], []
    for part in parts(geometry):
        # Opposite winding preserves courtyard holes in Matplotlib's fill rule.
        part = orient(part, sign=1)
        for ring in [part.exterior, *part.interiors]:
            coordinates = list(ring.coords)
            vertices.extend(coordinates)
            codes.extend(
                [PlotPath.MOVETO]
                + [PlotPath.LINETO] * (len(coordinates) - 2)
                + [PlotPath.CLOSEPOLY]
            )
    return PathPatch(PlotPath(vertices, codes)) if vertices else None


def prepare(city, directory):
    before, after, report = translated_city(directory)
    sources = read_external(city, directory, after["map_meta"], report)
    features = {f["id"]: f for f in after["building_features"]}
    accepted = {}
    for update in report["updates"]:
        if update["id"] not in features or features[update["id"]].get("method") != "External":
            raise ValueError(f"Report update does not match the current map: {city}/{update['id']}")
        key = (str(update["source_id"]), update.get("source_file", update.get("file")))
        offset = tuple(update.get("match_translation_m", [0.0, 0.0]))
        accepted.setdefault(key, set()).add(offset)
    originals = []
    for feature in before["building_features"]:
        if feature.get("method") not in {"default", "level"}:
            continue
        if feature.get("feature_type") == "water" or feature.get("building_type") == "water":
            continue
        geometry = polygonal(Polygon(feature["polygon"], feature.get("holes", [])))
        if not geometry.is_empty and geometry.area > 0:
            originals.append(geometry)
    green, red, found = [], [], set()
    for source in sources:
        key = (str(source["source_id"]), source.get("file"))
        if key in accepted:
            found.add(key)
            for dx, dy in sorted(accepted[key]):
                green.append(translate(source["geometry"], xoff=dx, yoff=dy))
        else:
            red.append(source["geometry"])
    if missing := set(accepted) - found:
        raise ValueError(
            f"{city}: {len(missing)} adopted source footprints missing: {list(missing)[:3]}"
        )
    summary = dict(
        city=city,
        original_buildings=len(originals),
        accepted_osm_buildings=len(report["updates"]),
        adopted_external_sources=len(found),
        adopted_positions=len(green),
        unused_external_sources=len(red),
    )
    return dict(
        city=city,
        meta=after["map_meta"],
        originals=originals,
        green=green,
        red=red,
        summary=summary,
    )


def draw(ax, item, linewidth):
    patches = [
        patch for geometry in item["originals"] if (patch := filled_patch(geometry)) is not None
    ]
    ax.add_collection(
        PatchCollection(patches, facecolor=GREY, edgecolor="#888888", linewidth=0.22, zorder=1)
    )
    for key, color, order in [("red", RED, 2), ("green", GREEN, 3)]:
        lines = [ring for geometry in item[key] for ring in boundaries(geometry)]
        ax.add_collection(
            LineCollection(lines, colors=color, linewidths=linewidth, alpha=0.9, zorder=order)
        )
    bounds = item["meta"]["bounds_local"]
    ax.set_xlim(bounds["min_x"], bounds["max_x"])
    ax.set_ylim(bounds["min_y"], bounds["max_y"])
    ax.set_aspect("equal")
    ax.set_xlabel("Local easting (m)", fontsize=8)
    ax.set_ylabel("Local northing (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(item["city"].replace("_", " "), fontsize=12)
    s = item["summary"]
    ax.text(
        0.01,
        0.01,
        f"Adopted sources: {s['adopted_external_sources']:,}  |  Unused sources: {s['unused_external_sources']:,}",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=3),
    )


def legend(fig):
    fig.legend(
        handles=[
            Patch(facecolor=GREY, label="Original OSM default / level"),
            Line2D([], [], color=GREEN, label="Adopted external footprints"),
            Line2D([], [], color=RED, label="Unused external footprints"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )


def save(fig, stem, dpi):
    for extension in ["png", "pdf"]:
        path = stem.with_suffix("." + extension)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path, flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--translate-dir", type=Path, default=ROOT / "data/interim/height_supplement"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/height_supplement")
    parser.add_argument(
        "--cities",
        nargs="+",
        help="Default: all cities with report.json in data/interim/height_supplement",
    )
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--line-width", type=float, default=0.65)
    args = parser.parse_args()
    cities = args.cities or sorted(p.parent.name for p in args.translate_dir.glob("*/report.json"))
    if not cities:
        parser.error("No city reports found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for city in cities:
        print(f"Loading {city} external footprints...", flush=True)
        item = prepare(city, args.translate_dir / city)
        items.append(item)
        fig, ax = plt.subplots(figsize=(9, 8))
        draw(ax, item, args.line_width)
        legend(fig)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, args.output_dir / f"{city}_footprint_matches", args.dpi)
    columns = min(2, len(items))
    rows = (len(items) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(7 * columns, 6.3 * rows), squeeze=False)
    for ax, item in zip(axes.flat, items):
        draw(ax, item, args.line_width)
    for ax in list(axes.flat)[len(items) :]:
        ax.set_visible(False)
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, args.output_dir / "all_cities_footprint_matches", args.dpi)
    (args.output_dir / "footprint_match_summary.json").write_text(
        json.dumps([item["summary"] for item in items], indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
