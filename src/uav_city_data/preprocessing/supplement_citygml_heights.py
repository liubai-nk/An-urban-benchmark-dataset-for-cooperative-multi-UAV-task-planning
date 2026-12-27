"""Fill default/level OSM building heights from overlapping Tokyo CityGML footprints.

Run with a Python environment containing lxml, numpy, pyproj and shapely:
    uav-city supplement-citygml --dry-run
    uav-city supplement-citygml

Only height and method of confidently matched default/level buildings change.
The separate report records source IDs, match scores and rejected matches.
"""

import argparse
import json
import math
from pathlib import Path

from uav_city_data.paths import RAW, INTERIM
import re

from lxml import etree
import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


NS = {
    "gml": "http://www.opengis.net/gml",
    "bldg": "http://www.opengis.net/citygml/building/2.0",
}
from uav_city_data.preprocessing.supplement_heights_common import (
    polygonal,
    RADIUS,
    supplement,
    report_paths,
    load_report,
    database_crs,
    finish,
    method_counts,
)


def read_sources(directory, meta):
    origin = meta["origin_wgs84"]
    bounds = meta["bounds_wgs84"]
    local = meta["bounds_local"]
    region = box(local["min_x"], local["min_y"], local["max_x"], local["max_y"])
    cos_lat = math.cos(math.radians(origin["lat"]))
    sources, selected = [], []

    for path in sorted(directory.glob("*.gml")):
        with path.open() as stream:
            header = stream.read(6000)
        lower = re.search(r"<gml:lowerCorner>(.*?)</gml:lowerCorner>", header)
        upper = re.search(r"<gml:upperCorner>(.*?)</gml:upperCorner>", header)
        if not lower or not upper:
            raise ValueError(f"Missing tile envelope: {path}")
        lo, hi = [list(map(float, item[1].split())) for item in (lower, upper)]
        if (
            lo[0] > bounds["maxlat"]
            or hi[0] < bounds["minlat"]
            or lo[1] > bounds["maxlon"]
            or hi[1] < bounds["minlon"]
        ):
            continue
        selected.append(path.name)
        crs = re.search(r'<gml:Envelope srsName="([^"]+)"', header)[1]
        transform = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

        def ring(element):
            position = element.find(".//gml:posList", NS)
            if position is None:
                raise ValueError(f"Missing polygon coordinates: {path}")
            coords = np.fromstring(position.text, sep=" ").reshape(-1, 3)
            # EPSG:6697 stores latitude, longitude, elevation, in that order.
            lon, lat, _ = transform.transform(coords[:, 1], coords[:, 0], coords[:, 2])
            return np.column_stack(
                (
                    RADIUS * np.radians(lon - origin["lon"]) * cos_lat,
                    RADIUS * np.radians(lat - origin["lat"]),
                )
            )

        for _, building in etree.iterparse(
            str(path), events=("end",), tag=f"{{{NS['bldg']}}}Building"
        ):
            measured = building.find("bldg:measuredHeight", NS)
            height = float(measured.text) if measured is not None else None
            if measured is not None and measured.get("uom") not in {"m", "#m", None}:
                raise ValueError(f"Unsupported height unit: {measured.get('uom')}")
            if height is not None and math.isfinite(height) and height > 0:
                polygons = []
                # LOD0 roof edges are the surveyed plan outline in this dataset.
                surface = building.find("bldg:lod0FootPrint", NS)
                if surface is None:
                    surface = building.find("bldg:lod0RoofEdge", NS)
                if surface is not None:
                    for item in surface.findall(".//gml:Polygon", NS):
                        exterior = item.find("gml:exterior", NS)
                        if exterior is not None:
                            polygons.append(
                                polygonal(
                                    Polygon(
                                        ring(exterior),
                                        [ring(hole) for hole in item.findall("gml:interior", NS)],
                                    )
                                )
                            )
                if polygons:
                    geometry = polygonal(unary_union(polygons))
                    if not geometry.is_empty and geometry.area > 0 and geometry.intersects(region):
                        sources.append(
                            {
                                "geometry": geometry,
                                "height": height,
                                "source_id": building.get(f"{{{NS['gml']}}}id"),
                                "file": path.name,
                                "source_crs": crs,
                            }
                        )
            building.clear()
            # Discard processed siblings to keep large tiles out of memory.
            while building.getparent().getprevious() is not None:
                del building.getparent().getparent()[0]
    return sources, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=INTERIM / "Japan/Japan.json")
    parser.add_argument("--citygml", type=Path, default=RAW / "building_heights/japan/udx/bldg")
    parser.add_argument("--report", type=Path, help="Report path; dry runs use a separate report.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    canonical, args.report, default = report_paths(args.map, args.report, "citygml", args.dry_run)
    original = args.map.read_bytes()
    data = json.loads(original)
    before = method_counts(data["building_features"])
    previous = load_report(canonical) or load_report(default)
    for feature in data["building_features"]:
        if feature.get("method") == "CityGML":
            feature["method"] = "External"
    sources, _ = read_sources(args.citygml, data["map_meta"])
    if not sources:
        raise ValueError("No CityGML buildings found in the map bounds")
    updates, rejected = supplement(data, sources)
    finish(
        args,
        original,
        data,
        args.citygml,
        database_crs([(s["source_crs"], ["latitude", "longitude", "elevation"]) for s in sources]),
        before,
        updates,
        rejected,
        previous,
        args.map.with_name(args.map.stem + "_before_citygml_heights.json"),
    )


if __name__ == "__main__":
    main()
