#!/usr/bin/env python3
"""Convert OSM XML into the raw reference-map JSON used by Corridor Studio."""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

WGS84_RADIUS_M = 6_378_137.0
OSM_EXPLICIT_HEIGHT_METHOD = "osm explicit height"
UNKNOWN_BUILDING_TYPE = "unknown building"
DEFAULT_MIN_WATER_AREA_M2 = 1_000.0
DEFAULT_FLOOR_HEIGHT_M = 3.0
DEFAULT_ROOF_LEVEL_HEIGHT_M = 1.5
DEFAULT_LANE_WIDTH_M = 4.0
DEFAULT_ROAD_WIDTHS = {
    "motorway": 24.0,
    "motorway_link": 8.0,
    "trunk": 20.0,
    "trunk_link": 8.0,
    "primary": 16.0,
    "primary_link": 7.0,
    "secondary": 14.0,
    "secondary_link": 7.0,
    "tertiary": 12.0,
    "tertiary_link": 6.0,
    "residential": 8.0,
    "living_street": 6.0,
    "service": 5.0,
    "unclassified": 7.0,
}
EXCLUDED_HIGHWAYS = {
    "construction",
    "proposed",
    "raceway",
    "platform",
    "corridor",
    "footway",
    "path",
    "steps",
    "pedestrian",
    "cycleway",
    "bridleway",
}
RISK_AMENITIES = {
    "hospital": 1.8,
    "clinic": 1.3,
    "school": 1.4,
    "kindergarten": 1.3,
    "university": 1.4,
    "college": 1.3,
    "marketplace": 1.3,
    "bus_station": 1.2,
}
DEFAULT_BUILDING_HEIGHTS = {
    # Residential and accommodation.
    "apartments": 24.0,
    "residential": 18.0,
    "dormitory": 18.0,
    "hotel": 30.0,
    "house": 9.0,
    "detached": 9.0,
    "semidetached_house": 9.0,
    "terrace": 9.0,
    "bungalow": 4.0,
    "shophouse": 12.0,
    "cabin": 4.0,
    "hut": 3.0,
    # Commercial, institutional, and public buildings.
    "commercial": 24.0,
    "office": 30.0,
    "retail": 12.0,
    "hospital": 24.0,
    "school": 15.0,
    "kindergarten": 9.0,
    "college": 18.0,
    "university": 18.0,
    "public": 15.0,
    "civic": 18.0,
    "government": 24.0,
    "library": 18.0,
    "museum": 18.0,
    "theatre": 21.0,
    "fire_station": 12.0,
    "sports_centre": 12.0,
    "sports_hall": 12.0,
    "grandstand": 12.0,
    # Religious and historic buildings. The taller cathedral estimate is
    # supported by the measured examples in the supplied city extracts.
    "religious": 18.0,
    "church": 18.0,
    "cathedral": 36.0,
    "chapel": 12.0,
    "mosque": 18.0,
    "synagogue": 15.0,
    "temple": 10.0,
    "shrine": 10.0,
    "monastery": 15.0,
    "cloister": 9.0,
    "palace": 18.0,
    "castle": 18.0,
    # Transport and utility structures.
    "train_station": 8.0,
    "transportation": 15.0,
    "parking": 15.0,
    "bridge": 15.0,
    "ventilation_shaft": 10.0,
    "garage": 3.5,
    "garages": 3.5,
    "carport": 3.5,
    "toilets": 3.5,
    "kiosk": 3.5,
    "service": 6.0,
    # Industrial, agricultural, and lightweight structures.
    "industrial": 12.0,
    "warehouse": 10.0,
    "hangar": 12.0,
    "shed": 3.0,
    "roof": 3.0,
    "greenhouse": 4.0,
    "farm_auxiliary": 6.0,
    "barn": 8.0,
    "cowshed": 6.0,
    "stable": 6.0,
    "sty": 4.0,
    "silo": 20.0,
    # These values are necessarily generic; a more specific construction=*
    # value is used below when one is available.
    "construction": 18.0,
    "ruins": 12.0,
}
DEFAULT_AMENITY_HEIGHTS = {
    "hospital": 24.0,
    "clinic": 12.0,
    "school": 15.0,
    "kindergarten": 9.0,
    "university": 18.0,
    "college": 18.0,
    "library": 18.0,
    "theatre": 21.0,
    "fire_station": 12.0,
    "place_of_worship": 18.0,
    "bus_station": 12.0,
}


def _tags(element: ET.Element) -> dict[str, str]:
    return {tag.attrib["k"]: tag.attrib.get("v", "") for tag in element.findall("tag")}


def _parse_number(value: str | None) -> float | None:
    if not value:
        return None
    match = re.search(r"[-+]?\d+(?:\.\d+)?", value.replace(",", "."))
    return float(match.group()) if match else None


def _parse_length_m(value: str | None) -> float | None:
    number = _parse_number(value)
    if number is None:
        return None
    text = str(value).strip().lower()
    if "ft" in text or "feet" in text or "foot" in text or "'" in text:
        return number * 0.3048
    if "cm" in text:
        return number / 100.0
    if "mm" in text:
        return number / 1000.0
    return number


def _height_from_tags(tags: dict[str, str], default_height: float) -> tuple[float, str]:
    """Return the resolved building height and the OSM derivation method."""
    height = _parse_length_m(tags.get("height"))
    if height is not None and height > 0.0:
        return height, OSM_EXPLICIT_HEIGHT_METHOD
    levels = _parse_number(tags.get("building:levels"))
    if levels is not None and levels > 0.0:
        roof_levels = max(_parse_number(tags.get("roof:levels")) or 0.0, 0.0)
        return (
            levels * DEFAULT_FLOOR_HEIGHT_M + roof_levels * DEFAULT_ROOF_LEVEL_HEIGHT_M,
            "level",
        )
    building_type = tags.get("building", "yes")
    if building_type == "construction":
        completed_type = tags.get("construction", "")
        if completed_type not in {"", "yes", "no", "construction"}:
            building_type = completed_type
    if building_type in {"yes", "public", "civic"}:
        amenity_height = DEFAULT_AMENITY_HEIGHTS.get(tags.get("amenity", ""))
        if amenity_height is not None:
            return amenity_height, "default"
    return DEFAULT_BUILDING_HEIGHTS.get(building_type, float(default_height)), "default"


def _min_height_from_tags(tags: dict[str, str]) -> float:
    min_height = _parse_length_m(tags.get("min_height"))
    if min_height is not None and min_height > 0.0:
        return min_height
    min_level = _parse_number(tags.get("building:min_level"))
    if min_level is not None and min_level > 0.0:
        levels = _parse_number(tags.get("building:levels"))
        explicit_height = _parse_length_m(tags.get("height"))
        if (
            levels is not None
            and levels > 0.0
            and explicit_height is not None
            and explicit_height > 0.0
        ):
            return explicit_height / levels * min_level
        return min_level * DEFAULT_FLOOR_HEIGHT_M
    return 0.0


def _is_underground(tags: dict[str, str]) -> bool:
    location = tags.get("location", "").strip().lower()
    underground = tags.get("underground", "").strip().lower()
    tunnel = tags.get("tunnel", "").strip().lower()
    layer = _parse_number(tags.get("layer"))
    level = _parse_number(tags.get("level"))
    return (
        location in {"underground", "below_ground"}
        or underground in {"yes", "true", "1"}
        or tunnel in {"yes", "building_passage"}
        or (layer is not None and layer < 0.0)
        or (level is not None and level < 0.0)
    )


def _water_type(tags: dict[str, str]) -> str | None:
    """Return a normalized type for polygonal OSM water features."""
    natural = tags.get("natural", "").strip().lower()
    waterway = tags.get("waterway", "").strip().lower()
    landuse = tags.get("landuse", "").strip().lower()
    if natural == "water":
        return tags.get("water", "water").strip().lower() or "water"
    if natural == "bay":
        return "bay"
    if waterway == "riverbank":
        return "river"
    if landuse in {"reservoir", "basin"}:
        return landuse
    return None


def _road_width(tags: dict[str, str]) -> float:
    explicit = _parse_length_m(tags.get("width"))
    if explicit is not None and explicit > 0.0:
        return explicit
    lanes = _parse_number(tags.get("lanes"))
    if lanes is not None and lanes > 0.0:
        return lanes * DEFAULT_LANE_WIDTH_M
    return DEFAULT_ROAD_WIDTHS.get(tags.get("highway", ""), 6.0)


def _polyline_length(points: Sequence[Sequence[float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _deduplicate_consecutive(points: Iterable[Sequence[float]]) -> list[list[float]]:
    result: list[list[float]] = []
    for point in points:
        current = [float(point[0]), float(point[1])]
        if not result or current != result[-1]:
            result.append(current)
    return result


def _assemble_rings(member_ways: Sequence[dict], relation_id: int, role: str) -> list[list[int]]:
    """Join unordered OSM member ways into closed node-reference rings."""
    remaining: list[list[int]] = []
    for way in member_ways:
        refs = [
            ref
            for index, ref in enumerate(way["refs"])
            if index == 0 or ref != way["refs"][index - 1]
        ]
        if len(refs) >= 2:
            remaining.append(refs)
    rings: list[list[int]] = []
    while remaining:
        ring = remaining.pop(0)
        while ring[0] != ring[-1]:
            for index, candidate in enumerate(remaining):
                if ring[-1] == candidate[0]:
                    ring.extend(candidate[1:])
                elif ring[-1] == candidate[-1]:
                    ring.extend(reversed(candidate[:-1]))
                else:
                    continue
                remaining.pop(index)
                break
            else:
                raise ValueError(
                    f"Building relation {relation_id} has an unclosed {role} ring "
                    f"ending at node {ring[-1]}"
                )
        ring = [ref for index, ref in enumerate(ring) if index == 0 or ref != ring[index - 1]]
        if len(set(ring[:-1])) < 3:
            raise ValueError(f"Building relation {relation_id} has a degenerate {role} ring")
        rings.append(ring)
    return rings


def _assemble_paths(member_ways: Sequence[dict]) -> list[list[int]]:
    """Join available member ways into maximal open or closed paths."""
    remaining = [
        [
            ref
            for index, ref in enumerate(way["refs"])
            if index == 0 or ref != way["refs"][index - 1]
        ]
        for way in member_ways
        if len(way.get("refs", [])) >= 2
    ]
    paths: list[list[int]] = []
    while remaining:
        path = remaining.pop(0)
        changed = True
        while changed:
            changed = False
            for index, candidate in enumerate(remaining):
                if path[-1] == candidate[0]:
                    path.extend(candidate[1:])
                elif path[-1] == candidate[-1]:
                    path.extend(reversed(candidate[:-1]))
                elif path[0] == candidate[-1]:
                    path = candidate[:-1] + path
                elif path[0] == candidate[0]:
                    path = list(reversed(candidate[1:])) + path
                else:
                    continue
                remaining.pop(index)
                changed = True
                break
        paths.append(path)
    return paths


def _close_open_paths(
    paths: Sequence[Sequence[int]],
    projected: dict[int, tuple[float, float]],
) -> list[int]:
    """Connect clipped relation fragments at their nearest endpoints and close the ring."""
    available = [list(path) for path in paths if len(path) >= 2]
    if not available:
        return []
    ring = max(available, key=len)
    available.remove(ring)
    while available:
        end = projected[ring[-1]]
        best_index = 0
        reverse = False
        best_distance = math.inf
        for index, candidate in enumerate(available):
            for should_reverse, endpoint in ((False, candidate[0]), (True, candidate[-1])):
                point = projected[endpoint]
                distance = math.hypot(point[0] - end[0], point[1] - end[1])
                if distance < best_distance:
                    best_index, reverse, best_distance = index, should_reverse, distance
        candidate = available.pop(best_index)
        if reverse:
            candidate.reverse()
        ring.extend(candidate[1:] if ring[-1] == candidate[0] else candidate)
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring


def _ring_signed_area(ring: Sequence[Sequence[float]]) -> float:
    values = list(ring)
    if len(values) > 1 and values[0] == values[-1]:
        values.pop()
    return 0.5 * sum(
        first[0] * second[1] - second[0] * first[1]
        for first, second in zip(values, values[1:] + values[:1])
    )


def _point_in_ring(point: Sequence[float], ring: Sequence[Sequence[float]]) -> bool:
    """Return whether a point is inside a ring using an even/odd ray crossing test."""
    x, y = float(point[0]), float(point[1])
    values = list(ring)
    if len(values) > 1 and values[0] == values[-1]:
        values.pop()
    inside = False
    for first, second in zip(values, values[1:] + values[:1]):
        x1, y1 = float(first[0]), float(first[1])
        x2, y2 = float(second[0]), float(second[1])
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing_x:
                inside = not inside
    return inside


def _ring_area_centroid(ring: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Return absolute area and centroid for a closed or open polygon ring."""
    values = [[float(point[0]), float(point[1])] for point in ring]
    if len(values) > 1 and values[0] == values[-1]:
        values.pop()
    if len(values) < 3:
        if not values:
            return 0.0, 0.0, 0.0
        return 0.0, sum(p[0] for p in values) / len(values), sum(p[1] for p in values) / len(values)
    cross_sum = 0.0
    centroid_x = 0.0
    centroid_y = 0.0
    for first, second in zip(values, values[1:] + values[:1]):
        cross = first[0] * second[1] - second[0] * first[1]
        cross_sum += cross
        centroid_x += (first[0] + second[0]) * cross
        centroid_y += (first[1] + second[1]) * cross
    if abs(cross_sum) <= 1e-12:
        return 0.0, sum(p[0] for p in values) / len(values), sum(p[1] for p in values) / len(values)
    signed_area = cross_sum / 2.0
    return abs(signed_area), centroid_x / (3.0 * cross_sum), centroid_y / (3.0 * cross_sum)


def _multipolygon_centroid(
    outer_rings: Sequence[Sequence[Sequence[float]]],
    inner_rings: Sequence[Sequence[Sequence[float]]],
) -> tuple[float, float] | None:
    """Return an area-weighted centroid, subtracting inner-ring holes."""
    weighted_x = 0.0
    weighted_y = 0.0
    total_area = 0.0
    for sign, rings in ((1.0, outer_rings), (-1.0, inner_rings)):
        for ring in rings:
            area, centroid_x, centroid_y = _ring_area_centroid(ring)
            weighted_x += sign * area * centroid_x
            weighted_y += sign * area * centroid_y
            total_area += sign * area
    if total_area <= 1e-9:
        return None
    return weighted_x / total_area, weighted_y / total_area


def _clip_polygon_to_rect(
    polygon: Sequence[Sequence[float]],
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> list[list[float]]:
    points = [[float(point[0]), float(point[1])] for point in polygon]
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()

    def clip(
        values: list[list[float]], axis: int, bound: float, keep_greater: bool
    ) -> list[list[float]]:
        if not values:
            return []
        output: list[list[float]] = []
        previous = values[-1]
        previous_inside = previous[axis] >= bound if keep_greater else previous[axis] <= bound
        for current in values:
            current_inside = current[axis] >= bound if keep_greater else current[axis] <= bound
            if current_inside != previous_inside:
                denominator = current[axis] - previous[axis]
                ratio = 0.0 if denominator == 0.0 else (bound - previous[axis]) / denominator
                crossing = [
                    previous[0] + ratio * (current[0] - previous[0]),
                    previous[1] + ratio * (current[1] - previous[1]),
                ]
                crossing[axis] = bound
                output.append(crossing)
            if current_inside:
                output.append(current)
            previous, previous_inside = current, current_inside
        return output

    for axis, bound, keep_greater in (
        (0, min_x, True),
        (0, max_x, False),
        (1, min_y, True),
        (1, max_y, False),
    ):
        points = clip(points, axis, bound, keep_greater)
    points = _deduplicate_consecutive(points)
    if len(points) >= 3 and points[0] != points[-1]:
        points.append(points[0])
    return points


def _split_ring_at_vertex_touches(
    ring: Sequence[Sequence[float]],
    tolerance: float = 1e-7,
) -> list[list[list[float]]]:
    """Split a clipped ring when its closing edge passes through an existing vertex."""
    values = _deduplicate_consecutive(ring)
    if len(values) > 1 and values[0] == values[-1]:
        values.pop()
    if len(values) < 3:
        return []

    expanded: list[list[float]] = []
    for first, second in zip(values, values[1:] + values[:1]):
        expanded.append(first)
        dx, dy = second[0] - first[0], second[1] - first[1]
        length_squared = dx * dx + dy * dy
        if length_squared <= tolerance * tolerance:
            continue
        crossings: list[tuple[float, list[float]]] = []
        for point in values:
            if point == first or point == second:
                continue
            cross = abs((point[0] - first[0]) * dy - (point[1] - first[1]) * dx)
            if cross > tolerance * math.sqrt(length_squared):
                continue
            ratio = ((point[0] - first[0]) * dx + (point[1] - first[1]) * dy) / length_squared
            if tolerance < ratio < 1.0 - tolerance:
                crossings.append((ratio, point))
        expanded.extend(point for _, point in sorted(crossings))
    expanded.append(expanded[0])

    def split(walk: list[list[float]]) -> list[list[list[float]]]:
        seen: dict[tuple[float, float], int] = {}
        for index, point in enumerate(walk[:-1]):
            key = (round(point[0], 7), round(point[1], 7))
            if key not in seen:
                seen[key] = index
                continue
            start = seen[key]
            loop = walk[start : index + 1]
            remainder = walk[: start + 1] + walk[index + 1 :]
            results: list[list[list[float]]] = []
            for candidate in (loop, remainder):
                candidate = _deduplicate_consecutive(candidate)
                if candidate and candidate[0] != candidate[-1]:
                    candidate.append(candidate[0])
                if len(candidate) >= 4 and abs(_ring_signed_area(candidate)) > tolerance:
                    results.extend(split(candidate))
            return results
        return [walk] if abs(_ring_signed_area(walk)) > tolerance else []

    return split(expanded)


def parse_osm(
    path: Path,
) -> tuple[dict[int, tuple[float, float, dict[str, str]]], list[dict], list[dict], dict]:
    nodes: dict[int, tuple[float, float, dict[str, str]]] = {}
    ways: list[dict] = []
    relations: list[dict] = []
    bounds: dict = {}
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "bounds":
            bounds = {key: float(value) for key, value in element.attrib.items()}
        elif element.tag == "node":
            nodes[int(element.attrib["id"])] = (
                float(element.attrib["lat"]),
                float(element.attrib["lon"]),
                _tags(element),
            )
        elif element.tag == "way":
            ways.append(
                {
                    "id": int(element.attrib["id"]),
                    "refs": [int(node.attrib["ref"]) for node in element.findall("nd")],
                    "tags": _tags(element),
                }
            )
        elif element.tag == "relation":
            relations.append(
                {
                    "id": int(element.attrib["id"]),
                    "members": [
                        {
                            "type": member.attrib.get("type", ""),
                            "ref": int(member.attrib["ref"]),
                            "role": member.attrib.get("role", ""),
                        }
                        for member in element.findall("member")
                    ],
                    "tags": _tags(element),
                }
            )
        if element.tag in {"bounds", "node", "way", "relation"}:
            element.clear()
    if not nodes:
        raise ValueError(f"No OSM nodes found in {path}")
    return nodes, ways, relations, bounds


def convert_osm(
    input_path: Path,
    default_height: float = 18.0,
    include_nonmotorized: bool = False,
    low_altitude: float = 20.0,
    high_altitude: float = 50.0,
    include_reference_roads: bool = True,
    min_water_area_m2: float = DEFAULT_MIN_WATER_AREA_M2,
) -> dict:
    """Extract exact OSM bounds/buildings and, optionally, raw reference roads."""
    raw_nodes, ways, relations, bounds = parse_osm(input_path)
    if not bounds:
        latitudes = [item[0] for item in raw_nodes.values()]
        longitudes = [item[1] for item in raw_nodes.values()]
        bounds = {
            "minlat": min(latitudes),
            "minlon": min(longitudes),
            "maxlat": max(latitudes),
            "maxlon": max(longitudes),
        }
    lat0 = 0.5 * (bounds["minlat"] + bounds["maxlat"])
    lon0 = 0.5 * (bounds["minlon"] + bounds["maxlon"])
    cos_lat0 = math.cos(math.radians(lat0))

    def project(lat: float, lon: float) -> tuple[float, float]:
        return (
            WGS84_RADIUS_M * math.radians(lon - lon0) * cos_lat0,
            WGS84_RADIUS_M * math.radians(lat - lat0),
        )

    projected = {node_id: project(lat, lon) for node_id, (lat, lon, _) in raw_nodes.items()}

    def in_bounds(ref: int) -> bool:
        if ref not in raw_nodes:
            return False
        lat, lon, _ = raw_nodes[ref]
        return (
            bounds["minlat"] <= lat <= bounds["maxlat"]
            and bounds["minlon"] <= lon <= bounds["maxlon"]
        )

    min_x, min_y = project(bounds["minlat"], bounds["minlon"])
    max_x, max_y = project(bounds["maxlat"], bounds["maxlon"])

    way_by_id = {way["id"]: way for way in ways}
    building_relations = [
        relation
        for relation in relations
        if relation["tags"].get("building") not in {None, "no"}
        and relation["tags"].get("type") in {"multipolygon", "building"}
    ]
    relation_member_way_ids = {
        member["ref"]
        for relation in building_relations
        for member in relation["members"]
        if member["type"] == "way"
    }
    building_features: list[dict] = []
    conversion_warnings: list[dict] = []
    excluded_underground_buildings = 0
    excluded_small_water_areas = 0

    water_relations = [
        relation
        for relation in relations
        if relation["tags"].get("type") == "multipolygon"
        and _water_type(relation["tags"]) is not None
    ]
    water_relation_member_way_ids = {
        member["ref"]
        for relation in water_relations
        for member in relation["members"]
        if member["type"] == "way"
    }

    def make_building_feature(
        feature_id: str,
        polygon: Sequence[Sequence[float]],
        tags: dict[str, str],
        *,
        holes: Sequence[Sequence[Sequence[float]]] = (),
        source_kind: str,
        source_id: int,
        is_part: bool = False,
        geometry_complete: bool = True,
    ) -> dict:
        height, height_method = _height_from_tags(tags, default_height)
        min_height = _min_height_from_tags(tags)
        building_type = tags.get("building", tags.get("building:part", "yes"))
        if building_type == "yes":
            building_type = UNKNOWN_BUILDING_TYPE
        if min_height >= height and min_height > 0.0:
            conversion_warnings.append(
                {
                    "code": "invalid_building_vertical_range",
                    "source_osm_type": source_kind,
                    "source_osm_id": source_id,
                    "height": height,
                    "min_height": min_height,
                }
            )
        return {
            "id": feature_id,
            "polygon": [list(point) for point in polygon],
            "holes": [[list(point) for point in hole] for hole in holes],
            "height": height,
            "method": height_method,
            "min_height": min_height,
            "building_type": building_type,
            "is_building_part": is_part,
            "source_osm_type": source_kind,
            "source_osm_id": source_id,
            "geometry_complete": geometry_complete,
        }

    def make_water_feature(
        feature_id: str,
        polygon: Sequence[Sequence[float]],
        tags: dict[str, str],
        *,
        holes: Sequence[Sequence[Sequence[float]]] = (),
        source_kind: str,
        source_id: int,
        geometry_complete: bool = True,
    ) -> dict:
        return {
            "id": feature_id,
            "polygon": [list(point) for point in polygon],
            "holes": [[list(point) for point in hole] for hole in holes],
            "height": 0.0,
            "min_height": 0.0,
            "building_type": "water",
            "feature_type": "water",
            "water_type": _water_type(tags) or "water",
            "is_building_part": False,
            "source_osm_type": source_kind,
            "source_osm_id": source_id,
            "geometry_complete": geometry_complete,
        }

    for way in ways:
        water_type = _water_type(way["tags"])
        refs = way["refs"]
        if (
            water_type is None
            or way["id"] in water_relation_member_way_ids
            or len(refs) < 4
            or refs[0] != refs[-1]
            or any(ref not in projected for ref in refs)
        ):
            continue
        polygon = _clip_polygon_to_rect(
            _deduplicate_consecutive(projected[ref] for ref in refs),
            min_x,
            min_y,
            max_x,
            max_y,
        )
        if len(polygon) >= 4:
            area = _ring_area_centroid(polygon)[0]
            if area < min_water_area_m2:
                excluded_small_water_areas += 1
                continue
            building_features.append(
                make_water_feature(
                    f"WA{way['id']}",
                    polygon,
                    way["tags"],
                    source_kind="way",
                    source_id=way["id"],
                    geometry_complete=all(in_bounds(ref) for ref in refs),
                )
            )

    for relation in water_relations:
        relation_id = relation["id"]
        members_by_role: dict[str, list[dict]] = {}
        missing_members = False
        for member in relation["members"]:
            if member["type"] != "way":
                continue
            way = way_by_id.get(member["ref"])
            if way is None:
                missing_members = True
                continue
            members_by_role.setdefault(member["role"], []).append(way)
        outer_ways = members_by_role.get("outer", []) + members_by_role.get("", [])
        inner_ways = members_by_role.get("inner", [])
        outer_paths = _assemble_paths(outer_ways)
        inner_paths = _assemble_paths(inner_ways)
        closed_outer_paths = [path for path in outer_paths if path[0] == path[-1]]
        open_outer_paths = [path for path in outer_paths if path[0] != path[-1]]
        if open_outer_paths:
            reconstructed = _close_open_paths(open_outer_paths, projected)
            if reconstructed:
                closed_outer_paths.append(reconstructed)
        closed_inner_paths = [path for path in inner_paths if path[0] == path[-1]]
        geometry_complete = (
            not missing_members
            and not open_outer_paths
            and not any(path[0] != path[-1] for path in inner_paths)
            and all(in_bounds(ref) for way in outer_ways + inner_ways for ref in way["refs"])
        )
        clipped_outer_rings = [
            _clip_polygon_to_rect(
                _deduplicate_consecutive(projected[ref] for ref in path if ref in projected),
                min_x,
                min_y,
                max_x,
                max_y,
            )
            for path in closed_outer_paths
        ]
        outer_rings = [
            split_ring
            for ring in clipped_outer_rings
            if len(ring) >= 4
            for split_ring in _split_ring_at_vertex_touches(ring)
        ]
        inner_rings = [
            _clip_polygon_to_rect(
                _deduplicate_consecutive(projected[ref] for ref in path if ref in projected),
                min_x,
                min_y,
                max_x,
                max_y,
            )
            for path in closed_inner_paths
        ]
        inner_rings = [ring for ring in inner_rings if len(ring) >= 4]
        holes_by_outer: list[list[list[list[float]]]] = [[] for _ in outer_rings]
        for inner in inner_rings:
            containing = [
                index for index, outer in enumerate(outer_rings) if _point_in_ring(inner[0], outer)
            ]
            if containing:
                outer_index = min(
                    containing, key=lambda index: abs(_ring_signed_area(outer_rings[index]))
                )
                holes_by_outer[outer_index].append(inner)
        for index, polygon in enumerate(outer_rings):
            area = _ring_area_centroid(polygon)[0] - sum(
                _ring_area_centroid(hole)[0] for hole in holes_by_outer[index]
            )
            if area < min_water_area_m2:
                excluded_small_water_areas += 1
                continue
            building_features.append(
                make_water_feature(
                    f"WAR{relation_id}_{index}",
                    polygon,
                    relation["tags"],
                    holes=holes_by_outer[index],
                    source_kind="relation",
                    source_id=relation_id,
                    geometry_complete=geometry_complete,
                )
            )

    for way in ways:
        tags = way["tags"]
        is_building = tags.get("building") not in {None, "no"}
        is_part = tags.get("building:part") not in {None, "no"}
        if (not is_building and not is_part) or way["id"] in relation_member_way_ids:
            continue
        if _is_underground(tags):
            excluded_underground_buildings += 1
            continue
        if not way["refs"] or any(ref not in projected for ref in way["refs"]):
            continue
        polygon = _clip_polygon_to_rect(
            _deduplicate_consecutive(projected[ref] for ref in way["refs"]),
            min_x,
            min_y,
            max_x,
            max_y,
        )
        if len(polygon) < 3:
            continue
        if polygon[0] != polygon[-1]:
            polygon.append(polygon[0])
        building_features.append(
            make_building_feature(
                f"BP{way['id']}" if is_part else f"B{way['id']}",
                polygon,
                tags,
                source_kind="way",
                source_id=way["id"],
                is_part=is_part,
                geometry_complete=all(in_bounds(ref) for ref in way["refs"]),
            )
        )

    for relation in building_relations:
        relation_id = relation["id"]
        relation_tags = relation["tags"]
        relation_type = relation_tags.get("type")
        if _is_underground(relation_tags):
            excluded_underground_buildings += 1
            continue
        members_by_role: dict[str, list[dict]] = {}
        relation_geometry_complete = True
        for member in relation["members"]:
            if member["type"] != "way":
                continue
            way = way_by_id.get(member["ref"])
            if way is None:
                relation_geometry_complete = False
                conversion_warnings.append(
                    {
                        "code": "missing_relation_member_way",
                        "relation_id": relation_id,
                        "way_id": member["ref"],
                        "role": member["role"],
                    }
                )
                continue
            members_by_role.setdefault(member["role"], []).append(way)

        if relation_type == "building":
            part_ways = members_by_role.get("part", [])
            geometry_ways = part_ways or members_by_role.get("outline", [])
            for index, way in enumerate(geometry_ways):
                refs = way["refs"]
                if any(ref not in projected for ref in refs):
                    conversion_warnings.append(
                        {
                            "code": "missing_relation_member_node",
                            "relation_id": relation_id,
                            "way_id": way["id"],
                        }
                    )
                    continue
                polygon = _clip_polygon_to_rect(
                    _deduplicate_consecutive(projected[ref] for ref in refs),
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                )
                if len(polygon) < 4:
                    continue
                combined_tags = {**relation_tags, **way["tags"]}
                if _is_underground(combined_tags):
                    excluded_underground_buildings += 1
                    continue
                building_features.append(
                    make_building_feature(
                        f"BR{relation_id}_P{index}" if part_ways else f"BR{relation_id}",
                        polygon,
                        combined_tags,
                        source_kind="relation",
                        source_id=relation_id,
                        is_part=bool(part_ways),
                        geometry_complete=(
                            relation_geometry_complete and all(in_bounds(ref) for ref in refs)
                        ),
                    )
                )
            continue

        outer_ways = members_by_role.get("outer", []) + members_by_role.get("", [])
        inner_ways = members_by_role.get("inner", [])
        try:
            outer_ref_rings = _assemble_rings(outer_ways, relation_id, "outer")
        except ValueError as exc:
            relation_geometry_complete = False
            conversion_warnings.append(
                {
                    "code": "invalid_relation_outer_geometry",
                    "relation_id": relation_id,
                    "message": str(exc),
                }
            )
            continue
        if not outer_ref_rings:
            conversion_warnings.append(
                {
                    "code": "missing_relation_outer_geometry",
                    "relation_id": relation_id,
                }
            )
            continue
        try:
            inner_ref_rings = _assemble_rings(inner_ways, relation_id, "inner")
        except ValueError as exc:
            relation_geometry_complete = False
            conversion_warnings.append(
                {
                    "code": "invalid_relation_inner_geometry",
                    "relation_id": relation_id,
                    "message": str(exc),
                }
            )
            inner_ref_rings = []
        outer_rings = [
            _deduplicate_consecutive(projected[ref] for ref in ring) for ring in outer_ref_rings
        ]
        inner_rings = [
            _deduplicate_consecutive(projected[ref] for ref in ring) for ring in inner_ref_rings
        ]
        holes_by_outer: list[list[list[list[float]]]] = [[] for _ in outer_rings]
        for inner in inner_rings:
            containing = [
                index for index, outer in enumerate(outer_rings) if _point_in_ring(inner[0], outer)
            ]
            if not containing:
                raise ValueError(
                    f"Building relation {relation_id} has an inner ring outside every outer ring"
                )
            outer_index = min(
                containing, key=lambda index: abs(_ring_signed_area(outer_rings[index]))
            )
            clipped_hole = _clip_polygon_to_rect(inner, min_x, min_y, max_x, max_y)
            if len(clipped_hole) >= 4:
                holes_by_outer[outer_index].append(clipped_hole)
        for index, outer in enumerate(outer_rings):
            polygon = _clip_polygon_to_rect(outer, min_x, min_y, max_x, max_y)
            if len(polygon) < 4:
                continue
            outer_refs = set(outer_ref_rings[index])
            outer_tags = {
                key: value
                for way in outer_ways
                if outer_refs.intersection(way["refs"])
                for key, value in way["tags"].items()
            }
            combined_tags = {**outer_tags, **relation_tags}
            if _is_underground(combined_tags):
                excluded_underground_buildings += 1
                continue
            building_features.append(
                make_building_feature(
                    f"BR{relation_id}_{index}",
                    polygon,
                    combined_tags,
                    holes=holes_by_outer[index],
                    source_kind="relation",
                    source_id=relation_id,
                    geometry_complete=(
                        relation_geometry_complete
                        and all(
                            in_bounds(ref) for way in outer_ways + inner_ways for ref in way["refs"]
                        )
                    ),
                )
            )

    excluded_invalid_vertical_buildings = sum(
        feature.get("feature_type") != "water"
        and float(feature.get("min_height", 0.0)) >= float(feature.get("height", 0.0))
        for feature in building_features
    )
    building_features = [
        feature
        for feature in building_features
        if feature.get("feature_type") == "water"
        or float(feature.get("min_height", 0.0)) < float(feature.get("height", 0.0))
    ]

    intersection_nodes: list[dict] = []
    road_segments: list[dict] = []
    if include_reference_roads:
        highway_ways: list[dict] = []
        for way in ways:
            road_class = way["tags"].get("highway")
            if not road_class or len(way["refs"]) < 2:
                continue
            if not include_nonmotorized and road_class in EXCLUDED_HIGHWAYS:
                continue
            runs: list[list[int]] = []
            current: list[int] = []
            for ref in way["refs"]:
                if in_bounds(ref):
                    current.append(ref)
                else:
                    if len(current) >= 2:
                        runs.append(current)
                    current = []
            if len(current) >= 2:
                runs.append(current)
            for run_index, refs in enumerate(runs):
                highway_ways.append({**way, "refs": refs, "run_index": run_index})

        ref_counts = Counter(ref for way in highway_ways for ref in way["refs"])
        topology_nodes: dict[int, dict] = {}

        def add_topology_node(ref: int) -> str:
            if ref not in topology_nodes:
                x, y = projected[ref]
                topology_nodes[ref] = {"id": f"N{ref}", "x": x, "y": y}
            return topology_nodes[ref]["id"]

        for way in highway_ways:
            refs = way["refs"]
            breakpoints = sorted(
                {0, len(refs) - 1}
                | {index for index, ref in enumerate(refs) if ref_counts[ref] > 1}
            )
            if refs[0] == refs[-1] and len(breakpoints) == 2 and len(refs) > 3:
                breakpoints.insert(1, len(refs) // 2)
            for part_index, (start_index, end_index) in enumerate(
                zip(breakpoints, breakpoints[1:])
            ):
                part_refs = refs[start_index : end_index + 1]
                geometry = _deduplicate_consecutive(projected[ref] for ref in part_refs)
                length = _polyline_length(geometry)
                if len(geometry) < 2 or length <= 0.0:
                    continue
                road_segments.append(
                    {
                        "id": f"W{way['id']}_{way['run_index']}_{part_index}",
                        "start_intersection_id": add_topology_node(part_refs[0]),
                        "end_intersection_id": add_topology_node(part_refs[-1]),
                        "start": {"x": geometry[0][0], "y": geometry[0][1]},
                        "end": {"x": geometry[-1][0], "y": geometry[-1][1]},
                        "length": length,
                        "length_m": length,
                        "geometry": geometry,
                        "highway": way["tags"].get("highway", ""),
                        "width": _road_width(way["tags"]),
                    }
                )
        intersection_nodes = list(topology_nodes.values())

    risk_centers: list[dict] = []
    represented_relation_member_ways: set[tuple[int, str]] = set()
    represented_relation_member_nodes: set[tuple[int, str]] = set()
    for relation in relations:
        relation_tags = relation["tags"]
        amenity = relation_tags.get("amenity")
        if amenity not in RISK_AMENITIES or _is_underground(relation_tags):
            continue
        relation_id = relation["id"]
        geometry_complete = True
        members_by_role: dict[str, list[dict]] = {}
        direct_node_refs: list[int] = []
        member_way_ids: list[int] = []
        for member in relation["members"]:
            if member["type"] == "node":
                direct_node_refs.append(member["ref"])
                if member["ref"] not in projected:
                    geometry_complete = False
                continue
            if member["type"] != "way":
                geometry_complete = False
                continue
            member_way_ids.append(member["ref"])
            way = way_by_id.get(member["ref"])
            if way is None:
                geometry_complete = False
                conversion_warnings.append(
                    {
                        "code": "missing_risk_relation_member_way",
                        "relation_id": relation_id,
                        "way_id": member["ref"],
                        "role": member["role"],
                    }
                )
                continue
            members_by_role.setdefault(member["role"], []).append(way)

        relation_type = relation_tags.get("type")
        if relation_type == "building" and members_by_role.get("outline"):
            outer_ways = members_by_role["outline"]
        else:
            outer_ways = members_by_role.get("outer", []) + members_by_role.get("", [])
        if not outer_ways:
            outer_ways = [
                way
                for role_ways in members_by_role.values()
                for way in role_ways
                if len(way["refs"]) >= 4 and way["refs"][0] == way["refs"][-1]
            ]
        inner_ways = members_by_role.get("inner", [])
        outer_rings: list[list[list[float]]] = []
        inner_rings: list[list[list[float]]] = []
        try:
            outer_ref_rings = _assemble_rings(outer_ways, relation_id, "risk outer")
            inner_ref_rings = _assemble_rings(inner_ways, relation_id, "risk inner")
            for ref_rings, destination in (
                (outer_ref_rings, outer_rings),
                (inner_ref_rings, inner_rings),
            ):
                for ref_ring in ref_rings:
                    if any(ref not in projected for ref in ref_ring):
                        geometry_complete = False
                        continue
                    if any(not in_bounds(ref) for ref in ref_ring):
                        geometry_complete = False
                    clipped = _clip_polygon_to_rect(
                        _deduplicate_consecutive(projected[ref] for ref in ref_ring),
                        min_x,
                        min_y,
                        max_x,
                        max_y,
                    )
                    if len(clipped) >= 4:
                        destination.append(clipped)
        except ValueError as exc:
            geometry_complete = False
            conversion_warnings.append(
                {
                    "code": "invalid_risk_relation_geometry",
                    "relation_id": relation_id,
                    "message": str(exc),
                }
            )
            outer_rings = []
            inner_rings = []

        center = _multipolygon_centroid(outer_rings, inner_rings)
        if center is None:
            available_refs = {
                ref
                for role_ways in members_by_role.values()
                for way in role_ways
                for ref in way["refs"]
                if ref in projected and in_bounds(ref)
            } | {ref for ref in direct_node_refs if ref in projected and in_bounds(ref)}
            if not available_refs:
                conversion_warnings.append(
                    {
                        "code": "missing_risk_relation_geometry",
                        "relation_id": relation_id,
                    }
                )
                continue
            geometry_complete = False
            points = [projected[ref] for ref in available_refs]
            center = (
                sum(point[0] for point in points) / len(points),
                sum(point[1] for point in points) / len(points),
            )
        risk_centers.append(
            {
                "x": center[0],
                "y": center[1],
                "amplitude": RISK_AMENITIES[amenity],
                "sigma": 180.0,
                "amenity": amenity,
                "source_osm_type": "relation",
                "source_osm_id": relation_id,
                "geometry_complete": geometry_complete,
            }
        )
        represented_relation_member_ways.update((way_id, amenity) for way_id in member_way_ids)
        represented_relation_member_nodes.update((node_id, amenity) for node_id in direct_node_refs)

    for node_id, (_, _, tags) in raw_nodes.items():
        amenity = tags.get("amenity")
        if (
            amenity not in RISK_AMENITIES
            or not in_bounds(node_id)
            or _is_underground(tags)
            or (node_id, amenity) in represented_relation_member_nodes
        ):
            continue
        x, y = projected[node_id]
        risk_centers.append(
            {
                "x": x,
                "y": y,
                "amplitude": RISK_AMENITIES[amenity],
                "sigma": 180.0,
                "amenity": amenity,
                "source_osm_type": "node",
                "source_osm_id": node_id,
                "geometry_complete": True,
            }
        )
    for way in ways:
        tags = way["tags"]
        amenity = tags.get("amenity")
        refs = [ref for ref in way["refs"] if ref in projected and in_bounds(ref)]
        if (
            amenity not in RISK_AMENITIES
            or not refs
            or _is_underground(tags)
            or (way["id"], amenity) in represented_relation_member_ways
        ):
            continue
        points = [projected[ref] for ref in refs]
        center = None
        if len(refs) >= 4 and refs[0] == refs[-1]:
            clipped = _clip_polygon_to_rect(points, min_x, min_y, max_x, max_y)
            if len(clipped) >= 4:
                center = _multipolygon_centroid([clipped], [])
        if center is None:
            center = (
                sum(point[0] for point in points) / len(points),
                sum(point[1] for point in points) / len(points),
            )
        risk_centers.append(
            {
                "x": center[0],
                "y": center[1],
                "amplitude": RISK_AMENITIES[amenity],
                "sigma": 180.0,
                "amenity": amenity,
                "source_osm_type": "way",
                "source_osm_id": way["id"],
                "geometry_complete": len(refs) == len(way["refs"]),
            }
        )

    return {
        "width": max_x - min_x,
        "height": max_y - min_y,
        "intersection_nodes": intersection_nodes,
        "road_segments": road_segments,
        "building_features": building_features,
        "air_layers": {
            "low": {"z": low_altitude},
            "high": {"z": high_altitude},
        },
        "risk_field": {"centers": risk_centers},
        "wind_field": {"base": {"wx": 0.0, "wy": 0.0}},
        "map_meta": {
            "origin_wgs84": {"lat": lat0, "lon": lon0},
            "bounds_wgs84": bounds,
            "bounds_local": {"min_x": min_x, "min_y": min_y, "max_x": max_x, "max_y": max_y},
            "osm_conversion_warnings": conversion_warnings,
            "excluded_underground_buildings": excluded_underground_buildings,
            "excluded_invalid_vertical_buildings": excluded_invalid_vertical_buildings,
            "excluded_small_water_areas": excluded_small_water_areas,
            "minimum_water_area_m2": float(min_water_area_m2),
        },
    }


def save_preview(city: dict, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PatchCollection
        from matplotlib.path import Path as MatplotlibPath
        from matplotlib.patches import PathPatch
    except ImportError as exc:
        raise RuntimeError("Preview plotting requires matplotlib") from exc
    figure, axis = plt.subplots(figsize=(10, 8), dpi=160)

    def compound_patch(feature: dict) -> PathPatch:
        vertices: list[list[float]] = []
        codes: list[int] = []
        for ring_index, raw_ring in enumerate([feature["polygon"], *feature.get("holes", [])]):
            ring = [list(point) for point in raw_ring]
            if ring and ring[0] == ring[-1]:
                ring.pop()
            should_be_ccw = ring_index == 0
            if (_ring_signed_area(ring) > 0.0) != should_be_ccw:
                ring.reverse()
            ring.append(ring[0])
            vertices.extend(ring)
            codes.extend(
                [
                    MatplotlibPath.MOVETO,
                    *([MatplotlibPath.LINETO] * (len(ring) - 2)),
                    MatplotlibPath.CLOSEPOLY,
                ]
            )
        return PathPatch(MatplotlibPath(vertices, codes))

    water_patches = [
        compound_patch(feature)
        for feature in city["building_features"]
        if feature.get("feature_type") == "water"
    ]
    building_patches = [
        compound_patch(feature)
        for feature in city["building_features"]
        if feature.get("feature_type") != "water"
    ]
    if water_patches:
        axis.add_collection(
            PatchCollection(
                water_patches,
                facecolor="#4ea8de",
                edgecolor="#277da1",
                linewidth=0.2,
                alpha=0.8,
            )
        )
    if building_patches:
        axis.add_collection(
            PatchCollection(
                building_patches,
                facecolor="#c8c5bd",
                edgecolor="#8b8982",
                linewidth=0.15,
            )
        )
    roads = city["road_segments"]
    if roads:
        axis.add_collection(
            LineCollection(
                [road["geometry"] for road in roads],
                colors="#d1493f",
                linewidths=[max(0.3, min(2.4, road["width"] / 7.0)) for road in roads],
                alpha=0.85,
            )
        )
    bounds = city["map_meta"]["bounds_local"]
    axis.set_xlim(bounds["min_x"], bounds["max_x"])
    axis.set_ylim(bounds["min_y"], bounds["max_y"])
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Local x (m)")
    axis.set_ylabel("Local y (m)")
    axis.set_title("Raw OSM reference map for Corridor Studio")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .osm XML file")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("data/interim/osm_reference_map.json")
    )
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--default-building-height", type=float, default=18.0)
    parser.add_argument(
        "--min-water-area-m2",
        type=float,
        default=DEFAULT_MIN_WATER_AREA_M2,
        help="Ignore polygonal water areas smaller than this many square metres.",
    )
    parser.add_argument("--include-nonmotorized", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"OSM input does not exist: {args.input}")
    if args.min_water_area_m2 < 0.0:
        parser.error("minimum water area must not be negative")
    city = convert_osm(
        args.input,
        default_height=args.default_building_height,
        min_water_area_m2=args.min_water_area_m2,
        include_nonmotorized=args.include_nonmotorized,
        include_reference_roads=True,
    )
    warnings = city.get("map_meta", {}).pop("osm_conversion_warnings", [])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(city, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    if args.preview:
        save_preview(city, args.preview)
    print(f"Saved: {args.output}")
    print(
        f"OSM reference roads: {len(city['road_segments'])}; nodes: {len(city['intersection_nodes'])}"
    )
    water_count = sum(
        feature.get("feature_type") == "water" for feature in city["building_features"]
    )
    print(f"Buildings: {len(city['building_features']) - water_count}")
    print(f"Water areas: {water_count}")
    if warnings:
        print(f"OSM conversion warnings: {len(warnings)} (not written to output JSON)")


if __name__ == "__main__":
    main()
