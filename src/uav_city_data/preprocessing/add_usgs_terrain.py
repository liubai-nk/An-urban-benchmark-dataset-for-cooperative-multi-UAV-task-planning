#!/usr/bin/env python3
"""Embed a USGS 3DEP one-metre bare-earth DEM in a city environment JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer


WGS84_RADIUS_M = 6_378_137.0
MODEL_PIXEL_SCALE_TAG = 33550
MODEL_TIEPOINT_TAG = 33922
GEO_KEY_DIRECTORY_TAG = 34735
GDAL_NODATA_TAG = 42113
PROJECTED_CRS_KEY = 3072


def _geokeys(values: tuple[int, ...]) -> dict[int, int]:
    if len(values) < 4:
        return {}
    keys: dict[int, int] = {}
    for index in range(int(values[3])):
        start = 4 + index * 4
        key, location, count, offset = map(int, values[start : start + 4])
        if location == 0 and count == 1:
            keys[key] = offset
    return keys


def read_dem_metadata(path: Path) -> dict:
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        tags = image.tag_v2
        scale = tuple(float(value) for value in tags.get(MODEL_PIXEL_SCALE_TAG, ()))
        tie = tuple(float(value) for value in tags.get(MODEL_TIEPOINT_TAG, ()))
        keys = _geokeys(tuple(int(value) for value in tags.get(GEO_KEY_DIRECTORY_TAG, ())))
        nodata_raw = tags.get(GDAL_NODATA_TAG, -999999)
        if isinstance(nodata_raw, (tuple, list)):
            nodata_raw = nodata_raw[0]
        if len(scale) < 2 or len(tie) < 6:
            raise ValueError(f"GeoTIFF is missing pixel-scale or tie-point tags: {path}")
        epsg = keys.get(PROJECTED_CRS_KEY)
        if epsg is None:
            raise ValueError(f"GeoTIFF is missing a projected EPSG code: {path}")
        return {
            "width": image.width,
            "height": image.height,
            "dx": scale[0],
            "dy": scale[1],
            "x0": tie[3] - tie[0] * scale[0],
            "y0": tie[4] + tie[1] * scale[1],
            "epsg": epsg,
            "nodata": float(nodata_raw),
        }


def local_grid(city: dict, requested_resolution: float) -> tuple[np.ndarray, np.ndarray]:
    bounds = city["map_meta"]["bounds_local"]
    width = float(bounds["max_x"]) - float(bounds["min_x"])
    height = float(bounds["max_y"]) - float(bounds["min_y"])
    nx = max(2, int(math.ceil(width / requested_resolution)) + 1)
    ny = max(2, int(math.ceil(height / requested_resolution)) + 1)
    return (
        np.linspace(float(bounds["min_x"]), float(bounds["max_x"]), nx),
        np.linspace(float(bounds["min_y"]), float(bounds["max_y"]), ny),
    )


def local_to_dem_coordinates(
    city: dict,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    dem_epsg: int,
) -> tuple[np.ndarray, np.ndarray]:
    origin = city["map_meta"]["origin_wgs84"]
    lat0 = float(origin["lat"])
    lon0 = float(origin["lon"])
    xx, yy = np.meshgrid(x_grid, y_grid)
    lat = lat0 + np.degrees(yy / WGS84_RADIUS_M)
    lon = lon0 + np.degrees(xx / (WGS84_RADIUS_M * math.cos(math.radians(lat0))))
    transformer = Transformer.from_crs(4326, dem_epsg, always_xy=True)
    return transformer.transform(lon, lat)


def bilinear_dem_sample(path: Path, meta: dict, east: np.ndarray, north: np.ndarray) -> np.ndarray:
    # RasterPixelIsArea: the tie point is the outer upper-left corner, while
    # samples represent pixel centres half a cell inward.
    columns = (east - meta["x0"]) / meta["dx"] - 0.5
    rows = (meta["y0"] - north) / meta["dy"] - 0.5
    c0 = np.floor(columns).astype(np.int64)
    r0 = np.floor(rows).astype(np.int64)
    if (
        c0.min() < 0
        or r0.min() < 0
        or c0.max() + 1 >= meta["width"]
        or r0.max() + 1 >= meta["height"]
    ):
        raise ValueError("The DEM raster bounds do not fully contain the environment AOI")

    left, right = int(c0.min()), int(c0.max()) + 2
    top, bottom = int(r0.min()), int(r0.max()) + 2
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        crop = np.asarray(image.crop((left, top, right, bottom)), dtype=np.float64)

    local_c = c0 - left
    local_r = r0 - top
    v00 = crop[local_r, local_c]
    v10 = crop[local_r, local_c + 1]
    v01 = crop[local_r + 1, local_c]
    v11 = crop[local_r + 1, local_c + 1]
    neighbors = np.stack((v00, v10, v01, v11))
    valid = np.isfinite(neighbors) & (neighbors != meta["nodata"])
    invalid_cells = ~np.all(valid, axis=0)
    if np.any(invalid_cells):
        count = int(invalid_cells.sum())
        total = int(invalid_cells.size)
        raise ValueError(
            f"DEM has {count}/{total} NoData samples inside the AOI "
            f"({100.0 * count / total:.2f}%); refusing to fabricate terrain"
        )

    dc = columns - c0
    dr = rows - r0
    return (
        v00 * (1.0 - dc) * (1.0 - dr)
        + v10 * dc * (1.0 - dr)
        + v01 * (1.0 - dc) * dr
        + v11 * dc * dr
    )


def add_terrain(city: dict, dem_path: Path, resolution: float, decimals: int) -> dict:
    meta = read_dem_metadata(dem_path)
    if meta["epsg"] != 26910:
        raise ValueError(f"Expected NAD83 / UTM zone 10N (EPSG:26910), got EPSG:{meta['epsg']}")
    # if not dem_path.name.startswith("USGS_1M_"):
    #     raise ValueError("Input is not named as a USGS standard one-metre DEM product")

    x_grid, y_grid = local_grid(city, resolution)
    east, north = local_to_dem_coordinates(city, x_grid, y_grid, meta["epsg"])
    elevation = bilinear_dem_sample(dem_path, meta, east, north)
    elevation = np.round(elevation, decimals)
    actual_dx = float(x_grid[1] - x_grid[0])
    actual_dy = float(y_grid[1] - y_grid[0])
    city["terrain_field"] = {
        "source": "USGS 3DEP standard 1-meter DEM",
        "source_file": dem_path.name,
        "source_product": "CA_SanFrancisco_B23",
        "surface_type": "bare_earth",
        "buildings_and_vegetation_removed": True,
        "hydro_flattened": True,
        "horizontal_crs": "EPSG:26910 (NAD83 / UTM zone 10N)",
        "vertical_reference": "NAVD88",
        "elevation_unit": "m",
        "source_resolution_m": 1.0,
        "grid": {
            "orientation": "rows increase from south to north; columns from west to east",
            "shape": [int(elevation.shape[0]), int(elevation.shape[1])],
            "x_min_m": float(x_grid[0]),
            "x_max_m": float(x_grid[-1]),
            "y_min_m": float(y_grid[0]),
            "y_max_m": float(y_grid[-1]),
            "spacing_x_m": actual_dx,
            "spacing_y_m": actual_dy,
        },
        "statistics": {
            "minimum_m": float(elevation.min()),
            "maximum_m": float(elevation.max()),
            "mean_m": float(elevation.mean()),
            "relief_m": float(elevation.max() - elevation.min()),
            "nodata_samples": 0,
        },
        "elevation_m": elevation.tolist(),
    }
    return city


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", type=Path)
    parser.add_argument("dem", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="Defaults to updating the input JSON")
    parser.add_argument("--resolution-m", type=float, default=1.0)
    parser.add_argument("--elevation-decimals", type=int, default=3)
    args = parser.parse_args()
    if args.resolution_m <= 0:
        parser.error("resolution must be positive")
    if not args.environment.is_file() or not args.dem.is_file():
        parser.error("environment JSON and DEM GeoTIFF must both exist")

    city = json.loads(args.environment.read_text(encoding="utf-8"))
    add_terrain(city, args.dem, args.resolution_m, args.elevation_decimals)
    output = args.output or args.environment
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(city, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(output)
    terrain = city["terrain_field"]
    stats = terrain["statistics"]
    print(f"Saved: {output}")
    print(
        f"Terrain grid: {terrain['grid']['shape']} at {terrain['grid']['spacing_x_m']:.3f} x "
        f"{terrain['grid']['spacing_y_m']:.3f} m"
    )
    print(
        f"Elevation: {stats['minimum_m']:.3f} to {stats['maximum_m']:.3f} m; "
        f"relief {stats['relief_m']:.3f} m; NoData {stats['nodata_samples']}"
    )


if __name__ == "__main__":
    main()
