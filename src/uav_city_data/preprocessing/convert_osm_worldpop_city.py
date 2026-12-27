"""Read and aggregate WorldPop cells for an OSM map extent."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tifffile


def _local_xy(lat: float, lon: float, origin: dict) -> tuple[float, float]:
    radius = 6_378_137.0
    return (
        radius
        * math.radians(lon - float(origin["lon"]))
        * math.cos(math.radians(float(origin["lat"]))),
        radius * math.radians(lat - float(origin["lat"])),
    )


def _decode_window(
    page, handle, row_start: int, row_end: int, column_start: int, column_end: int
) -> np.ndarray:
    """Decode only TIFF tiles intersecting the requested window."""
    if not page.is_tiled:
        return np.asarray(
            page.asarray()[row_start:row_end, column_start:column_end], dtype=np.float32
        )
    tile_height, tile_width = int(page.tilelength), int(page.tilewidth)
    tiles_across = math.ceil(page.imagewidth / tile_width)
    output = np.zeros((row_end - row_start, column_end - column_start), dtype=np.float32)
    for tile_row in range(row_start // tile_height, (row_end - 1) // tile_height + 1):
        for tile_column in range(column_start // tile_width, (column_end - 1) // tile_width + 1):
            index = tile_row * tiles_across + tile_column
            handle.seek(page.dataoffsets[index])
            decoded = page.decode(handle.read(page.databytecounts[index]), index)[0]
            if decoded is None:
                continue
            tile = np.asarray(decoded[0, :, :, 0], dtype=np.float32)
            source_row, source_column = tile_row * tile_height, tile_column * tile_width
            a, b = max(row_start, source_row), min(row_end, source_row + tile.shape[0])
            c, d = max(column_start, source_column), min(column_end, source_column + tile.shape[1])
            output[a - row_start : b - row_start, c - column_start : d - column_start] = tile[
                a - source_row : b - source_row, c - source_column : d - source_column
            ]
    return output


def fill_nodata_population_cells(
    values: np.ndarray,
    nodata_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Fill only cells derived entirely from source NoData values.

    Finite source values are valid regardless of sign, so zero and negative
    population values are neither replaced nor excluded from neighbor means.
    """
    filled = np.asarray(values, dtype=np.float32).copy()
    missing = np.asarray(nodata_mask, dtype=bool).copy()
    if missing.shape != filled.shape:
        raise ValueError("Population values and NoData mask shapes differ")
    if np.any(~missing & ~np.isfinite(filled)):
        raise ValueError("Valid population cells must be finite")
    original_missing_count = int(missing.sum())
    filled[missing] = np.nan
    if original_missing_count == 0:
        return filled, 0
    if not np.any(np.isfinite(filled)):
        raise ValueError("Population crop contains only NoData cells")

    rows, columns = filled.shape
    while np.any(missing):
        neighbor_sum = np.zeros_like(filled, dtype=np.float64)
        neighbor_count = np.zeros_like(filled, dtype=np.uint8)
        for row_offset in (-1, 0, 1):
            for column_offset in (-1, 0, 1):
                if row_offset == 0 and column_offset == 0:
                    continue
                source_rows = slice(max(0, -row_offset), min(rows, rows - row_offset))
                source_columns = slice(
                    max(0, -column_offset), min(columns, columns - column_offset)
                )
                target_rows = slice(max(0, row_offset), min(rows, rows + row_offset))
                target_columns = slice(max(0, column_offset), min(columns, columns + column_offset))
                neighbors = filled[source_rows, source_columns]
                valid = np.isfinite(neighbors)
                neighbor_sum[target_rows, target_columns] += np.where(valid, neighbors, 0.0)
                neighbor_count[target_rows, target_columns] += valid

        maximum_neighbors = int(neighbor_count[missing].max(initial=0))
        if maximum_neighbors == 0:
            break
        current = missing & (neighbor_count == maximum_neighbors)
        filled[current] = (neighbor_sum[current] / neighbor_count[current]).astype(np.float32)
        missing[current] = False

    if np.any(missing):
        raise ValueError(f"Could not interpolate {int(missing.sum())} population NoData cells")
    return filled, original_missing_count


def read_population_counts(
    path: Path,
    bounds: dict,
    map_origin: dict,
    out_res: float = 100.0,
) -> tuple[np.ndarray, dict]:
    """Crop population counts and sum source cells to the requested resolution."""
    with tifffile.TiffFile(path) as tif, Path(path).open("rb") as handle:
        page = tif.pages[0]
        scale = page.tags["ModelPixelScaleTag"].value
        tie = page.tags["ModelTiepointTag"].value
        longitude_origin, latitude_origin = float(tie[3]), float(tie[4])
        longitude_step, latitude_step = float(scale[0]), float(scale[1])
        nodata = float(page.tags["GDAL_NODATA"].value) if "GDAL_NODATA" in page.tags else None
        min_lon, min_lat, max_lon, max_lat = [
            float(bounds[key]) for key in ("minlon", "minlat", "maxlon", "maxlat")
        ]
        column_start = max(0, int(np.floor((min_lon - longitude_origin) / longitude_step)))
        column_end = min(
            page.imagewidth, int(np.ceil((max_lon - longitude_origin) / longitude_step))
        )
        row_start = max(0, int(np.floor((latitude_origin - max_lat) / latitude_step)))
        row_end = min(page.imagelength, int(np.ceil((latitude_origin - min_lat) / latitude_step)))
        if column_end <= column_start or row_end <= row_start:
            raise ValueError("Population raster does not overlap OSM bounds")
        center_latitude = (min_lat + max_lat) / 2.0
        source_width_m = longitude_step * 111_320.0 * math.cos(math.radians(center_latitude))
        source_height_m = latitude_step * 111_320.0
        factor = max(1, int(round(float(out_res) / math.sqrt(source_width_m * source_height_m))))
        column_end = min(
            page.imagewidth, column_start + math.ceil((column_end - column_start) / factor) * factor
        )
        row_end = min(
            page.imagelength, row_start + math.ceil((row_end - row_start) / factor) * factor
        )
        crop = _decode_window(page, handle, row_start, row_end, column_start, column_end)

    invalid = ~np.isfinite(crop)
    if nodata is not None:
        invalid |= crop == nodata
    source_nodata_cell_count = int(invalid.sum())
    # Zero is used only as the neutral element for summing; the validity mask
    # remains separate so a real zero never becomes indistinguishable from
    # source NoData.
    crop_values = np.where(invalid, 0.0, crop).astype(np.float32, copy=False)
    valid_source = ~invalid
    height, width = crop.shape
    padding_height, padding_width = (-height) % factor, (-width) % factor
    if padding_height or padding_width:
        padding = ((0, padding_height), (0, padding_width))
        crop_values = np.pad(crop_values, padding, constant_values=0.0)
        valid_source = np.pad(valid_source, padding, constant_values=False)
        height, width = crop_values.shape
    if factor > 1:
        block_shape = (height // factor, factor, width // factor, factor)
        counts = crop_values.reshape(block_shape).sum(axis=(1, 3), dtype=np.float32)
        valid_counts = valid_source.reshape(block_shape).sum(axis=(1, 3))
        aggregated_nodata = valid_counts == 0
    else:
        counts = crop_values
        aggregated_nodata = ~valid_source
    aggregated_nodata_cell_count = int(aggregated_nodata.sum())
    valid_zero_cell_count = int(np.count_nonzero(~aggregated_nodata & (counts == 0.0)))
    valid_negative_cell_count = int(np.count_nonzero(~aggregated_nodata & (counts < 0.0)))
    counts, filled_cell_count = fill_nodata_population_cells(counts, aggregated_nodata)

    grid_min_lon = longitude_origin + column_start * longitude_step
    grid_max_lon = longitude_origin + (column_start + width) * longitude_step
    grid_max_lat = latitude_origin - row_start * latitude_step
    grid_min_lat = latitude_origin - (row_start + height) * latitude_step
    min_x, min_y = _local_xy(grid_min_lat, grid_min_lon, map_origin)
    max_x, max_y = _local_xy(grid_max_lat, grid_max_lon, map_origin)
    metadata = {
        "pixel_size_m": [source_width_m * factor, source_height_m * factor],
        "shape": list(counts.shape),
        "bounds_local": {"min_x": min_x, "min_y": min_y, "max_x": max_x, "max_y": max_y},
        "source_nodata_value": nodata,
        "source_nodata_cell_count": source_nodata_cell_count,
        "aggregated_nodata_cell_count": aggregated_nodata_cell_count,
        "valid_zero_cell_count": valid_zero_cell_count,
        "valid_negative_cell_count": valid_negative_cell_count,
        "filled_cell_count": filled_cell_count,
        "fill_method": "nodata_only_prioritized_iterative_8_neighbor_mean",
    }
    return counts, metadata
