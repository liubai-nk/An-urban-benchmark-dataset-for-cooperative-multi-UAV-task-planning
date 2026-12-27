#!/usr/bin/env python3
"""Decode a regular-lat/lon GRIB1 10 m wind file and merge it into a city JSON.

This dependency-free reader intentionally supports the compact ECMWF/ERA5
GRIB1 subset used here: parameters 165 (10u) and 166 (10v), regular latitude /
longitude grids, and simple packing.  It fails loudly on unsupported layouts.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path


PARAMETERS = {165: ("u10", "10 metre U wind component"), 166: ("v10", "10 metre V wind component")}


def _uint(data: bytes) -> int:
    return int.from_bytes(data, "big")


def _signed_magnitude(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return -(value & (sign - 1)) if value & sign else value


def _ibm_float(data: bytes) -> float:
    sign = -1.0 if data[0] & 0x80 else 1.0
    exponent = (data[0] & 0x7F) - 64
    fraction = _uint(data[1:]) / float(1 << 24)
    return sign * fraction * 16.0**exponent


def _unpack_bits(data: bytes, width: int, count: int) -> list[int]:
    if width == 0:
        return [0] * count
    value = _uint(data)
    total = len(data) * 8
    return [(value >> (total - (i + 1) * width)) & ((1 << width) - 1) for i in range(count)]


_BYTE_POPCOUNTS = tuple(bin(value).count("1") for value in range(256))


def _bitmap_present(bitmap: bytes, index: int) -> bool:
    return bool(bitmap[index // 8] & (0x80 >> (index % 8)))


def _bitmap_rank(bitmap: bytes, index: int) -> int:
    """Return the number of present grid points before ``index``."""
    byte_index, bit_index = divmod(index, 8)
    rank = sum(_BYTE_POPCOUNTS[value] for value in bitmap[:byte_index])
    if bit_index:
        rank += _BYTE_POPCOUNTS[bitmap[byte_index] & (0xFF << (8 - bit_index))]
    return rank


def _packed_value(data: bytes, width: int, index: int) -> int:
    if width == 0:
        return 0
    bit_offset = index * width
    byte_offset, leading_bits = divmod(bit_offset, 8)
    byte_count = (leading_bits + width + 7) // 8
    chunk = _uint(data[byte_offset : byte_offset + byte_count])
    shift = byte_count * 8 - leading_bits - width
    return (chunk >> shift) & ((1 << width) - 1)


def _nearest_present_index(bitmap: bytes, ni: int, nj: int, x: int, y: int, wrap_x: bool) -> int:
    index = y * ni + x
    if _bitmap_present(bitmap, index):
        return index
    for radius in range(1, max(ni, nj)):
        candidates: list[tuple[int, int]] = []
        for candidate_x in range(x - radius, x + radius + 1):
            candidates.append((candidate_x, y - radius))
            candidates.append((candidate_x, y + radius))
        for candidate_y in range(y - radius + 1, y + radius):
            candidates.append((x - radius, candidate_y))
            candidates.append((x + radius, candidate_y))
        present: list[tuple[int, int, int]] = []
        for candidate_x, candidate_y in candidates:
            if not 0 <= candidate_y < nj:
                continue
            if wrap_x:
                candidate_x %= ni
            elif not 0 <= candidate_x < ni:
                continue
            candidate_index = candidate_y * ni + candidate_x
            if _bitmap_present(bitmap, candidate_index):
                dx = (
                    min(abs(candidate_x - x), ni - abs(candidate_x - x))
                    if wrap_x
                    else abs(candidate_x - x)
                )
                dy = abs(candidate_y - y)
                present.append((dx * dx + dy * dy, candidate_index, candidate_x))
        if present:
            return min(present)[1]
    raise ValueError("GRIB1 bitmap contains no valid grid points")


def _enclosing_indices(coordinates: list[float], target: float) -> tuple[int, int]:
    ordered = sorted((coordinate, index) for index, coordinate in enumerate(coordinates))
    lower = max((item for item in ordered if item[0] <= target), default=ordered[0])
    upper = min((item for item in ordered if item[0] >= target), default=ordered[-1])
    return lower[1], upper[1]


def _longitude_for_grid(longitude: float, grid_longitudes: list[float]) -> float:
    """Express a longitude in the convention used by the GRIB grid."""
    lower, upper = min(grid_longitudes), max(grid_longitudes)

    def distance_to_grid(candidate: float) -> float:
        if lower <= candidate <= upper:
            return 0.0
        return min(abs(candidate - lower), abs(candidate - upper))

    candidates = {
        longitude,
        longitude + 360.0,
        longitude - 360.0,
        longitude % 360.0,
        (longitude + 180.0) % 360.0 - 180.0,
    }
    return min(
        candidates, key=lambda candidate: (distance_to_grid(candidate), abs(candidate - longitude))
    )


def _sample_packed_grid(
    packed: bytes,
    width: int,
    bitmap: bytes | None,
    ni: int,
    nj: int,
    lats: list[float],
    lons: list[float],
    lat: float,
    lon: float,
    binary_scale: int,
    decimal_scale: int,
    reference: float,
) -> float:
    lon = _longitude_for_grid(lon, lons)
    x0, x1 = _enclosing_indices(lons, lon)
    y0, y1 = _enclosing_indices(lats, lat)
    wrap_x = max(lons) - min(lons) >= 359.0
    cache: dict[int, float] = {}

    def value_at(x: int, y: int) -> float:
        grid_index = y * ni + x
        if bitmap is not None:
            grid_index = _nearest_present_index(bitmap, ni, nj, x, y, wrap_x)
            packed_index = _bitmap_rank(bitmap, grid_index)
        else:
            packed_index = grid_index
        if grid_index not in cache:
            integer = _packed_value(packed, width, packed_index)
            cache[grid_index] = (reference + integer * 2.0**binary_scale) * 10.0 ** (-decimal_scale)
        return cache[grid_index]

    lon0, lon1 = lons[x0], lons[x1]
    lat0, lat1 = lats[y0], lats[y1]
    tx = 0.0 if lon1 == lon0 else (lon - lon0) / (lon1 - lon0)
    ty = 0.0 if lat1 == lat0 else (lat - lat0) / (lat1 - lat0)
    v00, v10 = value_at(x0, y0), value_at(x1, y0)
    v01, v11 = value_at(x0, y1), value_at(x1, y1)
    return (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11


def decode_grib1(
    path: Path, sample_lat: float | None = None, sample_lon: float | None = None
) -> list[dict]:
    if (sample_lat is None) != (sample_lon is None):
        raise ValueError("sample_lat and sample_lon must be provided together")
    raw = path.read_bytes()
    messages, offset = [], 0
    while offset < len(raw):
        start = raw.find(b"GRIB", offset)
        if start < 0:
            break
        length, edition = _uint(raw[start + 4 : start + 7]), raw[start + 7]
        if edition != 1 or raw[start + length - 4 : start + length] != b"7777":
            raise ValueError(f"Unsupported or corrupt GRIB message at byte {start}")
        msg = raw[start : start + length]
        pds_len = _uint(msg[8:11])
        pds = msg[8 : 8 + pds_len]
        if not pds[7] & 0x80:
            raise ValueError("A Grid Description Section is required")
        param = pds[8]
        if param not in PARAMETERS:
            raise ValueError(f"Unsupported GRIB1 parameter {param}; expected 165/166")
        century = pds[24] or 20
        year = (century - 1) * 100 + pds[12]
        reference_time = datetime(year, pds[13], pds[14], pds[15], pds[16], tzinfo=timezone.utc)
        time_unit, p1, p2, time_range = pds[17], pds[18], pds[19], pds[20]
        unit_seconds = {0: 60, 1: 3600, 2: 86400, 10: 10800, 11: 21600, 12: 43200, 13: 1, 254: 1}
        if time_unit not in unit_seconds:
            raise ValueError(f"Unsupported GRIB1 forecast time unit {time_unit}")
        if time_range == 1:
            lead = 0
        elif time_range == 10:
            lead = (p1 << 8) | p2
        elif time_range in {2, 3, 4, 5}:
            lead = p2
        elif time_range == 0:
            lead = p1
        else:
            raise ValueError(f"Unsupported GRIB1 time-range indicator {time_range}")
        valid = reference_time + timedelta(seconds=lead * unit_seconds[time_unit])
        decimal_scale = _signed_magnitude(_uint(pds[26:28]), 16)

        pos = 8 + pds_len
        gds_len = _uint(msg[pos : pos + 3])
        gds = msg[pos : pos + gds_len]
        pos += gds_len
        if gds[5] != 0:
            raise ValueError("Only regular latitude/longitude grids are supported")
        ni, nj = _uint(gds[6:8]), _uint(gds[8:10])
        lat1 = _signed_magnitude(_uint(gds[10:13]), 24) / 1000.0
        lon1 = _signed_magnitude(_uint(gds[13:16]), 24) / 1000.0
        lat2 = _signed_magnitude(_uint(gds[17:20]), 24) / 1000.0
        lon2 = _signed_magnitude(_uint(gds[20:23]), 24) / 1000.0
        di, dj, scan = _uint(gds[23:25]) / 1000.0, _uint(gds[25:27]) / 1000.0, gds[27]
        if scan & 0x20:
            raise ValueError(
                "GRIB1 grids with adjacent points in the j direction are not supported"
            )
        if scan & 0x10:
            raise ValueError("Alternating-row GRIB1 scanning is not supported")
        lons = [lon1 + (-1 if scan & 0x80 else 1) * i * di for i in range(ni)]
        lats = [lat1 + (1 if scan & 0x40 else -1) * j * dj for j in range(nj)]

        bitmap = None
        if pds[7] & 0x40:
            bms_len = _uint(msg[pos : pos + 3])
            bms = msg[pos : pos + bms_len]
            pos += bms_len
            if _uint(bms[4:6]) != 0:
                raise ValueError("Predefined GRIB1 bitmaps are not supported")
            bitmap = bms[6:]
            if len(bitmap) * 8 - bms[3] < ni * nj:
                raise ValueError("GRIB1 bitmap is shorter than the declared grid")

        bds_len = _uint(msg[pos : pos + 3])
        bds = msg[pos : pos + bds_len]
        if bds[3] & 0xC0:
            raise ValueError("Only simple, grid-point GRIB packing is supported")
        binary_scale = _signed_magnitude(_uint(bds[4:6]), 16)
        reference, bits = _ibm_float(bds[6:10]), bds[10]
        item = {
            "parameter": param,
            "variable": PARAMETERS[param][0],
            "long_name": PARAMETERS[param][1],
            "valid_time_utc": valid.isoformat().replace("+00:00", "Z"),
            "unit": "m s-1",
            "latitudes": lats,
            "longitudes": lons,
            "grid": {
                "shape": [nj, ni],
                "spacing_deg": [dj, di],
                "bounds_wgs84": {
                    "minlat": min(lats),
                    "minlon": min(lons),
                    "maxlat": max(lats),
                    "maxlon": max(lons),
                },
            },
        }
        if sample_lat is not None and sample_lon is not None:
            item["sample_value"] = _sample_packed_grid(
                bds[11:],
                bits,
                bitmap,
                ni,
                nj,
                lats,
                lons,
                sample_lat,
                sample_lon,
                binary_scale,
                decimal_scale,
                reference,
            )
        else:
            packed_count = (
                sum(_BYTE_POPCOUNTS[value] for value in bitmap) if bitmap is not None else ni * nj
            )
            unpacked = _unpack_bits(bds[11:], bits, packed_count)
            decoded = [
                (reference + x * 2.0**binary_scale) * 10.0 ** (-decimal_scale) for x in unpacked
            ]
            if bitmap is None:
                values: list[float | None] = decoded
            else:
                iterator = iter(decoded)
                values = [
                    next(iterator) if _bitmap_present(bitmap, index) else None
                    for index in range(ni * nj)
                ]
            item["values"] = [values[j * ni : (j + 1) * ni] for j in range(nj)]
        messages.append(item)
        offset = start + length
    if not messages:
        raise ValueError(f"No GRIB1 messages found in {path}")
    return messages


def _bilinear(
    values: list[list[float]], lats: list[float], lons: list[float], lat: float, lon: float
) -> float:
    # Small grids are adequate here; choose the enclosing coordinates after sorting.
    ys, xs = sorted(set(lats)), sorted(set(lons))
    y0 = max((v for v in ys if v <= lat), default=ys[0])
    y1 = min((v for v in ys if v >= lat), default=ys[-1])
    x0 = max((v for v in xs if v <= lon), default=xs[0])
    x1 = min((v for v in xs if v >= lon), default=xs[-1])
    lookup = {(la, lo): values[lats.index(la)][lons.index(lo)] for la in ys for lo in xs}
    tx = 0.0 if x1 == x0 else (lon - x0) / (x1 - x0)
    ty = 0.0 if y1 == y0 else (lat - y0) / (y1 - y0)
    return (
        (1 - tx) * (1 - ty) * lookup[y0, x0]
        + tx * (1 - ty) * lookup[y0, x1]
        + (1 - tx) * ty * lookup[y1, x0]
        + tx * ty * lookup[y1, x1]
    )


def add_wind_to_city(city: dict, grib_path: Path) -> dict:
    """Return ``city`` with its only complete real u10/v10 field added in memory."""
    aoi = city.get("map_meta", {}).get("bounds_wgs84", {})
    if not aoi:
        raise ValueError("map_meta.bounds_wgs84 is missing")
    lat = (aoi["minlat"] + aoi["maxlat"]) / 2
    lon = (aoi["minlon"] + aoi["maxlon"]) / 2
    messages = decode_grib1(grib_path, sample_lat=lat, sample_lon=lon)
    by_time: dict[str, dict] = {}
    for item in messages:
        by_time.setdefault(item["valid_time_utc"], {})[item["variable"]] = item
    matches = [(t, p) for t, p in sorted(by_time.items()) if {"u10", "v10"} <= p.keys()]
    if len(matches) != 1:
        available = ", ".join(sorted(by_time))
        raise ValueError(
            "Expected exactly one complete u10/v10 time for automatic selection; "
            f"available: {available}"
        )
    valid, pair = matches[0]
    uitem, vitem = pair["u10"], pair["v10"]
    if uitem["latitudes"] != vitem["latitudes"] or uitem["longitudes"] != vitem["longitudes"]:
        raise ValueError("u10 and v10 grids are not aligned")
    grid_bounds = uitem["grid"]["bounds_wgs84"]
    normalized_lons = [
        _longitude_for_grid(aoi["minlon"], uitem["longitudes"]),
        _longitude_for_grid(aoi["maxlon"], uitem["longitudes"]),
    ]
    aoi_minlon, aoi_maxlon = min(normalized_lons), max(normalized_lons)
    if (
        aoi["maxlat"] < grid_bounds["minlat"]
        or aoi["minlat"] > grid_bounds["maxlat"]
        or aoi_maxlon < grid_bounds["minlon"]
        or aoi_minlon > grid_bounds["maxlon"]
    ):
        raise ValueError("The ECMWF wind grid does not overlap the city AOI")
    u = uitem["sample_value"]
    v = vitem["sample_value"]
    city["wind_field"] = {
        "valid_time_utc": valid,
        "base": {"wx": u, "wy": v},
    }
    print(
        f"Messages scanned: {len(messages)}; selected the only complete u10/v10 pair; "
        f"source grid: {uitem['grid']['shape']}"
    )
    print(f"GRIB bounds: {grid_bounds}; AOI bounds: {aoi}")
    print(f"{valid}: u={u:.3f}, v={v:.3f}, speed={math.hypot(u, v):.3f} m/s")
    return city
