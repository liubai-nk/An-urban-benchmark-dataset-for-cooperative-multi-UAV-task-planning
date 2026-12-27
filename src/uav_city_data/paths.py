"""Resolve working data and historical provenance paths after reorganization."""

import os
from pathlib import Path


def project_root() -> Path:
    configured = os.environ.get("UAV_CITY_DATA_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() and (
                candidate / "src/uav_city_data"
            ).is_dir():
                return candidate
    return Path.cwd()


ROOT = project_root()
RAW = ROOT / "data/raw"
INTERIM = ROOT / "data/interim/height_supplement"
PROCESSED = ROOT / "data/processed"


def resolve_recorded(path, report_path=None) -> Path:
    """Resolve a source name in the working tree or next to its report."""
    source = Path(path)
    candidates = [source, ROOT / source]
    if report_path:
        candidates.append(Path(report_path).parent / source.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(source)


def city_raw_file(city: str, pattern: str, processed_directory=None) -> Path:
    """Locate a city source in the organized layout or a legacy adjacent directory."""
    directories = [RAW / city]
    if processed_directory is not None:
        directory = Path(processed_directory)
        # Support alternative --data directories with the same raw/processed layout.
        directories = [directory.parent.parent / "raw" / city, directory, *directories]
    for directory in directories:
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No source matching {pattern!r} for {city} in {directories}")
