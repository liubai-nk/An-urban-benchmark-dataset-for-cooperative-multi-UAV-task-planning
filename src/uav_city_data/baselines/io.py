"""Public JSON loading, instance validation, provenance and atomic serialization."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import tempfile

import numpy as np

from uav_city_data.core.muta_core import build_from_dataset_instance
from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, RESULT_SCHEMA_VERSION, MODEL_NAME


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def validate_instance(instance):
    """Validate schema, IDs, dimensions, vertical parameters, DAG and fleet coverage."""
    tasks, uavs, _ = build_from_dataset_instance(instance)
    if not tasks or not uavs:
        raise ValueError("Instance must contain tasks and UAVs")
    remaining, done = set(tasks), set()
    while remaining:
        ready = {tid for tid in remaining if tasks[tid].parents <= done}
        if not ready:
            raise ValueError("Task precedence graph contains a cycle")
        done.update(ready)
        remaining.difference_update(ready)
    capacity = np.sum([uav.Uc for uav in uavs.values()], axis=0)
    if any(np.any(task.Tc > capacity + 1e-9) for task in tasks.values()):
        raise ValueError("Fleet cannot meet task capability requirements")


def load_result(path, *, allow_legacy=False):
    """Read a saved result. Legacy results require explicit opt-in for inspection.

    Legacy objective values are historical measurements and are not recalculated.
    """
    result = read_json(path)
    version = result.get("schema_version")
    historical_wind_model = (
        version == 1
        and result.get("instance_schema_version") == 2
        and result.get("model") == "joint_layers_vertical_power"
    )
    historical_open_route = (
        version == 2
        and result.get("instance_schema_version") == 3
        and result.get("model") == "joint_layers_constant_airspeed_vertical_power"
    )
    if allow_legacy and (version is None or historical_wind_model or historical_open_route):
        return result
    if (
        version != RESULT_SCHEMA_VERSION
        or result.get("model") != MODEL_NAME
        or result.get("instance_schema_version") != INSTANCE_SCHEMA_VERSION
    ):
        raise ValueError(
            "Unsupported baseline result schema/model; use allow_legacy=True "
            "only to inspect historical results"
        )
    front = np.asarray(result.get("pareto_front", []), dtype=float)
    if front.shape == (0,):
        front = front.reshape(0, 3)
    if front.ndim != 2 or front.shape[1] != 3 or not np.isfinite(front).all():
        raise ValueError("Expected a finite N x 3 Pareto front")
    if len(front) != len(result.get("solutions", [])):
        raise ValueError("Pareto front and solutions have different lengths")
    return result


def jsonable(value):
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        json.dumps(
            jsonable(value),
            ensure_ascii=False,
            indent=None if compact else 2,
            separators=(",", ":") if compact else None,
            allow_nan=False,
        )
        + "\n"
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_instance(path, environment=None):
    path = Path(path).resolve()
    instance = read_json(path)
    validate_instance(instance)
    env_path = (
        Path(environment).resolve()
        if environment
        else (path.parent / instance["environment_ref"]).resolve()
    )
    city = read_json(env_path)
    provenance = {
        "instance": os.path.relpath(path),
        "environment": os.path.relpath(env_path),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    return instance, city, provenance
