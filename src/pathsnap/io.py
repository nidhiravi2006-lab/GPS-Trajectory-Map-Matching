"""Raw-data loading for PathSnap trips.

File formats (verified in the audit):
  .track  lon lat t        (whitespace separated, no header)
  .nodes  lon lat          (row index = node_id, 0-based)
  .arcs   from_node to_node (row index = arc_id, 0-based)
  .route  arc_id           (chronological reference route; NOT one row per GPS point)

Only `load_inference_inputs` is used by the prediction pipeline. It never
opens the .route file. `load_reference_route` is used only for training-label
construction and the separate evaluation module.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get("PATHSNAP_DATA", Path(__file__).resolve().parents[2] / "data" / "raw"))


@dataclass
class TripInputs:
    trip_id: str
    track: np.ndarray   # (n, 3) lon, lat, t
    nodes: np.ndarray   # (m, 2) lon, lat
    arcs: np.ndarray    # (k, 2) int from, to


def trip_dir(trip_id: str, partition: str, root: Path | None = None) -> Path:
    return Path(root or DATA_ROOT) / partition / trip_id


def list_trips(partition: str, root: Path | None = None) -> list[str]:
    p = Path(root or DATA_ROOT) / partition
    if not p.exists():
        return []
    return sorted(d.name for d in p.iterdir() if d.is_dir())


def _read(path: Path, dtype=float, ncols=None) -> np.ndarray:
    a = np.loadtxt(path, dtype=dtype, ndmin=2)
    if ncols is not None and a.size and a.shape[1] != ncols:
        raise ValueError(f"{path}: expected {ncols} columns, got {a.shape[1]}")
    return a


def load_inference_inputs(trip_id: str, partition: str, root: Path | None = None) -> TripInputs:
    """Load ONLY what the predictor is allowed to see (no .route)."""
    d = trip_dir(trip_id, partition, root)
    track = _read(d / f"{trip_id}.track", float, 3)
    nodes = _read(d / f"{trip_id}.nodes", float, 2)
    arcs = _read(d / f"{trip_id}.arcs", np.int64, 2)
    return TripInputs(trip_id, track, nodes, arcs)


def load_reference_route(trip_id: str, partition: str, root: Path | None = None) -> np.ndarray:
    """Reference arc sequence. Training labels / evaluation only."""
    d = trip_dir(trip_id, partition, root)
    return _read(d / f"{trip_id}.route", np.int64, 1).ravel()
