"""Shared experiment data helpers (training/evaluation side; reads proxy labels)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
N_FOLDS = 5
OBS_CAP_PER_TRIP = 2000  # CPU budget: uniform-stride subsample of observations per training trip


def load_split(part: str) -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data" / "features" / f"{part}.parquet")
    return df


def aligned_counts(part: str) -> dict:
    out = {}
    for f in sorted((ROOT / "data" / "labels" / part).glob("*.npz")):
        out[f.stem] = int((np.load(f)["label_arc"] >= 0).sum())
    return out


def subsample_obs(df: pd.DataFrame, cap: int = OBS_CAP_PER_TRIP) -> pd.DataFrame:
    keep = []
    for tid, g in df.groupby("trip_id"):
        obs = np.unique(g.obs.values)
        stride = max(1, int(np.ceil(len(obs) / cap)))
        keep.append(pd.DataFrame({"trip_id": tid, "obs": obs[::stride]}))
    k = pd.concat(keep)
    return df.merge(k, on=["trip_id", "obs"], how="inner")


def fold_assignment(trips: list[str], seed: int = 42) -> dict:
    trips = sorted(trips)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(trips))
    gkf = GroupKFold(n_splits=N_FOLDS)
    groups = np.array(trips)[perm]
    fa = {}
    for k, (_, va) in enumerate(gkf.split(groups, groups=groups)):
        for i in va:
            fa[groups[i]] = k
    return fa
