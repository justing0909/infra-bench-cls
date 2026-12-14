"""
data.py
-------
Asset tables, class scheme, splits and the torch Dataset for the rerun.

Class scheme (decided 2026-12-13): all classes, with the three substation
classes merged into one `energy.substation` (11 classes). The cable landing
stations listed in private/excluded_tiles.csv are left out when the list exists.

Splits:
  main         the v1 spatial-block split (train / val / test)
  hemisphere   train on the West's train split, early-stop on the West's val,
               test on the West's test (in-distribution) and all of the East
               (out-of-distribution). West = North, Central, South America.

Label fractions: a stratified-by-class subsample of the training split,
drawn with its own seed, so every model sees the same subsample for a given
(fraction, subsample_seed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import inputs as I

SUBSTATIONS = {"energy.distribution.other", "energy.distribution.substation", "energy.transmission.substation"}
WEST = {"north-america", "central-america", "south-america"}
EXCLUDED = I.REPO / "private" / "excluded_tiles.csv"


def asset_table(label_col: str = "asset_type") -> pd.DataFrame:
    """one row per benchmark tile with `label` (11-class) and `split`."""
    a = pd.read_parquet(I.SPLIT)
    if EXCLUDED.exists():
        a = a[~a.asset_id.isin(pd.read_csv(EXCLUDED).asset_id)]
    if label_col != "asset_type":                       # e.g. screened_label from label_status_v1.csv
        st = pd.read_csv(I.REPO / "data" / "label_review" / "label_status_v1.csv")
        a = a.merge(st[["asset_id", label_col]], on="asset_id", how="left")
        a[label_col] = a[label_col].fillna(a.asset_type)
        a = a[a[label_col] != "not_infrastructure"]     # nothing to classify there
    a["label"] = a[label_col].where(~a[label_col].isin(SUBSTATIONS), "energy.substation")
    return a.reset_index(drop=True)


def class_names(a: pd.DataFrame) -> list:
    return sorted(a.label.unique())


def splits(a: pd.DataFrame, design: str = "main") -> dict:
    """design -> {'train': ids, 'val': ids, 'test': ids[, 'test_ood': ids]}"""
    if design == "main":
        return {s: a.asset_id[a.split == s].tolist() for s in ("train", "val", "test")}
    if design == "hemisphere":
        west = a[a.region.isin(WEST)]
        return {"train": west.asset_id[west.split == "train"].tolist(),
                "val": west.asset_id[west.split == "val"].tolist(),
                "test": west.asset_id[west.split == "test"].tolist(),
                "test_ood": a.asset_id[~a.region.isin(WEST)].tolist()}
    raise ValueError(design)


def label_fraction(a: pd.DataFrame, train_ids: list, fraction: float, seed: int) -> list:
    """stratified-by-class subsample of the training ids (at least one per class)."""
    if fraction >= 1.0:
        return list(train_ids)
    t = a.set_index("asset_id").loc[train_ids]
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in t.groupby("label", sort=True):
        n = max(1, int(round(len(g) * fraction)))
        keep += list(rng.choice(g.index.to_numpy(), n, replace=False))
    return sorted(keep)


class TileDataset(Dataset):
    """tiles -> model input dicts at the model's input size, plus the label."""

    def __init__(self, ids, labels, encoder: str, track: str, stats: dict | None = None):
        self.ids, self.labels = list(ids), list(labels)
        self.encoder, self.track, self.stats = encoder, track, stats
        self.size = I.INPUT_SIZE[encoder]

    def __len__(self):
        return len(self.ids)

    def _resize(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)
        return F.interpolate(t, size=(self.size, self.size), mode="bilinear", align_corners=False)[0]

    def __getitem__(self, i):
        tile = I.load_tile(self.ids[i])
        fn = I.ENCODERS[self.encoder]
        out = fn(tile, self.track, self.stats) if self.encoder in I.NEEDS_STATS else fn(tile, self.track)
        if isinstance(out, np.ndarray):
            item = {"x": self._resize(out)}
        else:
            item = {}
            for k, v in out.items():
                if isinstance(v, np.ndarray) and v.ndim == 3:
                    item[k] = self._resize(v)
                elif isinstance(v, np.ndarray):
                    item[k] = torch.from_numpy(v)
                else:
                    item[k] = torch.tensor(v)
        item["label"] = torch.tensor(self.labels[i], dtype=torch.long)
        item["index"] = torch.tensor(i, dtype=torch.long)
        return item
