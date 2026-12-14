"""
inputs.py
---------
One place that turns a benchmark tile into the exact input each model gets,
for the revision rerun (see evaluation/analysis/protocol_matrix.md and
model_inputs.md).

Two tracks:
  native     each model's own bands, order and scaling (its pretraining
             interface, as far as our L2A data allows)
  rgb        the controlled experiment: every model gets the visible bands
             only, still in its own scaling ("keep the pretrained RGB filters,
             drop the rest" happens in the model wrapper, not here)

Fixes applied to every tile (agreed 2026-12-13):
  1. the L2A BOA_ADD_OFFSET: scenes with processing baseline >= 04.00 carry
     +1000 DN, i.e. +0.1 reflectance; it is removed using the baseline
     recorded per tile by evaluation/analysis/imagery_dates/recover_scene_dates.py
  2. missing Sentinel-1 (stored as zeros, which read as 0 dB, the maximum) is
     detected and reported as missing instead
  3. OlmoEarth gets all 12 bands as real reflectance and its true acquisition
     date (the old notebooks zero-filled 6 bands and used a fixed month)

Sources, all checked against the model's own repository on 2026-12-13:
  SatlasPretrain  allenai/satlas Normalization.md: 9 channels, TCI R,G,B / 255,
                  then B05,B06,B07,B08,B11,B12 as DN / 8160 clipped to 0-1 (L1C).
                  S1: VH, VV of GRD as N / 255 -- not reproducible from our RTC
                  dB, so a documented approximation is used.
  Prithvi-EO-2.0  config.json: HLS blue, green, red, NIR-narrow, SWIR1, SWIR2,
                  mean/std below (reflectance x 10000), 224 px.
  CROMA           antofuller/CROMA README: 12 S2 bands (no B10) + S1 (2),
                  120 px, each channel scaled to mean +- 2 std over the dataset
                  and clipped to 0-1. Statistics come from the training split.
  OlmoEarth       olmoearth_pretrain_minimal constants: sentinel2_l2a band
                  order below, reflectance x 10000 into OlmoEarth's own
                  Normalizer (applied in the model wrapper).
  DINOv3 (web)    RGB with ImageNet mean/std. Fed ESA's true-colour image, a
                  fixed photo-like rendering, rather than a per-tile stretch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CURATED = REPO / "data" / "curated_datasets"
EXTRA_DIR = CURATED / "extra_bands_v1"
SPLIT = REPO / "data" / "spatial_split" / "asset_id_to_split_v1.parquet"
SCENES = REPO / "evaluation" / "analysis" / "imagery_dates" / "scene_dates.csv"

STORED = ["B04", "B03", "B02", "B08", "B8A", "B11", "B12", "VV", "VH"]       # v1 tile channels
EXTRA = ["B01", "B05", "B06", "B07", "B09", "TCI_R", "TCI_G", "TCI_B"]       # extra_bands_v1 channels
L2A_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
BOA_OFFSET = 0.1                                                           # 1000 DN in reflectance
S1_DB_RANGE = (-25.0, 0.0)

PRITHVI_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
PRITHVI_MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], np.float32)
PRITHVI_STD = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], np.float32)
SATLAS_BANDS = ["B05", "B06", "B07", "B08", "B11", "B12"]                   # after TCI R, G, B
OLMOEARTH_BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "B01", "B09"]
CROMA_BANDS = L2A_BANDS                                                     # B10 already absent in L2A
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

INPUT_SIZE = {"satlas_s2": 224, "satlas_s1": 224, "prithvi": 224, "croma": 120, "olmoearth": 224,
              "dinov3": 224, "imagenet": 224, "scratch": 224}


@dataclass
class Tile:
    asset_id: str
    refl: dict                      # band -> (H, W) float32 surface reflectance, offset removed
    tci: np.ndarray | None          # (3, H, W) uint8, ESA true colour; None until extra bands exist
    s1_db: np.ndarray | None        # (2, H, W) float32 [VV, VH] in dB; None when S1 was missing
    date: str | None                # Sentinel-2 acquisition date (YYYY-MM-DD)
    baseline: float | None
    nodata: np.ndarray = field(default=None)   # (H, W) bool, pixels with no S2 data

    def bands(self, names) -> np.ndarray:
        missing = [b for b in names if b not in self.refl]
        if missing:
            raise KeyError(f"{self.asset_id}: bands {missing} not available (extra bands not fetched?)")
        return np.stack([self.refl[b] for b in names])


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _tile_index() -> dict:
    """asset_id -> stored tile path, from the v1 manifests."""
    s = pd.read_parquet(SPLIT, columns=["asset_id", "region", "sector"])
    out = {}
    for (region, sector), g in s.groupby(["region", "sector"]):
        d = CURATED / f"dataset_{region}_{sector}_v1"
        want = set(g.asset_id)
        for r in json.loads((d / "manifest.json").read_text(encoding="utf-8"))["records"]:
            if r["asset_id"] in want:
                out[r["asset_id"]] = d / "images" / r["image_file"]
    return out


@lru_cache(maxsize=None)
def _scenes() -> dict:
    sc = pd.read_csv(SCENES, dtype={"s2_baseline": str})
    sc = sc[sc.error.isna()].drop_duplicates("asset_id", keep="last")
    return {r.asset_id: (r.s2_date, float(r.s2_baseline)) for r in sc.itertuples()}


def to_reflectance(u8: np.ndarray, baseline: float | None) -> np.ndarray:
    """stored uint8-scale values (DN/10000*255) -> surface reflectance.

    Baseline >= 04.00 scenes carry +1000 DN; it is removed and the result is
    clipped at 0. An unknown baseline is treated as offset-bearing, which is
    true of ~98% of the tiles (ESA has reprocessed most of the archive)."""
    refl = u8.astype(np.float32) / 255.0
    if baseline is None or baseline >= 4.0:
        refl = refl - BOA_OFFSET
    return np.clip(refl, 0.0, None)


def load_tile(asset_id: str, require_extra: bool = True) -> Tile:
    arr = np.load(_tile_index()[asset_id]).astype(np.float32)
    date, baseline = _scenes().get(asset_id, (None, None))
    nodata = np.all(arr[:7] == 0, axis=0)
    refl = {b: to_reflectance(arr[i], baseline) for i, b in enumerate(STORED[:7])}
    tci = None
    extra_path = EXTRA_DIR / f"{asset_id}.npy"
    if extra_path.exists():
        extra = np.load(extra_path)
        for i, b in enumerate(EXTRA[:5]):
            refl[b] = to_reflectance(extra[i], baseline)
        tci = extra[5:8]
    elif require_extra:
        raise FileNotFoundError(f"{asset_id}: no extra bands at {extra_path}")
    for b in refl:
        refl[b][nodata] = 0.0
    s1 = arr[7:9] if arr.shape[0] >= 9 else None
    if s1 is not None and not np.any(s1):              # fix 2: all zeros means S1 was unavailable
        s1 = None
    return Tile(asset_id, refl, tci, s1, date, baseline, nodata)


# ---------------------------------------------------------------------------
# per-model encoders: Tile -> (C, H, W) float32 at the tile's own size
# (resizing to INPUT_SIZE happens in the dataset transform)
# ---------------------------------------------------------------------------

def _s1_unit(tile: Tile, order=("VV", "VH")) -> np.ndarray:
    """S1 dB clipped to S1_DB_RANGE and scaled to 0-1; missing S1 -> zeros
    (the floor, 'no return'), never the maximum."""
    h, w = tile.nodata.shape
    if tile.s1_db is None:
        return np.zeros((2, h, w), np.float32)
    lo, hi = S1_DB_RANGE
    idx = {"VV": 0, "VH": 1}
    db = np.stack([tile.s1_db[idx[o]] for o in order])
    return np.clip((db - lo) / (hi - lo), 0, 1).astype(np.float32)


def _tci_unit(tile: Tile) -> np.ndarray:
    if tile.tci is None:
        raise FileNotFoundError(f"{tile.asset_id}: no TCI (extra bands not fetched)")
    return tile.tci.astype(np.float32) / 255.0


def satlas_s2(tile: Tile, track: str) -> np.ndarray:
    rgb = _tci_unit(tile)
    if track == "rgb":
        return rgb
    rest = np.clip(tile.bands(SATLAS_BANDS) * 10000.0 / 8160.0, 0, 1)
    return np.concatenate([rgb, rest]).astype(np.float32)


def satlas_s1(tile: Tile, track: str) -> np.ndarray:
    if track == "rgb":
        raise ValueError("Satlas S1 takes radar only; it is not in the RGB track")
    return _s1_unit(tile, order=("VH", "VV"))


def prithvi(tile: Tile, track: str) -> np.ndarray:
    names = PRITHVI_BANDS[:3] if track == "rgb" else PRITHVI_BANDS
    n = len(names)
    x = tile.bands(names) * 10000.0
    return ((x - PRITHVI_MEAN[:n, None, None]) / PRITHVI_STD[:n, None, None]).astype(np.float32)


def croma(tile: Tile, track: str, stats: dict) -> dict:
    """CROMA's own scaling: each channel to mean +- 2 std (training-split stats), clip 0-1."""
    names = ["B02", "B03", "B04"] if track == "rgb" else CROMA_BANDS

    def scale(x, keys):
        lo = np.array([stats[k]["mean"] - 2 * stats[k]["std"] for k in keys], np.float32)[:, None, None]
        hi = np.array([stats[k]["mean"] + 2 * stats[k]["std"] for k in keys], np.float32)[:, None, None]
        return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)

    out = {"optical": scale(tile.bands(names), names)}
    if track == "native":
        if tile.s1_db is None:
            out["sar"] = np.zeros((2,) + tile.nodata.shape, np.float32)
        else:
            out["sar"] = scale(tile.s1_db, ["VV", "VH"])
        out["has_sar"] = tile.s1_db is not None
    return out


def olmoearth(tile: Tile, track: str) -> dict:
    """values in OlmoEarth's units (reflectance x 10000) plus the date and a
    band mask; OlmoEarth's Normalizer is applied in the model wrapper."""
    x = tile.bands(OLMOEARTH_BANDS) * 10000.0
    present = np.ones(len(OLMOEARTH_BANDS), bool)
    if track == "rgb":
        present = np.array([b in ("B02", "B03", "B04") for b in OLMOEARTH_BANDS])
        x = x * present[:, None, None]
    y, m, d = (int(v) for v in (tile.date or "2024-06-15").split("-"))
    return {"s2": x.astype(np.float32), "band_present": present,
            "timestamp": np.array([d, m - 1, y], np.int64)}     # OlmoEarth months are 0-based


def web_rgb(tile: Tile, track: str = "rgb") -> np.ndarray:
    """DINOv3 (web checkpoint) and the ImageNet baselines: ESA true colour,
    ImageNet mean/std. Same in both tracks (these models only take RGB)."""
    return ((_tci_unit(tile) - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]).astype(np.float32)


def scratch(tile: Tile, track: str, stats: dict) -> np.ndarray:
    """randomly initialised baselines: per-channel standardisation with
    training-split statistics. Native: all 12 S2 bands + S1 (VV, VH); RGB: true colour."""
    if track == "rgb":
        x, keys = _tci_unit(tile), ["TCI_R", "TCI_G", "TCI_B"]
    else:
        x = np.concatenate([tile.bands(L2A_BANDS), _s1_db_or_mean(tile, stats)])
        keys = L2A_BANDS + ["VV", "VH"]
    mean = np.array([stats[k]["mean"] for k in keys], np.float32)[:, None, None]
    std = np.array([stats[k]["std"] for k in keys], np.float32)[:, None, None]
    return ((x - mean) / std).astype(np.float32)


def _s1_db_or_mean(tile: Tile, stats: dict) -> np.ndarray:
    if tile.s1_db is not None:
        return tile.s1_db.astype(np.float32)
    h, w = tile.nodata.shape
    return np.stack([np.full((h, w), stats[k]["mean"], np.float32) for k in ("VV", "VH")])


ENCODERS = {"satlas_s2": satlas_s2, "satlas_s1": satlas_s1, "prithvi": prithvi, "croma": croma,
            "olmoearth": olmoearth, "dinov3": web_rgb, "imagenet": web_rgb, "scratch": scratch}
NEEDS_STATS = {"croma", "scratch"}


# ---------------------------------------------------------------------------
# training-split channel statistics (CROMA and the scratch baselines)
# ---------------------------------------------------------------------------

def channel_stats(asset_ids, max_tiles: int = 3000, seed: int = 0) -> dict:
    """mean and std per channel over a sample of training tiles, on the same
    values the encoders see (reflectance, TCI 0-1, S1 dB; missing S1 skipped)."""
    rng = np.random.default_rng(seed)
    ids = list(asset_ids)
    if len(ids) > max_tiles:
        ids = list(rng.choice(ids, max_tiles, replace=False))
    acc = {}
    for a in ids:
        t = load_tile(a)
        vals = {b: t.refl[b][~t.nodata] for b in L2A_BANDS}
        tci = _tci_unit(t)
        vals.update({k: tci[i][~t.nodata] for i, k in enumerate(["TCI_R", "TCI_G", "TCI_B"])})
        if t.s1_db is not None:
            vals.update({"VV": t.s1_db[0].ravel(), "VH": t.s1_db[1].ravel()})
        for k, v in vals.items():
            s = acc.setdefault(k, [0.0, 0.0, 0])
            s[0] += float(v.sum()); s[1] += float((v.astype(np.float64) ** 2).sum()); s[2] += v.size
    return {k: {"mean": s0 / n, "std": float(np.sqrt(max(s1 / n - (s0 / n) ** 2, 1e-12)))}
            for k, (s0, s1, n) in acc.items()}
