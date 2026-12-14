"""
fetch_extra_bands.py
--------------------
Add the Sentinel-2 bands the v1 tiles lack (B01, B05, B06, B07, B09) for the
native-input experiment, read from the *same* scene each tile was built from.

The v1 tiles store B04, B03, B02, B08, B8A, B11, B12 (+ S1 VV, VH). Satlas S2
needs B05-B07, and CROMA and OlmoEarth need all 12 L2A bands. The scene of
every tile is known from the date recovery
(evaluation/analysis/imagery_dates/scene_dates.csv, `s2_item`, pixel-verified),
so this does no searching: it looks the items up by id and reads one window per
band.

Bands are processed exactly as curation processed the stored ones
(curation/stac_imagery.py): windowed read over the tile bbox, bilinear resize
to the tile's grid (the stored tile's height and width), `clip(DN/10000*255)`
to uint8. The L2A BOA_ADD_OFFSET is left in, like the stored bands; the
evaluation loader removes it using the recorded processing baseline.

It also saves ESA's 8-bit true-colour image (the `visual` asset), which is what
SatlasPretrain's Sentinel-2 model takes as its RGB input.

Output: one (8, H, W) uint8 array per tile in data/curated_datasets/extra_bands_v1/,
channel order CHANNELS. Resumes by skipping tiles already written.

    python -m curation.fetch_extra_bands --workers 3
"""

import argparse
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import CURATED_DIR, REPO_ROOT, SPLIT_ARTIFACT
from .stac_imagery import _normalize_array, _windowed_read, _windowed_read_multiband

warnings.filterwarnings("ignore")
EXTRA_BANDS = ["B01", "B05", "B06", "B07", "B09"]
CHANNELS = EXTRA_BANDS + ["TCI_R", "TCI_G", "TCI_B"]   # order of the saved array
OUT = CURATED_DIR / "extra_bands_v1"
SCENES = REPO_ROOT / "evaluation" / "analysis" / "imagery_dates" / "scene_dates.csv"


def tile_records(asset_ids: set) -> dict:
    """asset_id -> (stored tile path, manifest record) for the benchmark tiles."""
    s = pd.read_parquet(SPLIT_ARTIFACT)
    s = s[s.asset_id.isin(asset_ids)]
    out = {}
    for (region, sector), g in s.groupby(["region", "sector"]):
        d = CURATED_DIR / f"dataset_{region}_{sector}_v1"
        want = set(g.asset_id)
        for r in json.loads((d / "manifest.json").read_text(encoding="utf-8"))["records"]:
            if r["asset_id"] in want:
                out[r["asset_id"]] = (d / "images" / r["image_file"], r)
    return out


def extra_bands(item, bbox, shape) -> np.ndarray:
    """(8, H, W) uint8: EXTRA_BANDS scaled like the stored bands, then ESA's
    8-bit true-colour image (the `visual` asset, TCI R, G, B) unchanged."""
    import cv2
    h, w = shape

    def fit(data):
        data = data.astype(np.float32)
        return data if data.shape == (h, w) else cv2.resize(data, (w, h), interpolation=cv2.INTER_LINEAR)

    bands = [fit(_windowed_read(item.assets[b].href, bbox)) for b in EXTRA_BANDS]
    spectral = _normalize_array(np.stack(bands), "sentinel2_ms")
    # Satlas S2 takes ESA's TCI (reflectance x ~1016, saturating at 0.25) as its
    # RGB; reading it beats rebuilding it from bands quantised for a 0-1 range
    tci = np.stack([fit(c) for c in _windowed_read_multiband(item.assets["visual"].href, bbox)[:3]])
    return np.concatenate([spectral, np.clip(np.rint(tci), 0, 255).astype(np.uint8)])


def main(workers: int = 3, limit: int = None):
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    sc = pd.read_csv(SCENES)
    sc = sc[sc.error.isna() & sc.s2_item.notna()].drop_duplicates("asset_id", keep="last")
    OUT.mkdir(parents=True, exist_ok=True)
    sc = sc[[not (OUT / f"{a}.npy").exists() for a in sc.asset_id]]
    if limit:
        sc = sc.head(limit)
    recs = tile_records(set(sc.asset_id))
    print(f"{len(sc):,} tiles to fetch", flush=True)

    def job(asset_id, item_id):
        path, rec = recs[asset_id]
        shape = np.load(path, mmap_mode="r").shape[1:]
        for attempt in range(6):
            try:
                item = next(cat.search(collections=["sentinel-2-l2a"], ids=[item_id]).items())
                np.save(OUT / f"{asset_id}.npy", extra_bands(item, rec["bbox"], shape))
                return None
            except Exception as e:                  # rate limits: back off, then give up for this run
                err = repr(e)[:200]
                time.sleep(min(300, 15 * 2 ** attempt))
        return f"{asset_id}: {err}"

    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(job, r.asset_id, r.s2_item) for r in sc.itertuples()]
        for n, f in enumerate(as_completed(futs), 1):
            if f.result():
                failed.append(f.result())
            if n % 500 == 0:
                print(f"{n:,}/{len(futs):,}  failed {len(failed)}", flush=True)
    print(f"done; {len(failed)} failed (re-run to retry)")
    for x in failed[:10]:
        print("  ", x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    main(a.workers, a.limit)
