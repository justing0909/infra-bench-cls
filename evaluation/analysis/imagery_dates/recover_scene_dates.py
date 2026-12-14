"""
recover_scene_dates.py
----------------------
Recover the acquisition date of the Sentinel-2 and Sentinel-1 scene behind
every benchmark tile (reviewer comment R2#18).

The v1 manifests predate the per-scene `scenes` block, so `image_date` holds
only the end of the search window (2024-12-31). This re-runs the curation
search (curation/stac_imagery.py) for each tile and confirms the scene by
re-reading it and comparing pixels with the stored tile:

  Sentinel-2: the same rule as curation -- the least cloudy sentinel-2-l2a
      scene over the tile in 2021-01-01..2024-12-31 (ties: newest) -- asked of
      the server directly, then verified on band B04 against the top 5
      candidates (a reprocessed copy of the same acquisition can share the
      cloud cover; only the pixel check tells them apart, and their
      processing baselines differ).
  Sentinel-1: curation took the first item the search returned, with no
      link to the Sentinel-2 date. That order is not stable, so the N_S1
      newest candidates are compared on VV and the matching one is kept.
      Done for a fixed ~1/30 sample of tiles, enough to describe the gap.

One row per tile, appended to a CSV so the run resumes where it stopped.

    python evaluation/analysis/imagery_dates/recover_scene_dates.py --workers 3
"""

import argparse
import csv
import json
import sys
import threading
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from curation.stac_imagery import (DATE_END, DATE_START, MAX_CLOUD_PCT,  # noqa: E402
                                   _normalize_array, _windowed_read)

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "scene_dates.csv"
FIELDS = ["asset_id", "region", "split", "s2_item", "s2_date", "s2_cloud", "s2_baseline", "s2_verified", "s2_rank",
          "s2_n_items", "s1_item", "s1_date", "s1_verified", "s1_rank", "s1_n_items", "error"]
N_S1 = 12
S1_EVERY = 30
_lock = threading.Lock()


def _match(a: np.ndarray, b: np.ndarray, exact: bool) -> float:
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    return float(np.mean(a == b) if exact else np.mean(np.isclose(a, b, atol=0.01)))


def s1_sampled(asset_id: str) -> bool:
    """a fixed ~1/30 of tiles (about 600) get the Sentinel-1 date: enough to
    describe the S1/S2 gap, at a fraction of the reads."""
    return zlib.crc32(asset_id.encode()) % S1_EVERY == 0


def recover(cat, rec: dict, tile: np.ndarray, do_s1: bool = True) -> dict:
    out = {}
    bbox, span = rec["bbox"], f"{DATE_START}/{DATE_END}"
    # curation sorted every scene in the window by cloud cover client-side (ties
    # kept the server's newest-first order) and took the first; asking the server
    # for that order directly returns the same scene in one request
    order = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=span, max_items=5, limit=5,
                            sortby=[{"field": "eo:cloud_cover", "direction": "asc"},
                                    {"field": "datetime", "direction": "desc"}]).items())
    out["s2_n_items"] = len(order)                 # candidates checked, not the scenes in the window
    for rank, it in enumerate(order):
        b4 = _normalize_array(_windowed_read(it.assets["B04"].href, bbox)[None].astype(np.float32), "sentinel2_rgb")[0]
        if _match(b4, tile[0], exact=True) > 0.99:
            out.update(s2_item=it.id, s2_date=it.datetime.date().isoformat(),
                       s2_cloud=it.properties.get("eo:cloud_cover"),
                       s2_baseline=it.properties.get("s2:processing_baseline"), s2_verified=True, s2_rank=rank)
            break
    else:
        it = order[0]
        out.update(s2_item=it.id, s2_date=it.datetime.date().isoformat(),
                   s2_cloud=it.properties.get("eo:cloud_cover"),
                   s2_baseline=it.properties.get("s2:processing_baseline"), s2_verified=False, s2_rank=-1)
    if do_s1 and tile.shape[0] >= 9 and np.any(tile[7]):   # S1 present (zeros when it was unavailable)
        s1 = list(cat.search(collections=["sentinel-1-rtc"], bbox=bbox, datetime=span, max_items=N_S1, limit=N_S1,
                             sortby=[{"field": "datetime", "direction": "desc"}]).items())
        out["s1_n_items"] = len(s1)
        for rank, it in enumerate(s1):
            vv = _normalize_array(_windowed_read(it.assets["vv"].href, bbox)[None].astype(np.float32), "sentinel1")[0]
            if _match(vv, tile[7], exact=False) > 0.99:
                out.update(s1_item=it.id, s1_date=it.datetime.date().isoformat(), s1_verified=True, s1_rank=rank)
                break
        else:
            out.update(s1_verified=False, s1_rank=-1)
    return out


def main(workers: int, limit: int = None):
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    s = pd.read_parquet(REPO / "data" / "spatial_split" / "asset_id_to_split_v1.parquet")
    if OUT.exists():                                # keep only successes; failed tiles go round again
        prev = pd.read_csv(OUT)
        prev = prev[prev.error.isna()].drop_duplicates("asset_id", keep="last")
        if "s2_baseline" not in prev:               # rows from before the baseline column: redo
            prev = prev.iloc[0:0].reindex(columns=FIELDS)
        prev.to_csv(OUT, index=False)
        done = set(prev.asset_id)
    else:
        done = set()
    todo = s[~s.asset_id.isin(done)]
    if limit:
        todo = todo.head(limit)
    recs = {}
    for (region, sector), g in todo.groupby(["region", "sector"]):
        d = REPO / "data" / "curated_datasets" / f"dataset_{region}_{sector}_v1"
        want = set(g.asset_id)
        for r in json.loads((d / "manifest.json").read_text(encoding="utf-8"))["records"]:
            if r["asset_id"] in want:
                recs[r["asset_id"]] = (d / "images" / r["image_file"], r)
    print(f"{len(done):,} done, {len(todo):,} to go", flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()

        def job(a):
            row = {"asset_id": a.asset_id, "region": a.region, "split": a.split}
            path, rec = recs[a.asset_id]
            for attempt in range(6):                # Planetary Computer rate-limits bursts
                try:
                    row.update(recover(cat, rec, np.load(path), do_s1=s1_sampled(a.asset_id)))
                    row.pop("error", None)
                    return row
                except Exception as e:              # error rows are retried on the next run
                    row["error"] = repr(e)[:200]
                    time.sleep(min(300, 15 * 2 ** attempt))
            return row

        with ThreadPoolExecutor(workers) as ex:
            for n, f in enumerate(as_completed([ex.submit(job, a) for a in todo.itertuples()]), 1):
                with _lock:
                    w.writerow(f.result())
                    if n % 200 == 0:
                        fh.flush()
                        print(f"{n:,}/{len(todo):,}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    main(a.workers, a.limit)
