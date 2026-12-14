"""
extract_labels.py
-----------------
Stream SatlasPretrain's static-labels tar (119 GB on S3) and keep only the
vector.json labels for the four categories InfraBench shares with Satlas's
Sentinel-2 supervision. Nothing else is written to disk.

Satlas format (SatlasPretrain.md, checked against the tar): each tile folder
is static/{col}_{row}/ on the zoom-13 Web-Mercator grid; vector.json maps a
category name to a list of features whose geometry is in the tile's own
8192x8192 pixel system. A category key that is present, even with an empty
list, means the tile was annotated for it.

The job is resumable: every --chunk tiles it writes a parquet chunk and the
tar byte offset of the next member to state.json, and on restart it asks S3
for the bytes from that offset on. Network errors restart the stream from the
last saved offset.

    python evaluation/analysis/satlas_colocation/extract_labels.py --out data/results/satlas_colocation
    # quick test on the first 50 MB:
    python evaluation/analysis/satlas_colocation/extract_labels.py --out /tmp/t --max-bytes 50000000
"""

import argparse
import json
import math
import tarfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
from shapely.geometry import Polygon

URL = "https://ai2-public-datasets.s3.amazonaws.com/satlas/satlas-dataset-v1-labels-static.tar"
CATEGORIES = ("solar_farm", "power_plant", "airport", "wastewater_plant")
ZOOM, TILE_PX = 13, 8192


def pixel_to_lonlat(col: float, row: float, tx: int, ty: int) -> tuple:
    """tile pixel -> (lon, lat). Inverse Web Mercator on the zoom-13 grid with
    8192 px per tile; satlas.util.mercator_to_geo is no longer in the repo.
    Reproduces the docs' example: tile (1867, 3287) corner -> (-97.9541, 33.4681)."""
    n = 2 ** ZOOM * TILE_PX
    x, y = (tx * TILE_PX + col) / n, (ty * TILE_PX + row) / n
    return x * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y))))


def parse_tile(name: str, doc: dict):
    """features and annotated categories of one static/{col}_{row}/vector.json."""
    tx, ty = map(int, name.split("/")[-2].split("_"))
    feats, annotated = [], []
    for cat in CATEGORIES:
        if cat not in doc:
            continue
        annotated.append({"category": cat, "tx": tx, "ty": ty})
        for f in doc[cat] or []:
            g = f.get("Geometry") or {}
            kind = (g.get("Type") or "").lower()
            if kind == "polygon":       # every feature of these four categories in the sample
                rings = [[pixel_to_lonlat(c, r, tx, ty) for c, r in ring] for ring in g["Polygon"]]
                if len(rings[0]) < 3:
                    continue
                geom = Polygon(rings[0], rings[1:])
            elif kind == "point":       # read Type, not Point: polygons carry a dummy Point too
                geom = None
                lon, lat = pixel_to_lonlat(*g["Point"], tx, ty)
            else:
                continue
            if geom is not None:
                lon, lat = geom.centroid.x, geom.centroid.y
            feats.append({"category": cat, "tx": tx, "ty": ty, "geom_type": kind,
                          "lon": lon, "lat": lat, "wkb": geom.wkb if geom is not None else None,
                          "properties": json.dumps(f.get("Properties"))})
    return feats, annotated


def _flush(out: Path, state: dict, feats: list, annotated: list):
    i = state["chunk"]
    pd.DataFrame(feats, columns=["category", "tx", "ty", "geom_type", "lon", "lat", "wkb", "properties"]
                 ).to_parquet(out / f"features_{i:05d}.parquet", index=False)
    pd.DataFrame(annotated, columns=["category", "tx", "ty"]).to_parquet(out / f"annotated_{i:05d}.parquet", index=False)
    state["chunk"] = i + 1
    (out / "state.json").write_text(json.dumps(state))      # written last, so a crash re-does at most one chunk


def run(out: Path, chunk: int = 5000, max_bytes: int = None, url: str = URL):
    out.mkdir(parents=True, exist_ok=True)
    sf = out / "state.json"
    state = json.loads(sf.read_text()) if sf.exists() else {"offset": 0, "chunk": 0, "tiles": 0, "done": False}
    while not state["done"]:
        start = state["offset"]
        end = "" if max_bytes is None else str(max_bytes - 1)
        if max_bytes is not None and start >= max_bytes:
            break
        print(f"streaming from byte {start:,} (chunk {state['chunk']}, {state['tiles']:,} tiles so far)", flush=True)
        feats, annotated, tiles, next_offset = [], [], 0, start
        try:
            resp = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=120)
            tf = tarfile.open(fileobj=resp, mode="r|")
            for m in tf:
                next_offset = start + m.offset          # header of this member: a safe restart point
                if tiles >= chunk:                      # flush before reading the member, so it is redone on resume
                    state.update(offset=next_offset, tiles=state["tiles"] + tiles)
                    _flush(out, state, feats, annotated)
                    feats, annotated, tiles = [], [], 0
                if m.isfile() and m.name.endswith("vector.json") and m.name.count("/") == 2:
                    f, a = parse_tile(m.name, json.load(tf.extractfile(m)))
                    feats += f
                    annotated += a
                    tiles += 1
            state.update(done=True, offset=next_offset, tiles=state["tiles"] + tiles)
            _flush(out, state, feats, annotated)
        except (tarfile.ReadError, OSError, EOFError) as e:
            if max_bytes is not None:                   # test runs end mid-member by design
                state.update(offset=next_offset, tiles=state["tiles"] + tiles)
                _flush(out, state, feats, annotated)
                print(f"stopped at the --max-bytes limit ({e.__class__.__name__})")
                break
            print(f"stream dropped ({e!r}); resuming from {state['offset']:,} in 30 s", flush=True)
            time.sleep(30)                              # unflushed tiles are re-read from the saved offset
    print(f"done={state['done']} tiles={state['tiles']:,} chunks={state['chunk']}")


def load(out: Path) -> tuple:
    """all chunks -> (features, annotated tiles), de-duplicated in case a chunk was redone."""
    f = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("features_*.parquet"))], ignore_index=True)
    a = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("annotated_*.parquet"))], ignore_index=True)
    return f.drop_duplicates(["category", "tx", "ty", "lon", "lat"]), a.drop_duplicates()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--max-bytes", type=int, default=None)
    args = ap.parse_args()
    run(args.out, args.chunk, args.max_bytes)
