"""
pack_data.py
------------
Bundle exactly the data the rerun reads into one tar, at the same repo-relative
paths, so it can be unpacked into a Hopper checkout:

  data/spatial_split/asset_id_to_split_v1.parquet
  data/curated_datasets/dataset_<region>_<sector>_v1/manifest.json   (benchmark records only)
  data/curated_datasets/dataset_<region>_<sector>_v1/images/<tile>.npy
  data/curated_datasets/extra_bands_v1/<asset_id>.npy
  evaluation/analysis/imagery_dates/scene_dates.csv
  data/label_review/label_status_v1.csv
  private/excluded_tiles.csv                     (if present; stays off GitHub)

Refuses to pack while tiles lack extra bands or a recovered scene, unless
--allow-incomplete.

    python -m evaluation.rerun.hopper.pack_data --out infrabench_rerun_data.tar
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile

import pandas as pd

from evaluation.rerun import inputs as I

REPO = I.REPO


def main(out: str, allow_incomplete: bool = False):
    split = pd.read_parquet(I.SPLIT)
    idx = I._tile_index()
    scenes = set(pd.read_csv(I.SCENES).dropna(subset=["s2_item"]).asset_id)
    missing_extra = [a for a in split.asset_id if not (I.EXTRA_DIR / f"{a}.npy").exists()]
    missing_scene = [a for a in split.asset_id if a not in scenes]
    print(f"{len(split):,} tiles; without extra bands {len(missing_extra):,}; without scene {len(missing_scene):,}")
    if (missing_extra or missing_scene) and not allow_incomplete:
        raise SystemExit("incomplete: finish the overnight job first, or pass --allow-incomplete")

    with tarfile.open(out, "w") as tar:
        def add(path):
            tar.add(path, arcname=str(path.relative_to(REPO)).replace("\\", "/"))
        for f in [I.SPLIT, I.SCENES, REPO / "data" / "label_review" / "label_status_v1.csv",
                  REPO / "private" / "excluded_tiles.csv"]:
            if f.exists():
                add(f)
        for (region, sector), g in split.groupby(["region", "sector"]):
            d = I.CURATED / f"dataset_{region}_{sector}_v1"
            want = set(g.asset_id)
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            m["records"] = [r for r in m["records"] if r["asset_id"] in want]
            blob = json.dumps(m).encode("utf-8")
            info = tarfile.TarInfo(str((d / "manifest.json").relative_to(REPO)).replace("\\", "/"))
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
            for a in g.asset_id:
                add(idx[a])
        for p in sorted(I.EXTRA_DIR.glob("*.npy")):
            add(p)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="infrabench_rerun_data.tar")
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args()
    main(a.out, a.allow_incomplete)
