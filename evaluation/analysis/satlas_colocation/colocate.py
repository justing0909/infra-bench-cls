"""
colocate.py
-----------
Spatial co-location audit for reviewer comment R2#3 (pretraining
contamination): how many InfraBench assets in the four classes SatlasPretrain
supervised on Sentinel-2 sit on a same-category SatlasPretrain label?

SatlasPretrain's labels carry no OSM ids, so this is co-location, not an id
join; both sources are OSM-derived, so a co-located label stands in for the
same OSM object.

Match rule (decided 2026-12-13):
  - distance from the InfraBench asset point to the Satlas polygon (0 if the
    point is inside), headline threshold 500 m, sensitivity at 250 and 1000 m;
  - tile variant: a Satlas polygon intersects the asset's 600 m InfraBench tile;
  - primary mapping is strict 1:1 by category; a secondary "cross" match lets
    solar farms and power plants match either power_plant or solar_farm.

Inputs: the parquet chunks from extract_labels.py and, if present, the split
lists from fetch_splits.py, all in --labels.

    python evaluation/analysis/satlas_colocation/colocate.py \
        --labels data/results/satlas_colocation --out evaluation/analysis/satlas_colocation/results
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_labels import ZOOM, load  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ASSETS = REPO / "data" / "spatial_split" / "asset_id_to_split_v1.parquet"

PRIMARY = {"energy.generation.solar_farm": ("solar_farm",),
           "energy.generation.power_plant": ("power_plant",),
           "transport.airport": ("airport",),
           "water.wastewater.plant": ("wastewater_plant",)}
CROSS = {"energy.generation.solar_farm": ("solar_farm", "power_plant"),
         "energy.generation.power_plant": ("power_plant", "solar_farm")}
THRESHOLDS = (250, 500, 1000)
HEADLINE = 500
TILE_M = 600
R = 6371008.8


def lonlat_to_tile(lon, lat):
    n = 2 ** ZOOM
    x = ((np.asarray(lon) + 180) / 360 * n).astype(int)
    lr = np.radians(np.asarray(lat))
    y = ((1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2 * n).astype(int)
    return x, y


def _local(geom, lon0, lat0):
    """lon/lat geometry -> metres in a local equirectangular frame at the asset
    (error well under 1% within a few km, which is all the matching needs)."""
    k = math.cos(math.radians(lat0))
    return shapely.transform(geom, lambda c: np.column_stack(
        [np.radians(c[:, 0] - lon0) * R * k, np.radians(c[:, 1] - lat0) * R]))


def match(assets: pd.DataFrame, feats: pd.DataFrame, cats: dict) -> pd.DataFrame:
    """per asset: nearest distance (m) to any polygon of its mapped categories
    within 1.5 km (NaN if none), and whether one intersects its 600 m tile."""
    polys = feats.assign(geom=shapely.from_wkb(feats.wkb.values))
    trees = {c: (g.geom.values, shapely.STRtree(g.geom.values)) for c, g in polys.groupby("category")}
    reach = 1500
    out = []
    for a in assets.itertuples():
        dlat = math.degrees(reach / R)
        dlon = dlat / max(math.cos(math.radians(a.lat)), 1e-6)
        q = box(a.lon - dlon, a.lat - dlat, a.lon + dlon, a.lat + dlat)
        cand = []
        for c in cats[a.asset_type]:
            if c in trees:
                geoms, tree = trees[c]
                cand += list(geoms[tree.query(q)])
        dist, in_tile = np.nan, False
        if cand:
            local = [_local(g, a.lon, a.lat) for g in cand]
            dist = min(shapely.distance(Point(0, 0), g) for g in local)
            half = TILE_M / 2
            in_tile = any(g.intersects(box(-half, -half, half, half)) for g in local)
        out.append((a.asset_id, dist, in_tile))
    return pd.DataFrame(out, columns=["asset_id", "dist_m", "in_tile"]).set_index("asset_id")


def per_asset(labels: Path, assets: Path = ASSETS) -> pd.DataFrame:
    feats, annotated = load(labels)
    feats = feats[feats.geom_type == "polygon"]
    a = pd.read_csv(assets) if assets.suffix == ".csv" else pd.read_parquet(assets)
    a = a[a.asset_type.isin(PRIMARY)].copy()
    a["tx"], a["ty"] = lonlat_to_tile(a.lon, a.lat)
    a["category"] = a.asset_type.map(lambda t: PRIMARY[t][0])
    ann = annotated.merge(a[["category", "tx", "ty"]].drop_duplicates())   # only the asset tiles, not all ~2M
    ann = set(map(tuple, ann[["category", "tx", "ty"]].values))
    a["tile_annotated"] = [(c, x, y) in ann for c, x, y in zip(a.category, a.tx, a.ty)]
    split = {}
    for name in ("train", "test"):
        f = labels / f"{name}_lowres.json"
        if f.exists():
            split.update({tuple(t): name for t in json.loads(f.read_text())})
    a["satlas_split"] = [split.get((x, y), "none" if split else "unknown") for x, y in zip(a.tx, a.ty)]
    p = match(a, feats, PRIMARY)
    a["dist_m"] = a.asset_id.map(p.dist_m)
    a["in_tile"] = a.asset_id.map(p.in_tile)
    c = match(a[a.asset_type.isin(CROSS)], feats, CROSS)
    a["cross_dist_m"] = a.asset_id.map(c.dist_m)
    a["cross_in_tile"] = a.asset_id.map(c.in_tile)
    for t in THRESHOLDS:
        a[f"match_{t}m"] = a.dist_m <= t
        a[f"cross_match_{t}m"] = a.cross_dist_m <= t
    return a


def summarise(a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rules = [(f"{t}m", f"match_{t}m", f"cross_match_{t}m") for t in THRESHOLDS] + [("tile600m", "in_tile", "cross_in_tile")]
    for cls, g0 in a.groupby("asset_type"):
        for split in ("all", "train", "val", "test"):
            g = g0 if split == "all" else g0[g0.split == split]
            for rule, col, ccol in rules:
                for mapping, c in (("primary", col), ("cross", ccol)):
                    if mapping == "cross" and cls not in CROSS:
                        continue
                    m = g[c].eq(True)
                    ann = g.tile_annotated
                    rows.append({"asset_type": cls, "split": split, "rule": rule, "mapping": mapping,
                                 "n_assets": len(g), "n_matched": int(m.sum()),
                                 "share": m.mean() if len(g) else np.nan,
                                 "n_in_annotated_tiles": int(ann.sum()),
                                 "share_of_annotated": m[ann].mean() if ann.any() else np.nan,
                                 "n_matched_in_satlas_train_tiles": int((m & (g.satlas_split == "train")).sum())})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    """a small markdown table without pulling in tabulate."""
    head = "| | " + " | ".join(map(str, df.columns)) + " |\n|---" + "|---" * len(df.columns) + "|\n"
    return head + "\n".join("| " + str(i) + " | " + " | ".join(map(str, r)) + " |" for i, r in zip(df.index, df.values))


def markdown(s: pd.DataFrame, a: pd.DataFrame, note: str) -> str:
    h = s[(s.rule == f"{HEADLINE}m") & (s.mapping == "primary")]
    piv = h.pivot(index="asset_type", columns="split", values="share")[["all", "train", "val", "test"]]
    n = h[h.split == "all"].set_index("asset_type")[["n_assets", "n_matched", "n_in_annotated_tiles", "share_of_annotated"]]
    sens = s[(s.split == "all") & (s.mapping == "primary")].pivot(index="asset_type", columns="rule", values="share")
    cross = s[(s.split == "all") & (s.mapping == "cross") & (s.rule == f"{HEADLINE}m")].set_index("asset_type")["share"]
    pct = lambda d: d.map(lambda v: f"{v:.1%}" if pd.notna(v) else "–")
    tot = a.match_500m.sum()
    # tables built outside the f-string: the Hopper env is Python 3.11, which
    # rejects quotes nested inside f-string expressions
    sens_md = _md(pct(sens[[str(t) + "m" for t in THRESHOLDS] + ["tile600m"]]))
    n_rows = "\n".join(
        "| {} | {:,} | {:,} | {:,} | {} |".format(
            k, int(r.n_assets), int(r.n_matched), int(r.n_in_annotated_tiles),
            "–" if pd.isna(r.share_of_annotated) else "{:.1%}".format(r.share_of_annotated))
        for k, r in n.iterrows())
    cross_txt = ", ".join("{} {:.1%}".format(k, v) for k, v in cross.items())
    return f"""# SatlasPretrain co-location audit (R2#3)

{note}

Of the {len(a):,} InfraBench assets in the four classes SatlasPretrain supervised on
Sentinel-2, **{tot:,} ({tot / len(a):.1%})** lie within {HEADLINE} m of a same-category
SatlasPretrain static label (distance from the asset point to the label polygon).

## Headline: share matched within {HEADLINE} m, strict 1:1 mapping

{_md(pct(piv))}

| | assets | matched | in Satlas-annotated tiles | share of those matched |
|---|---|---|---|---|
{n_rows}

## Sensitivity (all splits)

{sens_md}

Cross mapping at {HEADLINE} m (solar farms and power plants may match either
`solar_farm` or `power_plant`): {cross_txt}.

## Caveats

- SatlasPretrain's labels were built from OSM around 2022-23. Assets added to OSM
  later cannot match, so the share is a lower bound on overlap with today's OSM
  but the right measure of what the pretrained model could have seen.
- Satlas labels a category only in tiles where it is annotated ("valid" tiles);
  an asset in a tile not annotated for its category cannot match. The
  `share_of_annotated` column restricts the denominator to annotated tiles.
- SatlasPretrain's labels carry no OSM ids, so co-location stands in for OSM
  identity. Both sources are OSM-derived, so a same-category label within
  {HEADLINE} m is almost always the same object, but a neighbouring facility of the
  same type can also match.
- A co-located label shows the object was in Satlas's label set; it was used for
  pretraining only if its tile is in Satlas's low-res train split
  (`n_matched_in_satlas_train_tiles` in `summary.csv`).
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--assets", type=Path, default=ASSETS, help="asset table (parquet or csv) with asset_id, asset_type, lat, lon, split")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = per_asset(args.labels, args.assets)
    s = summarise(a)
    a.drop(columns=[]).to_csv(args.out / "per_asset.csv", index=False)
    s.to_csv(args.out / "summary.csv", index=False)
    (args.out / "SUMMARY.md").write_text(markdown(s, a, args.note), encoding="utf-8")
    print((args.out / "SUMMARY.md").read_text(encoding="utf-8"))
