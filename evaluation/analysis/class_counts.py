"""
class_counts.py
---------------
Class counts by split and by continent (reviewer comment R2#19), from the
benchmark split file. Writes two versions, because the class scheme for the
revision is still open:

  class_counts_13class.*   the 13 classes as released
  class_counts_11class.*   transmission, distribution and untyped
                           ("distribution.other") substations merged into one
                           substation class

Each version is a CSV (class x continent x split, long form) and a markdown
table (classes as rows; continents, then splits, then total as columns).
Excluded tiles (private/excluded_tiles.csv) are dropped when the list exists.

    python evaluation/analysis/class_counts.py
"""

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SPLIT = REPO / "data" / "spatial_split" / "asset_id_to_split_v1.parquet"
EXCLUDED = REPO / "private" / "excluded_tiles.csv"
OUT = Path(__file__).resolve().parent / "tables"
SUBSTATIONS = {"energy.distribution.other", "energy.distribution.substation", "energy.transmission.substation"}
REGIONS = ["africa", "asia", "australia-oceania", "central-america", "europe", "north-america", "south-america"]
SPLITS = ["train", "val", "test"]


def wide(s: pd.DataFrame) -> pd.DataFrame:
    by_region = pd.crosstab(s.asset_type, s.region).reindex(columns=REGIONS, fill_value=0)
    by_split = pd.crosstab(s.asset_type, s.split).reindex(columns=SPLITS, fill_value=0)
    t = pd.concat([by_region, by_split], axis=1)
    t["total"] = by_split.sum(axis=1)
    t.loc["total"] = t.sum()
    return t


def markdown(t: pd.DataFrame) -> str:
    cols = ["class"] + list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for k, r in t.iterrows():
        cells = [f"**{k}**" if k == "total" else k] + [f"{int(v):,}" for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    s = pd.read_parquet(SPLIT)
    if EXCLUDED.exists():
        s = s[~s.asset_id.isin(pd.read_csv(EXCLUDED).asset_id)]
    OUT.mkdir(exist_ok=True)
    merged = s.assign(asset_type=s.asset_type.where(~s.asset_type.isin(SUBSTATIONS), "energy.substation"))
    for name, df in [("13class", s), ("11class", merged)]:
        df.groupby(["asset_type", "region", "split"]).size().rename("n").reset_index() \
          .to_csv(OUT / f"class_counts_{name}.csv", index=False)
        t = wide(df)
        (OUT / f"class_counts_{name}.md").write_text(markdown(t), encoding="utf-8")
        print(f"{name}: {len(df):,} assets\n{t.to_string()}\n")


if __name__ == "__main__":
    main()
