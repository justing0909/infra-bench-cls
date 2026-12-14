"""Summarise the recovered Sentinel-1/2 scene dates (reviewer comment R2#18).

Reads scene_dates.csv (written by recover_scene_dates.py) and writes
SUMMARY.md next to it: acquisition window, cloud cover and processing
baseline per region, and the Sentinel-1 to Sentinel-2 gap from the
1-in-30 Sentinel-1 sample.

    python -m evaluation.analysis.imagery_dates.summarize
"""
from pathlib import Path

import pandas as pd

from evaluation.analysis.imagery_dates.recover_scene_dates import s1_sampled

HERE = Path(__file__).resolve().parent
EXCLUDED = HERE.parents[2] / "private" / "excluded_tiles.csv"


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        rows.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(rows)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def load() -> pd.DataFrame:
    d = pd.read_csv(HERE / "scene_dates.csv", parse_dates=["s2_date", "s1_date"])
    if EXCLUDED.exists():
        d = d[~d.asset_id.isin(pd.read_csv(EXCLUDED).asset_id)]
    return d


def region_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, g in [*sorted(d.groupby("region")), ("all", d)]:
        q = g.s2_date.quantile([0.05, 0.5, 0.95])
        rows.append({
            "region": region,
            "tiles": len(g),
            "earliest": g.s2_date.min().date(),
            "5th pct": q[0.05].date(),
            "median": q[0.5].date(),
            "95th pct": q[0.95].date(),
            "latest": g.s2_date.max().date(),
            "cloud = 0%": _pct((g.s2_cloud == 0).mean()),
            "cloud median %": f"{g.s2_cloud.median():.2f}",
            "cloud max %": f"{g.s2_cloud.max():.1f}",
            "baseline >= 4": _pct((g.s2_baseline >= 4).mean()),
        })
    return pd.DataFrame(rows)


def year_table(d: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(d.region, d.s2_date.dt.year, margins=True, margins_name="all")
    t.columns = [str(c) for c in t.columns]
    return t.reset_index()


def s1_gap(d: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    # an early run dated Sentinel-1 for every Africa tile; keep only the fixed
    # 1-in-30 sample so no region is over-weighted
    d = d[d.asset_id.map(s1_sampled)]
    s = d[d.s1_date.notna()].copy()
    n_sampled = len(d)
    s["gap_days"] = (s.s1_date - s.s2_date).dt.days
    rows = []
    for region, g in [*sorted(s.groupby("region")), ("all", s)]:
        a = g.gap_days.abs()
        rows.append({
            "region": region,
            "sampled tiles": len(g),
            "S1 after S2": _pct((g.gap_days > 0).mean()),
            "median abs. gap (days)": int(a.median()),
            "within 30 days": _pct((a <= 30).mean()),
            "within 1 year": _pct((a <= 365).mean()),
            "max abs. gap (days)": int(a.max()),
        })
    return pd.DataFrame(rows), len(s), n_sampled


def main() -> None:
    d = load()
    gap, n_s1, n_sampled = s1_gap(d)
    n_unverified = n_sampled - n_s1
    rank = d.s2_rank.value_counts().sort_index()
    text = f"""# Imagery dates (R2#18)

Recovered by `recover_scene_dates.py`: for each of the {len(d):,} tiles
(cable landing stations excluded), the curation search was re-run on the
Planetary Computer and the candidate whose B04 pixels exactly match the
stored tile was kept. All {int(d.s2_verified.sum()):,} Sentinel-2 scenes were
pixel-verified; {rank.get(0, 0):,} were the search's first candidate and
{len(d) - rank.get(0, 0):,} a later one (reprocessed duplicates of the same
acquisition, or a re-ranked candidate).

Sentinel-2 is L2A from the Planetary Computer. The curation search took the
least cloudy scene, newest first among ties, so most tiles are cloud-free
and recent.

## Sentinel-2 acquisition window and cloud cover

{_md(region_table(d))}

## Sentinel-2 scenes by year

{_md(year_table(d))}

## Sentinel-1 timing relative to Sentinel-2

Sentinel-1 RTC was taken as the newest scene, not matched to the
Sentinel-2 date. Checked on a 1-in-30 sample: {n_sampled:,} tiles,
{n_s1:,} matched to a scene ({n_unverified} could not be pixel-verified
among the newest 12 candidates and are left out).

{_md(gap)}
"""
    (HERE / "SUMMARY.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
