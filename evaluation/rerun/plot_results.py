"""
plot_results.py
---------------
Quick-look figures for the rerun (not the paper's final figures).

    python -m evaluation.rerun.plot_results

Reads results/tables/all_runs.csv (written by summarize.py) and writes
results/figures/{1_tracks,2_label_efficiency,3_hemisphere,4_per_class}.png.
Colours follow the model, the same in every figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .summarize import NAMES, OUT as TABLES, SHORT

HERE = Path(__file__).resolve().parent
FIG = HERE / "results" / "figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NATIVE, RGB = "#257de0", "#f47230"                       # categorical slots 1, 2
MODEL_COLOR = {"olmoearth": "#257de0", "dinov3": "#f47230", "satlas_s2": "#00b894", "prithvi": "#f2a600",
               "croma": "#ee7fac", "satlas_s1": "#008a17", "alphaearth": "#6a4ce2",
               "vitl_scratch": "#9c9c9c", "rn50_scratch": "#666666"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 130})


def tracks(d: pd.DataFrame) -> None:
    """four panels, each sorted best-first: FT native, FT RGB, LP native, LP RGB."""
    full = d[(d.design == "main") & (d.fraction == 1.0)]
    g = full.groupby(["model", "track", "mode"]).f1.agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    panels = [("ft", "native", "Fine-tuning, own inputs"), ("ft", "rgb", "Fine-tuning, RGB only"),
              ("lp", "native", "Linear probe, own inputs"), ("lp", "rgb", "Linear probe, RGB only")]
    for ax, (mode, track, title) in zip(axes.flat, panels):
        s = g[(g["mode"] == mode) & (g.track == track)].sort_values("mean")
        y = np.arange(len(s))
        color = NATIVE if track == "native" else RGB
        ax.barh(y, s["mean"], height=0.62, color=color, edgecolor="white", linewidth=1)
        ax.errorbar(s["mean"], y, xerr=s["std"].fillna(0), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        for yi, (mval, sd) in enumerate(zip(s["mean"], s["std"].fillna(0))):
            ax.annotate(f"{mval:.3f}", (mval + sd, yi), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        ax.set_yticks(y, [NAMES[m] + ("*" if m == "dinov3" and track == "rgb" else "") for m in s.model])
        ax.set_xlim(0, 0.75)
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        ax.grid(axis="y", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("Test macro-F1 (mean ± SD, 3 seeds)")
    fig.suptitle("Each panel sorted best-first.  * DINOv3's native input is RGB, so both its tracks are the same runs. "
                 "AlphaEarth is embeddings: LP on its own inputs only.", x=0.01, ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "1_tracks.png")
    plt.close(fig)


def label_efficiency(d: pd.DataFrame) -> None:
    nat = d[(d.design == "main") & (d.track == "native")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, mode, title in zip(axes, ("ft", "lp"), ("Fine-tuning", "Linear probe")):
        g = nat[nat["mode"] == mode].groupby(["model", "fraction"]).f1.agg(["mean", "std"]).reset_index()
        ends = []
        for m, c in MODEL_COLOR.items():
            s = g[g.model == m].sort_values("fraction")
            if s.empty:
                continue
            x = s.fraction * 100
            dashed = m.endswith("scratch")
            ax.fill_between(x, s["mean"] - s["std"], s["mean"] + s["std"], color=c, alpha=0.12, linewidth=0)
            ax.plot(x, s["mean"], color=c, lw=2, ls="--" if dashed else "-", marker="o", ms=4)
            ends.append([s["mean"].iloc[-1], NAMES[m], c])
        ends.sort()
        for i in range(1, len(ends)):                  # nudge end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.022)
        for yv, name, c in ends:
            ax.annotate(name, (100, yv), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)
            ax.plot([101.5], [yv], marker="s", ms=5, color=c, clip_on=False)
        ax.set_xticks([10, 30, 50, 70, 100], ["10%", "30%", "50%", "70%", "100%"])
        ax.set_xlim(5, 100)
        ax.set_ylim(0, 0.7)
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        ax.set_xlabel("Share of training labels")
    axes[0].set_ylabel("Test macro-F1 (band = ± SD)")
    fig.suptitle("Label efficiency, native inputs (dashed = random-init baselines)",
                 x=0.01, ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout(w_pad=9)
    fig.savefig(FIG / "2_label_efficiency.png")
    plt.close(fig)


def hemisphere(d: pd.DataFrame) -> None:
    h = d[d.design == "hemisphere"].sort_values("f1")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(h))
    ax.hlines(y, h.ood_f1, h.f1, color="#bdbdbd", lw=2.5)
    ax.scatter(h.f1, y, s=60, color=NATIVE, zorder=3, label="West test (in-distribution)", edgecolor="white")
    ax.scatter(h.ood_f1, y, s=60, color=RGB, zorder=3, label="East (out of distribution)", edgecolor="white")
    for yi, (w, e) in enumerate(zip(h.f1, h.ood_f1)):
        ax.annotate(f"{e - w:+.2f}", (max(w, e), yi), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2)
    ax.set_yticks(y, [NAMES[m] + (" (LP)" if mo == "lp" else "") for m, mo in zip(h.model, h["mode"])])
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("Test macro-F1 (seed 314)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Train West, test East: every model drops", loc="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "3_hemisphere.png")
    plt.close(fig)


def per_class(d: pd.DataFrame) -> None:
    full = d[(d.design == "main") & (d.fraction == 1.0) & (d.track == "native") & (d["mode"] == "ft")]
    models = full.groupby("model").f1.mean().sort_values(ascending=False).index.tolist()
    cols = [f"pc_{c}" for c in SHORT]
    mat = full.groupby("model")[cols].mean().loc[models].to_numpy()
    order = np.argsort(-np.nanmean(mat, axis=0))
    mat = mat[:, order]
    test_n = test_assets().label.value_counts()
    labels = [f"{list(SHORT.values())[i]} (n={test_n.get(list(SHORT)[i], 0)})" for i in order]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="Test F1")
    ax.set_title("Per-class F1, fine-tuned on native inputs (classes sorted easiest → hardest; n = test tiles)",
                 loc="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "4_per_class.png")
    plt.close(fig)



FM_NATIVE = ["olmoearth", "dinov3", "satlas_s2", "prithvi", "croma", "satlas_s1"]
REGIONS = {"africa": "Africa", "asia": "Asia", "australia-oceania": "Oceania", "central-america": "C. America",
           "europe": "Europe", "north-america": "N. America", "south-america": "S. America"}
FOOTPRINTS = HERE.parents[1] / "data" / "asset_footprints" / "asset_footprint_share_v1.csv"


def test_assets() -> pd.DataFrame:
    from . import data as D
    a = D.asset_table()
    return a[a.asset_id.isin(D.splits(a)["test"])]


def predictions(model: str, track: str = "native", mode: str = "ft") -> pd.DataFrame:
    """test predictions of the 3 full-label seeds, stacked, with region and sector."""
    from .summarize import RUNS
    parts = []
    for f in RUNS.glob(f"{model}__{track}__{mode}__main__f1__sub0__seed*/predictions_test.csv"):
        p = pd.read_csv(f, usecols=["asset_id", "true", "pred"])
        p["seed"] = f.parent.name.rsplit("seed", 1)[1]
        parts.append(p)
    t = test_assets()[["asset_id", "region", "sector"]]
    return pd.concat(parts).merge(t, on="asset_id")


def _macro_f1(g: pd.DataFrame) -> float:
    from sklearn.metrics import f1_score
    classes = sorted(g.true.unique())
    return f1_score(g.true, g.pred, labels=classes, average="macro", zero_division=0)


def _heat(ax, mat, rows, cols, vmax=1.0):
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def breakdowns(d: pd.DataFrame) -> None:
    """macro-F1 by region and by sector, fine-tuned on own inputs, mean over 3 seeds."""
    full = d[(d.design == "main") & (d.fraction == 1.0) & (d.track == "native") & (d["mode"] == "ft")]
    models = full.groupby("model").f1.mean().sort_values(ascending=False).index.tolist()
    t = test_assets()
    for key, names, fname, title in (
            ("region", REGIONS, "5_by_region.png", "Macro-F1 by region"),
            ("sector", {"energy": "energy", "transport": "transport", "water": "water", "telecom": "telecom"},
             "6_by_sector.png", "Macro-F1 within each sector")):
        cols = list(names)
        mat = np.full((len(models), len(cols)), np.nan)
        for i, m in enumerate(models):
            p = predictions(m)
            for j, c in enumerate(cols):
                g = p[p[key] == c]
                if len(g):
                    mat[i, j] = np.mean([_macro_f1(s) for _, s in g.groupby("seed")])
        n = t[key].value_counts()
        ncls = t.groupby(key).label.nunique()
        labels = [f"{names[c]}\n(n={n.get(c, 0)}, {ncls.get(c, 0)} cl.)" for c in cols]
        fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 4, 4.6))
        im = _heat(ax, mat, [NAMES[m] for m in models], labels)
        ax.set_xticklabels(labels, rotation=0, ha="center")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="macro-F1")
        sub = ("macro-F1 over the classes present there; regions hold different class mixes, so read across models"
               if key == "region" else "scored on that sector's test tiles, over its own classes; telecom is one class "
               "(data centres), so its value is that class's F1")
        ax.set_title(f"{title}, fine-tuned on own inputs, mean of 3 seeds", loc="left", color=INK, fontweight="bold")
        fig.text(0.01, 0.01, sub, color=INK2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(FIG / fname)
        plt.close(fig)


def footprint(d: pd.DataFrame) -> None:
    """does the asset's share of the tile matter? hit rate = share of the 6 FMs x 3 seeds that got a tile right."""
    s = pd.read_csv(FOOTPRINTS, usecols=["asset_id", "status", "tile_share"])
    hits = []
    for m in FM_NATIVE:
        p = predictions(m)
        hits.append(p.assign(hit=(p.true == p.pred).astype(float))[["asset_id", "true", "hit"]])
    h = pd.concat(hits).groupby(["asset_id", "true"]).hit.mean().reset_index().merge(s, on="asset_id")
    poly = h[h.status == "polygon"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    cls = poly.groupby("true").agg(share=("tile_share", "median"), hit=("hit", "mean"), n=("hit", "size"))
    pts = h.groupby("true").hit.mean()
    for c, r in cls.iterrows():
        ax.scatter(max(r.share, 1e-4), r.hit, s=20 + 2 * np.sqrt(r.n) * 6, color=NATIVE, alpha=0.85,
                   edgecolor="white", zorder=3)
        ax.annotate(f"{SHORT[c]} ({int(r.n)})", (max(r.share, 1e-4), r.hit), xytext=(6, 3),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(5e-5, 2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Median share of the tile covered by the asset (log)")
    ax.set_ylabel("Hit rate (6 FMs × 3 seeds)")
    ax.set_title("Per class: big footprints help, but not alone", loc="left", color=INK, fontweight="bold")
    ax = axes[1]
    rows = []
    for c, g in poly.groupby("true"):
        if len(g) < 20:
            continue
        med = g.tile_share.median()
        rows.append((SHORT[c], g[g.tile_share <= med].hit.mean(), g[g.tile_share > med].hit.mean(), len(g)))
    rows.sort(key=lambda r: r[2] - r[1])
    y = np.arange(len(rows))
    small = [r[1] for r in rows]; big = [r[2] for r in rows]
    ax.hlines(y, small, big, color="#bdbdbd", lw=2.5)
    ax.scatter(small, y, s=55, color=RGB, zorder=3, label="Smaller half of footprints", edgecolor="white")
    ax.scatter(big, y, s=55, color=NATIVE, zorder=3, label="Larger half", edgecolor="white")
    for yi, (sm, bg) in enumerate(zip(small, big)):
        ax.annotate(f"{bg - sm:+.2f}", (max(sm, bg), yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [f"{r[0]} (n={r[3]})" for r in rows])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Hit rate")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.11), ncol=2, fontsize=8.5)
    ax.set_title("Within each class: larger vs smaller footprints", loc="left", color=INK, fontweight="bold", pad=22)
    fig.text(0.01, 0.01, "Test tiles whose asset is an OSM polygon (assets mapped as a point have no area). "
             "Footprint = the polygon clipped to the 600 m tile. Classes with < 20 polygon tiles left out on the right.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "7_footprint.png")
    plt.close(fig)



def confusion(d: pd.DataFrame) -> None:
    """row-normalised confusion matrix, pooled over the 6 FMs x 3 seeds (native, FT)."""
    p = pd.concat([predictions(m) for m in FM_NATIVE])
    classes = sorted(SHORT, key=lambda c: list(SHORT).index(c))
    cm = pd.crosstab(p.true, p.pred).reindex(index=classes, columns=classes, fill_value=0).to_numpy(float)
    n_true = test_assets().label.value_counts()
    cm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(classes)), [SHORT[c] for c in classes], rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), [f"{SHORT[c]} (n={n_true.get(c, 0)})" for c in classes])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (n = test tiles)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of the true class")
    ax.set_title("Confusion, fine-tuned on own inputs, pooled over 6 FMs × 3 seeds\n(rows sum to 1; diagonal = recall)",
                 loc="left", color=INK, fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "8_confusion.png")
    plt.close(fig)


def gains(d: pd.DataFrame) -> None:
    """(a) own inputs vs RGB-only, per model; (b) on RGB, each model vs ViT-L pretrained on ImageNet."""
    full = d[(d.design == "main") & (d.fraction == 1.0)]
    g = full.groupby(["model", "track", "mode"]).f1.agg(["mean", "std"])

    def diff(a, b):
        if a not in g.index or b not in g.index:
            return np.nan, np.nan
        return g.loc[a, "mean"] - g.loc[b, "mean"], np.hypot(g.loc[a, "std"], g.loc[b, "std"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    panels = [
        (axes[0], ["olmoearth", "satlas_s2", "croma", "prithvi", "rn50_scratch", "vitl_scratch"],
         lambda m, mode: diff((m, "native", mode), (m, "rgb", mode)),
         "Gain from own inputs over RGB-only", "Own-input F1 − RGB-only F1", (-0.1, 0.32)),
        (axes[1], ["dinov3", "satlas_s2", "prithvi", "olmoearth", "croma", "rn50_imagenet", "rn50_scratch", "vitl_scratch"],
         lambda m, mode: diff((m, "rgb", mode), ("vitl_imagenet", "rgb", mode)),
         "RGB inputs: gain over ViT-L (ImageNet)", "RGB F1 − ViT-L ImageNet RGB F1", (-0.42, 0.32)),
    ]
    for ax, models, fn, title, xlabel, xlim in panels:
        y = np.arange(len(models))[::-1]
        for off, mode, color, label in ((0.2, "ft", NATIVE, "Fine-tuning"), (-0.2, "lp", RGB, "Linear probe")):
            vals = [fn(m, mode) for m in models]
            mean = [v[0] for v in vals]; sd = [v[1] for v in vals]
            ax.barh(y + off, mean, height=0.38, color=color, label=label, edgecolor="white", linewidth=1)
            ax.errorbar(mean, y + off, xerr=np.nan_to_num(sd), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
            for yi, mv, sv in zip(y + off, mean, np.nan_to_num(sd)):
                if not np.isnan(mv):
                    end = mv + sv if mv >= 0 else mv - sv
                    ax.annotate(f"{mv:+.2f}", (end, yi), xytext=(4 if mv >= 0 else -4, 0), textcoords="offset points",
                                ha="left" if mv >= 0 else "right", va="center", fontsize=7.5, color=INK2)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, [NAMES[m] for m in models])
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel + "  (± combined SD)")
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.text(0.01, 0.01,
             "Left: all models see the same 10 m pixels; own inputs add bands and each model's own scaling.\n"
             "Right: DINOv3 is web-image pretraining, not EO; the other FMs are EO-pretrained. "
             "Random-init ViT-L results will change with the DeiT-recipe rerun.",
             color=INK2, fontsize=8.3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "9_gains.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(TABLES / "all_runs.csv")
    d = d.drop_duplicates(subset=["model", "track", "mode", "design", "fraction", "sub", "seed"])
    tracks(d)
    label_efficiency(d)
    hemisphere(d)
    per_class(d)
    breakdowns(d)
    footprint(d)
    confusion(d)
    gains(d)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
