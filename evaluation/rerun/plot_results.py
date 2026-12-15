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
    full = d[(d.design == "main") & (d.fraction == 1.0)]
    g = full.groupby(["model", "track", "mode"]).f1.agg(["mean", "std"]).reset_index()
    order = (g[(g.track == "native") & (g["mode"] == "ft")].sort_values("mean").model.tolist())
    rgb_only = [m for m in ("rn50_imagenet", "vitl_imagenet") if m not in order]
    order = rgb_only[::-1] + order
    order = [m for m in order if m != "alphaearth"] + (["alphaearth"] if "alphaearth" in g.model.values else [])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, mode, title in zip(axes, ("ft", "lp"), ("Fine-tuning", "Linear probe")):
        y = np.arange(len(order))
        for off, track, color, label in ((0.19, "native", NATIVE, "Own inputs (native)"), (-0.19, "rgb", RGB, "RGB only")):
            vals = [g[(g.model == m) & (g.track == track) & (g["mode"] == mode)] for m in order]
            mean = [v["mean"].iloc[0] if len(v) else np.nan for v in vals]
            sd = [v["std"].iloc[0] if len(v) else np.nan for v in vals]
            ax.barh(y + off, mean, height=0.36, color=color, label=label, edgecolor="white", linewidth=1)
            ax.errorbar(mean, y + off, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        ax.set_yticks(y, [NAMES[m] for m in order])
        ax.set_xlim(0, 0.72)
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        ax.set_xlabel("Test macro-F1 (mean ± SD, 3 seeds)")
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=2)
    fig.suptitle("Native vs RGB-only inputs (DINOv3 is RGB natively; AlphaEarth is embeddings, LP only)",
                 x=0.01, ha="left", color=INK2, fontsize=9.5)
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
    labels = [list(SHORT.values())[i] for i in order]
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
    ax.set_title("Per-class F1, fine-tuned on native inputs (classes sorted easiest → hardest)",
                 loc="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "4_per_class.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(TABLES / "all_runs.csv")
    d = d.drop_duplicates(subset=["model", "track", "mode", "design", "fraction", "sub", "seed"])
    tracks(d)
    label_efficiency(d)
    hemisphere(d)
    per_class(d)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
