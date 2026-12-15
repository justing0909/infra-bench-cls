"""
summarize.py
------------
Turn the rerun's per-run metrics.json files into the paper's result tables.

    python -m evaluation.rerun.summarize

Reads evaluation/rerun/results/infrabench_rerun_results/<run>/metrics.json and
writes evaluation/rerun/results/tables/*.{csv,md}:

  main          test macro-F1 and accuracy, mean +- SD over 3 seeds, for each
                model x track (native, RGB) x mode (LP, FT); full labels
  fractions     label-efficiency curve: test macro-F1 at 10/30/50/70/100% of
                the training labels (mean +- SD over 3 subsamples; 100% = seeds)
  hemisphere    train West, test West (in-distribution) and East (out of
                distribution); also macro-F1 without wind farms and ports, which
                have too few West tiles to score reliably
  per_class     test F1 per class, native track, mean over seeds

DINOv3's native input is already RGB, so its RGB rows reuse the native runs
(marked *). AlphaEarth is embeddings only: native LP, no RGB, no FT.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "infrabench_rerun_results"
OUT = HERE / "results" / "tables"

NAMES = {"satlas_s2": "Satlas S2", "satlas_s1": "Satlas S1", "prithvi": "Prithvi-EO-2.0",
         "croma": "CROMA", "olmoearth": "OlmoEarth", "dinov3": "DINOv3", "alphaearth": "AlphaEarth",
         "vitl_imagenet": "ViT-L (ImageNet)", "vitl_scratch": "ViT-L (random init)",
         "rn50_imagenet": "ResNet-50 (ImageNet)", "rn50_scratch": "ResNet-50 (random init)"}
ORDER = list(NAMES)
SHORT = {"energy.generation.power_plant": "power plant", "energy.generation.solar_farm": "solar farm",
         "energy.generation.wind_farm": "wind farm", "energy.substation": "substation",
         "telecom.data_center": "data centre", "transport.airport": "airport",
         "transport.port_terminal": "port", "transport.train_station": "train station",
         "water.storage_tank": "storage tank", "water.treatment.plant": "water treatment",
         "water.wastewater.plant": "wastewater"}
UNRELIABLE_OOD = ["energy.generation.wind_farm", "transport.port_terminal"]


def load() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob("*/metrics.json")):
        j = json.loads(f.read_text())
        a = j["args"]
        r = dict(model=a["model"], track=a["track"], mode=a["mode"], design=a["design"],
                 fraction=float(a["fraction"]), sub=a["subsample_seed"], seed=a["seed"],
                 f1=j["test"]["macro_f1"], acc=j["test"]["acc"], best_epoch=j["best_epoch"],
                 **{f"pc_{c}": v for c, v in j["test"]["per_class_f1"].items()})
        if "test_ood" in j:
            r.update(ood_f1=j["test_ood"]["macro_f1"], ood_acc=j["test_ood"]["acc"],
                     **{f"ood_{c}": v for c, v in j["test_ood"]["per_class_f1"].items()})
        rows.append(r)
    d = pd.DataFrame(rows)
    # DINOv3: RGB is its native input, so the RGB rows are the native runs
    dino = d[(d.model == "dinov3") & (d.track == "native") & (d.design == "main") & (d.fraction == 1.0)].copy()
    dino["track"] = "rgb"
    return pd.concat([d, dino], ignore_index=True)


def pm(s: pd.Series, digits: int = 3) -> str:
    if s.empty:
        return "–"
    if len(s) == 1:
        return f"{s.iloc[0]:.{digits}f}"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}"


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def save(df: pd.DataFrame, name: str, note: str = "") -> None:
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.md").write_text((note + "\n\n" if note else "") + md(df) + "\n", encoding="utf-8")


def main_table(d: pd.DataFrame) -> pd.DataFrame:
    full = d[(d.design == "main") & (d.fraction == 1.0)]
    rows = []
    for m in ORDER:
        r = {"model": NAMES[m]}
        for track in ("native", "rgb"):
            for mode in ("lp", "ft"):
                g = full[(full.model == m) & (full.track == track) & (full["mode"] == mode)]
                star = "*" if m == "dinov3" and track == "rgb" and not g.empty else ""
                r[f"{track} {mode.upper()} F1"] = pm(g.f1) + star
                r[f"{track} {mode.upper()} acc"] = pm(g.acc) + star
        rows.append(r)
    return pd.DataFrame(rows)


def fraction_table(d: pd.DataFrame, mode: str) -> pd.DataFrame:
    nat = d[(d.design == "main") & (d.track == "native") & (d["mode"] == mode)]
    rows = []
    for m in ORDER:
        g = nat[nat.model == m]
        if g.empty:
            continue
        r = {"model": NAMES[m]}
        for f in sorted(g.fraction.unique()):
            r[f"{int(round(f * 100))}%"] = pm(g[g.fraction == f].f1)
        rows.append(r)
    return pd.DataFrame(rows)


def hemisphere_table(d: pd.DataFrame) -> pd.DataFrame:
    h = d[d.design == "hemisphere"]
    rows = []
    for m in ORDER:
        g = h[h.model == m]
        if g.empty:
            continue
        r = g.iloc[0]
        ood_cols = [f"ood_{c}" for c in SHORT if c not in UNRELIABLE_OOD and f"ood_{c}" in g]
        ood_reduced = r[ood_cols].dropna().mean()
        rows.append({"model": NAMES[m], "mode": r["mode"].upper(),
                     "West test F1": f"{r.f1:.3f}", "East F1": f"{r.ood_f1:.3f}",
                     "East − West": f"{r.ood_f1 - r.f1:+.3f}",
                     "East F1 (9 classes)": f"{ood_reduced:.3f}",
                     "West test acc": f"{r.acc:.3f}", "East acc": f"{r.ood_acc:.3f}"})
    return pd.DataFrame(rows)


def per_class_table(d: pd.DataFrame, mode: str) -> pd.DataFrame:
    full = d[(d.design == "main") & (d.fraction == 1.0) & (d.track == "native") & (d["mode"] == mode)]
    rows = []
    for m in ORDER:
        g = full[full.model == m]
        if g.empty:
            continue
        r = {"model": NAMES[m]}
        for c, s in SHORT.items():
            col = f"pc_{c}"
            r[s] = f"{g[col].mean():.2f}" if col in g else "–"
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    d.to_csv(OUT / "all_runs.csv", index=False)
    seeds = "mean ± SD over 3 seeds (314, 271, 161); test split, 11 classes, 2,812 tiles."
    save(main_table(d), "main",
         f"Test macro-F1 and accuracy, full training labels; {seeds} "
         "\\* DINOv3's native input is RGB, so its RGB entries are its native runs. "
         "AlphaEarth is precomputed embeddings: linear probe only, no RGB track.")
    for mode in ("ft", "lp"):
        save(fraction_table(d, mode), f"fractions_{mode}",
             f"Label efficiency, native track, {mode.upper()}: test macro-F1 by share of training labels. "
             "10–70%: mean ± SD over 3 stratified subsamples (seed 314); 100%: mean ± SD over 3 seeds.")
        save(per_class_table(d, mode), f"per_class_{mode}",
             f"Test F1 per class, native track, {mode.upper()}, full labels, mean over 3 seeds.")
    save(hemisphere_table(d), "hemisphere",
         "Train on the Western hemisphere (North, Central, South America), early-stop on its validation split; "
         "test on its test split (1,188 tiles) and on all of the East (Europe, Africa, Asia, Oceania; 10,347 tiles). "
         "Native track, full labels, seed 314. '9 classes' leaves out wind farms and ports, which have too few "
         "Western training tiles to score reliably.")
    for name in ("main", "fractions_ft", "fractions_lp", "hemisphere", "per_class_ft"):
        print(f"\n## {name}\n")
        print((OUT / f"{name}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
