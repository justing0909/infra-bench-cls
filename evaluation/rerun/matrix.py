"""
matrix.py
---------
Write the run matrix for the Slurm array (one row = one train.py run).

Experiments (rerun spec, 2026-12-13):
  native      each model at its own interface; LP and FT; full labels; 3 seeds
  rgb         controlled: every S2-capable model and the four baselines on RGB;
              LP and FT; full labels; 3 seeds
  fractions   label-efficiency curve, native track: 10/30/50/70% x 3 independent
              stratified subsamples (seed 314 each); modes set by --fraction-modes
  hemisphere  train West, test West + East; native, FT, full labels, seed 314

The scope of the label-efficiency curve and which models it covers are still
open; trim with the flags rather than editing this file.

    python -m evaluation.rerun.matrix --out evaluation/rerun/matrix.csv
    python -m evaluation.rerun.matrix --fraction-modes ft --fraction-models prithvi,satlas_s2
"""

from __future__ import annotations

import argparse
from itertools import product

import pandas as pd

FMS_NATIVE = ["satlas_s2", "satlas_s1", "prithvi", "croma", "olmoearth", "dinov3"]
# S1 and AlphaEarth can't take RGB. DINOv3's native input already is RGB (the
# web checkpoint), so its rgb run would repeat its native one exactly (the smoke
# test gave identical numbers): the analysis reuses the native DINOv3 rows.
FMS_RGB = ["satlas_s2", "prithvi", "croma", "olmoearth"]
RGB_REUSES_NATIVE = ["dinov3"]
BASELINES_NATIVE = ["vitl_scratch", "rn50_scratch"]
BASELINES_RGB = ["vitl_imagenet", "vitl_scratch", "rn50_imagenet", "rn50_scratch"]
SEEDS = [314, 271, 161]
FRACTIONS = [0.1, 0.3, 0.5, 0.7]
SUBSAMPLES = [0, 1, 2]


def build(fraction_modes=("lp", "ft"), fraction_models=None, include=("native", "rgb", "fractions", "hemisphere")):
    rows = []

    def add(exp, model, track, mode, design="main", fraction=1.0, sub=0, seed=314):
        rows.append(dict(experiment=exp, model=model, track=track, mode=mode, design=design,
                         fraction=fraction, subsample_seed=sub, seed=seed))

    native_models = FMS_NATIVE + BASELINES_NATIVE
    if "native" in include:
        for m, mode, seed in product(native_models, ("lp", "ft"), SEEDS):
            add("native", m, "native", mode, seed=seed)
    if "rgb" in include:
        for m, mode, seed in product(FMS_RGB + BASELINES_RGB, ("lp", "ft"), SEEDS):
            add("rgb", m, "rgb", mode, seed=seed)
    if "fractions" in include:
        for m, mode, f, sub in product(fraction_models or native_models, fraction_modes, FRACTIONS, SUBSAMPLES):
            add("fractions", m, "native", mode, fraction=f, sub=sub)
    if "hemisphere" in include:
        for m in native_models:
            add("hemisphere", m, "native", "ft", design="hemisphere")
    return pd.DataFrame(rows).drop_duplicates(ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="evaluation/rerun/matrix.csv")
    p.add_argument("--fraction-modes", default="lp,ft")
    p.add_argument("--fraction-models", default=None, help="comma list; default all native models")
    p.add_argument("--include", default="native,rgb,fractions,hemisphere")
    p.add_argument("--smoke-indices", action="store_true",
                   help="print the rows for a smoke test: the first FT run of every (experiment, model), "
                        "one LP run per track, and one hemisphere run (matrix.csv is not rewritten)")
    p.add_argument("--smoke-models", default=None, help="comma list: limit --smoke-indices to these models")
    p.add_argument("--where", default=None,
                   help="print the indices of rows matching col=value[,col=value...] (e.g. model=vitl_scratch,mode=ft) "
                        "from the matrix.csv already written, for resubmitting a subset")
    a = p.parse_args()
    m = build(tuple(a.fraction_modes.split(",")),
              a.fraction_models.split(",") if a.fraction_models else None,
              tuple(a.include.split(",")))
    if a.where:
        m = pd.read_csv(a.out, index_col="task")
        for cond in a.where.split(","):
            col, val = cond.split("=")
            m = m[m[col].astype(str) == val]
        print(",".join(map(str, m.index)))
        raise SystemExit
    if a.smoke_indices:                            # indices into the matrix.csv already written
        m = pd.read_csv(a.out, index_col="task")
        main = m[m.experiment.isin(["native", "rgb"])]
        pick = list(main[main["mode"] == "ft"].groupby(["experiment", "model"]).head(1).index)
        pick += list(main[main["mode"] == "lp"].groupby("experiment").head(1).index)
        pick += list(m[m.experiment == "hemisphere"].head(1).index)
        if a.smoke_models:
            pick = [i for i in pick if m.loc[i, "model"] in a.smoke_models.split(",")]
        print(",".join(map(str, sorted(pick))))
        raise SystemExit
    m.to_csv(a.out, index_label="task")
    print(m.groupby(["experiment", "mode"]).size().to_string())
    print(f"{len(m)} runs -> {a.out}  (sbatch --array=0-{len(m) - 1}%N)")
