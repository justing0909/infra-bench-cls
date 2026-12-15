"""
alphaearth_lp.py
----------------
AlphaEarth's part of the rerun. It is a set of precomputed 64-D annual (2024)
embeddings, not an image model, so it takes no pixels, has no RGB track and
can't be fine-tuned: linear probing only, on CPU, in seconds.

Everything else matches train.py's LP runs exactly: the same 11 classes and
exclusions, splits, label-fraction subsamples and seeds; the same head
(Dropout 0.1 + Linear), AdamW 1e-3 / wd 1e-4, batch 16, 25 epochs,
class-weighted cross-entropy capped at 10, and best-validation-macro-F1 epoch.
Outputs use train.py's run names and files, so the results tables read them
like any other run.

One tile has no embedding (osm_way_1036487691, a European wind farm,
apparently offshore where the product has no coverage); it gets a zero vector
rather than being dropped, so every model is scored on the same tiles.

    python -m evaluation.rerun.alphaearth_lp --out evaluation/rerun/results/infrabench_rerun_results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import data as D
from .matrix import FRACTIONS, SEEDS, SUBSAMPLES
from .train import LP, class_weights, metrics, run_name

EMB = Path(__file__).resolve().parents[2] / "data" / "alphaearth" / "embeddings_2024.parquet"


def load_embeddings() -> dict:
    e = pd.read_parquet(EMB)
    cols = [c for c in e.columns if c.startswith("A") and c[1:].isdigit()]
    x = np.nan_to_num(e[cols].to_numpy(np.float32), nan=0.0)
    return dict(zip(e.asset_id, x))


def run(a, table, names, emb, out_root: Path) -> None:
    out = out_root / run_name(a)
    if (out / "metrics.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    lab = dict(zip(table.asset_id, table.label.map({n: i for i, n in enumerate(names)})))
    sp = D.splits(table, a.design)
    sp["train"] = D.label_fraction(table, sp["train"], a.fraction, a.subsample_seed)
    test_sets = [k for k in sp if k.startswith("test")]
    t = {k: (torch.tensor(np.stack([emb[i] for i in v])), torch.tensor([lab[i] for i in v])) for k, v in sp.items()}

    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(t["train"][0].shape[1], len(names)))
    opt = torch.optim.AdamW(head.parameters(), lr=LP["lr"], weight_decay=LP["wd"])
    crit = nn.CrossEntropyLoss(weight=class_weights(t["train"][1].numpy(), len(names)))

    def probs(split):
        head.eval()
        with torch.no_grad():
            return torch.softmax(head(t[split][0]), -1).numpy()

    best, best_state, history = (-1.0, -1), None, []
    n = len(t["train"][1])
    for epoch in range(LP["epochs"]):
        head.train()
        total = 0.0
        for idx in torch.randperm(n).split(LP["batch"]):
            loss = crit(head(t["train"][0][idx]), t["train"][1][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = metrics(t["val"][1].numpy(), probs("val"), names)
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": val["macro_f1"], "val_acc": val["acc"]})
        if val["macro_f1"] > best[0]:
            best, best_state = (val["macro_f1"], epoch), {k: v.clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    result = {"run": run_name(a), "args": vars(a), "classes": names, "best_epoch": best[1],
              "best_val_macro_f1": best[0], "history": history, "n_train": n}
    for split in test_sets + ["val"]:
        y, p = t[split][1].numpy(), probs(split)
        result[split] = metrics(y, p, names)
        pd.DataFrame({"asset_id": sp[split], "true": [names[i] for i in y], "pred": [names[i] for i in p.argmax(1)],
                      **{f"p_{c}": p[:, j] for j, c in enumerate(names)}}).to_csv(out / f"predictions_{split}.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    print(f"{run_name(a)}  test macro-F1 {result['test']['macro_f1']:.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="evaluation/rerun/results/infrabench_rerun_results")
    p.add_argument("--label-col", default="asset_type")
    args = p.parse_args()
    table = D.asset_table(args.label_col)
    names, emb = D.class_names(table), load_embeddings()
    base = dict(model="alphaearth", track="native", mode="lp", label_col=args.label_col)
    runs = [dict(design="main", fraction=1.0, subsample_seed=0, seed=s) for s in SEEDS]
    runs += [dict(design="main", fraction=f, subsample_seed=s, seed=314) for f in FRACTIONS for s in SUBSAMPLES]
    runs += [dict(design="hemisphere", fraction=1.0, subsample_seed=0, seed=314)]
    for r in runs:
        run(SimpleNamespace(**base, **r), table, names, emb, Path(args.out))


if __name__ == "__main__":
    main()
