"""
train.py
--------
One training run of the revision rerun: a model, a track, a mode, a label
fraction and seeds. Resumable, and it saves per-tile predictions as well as
metrics, so later questions (screened-label re-scoring, Satlas overlap effect,
per-region results) need no retraining.

    python -m evaluation.rerun.train --model satlas_s2 --track native --mode ft \
        --fraction 1.0 --subsample-seed 0 --seed 314 --design main --out runs/

Recipes are the v1 notebooks' (evaluation/<model>/{lp,ft}_1.0x.ipynb):
  lp            frozen backbone, Dropout(0.1)+Linear head, AdamW 1e-3, 25 epochs,
                batch 16; features are computed once and cached (no augmentation,
                so this is identical to recomputing them every epoch, and ~25x faster)
  ft, vit       backbone 6e-5 with layer-wise decay 0.75, head 1e-3, wd 0.05,
                cosine schedule with 5% linear warmup, 25 epochs, batch 16
  ft, swin/cnn  AdamW 1e-4 uniform, wd 1e-4, cosine with 500-step warmup
                (Satlas's published recipe; also used for ImageNet ResNet-50)
  ft, scratch   randomly initialised CNN (ResNet-50): AdamW 1e-3, wd 1e-4, cosine
                with 5% warmup (the v1 ResNet-18 baseline's LR)
  ft, scratch   randomly initialised ViT-L: DeiT's from-scratch convention (Touvron
      ViT       et al. 2021), AdamW at 5e-4 x batch/512, wd 0.05, cosine with 5%
                warmup, no layer decay; DeiT's heavier augmentation is not adopted
                (augmentation is shared across all models). Replaced the CNN recipe
                above, under which ViT-L did not train (2026-12-15).
All: class-weighted cross-entropy (inverse frequency, capped at 10); the epoch
with the best validation macro-F1 is kept and evaluated on the test set(s).
On GPU every forward pass runs under bfloat16 autocast (weights and optimizer
stay float32; no loss scaling needed with bf16); --precision fp32 turns it off.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from . import data as D
from . import inputs as I
from .models import REGISTRY, build_model

LP = dict(epochs=25, batch=16, lr=1e-3, wd=1e-4)
FT = {"vit": dict(epochs=25, batch=16, base_lr=6e-5, head_lr=1e-3, gamma=0.75, wd=0.05, warmup=0.05),
      "swin": dict(epochs=25, batch=16, lr=1e-4, wd=1e-4, warmup_steps=500),
      "cnn": dict(epochs=25, batch=16, lr=1e-4, wd=1e-4, warmup_steps=500),
      "scratch": dict(epochs=25, batch=16, lr=1e-3, wd=1e-4, warmup=0.05),
      "scratch_vit": dict(epochs=25, batch=16, lr=5e-4 * 16 / 512, wd=0.05, warmup=0.05)}
WEIGHT_CAP = 10.0


def run_name(a) -> str:
    return f"{a.model}__{a.track}__{a.mode}__{a.design}__f{a.fraction:g}__sub{a.subsample_seed}__seed{a.seed}"


def class_weights(labels, n, cap=WEIGHT_CAP) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n).astype(np.float64)
    w = counts.sum() / (n * np.maximum(counts, 1))
    return torch.tensor(np.minimum(w, cap), dtype=torch.float32)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def llrd_groups(backbone, head, base_lr, head_lr, gamma, wd):
    """layer-wise LR decay, as in the v1 ViT notebooks: deeper blocks get larger LRs."""
    pat = re.compile(r"(?:blocks?|layer|layers)\.(\d+)\.")
    depth_of = {}
    for name, p in backbone.named_parameters():
        if p.requires_grad:
            m = pat.search(name)
            depth_of[name] = int(m.group(1)) + 1 if m else 0
    top = max(depth_of.values()) if depth_of else 0
    groups = defaultdict(list)
    for name, p in backbone.named_parameters():
        if p.requires_grad:
            groups[depth_of[name]].append(p)
    out = [{"params": ps, "lr": base_lr * gamma ** (top - d), "weight_decay": wd} for d, ps in sorted(groups.items())]
    out.append({"params": [p for p in head.parameters()], "lr": head_lr, "weight_decay": wd})
    return out


def warmup_cosine(optimizer, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def autocast(device, precision):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def predict(model_fn, loader, device, precision="fp32"):
    """-> (indices, labels, probs) over a loader; model_fn maps a batch to logits."""
    idx, ys, ps = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device, precision):
            logits = model_fn(batch)
        ps.append(torch.softmax(logits.float(), -1).cpu())
        ys.append(batch["label"].cpu())
        idx.append(batch["index"].cpu())
    return torch.cat(idx).numpy(), torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics(y, p, names) -> dict:
    pred = p.argmax(1)
    per = f1_score(y, pred, labels=range(len(names)), average=None, zero_division=0)
    present = np.isin(np.arange(len(names)), np.unique(y))
    return {"n": int(len(y)), "macro_f1": float(per[present].mean()), "acc": float((pred == y).mean()),
            "per_class_f1": {n: float(f) for n, f, ok in zip(names, per, present) if ok}}


def main(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(a.out) / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        print(f"done already: {out}")
        return

    table = D.asset_table(a.label_col)
    names = D.class_names(table)
    lab = dict(zip(table.asset_id, table.label.map({n: i for i, n in enumerate(names)})))
    sp = D.splits(table, a.design)
    sp["train"] = D.label_fraction(table, sp["train"], a.fraction, a.subsample_seed)
    if a.limit:                                                # smoke runs: tiles that have every band
        rng = np.random.default_rng(0)
        have = {p.stem for p in I.EXTRA_DIR.glob("*.npy")}
        sp = {k: [i for i in v if i in have] for k, v in sp.items()}
        sp = {k: list(rng.choice(v, min(a.limit, len(v)), replace=False)) for k, v in sp.items()}

    _, encoder, scratch = REGISTRY[a.model]
    stats = None
    if encoder in I.NEEDS_STATS:                               # training-split channel statistics
        sf = Path(a.out) / f"stats_{a.design}_f{a.fraction:g}_sub{a.subsample_seed}.json"
        if not sf.exists():
            sf.write_text(json.dumps(I.channel_stats(sp["train"])))
        stats = json.loads(sf.read_text())

    def loader(ids, shuffle, batch):
        ds = D.TileDataset(ids, [lab[i] for i in ids], encoder, a.track, stats)
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=a.workers,
                          pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)

    model = build_model(a.model, a.track, len(names), croma_weights=a.croma_weights).to(device)
    family = model.backbone.family
    if scratch:
        family = "scratch_vit" if family == "vit" else "scratch"
    weights = class_weights([lab[i] for i in sp["train"]], len(names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    test_sets = [k for k in sp if k.startswith("test")]

    if a.mode == "lp":
        cfg = LP
        model.backbone.eval()
        for p in model.backbone.parameters():
            p.requires_grad = False
        feats = {}
        for split in ["train", "val"] + test_sets:             # backbone features, once
            fl = Path(out) / f"features_{split}.pt"
            if not fl.exists():
                idx, ys, fs = [], [], []
                with torch.no_grad():
                    for batch in loader(sp[split], False, cfg["batch"] * 4):
                        batch = to_device(batch, device)
                        with autocast(device, a.precision):
                            f = model.backbone(batch)
                        fs.append(f.float().cpu()); ys.append(batch["label"].cpu())
                        idx.append(batch["index"].cpu())
                torch.save({"idx": torch.cat(idx), "y": torch.cat(ys), "f": torch.cat(fs)}, fl)
            feats[split] = torch.load(fl)

        def feat_loader(split, shuffle):
            d = feats[split]
            ds = torch.utils.data.TensorDataset(d["f"], d["y"], d["idx"])
            return [{"f": f, "label": y, "index": i} for f, y, i in DataLoader(ds, batch_size=cfg["batch"], shuffle=shuffle)]
        head_fn = lambda b: model.head(b["f"])
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        scheduler, train_iter, eval_fn = None, lambda: feat_loader("train", True), head_fn
        eval_loaders = {s: feat_loader(s, False) for s in ["val"] + test_sets}
    else:
        cfg = FT[family]
        train_loader = loader(sp["train"], True, cfg["batch"])
        steps = cfg["epochs"] * len(train_loader)
        if family == "vit":
            groups = llrd_groups(model.backbone, model.head, cfg["base_lr"], cfg["head_lr"], cfg["gamma"], cfg["wd"])
            optimizer = torch.optim.AdamW(groups)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        warm = cfg.get("warmup_steps") or int(cfg["warmup"] * steps)
        scheduler = warmup_cosine(optimizer, steps, warm)
        train_iter, eval_fn = (lambda: train_loader), model
        eval_loaders = {s: loader(sp[s], False, cfg["batch"] * 2) for s in ["val"] + test_sets}

    n_all = sum(q.numel() for q in model.backbone.parameters())
    n_train = sum(q.numel() for q in model.backbone.parameters() if q.requires_grad)
    print(json.dumps({"backbone_params_m": round(n_all / 1e6, 1), "trainable_m": round(n_train / 1e6, 1),
                      "precision": a.precision if device.type == "cuda" else "fp32", "device": str(device)}), flush=True)
    epochs = a.epochs or cfg["epochs"]
    ck = out / "checkpoint.pt"
    start, best, history = 0, (-1.0, -1), []
    if ck.exists():                                            # resume
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); optimizer.load_state_dict(s["optimizer"])
        if scheduler and s.get("scheduler"):
            scheduler.load_state_dict(s["scheduler"])
        start, best, history = s["epoch"] + 1, tuple(s["best"]), s["history"]
        print(f"resumed at epoch {start}")

    for epoch in range(start, epochs):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if a.mode == "ft":
            model.train()
        else:
            model.head.train()
        total, n = 0.0, 0
        for batch in train_iter():
            batch = to_device(batch, device)
            with autocast(device, a.precision):
                logits = model.head(batch["f"]) if a.mode == "lp" else model(batch)
            loss = criterion(logits.float(), batch["label"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()
            total += loss.item() * len(batch["label"]); n += len(batch["label"])
        model.eval()
        _, yv, pv = predict(eval_fn, eval_loaders["val"], device, a.precision)
        val = metrics(yv, pv, names)
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": val["macro_f1"],
                        "val_acc": val["acc"], "seconds": time.time() - t0, "peak_gb": round(peak, 2)})
        print(json.dumps(history[-1]), flush=True)
        if val["macro_f1"] > best[0]:
            best = (val["macro_f1"], epoch)
            torch.save(model.head.state_dict() if a.mode == "lp" else model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "epoch": epoch, "best": best, "history": history}, ck)

    state = torch.load(out / "best.pt", map_location=device)
    (model.head if a.mode == "lp" else model).load_state_dict(state)
    model.eval()
    result = {"run": run_name(a), "args": vars(a), "recipe": family if a.mode == "ft" else "lp", "classes": names, "best_epoch": best[1],
              "best_val_macro_f1": best[0], "history": history, "n_train": len(sp["train"])}
    for split in test_sets + ["val"]:
        idx, y, p = predict(eval_fn, eval_loaders[split], device, a.precision)
        ids = [sp[split][i] for i in idx]
        result[split] = metrics(y, p, names)
        pd.DataFrame({"asset_id": ids, "true": [names[i] for i in y], "pred": [names[i] for i in p.argmax(1)],
                      **{f"p_{n}": p[:, j] for j, n in enumerate(names)}}).to_csv(out / f"predictions_{split}.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    ck.unlink(missing_ok=True)                                 # best.pt and metrics stay
    print(f"done: {out}  test macro-F1 {result['test']['macro_f1']:.3f}")


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(REGISTRY))
    p.add_argument("--track", default="native", choices=["native", "rgb"])
    p.add_argument("--mode", default="ft", choices=["lp", "ft"])
    p.add_argument("--design", default="main", choices=["main", "hemisphere"])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--subsample-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=314)
    p.add_argument("--label-col", default="asset_type")
    p.add_argument("--out", default="runs")
    p.add_argument("--epochs", type=int, default=None, help="override, for smoke tests")
    p.add_argument("--limit", type=int, default=None, help="tiles per split, for smoke tests")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16", help="autocast dtype on GPU")
    p.add_argument("--croma-weights", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse())
