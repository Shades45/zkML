#!/usr/bin/env python3
"""Train the Phase 1 models in FP32 on CPU and record accuracy, TPR/FPR and fairness metrics.

Usage (from the repository root, with the ML environment active):
    python models/train.py --model logreg
    python models/train.py --model mlp
    python models/train.py --model all

Outputs:
    models/saved/<name>.pt             PyTorch weights plus the settings needed to rebuild the model
    models/saved/metrics_<name>.json   metrics for train / val / test, with group metrics on val and test
Models output a raw logit (no sigmoid), which keeps the later ZK circuit simpler.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from thesis_common import fairness_summary, binary_rates, load_config, repo_path, set_seed, start_run, update_hash_log


def load_split(processed_dir: Path, split: str) -> dict[str, np.ndarray]:
    with np.load(processed_dir / f"{split}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_model(d_in: int, hidden: list[int]):
    """Linear model (hidden=[]) or MLP with ReLU; output is one logit."""
    from torch import nn

    layers: list[Any] = []
    prev = d_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def logits_of(model, X: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).squeeze(-1).numpy()


def evaluate(logits: np.ndarray, data: dict[str, np.ndarray], threshold: float, with_groups: bool) -> dict[str, Any]:
    """Overall metrics, plus per-group metrics and fairness gaps for sex and race when requested."""
    pred = (logits > threshold).astype(int)
    out: dict[str, Any] = {"overall": binary_rates(data["y"], pred)}
    if with_groups:
        out["fairness"] = {
            "sex": fairness_summary(data["y"], pred, data["sex"]),
            "race": fairness_summary(data["y"], pred, data["race"]),
        }
    return out


def train_one(name: str, cfg: dict[str, Any], run_id: str) -> dict[str, Any]:
    import torch
    from torch import nn

    tcfg = cfg["train"]
    mcfg = tcfg["models"][name]
    processed = repo_path(cfg["data"]["processed_dir"])
    train, val, test = (load_split(processed, s) for s in ("train", "val", "test"))
    d_in = int(train["X"].shape[1])

    set_seed(cfg["seed"], threads=tcfg["torch_threads"])  # same seed for every model
    model = build_model(d_in, mcfg["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=mcfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr, ytr = torch.from_numpy(train["X"]), torch.from_numpy(train["y"].astype(np.float32))
    Xva, yva = torch.from_numpy(val["X"]), torch.from_numpy(val["y"].astype(np.float32))
    gen = torch.Generator().manual_seed(cfg["seed"])
    n, bs = len(Xtr), tcfg["batch_size"]

    best_loss, best_epoch, best_state, bad = float("inf"), -1, None, 0
    history: list[dict[str, float]] = []
    for epoch in range(1, tcfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]).squeeze(-1), ytr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva).squeeze(-1), yva))
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss})
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, best_state, bad = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    model.load_state_dict(best_state)

    thr = tcfg["threshold_logit"]
    metrics = {
        "model": name,
        "run_id": run_id,
        "seed": cfg["seed"],
        "feature_count": d_in,
        "hidden": mcfg["hidden"],
        "lr": mcfg["lr"],
        "batch_size": bs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "threshold_logit": thr,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "train": evaluate(logits_of(model, train["X"]), train, thr, with_groups=False),
        "val": evaluate(logits_of(model, val["X"]), val, thr, with_groups=True),
        "test": evaluate(logits_of(model, test["X"]), test, thr, with_groups=True),
        "torch_version": torch.__version__,
        "history_tail": history[-5:],
    }

    out_dir = repo_path(cfg["export"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{name}.pt"
    torch.save({"state_dict": model.state_dict(), "d_in": d_in, "hidden": mcfg["hidden"]}, pt_path)
    metrics_path = out_dir / f"metrics_{name}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    update_hash_log([pt_path, metrics_path])
    return metrics


def print_summary(m: dict[str, Any]) -> None:
    t = m["test"]
    print(f"\n=== {m['model']} (params={m['parameters']}, epochs={m['epochs_run']}, best_epoch={m['best_epoch']}) ===")
    print(f"test accuracy {t['overall']['accuracy']:.4f} | TPR {t['overall']['tpr']:.4f} | FPR {t['overall']['fpr']:.4f}")
    for attr in ("sex", "race"):
        f = t["fairness"][attr]
        print(f"  {attr}: demographic_parity_difference={f['demographic_parity_difference']:.4f} "
              f"tpr_gap={f['tpr_gap']:.4f} fpr_gap={f['fpr_gap']:.4f} smallest_group_n={f['smallest_group_n']}")
        for g, r in f["groups"].items():
            tpr = "n/a" if r["tpr"] is None else f"{r['tpr']:.3f}"
            fpr = "n/a" if r["fpr"] is None else f"{r['fpr']:.3f}"
            print(f"     {g:<20} n={r['n']:>5} acc={r['accuracy']:.3f} sel={r['selection_rate']:.3f} TPR={tpr} FPR={fpr}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--model", choices=["logreg", "mlp", "all"], default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_id = start_run("train")
    print(f"run_id: {run_id}")
    names = list(cfg["train"]["models"]) if args.model == "all" else [args.model]
    for name in names:
        print_summary(train_one(name, cfg, run_id))
    print(f"\nSaved models and metrics under {cfg['export']['out_dir']}/")


if __name__ == "__main__":
    main()
