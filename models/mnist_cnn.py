#!/usr/bin/env python3
"""Prepare MNIST, train CNNs of growing size, export them to ONNX and check the export (ML environment).

Usage (from the repository root, with the ML environment active):
    python models/mnist_cnn.py [--config configs/phase6_cnn.yaml] [--sizes 1 2 4]

Data: torchvision's MNIST class downloads the four official files (about 11 MB) and checks each against built-in
MD5 checksums; this script also logs their SHA-256. Preprocessing (documented, deliberately minimal):
pixels / 255 -> float32 in [0, 1], shape (N, 1, 28, 28); NO mean/std normalization, which keeps the circuit simple.
Split: the official 60,000 training images are split (seeded, stratified) into training and validation;
the official 10,000 test images are the test set.

CNN family with size parameter k:
    Conv(1,k,3x3) - ReLU - MaxPool(2) - Conv(k,2k,3x3) - ReLU - MaxPool(2) - Flatten - Linear(50k, 10)
Outputs: models/saved/mnist_cnn_k<k>.{pt,onnx}, metrics_mnist_cnn_k<k>.json,
         data/mnist/processed/{val,test}.npz (git-ignored)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "models"))
from thesis_common import repo_path, set_seed, start_run, update_hash_log  # noqa: E402


def cnn_param_count(k: int) -> int:
    """Number of parameters of the CNN with size k (formula, so it can be checked without PyTorch)."""
    conv1 = 1 * k * 9 + k
    conv2 = k * (2 * k) * 9 + 2 * k
    fc = (2 * k * 5 * 5) * 10 + 10
    return conv1 + conv2 + fc


def preprocess(images_u8: np.ndarray) -> np.ndarray:
    """uint8 (N, 28, 28) -> float32 (N, 1, 28, 28) in [0, 1]."""
    return (images_u8.astype(np.float32) / 255.0)[:, None, :, :]


def load_mnist(raw_dir: Path) -> dict[str, np.ndarray]:
    from torchvision import datasets

    train = datasets.MNIST(root=str(raw_dir), train=True, download=True)
    test = datasets.MNIST(root=str(raw_dir), train=False, download=True)
    return {"x_train": train.data.numpy(), "y_train": train.targets.numpy().astype(np.int64),
            "x_test": test.data.numpy(), "y_test": test.targets.numpy().astype(np.int64)}


def build_cnn(k: int):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1, k, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(k, 2 * k, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * k * 5 * 5, 10),
    )


def logits_of(model, X: np.ndarray, batch: int = 1000) -> np.ndarray:
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            outs.append(model(torch.from_numpy(X[i:i + batch])).numpy())
    return np.concatenate(outs)


def train_cnn(k: int, Xtr, ytr, Xva, yva, cfg: dict[str, Any]):
    import torch
    from torch import nn

    set_seed(cfg["seed"], threads=1)
    model = build_cnn(k)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
    gen = torch.Generator().manual_seed(cfg["seed"])
    best, best_epoch, best_state, bad, epochs_run = float("inf"), 0, None, 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xv), yv))
        epochs_run = epoch
        if val_loss < best - 1e-6:
            best, best_epoch, best_state, bad = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_val_loss": best}


def onnx_outputs_per_sample(path: str, X: np.ndarray) -> np.ndarray:
    """All outputs of an ONNX model with batch size 1, for every row of X (CPU)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return np.stack([sess.run(None, {name: X[i:i + 1]})[0].reshape(-1) for i in range(len(X))])


def export_and_check(model, k: int, X_check: np.ndarray, cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    import onnx
    import torch

    path = out_dir / f"mnist_cnn_k{k}.onnx"
    torch.onnx.export(model, (torch.zeros(1, 1, 28, 28),), str(path), input_names=["input"], output_names=["logits"],
                      opset_version=cfg["onnx_opset"], dynamo=True, external_data=False)
    proto = onnx.load(str(path))
    onnx.checker.check_model(proto)
    ref = logits_of(model, X_check)
    got = onnx_outputs_per_sample(str(path), X_check)
    diff = float(np.abs(ref - got).max())
    result = {"onnx_file": str(path.relative_to(REPO_ROOT)), "operators": sorted({n.op_type for n in proto.graph.node}),
              "bytes": path.stat().st_size, "onnx_vs_torch_max_abs_diff": diff, "rows_checked": int(len(X_check))}
    if diff > cfg["onnx_atol"]:
        sys.exit(f"ONNX output differs from PyTorch for k={k}: max |diff| {diff:.2e} > {cfg['onnx_atol']}. Do not continue.")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase6_cnn.yaml")
    ap.add_argument("--sizes", nargs="+", type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(repo_path(args.config)))
    ccfg = cfg["cnn"]
    sizes = args.sizes or ccfg["sizes"]
    run_id = start_run("mnist_cnn")
    print(f"run_id: {run_id} | sizes {sizes}")

    raw_dir, proc_dir = repo_path(cfg["data"]["raw_dir"]), repo_path(cfg["data"]["processed_dir"])
    data = load_mnist(raw_dir)
    from sklearn.model_selection import train_test_split

    idx_tr, idx_va = train_test_split(np.arange(len(data["y_train"])), test_size=cfg["data"]["val_fraction"],
                                      random_state=ccfg["seed"], stratify=data["y_train"])
    Xtr, ytr = preprocess(data["x_train"][idx_tr]), data["y_train"][idx_tr]
    Xva, yva = preprocess(data["x_train"][idx_va]), data["y_train"][idx_va]
    Xte, yte = preprocess(data["x_test"]), data["y_test"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    np.savez(proc_dir / "val.npz", X=Xva, y=yva.astype(np.int8))
    np.savez(proc_dir / "test.npz", X=Xte, y=yte.astype(np.int8))
    raw_files = [p for p in raw_dir.rglob("*") if p.is_file()]
    update_hash_log(raw_files + [proc_dir / "val.npz", proc_dir / "test.npz"])
    print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)} | pixel range [{Xte.min():.1f}, {Xte.max():.1f}]")

    out_dir = repo_path(ccfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch

    for k in sizes:
        print(f"\n=== k={k} (parameters: {cnn_param_count(k)}) ===", flush=True)
        model, info = train_cnn(k, Xtr, ytr, Xva, yva, ccfg)
        assert sum(p.numel() for p in model.parameters()) == cnn_param_count(k)
        pred = logits_of(model, Xte).argmax(axis=1)
        acc = float((pred == yte).mean())
        exp = export_and_check(model, k, Xte[: ccfg["onnx_check_rows"]], ccfg, out_dir)
        pt = out_dir / f"mnist_cnn_k{k}.pt"
        torch.save({"state_dict": model.state_dict(), "k": k}, pt)
        metrics = {"k": k, "parameters": cnn_param_count(k), "test_accuracy": acc, "seed": ccfg["seed"], "run_id": run_id,
                   "torch_version": torch.__version__, **info, "export": exp}
        mpath = out_dir / f"metrics_mnist_cnn_k{k}.json"
        mpath.write_text(json.dumps(metrics, indent=2) + "\n")
        update_hash_log([pt, mpath, repo_path(exp["onnx_file"])])
        print(f"test accuracy {acc:.4f} | epochs {info['epochs_run']} (best {info['best_epoch']}) | "
              f"ONNX operators {exp['operators']} | max |onnx - torch| {exp['onnx_vs_torch_max_abs_diff']:.2e}")
    print(f"\nmodels and metrics in {ccfg['out_dir']}/; processed data in {cfg['data']['processed_dir']}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
