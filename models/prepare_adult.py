#!/usr/bin/env python3
"""Download the UCI Adult dataset, verify hashes, preprocess, split, and save.

Usage (from the repository root):
    python models/prepare_adult.py [--config configs/phase1.yaml]

Outputs (all under data/, which is git-ignored; hashes are logged in results/phase1_hashes.json):
    data/adult/raw/adult.zip
    data/adult/processed/{train,val,test}.npz   arrays: X (float32), y, sex, race
    data/adult/processed/preprocess.json        fitted preprocessing spec and summary counts
    data/adult/processed/feature_ranges.json    per-feature min/max on the training split (for quantization later)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from adult_data import feature_names, fit_preprocessor, read_adult, transform
from thesis_common import load_config, repo_path, set_seed, sha256_file, start_run, update_hash_log

EXPECTED_ROWS = {"adult.data": 32561, "adult.test": 16281}  # documented sizes of the official files


def download(url: str, dest: Path, max_mb: int) -> None:
    """Download url to dest over HTTPS, aborting if it is larger than max_mb."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "zkml-thesis-harness"})
    limit = max_mb * 1024 * 1024
    written = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        while block := resp.read(1 << 16):
            written += len(block)
            if written > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Download exceeded {max_mb} MB; aborting.")
            out.write(block)


def check_or_record_hashes(hash_file: Path, current: dict[str, str]) -> None:
    """First run: record hashes (trust on first use). Later runs: fail loudly on any mismatch."""
    if hash_file.exists():
        expected = json.loads(hash_file.read_text())
        for name, digest in current.items():
            if name in expected and expected[name] != digest:
                sys.exit(f"HASH MISMATCH for {name}:\n  expected {expected[name]}\n  got      {digest}")
        new = {k: v for k, v in current.items() if k not in expected}
        if new:
            expected.update(new)
            hash_file.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
            print(f"Recorded new hashes: {sorted(new)}")
        else:
            print("Hashes match the recorded values.")
    else:
        hash_file.parent.mkdir(parents=True, exist_ok=True)
        hash_file.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        print(f"First download: recorded hashes in {hash_file} (the UCI site publishes no checksums).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = cfg["data"]
    run_id = start_run("prepare_adult")
    set_seed(cfg["seed"])
    print(f"run_id: {run_id}")

    raw_dir = repo_path(dcfg["raw_dir"])
    out_dir = repo_path(dcfg["processed_dir"])
    zip_path = raw_dir / "adult.zip"
    if not zip_path.exists():
        print(f"Downloading {dcfg['source_url']}")
        download(dcfg["source_url"], zip_path, dcfg["max_download_mb"])
    print(f"adult.zip: {zip_path.stat().st_size} bytes")

    # Read only the two files we need straight from the zip (nothing is extracted to disk).
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for needed in ("adult.data", "adult.test"):
            if needed not in names:
                sys.exit(f"{needed} not found in zip. Members: {names}")
        blobs = {n: zf.read(n) for n in ("adult.data", "adult.test")}

    hashes = {"adult.zip": sha256_file(zip_path)}
    hashes.update({n: hashlib.sha256(b).hexdigest() for n, b in blobs.items()})
    check_or_record_hashes(repo_path(dcfg["sha256_file"]), hashes)

    train_full = read_adult(io.BytesIO(blobs["adult.data"]), is_test=False)
    test = read_adult(io.BytesIO(blobs["adult.test"]), is_test=True)
    for name, df in (("adult.data", train_full), ("adult.test", test)):
        if len(df) != EXPECTED_ROWS[name]:
            print(f"WARNING: {name} has {len(df)} rows; the documented size is {EXPECTED_ROWS[name]}.")

    train, val = train_test_split(
        train_full, test_size=dcfg["val_fraction"], random_state=cfg["seed"], stratify=train_full["y"],
    )
    train, val = train.reset_index(drop=True), val.reset_index(drop=True)

    spec = fit_preprocessor(train, dcfg["numeric"], dcfg["categorical"])
    names = feature_names(spec)
    splits = {"train": train, "val": val, "test": test}
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    arrays = {}
    for split, df in splits.items():
        X = transform(df, spec)
        arrays[split] = X
        path = out_dir / f"{split}.npz"
        np.savez(path, X=X, y=df["y"].to_numpy(dtype=np.int8),
                 sex=df["sex"].to_numpy(dtype=str), race=df["race"].to_numpy(dtype=str))
        saved.append(path)

    summary = {
        "feature_count": len(names),
        "feature_names": names,
        "rows": {k: int(len(v)) for k, v in splits.items()},
        "positive_rate": {k: float(v["y"].mean()) for k, v in splits.items()},
        "sex_counts": {k: v["sex"].value_counts().to_dict() for k, v in splits.items()},
        "race_counts": {k: v["race"].value_counts().to_dict() for k, v in splits.items()},
        "seed": cfg["seed"],
        "val_fraction": dcfg["val_fraction"],
        "source_url": dcfg["source_url"],
        "spec": spec,
    }
    (out_dir / "preprocess.json").write_text(json.dumps(summary, indent=2) + "\n")
    ranges = {n: [float(arrays["train"][:, i].min()), float(arrays["train"][:, i].max())] for i, n in enumerate(names)}
    (out_dir / "feature_ranges.json").write_text(json.dumps(ranges, indent=2) + "\n")
    saved += [out_dir / "preprocess.json", out_dir / "feature_ranges.json"]
    update_hash_log(saved + [zip_path])

    print("\n=== Summary ===")
    print(f"features: {len(names)}")
    for k in splits:
        print(f"{k:>5}: rows={summary['rows'][k]:>6}  positive_rate={summary['positive_rate'][k]:.4f}")
    print("test sex groups :", summary["sex_counts"]["test"])
    print("test race groups:", summary["race_counts"]["test"])
    print(f"files written to {out_dir}")
    print(f"hash log: results/phase1_hashes.json")


if __name__ == "__main__":
    main()
