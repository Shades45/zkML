#!/usr/bin/env python3
"""Which test rows change decision when the model is quantized, and does it matter? (Phase 5 follow-up)

Run in the ML environment, from the repository root:
    python analysis/phase5_flips.py [--config configs/phase5_sweep.yaml]

For every (model, scale) with at least one decision flip it reports
  * flips by direction (FP32 positive -> circuit negative, and the reverse),
  * the effect on correctness: flips that turn a correct prediction wrong ("broken") or a wrong one right ("fixed"),
  * flips per sex and race group (count and rate),
  * the error band: rows with |FP32 logit| <= the variant's largest absolute logit error. A flip needs a row
    inside this band (sign changes only if the error exceeds the logit), so it bounds where flips can occur.
Outputs: results/phase5/flips.md and results/phase5/flips_detail.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "models"))
from thesis_common import load_config, repo_path  # noqa: E402


def analyse_flips(fp: np.ndarray, circ: np.ndarray, y: np.ndarray, sex: np.ndarray, race: np.ndarray, thr: float) -> dict[str, Any]:
    """Everything about the decision flips between FP32 logits fp and quantized-circuit logits circ."""
    fp_pos, circ_pos = fp > thr, circ > thr
    flips = fp_pos != circ_pos
    err = np.abs(circ - fp)
    max_err = float(err.max())
    band = np.abs(fp - thr) <= max_err
    assert not (flips & ~band).any(), "a flip outside the error band is impossible; check the inputs"
    correct_before, correct_after = fp_pos == (y == 1), circ_pos == (y == 1)
    broken, fixed = flips & correct_before, flips & ~correct_before
    groups = {}
    for attr, labels in (("sex", sex), ("race", race)):
        for g in sorted(set(labels.tolist())):
            m = labels == g
            groups[f"{attr}={g}"] = {"n": int(m.sum()), "flips": int((flips & m).sum()),
                                     "rate": float((flips & m).sum() / m.sum())}
    return {
        "n_rows": int(len(fp)), "flips": int(flips.sum()),
        "pos_to_neg": int((flips & fp_pos).sum()), "neg_to_pos": int((flips & ~fp_pos).sum()),
        "broken": int(broken.sum()), "fixed": int(fixed.sum()),
        "net_accuracy_change_pp": 100.0 * (int(fixed.sum()) - int(broken.sum())) / len(fp),
        "max_abs_err": max_err, "band_rows": int(band.sum()), "flips_per_band_row": float(flips.sum() / max(int(band.sum()), 1)),
        "median_abs_logit_of_flipped": float(np.median(np.abs(fp[flips]))) if flips.any() else None,
        "groups": groups, "flip_index": np.flatnonzero(flips),
        "correct_before": correct_before, "correct_after": correct_after,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase5_sweep.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(repo_path(args.config)))
    p1 = load_config(cfg["phase1_config"])
    thr = p1["train"]["threshold_logit"]
    out_dir = repo_path(cfg["output_dir"])
    test = np.load(repo_path(p1["data"]["processed_dir"]) / "test.npz", allow_pickle=False)
    y, sex, race = test["y"].astype(int), test["sex"], test["race"]

    md = ["# Phase 5 follow-up: decision flips under quantization", "",
          "A flip is a test row whose predicted class differs between the FP32 model and the quantized circuit "
          "(logit > 0). 'Band' = rows with |FP32 logit| no larger than the variant's largest logit error.", ""]
    detail: list[dict[str, Any]] = []
    for model in cfg["models"]:
        fp_file = out_dir / f"fp32_{model}.npy"
        if not fp_file.exists():
            continue
        fp = np.load(fp_file)
        rows = []
        for cost_file in sorted(out_dir.glob(f"cost_{model}_s*.json"), key=lambda p: int(p.stem.rsplit("_s", 1)[1])):
            scale = json.loads(cost_file.read_text())["scale"]
            circ = np.load(out_dir / f"circuit_logits_{model}_s{scale}.npy")
            res = analyse_flips(fp, circ, y, sex, race, thr)
            rows.append((scale, res))
            for i in res["flip_index"]:
                detail.append({"model": model, "scale": scale, "row": int(i), "sex": str(sex[i]), "race": str(race[i]), "y_true": int(y[i]),
                               "fp32_logit": float(fp[i]), "circuit_logit": float(circ[i]),
                               "correct_before": bool(res["correct_before"][i]), "correct_after": bool(res["correct_after"][i])})
        md += [f"## {model}", "",
               "| scale | flips | FP32 pos to neg | neg to pos | broken (right to wrong) | fixed (wrong to right) | net accuracy change (pp) | max abs logit err | band rows | flips per band row |",
               "|" + "---|" * 10]
        for scale, r in rows:
            md.append(f"| {scale} | {r['flips']} | {r['pos_to_neg']} | {r['neg_to_pos']} | {r['broken']} | {r['fixed']} | "
                      f"{r['net_accuracy_change_pp']:+.3f} | {r['max_abs_err']:.2e} | {r['band_rows']} | {r['flips_per_band_row']:.2f} |")
        for scale, r in rows:
            if r["flips"]:
                md += ["", f"Scale {scale}: flips per group (rate = flips / group size)", "",
                       "| group | n | flips | rate |", "|---|---|---|---|"]
                md += [f"| {g} | {v['n']} | {v['flips']} | {100 * v['rate']:.3f}% |" for g, v in r["groups"].items()]
        md.append("")
    md += ["Notes: a flip can only happen inside the band, so 'flips per band row' shows how many of the rows that COULD flip actually did. "
           "Group rates rest on few events; compare them with the group sizes before reading anything into them."]
    (out_dir / "flips.md").write_text("\n".join(md) + "\n")
    if detail:
        with open(out_dir / "flips_detail.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(detail[0]))
            w.writeheader()
            w.writerows(detail)
    print("\n".join(md))
    print(f"\nwrote {out_dir.relative_to(REPO_ROOT)}/flips.md" + (" and flips_detail.csv" if detail else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
