#!/usr/bin/env python3
"""Phase 5, step 2: per-group metrics, paired bootstrap intervals, summary tables and plots.

Run in the ML environment (it has matplotlib), from the repository root:
    python analysis/phase5_analysis.py [--config configs/phase5_sweep.yaml] [--out-dir results/phase5]

Method
  * Predictions are logit > threshold for the FP32 model and for the quantized circuit at each scale.
  * Every metric is computed for the whole test set and for each sex and race group:
    accuracy, selection rate, TPR, FPR, plus demographic_parity_difference (max - min selection rate across groups).
  * Bootstrap: B resamples of the test ROWS with a fixed seed (multinomial weights). The SAME resamples are used for
    FP32 and every scale, so the difference (quantized - FP32) gets a paired interval.
  * A difference whose interval excludes 0 is marked with a dagger. Small groups give wide intervals; they are reported, not hidden.
Outputs (in the output directory): metrics_long.csv, summary.md, figures/*.png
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

METRICS = ["accuracy", "selection_rate", "tpr", "fpr"]
SMALL_GROUP = 200      # groups below this many test rows are flagged


# ------------------------------------------------------------------ bootstrap machinery

def make_weights(n: int, resamples: int, seed: int) -> np.ndarray:
    """(1 + resamples) x n resampling counts. Row 0 is all ones (the point estimate on the original sample)."""
    rng = np.random.default_rng(seed)
    boot = rng.multinomial(n, np.full(n, 1.0 / n), size=resamples).astype(np.float32)
    return np.vstack([np.ones((1, n), dtype=np.float32), boot])


def group_counts(P: np.ndarray, y: np.ndarray, mask: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for one group, for every variant (columns) and every resample (rows).

    P: (V, n) boolean predictions, y: (n,) labels, mask: (n,) group membership, W: (R, n) resampling counts.
    Returns arrays of shape (R, V); 'n' has shape (R,).
    """
    yf, m = y.astype(np.float32), mask.astype(np.float32)
    Pf = P.astype(np.float32)
    base = np.stack([m, m * yf, m * (1.0 - yf)], axis=1)                       # group size, positives, negatives
    M = np.concatenate([base, (Pf * (m * yf)[None, :]).T, (Pf * (m * (1.0 - yf))[None, :]).T], axis=1)
    C = W @ M
    V = P.shape[0]
    n_g, pos, neg = C[:, 0], C[:, 1], C[:, 2]
    tp, fp = C[:, 3:3 + V], C[:, 3 + V:3 + 2 * V]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "n": n_g,
            "accuracy": (tp + (neg[:, None] - fp)) / n_g[:, None],
            "selection_rate": (tp + fp) / n_g[:, None],
            "tpr": tp / pos[:, None],
            "fpr": fp / neg[:, None],
        }


def dpd(per_group_selection: list[np.ndarray]) -> np.ndarray:
    """demographic_parity_difference = max - min selection rate over groups; arrays are (R, V)."""
    stack = np.stack(per_group_selection, axis=0)
    return np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)


def interval(boot_rows: np.ndarray, confidence: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    return np.nanpercentile(boot_rows, lo, axis=0), np.nanpercentile(boot_rows, hi, axis=0)


# ------------------------------------------------------------------ loading

def load_variants(out_dir: Path, model: str, threshold: float) -> tuple[list[dict[str, Any]], list[str]]:
    """FP32 first, then each finished scale (ascending). Returns (variants, problems)."""
    variants = [{"label": "fp32", "scale": None, "logits": np.load(out_dir / f"fp32_{model}.npy"), "cost": None}]
    problems = []
    for cost_file in sorted(out_dir.glob(f"cost_{model}_s*.json"), key=lambda p: int(p.stem.rsplit("_s", 1)[1])):
        cost = json.loads(cost_file.read_text())
        logits = np.load(out_dir / f"circuit_logits_{model}_s{cost['scale']}.npy")
        if np.isnan(logits).any():
            problems.append(f"{model} scale {cost['scale']}: circuit output unreadable for some rows; skipped")
            continue
        variants.append({"label": f"s{cost['scale']}", "scale": cost["scale"], "logits": logits, "cost": cost})
    for failed in sorted(out_dir.glob(f"failed_{model}_s*.json")):
        info = json.loads(failed.read_text())
        problems.append(f"{model} scale {info['scale']}: FAILED ({info['error'][:120]})")
    return variants, problems


# ------------------------------------------------------------------ analysis

def analyse_model(model: str, variants: list[dict[str, Any]], y: np.ndarray, sex: np.ndarray, race: np.ndarray,
                  threshold: float, W: np.ndarray, confidence: float) -> list[dict[str, Any]]:
    P = np.stack([v["logits"] > threshold for v in variants], axis=0)
    groups: list[tuple[str, str, np.ndarray]] = [("all", "all", np.ones(len(y), dtype=bool))]
    groups += [("sex", g, sex == g) for g in sorted(set(sex.tolist()))]
    groups += [("race", g, race == g) for g in sorted(set(race.tolist()))]

    rows: list[dict[str, Any]] = []
    selection: dict[str, list[np.ndarray]] = {"sex": [], "race": []}

    def emit(attr: str, group: str, metric: str, arr: np.ndarray, n_group: int) -> None:
        est = arr[0]
        lo, hi = interval(arr[1:], confidence)
        diff = arr[:, :] - arr[:, [0]]
        d_lo, d_hi = interval(diff[1:], confidence)
        for v, var in enumerate(variants):
            rows.append({
                "model": model, "variant": var["label"], "scale": "" if var["scale"] is None else var["scale"],
                "attribute": attr, "group": group, "metric": metric, "n_group": n_group,
                "estimate": est[v], "ci_lo": lo[v], "ci_hi": hi[v],
                "diff_vs_fp32": "" if v == 0 else est[v] - est[0],
                "diff_ci_lo": "" if v == 0 else d_lo[v], "diff_ci_hi": "" if v == 0 else d_hi[v],
                "small_group": n_group < SMALL_GROUP,
            })

    for attr, group, mask in groups:
        res = group_counts(P, y, mask, W)
        n_group = int(res["n"][0])
        for metric in METRICS:
            emit(attr, group, metric, res[metric], n_group)
        if attr in selection:
            selection[attr].append(res["selection_rate"])
    for attr, sel in selection.items():
        emit(attr, "(max-min gap)", "demographic_parity_difference", dpd(sel), len(y))
    return rows


# ------------------------------------------------------------------ tables

def pct(x: float) -> str:
    return f"{100 * x:+.2f}"


def significant(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0


def lookup(rows: list[dict[str, Any]], variant: str, attr: str, group: str, metric: str) -> dict[str, Any]:
    return next(r for r in rows if r["variant"] == variant and r["attribute"] == attr and r["group"] == group and r["metric"] == metric)


def summary_markdown(model: str, variants: list[dict[str, Any]], rows: list[dict[str, Any]], resamples: int, confidence: float) -> str:
    lines = [f"## {model}", "",
             f"Bootstrap: {resamples} resamples, {int(confidence * 100)}% intervals, paired with FP32. "
             "Differences are quantized minus FP32, in percentage points; † = interval excludes 0.", "",
             "| scale | circuit rows | logrows | pk MB | prove s | verify ms | proof KB | peak RSS MB | max abs logit err | mean abs logit err | decision flips | Δ accuracy [CI] | Δ DPD sex [CI] | Δ DPD race [CI] |",
             "|" + "---|" * 14]
    base = {a: lookup(rows, "fp32", a, "(max-min gap)", "demographic_parity_difference") for a in ("sex", "race")}
    acc0 = lookup(rows, "fp32", "all", "all", "accuracy")
    lines.append(f"| FP32 | | | | | | | | 0 | 0 | 0 | acc {100 * acc0['estimate']:.2f} [{100 * acc0['ci_lo']:.2f}, {100 * acc0['ci_hi']:.2f}] | "
                 f"DPD {100 * base['sex']['estimate']:.2f} | DPD {100 * base['race']['estimate']:.2f} |")
    for v in variants[1:]:
        c, lab = v["cost"], v["label"]
        a = lookup(rows, lab, "all", "all", "accuracy")
        ds = lookup(rows, lab, "sex", "(max-min gap)", "demographic_parity_difference")
        dr = lookup(rows, lab, "race", "(max-min gap)", "demographic_parity_difference")

        def cell(r: dict[str, Any]) -> str:
            mark = "†" if significant(r["diff_ci_lo"], r["diff_ci_hi"]) else ""
            return f"{pct(r['diff_vs_fp32'])} [{pct(r['diff_ci_lo'])}, {pct(r['diff_ci_hi'])}]{mark}"

        f = c["fidelity"]
        prove = "n/a" if not c["prove_s"] else f"{c['prove_s']['median']:.2f}"
        verify = "n/a" if not c["verify_s"] else f"{1000 * c['verify_s']['median']:.1f}"
        proof = "n/a" if not c["proof_bytes"] else f"{c['proof_bytes']['median'] / 1000:.1f}"
        rss = "n/a" if not c["peak_rss_mb"] else f"{c['peak_rss_mb']['median']:.0f}"
        lines.append(f"| {c['scale']} | {c['circuit_rows']} | {c['logrows']} | {c['pk_bytes'] / 1e6:.0f} | {prove} | {verify} | {proof} | {rss} | "
                     f"{f['max_abs']:.2e} | {f['mean_abs']:.2e} | {f['decision_flips']} | {cell(a)} | {cell(ds)} | {cell(dr)} |")
    small = sorted({(r["attribute"], r["group"], r["n_group"]) for r in rows if r["small_group"] and r["attribute"] != "all" and r["metric"] == "tpr"})
    if small:
        lines += ["", "Small groups (wide intervals expected): " + ", ".join(f"{a}={g} (n={n})" for a, g, n in small)]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ plots (matplotlib is imported lazily)

def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated points when BOTH coordinates are to be minimized."""
    front = []
    for i, (x, y) in enumerate(points):
        if not any((x2 <= x and y2 <= y) and (x2 < x or y2 < y) for j, (x2, y2) in enumerate(points) if j != i):
            front.append((x, y))
    return sorted(front)


def plot_all(models: dict[str, list[dict[str, Any]]], all_rows: dict[str, list[dict[str, Any]]], fig_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    cmap = plt.get_cmap("viridis")

    # Figure 1: cost versus fidelity
    names = list(models)
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.6 * len(names)), squeeze=False)
    for r, model in enumerate(names):
        vs = [v for v in models[model][1:]]
        err = [max(v["cost"]["fidelity"]["max_abs"], 1e-9) for v in vs]
        for c, (label, getter) in enumerate((("median prove time (s)", lambda k: (k["prove_s"] or {}).get("median")),
                                              ("proving key size (MB)", lambda k: k["pk_bytes"] / 1e6))):
            ax = axes[r][c]
            vals = [getter(v["cost"]) for v in vs]
            pts = [(e, y) for e, y in zip(err, vals) if y is not None]
            for v, e, y in zip(vs, err, vals):
                if y is None:
                    continue
                ax.scatter(e, y, color=cmap((v["scale"] - 5) / 14), s=60, zorder=3)
                ax.annotate(f"s={v['scale']}", (e, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
            front = pareto_front(pts)
            if len(front) > 1:
                ax.step([p[0] for p in front], [p[1] for p in front], where="post", color="grey", lw=1, ls="--", label="Pareto front (lower is better)")
                ax.legend(fontsize=8)
            ax.set_xscale("log")
            ax.set_ylim(bottom=0)            # start at zero so that flat costs look flat
            ax.margins(x=0.15)
            ax.set_xlabel("max |logit error| vs FP32 (log scale)")
            ax.set_ylabel(label)
            ax.set_title(f"{model}: {label}")
            ax.grid(alpha=0.3)
    fig.tight_layout()
    p = fig_dir / "fig1_cost_vs_fidelity.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    out.append(p)

    # Figure 2: subgroup differences with intervals (one figure per model)
    for model in names:
        rows, vs = all_rows[model], models[model][1:]
        groups = [(r["attribute"], r["group"]) for r in rows if r["variant"] == "fp32" and r["metric"] == "tpr" and r["attribute"] != "all"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
        for ax, metric in zip(axes, ("selection_rate", "tpr", "fpr")):
            for gi, (attr, group) in enumerate(groups):
                n = lookup(rows, "fp32", attr, group, metric)["n_group"]
                for k, v in enumerate(vs):
                    r = lookup(rows, v["label"], attr, group, metric)
                    y = gi + (k - (len(vs) - 1) / 2) * 0.09
                    ax.errorbar(100 * r["diff_vs_fp32"], y, xerr=[[100 * (r["diff_vs_fp32"] - r["diff_ci_lo"])], [100 * (r["diff_ci_hi"] - r["diff_vs_fp32"])]],
                                fmt="o", ms=3, lw=1, color=cmap((v["scale"] - 5) / 14), label=f"s={v['scale']}" if gi == 0 else None)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks(range(len(groups)))
            ax.set_yticklabels([f"{a}: {g} (n={lookup(rows, 'fp32', a, g, 'tpr')['n_group']})" for a, g in groups], fontsize=8)
            ax.set_xlabel(f"{metric}: quantized minus FP32 (percentage points)")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7, ncol=2, loc="lower left")
        fig.suptitle(f"{model}: group metric differences vs FP32 (95% paired bootstrap intervals)")
        fig.tight_layout()
        p = fig_dir / f"fig2_group_differences_{model}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        out.append(p)

    # Figure 3: demographic parity difference versus scale
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.4 * len(names)), squeeze=False)
    for r_i, model in enumerate(names):
        rows, vs = all_rows[model], models[model][1:]
        for c_i, attr in enumerate(("sex", "race")):
            ax = axes[r_i][c_i]
            base = lookup(rows, "fp32", attr, "(max-min gap)", "demographic_parity_difference")
            ax.axhline(100 * base["estimate"], color="grey", ls="--", label="FP32")
            ax.axhspan(100 * base["ci_lo"], 100 * base["ci_hi"], color="grey", alpha=0.15)
            xs = [v["scale"] for v in vs]
            est = [lookup(rows, v["label"], attr, "(max-min gap)", "demographic_parity_difference") for v in vs]
            ax.errorbar(xs, [100 * e["estimate"] for e in est], yerr=[[100 * (e["estimate"] - e["ci_lo"]) for e in est], [100 * (e["ci_hi"] - e["estimate"]) for e in est]],
                        fmt="o-", ms=4, capsize=3, label="quantized circuit")
            ax.set_xlabel("quantization scale s")
            ax.set_ylabel("demographic parity difference (%)")
            ax.set_title(f"{model}: {attr}")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    p = fig_dir / "fig3_demographic_parity_vs_scale.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    out.append(p)
    return out


# ------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase5_sweep.yaml")
    ap.add_argument("--out-dir")
    ap.add_argument("--resamples", type=int, help="override bootstrap_resamples (tests)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(repo_path(args.config)))
    p1 = load_config(cfg["phase1_config"])
    out_dir = repo_path(args.out_dir or cfg["output_dir"])
    threshold = p1["train"]["threshold_logit"]
    resamples = args.resamples or cfg["analysis"]["bootstrap_resamples"]
    confidence = cfg["analysis"]["confidence"]

    test = np.load(repo_path(p1["data"]["processed_dir"]) / "test.npz", allow_pickle=False)
    y, sex, race = test["y"].astype(int), test["sex"], test["race"]
    W = make_weights(len(y), resamples, cfg["analysis"]["bootstrap_seed"])

    models: dict[str, list[dict[str, Any]]] = {}
    all_rows: dict[str, list[dict[str, Any]]] = {}
    problems: list[str] = []
    for model in cfg["models"]:
        if not (out_dir / f"fp32_{model}.npy").exists():
            problems.append(f"{model}: no sweep results found in {out_dir}")
            continue
        variants, prob = load_variants(out_dir, model, threshold)
        problems += prob
        if len(variants) < 2:
            continue
        if len(variants[0]["logits"]) != len(y):
            sys.exit(f"{model}: {len(variants[0]['logits'])} logits but {len(y)} test rows; run the full sweep (not --rows)")
        print(f"{model}: scales {[v['scale'] for v in variants[1:]]}; bootstrapping ...", flush=True)
        models[model] = variants
        all_rows[model] = analyse_model(model, variants, y, sex, race, threshold, W, confidence)
    if not models:
        sys.exit("no finished (model, scale) pairs to analyse: " + "; ".join(problems))

    flat = [r for rows in all_rows.values() for r in rows]
    with open(out_dir / "metrics_long.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    md = ["# Phase 5 summary: quantization-scale sweep", ""]
    md += [summary_markdown(m, models[m], all_rows[m], resamples, confidence) for m in models]
    if problems:
        md += ["## Problems and findings", ""] + [f"- {p}" for p in problems]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if not args.no_plots:
        for p in plot_all(models, all_rows, out_dir / "figures"):
            print("figure:", p.relative_to(REPO_ROOT))
    print(f"\nwrote {out_dir.relative_to(REPO_ROOT)}/metrics_long.csv and summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
