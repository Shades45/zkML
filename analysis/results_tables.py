#!/usr/bin/env python3
"""All thesis results as normal, readable tables (standard library only; any Python 3.10+).

    python analysis/results_tables.py            # print every table, write HTML + CSV
    python run_project.py run tables             # the same, through the launcher

Each table says which run its numbers come from, and warns when that is not the run the thesis cites
(configs/thesis_runs.json). Units are in the column names. Memory: MiB/GiB (2^20 / 2^30 bytes);
proving key and proof size: MB/KB (10^6 / 10^3 bytes).

Outputs: results/tables/results_tables.html (open in a browser) and one CSV per table in results/tables/.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


class Table:
    def __init__(self, slug: str, title: str, headers: list[str], rows: list[list[Any]], notes: list[str] | None = None,
                 source: str = "", warnings: list[str] | None = None, wrap: dict[int, int] | None = None):
        self.slug, self.title, self.headers, self.rows = slug, title, headers, [[_s(c) for c in r] for r in rows]
        self.notes, self.source, self.warnings, self.wrap = notes or [], source, warnings or [], wrap or {}


def _s(v: Any) -> str:
    return "" if v is None else str(v)


def num(v: float, digits: int = 0) -> str:
    return f"{v:,.{digits}f}"


# ---------------------------------------------------------------- reading helpers

def md_tables(text: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Every Markdown pipe table, with the nearest '## ' heading above it."""
    out, section, cur = [], "", None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r"-{3,}", c) for c in cells):
                continue
            if cur is None:
                cur = (section, cells, [])
                out.append(cur)
            else:
                cur[2].append(cells)
        else:
            cur = None
    return out


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cited(root: Path) -> dict[str, Any]:
    p = root / "configs" / "thesis_runs.json"
    return load_json(p) if p.exists() else {}


def check_run(found: str, expected: str | None, what: str) -> list[str]:
    if expected and found and found != expected:
        return [f"{what} comes from run {found}, but the thesis cites {expected}"]
    return []


def missing(slug: str, title: str, path: Path, root: Path) -> Table:
    return Table(slug, title, ["Status"], [[f"file not found: {path.relative_to(root)}"]], warnings=[f"missing: {path.relative_to(root)}"])


# ---------------------------------------------------------------- the tables

def t_phase2(root: Path, runs: dict) -> Table:
    rid = runs.get("phase2") or ""
    path = root / "results" / "runs" / rid / "phase2_summary.json"
    title = "Phase 2: baseline proofs (logistic regression, input public, weights fixed, output public)"
    if not rid or not path.exists():
        found = sorted((root / "results" / "runs").glob("phase2_ezkl-*/phase2_summary.json"))
        if not found:
            return missing("phase2_baseline", title, path, root)
        path = found[-1]
    d = load_json(path)
    pt, vt, mem, size, fid = d["prove_time"], d["verify_time"], d["peak_rss_mb"], d["proof_size_bytes"], d["full_test_fidelity"]
    rows = [
        ["Proofs made / valid", f"{d['proofs']} / {d['valid_proofs']}"],
        ["Scale", d["scale"].replace("input_scale=", "input ").replace(";param_scale=", ", weights ")],
        ["Prove time (s), median [min - max]", f"{pt['median']:.2f}  [{pt['min']:.2f} - {pt['max']:.2f}]"],
        ["Verify time (ms), median [min - max]", f"{1000 * vt['median']:.1f}  [{1000 * vt['min']:.1f} - {1000 * vt['max']:.1f}]"],
        ["Proof size (KB), median", f"{size['median'] / 1000:.1f}"],
        ["Peak memory (MiB), median", f"{mem['median']:.0f}"],
        ["Largest logit error vs FP32 (16,281 test rows)", f"{fid['max_abs']:.2e}"],
        ["Mean logit error vs FP32", f"{fid['mean_abs']:.2e}"],
        ["Same decision as FP32", f"{100 * fid['top1']:.2f}% of test rows"],
    ]
    return Table("phase2_baseline", title, ["Measure", "Value"], rows, source=d["run_id"],
                 warnings=check_run(d["run_id"], runs.get("phase2"), "Phase 2"))


def t_phase3(root: Path, runs: dict) -> Table:
    rid = runs.get("phase3") or ""
    path = root / "results" / "runs" / rid / "phase3_visibility_table.md"
    title = "Phase 3: what each visibility mode costs, and what the verifier can read (logistic regression, scale 13)"
    if not rid or not path.exists():
        found = sorted((root / "results" / "runs").glob("phase3_visibility-*/phase3_visibility_table.md"))
        if not found:
            return missing("phase3_visibility", title, path, root)
        path = found[-1]
    _, hdr, body = md_tables(path.read_text(encoding="utf-8"))[0]
    col = {h: i for i, h in enumerate(hdr)}
    want = [("mode", "Mode"), ("input", "Input"), ("weights", "Weights"), ("output", "Output"), ("verifier can read", "Verifier can read"),
            ("circuit rows", "Circuit rows"), ("prove s (median)", "Prove (s)"), ("verify ms (median)", "Verify (ms)"),
            ("proof KB", "Proof (KB)"), ("pk MB", "Proving key (MB)"), ("peak RSS MB", "Peak memory (MiB)"), ("valid", "Valid proofs")]
    rows = [[r[col[k]] if k in col else "" for k, _ in want] for r in body]
    for r in rows:
        r[0] = r[0].replace("_", " ")
        if r[5].isdigit():
            r[5] = num(int(r[5]))
    found_run = path.parent.name
    return Table("phase3_visibility", title, [n for _, n in want], rows, source=found_run,
                 warnings=check_run(found_run, runs.get("phase3"), "Phase 3"), wrap={4: 26},
                 notes=["Hashing costs about 1.6x proving time and 2.4x proving key; the other modes cost nothing extra."])


CASE_NAMES = {
    "valid_hashed_weights": "Honest proof, hashed weights",
    "valid_fixed_weights": "Honest proof, fixed weights",
    "change_output_value": "Change the output value",
    "change_one_input_value": "Change one input value",
    "flip_one_byte_in_proof": "Flip one byte of the proof",
    "truncate_proof": "Cut the proof short",
    "substitute_model_commitment": "Swap in another model's weight hash",
    "junk_model_commitment": "Replace the weight hash with junk",
    "wrong_vk_hashed_input_circuit": "Verify with another circuit's key",
    "wrong_vk_other_model_fixed": "Verify with another model's key (fixed weights)",
    "requantized_circuit_old_proof": "Old proof against a re-quantized circuit",
    "fixed_weights_other_model_proof": "Another model's proof (fixed weights)",
    "reuse_proof_with_other_input": "Reuse a proof for another input",
    "hashed_weights_other_model_honest_proof": "Honest proof of another model (hashed weights)",
    "hashed_weights_same_circuit_other_model": "Another model, same circuit settings (hashed weights)",
    "claimed_input_differs": "Claim a different input than proved",
    "claimed_output_differs": "Claim a different output than proved",
    "info_edit_hex_proof_copy": "Edit the hex_proof copy (not checked)",
    "info_edit_pretty_fields": "Edit pretty_public_inputs (not checked)",
    "info_claim_from_pretty_fields_fails": "Trusting pretty fields instead of instances",
}
GROUPS = {"valid": "Honest (must be accepted)", "reject_crypto": "Tampering (verifier must reject)",
          "reject_pipeline": "Substitution (claim check must reject)", "informational": "Informational"}


def t_phase4(root: Path, runs: dict) -> Table:
    path = root / "results" / "security_tests.csv"
    title = "Phase 4: security tests (19 cases)"
    if not path.exists():
        return missing("phase4_security", title, path, root)
    all_rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rid = runs.get("phase4") or (all_rows[-1]["run_id"] if all_rows else "")
    rows_in = [r for r in all_rows if r["run_id"] == rid] or all_rows
    yes = lambda v: "yes" if v == "True" else "no"  # noqa: E731
    rows, passed, total = [], 0, 0
    for r in rows_in:
        g = r["group"]
        if g == "valid":
            ok = r["full_accepts"] == "True"
        elif g == "reject_crypto":
            ok = r["crypto_accepts"] == "False"
        elif g == "reject_pipeline":
            ok = r["full_accepts"] == "False"
        else:
            ok = None
        if ok is not None:
            total += 1
            passed += ok
        reason = r["error_kind"] if r["error_kind"] not in ("none", "") else ""
        if r["case"] == "truncate_proof" and reason == "other":
            reason = "other (*)"
        rows.append([CASE_NAMES.get(r["case"], r["case"]), GROUPS.get(g, g), yes(r["crypto_accepts"]), yes(r["claim_ok"]),
                     yes(r["full_accepts"]), "as expected" if ok else ("info" if ok is None else "UNEXPECTED"), reason])
    notes = [f"{passed} of {total} cases behaved as expected (honest accepted, tampering and substitution rejected).",
             "'Accepted overall' = verifier accepts AND the claim check passes.",
             "(*) This run predates the label fix: the error was 'Multi-opening proof was invalid', a cryptographic rejection."]
    found_run = rows_in[0]["run_id"] if rows_in else ""
    return Table("phase4_security", title, ["Test case", "Group", "Verifier accepts", "Claim check passes", "Accepted overall", "Result", "Rejection reason"],
                 rows, notes=notes, source=found_run, warnings=check_run(found_run, runs.get("phase4"), "Phase 4"), wrap={0: 34, 6: 30})


def t_phase5(root: Path, runs: dict) -> list[Table]:
    d5 = root / "results" / "phase5"
    out, warns = [], []
    summary = (d5 / "summary.md").read_text(encoding="utf-8") if (d5 / "summary.md").exists() else ""
    sm = {sec: (hdr, body) for sec, hdr, body in md_tables(summary)}
    flips = (d5 / "flips.md").read_text(encoding="utf-8") if (d5 / "flips.md").exists() else ""
    fl = {sec: (hdr, body) for sec, hdr, body in md_tables(flips) if hdr and hdr[0] == "scale"}
    names = {"logreg": "logistic regression", "mlp": "MLP (32, 16)"}
    for model in ("logreg", "mlp"):
        cost_rows, run_ids = [], set()
        for s in (7, 9, 11, 13, 15, 17):
            p = d5 / f"cost_{model}_s{s}.json"
            if not p.exists():
                continue
            c = load_json(p)
            run_ids.add(c.get("run_id", ""))
            cost_rows.append([s, num(c["circuit_rows"]), c["logrows"], f"{c['prove_s']['median']:.2f}", f"{1000 * c['verify_s']['median']:.1f}",
                              f"{c['proof_bytes']['median'] / 1000:.1f}", f"{c['pk_bytes'] / 1e6:.0f}", f"{c['peak_rss_mb']['median']:.0f}",
                              f"{c['valid_proofs']} / {c['proofs']}"])
        for r in sorted(run_ids):
            warns += check_run(r, runs.get("phase5"), f"Phase 5 ({model})")
        if cost_rows:
            out.append(Table(f"phase5_{model}_cost", f"Phase 5: cost at each scale ({names[model]})",
                             ["Scale", "Circuit rows", "logrows", "Prove (s)", "Verify (ms)", "Proof (KB)", "Proving key (MB)", "Peak memory (MiB)", "Valid proofs"],
                             cost_rows, source=", ".join(sorted(run_ids)), warnings=warns[:],
                             notes=["Same logrows at every scale, so the cost does not change with the scale."]))
        if model in sm:
            hdr, body = sm[model]
            col = {h: i for i, h in enumerate(hdr)}
            frows = []
            for r in body:
                g = lambda k: r[col[k]] if k in col else ""  # noqa: E731
                frows.append([g("scale"), g("max abs logit err"), g("mean abs logit err"), g("decision flips"),
                              g("Δ accuracy [CI]"), g("Δ DPD sex [CI]"), g("Δ DPD race [CI]")])
            out.append(Table(f"phase5_{model}_fidelity", f"Phase 5: fidelity and fairness at each scale ({names[model]})",
                             ["Scale", "Largest logit error", "Mean logit error", "Decision flips (of 16,281)", "Change in accuracy (pp) [95% CI]",
                              "Change in sex gap, DPD (pp) [95% CI]", "Change in race gap, DPD (pp) [95% CI]"], frows,
                             notes=["Changes are circuit minus FP32. † = the 95% interval excludes 0. FP32 row: the original model's values.",
                                    "DPD = demographic-parity difference: highest minus lowest group selection rate."],
                             source="results/phase5/summary.md", wrap={4: 22, 5: 22, 6: 22}))
        if model in fl:
            hdr, body = fl[model]
            col = {h: i for i, h in enumerate(hdr)}
            keys = [("scale", "Scale"), ("flips", "Flips"), ("FP32 pos to neg", "Positive → negative"), ("neg to pos", "Negative → positive"),
                    ("broken (right to wrong)", "Broken (right → wrong)"), ("fixed (wrong to right)", "Fixed (wrong → right)"),
                    ("net accuracy change (pp)", "Net accuracy change (pp)"), ("band rows", "Rows that could flip (band)")]
            out.append(Table(f"phase5_{model}_flips", f"Phase 5: which predictions changed ({names[model]})", [n for _, n in keys],
                             [[r[col[k]] if k in col else "" for k, _ in keys] for r in body], source="results/phase5/flips.md",
                             notes=["Band = rows whose FP32 logit is closer to 0 than the largest logit error; only these can flip.",
                                    "Flips observed = 0 does not mean flips impossible; flips are impossible only when the band is 0."]))
    return out


def t_phase6(root: Path, runs: dict) -> Table:
    d6 = root / "results" / "phase6"
    files = sorted((f for f in d6.glob("cnn_k*.json") if re.fullmatch(r"cnn_k\d+\.json", f.name)), key=lambda f: int(f.name[5:-5]))
    title = "Phase 6: how large a CNN can be proved (MNIST, scale 7)"
    if not files:
        return missing("phase6_cnn", title, d6 / "cnn_k*.json", root)
    rows, warns = [], []
    exp = runs.get("phase6", {})
    for f in files:
        r = load_json(f)
        warns += check_run(r.get("run_id", ""), exp.get(str(r["k"])), f"CNN k={r['k']}")
        if r["status"] == "ok":
            c, fid = r["cost"], r["fidelity"]
            peak = max(r.get("setup_peak_rss_mb", 0), c["peak_rss_mb"]["median"])
            rows.append([r["k"], num(r["parameters"]), f"{100 * r['fp32_test_accuracy']:.2f}%", f"proved ({r['valid_proofs']}/{r['proofs']})",
                         num(r["circuit_rows"]), r["logrows"], f"{r['setup_s']:.1f}", f"{r['pk_bytes'] / 1e9:.2f}", f"{c['prove_s']['median']:.2f}",
                         f"{1000 * c['verify_s']['median']:.0f}", f"{c['proof_bytes']['median'] / 1000:.1f}", f"{peak / 1024:.1f}",
                         f"{100 * fid['circuit_accuracy']:.0f}% ({fid['n']})", r.get("run_id", "").split("-")[-1]])
        else:
            rows.append([r["k"], num(r["parameters"]), f"{100 * r['fp32_test_accuracy']:.2f}%", f"FAILED: {r['status']} at {r.get('failed_stage', '?')}",
                         num(r.get("circuit_rows", 0)), r.get("logrows", ""), "", "", "", "", "", f"{r.get('peak_rss_mb', 0) / 1024:.1f}", "", r.get("run_id", "").split("-")[-1]])
    return Table("phase6_cnn", title, ["k", "Parameters", "FP32 accuracy", "Status", "Circuit rows", "logrows", "Setup (s)", "Proving key (GB)",
                                       "Prove (s)", "Verify (ms)", "Proof (KB)", "Peak memory (GiB)", "Circuit accuracy (images)", "Run (UTC time)"],
                 rows, warnings=warns, wrap={3: 22}, source="results/phase6/cnn_k*.json (run = phase6_cnn_scaling-<time>)",
                 notes=["Peak memory is about 2.7x the proving key at every size. k = 16 needs a 27 GiB memory cap (configs/phase6_cnn_27g.yaml).",
                        "Circuit accuracy is measured on 100 test images."])


def t_phase8(root: Path, runs: dict) -> Table:
    path = root / "results" / "phase8" / "leakage.json"
    title = "Phase 8: what can the verifier learn? (logistic regression)"
    if not path.exists():
        return missing("phase8_leakage", title, path, root)
    d = load_json(path)
    rows = []
    for name, c in d.get("t1", {}).get("circuits", {}).items():
        rows.append(["T1 proof randomness", f"same input proved {c['repeats']}x ({name.replace('_', ' ')})",
                     f"{c['distinct_proofs']}/{c['repeats']} proofs differ; all verified: {'yes' if c['all_verified'] else 'NO'}"])
    t2 = d.get("t2")
    if t2:
        for part in ("inputs", "weights"):
            for name, s in t2.get(part, {}).get("searches", {}).items():
                rows.append(["T2 private values in verifier files", f"{part} searched in {name.replace('_', ' ')} files",
                             f"{s['found_any_form']} of {s['values_searched']} found; {s['flagged']} flagged"])
        pc = t2.get("positive_control", {})
        rows.append(["T2 positive control", "same inputs searched where they ARE public", f"{pc.get('found')} of {pc.get('values_searched')} found"])
    t3 = d.get("t3")
    if t3:
        tg = t3["targets"]
        rows.append(["T3 guessing a hashed input", f"dictionary of {num(t3['dictionary_rows'])} test rows",
                     f"recovered {sum(t['a_dictionary']['recovered'] for t in tg)}/{len(tg)}; {t3['ms_per_hash']:.1f} ms per guess"])
        for feat in (tg[0]["b_one_unknown"] if tg else {}):
            rs = [t["b_one_unknown"][feat] for t in tg]
            rows.append(["T3 guessing a hashed input", f"one unknown feature: {feat} ({rs[0]['guesses']} guesses)",
                         f"recovered {sum(x['recovered'] for x in rs)}/{len(rs)}"])
    t4 = d.get("t4")
    if t4:
        a, c = t4["logit_output"], t4["if_only_the_class_were_public"]
        rows.append(["T4 output linkage", "public logit", f"{100 * a['fraction_rows_unique']:.1f}% of rows unique; median group size {a['median_set_size']:.0f}"])
        rows.append(["T4 output linkage", "class only (reference)", f"{num(c['distinct_values'])} groups; median group size {num(c['median_set_size'])}"])
    notes = ["Verdict: " + ("; ".join(d["serious_findings"]) if d.get("serious_findings") else "no leak of private values found (tests can find leaks, not prove zero-knowledge)"),
             "T3 and T4 show what a hash or a public output reveals; they are not failures of the proof."]
    return Table("phase8_leakage", title, ["Test", "What was tried", "Result"], rows, notes=notes, source=d.get("run_id", ""),
                 warnings=check_run(d.get("run_id", ""), runs.get("phase8"), "Phase 8"), wrap={1: 46})


def all_tables(root: Path) -> list[Table]:
    runs = cited(root)
    return [t_phase2(root, runs), t_phase3(root, runs), t_phase4(root, runs), *t_phase5(root, runs), t_phase6(root, runs), t_phase8(root, runs)]


# ---------------------------------------------------------------- output

def render_text(t: Table) -> str:
    cells = [t.headers] + t.rows
    ncol = len(t.headers)
    wrapped = []
    for r in cells:
        r = (r + [""] * ncol)[:ncol]
        wrapped.append([textwrap.wrap(c, t.wrap[i]) or [""] if i in t.wrap else [c] for i, c in enumerate(r)])
    widths = [max(len(line) for r in wrapped for line in r[i]) for i in range(ncol)]
    numeric = [all(re.fullmatch(r"[-+−]?[\d,.]+%?( \(\d+\))?|", r[i]) for r in t.rows) for i in range(ncol)]

    def line(l, m, r):
        return l + m.join("─" * (w + 2) for w in widths) + r

    out = [t.title, line("┌", "┬", "┐")]
    for k, r in enumerate(wrapped):
        for j in range(max(len(c) for c in r)):
            parts = []
            for i, c in enumerate(r):
                txt = c[j] if j < len(c) else ""
                parts.append(" " + (txt.rjust(widths[i]) if numeric[i] and k > 0 else txt.ljust(widths[i])) + " ")
            out.append("│" + "│".join(parts) + "│")
        if k == 0:
            out.append(line("├", "┼", "┤"))
    out.append(line("└", "┴", "┘"))
    if t.source:
        out.append(f"Source: {t.source}")
    out += [f"Note: {n}" for n in t.notes]
    out += [f"WARNING: {w}" for w in t.warnings]
    return "\n".join(out)


CSS = """body{font:15px/1.5 Arial,Helvetica,sans-serif;color:#1d2433;background:#fff;margin:24px auto;max-width:1400px;padding:0 16px}
h1{font-size:24px}h2{font-size:18px;margin:32px 0 8px}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid #d5dae2;padding:6px 9px;text-align:left;vertical-align:top}th{background:#eef1f5}
tr:nth-child(even) td{background:#f8f9fb}td.n{text-align:right;font-variant-numeric:tabular-nums}
.src,.note{color:#5a6475;font-size:13px;margin:4px 0}.warn{color:#a3262a;font-weight:bold;font-size:13px;margin:4px 0}
.wrap{overflow-x:auto}"""


def render_html(tables: list[Table]) -> str:
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Thesis results tables</title>", f"<style>{CSS}</style></head><body>",
             "<h1>Thesis results tables</h1><p class='note'>Generated by analysis/results_tables.py from the results files. "
             "Memory in MiB/GiB (2^20/2^30 bytes); proving key and proof in MB/KB (10^6/10^3 bytes).</p>"]
    for t in tables:
        parts.append(f"<h2 id='{t.slug}'>{html.escape(t.title)}</h2>")
        parts += [f"<p class='warn'>WARNING: {html.escape(w)}</p>" for w in t.warnings]
        parts.append("<div class='wrap'><table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in t.headers) + "</tr></thead><tbody>")
        for r in t.rows:
            parts.append("<tr>" + "".join(f"<td class='{'n' if re.fullmatch(r'[-+−]?[\d,.]+%?', c or 'x') else ''}'>{html.escape(c)}</td>" for c in r) + "</tr>")
        parts.append("</tbody></table></div>")
        if t.source:
            parts.append(f"<p class='src'>Source: {html.escape(t.source)}</p>")
        parts += [f"<p class='note'>Note: {html.escape(n)}</p>" for n in t.notes]
    parts.append("</body></html>")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Show all thesis results as readable tables")
    ap.add_argument("--root", default=str(ROOT), help="repository root (default: this repository)")
    ap.add_argument("--no-files", action="store_true", help="only print; do not write HTML and CSV")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    tables = all_tables(root)
    for t in tables:
        print(render_text(t) + "\n")
    warnings = [w for t in tables for w in t.warnings]
    if not args.no_files:
        out = root / "results" / "tables"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_tables.html").write_text(render_html(tables), encoding="utf-8")
        for t in tables:
            with (out / f"{t.slug}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(t.headers)
                w.writerows(t.rows)
        print(f"Written: results/tables/results_tables.html (open in a browser) and {len(tables)} CSV files in results/tables/")
    if warnings:
        print(f"\n{len(warnings)} WARNING(S): some results do not come from the runs the thesis cites (configs/thesis_runs.json):")
        for w in warnings:
            print(f"  - {w}")
        return 1
    print("All tables come from the runs the thesis cites.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
