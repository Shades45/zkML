"""Tests for analysis/results_tables.py (standard library + pytest; no EZKL or PyTorch)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import results_tables as rt  # noqa: E402


def cnn_ok(k, run):
    return {"k": k, "parameters": 10 * k, "fp32_test_accuracy": 0.98, "status": "ok", "run_id": run, "circuit_rows": 1000 * k,
            "logrows": 15 + k, "setup_s": 1.0, "setup_peak_rss_mb": 100.0, "pk_bytes": 5e8, "proofs": 3, "valid_proofs": 3,
            "cost": {"prove_s": {"median": 2.0}, "verify_s": {"median": 0.05}, "proof_bytes": {"median": 134700.0}, "peak_rss_mb": {"median": 2048.0}},
            "fidelity": {"circuit_accuracy": 0.99, "n": 100}}


def write_cnn(root, records, cited=None):
    d = root / "results" / "phase6"
    d.mkdir(parents=True)
    for r in records:
        (d / f"cnn_k{r['k']}.json").write_text(json.dumps(r))
    (d / "replaced").mkdir()
    (d / "replaced" / "cnn_k1.old.json").write_text(json.dumps(cnn_ok(1, "OLD")))      # must be ignored
    (root / "configs").mkdir()
    (root / "configs" / "thesis_runs.json").write_text(json.dumps({"phase6": cited or {}}))


def test_md_tables_reads_sections_and_skips_separators():
    text = "## logreg\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## mlp\n| a | b |\n|---|---|\n| 3 | 4 |\n"
    t = rt.md_tables(text)
    assert [(s, h, b) for s, h, b in t] == [("logreg", ["a", "b"], [["1", "2"]]), ("mlp", ["a", "b"], [["3", "4"]])]


def test_text_table_is_aligned_and_has_one_header_line():
    t = rt.Table("x", "Title", ["Name", "Value"], [["alpha", "1,234"], ["b", "5"]], source="run-1", notes=["n1"], warnings=["w1"])
    out = rt.render_text(t).splitlines()
    assert out[0] == "Title"
    widths = {len(line) for line in out[1:6]}
    assert len(widths) == 1                                  # every table line has the same width
    assert sum(line.startswith("├") for line in out) == 1    # a single line under the header
    assert "│ 1,234 │" in out[4] and "│     5 │" in out[5]   # numbers right-aligned
    assert "Source: run-1" in out and "Note: n1" in out and "WARNING: w1" in out


def test_long_cells_wrap_inside_their_column():
    t = rt.Table("x", "T", ["Case", "N"], [["a very long test case name that must wrap", "1"]], wrap={0: 12})
    lines = rt.render_text(t).splitlines()
    assert max(len(line) for line in lines) < 30 and sum("│" in line for line in lines) >= 4


def test_cnn_table_uses_current_files_only_and_has_no_warning_when_runs_match(tmp_path):
    write_cnn(tmp_path, [cnn_ok(1, "phase6_cnn_scaling-NEW"), cnn_ok(2, "phase6_cnn_scaling-NEW")], {"1": "phase6_cnn_scaling-NEW", "2": "phase6_cnn_scaling-NEW"})
    t = rt.t_phase6(tmp_path, rt.cited(tmp_path))
    assert [r[0] for r in t.rows] == ["1", "2"] and t.warnings == []
    assert t.rows[0][3] == "proved (3/3)" and t.rows[0][11] == "2.0" and t.rows[0][-1] == "NEW"


def test_cnn_table_warns_about_stale_files_and_shows_failures(tmp_path):
    killed = {"k": 16, "parameters": 12810, "fp32_test_accuracy": 0.9877, "status": "killed (memory limit or out-of-memory)",
              "failed_stage": "prove (image 0)", "peak_rss_mb": 19040.5, "run_id": "phase6_cnn_scaling-OLD", "circuit_rows": 953996, "logrows": 20}
    write_cnn(tmp_path, [killed], {"16": "phase6_cnn_scaling-NEW"})
    t = rt.t_phase6(tmp_path, rt.cited(tmp_path))
    assert t.rows[0][3].startswith("FAILED: killed") and "18.6" in t.rows[0]
    assert t.warnings == ["CNN k=16 comes from run phase6_cnn_scaling-OLD, but the thesis cites phase6_cnn_scaling-NEW"]


def test_missing_files_give_a_message_not_a_crash(tmp_path, capsys):
    assert rt.main(["--root", str(tmp_path), "--no-files"]) == 1
    out = capsys.readouterr().out
    assert "file not found" in out and "WARNING" in out


def test_files_are_written(tmp_path):
    write_cnn(tmp_path, [cnn_ok(1, "phase6_cnn_scaling-NEW")], {"1": "phase6_cnn_scaling-NEW"})
    rt.main(["--root", str(tmp_path)])
    out = tmp_path / "results" / "tables"
    html = (out / "results_tables.html").read_text()
    assert "<table>" in html and "Phase 6" in html
    assert (out / "phase6_cnn.csv").read_text().splitlines()[0].startswith("k,Parameters,FP32 accuracy,Status")
