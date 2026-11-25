#!/usr/bin/env bash
# Collect every result, doc and config the thesis-writing chat needs into one zip (read-only for the repo).
#   bash tools/gather_thesis_feed.sh            # refresh tables, then collect
#   bash tools/gather_thesis_feed.sh --reverify # also re-verify the 21 Phase 2 proofs first (~1 min, normal terminal)
# Output: ~/thesis_feed_<date>.zip  plus a list of what was found / missing.
# Not included (by design): artifacts/ (keys, SRS, proofs), data/, .venv*, results/run_all logs.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
STAMP=$(date +%Y%m%d-%H%M)
OUT="$HOME/thesis_feed_$STAMP"
rm -rf "$OUT"; mkdir -p "$OUT"
PY_ML=.venv-ml/bin/python; PY_EZ=.venv-ezkl/bin/python
[ -x "$PY_ML" ] || PY_ML=python3

echo "== 1. Refresh the readable tables"
"$PY_ML" analysis/results_tables.py > "$OUT/results_tables_console.txt" 2>&1
echo "   exit $? (1 = warnings, see results_tables_console.txt)"

if [ "${1:-}" = "--reverify" ]; then
  echo "== 1b. Re-verify the Phase 2 proofs"
  if [ -x "$PY_EZ" ]; then "$PY_EZ" analysis/reverify_proofs.py > "$OUT/reverify_console.txt" 2>&1; echo "   exit $?"
  else echo "   .venv-ezkl not found, skipped"; fi
fi

echo "== 2. Collect files"
found=0; missing=()
add() {  # add <path or glob>...
  local any=0
  for f in $1; do
    [ -e "$f" ] || continue
    any=1
    mkdir -p "$OUT/$(dirname "$f")"; cp -r "$f" "$OUT/$f"; found=$((found+1))
  done
  [ $any = 1 ] || missing+=("$1")
}
shopt -s nullglob globstar
# docs and configs
add "README.md"; add "docs/*.md"; add "configs/*"
for nb in $(find . -path ./.venv-ml -prune -o -path ./.venv-ezkl -prune -o -path ./artifacts -prune -o -iname "*notebook*" -type f -print); do add "${nb#./}"; done
# results (summaries, tables, figures; not the per-run raw folders)
add "results/environment.json"; add "results/phase1_hashes.json"; add "results/results.csv"; add "results/security_tests.csv"
add "results/tables/*"
add "results/phase1*"   # Phase 2-4 summaries are inside the cited run folders below
add "results/phase5/*.md"; add "results/phase5/*.csv"; add "results/phase5/*.json"; add "results/phase5/figures"
add "results/phase6/*.md"; add "results/phase6/cnn_k*.json"
add "results/phase8/*"
# environment records of the cited runs only
for d in results/runs/prepare_adult-* results/runs/train-* results/runs/export_onnx-* results/runs/mnist_cnn-*; do add "$d"; done
for rid in $(grep -o '"phase[^"]*-[0-9T]*Z"' configs/thesis_runs.json | tr -d '"' | sort -u); do add "results/runs/$rid"; done
# model and data code (architectures, preprocessing, splits)
add "models/train.py"; add "models/mnist_cnn.py"; add "models/prepare_adult.py"; add "models/adult_data.py"; add "models/export_onnx.py"
add "models/saved/*.json"; add "models/saved/*.md"   # training metrics, if saved there (no .onnx/.pt weights)

echo "== 3. Repository state"
{ echo "# git state ($STAMP)"; git log --oneline -15; echo; echo "tags:"; git tag -l; echo; echo "uncommitted:"; git status --short; } > "$OUT/git_state.txt" 2>&1

{ echo "Collected $found items on $STAMP from $ROOT"; echo; echo "Not found (fine if the phase writes elsewhere):"
  for m in "${missing[@]}"; do echo "  $m"; done; echo; echo "Files:"; (cd "$OUT" && find . -type f | sort); } > "$OUT/MANIFEST.txt"

(cd "$HOME" && rm -f "thesis_feed_$STAMP.zip" && zip -qr "thesis_feed_$STAMP.zip" "thesis_feed_$STAMP")
echo "== Done: $HOME/thesis_feed_$STAMP.zip ($(du -h "$HOME/thesis_feed_$STAMP.zip" | cut -f1), $found items)"
[ ${#missing[@]} -eq 0 ] || { echo "   not found:"; printf '     %s\n' "${missing[@]}"; }
echo "   Attach the zip, the handoff txt and ANSWERS.md to the thesis chat."
