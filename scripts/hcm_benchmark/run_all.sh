#!/usr/bin/env bash
# Full HCM-VPR benchmark: zero-shot baselines, HCM adaptation of AnyLoc / CliqueMining / MegaLoc,
# scoring with scripts/evaluate_vpr.py and the summary tables. Every step is skipped if its output
# exists, so the script can be re-run after an interruption. Run from the repo root (Git Bash):
#   bash scripts/hcm_benchmark/run_all.sh
set -euo pipefail
export PYTHONUTF8=1 TQDM_DISABLE=1
PY=.venv/Scripts/python.exe
S=scripts/hcm_benchmark
B=outputs/hcm_benchmark
LR=${LR:-1e-5}
mkdir -p $B/logs

step() { echo "[$(date +%H:%M:%S)] $*"; }
extract() { local run=$1; shift; step "extract $run"; $PY -u $S/extract.py --run "$run" "$@" > $B/logs/$run.log 2>&1; tail -n2 $B/logs/$run.log; }
finetune() {
  local model=$1 out=$B/finetune/$1_lr$LR
  if [ ! -f "$out/summary.json" ]; then
    step "fine-tune $model (lr $LR)"
    $PY -u $S/finetune.py --model "$model" --lr "$LR" --out "$out" > $B/logs/finetune_${model}_lr$LR.log 2>&1
  fi
  tail -n1 "$out/summary.json"; echo
}

# 1. zero-shot baselines (released weights / vocabularies)
extract megaloc --method megaloc
extract cliquemining --method cliquemining
extract megaloc_ft_v19 --method megaloc --weights outputs/megaloc-fine-tune-v19/megaloc_vietnam/megaloc_hcm_best.pt

# 2. CliqueMining fine-tuned on HCM train
finetune cliquemining
extract cliquemining_ft --method cliquemining --weights $B/finetune/cliquemining_lr$LR/best.pt

# 3. AnyLoc: released 'urban' vocabulary vs vocabulary built from HCM train images
extract anyloc_urban --method anyloc --domain urban
if [ ! -f $B/anyloc_vocab/c_centers.pt ]; then
  step "AnyLoc HCM vocabulary"; $PY -u $S/anyloc_vocab.py > $B/logs/anyloc_vocab.log 2>&1
fi
extract anyloc_hcm --method anyloc --vocab $B/anyloc_vocab/c_centers.pt
# AnyLoc map-specific vocabulary: k-means on the unlabelled reference images of each split
for split in val test; do
  if [ ! -f $B/anyloc_vocab_${split}_db/c_centers.pt ]; then
    step "AnyLoc ${split}_database vocabulary"
    $PY -u $S/anyloc_vocab.py --source ${split}_database --patches 64 --out $B/anyloc_vocab_${split}_db \
      > $B/logs/anyloc_vocab_${split}_db.log 2>&1
  fi
  extract anyloc_map --method anyloc --vocab $B/anyloc_vocab_${split}_db/c_centers.pt \
    --splits ${split}_queries ${split}_database
done

# 4. MegaLoc fine-tuned with the same recipe
finetune megaloc
extract megaloc_ft --method megaloc --weights $B/finetune/megaloc_lr$LR/best.pt

step "tables"
$PY -u $S/make_table.py
