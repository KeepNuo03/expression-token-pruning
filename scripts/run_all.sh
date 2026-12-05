#!/usr/bin/env bash
# Every poster experiment in order. Usage: scripts/run_all.sh QWEN25_VL_7B_DIR QWEN2_VL_7B_DIR samples.jsonl
set -euo pipefail
M25=$1; M2=$2; S=$3; OUT=results/raw
run() { python -m eval.run --samples "$S" "$@"; }

# Main comparison and extended baselines (Qwen2.5-VL-7B, 20/30/50/75% kept)
for m in full ours fastv sparsevlm feather hawk vlm_pruner; do
  run --model "$M25" --method $m --out $OUT/qwen25_$m.jsonl
done
# Ablations and the block-8 final choice (20% kept)
for m in ours_last_query ours_topk ours_early_lock; do
  run --model "$M25" --method $m --ratios 0.2 --out $OUT/qwen25_$m.jsonl
done
# Qwen2-VL-7B transfer
run --model "$M2" --family qwen2 --method full --out $OUT/qwen2_full.jsonl
for m in ours feather; do
  run --model "$M2" --family qwen2 --method $m --ratios 0.2 0.5 --out $OUT/qwen2_$m.jsonl
done
for m in fastv sparsevlm vlm_pruner; do
  run --model "$M2" --family qwen2 --method $m --ratios 0.5 --out $OUT/qwen2_$m.jsonl
done
# FLOPs and latency (Qwen2.5-VL-7B)
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m eval.cost --model "$M25" --samples "$S" --out $OUT/cost.jsonl

python -m eval.summarize $OUT/qwen25_*.jsonl $OUT/cost.jsonl --out results/qwen25
python -m eval.summarize $OUT/qwen2_*.jsonl --out results/qwen2
