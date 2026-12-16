#!/usr/bin/env bash
# Second review queue (runs after run_review.sh's first four arms). Stops at first failure.
#  A. correctness checks for int3_newq / int3_histq (cache readback + CUDA-graph counters)
#  B. crossed timing design: identical saved BF16 prefixes (L = 4k, 12k), continued 12,288 tokens under
#     {history BF16, history INT3} x {new writes BF16, new writes INT3}: bf16, int3_histq, int3_newq, int3
#  C. shared-token-bank attention probe on both checkpoints, with outlier-channel range-refit vs
#     restoration vs random-channel controls (entropy_matched.py --outlier-calibration)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
py="${PYTHON:-python3}"
for m in int3_newq int3_histq; do
  for c in readback graph; do
    echo "=== check $c $m"; "$py" check_review_modes.py $c --mode $m | grep '^{'
  done
done
out=runs/followup/review/crossed
for L in 4096 12288; do
  for m in bf16 int3_histq int3_newq int3; do
    echo "=== crossed L=$L $m"
    "$py" gen.py --model Qwen/Qwen3-8B --mode $m --out $out/$L/$m.jsonl --backend FLASH_ATTN --flash_attn_version 3 \
      --n_math 8 --n_mc 2 --prefix_traces runs/followup/layer0/bf16.jsonl --prefix_len $L \
      --max_tokens 12288 --max_model_len 34816
    echo "Completed crossed $L $m"
  done
done
for model in Qwen3-8B Qwen3-14B; do
  echo "=== probe $model"
  "$py" entropy_matched.py --model "Qwen/$model" \
    --trace-files runs/qwen3-8b/bf16.jsonl runs/qwen3-14b/bf16.jsonl \
    --n 12 --max-generated 8192 --outlier-calibration 512 --out "runs/followup/review/matched-$model.jsonl"
  echo "Completed probe $model"
done
echo ALLDONE
