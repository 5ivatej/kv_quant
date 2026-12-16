#!/usr/bin/env bash
# Reviewer-requested experiments, run sequentially on one GPU (priority order). Stops at first failure.
#  1. KIVI-style per-channel keys at INT3 (8B, 14B)  -> does the 8B/14B gap disappear?
#  2. Attention-sink control: token-0 keys BF16 in all layers, rest INT3 (8B) -> sink vs layer-0 channels
#  3. 14B layer-0 key rescue at INT3 -> is 14B's silent loss from the same layer?
#  4. Length vs accumulation: continue BF16 prefixes (L = 4k, 8k, 16k) under INT3 for 12k tokens
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
py="${PYTHON:-python3}"
out=runs/followup/review
common=(--backend FLASH_ATTN --flash_attn_version 3 --n_math 8 --n_mc 2)
g() { echo "=== $*"; "$py" gen.py "$@" "${common[@]}"; echo "Completed $2 $4"; }

g --model Qwen/Qwen3-8B  --mode int3_kivi  --out $out/8b/int3_kivi.jsonl  --block_size 32
g --model Qwen/Qwen3-14B --mode int3_kivi  --out $out/14b/int3_kivi.jsonl --block_size 32
g --model Qwen/Qwen3-8B  --mode int3_sinkk --out $out/8b/int3_sinkk.jsonl
g --model Qwen/Qwen3-14B --mode int3_skipk0 --out $out/14b/int3_skipk0.jsonl
for L in 4096 8192 16384; do
  g --model Qwen/Qwen3-8B --mode int3 --out $out/landmarks/$L/int3.jsonl \
    --prefix_traces runs/followup/layer0/bf16.jsonl --prefix_len $L --max_tokens 12288 --max_model_len 34816
done
echo ALLDONE
