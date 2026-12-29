#!/usr/bin/env bash
# HISTORICAL: this is the exact queue that produced the archived (unguarded) crossed runs. It rewrites the
# tracked prefix bank and its preflight lacks the post-branch (--late) preemption case. For a rerun use
# run_crossed_guarded.sh instead.
# Second/third review queue (starts after run_review.sh's first four arms). Stops at first failure.
#  A. step-by-step K/V cache invariants for the history/new-write modes (eager, chunked prefill with 1-token
#     remainders, with and without forced preemption + recompute) on the production checkpoint
#  B. crossed timing design on ONE common population (BF16 traces longer than 12,288 tokens, eligible at both
#     landmarks): exact BF16 latent history up to L, then 12,288 tokens under
#        bf16 | int3_newq (history BF16, new INT3) | int3_histt (history transcoded to INT3 at the branch,
#        new BF16) | int3_allt (history transcoded, new INT3)
#     All arms eager and without prefix caching (no graph-replay labelling, no shared prompt blocks).
#  C. KIVI page-size control: plain INT3 with the same 32-token pages as the int3_kivi arms
#  D. shared-token-bank attention probe on both checkpoints (range refit vs restoration vs random channels)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
export TMPDIR="${TMPDIR:-$PWD/.tmp}"; mkdir -p "$TMPDIR"
py="${PYTHON:-python3}"
REV8=b968826d9c46dd6066d109eabc6255188de91218
REV14=40c069824f4251a91eefaf281ebe4c544efd3e18
for m in int3_newq int3_histt int3_allt; do
  for pre in "" --preempt; do
    echo "=== check online $m $pre"; "$py" check_review_modes.py online --mode $m $pre | grep '^{'
  done
done
out=runs/followup/review/crossed
# common population: fresh BF16 follow-up traces longer than the later landmark (eligible at both L)
"$py" - <<'PY'
import gzip, json
from trace_io import read_jsonl
with gzip.open("runs/followup/review/crossed/prefix_common.jsonl.gz", "wt") as f:
    n = sum(f.write(json.dumps(r) + "\n") > 0 for r in read_jsonl("runs/followup/layer0/bf16.jsonl") if r["n_tokens"] > 12288)
assert n == 371, n
PY
for L in 4096 12288; do
  for m in bf16 int3_newq int3_histt int3_allt; do
    echo "=== crossed L=$L $m"
    "$py" gen.py --model Qwen/Qwen3-8B --revision $REV8 --mode $m --out $out/$L/$m.jsonl \
      --backend FLASH_ATTN --flash_attn_version 3 --n_math 8 --n_mc 2 --enforce_eager --no_prefix_caching \
      --prefix_traces $out/prefix_common.jsonl.gz --prefix_len $L --max_tokens 12288 --max_model_len 34816
    echo "Completed crossed $L $m"
  done
done
echo "=== kivi page-size control"
"$py" gen.py --model Qwen/Qwen3-8B --revision $REV8 --mode int3 --block_size 32 \
  --out runs/followup/review/8b/int3_bs32.jsonl --backend FLASH_ATTN --flash_attn_version 3 --n_math 8 --n_mc 2
echo "Completed control 8B int3_bs32"
for model in Qwen3-8B Qwen3-14B; do
  echo "=== probe $model"
  "$py" entropy_matched.py --model "Qwen/$model" \
    --trace-files runs/qwen3-8b/bf16.jsonl runs/qwen3-14b/bf16.jsonl \
    --n 12 --max-generated 8192 --outlier-calibration 512 --out "runs/followup/review/matched-$model.jsonl"
  echo "Completed probe $model"
done
"$py" gen.py --model Qwen/Qwen3-14B --revision $REV14 --mode int3 --block_size 32 \
  --out runs/followup/review/14b/int3_bs32.jsonl --backend FLASH_ATTN --flash_attn_version 3 --n_math 8 --n_mc 2
echo "Completed control 14B int3_bs32"
echo ALLDONE
