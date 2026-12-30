#!/usr/bin/env bash
# Guarded rerun of the crossed history x new-write design (Qwen3-8B), replacing the archived exploratory runs.
#  - Reads the archived prefix bank read-only (verifies its sha256); writes to a FRESH directory.
#  - Preflight: post-branch (--late) preemption checks for both INT3-history modes must PASS: stored history equals
#    Q(original BF16 prefill), per layer and per tensor (K, V), within that tensor's own BF16 recompute drift.
#  - gen.py enables kvq.split_at_branch for histt/allt and records per-request preemptions (total, after branch).
# Usage: bash run_crossed_guarded.sh [--dry-run]     (env: OUT, ARMS, PYTHON)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
export TMPDIR="${TMPDIR:-$PWD/.tmp}"; mkdir -p "$TMPDIR"
py="${PYTHON:-python3}"
run() { if [[ "${1:-}" == "--dry-run" ]]; then shift; echo "+ $*"; else "$@"; fi; }
DRY=""; [[ "${1:-}" == "--dry-run" ]] && DRY="--dry-run"
REV8=b968826d9c46dd6066d109eabc6255188de91218
BANK=runs/followup/review/crossed/prefix_common.jsonl.gz
BANK_SHA=98fa41cc6af1ab1a19757e5b3682e95fe16d2c7de55e91e28295f8f5a77f6079
OUT="${OUT:-runs/followup/review/crossed_guarded}"
ARMS="${ARMS:-bf16 int3_newq int3_histt int3_allt}"
echo "$BANK_SHA  $BANK" | sha256sum -c -
if [[ -e "$OUT" && -z "$DRY" ]]; then echo "refusing to reuse existing $OUT; choose a fresh OUT" >&2; exit 1; fi
for m in int3_histt int3_allt; do
  echo "=== preflight online $m --preempt --late"
  run $DRY "$py" check_review_modes.py online --model Qwen/Qwen3-8B --mode $m --preempt --late
done
for L in 4096 12288; do
  for m in $ARMS; do
    echo "=== crossed L=$L $m"
    run $DRY "$py" gen.py --model Qwen/Qwen3-8B --revision $REV8 --mode $m --out "$OUT/$L/$m.jsonl" \
      --backend FLASH_ATTN --flash_attn_version 3 --n_math 8 --n_mc 2 --enforce_eager --no_prefix_caching \
      --prefix_traces "$BANK" --prefix_len $L --max_tokens 12288 --max_model_len 34816
    run $DRY gzip -kfn "$OUT/$L/$m.jsonl"     # analysis reads the archived-format .jsonl.gz
  done
done
echo "ALLDONE"
echo "analyze with: $py review_table.py --crossed_dir $OUT --require_guard && $py crossed_incidence.py --crossed_dir $OUT --require_guard"
