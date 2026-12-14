#!/usr/bin/env bash
# Independent arms run in separate vLLM processes. This launcher targets an H100 by default.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

stage="${1:-}"
if [[ $# -gt 2 || "${2:-}" != "" && "${2:-}" != "--dry-run" ]]; then
    echo "Usage: bash run_followup.sh {verify|layer0-smoke|layer0|layer45|landmarks|fp8} [--dry-run]" >&2
    exit 2
fi
dry_run="${2:-}"
python="${PYTHON:-python3}"
model="${MODEL:-Qwen/Qwen3-8B}"
data="${DATA:-data/problems.jsonl}"
base="${RUN_DIR:-runs/followup}/$stage"
revision=()
if [[ -n "${REVISION:-}" ]]; then revision=(--revision "$REVISION"); fi
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""

run() {
    if [[ "$dry_run" == "--dry-run" ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

generate() {
    local output="$1" mode="$2"
    shift 2
    run "$python" gen.py --model "$model" "${revision[@]}" --data "$data" --mode "$mode" \
        --out "$output/$mode.jsonl" --backend FLASH_ATTN --flash_attn_version "${FLASH_ATTN_VERSION:-3}" \
        --n_math 8 --n_mc 2 "$@"
}

case "$stage" in
    verify)
        for mode in bf16 int3 int3_skip0 int3_skipk0 int3_skipv0 int3_only0 int3_onlyk0 int3_onlyv0 fp8_sim; do
            run "$python" verify_quant.py vllm --mode "$mode" "${revision[@]}" --record --eager --out-dir "$base"
        done
        ;;
    layer0|layer0-smoke)
        budgets=()
        if [[ "$stage" == "layer0-smoke" ]]; then
            budgets=(--limit 2 --max_tokens 256 --max_num_seqs 2 --enforce_eager)
        fi
        # Both factorials share the endpoint controls. Layer 18 is the equal-layer-cost control.
        for mode in bf16 int3 int3_skip0 int3_skipk0 int3_skipv0 int3_only0 int3_onlyk0 int3_onlyv0 int3_skip18; do
            generate "$base" "$mode" "${budgets[@]}"
        done
        ;;
    layer45)
        for mode in bf16 int3 int3_skipk0 int3_skipk0-4 int3_skipk0-5 int3_skipk0-4-5; do
            generate "$base" "$mode"
        done
        ;;
    landmarks)
        source="${PREFIX_TRACES:-runs/qwen3-8b/bf16.jsonl.gz}"
        for landmark in ${LANDMARKS:-2048 4096 6144 8192 12288 16384}; do
            for mode in bf16 int3 int3_skipk0; do
                generate "$base/$landmark" "$mode" --max_tokens 4096 --max_model_len 34816 \
                    --prefix_traces "$source" --prefix_len "$landmark"
            done
        done
        ;;
    fp8)
        for mode in bf16 fp8_sim fp8; do
            generate "$base" "$mode"
        done
        ;;
    *)
        echo "Usage: bash run_followup.sh {verify|layer0-smoke|layer0|layer45|landmarks|fp8} [--dry-run]" >&2
        exit 2
        ;;
esac
