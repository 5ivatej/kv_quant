#!/bin/bash
# Causal ablation: Qwen3-8B INT3 with one layer's KV kept in BF16 (layer 0 = distortion hotspot; layer 18 = control).
cd /mnt/nvme_disk2/User_data/st57230b/kv_quant
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=7 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
for m in int3_skip0 int3_skip18; do
  python gen.py --model Qwen/Qwen3-8B --mode $m --out runs/qwen3-8b/$m.jsonl \
     --n_math 8 --n_mc 2 --max_tokens 32768 > logs/qwen3-8b_$m.log 2>&1
  echo "$(date) finished qwen3-8b $m exit=$?" >> logs/progress.txt
done
echo "$(date) ABLATION DONE" >> logs/progress.txt
