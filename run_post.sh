#!/bin/bash
cd /mnt/nvme_disk2/User_data/st57230b/kv_quant
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=7
until grep -q "ALL DONE" logs/progress.txt 2>/dev/null; do sleep 60; done
python entropy.py --model Qwen/Qwen3-8B --runs runs/qwen3-8b --modes bf16,fp8,int4,int3,int2 \
   --per_mode 48 --out results/entropy_qwen3-8b.jsonl > logs/entropy_8b.log 2>&1
echo "$(date) ENTROPY DONE exit=$?" >> logs/progress.txt
