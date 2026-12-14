#!/bin/bash
# Matched-trace distortion probe (all quantizers applied to the same BF16 traces), both models.
cd /mnt/nvme_disk2/User_data/st57230b/kv_quant
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=7
python entropy_matched.py --model Qwen/Qwen3-8B --runs runs/qwen3-8b --n 32 --out results/matched_qwen3-8b.jsonl > logs/matched_8b.log 2>&1
echo "$(date) MATCHED 8B DONE" >> logs/progress.txt
python entropy_matched.py --model Qwen/Qwen3-14B --runs runs/qwen3-14b --n 32 --out results/matched_qwen3-14b.jsonl > logs/matched_14b.log 2>&1
echo "$(date) MATCHED 14B DONE" >> logs/progress.txt
