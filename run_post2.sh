#!/bin/bash
# Runs after run_all.sh: 14B INT3 generation, then attention entropy/KL for both models.
cd /mnt/nvme_disk2/User_data/st57230b/kv_quant
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=7
until grep -q "ALL DONE" logs/progress.txt 2>/dev/null; do sleep 60; done
python gen.py --model Qwen/Qwen3-14B --mode int3 --out runs/qwen3-14b/int3.jsonl \
   --n_math 8 --n_mc 2 --max_tokens 32768 > logs/qwen3-14b_int3.log 2>&1
echo "$(date) finished qwen3-14b int3 exit=$?" >> logs/progress.txt
python entropy.py --model Qwen/Qwen3-8B --runs runs/qwen3-8b --modes bf16,fp8,int4,int3,int2 \
   --per_mode 40 --out results/entropy_qwen3-8b.jsonl > logs/entropy_8b.log 2>&1
echo "$(date) ENTROPY 8B DONE exit=$?" >> logs/progress.txt
python entropy.py --model Qwen/Qwen3-14B --runs runs/qwen3-14b --modes bf16,fp8,int4,int3 \
   --per_mode 24 --out results/entropy_qwen3-14b.jsonl > logs/entropy_14b.log 2>&1
echo "$(date) ENTROPY 14B DONE exit=$?" >> logs/progress.txt
echo "$(date) POST DONE" >> logs/progress.txt
