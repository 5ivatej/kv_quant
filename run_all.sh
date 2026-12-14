#!/bin/bash
# Full sweep on GPU 7. Resumable: re-running skips finished (id,sample) pairs.
cd /mnt/nvme_disk2/User_data/st57230b/kv_quant
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=7
mkdir -p logs runs/qwen3-8b runs/qwen3-14b

run() {  # model tag mode
  python gen.py --model "$1" --mode "$3" --out "runs/$2/$3.jsonl" \
      --n_math 8 --n_mc 2 --max_tokens 32768 > "logs/$2_$3.log" 2>&1
  echo "$(date) finished $2 $3 exit=$?" >> logs/progress.txt
}

for m in bf16 fp8 int4 int3 int2; do run Qwen/Qwen3-8B qwen3-8b $m; done
for m in bf16 fp8 int4; do run Qwen/Qwen3-14B qwen3-14b $m; done
echo "$(date) ALL DONE" >> logs/progress.txt
