#!/bin/bash
cd /mnt/nvme_disk2/User_data/st57230b/kv_quant; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=7 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
L=logs/verify.log; : > $L
for args in "--mode bf16" "--mode int3_skip0-1-2-3-4-5-6-7-8-9-10-11-12-13-14-15-16-17-18-19-20-21-22-23-24-25-26-27-28-29-30-31-32-33-34-35" \
            "--mode int8" "--mode int4" "--mode int3" "--mode int2" \
            "--mode int3 --eager --record" "--mode int3_skip0 --eager --record"; do
  echo "=== $args" >> $L; python verify_quant.py vllm $args >> $L 2>&1 || echo "FAILED $args" >> $L
done
echo "=== hf" >> $L; python verify_quant.py hf >> $L 2>&1 || echo "FAILED hf" >> $L
echo ALLDONE >> $L
