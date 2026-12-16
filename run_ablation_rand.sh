#!/bin/bash
cd ~/annosynth/TF-IDG
R=~/annosynth/results/tfidg/estimator_precision
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 2 > $R/gpu_mem_rand.csv &
SMI=$!
for cfg in "D_random_fp32 1" "B_random_fp16 0"; do set -- $cfg
  echo "[ablation] start $1 $(date -u +%H:%M:%S)"
  TFIDG_OUT=$R/$1 TFIDG_ESTIMATOR=random TFIDG_FP32_ATTENTION=$2 TFIDG_FP32_GUIDANCE=$2 .venv/bin/python tfidg_five_ablation.py > $R/$1.log 2>&1
  echo "[ablation] end $1 rc=$? $(date -u +%H:%M:%S) warn=$(grep -c "\[warn\]" $R/$1.log)"
done
kill $SMI
