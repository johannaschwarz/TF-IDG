#!/bin/bash
# Estimator / precision ablation on the 5 presentation defects. Runs the configs one after another.
cd ~/annosynth/TF-IDG
R=~/annosynth/results/tfidg/estimator_precision
mkdir -p $R
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 2 > $R/gpu_mem.csv &
SMI=$!
run() {  # name estimator fp32_attention fp32_guidance
  echo "[ablation] start $1 $(date -u +%H:%M:%S)"
  TFIDG_OUT=$R/$1 TFIDG_ESTIMATOR=$2 TFIDG_FP32_ATTENTION=$3 TFIDG_FP32_GUIDANCE=$4 \
    .venv/bin/python tfidg_five_ablation.py > $R/$1.log 2>&1
  echo "[ablation] end $1 rc=$? $(date -u +%H:%M:%S) warn=$(grep -c '\[warn\]' $R/$1.log)"
}
run B_random_fp16 random 0 0
run A_pretrained_fp32 anydoor 1 1
run C_pretrained_fp16 anydoor 0 0
run D_random_fp32 random 1 1
kill $SMI
echo "[ablation] all done"
