#!/bin/bash
# Re-run of the original config (random estimator, fp16) after run_ablation.sh finishes.
while pgrep -f "[r]un_ablation.sh" > /dev/null; do sleep 20; done
cd ~/annosynth/TF-IDG
R=~/annosynth/results/tfidg/estimator_precision
rm -rf $R/B_random_fp16
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 2 > $R/gpu_mem_B.csv &
SMI=$!
echo "[ablation] start B_random_fp16 $(date -u +%H:%M:%S)"
TFIDG_OUT=$R/B_random_fp16 TFIDG_ESTIMATOR=random TFIDG_FP32_ATTENTION=0 TFIDG_FP32_GUIDANCE=0 \
  .venv/bin/python tfidg_five_ablation.py > $R/B_random_fp16.log 2>&1
echo "[ablation] end B_random_fp16 rc=$? $(date -u +%H:%M:%S) warn=$(grep -c '\[warn\]' $R/B_random_fp16.log)"
kill $SMI
