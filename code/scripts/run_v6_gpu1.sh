#!/bin/bash
# GPU1: Electricity / Weather / Traffic / Solar（16 组）
cd /mnt/ha/bd2/4.MPCformer
export PATH=/mnt/ha/bd2/miniconda3/envs/mygpu/bin:$PATH
export CUDA_VISIBLE_DEVICES=1
for s in electricity weather traffic solar_energy; do
    echo "===== [GPU1] start $s $(date) ====="
    bash scripts/test_512_v6/$s.sh
    echo "===== [GPU1] done  $s $(date) ====="
done
echo "===== [GPU1] ALL FINISHED $(date) ====="
