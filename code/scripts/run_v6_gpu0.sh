#!/bin/bash
# GPU0: ETT 系列 + Exchange（20 组）
cd /mnt/ha/bd2/4.MPCformer
export PATH=/mnt/ha/bd2/miniconda3/envs/mygpu/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
for s in etth1 etth2 ettm1 ettm2 exchange; do
    echo "===== [GPU0] start $s $(date) ====="
    bash scripts/test_512_v6/$s.sh
    echo "===== [GPU0] done  $s $(date) ====="
done
echo "===== [GPU0] ALL FINISHED $(date) ====="
