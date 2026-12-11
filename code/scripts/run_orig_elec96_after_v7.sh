#!/bin/bash
# 目的：复现原版 MPCformer 在 electricity pred_len=96 的结果（基线日志为 mse 0.1273 / mae 0.2230）
# 关键点：基线是用 MSE 目标训练的，因此这里显式传 --loss mse
# 调度：等 GPU0 上 v7 的 electricity-96（PID 2997324）结束后自动接上，避免抢显存
cd /mnt/ha/bd2/4.MPCformer

mkdir -p logs_orig_repro/LongForecasting
mkdir -p checkpoints_orig_repro

LOG=logs_orig_repro/LongForecasting/MPCformer_Electricity_512_96_repro.log
if [ -f "$LOG" ]; then
    echo "已存在 $LOG，跳过，避免重复启动"
    exit 0
fi

echo "[watcher] 等待 PID 2997324 结束 ... $(date)"
while kill -0 2997324 2>/dev/null; do
    sleep 120
done
echo "[watcher] PID 2997324 已结束，60s 后启动复现实验 $(date)"
sleep 60

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python -u run_longExp.py \
    --random_seed 2021 \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path electricity.csv \
    --model_id Electricity_512_96_origrepro \
    --model MPCformer \
    --data custom \
    --features M \
    --seq_len 512 \
    --pred_len 96 \
    --enc_in 321 \
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --des Exp \
    --train_epochs 100 \
    --patience 10 \
    --lradj TST \
    --pct_start 0.2 \
    --patch_len1 16 \
    --patch_len2 32 \
    --stride1 8 \
    --stride2 24 \
    --hidden_layer 8 \
    --loss mse \
    --checkpoints ./checkpoints_orig_repro/ \
    --itr 1 \
    --batch_size 32 \
    --learning_rate 0.0001 > $LOG 2>&1

echo "[watcher] 复现实验结束 $(date)"
