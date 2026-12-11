#!/bin/bash
# v6 electricity-96 用 MSE 训练，与原版口径对齐的验证实验
# GPU1 空闲，直接启动；原版复现占用 GPU0
cd /mnt/ha/bd2/4.MPCformer
mkdir -p logs_v6_mse/LongForecasting checkpoints_v6_mse

CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python -u run_longExp.py \
    --random_seed 2021 \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path electricity.csv \
    --model_id Electricity_512_96_mse \
    --model MPCformer_v6 \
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
    --channel_mix 1 \
    --loss mse \
    --checkpoints ./checkpoints_v6_mse/ \
    --itr 1 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    > logs_v6_mse/LongForecasting/MPCformer_v6_Electricity_512_96_mse.log 2>&1

echo "[v6_mse] electricity-96 结束 $(date)"
