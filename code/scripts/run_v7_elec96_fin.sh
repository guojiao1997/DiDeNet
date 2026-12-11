#!/bin/bash
# v7 electricity-96，MSE 目标，与原版基线口径一致；flock 防重复启动
cd /mnt/ha/bd2/4.MPCformer
exec 9>/tmp/lock_v7mse_fin
flock -n 9 || { echo "已有 v7 实例在跑，退出"; exit 0; }

mkdir -p logs_v7_mse/LongForecasting checkpoints_v7_mse

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1 \
/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python -u run_longExp.py \
    --random_seed 2021 --is_training 1 --root_path ./dataset/ \
    --data_path electricity.csv --model_id Electricity_512_96_v7mse_fin \
    --model MPCformer_v7 --data custom --features M --seq_len 512 --pred_len 96 \
    --enc_in 321 --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 \
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0 --des Exp \
    --train_epochs 100 --patience 10 --lradj TST --pct_start 0.2 \
    --patch_len1 16 --patch_len2 32 --stride1 8 --stride2 24 \
    --hidden_layer 8 --channel_mix 1 --loss mse --checkpoints ./checkpoints_v7_mse/ \
    --itr 1 --batch_size 32 --learning_rate 0.0001 \
    > logs_v7_mse/LongForecasting/MPCformer_v7_Electricity_512_96_fin.log 2>&1
