#!/bin/bash
# V8 快速验证：共享编码器 + 输出空间 rank=8 TSMixer
# 只跑 3 个关键数据集，验证 v8 是否修复了 v6 的高维退化

export CUDA_VISIBLE_DEVICES=0

LOG_DIR="logs_v8_test"
mkdir -p ${LOG_DIR}

# ========== Electricity 96_96 (高维，CCM 极其重要) ==========
# 原版: mse=0.158, v6: mse=0.187 (+18%), 目标: v8 ≤ 0.165
python run_longExp.py \
    --model MPCformer_v8 \
    --data Electricity \
    --data_path electricity.csv \
    --model_id Elec_lb96_v8 \
    --seq_len 96 --pred_len 96 \
    --patch_len1 16 --patch_len2 32 --stride1 8 --stride2 24 \
    --d_model 128 --n_heads 16 --e_layers 3 --d_ff 256 \
    --hidden_layer 8 \
    --train_epochs 100 --patience 10 --batch_size 32 \
    --learning_rate 0.0001 --lradj TST --pct_start 0.2 \
    --loss mse --decomposition 1 --Md 1 \
    --channel_mix 0 \
    2>&1 | tee ${LOG_DIR}/MPCformer_v8_Electricity_96_96.log

# ========== weather 96_96 (中维，CCM 正贡献) ==========
# 原版: mse=0.164, v6: mse=0.169 (+3%), 目标: v8 ≤ 0.166
python run_longExp.py \
    --model MPCformer_v8 \
    --data weather \
    --data_path weather.csv \
    --model_id weather_lb96_v8 \
    --seq_len 96 --pred_len 96 \
    --patch_len1 8 --patch_len2 16 --stride1 8 --stride2 8 \
    --d_model 128 --n_heads 16 --e_layers 3 --d_ff 256 \
    --hidden_layer 128 \
    --train_epochs 100 --patience 20 --batch_size 128 \
    --learning_rate 0.0001 --lradj TST --pct_start 0.2 \
    --loss mse --decomposition 1 --Md 1 \
    --channel_mix 0 \
    2>&1 | tee ${LOG_DIR}/MPCformer_v8_weather_96_96.log

# ========== ETTh1 96_96 (低维，CCM 可有可无) ==========
# 原版: mse=0.382, v6: mse=0.382 (持平), 目标: v8 ≈ 0.382
python run_longExp.py \
    --model MPCformer_v8 \
    --data ETTh1 \
    --data_path ETTh1.csv \
    --model_id ETTh1_lb96_v8 \
    --seq_len 96 --pred_len 96 \
    --patch_len1 8 --patch_len2 16 --stride1 4 --stride2 8 \
    --d_model 16 --n_heads 4 --e_layers 3 --d_ff 128 \
    --hidden_layer 512 \
    --train_epochs 100 --patience 100 --batch_size 128 \
    --learning_rate 0.0001 --lradj type3 --pct_start 0.3 \
    --loss mse --decomposition 1 --Md 1 \
    --channel_mix 0 \
    2>&1 | tee ${LOG_DIR}/MPCformer_v8_ETTh1_96_96.log

echo "V8 快速验证完成！结果在 ${LOG_DIR}/"
