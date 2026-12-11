#!/bin/bash
# v9 (TSMixer dropout=0.1) 串行接力：solar-96 -> weather-96
# 单实例：flock 防止重复启动
# 启动：cd /mnt/ha/bd2/4.MPCformer && setsid bash scripts/run_v9_final_chain.sh > logs_v9_final/driver.log 2>&1 < /dev/null &
set -u

LOCK=/tmp/v9_final_chain.lock
exec 9> "$LOCK"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] 已有实例在运行，退出"
  exit 1
fi

cd /mnt/ha/bd2/4.MPCformer || exit 1
mkdir -p logs_v9_final checkpoints_v9_final

COMMON="--is_training 1 --model MPCformer_v9 --features M --target OT --freq h \
--root_path ./dataset/ --seq_len 96 --label_len 48 --pred_len 96 \
--patch_len1 8 --patch_len2 16 --patch_len3 16 --stride1 8 --stride2 8 --stride3 8 \
--padding_patch end --revin 1 --affine 0 --subtract_last 0 --decomposition 1 --kernel_size 25 \
--Md 1 --individual 0 --d_model 128 --n_heads 16 --e_layers 3 --d_layers 1 --d_ff 256 \
--dropout 0.2 --embed timeF --activation gelu --fc_dropout 0.2 --head_dropout 0.0 \
--tsmixer_dropout 0.1 --train_epochs 100 --num_workers 0 --itr 1 --checkpoints ./checkpoints_v9_final/"

echo "[$(date '+%F %T')] START solar-96 v9 dropout=0.1"
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n mygpu python -u run_longExp.py \
  $COMMON --model_id solar_96_96_v9_dp01 --data Solar --data_path solar_AL.txt \
  --enc_in 137 --dec_in 7 --c_out 7 --hidden_layer 128 --batch_size 64 \
  --learning_rate 0.0001 --loss mse --lradj TST --pct_start 0.2 --patience 10 --des v9dp01solar \
  > logs_v9_final/solar_96_96_dp01.log 2>&1
echo "[$(date '+%F %T')] DONE solar-96 rc=$?"

echo "[$(date '+%F %T')] START weather-96 v9 dropout=0.1"
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n mygpu python -u run_longExp.py \
  $COMMON --model_id weather_96_96_v9_dp01 --data custom --data_path weather.csv \
  --enc_in 21 --dec_in 7 --c_out 7 --hidden_layer 128 --batch_size 128 \
  --learning_rate 0.0001 --loss l1 --lradj type3 --pct_start 0.3 --patience 10 --des v9dp01weather \
  > logs_v9_final/weather_96_96_dp01.log 2>&1
echo "[$(date '+%F %T')] DONE weather-96 rc=$?"
echo "[$(date '+%F %T')] ALL DONE"
