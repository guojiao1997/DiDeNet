#!/bin/bash
# GPU0 补跑队列：electricity×4、exchange×4、ETTm2-96、traffic-96
# 阈值已从 >7 调到 >10：exchange（8变量）将自动关闭 ChannelMix
cd /mnt/ha/bd2/4.MPCformer
export PATH=/mnt/ha/bd2/miniconda3/envs/mygpu/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "===== [GPU0-RERUN] start electricity $(date) ====="
bash scripts/test_512_v6/electricity.sh
echo "===== [GPU0-RERUN] done electricity $(date) ====="

echo "===== [GPU0-RERUN] start exchange $(date) ====="
bash scripts/test_512_v6/exchange.sh
echo "===== [GPU0-RERUN] done exchange $(date) ====="

echo "===== [GPU0-RERUN] start ETTm2-96 $(date) ====="
python -u run_longExp.py \
  --random_seed 2021 --is_training 1 --root_path ./dataset/ --data_path ETTm2.csv \
  --model_id ETTm2_512_96 --model MPCformer_v6 --data ETTm2 --features M \
  --seq_len 512 --label_len 48 --pred_len 96 --enc_in 7 --e_layers 3 \
  --n_heads 16 --d_model 128 --d_ff 256 --dropout 0.2 --fc_dropout 0.2 \
  --head_dropout 0 --des Exp --patch_len1 16 --patch_len2 42 \
  --stride1 8 --stride2 24 --hidden_layer 128 --patience 20 \
  --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 \
  --batch_size 128 --learning_rate 0.0001 --lradj TST --pct_start 0.4 \
  > logs_v6/LongForecasting/MPCformer_v6_ETTm2_512_96.log 2>&1
echo "===== [GPU0-RERUN] done ETTm2-96 $(date) ====="

echo "===== [GPU0-RERUN] start traffic-96 $(date) ====="
python -u run_longExp.py \
  --random_seed 2021 --is_training 1 --root_path ./dataset/ --data_path traffic.csv \
  --model_id traffic_512_96 --model MPCformer_v6 --data custom --features M \
  --seq_len 512 --label_len 48 --pred_len 96 --enc_in 862 --e_layers 3 \
  --n_heads 16 --d_model 128 --d_ff 256 --dropout 0.2 --fc_dropout 0.2 \
  --head_dropout 0 --des Exp --patch_len1 16 --patch_len2 24 \
  --stride1 8 --stride2 8 --hidden_layer 32 --patience 10 \
  --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 \
  --batch_size 8 --learning_rate 0.0001 --lradj TST --pct_start 0.2 \
  --train_epochs 100 \
  > logs_v6/LongForecasting/MPCformer_v6_traffic_512_96.log 2>&1
echo "===== [GPU0-RERUN] done traffic-96 $(date) ====="

echo "===== [GPU0-RERUN] ALL FINISHED $(date) ====="
