#!/bin/bash
# 补跑 traffic-720 (OOM) + solar×4 (未启动)
cd /mnt/ha/bd2/4.MPCformer
export PATH=/mnt/ha/bd2/miniconda3/envs/mygpu/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "===== [GPU0-MOPUP] start traffic-720 $(date) ====="
python -u run_longExp.py \
  --random_seed 2021 --is_training 1 --root_path ./dataset/ --data_path traffic.csv \
  --model_id traffic_512_720 --model MPCformer_v6 --data custom --features M \
  --seq_len 512 --label_len 48 --pred_len 720 --enc_in 862 --e_layers 3 \
  --n_heads 16 --d_model 128 --d_ff 256 --dropout 0.2 --fc_dropout 0.2 \
  --head_dropout 0 --des Exp --patch_len1 16 --patch_len2 64 \
  --stride1 8 --stride2 64 --hidden_layer 256 --patience 10 \
  --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 \
  --batch_size 4 --learning_rate 0.0001 --lradj TST --pct_start 0.2 \
  --train_epochs 100 \
  > logs_v6/LongForecasting/MPCformer_v6_traffic_512_720.log 2>&1
echo "===== [GPU0-MOPUP] done traffic-720 $(date) ====="

echo "===== [GPU0-MOPUP] start solar $(date) ====="
bash scripts/test_512_v6/solar_AL.sh
echo "===== [GPU0-MOPUP] done solar $(date) ====="

echo "===== [GPU0-MOPUP] ALL FINISHED $(date) ====="
