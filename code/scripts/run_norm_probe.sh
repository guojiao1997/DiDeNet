#!/usr/bin/env bash
# Single-instance probe: MPCformer with shared (DTAF-style) normalisation.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/norm_probe.lock
if ! flock -n 9; then
  echo "[abort] another run_norm_probe.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_diag
mkdir -p "$OUT" checkpoints_diag
export CUDA_VISIBLE_DEVICES=1

log="$OUT/ETTh1_96_MPCformer_norm.log"
grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] already done"; exit 0; }

$PY -u run_longExp.py --model MPCformer_norm --model_id ETTh1_96_96_norm \
  --data ETTh1 --data_path ETTh1.csv --enc_in 7 --dec_in 7 --c_out 7 \
  --is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --loss mse --random_seed 2021 --itr 1 \
  --d_model 16 --n_heads 4 --e_layers 3 --d_layers 1 --d_ff 128 \
  --patch_len1 8 --patch_len2 16 --stride1 4 --stride2 8 --hidden_layer 512 \
  --fc_dropout 0.3 --head_dropout 0.0 --dropout 0.3 --batch_size 128 \
  --learning_rate 0.0001 --train_epochs 100 --patience 100 --lradj type3 \
  --decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 --padding_patch end \
  --checkpoints ./checkpoints_diag/ --des NORM > "$log" 2>&1
echo "[done] -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
