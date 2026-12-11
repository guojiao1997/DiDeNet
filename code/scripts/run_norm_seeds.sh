#!/usr/bin/env bash
# Seed confirmation for the shared-vs-per-component normalisation ablation (ETTh1-96).
# Waits for the KL probe to release its lock first, to avoid GPU contention.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/norm_seeds.lock
if ! flock -n 9; then
  echo "[abort] another run_norm_seeds.sh instance holds the lock"
  exit 0
fi

# block until run_kl_probe.sh has finished
flock -w 5400 /tmp/kl_probe.lock -c true

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_diag
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1

BASE="--model MPCformer_norm --is_training 1 --root_path ./dataset/ --features M \
--seq_len 96 --label_len 48 --pred_len 96 --loss mse --itr 1 \
--data ETTh1 --data_path ETTh1.csv --enc_in 7 --dec_in 7 --c_out 7 \
--d_model 16 --n_heads 4 --e_layers 3 --d_layers 1 --d_ff 128 \
--patch_len1 8 --patch_len2 16 --stride1 4 --stride2 8 --hidden_layer 512 \
--fc_dropout 0.3 --head_dropout 0.0 --dropout 0.3 --batch_size 128 \
--learning_rate 0.0001 --train_epochs 100 --patience 100 --lradj type3 \
--decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 --padding_patch end \
--checkpoints ./checkpoints_diag/"

for seed in 2022 2023; do
  log="$OUT/ETTh1_96_norm_s${seed}.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] seed $seed"; continue; }
  echo "[run ] norm seed $seed  $(date '+%F %T')"
  $PY -u run_longExp.py $BASE --random_seed "$seed" --model_id "ETTh1_96_96_norm_s${seed}" \
    --des NORM_s$seed > "$log" 2>&1
  echo "[done] seed $seed -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
done

echo "===== norm seeds finished: $(date) ====="
for f in "$OUT"/ETTh1_96_norm_s20*.log; do
  [ -f "$f" ] && { echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; }
done
