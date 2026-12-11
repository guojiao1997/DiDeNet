#!/usr/bin/env bash
# MPCformer + KL stationarity penalty (zero extra parameters).
# Judged against: ETTh1 0.3822, ETTm1 0.3232 (both seed 2021, MSE).
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/kl_probe.lock
if ! flock -n 9; then
  echo "[abort] another run_kl_probe.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_diag
mkdir -p "$OUT" checkpoints_diag
export CUDA_VISIBLE_DEVICES=1

BASE="--model MPCformer_kl --is_training 1 --root_path ./dataset/ --features M \
--seq_len 96 --label_len 48 --pred_len 96 --loss mse --random_seed 2021 --itr 1 \
--decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 --padding_patch end \
--lradj type3 --learning_rate 0.0001 --kl_weight 0.1 --checkpoints ./checkpoints_diag/"

run_one() {
  local name=$1; shift
  local log="$OUT/${name}_96_kl.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $name"; return; }
  echo "[run ] $name-96 KL  $(date '+%F %T')"
  local w
  for w in 1 2 3 4 5 6; do
    $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
    sleep 20 9>&-
  done
  $PY -u run_longExp.py $BASE --data "$name" --data_path "${name}.csv" \
    --enc_in 7 --dec_in 7 --c_out 7 --model_id "${name}_96_96_kl" --des KL "$@" > "$log" 2>&1
  echo "[done] $name -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== KL probe start: $(date) ====="
run_one ETTh1 --d_model 16 --n_heads 4 --e_layers 3 --d_layers 1 --d_ff 128 \
  --patch_len1 8 --patch_len2 16 --stride1 4 --stride2 8 --hidden_layer 512 \
  --fc_dropout 0.3 --head_dropout 0.0 --dropout 0.3 --batch_size 128 \
  --train_epochs 100 --patience 100 --patch_len 16 --stride 8

run_one ETTm1 --d_model 128 --n_heads 16 --e_layers 3 --d_layers 1 --d_ff 256 \
  --patch_len1 16 --patch_len2 42 --stride1 8 --stride2 32 --hidden_layer 256 \
  --fc_dropout 0.2 --head_dropout 0.0 --dropout 0.2 --batch_size 128 \
  --train_epochs 100 --patience 20 --patch_len 16 --stride 8

echo "===== KL probe finished: $(date) ====="
for f in "$OUT"/ETTh1_96_kl.log "$OUT"/ETTm1_96_kl.log; do
  [ -f "$f" ] && { echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; }
done
