#!/usr/bin/env bash
# ETTh1-96 frequency-branch variants: short-circuit control + A + B.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/mpcfreq_var.lock
if ! flock -n 9; then
  echo "[abort] another run_mpcfreq_variants.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_freq
mkdir -p "$OUT" checkpoints_freq
export CUDA_VISIBLE_DEVICES=1

BASE="--model MPCformer_freq --data ETTh1 --data_path ETTh1.csv \
--enc_in 7 --dec_in 7 --c_out 7 --is_training 1 --root_path ./dataset/ --features M \
--seq_len 96 --label_len 48 --pred_len 96 --loss mse --random_seed 2021 --itr 1 \
--d_model 16 --n_heads 4 --e_layers 3 --d_layers 1 --d_ff 128 \
--patch_len1 8 --patch_len2 16 --stride1 4 --stride2 8 --hidden_layer 512 \
--fc_dropout 0.3 --head_dropout 0.0 --dropout 0.3 --batch_size 128 \
--learning_rate 0.0001 --train_epochs 100 --patience 100 --lradj type3 \
--decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 --padding_patch end \
--freq_k 2 --checkpoints ./checkpoints_freq/"

run_variant() {
  local v=$1
  local log="$OUT/ETTh1_96_${v}.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $v"; return; }
  echo "[run ] $v  $(date '+%F %T')"
  local w
  for w in 1 2 3 4 5 6; do
    $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
    sleep 20 9>&-
  done
  $PY -u run_longExp.py $BASE --model_id "ETTh1_96_96_freq${v}" --des "FREQ_${v}" \
    --freq_variant "$v" > "$log" 2>&1
  echo "[done] $v -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== freq variants start: $(date) ====="
run_variant short
run_variant A
run_variant B
echo "===== freq variants finished: $(date) ====="
for f in "$OUT"/ETTh1_96_short.log "$OUT"/ETTh1_96_A.log "$OUT"/ETTh1_96_B.log; do
  [ -f "$f" ] && { echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; }
done
