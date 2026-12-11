#!/usr/bin/env bash
# DTAF on three more datasets (h=96), official per-dataset hyper-parameters,
# seq_len kept at 96 for protocol consistency with our main table.
# Baselines to beat (MPCformer, seed 2021, MSE): ETTh2 0.2974 / ETTm2 0.1724 / Weather 0.1636
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/dtaf_extra.lock
if ! flock -n 9; then
  echo "[abort] another run_dtaf_extra.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_dtaf
mkdir -p "$OUT" checkpoints_dtaf
export CUDA_VISIBLE_DEVICES=1

COMMON="--model DTAF --is_training 1 --root_path ./dataset/ --features M --seq_len 96 \
--label_len 48 --pred_len 96 --loss l1 --learning_rate 0.005 --batch_size 32 \
--train_epochs 100 --patience 5 --lradj type1 --d_ff 512 --stride 8 \
--dtaf_expert_num 2 --dtaf_aggregated_norm 0 --random_seed 2021 --itr 1 \
--checkpoints ./checkpoints_dtaf/"

run_one() {
  local name=$1 data=$2 dpath=$3 enc=$4; shift 4
  local log="$OUT/${name}_96_96.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $name"; return; }
  echo "[run ] $name-96  $(date '+%F %T')"
  local w
  for w in 1 2 3 4 5 6; do
    $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
    sleep 20 9>&-
  done
  $PY -u run_longExp.py $COMMON --data "$data" --data_path "$dpath" \
    --enc_in "$enc" --dec_in "$enc" --c_out "$enc" \
    --model_id "${name}_96_96" --des DTAF_${name} "$@" > "$log" 2>&1
  echo "[done] $name -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== DTAF extra datasets start: $(date) ====="
run_one ETTh2  ETTh2  ETTh2.csv   7  --d_model 32 --e_layers 1 --dtaf_k 1 --dtaf_kan_div 8 --dtaf_heads 1 --patch_len 8
run_one ETTm2  ETTm2  ETTm2.csv   7  --d_model 8  --e_layers 4 --dtaf_k 5 --dtaf_kan_div 4 --dtaf_heads 2 --patch_len 8
run_one Weather custom weather.csv 21 --d_model 32 --e_layers 1 --dtaf_k 1 --dtaf_kan_div 4 --dtaf_heads 2 --patch_len 16
echo "===== finished: $(date) ====="
for f in "$OUT"/ETTh2_96_96.log "$OUT"/ETTm2_96_96.log "$OUT"/Weather_96_96.log; do
  [ -f "$f" ] && { echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; }
done
