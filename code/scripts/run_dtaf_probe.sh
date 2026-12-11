#!/usr/bin/env bash
# DTAF (AAAI'26) probe — official per-dataset hyper-parameters, lookback unified to 96.
# New files only: models/DTAF.py + layers/dtaf_layers/.  No existing model/config is modified.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/dtaf_probe.lock
if ! flock -n 9; then
  echo "[abort] another run_dtaf_probe.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_dtaf
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1

COMMON="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 \
--d_ff 512 --stride 8 --moving_avg 25 --learning_rate 0.005 --train_epochs 100 \
--patience 5 --loss l1 --lradj type1 --dtaf_aggregated_norm 0 --itr 1 \
--checkpoints ./checkpoints_dtaf/"

# name -> data/data_path/enc_in/官方覆盖项 (scripts/DTAF/*.sh)
dataset_meta() {
  local name=$1
  case "$name" in
    ETTh1)       echo "ETTh1  ETTh1.csv  7   --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    ETTh2)       echo "ETTh2  ETTh2.csv  7   --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    ETTm1)       echo "ETTm1  ETTm1.csv  7   --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    ETTm2)       echo "ETTm2  ETTm2.csv  7   --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    Weather)     echo "custom weather.csv        21  --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    Electricity) echo "custom electricity.csv    321 --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    Solar)       echo "Solar  solar_AL.txt       137 --d_model 32 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 --patch_len 8  --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2" ;;
    Traffic)     echo "custom traffic.csv        862 --d_model 64 --e_layers 1 --n_heads 2 --dropout 0.005 --batch_size 4 --patch_len 16 --dtaf_k 4 --dtaf_kan_div 2 --dtaf_expert_num 1" ;;
    *) echo "ERR"; return 1 ;;
  esac
}

run_one() {
  local name=$1
  local meta data dpath enc extra
  meta=$(dataset_meta "$name") || return 1
  data=$(echo "$meta"  | awk '{print $1}')
  dpath=$(echo "$meta" | awk '{print $2}')
  enc=$(echo "$meta"   | awk '{print $3}')
  extra=$(echo "$meta" | awk '{$1=$2=$3=""; print $0}')

  local log="$OUT/${name}_96_96.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] ${name}-96 (done)"; return; }

  echo "[run ] ${name}-96  $(date '+%F %T')"
  local attempt
  for attempt in 1 2 3; do
    # detached launches occasionally see CUDA as unavailable; wait in a fresh interpreter
    local w
    for w in 1 2 3 4 5 6; do
      $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
      echo "[wait] CUDA not ready (attempt $attempt, try $w) — sleep 20s"; sleep 20 9>&-
    done

    $PY -u run_longExp.py --model DTAF --model_id "${name}_96_96" \
      --data "$data" --data_path "$dpath" --enc_in "$enc" --dec_in "$enc" --c_out "$enc" \
      --pred_len 96 --random_seed 2021 --des DTAF_official \
      $COMMON $extra > "$log" 2>&1

    if grep -q "Use CPU" "$log" 2>/dev/null; then
      echo "[retry] ${name}-96 fell back to CPU (attempt $attempt) — sleep 30s"
      sleep 30 9>&-
      continue
    fi
    break
  done
  echo "[done] ${name}-96 -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== DTAF probe start: $(date) ====="
run_one ETTh1
run_one Traffic
echo "===== DTAF probe finished: $(date) ====="
for f in "$OUT"/*_96_96.log; do echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; done
