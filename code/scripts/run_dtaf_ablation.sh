#!/usr/bin/env bash
# DTAF component ablation on ETTh1-96 (official hyper-parameters, seq_len=96).
# Variants: full / no_frequency / no_moe / decomposition kernel {5, 13}.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/dtaf_ablate.lock
if ! flock -n 9; then
  echo "[abort] another run_dtaf_ablation.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_dtaf_ablate
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1

COMMON="--model DTAF --data ETTh1 --data_path ETTh1.csv --enc_in 7 --dec_in 7 --c_out 7 \
--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 --pred_len 96 \
--d_model 32 --d_ff 512 --e_layers 1 --n_heads 2 --dropout 0.1 --batch_size 32 \
--patch_len 8 --stride 8 --learning_rate 0.005 --train_epochs 100 --patience 5 \
--loss l1 --lradj type1 --dtaf_k 3 --dtaf_kan_div 8 --dtaf_expert_num 2 --dtaf_aggregated_norm 0 \
--random_seed 2021 --itr 1 --checkpoints ./checkpoints_dtaf/"

run_variant() {
  local tag=$1; shift
  local log="$OUT/ETTh1_96_${tag}.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $tag"; return; }
  echo "[run ] $tag  $(date '+%F %T')"
  local w
  for w in 1 2 3 4 5 6; do
    $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
    sleep 20 9>&-
  done
  $PY -u run_longExp.py $COMMON --model_id "ETTh1_96_96_${tag}" --des "DTAF_${tag}" "$@" > "$log" 2>&1
  echo "[done] $tag -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== DTAF ablation start: $(date) ====="
run_variant no_fwm --dtaf_use_fwm 0
run_variant no_moe --dtaf_use_moe 0
run_variant decomp_k5  --moving_avg 5
run_variant decomp_k13 --moving_avg 13
echo "===== DTAF ablation finished: $(date) ====="
for f in "$OUT"/*.log; do echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; done
