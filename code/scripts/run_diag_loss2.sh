#!/usr/bin/env bash
# Replication of the loss diagnostic on ETTm1-96.
#   DTAF      x {official L1, MSE}
#   MPCformer x {L1}          (its MSE baseline already exists: 0.3232)
# Official DTAF hyper-parameters for ETTm1-96: k=4, kan_div=4, patch_len=8.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/diag_loss2.lock
if ! flock -n 9; then
  echo "[abort] another run_diag_loss2.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_diag
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1

BASE="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 \
--pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --data ETTm1 --data_path ETTm1.csv \
--random_seed 2021 --itr 1"

waited() {
  local w
  for w in 1 2 3 4 5 6; do
    $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && return 0
    sleep 20 9>&-
  done
}

run_tag() {
  local tag=$1; shift
  local log="$OUT/ETTm1_96_${tag}.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $tag"; return; }
  echo "[run ] $tag  $(date '+%F %T')"
  waited
  $PY -u run_longExp.py $BASE --model_id "ETTm1_96_96_${tag}" --des "DIAG_${tag}" "$@" > "$log" 2>&1
  echo "[done] $tag -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== ETTm1 loss replication start: $(date) ====="

run_tag DTAF_l1 \
  --model DTAF --loss l1 --d_model 32 --d_ff 512 --e_layers 1 --n_heads 2 --dropout 0.1 \
  --batch_size 32 --patch_len 8 --stride 8 --learning_rate 0.005 --train_epochs 100 --patience 5 \
  --lradj type1 --dtaf_k 4 --dtaf_kan_div 4 --dtaf_expert_num 2 --dtaf_aggregated_norm 0 \
  --checkpoints ./checkpoints_dtaf/

run_tag DTAF_mse \
  --model DTAF --loss mse --d_model 32 --d_ff 512 --e_layers 1 --n_heads 2 --dropout 0.1 \
  --batch_size 32 --patch_len 8 --stride 8 --learning_rate 0.005 --train_epochs 100 --patience 5 \
  --lradj type1 --dtaf_k 4 --dtaf_kan_div 4 --dtaf_expert_num 2 --dtaf_aggregated_norm 0 \
  --checkpoints ./checkpoints_dtaf/

run_tag MPCformer_l1 \
  --model MPCformer --loss l1 --d_model 128 --n_heads 16 --e_layers 3 --d_layers 1 --d_ff 256 \
  --patch_len1 16 --patch_len2 42 --stride1 8 --stride2 32 --hidden_layer 256 \
  --fc_dropout 0.2 --head_dropout 0.0 --dropout 0.2 --batch_size 128 \
  --learning_rate 0.0001 --train_epochs 100 --patience 20 --lradj type3 \
  --decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 --padding_patch end \
  --checkpoints ./checkpoints_diag/

echo "===== finished: $(date) ====="
for f in "$OUT"/ETTm1*.log; do echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; done
