#!/usr/bin/env bash
# Batch 2: KL-fixed (penalty on the learned seasonal forecast), freq variants A/B
# (with a numerically stable scale standardisation), and Traffic-96 with L1.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/batch2.lock
if ! flock -n 9; then
  echo "[abort] another run_batch2.sh instance holds the lock"
  exit 0
fi

# wait for the normalisation seed runs to finish
flock -w 7200 /tmp/norm_seeds.lock -c true

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_diag
mkdir -p "$OUT" checkpoints_diag checkpoints_freq
export CUDA_VISIBLE_DEVICES=1

ETTH1="--data ETTh1 --data_path ETTh1.csv --enc_in 7 --dec_in 7 --c_out 7 \
--d_model 16 --n_heads 4 --e_layers 3 --d_layers 1 --d_ff 128 \
--patch_len1 8 --patch_len2 16 --stride1 4 --stride2 8 --hidden_layer 512 \
--fc_dropout 0.3 --head_dropout 0.0 --dropout 0.3 --batch_size 128 \
--learning_rate 0.0001 --train_epochs 100 --patience 100 --lradj type3"

COMMON="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 \
--pred_len 96 --loss mse --random_seed 2021 --itr 1 \
--decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 --padding_patch end"

run_one() {
  local tag=$1 log=$2; shift 2
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $tag"; return; }
  echo "[run ] $tag  $(date '+%F %T')"
  local w
  for w in 1 2 3 4 5 6; do
    $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
    sleep 20 9>&-
  done
  $PY -u run_longExp.py $COMMON "$@" > "$log" 2>&1
  echo "[done] $tag -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== batch2 start: $(date) ====="

# 1) KL penalty on the learned seasonal forecast (the real verdict)
run_one KL_pred "$OUT/ETTh1_96_kl_pred.log" $ETTH1 \
  --model MPCformer_kl --model_id ETTh1_96_96_klpred --des KL_pred \
  --kl_weight 0.1 --kl_target pred --patch_len 16 --stride 8 \
  --checkpoints ./checkpoints_diag/

# 2) frequency variants with stable scale standardisation
run_one freqA "$OUT/ETTh1_96_A2.log" $ETTH1 \
  --model MPCformer_freq --model_id ETTh1_96_96_freqA2 --des FREQ_A2 \
  --freq_k 2 --freq_variant A --checkpoints ./checkpoints_freq/

run_one freqB "$OUT/ETTh1_96_B2.log" $ETTH1 \
  --model MPCformer_freq --model_id ETTh1_96_96_freqB2 --des FREQ_B2 \
  --freq_k 2 --freq_variant B --checkpoints ./checkpoints_freq/

# 3) Traffic-96 with L1 (completes the symmetric 2x2)
run_one Traffic_l1 "$OUT/Traffic_96_l1.log" \
  --data custom --data_path traffic.csv --enc_in 862 --dec_in 862 --c_out 862 \
  --model MPCformer --model_id Traffic_96_96_l1 --des TRAFFIC_L1 --loss l1 \
  --d_model 128 --n_heads 16 --e_layers 3 --d_layers 1 --d_ff 256 \
  --patch_len1 16 --patch_len2 24 --stride1 8 --stride2 8 --hidden_layer 32 \
  --fc_dropout 0.2 --head_dropout 0.0 --dropout 0.2 --batch_size 8 \
  --learning_rate 0.0001 --train_epochs 100 --patience 10 --lradj type3 \
  --checkpoints ./checkpoints_diag/

echo "===== batch2 finished: $(date) ====="
for f in "$OUT"/ETTh1_96_kl_pred.log "$OUT"/ETTh1_96_A2.log "$OUT"/ETTh1_96_B2.log "$OUT"/Traffic_96_l1.log; do
  [ -f "$f" ] && { echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; }
done
