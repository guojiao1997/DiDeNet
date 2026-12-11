#!/usr/bin/env bash
# Option C probe: MPCformer + frequency branch, identical configs to the
# existing MPCformer runs (same seed / epochs / batch).  Only new files.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/mpcfreq_probe.lock
if ! flock -n 9; then
  echo "[abort] another run_mpcfreq_probe.sh instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_freq
mkdir -p "$OUT" checkpoints_freq
export CUDA_VISIBLE_DEVICES=1

COMMON="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 \
--loss mse --decomposition 1 --Md 1 --individual 0 --revin 1 --affine 0 --subtract_last 0 \
--padding_patch end --lradj type3 --learning_rate 0.0001 --train_epochs 100 --itr 1 \
--freq_k 2 --random_seed 2021 --des FREQ --checkpoints ./checkpoints_freq/"

dataset_meta() {
  local name=$1
  case "$name" in
    ETTh1)   echo "ETTh1  ETTh1.csv  7   --d_model 16 --n_heads 4 --e_layers 3 --d_ff 128 --patch_len1 8  --patch_len2 16 --stride1 4 --stride2 8 --hidden_layer 512 --fc_dropout 0.3 --dropout 0.3 --batch_size 128 --patience 100" ;;
    Traffic) echo "custom traffic.csv 862 --d_model 128 --n_heads 16 --e_layers 3 --d_ff 256 --patch_len1 16 --patch_len2 24 --stride1 8 --stride2 8 --hidden_layer 32 --fc_dropout 0.2 --dropout 0.2 --batch_size 8 --patience 10" ;;
    *) echo "ERR"; return 1 ;;
  esac
}

run_one() {
  local name=$1 pl=$2
  local meta data dpath enc extra
  meta=$(dataset_meta "$name") || return 1
  data=$(echo "$meta"  | awk '{print $1}')
  dpath=$(echo "$meta" | awk '{print $2}')
  enc=$(echo "$meta"   | awk '{print $3}')
  extra=$(echo "$meta" | awk '{$1=$2=$3=""; print $0}')

  local log="$OUT/${name}_96_${pl}.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] ${name}-${pl} (done)"; return; }

  echo "[run ] ${name}-${pl}  $(date '+%F %T')"
  local attempt
  for attempt in 1 2 3; do
    local w
    for w in 1 2 3 4 5 6; do
      $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
      echo "[wait] CUDA not ready (attempt $attempt, try $w) — sleep 20s"; sleep 20 9>&-
    done

    $PY -u run_longExp.py --model MPCformer_freq --model_id "${name}_96_${pl}" \
      --data "$data" --data_path "$dpath" --enc_in "$enc" --dec_in "$enc" --c_out "$enc" \
      --pred_len "$pl" $COMMON $extra > "$log" 2>&1

    if grep -q "Use CPU" "$log" 2>/dev/null; then
      echo "[retry] ${name}-${pl} fell back to CPU (attempt $attempt) — sleep 30s"
      sleep 30 9>&-
      continue
    fi
    break
  done
  echo "[done] ${name}-${pl} -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== MPCformer_freq probe start: $(date) ====="
run_one ETTh1 96
run_one Traffic 96
echo "===== MPCformer_freq probe finished: $(date) ====="
for f in "$OUT"/ETTh1_96_96.log "$OUT"/Traffic_96_96.log; do
  [ -f "$f" ] && { echo -n "$(basename "$f" .log): "; grep "mse:" "$f" | tail -1; }
done
