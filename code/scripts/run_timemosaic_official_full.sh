#!/usr/bin/env bash
# TimeMosaic (2026 baseline) — ALL horizons (96/192/336/720) + seed supplements.
# Official run.py defaults + per-dataset *.sh overrides. seq_len unified to 96.
# Resume: any log whose last line contains "mse:" is considered done.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

# single-instance guard: a second copy would corrupt shared logs & fight for GPU
exec 9>/tmp/timemosaic_full.lock
if ! flock -n 9; then
  echo "[abort] another run_timemosaic_official_full.sh instance holds the lock"
  exit 0
fi
PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_timemosaic_official
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1

COMMON="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 \
--d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 --factor 3 --dropout 0.1 \
--embed timeF --freq h --activation gelu --batch_size 32 --learning_rate 0.0001 \
--train_epochs 10 --patience 3 --lradj type1 --loss mse \
--patch_len_list [8,16,32] --num_latent_token 4 \
--pre96 32 --pre192 64 --pre336 168 --pre720 240 --pre12 6"

# resolve name -> data / data_path / enc_in / channel / per-dataset overrides
dataset_meta() {
  local name=$1
  case "$name" in
    ETTh1)     echo "ETTh1  ETTh1.csv      7   CI  --n_heads 8 --e_layers 2" ;;
    ETTm1)     echo "ETTm1  ETTm1.csv      7   CI  --n_heads 8 --e_layers 1" ;;
    ETTh2)     echo "ETTh2  ETTh2.csv      7   CDA --n_heads 1 --e_layers 2" ;;
    ETTm2)     echo "ETTm2  ETTm2.csv      7   CDA --n_heads 2 --e_layers 2" ;;
    Weather)   echo "custom weather.csv    21   CDA --n_heads 1 --e_layers 3" ;;
    Electricity) echo "custom electricity.csv 321 CDP --e_layers 2 --batch_size 16" ;;
    Solar)     echo "Solar  solar_AL.txt  137   CD  --e_layers 3" ;;
    Traffic)   echo "custom traffic.csv   862   CI  --d_ff 512 --batch_size 4 --e_layers 2" ;;
    *) echo "ERR"; return 1 ;;
  esac
}

run_one() {  # name pred_len seed
  local name=$1 pl=$2 seed=$3
  local meta
  meta=$(dataset_meta "$name") || return 1
  local data dpath enc ch extra
  data=$(echo "$meta"  | awk '{print $1}')
  dpath=$(echo "$meta" | awk '{print $2}')
  enc=$(echo "$meta"   | awk '{print $3}')
  ch=$(echo "$meta"    | awk '{print $4}')
  extra=$(echo "$meta" | awk '{$1=$2=$3=$4=""; print $0}')

  local pl_sfx="96_${pl}"
  local seed_sfx=""
  [ "$seed" != "2021" ] && seed_sfx="_s${seed}"
  local log="$OUT/${name}_${pl_sfx}${seed_sfx}.log"

  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] ${name}_pl${pl}${seed_sfx} (done)"; return; }

  echo "[run ] ${name}_pl${pl}${seed_sfx}"
  local attempt
  for attempt in 1 2 3; do
    # wait until CUDA is actually usable in a *fresh* interpreter (transient
    # failures happen when a previous job's memory is still being reclaimed)
    local w
    for w in 1 2 3 4 5 6; do
      $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && break
      echo "[wait] CUDA not ready (attempt $attempt, try $w) — sleep 20s"; sleep 20
    done

    $PY -u run_longExp.py --model TimeMosaic \
      --model_id "${name}_${pl_sfx}${seed_sfx}" \
      --data "$data" --data_path "$dpath" --enc_in "$enc" --dec_in "$enc" --c_out "$enc" \
      --random_seed "$seed" --itr 1 --des TM_official --channel "$ch" \
      $COMMON --pred_len "$pl" $extra > "$log" 2>&1

    if grep -q "Use CPU" "$log" 2>/dev/null; then
      echo "[retry] ${name}_pl${pl}${seed_sfx} fell back to CPU (attempt $attempt) — sleep 30s"
      sleep 30
      continue
    fi
    break
  done
  echo "[done] ${name}_pl${pl}${seed_sfx} -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

echo "===== TimeMosaic full sweep start: $(date) ====="

# Fast-first ordering: complete one dataset (all horizons) before moving on,
# so the main table fills in row by row. Traffic is slowest -> last.
for ds in ETTh1 ETTm1 ETTh2 ETTm2 Weather Electricity Solar Traffic; do
  for pl in 96 192 336 720; do
    run_one "$ds" $pl 2021
  done
done

# Seed supplements: ETTh2-96 and ETTm1-96 — borderline cells
for seed in 2022 2023; do
  run_one ETTh2 96 $seed
  run_one ETTm1 96 $seed
done

echo "===== ALL FINISHED: $(date) ====="
echo "--- collected ---"
ls -la "$OUT"/*.log
echo "--- summary ---"
for f in "$OUT"/*.log; do echo -n "$(basename $f | sed 's/\.log$//'): "; grep "mse:" "$f" | tail -1; done
