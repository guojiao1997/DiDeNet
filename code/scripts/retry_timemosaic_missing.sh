#!/usr/bin/env bash
# Safety-net retry: after the main fast-first queue exits, fill in EVERY missing
# cell (no "mse:" in its log) using OFFICIAL per-dataset hyper-parameters.
#
# Covers not just the 6 early OOM cells (Electricity/Solar x 192/336/720) but
# any cell that failed later (e.g. Traffic-720 if the shared GPU ran out of
# memory).  Never reduces the batch size; instead it waits for free memory and
# backs off on OOM, so the reported protocol stays identical to the official one.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1

exec 9>/tmp/timemosaic_missing_retry.lock
if ! flock -n 9; then
  echo "[abort] another missing-retry instance holds the lock"
  exit 0
fi

PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_timemosaic_official
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MAX_TRIES=8

COMMON="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 \
--d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 --factor 3 --dropout 0.1 \
--embed timeF --freq h --activation gelu --learning_rate 0.0001 \
--train_epochs 10 --patience 3 --lradj type1 --loss mse \
--patch_len_list [8,16,32] --num_latent_token 4 \
--pre96 32 --pre192 64 --pre336 168 --pre720 240 --pre12 6"

# name | data | data_path | enc_in | channel | batch | free-min(MiB) | overrides
meta() {
  case "$1" in
    ETTh1)       echo "ETTh1  ETTh1.csv       7    CI  32  2500  --n_heads 8 --e_layers 2" ;;
    ETTm1)       echo "ETTm1  ETTm1.csv       7    CI  32  2500  --n_heads 8 --e_layers 1" ;;
    ETTh2)       echo "ETTh2  ETTh2.csv       7    CDA 32  2500  --n_heads 1 --e_layers 2" ;;
    ETTm2)       echo "ETTm2  ETTm2.csv       7    CDA 32  2500  --n_heads 2 --e_layers 2" ;;
    Weather)     echo "custom weather.csv     21   CDA 32  3000  --n_heads 1 --e_layers 3" ;;
    Electricity) echo "custom electricity.csv 321  CDP 16  10200 --e_layers 2" ;;
    Solar)       echo "Solar  solar_AL.txt    137  CD  32  9600  --e_layers 3" ;;
    Traffic)     echo "custom traffic.csv     862  CI  4   7600  --d_ff 512 --e_layers 2" ;;
    *) return 1 ;;
  esac
}

free_mem() {
  nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' '
}

wait_for_room() {  # $1 = required MiB
  local need=$1 f
  while :; do
    f=$(free_mem)
    if [ -n "${f:-}" ] && [ "$f" -ge "$need" ] 2>/dev/null; then
      echo "[ok] GPU1 free=${f}MiB >= ${need}MiB"
      return 0
    fi
    echo "[wait] GPU1 free=${f:-?}MiB < ${need}MiB — $(date '+%F %T')"
    sleep 600 9>&-
  done
}

run_cell() {  # name pred_len seed
  local name=$1 pl=$2 seed=$3
  local m; m=$(meta "$name") || return 1
  local data dpath enc ch bs need extra
  data=$(echo "$m" | awk '{print $1}'); dpath=$(echo "$m" | awk '{print $2}')
  enc=$(echo "$m"  | awk '{print $3}'); ch=$(echo "$m"    | awk '{print $4}')
  bs=$(echo "$m"   | awk '{print $5}'); need=$(echo "$m"  | awk '{print $6}')
  extra=$(echo "$m" | awk '{$1=$2=$3=$4=$5=$6=""; print $0}')

  local seed_sfx=""; [ "$seed" != "2021" ] && seed_sfx="_s${seed}"
  local log="$OUT/${name}_96_${pl}${seed_sfx}.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] ${name}_${pl}${seed_sfx} (done)"; return 0; }

  local t
  for t in $(seq 1 $MAX_TRIES); do
    wait_for_room "$need"
    echo "[run ] ${name}_${pl}${seed_sfx} attempt ${t}/${MAX_TRIES}  bs=${bs}"
    $PY -u run_longExp.py --model TimeMosaic --model_id "${name}_96_${pl}${seed_sfx}" \
      --data "$data" --data_path "$dpath" --enc_in "$enc" --dec_in "$enc" --c_out "$enc" \
      --random_seed "$seed" --itr 1 --des TM_official --channel "$ch" --batch_size "$bs" \
      $COMMON --pred_len "$pl" $extra > "$log" 2>&1 9>&-

    if grep -q "mse:" "$log" 2>/dev/null; then
      echo "[done] ${name}_${pl}${seed_sfx} -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
      return 0
    fi
    if grep -q "OutOfMemoryError" "$log" 2>/dev/null; then
      echo "[oom ] ${name}_${pl}${seed_sfx} attempt ${t} — back off 30min"; rm -f "$log"; sleep 1800 9>&-; continue
    fi
    if grep -q "Use CPU" "$log" 2>/dev/null; then
      echo "[cpu ] ${name}_${pl}${seed_sfx} attempt ${t} — retry 10min"; rm -f "$log"; sleep 600 9>&-; continue
    fi
    echo "[fail] ${name}_${pl}${seed_sfx} attempt ${t} — unknown error, see $log"
    return 1
  done
  echo "[giveup] ${name}_${pl}${seed_sfx} after ${MAX_TRIES} attempts"
  return 1
}

echo "===== missing-cell retry start: $(date) ====="
while pgrep -f "run_timemosaic_official_full.sh" >/dev/null 2>&1; do
  echo "[wait] main queue still running — $(date '+%F %T')"
  sleep 600 9>&-
done
echo "[ok] main queue finished — $(date '+%F %T')"

# pass 1: every dataset x horizon (skips whatever is already done)
for ds in ETTh1 ETTm1 ETTh2 ETTm2 Weather Electricity Solar Traffic; do
  for pl in 96 192 336 720; do
    run_cell "$ds" "$pl" 2021
  done
done

# pass 2: seed supplements for the two borderline 96 cells
for seed in 2022 2023; do
  run_cell ETTh2 96 $seed
  run_cell ETTm1 96 $seed
done

echo "===== missing-cell retry finished: $(date) ====="
for f in "$OUT"/*.log; do echo -n "$(basename "$f" .log): "; grep "mse:" "$f" 2>/dev/null | tail -1; done
