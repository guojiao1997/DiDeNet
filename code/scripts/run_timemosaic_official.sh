#!/usr/bin/env bash
# TimeMosaic (2026 baseline) with its OWN official hyper-parameters.
# seq_len is unified to 96 to match the main model's protocol (user decision);
# everything else follows the official run.py defaults + per-dataset *.sh overrides.
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1
PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
OUT=logs_timemosaic_official
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=1

common="--is_training 1 --root_path ./dataset/ --features M --seq_len 96 --label_len 48 --pred_len 96 --itr 1 \
--d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 --factor 3 --dropout 0.1 \
--embed timeF --freq h --activation gelu --batch_size 32 --learning_rate 0.0001 \
--train_epochs 10 --patience 3 --lradj type1 --loss mse \
--patch_len_list [8,16,32] --num_latent_token 4 --pre96 32 --pre192 64 --pre336 168 --pre720 240 --pre12 6"

run () {  # name data data_path enc_in extra...
  local name=$1 data=$2 dpath=$3 enc=$4; shift 4
  local log="$OUT/${name}_96_96.log"
  grep -q "mse:" "$log" 2>/dev/null && { echo "[skip] $name (done)"; return; }
  echo "[run ] $name"
  $PY -u run_longExp.py --model TimeMosaic --model_id "${name}_96_96" \
    --data "$data" --data_path "$dpath" --enc_in "$enc" --dec_in "$enc" --c_out "$enc" \
    $common --des TM_official "$@" > "$log" 2>&1
  echo "[done] $name -> $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' "$log" | tail -1)"
}

# official per-dataset overrides (n_heads / e_layers / channel / batch_size taken from the *.sh scripts)
run ETTm1      ETTm1      ETTm1.csv      7   --channel CI  --n_heads 8  --e_layers 1
run ETTh2      ETTh2      ETTh2.csv      7   --channel CDA --n_heads 1  --e_layers 2
run ETTm2      ETTm2      ETTm2.csv      7   --channel CDA --n_heads 2  --e_layers 2
run Weather    custom     weather.csv   21   --channel CDA --n_heads 1  --e_layers 3
run Electricity custom    electricity.csv 321 --channel CDP --e_layers 2 --batch_size 16
run Solar      Solar      solar_AL.txt 137   --channel CD  --e_layers 3
run Traffic    custom     traffic.csv  862   --channel CI  --d_ff 512 --batch_size 4 --e_layers 2
echo "ALL FINISHED"
