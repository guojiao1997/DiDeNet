#!/bin/bash
# MPCformer_v5 全量实验 - GPU 1
# 数据集：Electricity, Weather, Traffic, Solar (大数据集)
# 结果：checkpoints -> ./checkpoints_v5/  日志 -> ./logs_v5/LongForecasting/
export CUDA_VISIBLE_DEVICES=1
cd /mnt/ha/bd2/4.MPCformer

mkdir -p logs_v5/LongForecasting
mkdir -p checkpoints_v5

PYTHON=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
MODEL=MPCformer_v5
SEQ=512
CKPT=./checkpoints_v5/
LOGDIR=logs_v5/LongForecasting

COMMON="--random_seed 2021 --is_training 1 --root_path ./dataset/ --features M --seq_len $SEQ \
  --e_layers 3 --head_dropout 0 --des Exp --channel_mix 1 --checkpoints $CKPT --itr 1 --learning_rate 0.0001"

run() {
  echo "===== [$1] pred_len=$5 ====="
  $PYTHON -u run_longExp.py \
    --model_id "$1" --model $MODEL --data "$2" --data_path "$3" \
    --pred_len $5 --enc_in $4 \
    --d_model $6 --n_heads $7 --d_ff $8 --dropout $9 --fc_dropout ${10} \
    --patch_len1 ${11} --patch_len2 ${12} --stride1 ${13} --stride2 ${14} \
    --hidden_layer ${15} --patience ${16} --batch_size ${17} \
    $COMMON ${18} \
    > $LOGDIR/${MODEL}_${1}_${SEQ}_$5.log 2>&1
  echo "  done -> $LOGDIR/${MODEL}_${1}_${SEQ}_$5.log"
}

# ============ Electricity (321 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=16 p2=32 s1=8 s2=24 hl=8 ;;
    192) p1=16 p2=32 s1=8 s2=16 hl=256 ;;
    336) p1=16 p2=32 s1=8 s2=16 hl=256 ;;
    720) p1=16 p2=64 s1=8 s2=32 hl=256 ;;
  esac
  run "electricity_${SEQ}_${pl}" custom electricity.csv 321 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 10 32 "--train_epochs 100 --lradj TST --pct_start 0.2"
done

# ============ Weather (21 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=8  p2=16 s1=8 s2=8 hl=128 ;;
    192) p1=8  p2=16 s1=8 s2=8 hl=1024 ;;
    336) p1=8  p2=16 s1=8 s2=8 hl=1024 ;;
    720) p1=12 p2=16 s1=8 s2=8 hl=512 ;;
  esac
  run "weather_${SEQ}_${pl}" custom weather.csv 21 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 20 128 ""
done

# ============ Traffic (862 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=16 p2=24 s1=8 s2=8  hl=32 ;;
    192) p1=16 p2=16 s1=8 s2=16 hl=24 ;;
    336) p1=16 p2=64 s1=8 s2=32 hl=8 ;;
    720) p1=16 p2=64 s1=8 s2=64 hl=256 ;;
  esac
  run "traffic_${SEQ}_${pl}" custom traffic.csv 862 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 10 8 "--train_epochs 100 --lradj TST --pct_start 0.2"
done

# ============ Solar (137 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=8  p2=16 s1=8 s2=8 hl=128 ;;
    192) p1=8  p2=16 s1=8 s2=8 hl=1024 ;;
    336) p1=8  p2=16 s1=8 s2=8 hl=1024 ;;
    720) p1=12 p2=16 s1=8 s2=8 hl=512 ;;
  esac
  run "solar_AL_${SEQ}_${pl}" Solar solar_AL.txt 137 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 10 64 "--train_epochs 100 --lradj TST --pct_start 0.2"
done

echo "===== GPU1 全部完成 ====="
