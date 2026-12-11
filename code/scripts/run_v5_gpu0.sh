#!/bin/bash
# MPCformer_v5 全量实验 - GPU 0
# 数据集：ETTh1, ETTh2, ETTm1, ETTm2, Exchange (均为小数据集)
# 结果：checkpoints -> ./checkpoints_v5/  日志 -> ./logs_v5/LongForecasting/
export CUDA_VISIBLE_DEVICES=0
cd /mnt/ha/bd2/4.MPCformer

mkdir -p logs_v5/LongForecasting
mkdir -p checkpoints_v5

PYTHON=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
MODEL=MPCformer_v5
SEQ=512
CKPT=./checkpoints_v5/
LOGDIR=logs_v5/LongForecasting

# 通用参数（所有数据集共享）
COMMON="--random_seed 2021 --is_training 1 --root_path ./dataset/ --features M --seq_len $SEQ \
  --e_layers 3 --head_dropout 0 --des Exp --channel_mix 1 --checkpoints $CKPT --itr 1 --learning_rate 0.0001"

run() {
  # $1=model_id $2=data $3=data_path $4=enc_in $5=pred_len
  # $6=d_model $7=n_heads $8=d_ff $9=dropout $10=fc_dropout
  # $11=patch_len1 $12=patch_len2 $13=stride1 $14=stride2 $15=hidden_layer
  # $16=patience $17=batch_size $18=extra_args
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

# ============ ETTh1 (7 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=8  p2=16 s1=4 s2=8  hl=512 ;;
    192) p1=8  p2=16 s1=4 s2=8  hl=128 ;;
    336) p1=8  p2=16 s1=4 s2=8  hl=1024 ;;
    720) p1=12 p2=16 s1=8 s2=8  hl=1024 ;;
  esac
  run "ETTh1_${SEQ}_${pl}" ETTh1 ETTh1.csv 7 $pl 16 4 128 0.3 0.3 $p1 $p2 $s1 $s2 $hl 100 128 ""
done

# ============ ETTh2 (7 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=16 p2=24 s1=8 s2=64 hl=7 ;;
    192) p1=8  p2=16 s1=4 s2=8  hl=512 ;;
    336) p1=16 p2=16 s1=4 s2=8  hl=1024 ;;
    720) p1=16 p2=42 s1=8 s2=8  hl=7 ;;
  esac
  run "ETTh2_${SEQ}_${pl}" ETTh2 ETTh2.csv 7 $pl 16 4 128 0.3 0.3 $p1 $p2 $s1 $s2 $hl 100 128 ""
done

# ============ ETTm1 (7 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=16 p2=42 s1=8 s2=32 hl=256 ;;
    192) p1=16 p2=42 s1=8 s2=32 hl=8 ;;
    336) p1=16 p2=16 s1=8 s2=32 hl=1024 ;;
    720) p1=16 p2=24 s1=8 s2=24 hl=1024 ;;
  esac
  run "ETTm1_${SEQ}_${pl}" ETTm1 ETTm1.csv 7 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 20 128 "--lradj TST --pct_start 0.4"
done

# ============ ETTm2 (7 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=16 p2=42 s1=8 s2=24 hl=128 ;;
    192) p1=16 p2=24 s1=8 s2=32 hl=256 ;;
    336) p1=12 p2=16 s1=8 s2=8  hl=256 ;;
    720) p1=16 p2=16 s1=8 s2=64 hl=7 ;;
  esac
  run "ETTm2_${SEQ}_${pl}" ETTm2 ETTm2.csv 7 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 20 128 "--lradj TST --pct_start 0.4"
done

# ============ Exchange (8 vars) ============
for pl in 96 192 336 720; do
  case $pl in
    96)  p1=8  p2=16 s1=8 s2=8 hl=128 ;;
    192) p1=8  p2=16 s1=8 s2=8 hl=1024 ;;
    336) p1=8  p2=16 s1=8 s2=8 hl=1024 ;;
    720) p1=12 p2=16 s1=8 s2=8 hl=512 ;;
  esac
  run "exchange_rate_${SEQ}_${pl}" custom exchange_rate.csv 8 $pl 128 16 256 0.2 0.2 $p1 $p2 $s1 $s2 $hl 100 128 "--lradj constant"
done

echo "===== GPU0 全部完成 ====="
