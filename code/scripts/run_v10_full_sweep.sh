#!/bin/bash
# V10 全数据集 sweep：3 条并行流水线
#   A: GPU1 traffic(4)
#   B: GPU1 ETTm1/m2/h1/h2 + weather(20 轻量)
#   C: GPU0 solar_energy + Electricity(8)
# 驱动自带断点续跑：已含 mse: 的日志会跳过
set -u
cd /mnt/ha/bd2/4.MPCformer || exit 1
PY=/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python
mkdir -p logs_sweep96/v10

launch() {
  local name=$1; shift
  local lock=/tmp/v10sweep_${name}.lock
  if [ -f "$lock" ] && kill -0 "$(cat $lock 2>/dev/null)" 2>/dev/null; then
    echo "[skip] $name already running (pid $(cat $lock))"
    return
  fi
  setsid bash -c "echo \$\$ > $lock; exec $PY scripts/sweep96_v10_driver.py $*" \
    > logs_sweep96/v10_driver_${name}.log 2>&1 < /dev/null &
  echo "[launch] $name -> $*"
}

launch traffic  --gpu 1 --model v10 --datasets traffic
launch light    --gpu 1 --model v10 --datasets ETTm1,ETTm2,ETTh1,ETTh2,weather
launch heavy    --gpu 0 --model v10 --datasets solar_energy,Electricity
