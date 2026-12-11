#!/usr/bin/env python3
"""TimeMosaic lookback supplement for L values NOT divisible by 32.

TimeMosaic's official patch_len_list=[8,16,32] requires seq_len % 32 == 0
(AdaptivePatchEmbedding asserts L == region_num * max_patch_len, no padding).
L in {48, 336, 720} are not multiples of 32, so the official config fails.

To still give the user a full lookback curve option, run those cells with an
adjusted multiscale patch grid whose max patch length divides L:
    patch_len_list = [8, 16, 24]
24 is the largest value <= 32 that divides 48, 336 and 720 simultaneously
(48/24=2, 336/24=14, 720/24=30). 8 and 16 are kept from the official set;
only 32 is swapped for 24. All other hyper-params stay official (mirror
run_timemosaic_official_full.sh). label_len stays 48, seed 2021.

These runs are tagged _p24 / _adjpatch so they never collide with the
official-patch runs in logs_fig578/.
"""
import importlib.util
import os
import subprocess
import time
import fcntl

ROOT = "/mnt/ha/bd2/4.MPCformer"
OUT = os.path.join(ROOT, "logs_fig578")
PY = "/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python"

# load helpers from the main supplement driver (same dir)
_spec = importlib.util.spec_from_file_location(
    "sup", os.path.join(ROOT, "scripts", "run_fig578_supplement.py"))
sup = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sup)

# (dataset, H, L)  — only the L values that fail with official [8,16,32]
JOBS = []
for ds in ["ETTh1", "Weather"]:
    for H in [96, 720]:
        for L in [48, 336, 720]:
            JOBS.append((ds, H, L))

ADJ_PATCH = "[8,16,24]"

def build_tm_adj(ds, L, H):
    data, dpath, enc, ch, extra = sup.TM_DATASET[ds]
    mid = f"{ds}_{L}_{H}_p24"
    cmd = [PY, "-u", "run_longExp.py", "--model", "TimeMosaic",
           "--model_id", mid,
           "--data", data, "--data_path", dpath,
           "--enc_in", str(enc), "--dec_in", str(enc), "--c_out", str(enc),
           "--random_seed", "2021", "--itr", "1", "--des", "TM_patch24",
           "--channel", ch] + sup.tm_common() + \
          ["--seq_len", str(L), "--pred_len", str(H),
           "--patch_len_list", ADJ_PATCH] + extra
    return cmd, mid

def main():
    lock = open("/tmp/fig578_TM_adjpatch.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[abort] another run_fig578_tm_adjpatch.py instance holds the lock", flush=True)
        return

    os.makedirs(OUT, exist_ok=True)
    print(f"===== TM adjusted-patch supplement start {time.strftime('%F %T')} | "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')} | "
          f"{len(JOBS)} jobs (patch_len_list={ADJ_PATCH}) =====", flush=True)

    done = skipped = failed = 0
    for (ds, H, L) in JOBS:
        log = os.path.join(OUT, f"TimeMosaic_{ds}_L{L}_H{H}_adjpatch.log")
        if sup.done(log):
            skipped += 1
            print(f"[skip] {ds} L={L} H={H} (done)", flush=True)
            continue
        cmd, mid = build_tm_adj(ds, L, H)
        print(f"[run ] {ds} L={L} H={H} (adj patch {ADJ_PATCH})  {time.strftime('%F %T')}", flush=True)
        rc = sup.run_guarded(cmd, log)
        done += 1
        metric = sup.last_metric(log)
        if not metric:
            failed += 1
        print(f"[{'done' if metric else 'fail'}] {ds} L={L} H={H} rc={rc} {metric}", flush=True)

    print(f"===== TM adj-patch finished {time.strftime('%F %T')} "
          f"ran={done} skipped={skipped} failed={failed} =====", flush=True)

if __name__ == "__main__":
    main()
