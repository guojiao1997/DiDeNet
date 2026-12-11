#!/usr/bin/env python3
"""Serial GPU1 runner for the two Fig5 TimeMosaic Electricity L=512 cells.

Memory reality (measured, not estimated): the official config (batch_size=16,
321 channels, d_model=512, channel_independence=1) peaks at 47.27 GiB + 734 MiB
for seq_len=512, i.e. ~48.0 GiB, while the usable capacity of a 48GB card is
47.40 GiB. It therefore cannot run at the official batch size on this machine,
even alone on an IDLE card (verified twice, plus expandable_segments).

Per the user's decision: run these two QUALITATIVE-only runs at batch_size=8
and disclose it in the figure caption. Nothing else changes — same official
hyper-parameters, same seed, same L=512 / H in {96,192}. The main table is
untouched (it never used L=512 Electricity).
"""
import importlib.util
import os
import subprocess
import time

ROOT = "/mnt/ha/bd2/4.MPCformer"
OUT = os.path.join(ROOT, "logs_fig578")
spec = importlib.util.spec_from_file_location(
    "sup", os.path.join(ROOT, "scripts", "run_fig578_supplement.py"))
sup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sup)

WEATHER = os.path.join(OUT, "TimeMosaic_Weather_L512_H720.log")
BATCH = "8"

def log(*a):
    print(*a, flush=True)

def tm_busy():
    r = subprocess.run(["pgrep", "-f", "run_longExp.py --model TimeMosaic"],
                       capture_output=True, text=True)
    return r.stdout.split()

log(f"elec-serial(batch={BATCH}) start {time.strftime('%F %T')}  "
    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}  "
    f"ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}")

# wait for the Weather cell (the only GPU1 occupant) to be released
t0 = time.time()
while time.time() - t0 < 8 * 3600:
    if sup.done(WEATHER) and not tm_busy():
        break
    time.sleep(60)
else:
    log("WARN: timed out waiting for Weather; proceeding anyway")
log(f"GPU1 released at {time.strftime('%F %T')}")
time.sleep(20)

for H in (96, 192):
    logpath = os.path.join(OUT, f"TimeMosaic_Electricity_L512_H{H}.log")
    if sup.done(logpath):
        log(f"[skip] Electricity H={H} already done: {sup.last_metric(logpath)}")
        continue
    metric = ""
    for B in ("8", "6", "4"):
        cmd, mid = sup.build_tm("Electricity", 512, H)
        cmd += ["--batch_size", B]
        cmd = [("TM_official_b" + B if c == "TM_official" else c) for c in cmd]
        log(f"[run ] Electricity L=512 H={H} batch={B}  {time.strftime('%F %T')}")
        rc = sup.run_guarded(cmd, logpath, retries=1)
        metric = sup.last_metric(logpath)
        if metric:
            log(f"[done] H={H} batch={B} rc={rc} {metric}")
            break
        log(f"[oom ] H={H} batch={B} rc={rc} — falling back")
        time.sleep(20)
    if not metric:
        tail = subprocess.run(["tail", "-8", logpath], capture_output=True, text=True).stdout
        log(f"[FAIL] H={H} all batch sizes failed\n---- last lines ----\n" + tail)

log(f"elec-serial(batch={BATCH}) finished {time.strftime('%F %T')}")
