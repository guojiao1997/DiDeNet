#!/usr/bin/env python3
"""Detached finalizer for the Fig5/7/8 supplement runs.

Polls until all three drivers report 'finished', then:
  1. collects every lookback result (mse/mae) from logs_fig578/*.log
  2. fills in the L=96 points from the MAIN experiments (already done):
       TimeMosaic -> logs_timemosaic_official/{ds}_96_{H}.log
       DTAF       -> logs_dtaf/{ds}_96_{H}.log
  3. writes logs_fig578/fig78_lookback_results.csv  (machine-readable)
     and   logs_fig578/fig78_lookback_report.md     (human-readable, per-panel)
  4. merges the Fig5 prediction dirs (TM + DTAF) into one tarball
       logs_fig578/fig5_predictions_merged.tar.gz  + manifest.csv

Runs fully detached (setsid/nohup), survives client disconnects.
"""
import csv
import glob
import os
import re
import shutil
import subprocess
import time

ROOT = "/mnt/ha/bd2/4.MPCformer"
OUT = os.path.join(ROOT, "logs_fig578")
PY = "/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python"
DRIVERS = ["driver_TM.log", "driver_DTAF.log", "driver_TM_adjpatch.log"]
# the 3 cells that were OOM-killed by a co-tenant job and had to be retried;
# wait on their metrics directly (the retry driver's own stdout was truncated).
PENDING_LOGS = [
    "TimeMosaic_Weather_L512_H720.log",
    "TimeMosaic_Electricity_L512_H96.log",
    "TimeMosaic_Electricity_L512_H192.log",
]

DATASETS = ["ETTh1", "Weather"]
HORIZONS = [96, 720]
LOOKBACKS = [48, 96, 192, 336, 512, 720]

def _has(path, token):
    return os.path.exists(path) and token in open(path, "rb").read()

def wait_all_done(poll=120, max_hours=36):
    t0 = time.time()
    while time.time() - t0 < max_hours * 3600:
        drivers_ok = all(_has(os.path.join(OUT, d), b"finished") for d in DRIVERS)
        jobs_ok = all(_has(os.path.join(OUT, j), b"mse:") for j in PENDING_LOGS)
        if drivers_ok and jobs_ok:
            return True
        time.sleep(poll)
    return False

def parse_metric(logpath):
    """return (mse, mae) from the last 'mse:..., mae:...' line, or (None,None)."""
    mse = mae = None
    try:
        with open(logpath, "r", errors="ignore") as f:
            for line in f:
                mm = re.search(r"mse:([0-9.eE+-]+)", line)
                ma = re.search(r"mae:([0-9.eE+-]+)", line)
                if mm and ma:
                    mse, mae = float(mm.group(1)), float(ma.group(1))
    except OSError:
        pass
    return mse, mae

def has_assert_fail(logpath):
    try:
        with open(logpath, "r", errors="ignore") as f:
            return "Expected seq_len" in f.read()
    except OSError:
        return False

def collect():
    """rows: list of dict(fig,dataset,model,H,L,mse,mae,note)"""
    rows = []
    # --- supplement runs (L != 96) ---
    for f in sorted(glob.glob(os.path.join(OUT, "*.log"))):
        base = os.path.basename(f)
        if base.startswith("driver"):
            continue
        # TimeMosaic_ETTh1_L48_H96.log  /  ..._adjpatch.log  /  DTAF_Weather_L512_H720.log
        m = re.match(r"(TimeMosaic|DTAF)_(ETTh1|Weather|Electricity)_L(\d+)_H(\d+)(_adjpatch)?\.log", base)
        if not m:
            continue
        model, ds, L, H, adj = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)
        mse, mae = parse_metric(f)
        note = ""
        if mse is None:
            if has_assert_fail(f):
                note = "FAIL: official patch [8,16,32] requires seq_len%32==0"
            else:
                note = "INCOMPLETE"
        elif adj:
            note = "adjusted patch [8,16,24] (L not divisible by 32)"
        rows.append(dict(fig=("Fig5" if ds == "Electricity" else ("Fig7" if ds == "ETTh1" else "Fig8")),
                         dataset=ds, model=model, H=H, L=L, mse=mse, mae=mae, note=note))
    # --- L=96 from main experiments ---
    for ds in DATASETS:
        for H in HORIZONS:
            for model, main_dir in [("TimeMosaic", "logs_timemosaic_official"),
                                    ("DTAF", "logs_dtaf")]:
                lp = os.path.join(ROOT, main_dir, f"{ds}_96_{H}.log")
                if model == "TimeMosaic" and not os.path.exists(lp):
                    # TM main logs sometimes use lowercase e.g. weather? check exact
                    cand = glob.glob(os.path.join(ROOT, main_dir, f"*{ds}*_96_{H}.log"))
                    lp = cand[0] if cand else lp
                mse, mae = parse_metric(lp) if os.path.exists(lp) else (None, None)
                note = "main experiment (L=96)" if mse is not None else "MISSING main log"
                rows.append(dict(fig=("Fig7" if ds == "ETTh1" else "Fig8"),
                                 dataset=ds, model=model, H=H, L=96, mse=mse, mae=mae, note=note))
    return rows

def write_outputs(rows):
    csv_path = os.path.join(OUT, "fig78_lookback_results.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["fig", "dataset", "model", "H", "L", "mse", "mae", "note"])
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["fig"], x["dataset"], x["model"], x["H"], x["L"])):
            w.writerow(r)
    # --- markdown report, panel by panel ---
    md_path = os.path.join(OUT, "fig78_lookback_report.md")
    with open(md_path, "w") as fh:
        fh.write("# Fig 7 / Fig 8 — lookback sensitivity (MSE)\n\n")
        fh.write("横轴 = lookback L (seq_len) ∈ {48,96,192,336,512,720}; 纵轴 = MSE。"
                 "L=96 取自主实验，其余为本次补跑。label_len 固定 48，seed=2021。\n\n")
        fh.write("**TimeMosaic 注意**：官方 patch_len_list=[8,16,32] 要求 seq_len 是 32 的倍数，"
                 "故 L∈{48,336,720} 官方配置必然断言失败；这些点用调整后的 patch_len_list=[8,16,24] "
                 "(24 同时整除 48/336/720) 补跑，已在 note 中标注。\n\n")
        for fig, ds in [("Fig 7", "ETTh1"), ("Fig 8", "Weather")]:
            fh.write(f"## {fig} — {ds}\n\n")
            for H in HORIZONS:
                fh.write(f"### {ds} H={H}\n\n")
                fh.write("| L | TimeMosaic MSE (MAE) | DTAF MSE (MAE) |\n")
                fh.write("|---:|---|---|\n")
                for L in LOOKBACKS:
                    cells = {}
                    for r in rows:
                        if r["dataset"] == ds and r["H"] == H and r["L"] == L:
                            cells[r["model"]] = r
                    line = f"| {L} |"
                    for model in ["TimeMosaic", "DTAF"]:
                        r = cells.get(model)
                        if r and r["mse"] is not None:
                            tag = " †" if r["note"].startswith("adjusted") else ""
                            line += f" {r['mse']:.4f} ({r['mae']:.4f}){tag} |"
                        elif r and r["note"].startswith("FAIL"):
                            line += f" — (see adjpatch) |"
                        else:
                            line += " — |"
                    fh.write(line + "\n")
                fh.write("\n")
        fh.write("† TimeMosaic 行带 † 的 L 点使用调整 patch [8,16,24]（官方 [8,16,32] 在此 L 不可运行）。\n")
    return csv_path, md_path

def pack_fig5():
    """merge TM + DTAF fig5 prediction dirs into one tarball + manifest.
    Only pred.npy / true.npy are copied (x.npy is ~3.2GB each and not needed)."""
    pack = os.path.join(OUT, "fig5_predictions_merged")
    tar = os.path.join(OUT, "fig5_predictions_merged.tar.gz")
    for stale in (pack, tar):
        if os.path.isdir(stale):
            shutil.rmtree(stale)
        elif os.path.exists(stale):
            os.remove(stale)
    os.makedirs(pack, exist_ok=True)
    man = []
    # TM: model_id Electricity_512_{H} ; DTAF: same model_id but des DTAF_Electricity
    for model in ["TimeMosaic", "DTAF"]:
        for H in [96, 192]:
            mid = f"Electricity_512_{H}"
            cands = sorted(glob.glob(os.path.join(ROOT, "results", f"{mid}_{model}_*")),
                           key=os.path.getmtime, reverse=True)
            if not cands:
                man.append((model, H, "NOT FOUND", ""))
                continue
            src = cands[0]
            if not os.path.exists(os.path.join(src, "pred.npy")):
                man.append((model, H, "NO pred.npy", os.path.basename(src)))
                continue
            leaf = os.path.basename(src)
            dst = os.path.join(pack, leaf)
            os.makedirs(dst, exist_ok=True)
            for fn in ("pred.npy", "true.npy"):
                p_src = os.path.join(src, fn)
                if os.path.exists(p_src):
                    shutil.copy2(p_src, os.path.join(dst, fn))
            man.append((model, H, "OK", leaf))
    with open(os.path.join(pack, "manifest.csv"), "w") as fh:
        fh.write("model,H,status,results_dir\n")
        for model, H, status, leaf in man:
            fh.write(f"{model},{H},{status},{leaf}\n")
    tar = os.path.join(OUT, "fig5_predictions_merged.tar.gz")
    if os.path.exists(tar):
        os.remove(tar)
    leaves = [os.path.basename(d) for d in glob.glob(os.path.join(pack, "*"))
              if os.path.isdir(d)] + ["manifest.csv"]
    subprocess.run(["tar", "-czf", tar, "-C", pack] + leaves, check=False)
    return tar, man

def main():
    log = open(os.path.join(OUT, "finalizer.log"), "w")
    def p(*a):
        print(*a, flush=True); print(*a, file=log, flush=True)
    p(f"finalizer start {time.strftime('%F %T')}")
    ok = wait_all_done()
    if not ok:
        p("TIMEOUT: drivers not finished after 12h")
    rows = collect()
    csv_path, md_path = write_outputs(rows)
    p(f"wrote {csv_path}  ({sum(1 for r in rows if r['mse'] is not None)} mse values)")
    p(f"wrote {md_path}")
    tar, man = pack_fig5()
    p(f"packed {tar}")
    for model, H, status, leaf in man:
        p(f"  fig5 {model} H={H}: {status}  {leaf}")
    # NOTE: the full-array npz (~2.6GB) is intentionally NOT generated — the user
    # cannot transfer files that large. A small per-sample curve extract is used
    # instead (see scripts/pack_fig5_npz.py --check-only for the alignment audit).
    p("--- npz full-array pack: SKIPPED by user request (too large to transfer) ---")
    p(f"finalizer done {time.strftime('%F %T')}")
    log.close()

if __name__ == "__main__":
    main()
