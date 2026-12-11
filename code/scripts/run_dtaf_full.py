#!/usr/bin/env python3
"""Overnight DTAF sweep, official per-dataset / per-horizon hyper-parameters.

Protocol notes
--------------
* seq_len is kept at 96 (our unified protocol), NOT the official 512.
* loss is the official L1; epoch budget 100 with the official per-dataset patience.
* hyper-parameters are parsed straight out of external/DTAF-main/scripts/DTAF/*.sh,
  so nothing is hand-copied or re-tuned.
* any cell whose log already contains "mse:" is skipped.
* a wall-clock budget stops the queue from launching new cells too late.
"""
import json
import os
import re
import subprocess
import sys
import time
import fcntl

ROOT = "/mnt/ha/bd2/4.MPCformer"
SCRIPTS = os.path.join(ROOT, "external/DTAF-main/scripts/DTAF")
OUT = os.path.join(ROOT, "logs_dtaf")
PY = "/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python"
CKPT = "./checkpoints_dtaf/"
BUDGET_S = 40 * 3600   # no practical cut-off: run until the queue is exhausted

# name -> (data, data_path, enc_in)
DS = {
    "ETTh1": ("ETTh1", "ETTh1.csv", 7),
    "ETTh2": ("ETTh2", "ETTh2.csv", 7),
    "ETTm1": ("ETTm1", "ETTm1.csv", 7),
    "ETTm2": ("ETTm2", "ETTm2.csv", 7),
    "Weather": ("custom", "weather.csv", 21),
    "Electricity": ("custom", "electricity.csv", 321),
    "Solar": ("Solar", "solar_AL.txt", 137),
    "Traffic": ("custom", "traffic.csv", 862),
}
# cheapest first; Traffic cells are ~8h each and will normally be cut by the budget
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Solar", "Traffic"]
HORIZONS = [96, 192, 336, 720]


def parse_official(name):
    """return {horizon: hyper-params dict}"""
    path = os.path.join(SCRIPTS, f"{name}.sh")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m_h = re.search(r'\{"horizon":(\d+)\}', line)
            m_p = re.search(r"--model-hyper-params\s+'(\{.*?\})'", line)
            if not (m_h and m_p):
                continue
            try:
                hp = json.loads(m_p.group(1))
            except json.JSONDecodeError:
                continue
            out[int(m_h.group(1))] = hp
    return out


def build_cmd(name, horizon, hp):
    data, dpath, enc = DS[name]
    heads = hp.get("heads", 2)
    cmd = [
        PY, "-u", "run_longExp.py",
        "--model", "DTAF",
        "--model_id", f"{name}_96_{horizon}",
        "--data", data, "--data_path", dpath,
        "--enc_in", str(enc), "--dec_in", str(enc), "--c_out", str(enc),
        "--is_training", "1", "--root_path", "./dataset/", "--features", "M",
        "--seq_len", "96", "--label_len", "48", "--pred_len", str(horizon),
        "--loss", "l1",
        "--d_model", str(hp.get("d_model", 32)),
        "--d_ff", "512",
        "--e_layers", str(hp.get("e_layers", 1)),
        "--dropout", str(hp.get("dropout", 0.1)),
        "--batch_size", str(hp.get("batch_size", 32)),
        "--learning_rate", str(hp.get("lr", 0.005)),
        "--train_epochs", "100",
        "--patience", str(hp.get("patience", 5)),
        "--lradj", "type1",
        "--patch_len", str(hp.get("patch_len", 8)),
        "--stride", "8",
        "--dtaf_k", str(hp.get("k", 3)),
        "--dtaf_kan_div", str(hp.get("kan_div", 8)),
        "--dtaf_heads", str(heads),
        "--dtaf_expert_num", str(hp.get("expert_num", 2)),
        "--dtaf_aggregated_norm", str(hp.get("aggregated_norm", 0)),
        "--random_seed", "2021", "--itr", "1",
        "--des", f"DTAF_{name}", "--checkpoints", CKPT,
    ]
    return cmd


def done(log):
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        return b"mse:" in f.read()


def _cuda_ok():
    r = subprocess.run(
        [PY, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
        capture_output=True)
    return r.returncode == 0


def wait_cuda(max_wait=180):
    """poll torch.cuda.is_available(); return True once seen, False after max_wait."""
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if _cuda_ok():
            return True
        time.sleep(15)
    return False


def run_guarded(cmd, log, retries=3, cpu_window=120):
    """Launch cmd; if its log shows 'Use CPU' within cpu_window seconds, kill & retry.

    Guards against the transient CUDA-init failure where a job silently falls back
    to CPU (both GPUs idle, 100% CPU burn). Retries up to `retries` times.
    """
    for attempt in range(1, retries + 1):
        if not wait_cuda():
            print(f"[cuda] unavailable after wait; launching anyway (attempt {attempt})", flush=True)
        with open(log, "wb") as fh:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        fell_cpu = False
        t0 = time.time()
        while time.time() - t0 < cpu_window:
            if p.poll() is not None:
                break
            time.sleep(10)
            try:
                with open(log, "r", errors="ignore") as f:
                    if "Use CPU" in f.read():
                        fell_cpu = True
                        break
            except OSError:
                pass
        if fell_cpu:
            print(f"[cpu-guard] attempt {attempt}: detected 'Use CPU', killing pid {p.pid}", flush=True)
            p.kill()
            try:
                p.wait(timeout=30)
            except Exception:
                pass
            time.sleep(20)
            continue
        rc = p.wait()
        return rc
    print("[cpu-guard] exhausted retries, giving up on this cell", flush=True)
    return -1


def main():
    # single-instance guard
    lock = open("/tmp/dtaf_full.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[abort] another run_dtaf_full.py instance holds the lock", flush=True)
        return

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    queued = skipped = 0

    for name in ORDER:
        official = parse_official(name)
        for horizon in HORIZONS:
            # fall back to default hyper-params if the dataset/horizon has no
            # official config (e.g. Solar). Tagged in the log & footnoted in the
            # paper table as non-official.
            hp = official.get(horizon, {})
            log = os.path.join(OUT, f"{name}_96_{horizon}.log")
            if done(log):
                skipped += 1
                continue
            if time.time() - t0 > BUDGET_S:
                print(f"[budget] stopping before {name}-{horizon} (> {BUDGET_S/3600:.0f}h)", flush=True)
                print(f"[summary] queued={queued} skipped={skipped}", flush=True)
                return
            tag = "" if hp else "  [default hp: no official config]"
            print(f"[run ] {name}-{horizon}  {time.strftime('%F %T')}{tag}", flush=True)
            rc = run_guarded(build_cmd(name, horizon, hp), log)
            queued += 1
            last = ""
            try:
                with open(log, "r", errors="ignore") as fh:
                    for line in fh:
                        if "mse:" in line:
                            last = line.strip()
            except OSError:
                pass
            print(f"[{'done' if last else 'fail'}] {name}-{horizon} rc={rc} {last}", flush=True)

    print(f"[summary] queued={queued} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()
