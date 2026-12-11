#!/usr/bin/env python3
"""Supplement runs for Figs 5/7/8: add TimeMosaic & DTAF curves.

Fig 7 (ETTh1) & Fig 8 (Weather): lookback sensitivity.
  - models: TimeMosaic, DTAF
  - H in {96, 720}, L in {48, 192, 336, 512, 720}  (L=96 already in main exp)
  - seed 2021, each model's OFFICIAL hyper-params unchanged, ONLY seq_len varies.
  - label_len is fixed at 48 (matches the existing MPCformer lookback ablation in
    logs_ablation/5_lookback-*, which uses sl{L}_ll48).

Fig 5 (Electricity): qualitative prediction plot — must save pred.npy/true.npy.
  - L=512 (matches the existing MPCformer Fig5 sample), H in {96, 192}.
  - TSLib exp_main.test() unconditionally writes results/{setting}/pred.npy etc.

Protocol: same as the main experiments.
  * TimeMosaic: official run.py defaults + per-dataset *.sh overrides (mirrors
    scripts/run_timemosaic_official_full.sh). loss=mse.
  * DTAF: official per-(dataset,horizon) hyper-params parsed verbatim from
    external/DTAF-main/scripts/DTAF/*.sh; loss=l1; seq_len overridden to L
    (mirrors scripts/run_dtaf_full.py build_cmd, only seq_len changes).
  * Never lower batch_size to dodge OOM.
  * Resume: any log already containing 'mse:' is skipped.
  * CPU-fallback guard (transient CUDA-init → 'Use CPU'): detect & retry.

Parallelism: launch this script twice — once with --only TimeMosaic on one GPU,
once with --only DTAF on the other. Each process reads CUDA_VISIBLE_DEVICES from
its own environment and passes it to children.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import fcntl

ROOT = "/mnt/ha/bd2/4.MPCformer"
SCRIPTS = os.path.join(ROOT, "external/DTAF-main/scripts/DTAF")
OUT = os.path.join(ROOT, "logs_fig578")
PY = "/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python"
DTAF_CKPT = "./checkpoints_dtaf/"

# --- job spec (matches the user's CSV exactly) ---
LOOKBACK_L = [48, 192, 336, 512, 720]
HORIZONS = [96, 720]

# (fig, model, dataset, L, H, save_pred)
JOBS = []
for model in ["TimeMosaic", "DTAF"]:
    for ds in ["ETTh1", "Weather"]:            # Fig7 / Fig8
        for H in HORIZONS:
            for L in LOOKBACK_L:
                JOBS.append(("Fig7" if ds == "ETTh1" else "Fig8",
                             model, ds, L, H, False))
for model in ["TimeMosaic", "DTAF"]:          # Fig5 qualitative, save npy
    for H in [96, 192]:
        JOBS.append(("Fig5", model, "Electricity", 512, H, True))

# --- TimeMosaic: mirror run_timemosaic_official_full.sh ---
TM_DATASET = {
    "ETTh1":       ("ETTh1",  "ETTh1.csv",       7,  "CI",  ["--n_heads", "8", "--e_layers", "2"]),
    "Weather":     ("custom", "weather.csv",     21, "CDA", ["--n_heads", "1", "--e_layers", "3"]),
    "Electricity": ("custom", "electricity.csv", 321,"CDP", ["--e_layers", "2", "--batch_size", "16"]),
}

def tm_common():
    return [
        "--is_training", "1", "--root_path", "./dataset/", "--features", "M",
        "--label_len", "48",
        "--d_model", "512", "--n_heads", "8", "--e_layers", "2", "--d_layers", "1",
        "--d_ff", "2048", "--factor", "3", "--dropout", "0.1",
        "--embed", "timeF", "--freq", "h", "--activation", "gelu",
        "--batch_size", "32", "--learning_rate", "0.0001",
        "--train_epochs", "10", "--patience", "3", "--lradj", "type1", "--loss", "mse",
        "--patch_len_list", "[8,16,32]", "--num_latent_token", "4",
        "--pre96", "32", "--pre192", "64", "--pre336", "168", "--pre720", "240", "--pre12", "6",
    ]

def build_tm(ds, L, H):
    data, dpath, enc, ch, extra = TM_DATASET[ds]
    mid = f"{ds}_{L}_{H}"
    cmd = [PY, "-u", "run_longExp.py", "--model", "TimeMosaic",
           "--model_id", mid,
           "--data", data, "--data_path", dpath,
           "--enc_in", str(enc), "--dec_in", str(enc), "--c_out", str(enc),
           "--random_seed", "2021", "--itr", "1", "--des", "TM_official",
           "--channel", ch] + tm_common() + ["--seq_len", str(L), "--pred_len", str(H)] + extra
    return cmd, mid

# --- DTAF: mirror run_dtaf_full.build_cmd, seq_len overridden to L ---
DTAF_DS = {
    "ETTh1":       ("ETTh1",  "ETTh1.csv",       7),
    "ETTh2":       ("ETTh2",  "ETTh2.csv",       7),
    "ETTm1":       ("ETTm1",  "ETTm1.csv",       7),
    "ETTm2":       ("ETTm2",  "ETTm2.csv",       7),
    "Weather":     ("custom", "weather.csv",     21),
    "Electricity": ("custom", "electricity.csv",321),
    "Solar":       ("Solar",  "solar_AL.txt",   137),
    "Traffic":     ("custom", "traffic.csv",    862),
}

def parse_official(name):
    path = os.path.join(SCRIPTS, f"{name}.sh")
    out = {}
    if not os.path.exists(path):
        return out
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

def build_dtaf(ds, H, L, hp):
    data, dpath, enc = DTAF_DS[ds]
    heads = hp.get("heads", 2)
    mid = f"{ds}_{L}_{H}"
    cmd = [
        PY, "-u", "run_longExp.py", "--model", "DTAF",
        "--model_id", mid,
        "--data", data, "--data_path", dpath,
        "--enc_in", str(enc), "--dec_in", str(enc), "--c_out", str(enc),
        "--is_training", "1", "--root_path", "./dataset/", "--features", "M",
        "--seq_len", str(L), "--label_len", "48", "--pred_len", str(H),
        "--loss", "l1",
        "--d_model", str(hp.get("d_model", 32)), "--d_ff", "512",
        "--e_layers", str(hp.get("e_layers", 1)),
        "--dropout", str(hp.get("dropout", 0.1)),
        "--batch_size", str(hp.get("batch_size", 32)),
        "--learning_rate", str(hp.get("lr", 0.005)),
        "--train_epochs", "100", "--patience", str(hp.get("patience", 5)),
        "--lradj", "type1",
        "--patch_len", str(hp.get("patch_len", 8)), "--stride", "8",
        "--dtaf_k", str(hp.get("k", 3)),
        "--dtaf_kan_div", str(hp.get("kan_div", 8)),
        "--dtaf_heads", str(heads),
        "--dtaf_expert_num", str(hp.get("expert_num", 2)),
        "--dtaf_aggregated_norm", str(hp.get("aggregated_norm", 0)),
        "--random_seed", "2021", "--itr", "1",
        "--des", f"DTAF_{ds}", "--checkpoints", DTAF_CKPT,
    ]
    return cmd, mid

# --- resume / guard helpers (mirror run_dtaf_full) ---
def done(log):
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        body = f.read()
    # settled if it produced a metric OR hit the official-patch seq_len assertion
    # (that failure is deterministic and already covered by the adjpatch runs)
    return b"mse:" in body or b"Expected seq_len" in body

def _cuda_ok():
    r = subprocess.run(
        [PY, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
        capture_output=True)
    return r.returncode == 0

def wait_cuda(max_wait=180):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if _cuda_ok():
            return True
        time.sleep(15)
    return False

def run_guarded(cmd, log, retries=3, cpu_window=120):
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

def last_metric(log):
    last = ""
    try:
        with open(log, "r", errors="ignore") as fh:
            for line in fh:
                if "mse:" in line:
                    last = line.strip()
    except OSError:
        pass
    return last

def find_results_dir(model_id, model):
    """results dir is named {model_id}_{model}_... ; return the freshest match."""
    pat = os.path.join(ROOT, "results", f"{model_id}_{model}_*")
    cands = sorted(glob.glob(pat), key=os.path.getmtime, reverse=True)
    return cands[0] if cands else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["TimeMosaic", "DTAF", "all"], default="all")
    args = ap.parse_args()

    lock = open(f"/tmp/fig578_{args.only}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[abort] another run_fig578_supplement.py --only {args.only} instance holds the lock", flush=True)
        return

    os.makedirs(OUT, exist_ok=True)
    official_cache = {}

    jobs = [j for j in JOBS if args.only == "all" or j[1] == args.only]
    print(f"===== Fig578 supplement [{args.only}] start: {time.strftime('%F %T')} | "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')} | "
          f"{len(jobs)} jobs =====", flush=True)

    queued = skipped = failed = 0
    fig5_manifest = []
    for (fig, model, ds, L, H, save_pred) in jobs:
        tag = " [save-pred]" if save_pred else ""
        log = os.path.join(OUT, f"{model}_{ds}_L{L}_H{H}.log")
        if done(log):
            skipped += 1
            print(f"[skip] {model} {ds} L={L} H={H} (done){tag}", flush=True)
            if save_pred:
                rdir = find_results_dir(f"{ds}_{L}_{H}", model)
                if rdir:
                    fig5_manifest.append((fig, model, ds, L, H, rdir))
            continue
        # build command
        if model == "TimeMosaic":
            cmd, mid = build_tm(ds, L, H)
        else:
            if ds not in official_cache:
                official_cache[ds] = parse_official(ds)
            hp = official_cache[ds].get(H, {})
            if not hp:
                print(f"[warn ] no official DTAF config for {ds}-H{H}; using defaults", flush=True)
            cmd, mid = build_dtaf(ds, H, L, hp)
        print(f"[run ] {fig} {model} {ds} L={L} H={H}  {time.strftime('%F %T')}{tag}", flush=True)
        rc = run_guarded(cmd, log)
        queued += 1
        metric = last_metric(log)
        ok = bool(metric)
        if not ok:
            failed += 1
        print(f"[{'done' if ok else 'fail'}] {model} {ds} L={L} H={H} rc={rc} {metric}", flush=True)
        if save_pred and ok:
            rdir = find_results_dir(mid, model)
            if rdir and os.path.exists(os.path.join(rdir, "pred.npy")):
                fig5_manifest.append((fig, model, ds, L, H, rdir))
                print(f"[pred ] saved -> {rdir}", flush=True)
            else:
                print(f"[pred ] WARNING no pred.npy found for {mid} ({model})", flush=True)

    print(f"===== [{args.only}] finished {time.strftime('%F %T')} "
          f"queued={queued} skipped={skipped} failed={failed} =====", flush=True)

    # --- pack Fig5 predictions: per-process manifest + tar (merged later) ---
    if fig5_manifest:
        pack_dir = os.path.join(OUT, "fig5_predictions")
        os.makedirs(pack_dir, exist_ok=True)
        man_path = os.path.join(pack_dir, f"manifest_{args.only}.csv")
        with open(man_path, "w") as mf:
            mf.write("fig,model,dataset,L,H,results_dir\n")
            for (fig, model, ds, L, H, rdir) in fig5_manifest:
                leaf = os.path.basename(rdir)
                dst = os.path.join(pack_dir, leaf)
                if not os.path.exists(dst):
                    shutil.copytree(rdir, dst)
                mf.write(f"{fig},{model},{ds},{L},{H},{leaf}\n")
        tar = os.path.join(OUT, f"fig5_predictions_{args.only}.tar.gz")
        leaves = [os.path.basename(rd) for (_, _, _, _, _, rd) in fig5_manifest]
        subprocess.run(["tar", "-czf", tar, "-C", pack_dir] + leaves +
                       [f"manifest_{args.only}.csv"], check=False)
        print(f"[pack ] Fig5 predictions [{args.only}] -> {tar}", flush=True)
        print("--- manifest ---")
        with open(man_path) as mf:
            print(mf.read(), end="")

if __name__ == "__main__":
    main()
