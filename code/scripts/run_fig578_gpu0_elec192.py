#!/usr/bin/env python3
"""Run the Fig5 TimeMosaic Electricity L=512 H=192 cell on GPU0 in parallel
with the GPU1 retry queue (Weather_512_720 -> Electricity H96).

Writes to the SAME job log the queue would use, so when the GPU1 driver
reaches this cell its resume check (done() looks for 'mse:') skips it.
The GPU1 driver needs ~10h to reach this cell; this run finishes earlier.
"""
import importlib.util
import os

ROOT = "/mnt/ha/bd2/4.MPCformer"
spec = importlib.util.spec_from_file_location(
    "sup", os.path.join(ROOT, "scripts", "run_fig578_supplement.py"))
sup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sup)

LOG = os.path.join(ROOT, "logs_fig578", "TimeMosaic_Electricity_L512_H192.log")

if sup.done(LOG):
    print("already done, nothing to run", flush=True)
else:
    cmd, mid = sup.build_tm("Electricity", 512, 192)
    print("cmd:", " ".join(cmd), flush=True)
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    rc = sup.run_guarded(cmd, LOG)
    print("rc =", rc, flush=True)
    print("metric:", sup.last_metric(LOG), flush=True)
print("gpu0 elec-h192 wrapper done", flush=True)
