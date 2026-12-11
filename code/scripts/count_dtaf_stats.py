#!/usr/bin/env python3
"""DTAF parameter count + per-epoch training time, same口径 as MPC/TM.

* Parameter count: instantiate each model with the EXACT config parsed from its
  ETTh1-96 training log's `Namespace(...)` line, then count
  `sum(p.numel() for p in model.parameters() if p.requires_grad)` -- identical
  to count_params.py. MPCformer and TimeMosaic are counted in the same run to
  cross-validate the口径 (expect ~0.128M and ~6.98M).
* Per-epoch time: average of all `Epoch: N cost time: X` lines in the log --
  that print spans ONLY the training loop (exp_main.py L151 vs L223; vali/test
  run after the print), matching the `mean_epoch_s` column in
  training_cost_32cells.csv (TM ETTh1-96 = 28.821s reproduces this exactly).
"""
import ast
import os
import re
import sys
from argparse import Namespace

ROOT = "/mnt/ha/bd2/4.MPCformer"
sys.path.insert(0, ROOT)


def parse_namespace_line(logpath):
    with open(logpath, errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("Namespace("):
                inner = line[len("Namespace("):]
                assert inner.endswith(")"), inner[-40:]
                inner = inner[:-1]
                tree = ast.parse("dict(" + inner + ")", mode="eval")
                call = tree.body
                assert isinstance(call, ast.Call)
                out = {}
                for kw in call.keywords:
                    out[kw.arg] = ast.literal_eval(kw.value)
                return out
    raise RuntimeError(f"No Namespace line in {logpath}")


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def per_epoch_times(logpath):
    vals = []
    with open(logpath, errors="ignore") as fh:
        for line in fh:
            m = re.search(r"Epoch:\s*(\d+)\s+cost time:\s*([0-9.]+)", line)
            if m:
                vals.append((int(m.group(1)), float(m.group(2))))
    return vals


def main():
    targets = [
        ("MPCformer",  "MPCformer",  "logsnew96/LongForecasting/MPCformer_ETTh1_96_96.log"),
        ("TimeMosaic", "TimeMosaic", "logs_timemosaic_official/ETTh1_96_96.log"),
        ("DTAF",       "DTAF",       "logs_dtaf/ETTh1_96_96.log"),
    ]
    import importlib
    for label, modname, log in targets:
        path = os.path.join(ROOT, log)
        print(f"=== {label} (ETTh1-96, from {log}) ===")
        try:
            cfg = parse_namespace_line(path)
            args = Namespace(**cfg)
            mod = importlib.import_module(f"models.{modname}")
            model = mod.Model(args)
            n = count_trainable(model)
            print(f"  trainable params: {n:,}  ({n/1e6:.4f} M)")
        except Exception as e:
            print(f"  [param count skipped] {type(e).__name__}: {e}")
        try:
            times = per_epoch_times(path)
            if times:
                vals = [t for _, t in times]
                print(f"  epochs run: {len(times)}  epoch range: {min(t for t,_ in times)}-{max(t for t,_ in times)}")
                print(f"  per-epoch cost time (s): mean={sum(vals)/len(vals):.4f}  "
                      f"min={min(vals):.4f}  max={max(vals):.4f}  "
                      f"first={vals[0]:.4f}  mean_excl_ep1={sum(vals[1:])/max(1,len(vals)-1):.4f}")
        except Exception as e:
            print(f"  [per-epoch skipped] {type(e).__name__}: {e}")
        print()


if __name__ == "__main__":
    main()
