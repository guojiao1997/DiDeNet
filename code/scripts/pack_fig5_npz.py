#!/usr/bin/env python3
"""Pack the Fig5 qualitative predictions into one .npz, with alignment checks.

Fig5 overlays MPCformer / TimeMosaic / DTAF on the SAME ground-truth curve at
Electricity, seq_len=512, H in {96,192}. That is only valid if every model's
true.npy refers to the same test samples in the same order, so we verify:

  1. every (model, H) has pred.npy + true.npy with matching shapes
  2. true.npy agrees across models ON THE COMMON PREFIX (max abs diff reported;
     MPCformer is the reference because the existing Fig5 was drawn from it)

Note on sample counts: the test loader uses drop_last=True, so each model keeps
floor(N_test / batch_size) * batch_size samples. With N_test = 5165 that gives
MPCformer 5152 (batch 32), DTAF 5164 (batch 4), TimeMosaic 5160 (batch 6).
The counts differ but the ORDER and START are identical, so any sample index
below min(N) is directly comparable across models. This is checked, not assumed.

The .npz contains only TimeMosaic + DTAF (the two newly-added baselines);
MPCformer is already on the user's side and is used here as the alignment
reference. Arrays are stored as float32, keys like 'tm_h96_pred'.

Usage:
  python scripts/pack_fig5_npz.py --check-only   # verify whatever exists now
  python scripts/pack_fig5_npz.py                # require TM+DTAF, write npz
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = "/mnt/ha/bd2/4.MPCformer"
OUT = os.path.join(ROOT, "logs_fig578")
MODELS = [("MPCformer", "mpc"), ("TimeMosaic", "tm"), ("DTAF", "dtaf")]
HORIZONS = [96, 192]


def find_result(model, H):
    """Newest results dir for this model/H that actually holds pred+true."""
    pat = os.path.join(ROOT, "results", f"Electricity_512_{H}_{model}_*")
    for d in sorted(glob.glob(pat), key=os.path.getmtime, reverse=True):
        if os.path.exists(os.path.join(d, "pred.npy")) and \
           os.path.exists(os.path.join(d, "true.npy")):
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT, "fig5_predictions.npz"))
    args = ap.parse_args()

    report = []
    arrays = {}
    meta = {}
    ok = True

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    log("Fig5 alignment check — Electricity, seq_len=512, target channel = OT (last)")
    log("")

    for H in HORIZONS:
        log(f"=== H={H} ===")
        ref_true = None
        shapes = {}
        for model, short in MODELS:
            d = find_result(model, H)
            if d is None:
                log(f"  {model:11s}: MISSING (no pred.npy/true.npy yet)")
                if model != "MPCformer":
                    ok = False
                continue
            meta[f"{short}_h{H}"] = os.path.basename(d)
            pred = np.load(os.path.join(d, "pred.npy"), mmap_mode="r")
            true = np.load(os.path.join(d, "true.npy"), mmap_mode="r")
            shapes[model] = (pred.shape, true.shape)
            line = f"  {model:11s}: pred{tuple(pred.shape)} true{tuple(true.shape)} {pred.dtype}"
            if pred.shape != true.shape:
                line += "  [SHAPE MISMATCH pred!=true]"
                ok = False
            log(line)
            if model == "MPCformer":
                ref_true = true
            elif ref_true is not None:
                # compare on the common prefix: drop_last makes N differ per model
                n_common = min(true.shape[0], ref_true.shape[0])
                step = max(1, n_common // 32)
                mx = 0.0
                for s in range(0, n_common, step):
                    a = np.asarray(true[s:s + step], dtype=np.float64)
                    b = np.asarray(ref_true[s:s + step], dtype=np.float64)
                    k = min(a.shape[0], b.shape[0])
                    mx = max(mx, float(np.max(np.abs(a[:k] - b[:k]))))
                verdict = "IDENTICAL" if mx == 0.0 else ("~equal" if mx < 1e-4 else "DIFFERENT")
                log(f"    -> true vs MPCformer on first {n_common} samples: "
                    f"max|diff| = {mx:.3e}  [{verdict}]")
                log(f"    -> usable aligned sample index range: 0 .. {n_common - 1}")
                if mx >= 1e-4:
                    ok = False
            if model != "MPCformer" and not args.check_only:
                arrays[f"{short}_h{H}_pred"] = np.asarray(pred, dtype=np.float32)
                arrays[f"{short}_h{H}_true"] = np.asarray(true, dtype=np.float32)
        # shapes may differ in N only (drop_last); horizons/channels must agree
        ps = {m: s[0] for m, s in shapes.items()}
        tails = {m: s[1:] for m, s in ps.items()}
        if len(set(tails.values())) > 1:
            log(f"  [WARN] pred horizon/channel dims differ across models: {ps}")
            ok = False
        if ps:
            n_min = min(v[0] for v in ps.values())
            log(f"  pred N per model: {ps}")
            log(f"  => use a sample index < {n_min} and it is aligned for all models")
        log("")

    if args.check_only:
        log("check-only: no npz written")
    elif not ok:
        log("NOT writing npz: alignment/shape problems or missing arrays (see above)")
    else:
        arrays["meta_json"] = np.array(json.dumps(meta, indent=2))
        log(f"writing {args.out}  ({len(arrays) - 1} arrays + meta_json)")
        np.savez_compressed(args.out, **arrays)
        log(f"npz size: {os.path.getsize(args.out) / 1e9:.2f} GB")
        for k, v in arrays.items():
            if k != "meta_json":
                log(f"  {k}: {v.shape} {v.dtype}")

    rep_path = os.path.join(OUT, "fig5_alignment_report.txt")
    with open(rep_path, "w") as fh:
        fh.write("\n".join(report) + "\n")
    print(f"\nreport -> {rep_path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
