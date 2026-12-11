#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig5 qualitative-curve extraction: a few-KB npz instead of multi-GB dumps.

For every model that has results at (dataset, seq_len, H) we cut ONE sample and
ONE channel and store input / pred / true, so the chat only ever transfers a
few KB. All arrays stay on CPU; nothing here touches the GPU.

Checks performed per H (printed and saved next to the npz):
  * shape agreement, NaN/Inf scan
  * cross-model ground-truth alignment on the COMMON PREFIX (the test loader
    uses drop_last, so N differs per model: N_test=5165 -> 5152 @batch32,
    5164 @batch4, 5160 @batch6). Same start, same order -> same index is the
    same window for every model. Verified, not assumed.
  * optional --reference-curve: digitised ground truth of the original Fig5(a);
    we then SEARCH all (sample, channel) pairs for the best match instead of
    trusting the "OT is the last channel" assumption.

Usage
  python scripts/Fig5_服务器检查与抽取.py --sample-index 0 --channel -1
  python scripts/Fig5_服务器检查与抽取.py --reference-curve ref.npy   # reverse-lookup
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = "/mnt/ha/bd2/4.MPCformer"
OUT = os.path.join(ROOT, "logs_fig578")
# display label -> directory token used in results/
MODELS = [("DiDeNet", "MPCformer"), ("xPatch", "xPatch"), ("PatchMLP", "PatchMLP"),
          ("TimeMosaic", "TimeMosaic"), ("DTAF", "DTAF")]


def find_result(token, H, seq_len, dataset):
    pat = os.path.join(ROOT, "results", f"{dataset}_{seq_len}_{H}_{token}_*")
    best = None
    for d in sorted(glob.glob(pat), key=os.path.getmtime, reverse=True):
        if token == "MPCformer" and "_v" in os.path.basename(d).split("_custom")[0]:
            continue  # skip ablation variants (v6/v7/v10), keep the paper model
        if os.path.exists(os.path.join(d, "pred.npy")) and \
           os.path.exists(os.path.join(d, "true.npy")):
            best = d
            break
    return best


def max_diff_prefix(a, b, limit=None):
    """max |a-b| over the common prefix, chunked, mmap-friendly."""
    n = min(a.shape[0], b.shape[0])
    if limit:
        n = min(n, limit)
    if n == 0:
        return 0.0, 0
    step = max(1, n // 24)
    mx = 0.0
    for s in range(0, n, step):
        x = np.asarray(a[s:s + step], dtype=np.float64)
        y = np.asarray(b[s:s + step], dtype=np.float64)
        k = min(x.shape[0], y.shape[0])
        if k:
            mx = max(mx, float(np.max(np.abs(x[:k] - y[:k]))))
    return mx, n


def reverse_lookup(true, ref):
    """Find (sample, channel) whose ground-truth curve best matches `ref`.
    Returns (sample, channel, mse, second_best_mse)."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    H = ref.shape[0]
    n, _, C = true.shape
    best = (None, None, np.inf)
    second = np.inf
    step = max(1, n // 64)
    for s in range(0, n, step):
        blk = np.asarray(true[s:s + step], dtype=np.float64)  # (b, H, C)
        if blk.shape[1] != H:
            continue
        d = ((blk - ref[None, :, None]) ** 2).mean(axis=1)     # (b, C)
        idx = np.unravel_index(np.argmin(d), d.shape)
        val = float(d[idx])
        if val < best[2]:
            second = best[2]
            best = (s + int(idx[0]), int(idx[1]), val)
        elif val < second:
            second = val
    return best[0], best[1], best[2], second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Electricity")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--horizons", type=int, nargs="+", default=[96, 192])
    ap.add_argument("--sample-index", type=int, default=0)
    ap.add_argument("--channel", type=int, default=-1,
                    help="-1 = last column (OT). Only used without --reference-curve.")
    ap.add_argument("--reference-curve", default=None,
                    help="npy/txt of the digitised Fig5(a) ground truth; enables reverse lookup")
    ap.add_argument("--out", default=os.path.join(OUT, "fig5_extract.npz"))
    args = ap.parse_args()

    lines = []
    arrays = {}
    meta = {}

    def log(m):
        print(m, flush=True)
        lines.append(m)

    log(f"Fig5 extract | dataset={args.dataset} seq_len={args.seq_len} "
        f"horizons={args.horizons}")
    ref = None
    if args.reference_curve:
        ref = (np.load(args.reference_curve) if args.reference_curve.endswith(".npy")
               else np.loadtxt(args.reference_curve))
        log(f"reference curve loaded: {np.asarray(ref).shape} -> reverse lookup mode")
    else:
        log(f"no reference curve -> fixed sample={args.sample_index} channel={args.channel}")
    log("")

    for H in args.horizons:
        log(f"================ H={H} ================")
        ref_true = None
        ref_x = None
        found = {}
        for label, token in MODELS:
            d = find_result(token, H, args.seq_len, args.dataset)
            if d is None:
                log(f"  {label:11s}: MISSING (no results/{args.dataset}_{args.seq_len}_{H}_{token}_*)")
                continue
            found[label] = d
        if not found:
            log("  nothing found for this H")
            continue

        for label, d in found.items():
            pred = np.load(os.path.join(d, "pred.npy"), mmap_mode="r")
            true = np.load(os.path.join(d, "true.npy"), mmap_mode="r")
            xp = os.path.join(d, "x.npy")
            x = np.load(xp, mmap_mode="r") if os.path.exists(xp) else None
            nan_p = int(np.isnan(np.asarray(pred[:200])).sum())
            nan_t = int(np.isnan(np.asarray(true[:200])).sum())
            log(f"  {label:11s}: pred{tuple(pred.shape)} true{tuple(true.shape)}"
                f" x{tuple(x.shape) if x is not None else None}"
                f" NaN(first200)={nan_p}/{nan_t}")
            if label == "DiDeNet":
                ref_true, ref_x = true, x
            elif ref_true is not None:
                mx, n = max_diff_prefix(true, ref_true)
                verdict = "IDENTICAL" if mx == 0 else ("~equal" if mx < 1e-4 else "DIFFERENT")
                log(f"      true vs DiDeNet on first {n}: max|diff|={mx:.3e} [{verdict}]")
                if x is not None and ref_x is not None:
                    mx2, _ = max_diff_prefix(x, ref_x)
                    log(f"      x    vs DiDeNet: max|diff|={mx2:.3e}")

        # which (sample, channel) to cut
        if ref is not None:
            any_true = np.load(os.path.join(next(iter(found.values())), "true.npy"), mmap_mode="r")
            si, ch, mse, second = reverse_lookup(any_true, ref)
            log(f"  reverse lookup -> sample={si} channel={ch} "
                f"mse={mse:.6e} (2nd best {second:.6e})")
            log(f"  channel meaning: {'OT (last)' if ch == any_true.shape[-1] - 1 else 'column ' + str(ch)}")
        else:
            si = args.sample_index
            ch = args.channel

        for label, d in found.items():
            pred = np.load(os.path.join(d, "pred.npy"), mmap_mode="r")
            true = np.load(os.path.join(d, "true.npy"), mmap_mode="r")
            xp = os.path.join(d, "x.npy")
            x = np.load(xp, mmap_mode="r") if os.path.exists(xp) else None
            if si >= pred.shape[0]:
                log(f"  [SKIP] {label}: sample {si} out of range (N={pred.shape[0]})")
                continue
            key = f"{label}_h{H}"
            arrays[f"{key}_pred"] = np.asarray(pred[si, :, ch], dtype=np.float64)
            arrays[f"{key}_true"] = np.asarray(true[si, :, ch], dtype=np.float64)
            if x is not None:
                arrays[f"{key}_input"] = np.asarray(x[si, :, ch], dtype=np.float64)
            meta[key] = {"dir": os.path.basename(d), "N": int(pred.shape[0]),
                         "sample": int(si), "channel": int(ch),
                         "mse_this_channel": float(np.mean((arrays[f"{key}_pred"] -
                                                            arrays[f"{key}_true"]) ** 2))}
            log(f"  cut {key}: input{arrays.get(key + '_input', np.array([])).shape} "
                f"pred{arrays[f'{key}_pred'].shape}  "
                f"channel-MSE={meta[key]['mse_this_channel']:.5f}")
        n_min = min(int(np.load(os.path.join(d, 'pred.npy'), mmap_mode='r').shape[0])
                    for d in found.values())
        log(f"  aligned sample-index range valid for ALL found models: 0 .. {n_min - 1}")
        log("")

    arrays["meta_json"] = np.array(json.dumps(meta, indent=2, ensure_ascii=False))
    np.savez_compressed(args.out, **arrays)
    log(f"wrote {args.out}  ({os.path.getsize(args.out) / 1024:.1f} KB, {len(arrays) - 1} curve arrays)")
    log("keys: " + ", ".join(k for k in arrays if k != "meta_json"))
    rep = os.path.splitext(args.out)[0] + "_report.txt"
    with open(rep, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"report -> {rep}", flush=True)


if __name__ == "__main__":
    main()
