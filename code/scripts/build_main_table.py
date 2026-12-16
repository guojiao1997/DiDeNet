#!/usr/bin/env python3
"""Build the unified paper main table: DiDeNet vs TimeMosaic vs DTAF.

The server-side logs use the historical internal key "MPCformer" for DiDeNet;
it is kept for reading the logs and mapped to "DiDeNet" in all outputs.

Sources (read-only):
  * DiDeNet (log key MPCformer) / TimeMosaic -> logs_timemosaic_official/training_cost_32cells.csv
                               (first occurrence per (dataset,pred_len) = seed 2021)
  * DTAF                    -> logs_dtaf/<Dataset>_96_<horizon>.log (mse:/mae: line)

Outputs:
  * comparison/main_table_3models.csv   (machine-readable, per-cell)
  * comparison/main_table_3models.md    (publication-ready)
"""
import csv
import os
import re

ROOT = "/mnt/ha/bd2/4.MPCformer"
CSV_IN = os.path.join(ROOT, "logs_timemosaic_official", "training_cost_32cells.csv")
DTAF_DIR = os.path.join(ROOT, "logs_dtaf")
OUT_DIR = os.path.join(ROOT, "comparison")
os.makedirs(OUT_DIR, exist_ok=True)

DS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Solar", "Traffic"]
HOR = [96, 192, 336, 720]
MODELS = ["MPCformer", "TimeMosaic", "DTAF"]  # internal keys used by the server-side logs
LABELS = {"MPCformer": "DiDeNet", "TimeMosaic": "TimeMosaic", "DTAF": "DTAF"}  # names used in the outputs


def load_csv_model(model):
    """first occurrence per (dataset, pred_len) = seed 2021 main run."""
    out = {}
    with open(CSV_IN) as fh:
        for row in csv.DictReader(fh):
            if row["model"] != model:
                continue
            key = (row["dataset"], int(row["pred_len"]))
            if key in out:
                continue
            out[key] = (float(row["mse"]), float(row["mae"]))
    return out


def load_dtaf():
    out = {}
    for d in DS:
        for h in HOR:
            f = os.path.join(DTAF_DIR, f"{d}_96_{h}.log")
            with open(f) as fh:
                m = re.search(r"mse:([0-9.]+), mae:([0-9.]+)", fh.read())
            out[(d, h)] = (float(m.group(1)), float(m.group(2)))
    return out


def best_idx(vals):
    """index of min; ties return the first index (caller marks tie separately)."""
    return min(range(len(vals)), key=lambda i: vals[i])


def fmt(x, bold=False):
    s = f"{x:.4f}"
    return f"**{s}**" if bold else s


def main():
    data = {
        "MPCformer": load_csv_model("MPCformer"),
        "TimeMosaic": load_csv_model("TimeMosaic"),
        "DTAF": load_dtaf(),
    }
    for m in MODELS:
        missing = [(d, h) for d in DS for h in HOR if (d, h) not in data[m]]
        assert not missing, f"{m} missing {missing}"

    # ---- per-cell winner tallies ----
    wins = {m: {"mse": 0, "mae": 0} for m in MODELS}
    ties = {"mse": 0, "mae": 0}

    # ---- build CSV ----
    csv_rows = []
    for d in DS:
        for h in HOR:
            mses = [data[m][(d, h)][0] for m in MODELS]
            maes = [data[m][(d, h)][1] for m in MODELS]
            bm = best_idx(mses)
            ba = best_idx(maes)
            # tie detection (within 1e-9)
            if sum(abs(v - mses[bm]) < 1e-9 for v in mses) > 1:
                bm = -1
            if sum(abs(v - maes[ba]) < 1e-9 for v in maes) > 1:
                ba = -1
            for i, m in enumerate(MODELS):
                wins[m]["mse"] += (i == bm)
                wins[m]["mae"] += (i == ba)
            ties["mse"] += (bm == -1)
            ties["mae"] += (ba == -1)
            csv_rows.append([
                d, h,
                data["MPCformer"][(d, h)][0], data["MPCformer"][(d, h)][1],
                data["TimeMosaic"][(d, h)][0], data["TimeMosaic"][(d, h)][1],
                data["DTAF"][(d, h)][0], data["DTAF"][(d, h)][1],
                LABELS[MODELS[bm]] if bm >= 0 else "tie",
                LABELS[MODELS[ba]] if ba >= 0 else "tie",
            ])

    csv_path = os.path.join(OUT_DIR, "main_table_3models.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "horizon",
                    "DiDeNet_mse", "DiDeNet_mae",
                    "TimeMosaic_mse", "TimeMosaic_mae",
                    "DTAF_mse", "DTAF_mae",
                    "best_mse", "best_mae"])
        w.writerows(csv_rows)

    # ---- build Markdown ----
    lines = []
    lines.append("# Long-term Forecasting: DiDeNet vs 2026 Baselines (seed 2021)")
    lines.append("")
    lines.append("Unified protocol: `seq_len=96`, `pred_len ∈ {96,192,336,720}`, 8 datasets × 4 horizons = 32 cells. Bold = best in the row (lower is better).")
    lines.append("")
    lines.append("## Per-cell results (MSE / MAE)")
    lines.append("")
    lines.append("| Dataset | Horizon | DiDeNet MSE | DiDeNet MAE | TimeMosaic MSE | TimeMosaic MAE | DTAF MSE | DTAF MAE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for d in DS:
        for h in HOR:
            mses = [data[m][(d, h)][0] for m in MODELS]
            maes = [data[m][(d, h)][1] for m in MODELS]
            bm = best_idx(mses)
            ba = best_idx(maes)
            if sum(abs(v - mses[bm]) < 1e-9 for v in mses) > 1:
                bm = -1
            if sum(abs(v - maes[ba]) < 1e-9 for v in maes) > 1:
                ba = -1
            cells = []
            for i, m in enumerate(MODELS):
                cells.append(fmt(mses[i], bold=(i == bm)))
                cells.append(fmt(maes[i], bold=(i == ba)))
            lines.append(f"| {d} | {h} | " + " | ".join(cells) + " |")
        # dataset mean row
        mses_m = [sum(data[m][(d, h)][0] for h in HOR) / 4 for m in MODELS]
        maes_m = [sum(data[m][(d, h)][1] for h in HOR) / 4 for m in MODELS]
        bm = best_idx(mses_m)
        ba = best_idx(maes_m)
        cells = [fmt(mses_m[i], bold=(i == bm)) if i == bm else fmt(mses_m[i]) for i in range(3)]
        # build mean row with bold
        row = []
        for i in range(3):
            row.append(fmt(mses_m[i], bold=(i == bm)))
            row.append(fmt(maes_m[i], bold=(i == ba)))
        lines.append(f"| {d} | **mean** | " + " | ".join(row) + " |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    lines.append("")
    lines.append("## Dataset-mean summary")
    lines.append("")
    lines.append("| Dataset | MPC MSE | TM MSE | DTAF MSE | MPC MAE | TM MAE | DTAF MAE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for d in DS:
        mses_m = [sum(data[m][(d, h)][0] for h in HOR) / 4 for m in MODELS]
        maes_m = [sum(data[m][(d, h)][1] for h in HOR) / 4 for m in MODELS]
        bm = best_idx(mses_m)
        ba = best_idx(maes_m)
        row = [fmt(mses_m[i], bold=(i == bm)) for i in range(3)] + [fmt(maes_m[i], bold=(i == ba)) for i in range(3)]
        lines.append(f"| {d} | " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## Win counts (32 cells; lower = better)")
    lines.append("")
    lines.append("| Model | MSE wins | MAE wins |")
    lines.append("|---|---:|---:|")
    for m in MODELS:
        lines.append(f"| {LABELS[m]} | {wins[m]['mse']} | {wins[m]['mae']} |")
    lines.append(f"| ties | {ties['mse']} | {ties['mae']} |")

    lines.append("")
    lines.append("## Overall average (8 datasets equally weighted)")
    lines.append("")
    for metric_idx, metric in enumerate(["MSE", "MAE"]):
        vals = []
        for m in MODELS:
            v = sum(data[m][(d, h)][metric_idx] for d in DS for h in HOR) / 32
            vals.append(v)
        b = best_idx(vals)
        parts = [fmt(vals[i], bold=(i == b)) for i in range(3)]
        lines.append(f"- **{metric}**: " + " / ".join(f"{LABELS[MODELS[i]]}={parts[i]}" for i in range(3)))

    lines.append("")
    lines.append("## Table notes / caveats")
    lines.append("")
    lines.append("1. **Loss mismatch**: DTAF is trained with its official **L1** loss; DiDeNet and TimeMosaic use **MSE**. Not strictly apples-to-apples — treat DTAF comparisons as indicative.")
    lines.append("2. **Unified `seq_len=96`**: DTAF's official configs use `seq_len=512`; we kept 96 to match the paper protocol. All other hyper-parameters of DTAF are taken verbatim from its official per-dataset scripts (`external/DTAF-main/scripts/DTAF/*.sh`).")
    lines.append("3. **Solar (DTAF)**: DTAF ships no official Solar config, so its Solar cells use the **default** hyper-parameters — flagged as non-official; do not over-claim on Solar.")
    lines.append("4. **Single seed (2021)**, consistent with the paper appendix. Differences <1% are within training noise — describe as *comparable* rather than *outperforms*. Borderline cells ETTh2-96 and ETTm1-96 were additionally verified on seeds 2022/2023 (see `training_cost_32cells.csv` supplement rows).")
    lines.append("5. **Hardware**: NVIDIA RTX A6000 (48 GB).")
    lines.append("6. DTAF per-cell logs: `logs_dtaf/`; TimeMosaic per-cell logs: `logs_timemosaic_official/`; DiDeNet per-cell logs (historical key `MPCformer`): `logsnew96/LongForecasting/`.")

    md_path = os.path.join(OUT_DIR, "main_table_3models.md")
    with open(md_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # console summary
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print("win counts:", {m: wins[m] for m in MODELS}, "ties:", ties)


if __name__ == "__main__":
    main()
