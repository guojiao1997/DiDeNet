import os
import re
import csv

BASE_DIR = "/mnt/ha/bd2/4.MPCformer/comparison_experiments"
LOG_DIR = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

results = []

pattern = re.compile(
    r"(?P<model_name>[^_]+)_(?P<dataset>[^_]+)_(?P<seq_len>\d+)_(?P<pred_len>\d+)\.log"
)

metrics_pattern = re.compile(
    r"mse:(?P<mse>[0-9.]+),\s*mae:(?P<mae>[0-9.]+),\s*rse:(?P<rse>[0-9.]+),\s*rmse:(?P<rmse>[0-9.]+)"
)

for filename in os.listdir(LOG_DIR):
    match = pattern.match(filename)
    if not match:
        continue

    model_name = match.group("model_name")
    dataset = match.group("dataset")
    seq_len = int(match.group("seq_len"))
    pred_len = int(match.group("pred_len"))

    log_path = os.path.join(LOG_DIR, filename)

    try:
        with open(log_path, "r") as f:
            content = f.read()

        metrics_match = metrics_pattern.search(content)
        if metrics_match:
            mse = float(metrics_match.group("mse"))
            mae = float(metrics_match.group("mae"))
            rse = float(metrics_match.group("rse"))
            rmse = float(metrics_match.group("rmse"))

            results.append({
                "model": model_name,
                "dataset": dataset,
                "seq_len": seq_len,
                "pred_len": pred_len,
                "mse": mse,
                "mae": mae,
                "rse": rse,
                "rmse": rmse
            })
        else:
            print(f"No metrics found in {filename}")
    except Exception as e:
        print(f"Error reading {filename}: {e}")

results.sort(key=lambda x: (x["model"], x["dataset"], x["seq_len"], x["pred_len"]))

csv_path = os.path.join(RESULTS_DIR, "comparison_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["model", "dataset", "seq_len", "pred_len", "mse", "mae", "rse", "rmse"])
    writer.writeheader()
    writer.writerows(results)

print(f"Results saved to {csv_path}")
print(f"Total experiments collected: {len(results)}")

print("\n=== Summary ===")
for model in sorted(set(r["model"] for r in results)):
    print(f"\n{model}:")
    for dataset in sorted(set(r["dataset"] for r in results if r["model"] == model)):
        print(f"  {dataset}:")
        for seq_len in sorted(set(r["seq_len"] for r in results if r["model"] == model and r["dataset"] == dataset)):
            for pred_len in sorted(set(r["pred_len"] for r in results if r["model"] == model and r["dataset"] == dataset and r["seq_len"] == seq_len)):
                r = next(x for x in results if x["model"] == model and x["dataset"] == dataset and x["seq_len"] == seq_len and x["pred_len"] == pred_len)
                print(f"    seq_len={seq_len}, pred_len={pred_len}: mse={r['mse']:.6f}, mae={r['mae']:.6f}, rmse={r['rmse']:.6f}")
