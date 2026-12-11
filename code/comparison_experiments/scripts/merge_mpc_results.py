import os
import re
import csv
import pandas as pd

BASE_DIR = "/mnt/ha/bd2/4.MPCformer"
ABLATION_DIR = os.path.join(BASE_DIR, "logs_ablation")
EXISTING_CSV = os.path.join(BASE_DIR, "comparison_experiments/results/comparison_results.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "comparison_experiments/results/comparison_results_all.csv")
OUTPUT_EXCEL = os.path.join(BASE_DIR, "comparison_experiments/results/comparison_results_all.xlsx")

SEQ_LENS = [48, 96, 192, 336, 512, 720]
DATASETS = ["ETTh1", "weather"]
PRED_LENS = [96, 720]

metrics_pattern = re.compile(
    r"mse:(?P<mse>[0-9.]+),\s*mae:(?P<mae>[0-9.]+),\s*rse:(?P<rse>[0-9.]+),\s*rmse:(?P<rmse>[0-9.]+)"
)

mpc_results = []

for seq_len in SEQ_LENS:
    lookback_dir = os.path.join(ABLATION_DIR, f"5_lookback-{seq_len}")
    if not os.path.exists(lookback_dir):
        print(f"Warning: {lookback_dir} not found")
        continue

    for dataset in DATASETS:
        for pred_len in PRED_LENS:
            log_filename = f"MPCformer_{dataset}_{seq_len}_{pred_len}.log"
            log_path = os.path.join(lookback_dir, log_filename)

            if not os.path.exists(log_path):
                print(f"Warning: {log_path} not found")
                continue

            try:
                with open(log_path, "r") as f:
                    content = f.read()

                # Find all matches, take the last one (test result)
                matches = list(metrics_pattern.finditer(content))
                if matches:
                    last_match = matches[-1]
                    mse = float(last_match.group("mse"))
                    mae = float(last_match.group("mae"))
                    rse = float(last_match.group("rse"))
                    rmse = float(last_match.group("rmse"))

                    mpc_results.append({
                        "model": "MPCformer",
                        "dataset": dataset,
                        "seq_len": seq_len,
                        "pred_len": pred_len,
                        "mse": mse,
                        "mae": mae,
                        "rse": rse,
                        "rmse": rmse
                    })
                    print(f"Found: MPCformer {dataset} seq_len={seq_len} pred_len={pred_len}: mse={mse:.6f}")
                else:
                    print(f"No metrics found in {log_filename}")
            except Exception as e:
                print(f"Error reading {log_filename}: {e}")

# Read existing comparison results
existing_df = pd.read_csv(EXISTING_CSV)

# Create new DataFrame with MPCformer results
mpc_df = pd.DataFrame(mpc_results)

# Combine all results
all_df = pd.concat([existing_df, mpc_df], ignore_index=True)

# Sort by model, dataset, seq_len, pred_len
all_df = all_df.sort_values(["dataset", "pred_len", "model", "seq_len"]).reset_index(drop=True)

# Save to CSV
all_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nCombined results saved to {OUTPUT_CSV}")
print(f"Total experiments: {len(all_df)} (原对比实验: {len(existing_df)}, MPCformer: {len(mpc_df)})")

# Save to Excel with multiple sheets
with pd.ExcelWriter(OUTPUT_EXCEL, engine='openpyxl') as writer:
    all_df.to_excel(writer, sheet_name='全部结果', index=False)

    for dataset in sorted(all_df['dataset'].unique()):
        for pred_len in sorted(all_df['pred_len'].unique()):
            sheet_name = f"{dataset}_pred{pred_len}"
            if len(sheet_name) > 31:
                sheet_name = sheet_name[:31]
            subset = all_df[(all_df['dataset'] == dataset) & (all_df['pred_len'] == pred_len)]
            subset.to_excel(writer, sheet_name=sheet_name, index=False)

    # Summary sheet: best result per model per task
    summary_data = []
    for dataset in sorted(all_df['dataset'].unique()):
        for pred_len in sorted(all_df['pred_len'].unique()):
            subset = all_df[(all_df['dataset'] == dataset) & (all_df['pred_len'] == pred_len)]
            for model in sorted(all_df['model'].unique()):
                model_subset = subset[subset['model'] == model]
                if len(model_subset) == 0:
                    continue
                best = model_subset.loc[model_subset['mse'].idxmin()]
                summary_data.append({
                    'dataset': dataset,
                    'pred_len': pred_len,
                    'model': model,
                    'best_seq_len': int(best['seq_len']),
                    'mse': best['mse'],
                    'mae': best['mae'],
                    'rmse': best['rmse'],
                    'rse': best['rse']
                })
    pd.DataFrame(summary_data).to_excel(writer, sheet_name='各模型最佳结果', index=False)

    # Winner sheet: best model per task
    winner_data = []
    for dataset in sorted(all_df['dataset'].unique()):
        for pred_len in sorted(all_df['pred_len'].unique()):
            subset = all_df[(all_df['dataset'] == dataset) & (all_df['pred_len'] == pred_len)]
            best = subset.loc[subset['mse'].idxmin()]
            winner_data.append({
                'dataset': dataset,
                'pred_len': pred_len,
                'best_model': best['model'],
                'best_seq_len': int(best['seq_len']),
                'mse': best['mse'],
                'mae': best['mae'],
                'rmse': best['rmse'],
                'rse': best['rse']
            })
    pd.DataFrame(winner_data).to_excel(writer, sheet_name='各任务最佳模型', index=False)

print(f"Excel saved to {OUTPUT_EXCEL}")

# Print summary
print("\n" + "=" * 100)
print("各任务最佳模型（按 MSE）")
print("=" * 100)
for dataset in sorted(all_df['dataset'].unique()):
    for pred_len in sorted(all_df['pred_len'].unique()):
        subset = all_df[(all_df['dataset'] == dataset) & (all_df['pred_len'] == pred_len)]
        best = subset.loc[subset['mse'].idxmin()]
        print(f"{dataset:10s} pred_len={pred_len}: 最佳模型={best['model']:15s} seq_len={int(best['seq_len']):4d}  MSE={best['mse']:.6f}  MAE={best['mae']:.6f}")

print("\n" + "=" * 100)
print("MPCformer 是否为最佳？")
print("=" * 100)
mpc_best_count = 0
total_tasks = 0
for dataset in sorted(all_df['dataset'].unique()):
    for pred_len in sorted(all_df['pred_len'].unique()):
        subset = all_df[(all_df['dataset'] == dataset) & (all_df['pred_len'] == pred_len)]
        best = subset.loc[subset['mse'].idxmin()]
        total_tasks += 1
        if best['model'] == 'MPCformer':
            mpc_best_count += 1
            print(f"{dataset:10s} pred_len={pred_len}: MPCformer 是最佳! ✅ (seq_len={int(best['seq_len'])}, MSE={best['mse']:.6f})")
        else:
            # Find MPCformer's best result for this task
            mpc_subset = subset[subset['model'] == 'MPCformer']
            if len(mpc_subset) > 0:
                mpc_best = mpc_subset.loc[mpc_subset['mse'].idxmin()]
                print(f"{dataset:10s} pred_len={pred_len}: MPCformer 不是最佳 ❌ (MPCformer最佳MSE={mpc_best['mse']:.6f}, 但{best['model']}的MSE={best['mse']:.6f}更好)")

print(f"\n总结: MPCformer 在 {mpc_best_count}/{total_tasks} 个任务中是最佳模型")
