import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

csv_path = "/mnt/ha/bd2/4.MPCformer/comparison_experiments/results/comparison_results_all.csv"
output_dir = "/mnt/ha/bd2/4.MPCformer/comparison_experiments/plots"

os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(csv_path)

models = sorted(df['model'].unique())
datasets = sorted(df['dataset'].unique())
pred_lens = sorted(df['pred_len'].unique())

colors = {
    'MPCformer': '#1f77b4',
    'xPatch': '#ff7f0e',
    'PatchMLP': '#2ca02c',
    'iTransformer': '#d62728'
}

markers = {
    'MPCformer': 'o',
    'xPatch': 's',
    'PatchMLP': '^',
    'iTransformer': 'D'
}

model_display_names = {
    'MPCformer': 'DiDeNet',
    'xPatch': 'xPatch',
    'PatchMLP': 'PatchMLP',
    'iTransformer': 'iTransformer'
}

for dataset in datasets:
    for pred_len in pred_lens:
        subset = df[(df['dataset'] == dataset) & (df['pred_len'] == pred_len)]
        
        plt.figure(figsize=(10, 6))
        
        for model in models:
            model_data = subset[subset['model'] == model].sort_values('seq_len')
            if len(model_data) == 0:
                continue
            
            seq_lens = model_data['seq_len'].values
            mse_values = model_data['mse'].values
            display_name = model_display_names.get(model, model)
            
            plt.plot(seq_lens, mse_values, 
                     marker=markers[model],
                     color=colors[model],
                     linewidth=2,
                     markersize=8,
                     label=display_name)
        
        plt.title(f'{dataset} - pred_len={pred_len}', fontsize=14, fontweight='bold')
        plt.xlabel('Lookback Window (seq_len)', fontsize=12)
        plt.ylabel('MSE', fontsize=12)
        plt.xticks([48, 96, 192, 336, 512, 720], fontsize=10)
        plt.legend(fontsize=11, loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'{dataset}_pred{pred_len}_mse.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f'已生成: {output_path}')

print(f'\n所有图表已保存到: {output_dir}')
