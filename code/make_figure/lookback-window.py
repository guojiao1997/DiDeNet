import matplotlib.pyplot as plt
import numpy as np
import os

# 自动创建 figures 文件夹
if not os.path.exists("figures"):
    os.makedirs("figures")

# ---------------------- 配置数据 ----------------------
lookback_windows = [48, 96, 192, 336, 512, 720]
x_indices = np.arange(len(lookback_windows))

# 你的全部实验数据
all_results = {
    "ETTh1-96":    [0.403, 0.383, 0.376, 0.364, 0.355, 0.358],
    "ETTh1-720":   [0.528, 0.477, 0.446, 0.447, 0.449, 0.458],
    "Ettm1-96":    [0.426, 0.311, 0.298, 0.286, 0.288, 0.289],
    "Ettm1-720":   [0.554, 0.456, 0.427, 0.417, 0.415, 0.413],
    "Weather-96":  [0.198, 0.169, 0.153, 0.144, 0.144, 0.143],
    "Weather-720": [0.371, 0.340, 0.326, 0.320, 0.309, 0.307],
    "Electricity-96": [0.237, 0.186, 0.141, 0.133, 0.132, 0.129],
    "Electricity-720": [0.294, 0.251, 0.214, 0.205, 0.202, 0.195]
}

# ---------------------- 核心规则：96=红，720=蓝 ----------------------
def get_color_by_name(name):
    if "96" in name:
        return "#ff0000"    # 96 步 → 红色
    elif "720" in name:
        return "#1f77b4"    # 720 步 → 蓝色
    else:
        return "#1f77b4"

# 标记统一
marker = "X"

# ---------------------- 批量绘图 ----------------------
for name, mse_values in all_results.items():
    plt.figure(figsize=(8, 6), dpi=150)
    
    # 自动选择颜色
    current_color = get_color_by_name(name)

    # 绘图
    plt.plot(
        x_indices, mse_values,
        color=current_color,
        marker=marker,
        markersize=7,
        linewidth=2,
        label="DiDeNet"
    )

    # 横轴等间距
    plt.xticks(x_indices, lookback_windows, fontsize=10)

    # 标签
    plt.title(name, fontsize=14, pad=15)
    plt.xlabel("Lookback Window", fontsize=12)
    plt.ylabel("MSE", fontsize=12)

    # ---------------------- 自动智能纵轴（完美适配） ----------------------
    data_min = min(mse_values)
    data_max = max(mse_values)
    y_margin = (data_max - data_min) * 0.12  # 留12%边距，更美观
    y_min = data_min - y_margin
    y_max = data_max + y_margin
    plt.ylim(y_min, y_max)

    # 自动刻度：小范围精细，大范围宽松
    y_range = y_max - y_min
    if y_range < 0.15:
        step = 0.025
    elif y_range < 0.3:
        step = 0.05
    else:
        step = 0.1
    plt.yticks(np.arange(round(y_min, 2), round(y_max, 2) + step, step), fontsize=10)

    # 无网格，更干净
    plt.grid(axis='x', linestyle='-', linewidth=1.5)
    # plt.grid(axis='y', linestyle='-', linewidth=0.5, alpha=0.7)

    # 保存到 figures 文件夹
    plt.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    plt.close()

print("✅ 所有图片已生成完成！")
print("📁 保存路径：figures/ 文件夹")
print("🔴 所有 96 步图 = 红色")
print("🔵 所有 720 步图 = 蓝色")