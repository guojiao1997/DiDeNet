import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 核心优化：加长时间序列 =====================
np.random.seed(42)
sequence_length = 1200  # 从400加长到1200，序列更长、周期更完整
t = np.arange(sequence_length)

# 生成更长的周期性时间序列（保持原有频率和噪声比例）
y = (np.sin(t * 0.08) * 1.2) + (np.sin(t * 0.3) * 0.6) + (np.sin(t * 0.8) * 0.3) + (0.1 * np.random.randn(sequence_length))

# 顶会风格绘图
plt.figure(figsize=(14, 4))  # 加宽画布，适配更长的序列

# 绘制曲线
plt.plot(t, y,
         color='#1f77b4',
         linewidth=1.5,
         alpha=0.9,
         label='Time Series')

# 标准标注
plt.xlabel('Time Step', fontsize=12, fontweight='light')
plt.ylabel('Normalized Value', fontsize=12, fontweight='light')
plt.title('Periodic Time Series (High-Frequency Fluctuation)', fontsize=13)
plt.legend(loc='upper right', frameon=False, fontsize=11)
plt.xlim(0, sequence_length)  # 自动适配新的序列长度
plt.tight_layout()

# 保存高清图像
plt.savefig('long_periodic_time_series.png', dpi=300, bbox_inches='tight')
plt.show()