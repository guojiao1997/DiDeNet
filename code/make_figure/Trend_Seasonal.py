import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter  # 平滑趋势，更贴合顶会展示效果
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 全平台通用字体
plt.rcParams['axes.unicode_minus'] = False

# 1. 生成强周期性的原始时间序列数据（和之前一致）
np.random.seed(42)
t = np.arange(400)
y = (np.sin(t * 0.08) * 1.2) + (np.sin(t * 0.3) * 0.6) + (np.sin(t * 0.8) * 0.3) + (0.1 * np.random.randn(400))     

# 2. 移动平均分解：分离趋势（trend）和季节性（seasonal）
# 方法：移动平均求趋势，原始值 - 趋势 = 季节性
window_size = 21  # 移动平均窗口（奇数，保证对称）
# 计算移动平均趋势（用卷积实现，更高效）
kernel = np.ones(window_size) / window_size
trend = np.convolve(y, kernel, mode='same')  # 移动平均趋势
seasonal = y - trend  # 季节性分量（原始值 - 趋势）

# 3. 顶会风格绘图（趋势+季节性，双子图布局）
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
fig.subplots_adjust(hspace=0.1)  # 减小子图间距

# 绘制趋势分量（Trend）
ax1.plot(t, trend,
         color='#ff7f0e',  # 你指定的顶会橙色
         linewidth=2.0,
         label='Trend (Moving Average)')
ax1.set_ylabel('Trend Value', fontsize=12)
ax1.legend(loc='upper right', frameon=False, fontsize=11)
# ax1.grid(alpha=0.2, linestyle='-')
ax1.set_title('Time Series Decomposition: Trend & Seasonal Components', fontsize=13)

# 绘制季节性分量（Seasonal）
ax2.plot(t, seasonal,
         color='#ff7f0e',  # 统一使用指定橙色
         linewidth=1.5,
         alpha=0.8,
         label='Seasonal Component')
ax2.set_xlabel('Time Step', fontsize=12)
ax2.set_ylabel('Seasonal Value', fontsize=12)
ax2.legend(loc='upper right', frameon=False, fontsize=11)
# ax2.grid(alpha=0.2, linestyle='-')
ax2.set_xlim(0, 400)

# 保存高清图（顶会标准300DPI）
plt.tight_layout()
plt.savefig('ts_decomposition_trend_seasonal.png', dpi=300, bbox_inches='tight')
plt.show()