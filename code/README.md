# MPCformer / DiDeNet 时间序列预测项目

基于 **时序分解 + 多尺度 Patch + Transformer** 的多变量长时时间序列预测模型。

> 模型正式名称为 **DiDeNet**（论文与代码一致）。`MPCformer` 是开发期的内部代号，指同一个方法而非另一个模型。主模型 ID 为 `--model DiDeNet`（`exp/exp_main.py` 的 `model_dict`），加载 `models/DiDeNet.py`，即论文全部结果所用的实现；`models/MPCformer.py` 现在是兼容别名模块，`--model MPCformer` 仍可运行，供历史脚本与 `MPCformer_*` 变体使用。变体名、服务器日志/结果目录名属于内部标签，未改名。

---

## 目录

- [一、环境配置](#一环境配置)
- [二、快速运行（3 条命令）](#二快速运行3-条命令)
- [三、训练 / 测试 / 预测](#三训练--测试--预测)
- [四、常用参数速查表](#四常用参数速查表)
- [五、使用现成脚本](#五使用现成脚本)
- [六、对比实验（xPatch / PatchMLP / iTransformer）](#六对比实验xpatch--patchmlp--itransformer)
- [七、项目结构](#七项目结构)
- [八、精读代码指南（推荐阅读顺序）](#八精读代码指南推荐阅读顺序)
- [九、精读技巧](#九精读技巧)
- [十、常见问题 FAQ](#十常见问题-faq)

---

## 一、环境配置

服务器上已配置好 Conda 环境 `mygpu`（Python 3.10 + PyTorch 2.5.1 + CUDA 12.1）。

```bash
# 激活环境（每次开新终端都要执行）
conda activate mygpu

# 验证
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

若在新机器上配置：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scipy matplotlib openpyxl
```

> ⚠️ **注意 NumPy 2.0 兼容**：`utils/tools.py` 中必须使用 `np.inf`（小写），旧代码的 `np.Inf` 在 NumPy 2.0+ 会报错。

---

## 二、快速运行（3 条命令）

```bash
# 1. 进入项目目录
cd /mnt/ha/bd2/4.MPCformer

# 2. 激活环境
conda activate mygpu

# 3. 快速跑通（3 个 epoch，只为验证环境）
python -u run_longExp.py \
    --model DiDeNet --data ETTh1 \
    --seq_len 96 --pred_len 96 --enc_in 7 \
    --train_epochs 3 --patience 2
```

看到类似下面的输出即成功：

```
Use GPU: cuda:0
Epoch: 1, Steps: xx | Train Loss: 0.60 ... Vali Loss: 0.73 ... Test Loss: 0.56 ...
mse:0.xxxx, mae:0.xxxx, rse:0.xxxx, rmse:0.xxxx
```

---

## 三、训练 / 测试 / 预测

### 1. 正式训练（ETTh1，输入 336 → 预测 96）

```bash
python -u run_longExp.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTh1.csv \
    --model_id ETTh1_336_96 \
    --model DiDeNet \
    --data ETTh1 \
    --features M \
    --seq_len 336 --label_len 48 --pred_len 96 \
    --enc_in 7 \
    --e_layers 2 --n_heads 8 --d_model 16 --d_ff 2048 \
    --train_epochs 100 --patience 10 \
    --batch_size 128 --learning_rate 0.0001 \
    --des Exp
```

### 2. Weather 数据集（注意 `--data custom` 和 `--enc_in 21`）

```bash
python -u run_longExp.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path weather.csv \
    --model_id weather_336_96 \
    --model DiDeNet \
    --data custom \
    --features M \
    --seq_len 336 --pred_len 96 \
    --enc_in 21 \
    --des Exp
```

### 3. 仅测试（加载已有 checkpoint，不训练）

把 `--is_training` 改为 `0`：

```bash
python -u run_longExp.py --is_training 0 \
    --model DiDeNet --data ETTh1 \
    --data_path ETTh1.csv \
    --seq_len 336 --pred_len 96 --enc_in 7
```

### 4. 换其他模型

将 `--model` 换成：`xPatch` / `PatchMLP` / `iTransformer` / `TimeMixer` / `CyclesMixer` / `TSMixer`。

---

## 四、常用参数速查表

| 参数 | 含义 | 常用值 / 说明 |
|------|------|--------------|
| `--is_training` | 训练或测试 | `1`=训练+测试，`0`=仅测试 |
| `--model` | 模型名 | `DiDeNet`(别名 `MPCformer`)、`xPatch`、`PatchMLP`、`iTransformer` |
| `--model_id` | 实验命名 | 仅用于 checkpoint/结果命名，如 `ETTh1_336_96` |
| `--data` | 数据集类型 | `ETTh1`、`ETTm1`、`custom`(weather/electricity) |
| `--data_path` | 数据文件名 | `ETTh1.csv`、`weather.csv` |
| `--root_path` | 数据目录 | `./dataset/` |
| `--features` | 预测任务 | `M`=多变量预测多变量（最常用） |
| `--seq_len` | **回望窗口长度** | 48 / 96 / 192 / 336 / 512 / 720 |
| `--label_len` | decoder 起始 token | 一般固定 48 |
| `--pred_len` | **预测长度** | 96 / 720 |
| `--enc_in` | **输入特征数（通道数）** | ETTh1=**7**，weather=**21**，electricity=**321** |
| `--d_model` | 模型隐层维度 | MPCformer=16，xPatch=128，PatchMLP=1024，iTransformer=512 |
| `--d_ff` | FFN 维度 | MPCformer=2048 |
| `--n_heads` | 注意力头数 | 8 |
| `--e_layers` | encoder 层数 | 2 或 3 |
| `--train_epochs` | 最大训练轮数 | 100（正式）/ 3（调试） |
| `--patience` | 早停耐心值 | 10（正式）/ 2~3（调试） |
| `--batch_size` | 批大小 | 64 / 128 |
| `--learning_rate` | 学习率 | 0.0001 |
| `--itr` | 重复实验次数 | 1 |
| `--des` | 实验描述 | 用于命名，如 `Exp` |
| `--gpu` | GPU 编号 | 0 / 1 |
| `--random_seed` | 随机种子 | 2021 |

---

## 五、使用现成脚本

项目内置了写好的 shell 脚本（参数都已配置好，**推荐直接用**）：

```bash
# 消融实验：不同 lookback 窗口（48~720）
bash scripts/ablation/etth1.sh

# 标准长时预测
bash scripts/long_term_forecast/ETT_script/MPCformer/ETTh1.sh
```

脚本里可直接改的变量（在文件开头）：

```bash
seq_len=48            # 回望窗口
pred_len=96           # 预测长度
model_name=MPCformer  # 模型名
export CUDA_VISIBLE_DEVICES=1   # 使用哪块 GPU
```

---

## 六、对比实验（xPatch / PatchMLP / iTransformer）

对比实验全部放在独立目录 `comparison_experiments/`，**不污染原始代码**。

### 目录结构

```
comparison_experiments/
├── scripts/
│   ├── run_comparison.sh       # 批量运行 72 组对比实验
│   ├── collect_results.py      # 从日志提取指标 → CSV
│   ├── merge_mpc_results.py    # 合并 DiDeNet 结果（共 96 组）
│   └── generate_plots.py       # 生成折线图
├── logs/                       # 每组实验一个 .log
├── results/
│   ├── comparison_results.csv      # 72 组（3 个 baseline）
│   ├── comparison_results_all.csv  # 96 组（含 DiDeNet）⭐画图用
│   └── comparison_results_all.xlsx
└── plots/                      # 折线图（每个数据集一张）
    ├── ETTh1_pred96_mse.png
    ├── ETTh1_pred720_mse.png
    ├── weather_pred96_mse.png
    └── weather_pred720_mse.png
```

### 实验矩阵（96 组 = 4 模型 × 2 数据集 × 6 窗口 × 2 预测长度）

- 模型：DiDeNet / xPatch / PatchMLP / iTransformer
- 数据集：ETTh1（enc_in=7）、weather（enc_in=21）
- seq_len：48, 96, 192, 336, 512, 720
- pred_len：96, 720

### 重新生成结果表和图

```bash
# 提取 baseline 结果
python comparison_experiments/scripts/collect_results.py

# 合并 DiDeNet 结果 → 96 组 CSV + Excel
python comparison_experiments/scripts/merge_mpc_results.py

# 生成折线图（一个模型一种颜色，DiDeNet=蓝色）
python comparison_experiments/scripts/generate_plots.py
```

---

## 七、项目结构

```
4.MPCformer/
├── run_longExp.py          # ⭐ 主入口：argparse 参数 + 训练/测试流程
├── getcycles.py            # 周期分析工具（FFT 找主导周期）
├── count_params.py         # 统计模型参数量
│
├── exp/                    # 实验调度层
│   ├── exp_basic.py        # 基类：设备选择、模型构建接口
│   └── exp_main.py         # ⭐ 核心：_build_model / train / vali / test
│
├── models/                 # 模型层（每个文件一个模型，类名统一为 Model）
│   ├── DiDeNet.py          # ⭐⭐ 你的模型 DiDeNet（正式实现，重点精读）
│   ├── MPCformer.py        # 兼容别名模块（re-export DiDeNet.Model）
│   ├── xPatch.py
│   ├── PatchMLP.py
│   ├── iTransformer.py
│   ├── TimeMixer.py
│   ├── CyclesMixer.py
│   └── TSMixer.py
│
├── layers/                 # 模型组件层
│   ├── MPCformer_backbone.py   # ⭐ PatchTST 骨干（多尺度 patch + attention）
│   ├── MPCformer_layers.py     # ⭐ 时序分解 series_decomp / series_decomp_multi
│   ├── RevIN.py                # 可逆实例归一化
│   ├── Embed.py                # 时间/位置嵌入
│   ├── SelfAttention_Family.py
│   ├── Transformer_EncDec.py
│   ├── Autoformer_EncDec.py
│   ├── AutoCorrelation.py
│   └── TSMixer.py
│
├── data_provider/          # 数据层
│   ├── data_factory.py     # ⭐ 根据 --data 选择 Dataset 类
│   └── data_loader.py      # ⭐ 切窗口、标准化、__getitem__
│
├── utils/
│   ├── tools.py            # EarlyStopping、学习率调度
│   ├── metrics.py          # ⭐ MSE/MAE/RSE/RMSE（对应结果表指标）
│   ├── timefeatures.py     # 时间特征提取
│   └── masking.py
│
├── dataset/                # 数据集 CSV（502MB）
├── scripts/                # 官方运行脚本
├── logs_ablation/          # DiDeNet 消融实验日志（按 lookback 分目录）
├── checkpoints/            # 模型权重（约 9.8GB）
└── results/                # 预测输出 numpy 文件（约 418GB，勿轻易删除）
```

---

## 八、精读代码指南（推荐阅读顺序）

核心代码仅 **800 余行**，建议按「数据流方向」自顶向下精读，共 5 个阶段。

### 阶段 1：入口层 —— 程序怎么跑起来

- 📄 [run_longExp.py](run_longExp.py)（234 行）

**重点看：**
1. 所有 `argparse` 参数（第 12–155 行），对照第四章参数表理解
2. 随机种子设置（第 160–163 行）
3. `setting` 字符串拼接（第 182 行）—— 决定 checkpoint/日志的命名
4. 主流程：`exp = Exp(args)` → `exp.train()` → `exp.test()`（第 200–205 行）

**要回答的问题：** 命令行的 `--model DiDeNet` 字符串，是怎么最终变成模型类的？

---

### 阶段 2：数据层 —— 数据怎么流进来

| 顺序 | 文件 | 重点 |
|------|------|------|
| ② | [data_provider/data_factory.py](data_provider/data_factory.py) | `data_dict` 如何根据 `--data` 选择 Dataset |
| ③ | [data_provider/data_loader.py](data_provider/data_loader.py) | `Dataset_ETT_hour` / `Dataset_Custom` |

**重点看：**
- `__read_data__`：读 CSV、标准化（StandardScaler）、划分 train/val/test（6:2:2 或 7:1:2）
- `__getitem__`：如何用滑动窗口切出 `seq_x`（长度 seq_len）和 `seq_y`（长度 label_len+pred_len）
- 一个 batch 的形状：`batch_x = [B, seq_len, C]`，`batch_y = [B, label_len+pred_len, C]`

---

### 阶段 3：模型层 —— DiDeNet 核心 ⭐ 最重要

| 顺序 | 文件 | 重点 |
|------|------|------|
| ④ | [exp/exp_basic.py](exp/exp_basic.py) | 抽象基类，理解 `self.model = self._build_model().to(device)` |
| ⑤ | [exp/exp_main.py](exp/exp_main.py) 第 29–38 行 | `model_dict` 字符串 → 模型类的映射 |
| ⑥ | [models/DiDeNet.py](models/DiDeNet.py)（229 行） | **你的模型，逐行精读** |
| ⑦ | [layers/MPCformer_layers.py](layers/MPCformer_layers.py) | `series_decomp`、`series_decomp_multi` 时序分解 |
| ⑧ | [layers/MPCformer_backbone.py](layers/MPCformer_backbone.py) | PatchTST 骨干：patch 切分 + Transformer encoder + 预测头 |
| ⑨ | [layers/RevIN.py](layers/RevIN.py) | 可逆归一化（norm/denorm） |

#### DiDeNet.py 的核心逻辑（forward，第 133–232 行）

```
输入 x: [B, seq_len, C]
   │
   ├── 1. 时序分解 decomp_module(x)
   │        → seasonal_init（季节/周期项）
   │        → trend_init（趋势项）
   │
   ├── 2. 季节分支：model_res = PatchTST_backbone(seasonal)
   │        多尺度 patch 切分 → Transformer → 预测 [B, pred_len, C]
   │
   ├── 3. 趋势分支：RevIN 归一化 → trend_emb 变量嵌入
   │        → MLP(trend): seq_len → d_model → pred_len → RevIN 反归一化
   │
   └── 4. 融合输出：x = res(季节) + trend(趋势)
            → [B, pred_len, C]
```

**关键设计点（对应论文创新）：**
- `decomposition=1` + `Md=1` → 使用**多核时序分解** `series_decomp_multi(decomp_kernel=[17,49])`
- 三条 patch 长度 `patch_len1/2/3` + 步长 `stride1/2/3` → **多尺度 patch**
- `trend_emb`（第 26 行，`nn.Parameter` 形状 `[C, 32]`）→ **变量 ID 嵌入**
- 季节项用 Transformer，趋势项用简单 MLP（趋势平滑，无需复杂模型）

---

### 阶段 4：训练评估层 —— 模型怎么学、怎么评

| 顺序 | 文件 | 重点 |
|------|------|------|
| ⑩ | [exp/exp_main.py](exp/exp_main.py)（371 行） | 完整训练闭环 |
| ⑪ | [utils/tools.py](utils/tools.py) | `EarlyStopping` 类 |
| ⑫ | [utils/metrics.py](utils/metrics.py) | 4 个指标的公式 |

**exp_main.py 重点方法：**
- `_build_model()`（第 29 行）：模型字典注册
- `_select_optimizer()`：Adam 优化器
- `train()`：训练循环 + 每个 epoch 调 `vali()` + early stopping + 保存最佳 checkpoint
- `vali()`：验证模式（`model.eval()` + `torch.no_grad()`）
- `test()`：加载最佳权重，输出最终 mse/mae/rse/rmse
- 注意第 75、83 行：`MPCformer` 走特殊分支 `outputs = self.model(batch_x)`（**只传 x，不传时间标记**，因为它内部不依赖外部时间编码）

**metrics.py 对应结果表：**

| 指标 | 含义 | 结果表列名 |
|------|------|-----------|
| MSE | 均方误差 | `mse` |
| MAE | 平均绝对误差 | `mae` |
| RSE | 相对平方误差 | `rse` |
| RMSE | 均方根误差 | `rmse` |

---

### 阶段 5：横向对比 —— 理解创新点

读完自己的模型后，对比 3 个 baseline，体会 DiDeNet 的改进：

- [models/xPatch.py](models/xPatch.py)：单尺度 patch + EMA
- [models/PatchMLP.py](models/PatchMLP.py)：纯 MLP patch 方法（无 attention）
- [models/iTransformer.py](models/iTransformer.py)：在**变量维度**做 attention（转置思路）

对比时思考：为什么 DiDeNet 的「分解 + 趋势/季节分治 + 多尺度 patch」在长窗口和长预测（720）上优势明显？

---

## 九、精读技巧

1. **标注张量 shape**：在 forward 每一行后写出形状变化
   ```python
   res_init, trend_init = self.decomp_module(x)  # 都是 [B, seq_len, C]
   res_init = res_init.permute(0, 2, 1)          # [B, C, seq_len]
   res = self.model_res(res_init)                # [B, C, pred_len]
   ```

2. **加 print 验证理解**：
   ```python
   print('after decomp:', res_init.shape, trend_init.shape)
   ```

3. **最小配置单步调试**：`--seq_len 48 --train_epochs 1`，在 VSCode 里打断点跟踪一个 batch。

4. **画两张图**（强烈推荐）：
   - 数据流图：`CSV → Dataset → DataLoader → model.forward → loss → backward`
   - 模型结构图：照 `__init__` 画模块连接和维度

5. **论文—代码对应**：把论文每个创新点定位到具体代码行（答辩时最有用）。

6. **善用全局搜索**：在 IDE 中 `Ctrl+Shift+F` 搜关键词（如 `series_decomp_multi`、`trend_emb`）看它在哪定义、在哪被调用。

---

## 十、常见问题 FAQ

**Q1：报错 `AttributeError: module 'numpy' has no attribute 'Inf'`**
A：NumPy 2.0 移除了 `np.Inf`，把 [utils/tools.py](utils/tools.py) 里的 `np.Inf` 改成 `np.inf`。

**Q2：weather 用 `--data weather` 报错？**
A：weather/electricity 等自定义数据集要用 `--data custom`，但文件名仍传 `--data_path weather.csv`。

**Q3：报错通道数不匹配？**
A：`--enc_in` 必须等于数据集特征数：ETTh1=7，ETTm1=7，weather=21，electricity=321。

**Q4：怎么看实验日志的最终结果？**
A：日志最后一行 `mse:..., mae:..., rse:..., rmse:...` 即测试集结果。

**Q5：checkpoint 保存在哪？**
A：`./checkpoints/` 下以 `setting` 字符串命名的目录，早停时保存验证 loss 最低的权重。

**Q6：想快速验证改动有没有跑通？**
A：`--train_epochs 3 --patience 2 --seq_len 48`，1~2 分钟即可看到完整训练-测试流程。

**Q7：如何指定 GPU？**
A：命令前加 `CUDA_VISIBLE_DEVICES=1`，或脚本开头 `export CUDA_VISIBLE_DEVICES=1`。

---

> 📅 最后更新：2026-09-25
