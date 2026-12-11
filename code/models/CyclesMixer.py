import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from layers.Embed import CycleEmbedLayer # cycles嵌入
from layers.xpatchlayers.decomp import DECOMP

# 移动平均
class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, :, 0:1].repeat(1, 1, (self.kernel_size - 1) // 2)
        end = x[:, :, -1:].repeat(1, 1, (self.kernel_size - 1) // 2)
        x = torch.cat([front, x, end], dim=-1)
        x = self.avg(x)
        return x

# 时序分解
class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

# backbone
class Encoder(nn.Module):
    def __init__(self, d_model, enc_in):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.enc_in = enc_in  # 通道数

        # 注意：这里的d_model实际上是展平后的维度 (num_cycles * original_d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.ff2 = nn.Sequential(
            nn.Linear(enc_in, enc_in),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.ff3 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        if self.enc_in > 10 :
            y_0 = self.ff1(x)
            y_0 = y_0 + x
            y_0 = self.norm1(y_0)
            y_1 = y_0.permute(0, 2, 1)
            y_1 = self.ff2(y_1)
            y_1 = y_1.permute(0, 2, 1)
            y_2 = y_1 + x
            y_2 = self.norm1(y_2)
        else:
            y_0 = self.ff1(x)
            y_0 = y_0 + x
            y_0 = self.norm1(y_0)
            y_1 = self.ff3(y_0)
            y_2 = y_1 + x
            y_2 = self.norm1(y_2)
        return y_2
    
# 单个周期对应的独立Backbone封装
class SingleCycleBackbone(nn.Module):
    """
    单个主导周期对应的完整Backbone（嵌入+分解+分层MLP+投影）
    每个周期对应一个独立的该模块实例
    """
    def __init__(self, configs, cycle_len):
        super(SingleCycleBackbone, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # self.d_model = configs.d_model
        self.enc_in = configs.enc_in
        self.e_layers = configs.e_layers
        self.dropout = configs.dropout
        self.d_embed = configs.d_embed

        # 1. 该周期专属的周期嵌入层
        self.emb = CycleEmbedLayer(d_embed=self.d_embed, cycle_len=cycle_len, dropout=self.dropout)

        # 2. 计算该周期对应的展平特征维度 flat_d_model
        num_cycles = (self.seq_len + cycle_len - 1) // cycle_len  # 向上取整
        self.flat_d_model = num_cycles * self.d_embed

        # 3. 该周期专属的序列分解层
        self.decompsition = series_decomp(13)

        # 4. 该周期专属的季节项和趋势项分层MLP
        self.seasonal_layers = nn.ModuleList([
            Encoder(self.flat_d_model, self.enc_in)
            for _ in range(self.e_layers)
        ])
        self.trend_layers = nn.ModuleList([
            Encoder(self.flat_d_model, self.enc_in)
            for _ in range(self.e_layers)
        ])

        # 5. 该周期专属的投影层（映射到预测长度）
        self.projector = nn.Linear(self.flat_d_model, self.pred_len, bias=True)

    def forward(self, x_enc):
        """
        输入：x_enc - (B, seq_len, enc_in) 原始时序输入
        输出：dec_out - (B, pred_len, enc_in) 该周期的预测结果
        """
        # 维度转置：适配CycleEmbedLayer输入 (B, seq_len, enc_in) → (B, enc_in, seq_len)
        x = x_enc.permute(0, 2, 1)
        # 该周期专属嵌入
        x, n_vars, num_cycles = self.emb(x)

        # 序列分解
        seasonal_init, trend_init = self.decompsition(x)

        # 季节项独立建模
        for mod in self.seasonal_layers:
            seasonal_init = mod(seasonal_init)
        # 趋势项独立建模
        for mod in self.trend_layers:
            trend_init = mod(trend_init)

        # 特征融合+投影
        x = seasonal_init + trend_init
        dec_out = self.projector(x)
        # 维度转置还原：(B, enc_in, pred_len) → (B, pred_len, enc_in)
        dec_out = dec_out.permute(0, 2, 1)

        return dec_out

# 主模型：自适应多周期处理
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.enc_in = configs.enc_in
        # 核心：接收多周期列表 cycle_lens（如[24,12,8]）
        self.cycle_lens = configs.cycle_lens
        self.num_cycles = len(self.cycle_lens)  # 周期数量，自适应

        # 1. 实例化每个周期对应的独立Backbone（自适应周期数量）
        self.cycle_backbone_layers = nn.ModuleList([
            SingleCycleBackbone(configs, cycle_len=cl)
            for cl in self.cycle_lens
        ])

        # 2. 聚合层：Concat + Linear
        # Concat后维度：(B, pred_len * num_cycles, enc_in)
        # Linear映射回原始输出维度：(B, enc_in, pred_len)
        self.aggregation_linear = nn.Linear(self.pred_len * self.num_cycles, self.pred_len)

    def forecast(self, x_enc):
        # 可选归一化（与原逻辑一致）
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        # 1. 遍历所有周期，获取每个周期的独立预测结果
        cycle_pred_outputs = []
        for backbone in self.cycle_backbone_layers:
            cycle_pred = backbone(x_enc)  # 每个周期独立预测 (B, pred_len, enc_in)
            cycle_pred_outputs.append(cycle_pred)

        # 核心：添加条件判断，区分单周期/多周期场景
        if len(cycle_pred_outputs) == 1:
        # 单周期：直接提取唯一预测结果，跳过concat+linear，无冗余无额外误差
            final_pred = cycle_pred_outputs[0]  # 直接取列表中唯一的元素
        else:
        # 2. Concat聚合：在特征/变量维度（dim=-1）拼接
        # 拼接后维度：(B, pred_len * num_cycles, enc_in)
            concat_pred = torch.cat(cycle_pred_outputs, dim=1)
            concat_pred = concat_pred.permute(0, 2, 1) # (B, enc_in, pred_len * num_cycles)

        # 3. Linear聚合：映射回原始输出维度
        # 输出维度：(B, enc_in, pred_len)
            final_pred = self.aggregation_linear(concat_pred)
            final_pred = final_pred.permute(0, 2, 1) # (B, pred_len, enc_in)

        # 可选反归一化（与原逻辑一致）
        if self.use_norm:
            final_pred = final_pred * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            final_pred = final_pred + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return final_pred

    def forward(self, x_enc):
        dec_out = self.forecast(x_enc)
        return dec_out[:, -self.pred_len:, :]  # [B, pred_len, enc_in]