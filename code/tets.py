"""缝合代码 —— SeriesDecompTrend + PatchEmbeddingOut（含形状适配层）

由 Research Hub 缝合器自动生成，自动插入了形状适配层。
"""

import math
from math import sqrt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional
from torch import Tensor



class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean



class SeriesDecompTrend(nn.Module):
    """序列分解包装：取 trend（平滑）分量。"""
    def __init__(self, kernel_size=25):
        super().__init__()
        self.decomp = series_decomp(kernel_size)
    def forward(self, x):
        return self.decomp(x)[1]

class ShapeAdapter(nn.Module):
    """形状适配层：把输入适配到目标形状（特征维度 Linear 投影，序列长度 interpolate，或转置）。"""
    def __init__(self, in_features, out_features, out_len=None, transpose=False):
        super().__init__()
        self.out_len = out_len
        self.transpose = transpose
        self.proj = None
        if not transpose:
            self.proj = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x):
        if self.transpose:
            return x.transpose(1, 2)
        x = self.proj(x)
        if self.out_len is not None and x.shape[1] != self.out_len:
            x = x.transpose(1, 2)
            x = torch.nn.functional.interpolate(x, size=self.out_len, mode="linear", align_corners=False)
            x = x.transpose(1, 2)
        return x




class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars


class PatchEmbeddingOut(nn.Module):
    """PatchEmbedding 包装：去掉返回的 n_vars，只保留嵌入输出。"""
    def __init__(self, d_model, patch_len, stride, padding, dropout=0.1):
        super().__init__()
        self.pe = PatchEmbedding(d_model, patch_len, stride, padding, dropout)
    def forward(self, x):
        out, _ = self.pe(x)
        return out

class StitchedBlock(nn.Module):
    """缝合模块（含形状适配层）：A → ShapeAdapter → B。"""

    def __init__(self, kernel_size=25, d_model=64, patch_len=16, stride=8, padding=1, dropout=0.1):
        super().__init__()
        self.branch_a = SeriesDecompTrend(kernel_size=kernel_size)
        self.adapter = ShapeAdapter(7, 96, 7, True)
        self.branch_b = PatchEmbeddingOut(d_model=d_model, patch_len=patch_len, stride=stride, padding=padding, dropout=dropout)

    def forward(self, x):
        return self.branch_b(self.adapter(self.branch_a(x)))


if __name__ == "__main__":
    x = torch.randn(4, 96, 7)
    block = StitchedBlock().eval()
    with torch.no_grad():
        out = block(x)
    print("输入:", tuple(x.shape), "-> 输出:", tuple(out.shape))
    print("缝合模块（含适配层）前向跑通")
