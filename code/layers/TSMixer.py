import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, num_features, activation, dropout, hidden_layer):
        super(ResBlock, self).__init__()
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

        self.feature_linear1 = nn.Linear(num_features, hidden_layer)
        self.feature_linear2 = nn.Linear(hidden_layer, num_features)

        self.norm2 = nn.BatchNorm2d(num_features)

    def forward(self, x):

        # Feature Linear
        # x = x.permute(0, 2, 1)
        x1 = x.unsqueeze(-1)#（32，7，336）——（32，7，336，1）
        # x_norm = self.norm2(x1)
        # x_norm = x_norm.squeeze(-1)
        x_norm = x1.squeeze(-1)# (32,7,336)又压回来了
        x_norm = x_norm.permute(0, 2, 1)
        x_f = self.activation(self.feature_linear1(x_norm))# 7——hidden_layer RELU
        x_f = self.dropout(x_f)
        x_f = self.feature_linear2(x_f).permute(0, 2, 1)# HIDDEN_LAYER ——7 (32,7,336)
        x_f = self.dropout(x_f)
        return x_f + x


class TSMixer(nn.Module):
    def __init__(self, num_features, activation, n_block, dropout1, hidden_layer):
        super(TSMixer, self).__init__()
        self.blocks = nn.ModuleList(
            [ResBlock(num_features, activation, dropout1, hidden_layer) for _ in range(n_block)])

    def forward(self, x):
        for block in self.blocks:  
            x = block(x)
        return x
#TSMixer（layers/TSMixer.py）这里只用 1 个 ResBlock：permute 把 7 个变量换到最后一维，
#用 Linear(7→hidden→7)+ReLU 在每个时间点对 7 个变量做跨通道加权混合，再残差加回输入；它补上了通道独立 Transformer 缺失的"变量间通信"，形状始终 (32,7,336)。