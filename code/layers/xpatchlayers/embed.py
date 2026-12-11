import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = self.value_embedding(
                x) + self.temporal_embedding(x_mark) + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)


class DataEmbedding_wo_pos(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)

# PatchTST
class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars

# OnePeriodFormer
class CycleEmbedding(nn.Module):
    def __init__(self, d_model, cycle_len, dropout):
        """
        周期Reshape+Embedding模块（兼容PatchTST核心模块）
        Args:
            d_model: 嵌入维度（需与PatchTST核心模块的d_model一致）
            cycle_len: 已知的主导周期长度（如ETTh1的24）
            dropout:  dropout概率（与原PatchEmbedding一致）
        """
        super(CycleEmbedding, self).__init__()
        self.cycle_len = cycle_len  # 核心参数：周期长度
        self.d_model = d_model

        # 1. Padding：处理序列长度不是周期整数倍的情况（复用原PatchTST的ReplicationPad1d）
        self.padding_cycle_layer = nn.ReplicationPad1d((0, 0))  # 初始padding为0，forward中动态计算

        # 2. 数值嵌入：将每个周期的特征向量映射到d_model维度（与原value_embedding逻辑一致）
        self.value_embedding = nn.Linear(cycle_len, d_model, bias=False)

        # 3. 位置嵌入：给周期数维度加位置编码（对应原PatchTST的patch位置编码）
        self.position_embedding = PositionalEmbedding(d_model)

        # 4. Dropout：与原结构一致
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        输入输出格式完全匹配原PatchEmbedding，可直接对接PatchTST核心模块
        Args:
            x: 输入时序数据，shape=(batch_size, n_vars, seq_len) 
               （batch_size：批次大小，n_vars：变量数，seq_len：序列长度）
        Returns:
            x: 周期嵌入后的数据，shape=(batch_size * n_vars, num_cycles, d_model)
               （num_cycles：周期数 = 向上取整(seq_len / cycle_len)）
            n_vars: 变量数（与原输出一致，用于后续维度恢复）
        """
        batch_size, n_vars, seq_len = x.shape

        # -------------------------- 步骤1：动态Padding到周期长度的整数倍 --------------------------
        # 计算需要补充的长度（确保seq_len >= cycle_len，且是cycle_len的整数倍）
        pad_len = (self.cycle_len - seq_len % self.cycle_len) % self.cycle_len
        if pad_len > 0:
            self.padding_cycle_layer = nn.ReplicationPad1d((0, pad_len))  # 右侧padding（与原PatchTST一致）
            x = self.padding_cycle_layer(x)
            seq_len += pad_len  # 更新序列长度

        # -------------------------- 步骤2：按周期Reshape为2D表征 --------------------------
        # 核心操作：reshape为(batch_size, n_vars, num_cycles, cycle_len)
        num_cycles = seq_len // self.cycle_len  # 周期数（2D表征的行数）
        # 方法1：用torch.reshape（无需einops）
        x = torch.reshape(x, (batch_size, n_vars, num_cycles, self.cycle_len))
        # 方法2：用einops（更直观，需安装einops：pip install einops）
        # x = rearrange(x, 'b v (c l) -> b v c l', c=num_cycles, l=self.cycle_len)

        # -------------------------- 步骤3：展平维度（与原PatchEmbedding输出格式对齐） --------------------------
        # 展平为(batch_size * n_vars, num_cycles, cycle_len)，匹配原PatchEmbedding的(b*v, num_patches, patch_len)
        x = torch.reshape(x, (batch_size * n_vars, num_cycles, self.cycle_len))

        # -------------------------- 步骤4：嵌入+位置编码（与原PatchTST逻辑一致） --------------------------
        x = self.value_embedding(x)  # 数值嵌入：(b*v, c, l) → (b*v, c, d_model)
        x = x + self.position_embedding(x)  # 位置编码：给周期数维度加位置信息

        # -------------------------- 步骤5：Dropout --------------------------
        # return self.dropout(x), n_vars # 单主导周期
        return self.dropout(x), n_vars, num_cycles # 对于多周期，这里多返回了一个num_cycles参数

# MultiPeriodFormer
class MultiCycleEmbedding(nn.Module):
    def __init__(self, d_model, cycle_lens, dropout):
        """多周期并行嵌入层（为每个周期单独生成embedding）"""
        super().__init__()
        self.cycle_lens = cycle_lens  # 多个主导周期列表，如[24,12,48]
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        # 为每个周期初始化独立的CycleEmbedding
        self.cycle_embeddings = nn.ModuleList([
            CycleEmbedding(d_model, cycle_len, dropout) 
            for cycle_len in cycle_lens
        ])

    def forward(self, x):
        """
        返回：每个周期的embedding输出、变量数、周期数
        outputs: List[(embedding_out, n_vars, num_cycles)]
        """
        outputs = []
        for embed in self.cycle_embeddings:
            emb_out, n_vars, num_cycles = embed(x)
            outputs.append((emb_out, n_vars, num_cycles))
        return outputs

# PatchMLP
class EmbLayer(nn.Module):

    def __init__(self, patch_len, patch_step, seq_len, d_model):
        super().__init__()
        self.patch_len = patch_len
        self.patch_step = patch_step

        patch_num = int((seq_len - patch_len) / patch_step + 1)
        self.d_model = d_model // patch_num
        self.ff = nn.Sequential(
            nn.Linear(patch_len, self.d_model),
        )
        self.flatten = nn.Flatten(start_dim=-2)

        self.ff_1 = nn.Sequential(
            nn.Linear(self.d_model * patch_num, d_model),
        )

    def forward(self, x):
        B, V, L = x.shape
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_step) # [b,c,patch_num,patch_len]
        x = self.ff(x)
        x = self.flatten(x) # [b,c,num*d_model]

        x = self.ff_1(x) # 128
        return x


class Emb(nn.Module):

    def __init__(self, seq_len, d_model, patch_len=[48, 24, 12, 6]):
        super().__init__()
        patch_step = patch_len
        d_model = d_model // 4
        self.EmbLayer_1 = EmbLayer(patch_len[0], patch_step[0] // 2, seq_len, d_model)
        self.EmbLayer_2 = EmbLayer(patch_len[1], patch_step[1] // 2, seq_len, d_model)
        self.EmbLayer_3 = EmbLayer(patch_len[2], patch_step[2] // 2, seq_len, d_model)
        self.EmbLayer_4 = EmbLayer(patch_len[3], patch_step[3] // 2, seq_len, d_model)

    def forward(self, x):
        s_x1 = self.EmbLayer_1(x)
        s_x2 = self.EmbLayer_2(x)
        s_x3 = self.EmbLayer_3(x)
        s_x4 = self.EmbLayer_4(x)
        s_out = torch.cat([s_x1, s_x2, s_x3, s_x4], -1)
        return s_out

# CycleMixer(one cycle embedding)
class CycleEmbedLayer(nn.Module):
    def __init__(self, d_embed, cycle_len, dropout):

        super(CycleEmbedLayer, self).__init__()
        self.cycle_len = cycle_len  # 核心参数：周期长度
        self.d_embed = d_embed

        # 1. Padding：处理序列长度不是周期整数倍的情况（复用原PatchTST的ReplicationPad1d）
        self.padding_cycle_layer = nn.ReplicationPad1d((0, 0))  # 初始padding为0，forward中动态计算

        # 2. 数值嵌入：将每个周期的特征向量映射到d_model维度（与原value_embedding逻辑一致）
        self.value_embedding = nn.Linear(cycle_len, d_embed, bias=False)

        # 3. Dropout：与原结构一致
        self.dropout = nn.Dropout(dropout)
        
        # 4. 把cyclenum和cyclelen展平
        self.flatten = nn.Flatten(start_dim=-2)

    def forward(self, x):

        batch_size, n_vars, seq_len = x.shape

        # 1.计算需要补充的长度（确保seq_len >= cycle_len，且是cycle_len的整数倍）
        pad_len = (self.cycle_len - seq_len % self.cycle_len) % self.cycle_len
        if pad_len > 0:
            self.padding_cycle_layer = nn.ReplicationPad1d((0, pad_len))  # 右侧padding（与原PatchTST一致）
            x = self.padding_cycle_layer(x)
            seq_len += pad_len  # 更新序列长度

        # 2.核心操作：reshape为(batch_size, n_vars, num_cycles, cycle_len)
        num_cycles = seq_len // self.cycle_len  # 周期数（2D表征的行数）
        
        x = torch.reshape(x, (batch_size, n_vars, num_cycles, self.cycle_len))

        # 展平为(batch_size * n_vars, num_cycles, cycle_len)，匹配原PatchEmbedding的(b*v, num_patches, patch_len)
        x = torch.reshape(x, (batch_size * n_vars, num_cycles, self.cycle_len))

        x = self.value_embedding(x)  # 数值嵌入：(b*v, c, l) → (b*v, c, d_model)
        x = self.dropout(x)
        
        # flatten成MLP架构需要的样子
        x = torch.reshape(x, (batch_size, n_vars, num_cycles, self.d_embed)) # (b,n,num_cycles,d_model)
        x = self.flatten(x) # [b,n,num_cycles*d_model]

        # return x, n_vars # 单主导周期
        return x, n_vars, num_cycles # 对于多周期，这里多返回了一个num_cycles参数