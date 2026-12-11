__all__ = ['PatchTST_backbone_v7']

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from layers.MPCformer_layers import *
from layers.RevIN import RevIN
from layers.MPCformer_v5_backbone import TSTiEncoder, Flatten_Head, ChannelMix


class PatchTST_backbone_v7(nn.Module):
    """
    MPC_V7 的 backbone：在 V6（双独立编码器 -> 共享编码器）基础上，
    把 ChannelMix 的隐层宽度改为随变量数自适应。

    V6 的问题：d_ff 固定 256，实际压缩比随变量数反向变化
        weather(21)  21 -> 256     = 12.19x 升维（有益）
        electricity(321) 321 -> 256 = 0.80x 降维（瓶颈）
        traffic(862) 862 -> 256     = 0.30x 严重压缩（瓶颈）

    V7：d_ff_mix = max(d_ff, 2 * c_in)，保证所有数据集至少 2 倍升维
        ETT/exchange/weather：c_in <= 128，d_ff_mix 仍为 256（与 V6 完全一致）
        solar_AL(137) -> 274
        electricity(321) -> 642
        traffic(862) -> 1724

    channel_mix: 0 = 不做通道交叉；>0 且 c_in > 10 时启用
    输入 [B, N, seq_len]，输出 [B, N, pred_len]，与原版接口一致。
    """
    def __init__(self, c_in:int, context_window:int, target_window:int, patch_len1:int, patch_len2:int, patch_len3:int,
                 stride1:int, stride2:int, stride3:int, max_seq_len:Optional[int]=1024,
                 n_layers:int=3, d_model=128, n_heads=16, d_k:Optional[int]=None, d_v:Optional[int]=None,
                 d_ff:int=256, norm:str='BatchNorm', attn_dropout:float=0., dropout:float=0., act:str="gelu",
                 key_padding_mask:bool='auto', padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None,
                 res_attention:bool=True, pre_norm:bool=False, store_attn:bool=False,
                 pe:str='zeros', learn_pe:bool=True, fc_dropout:float=0., head_dropout=0, padding_patch=None,
                 pretrain_head:bool=False, head_type='flatten', individual=False, revin=True, affine=True,
                 subtract_last=False, verbose:bool=False, hidden_layer:int=64, channel_mix:int=0, **kwargs):

        super().__init__()

        # RevIN：与原版一致（进模型先 norm，出模型再 denorm）
        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # 与原版一致：head 先把 patch 序列还原到 context_window，再由 projection 映射到 target_window
        self.projection = nn.Linear(context_window, target_window, bias=True)

        '''Multi Patching - 双尺度参数（与原版相同）'''
        self.patch_len1 = patch_len1
        self.patch_len2 = patch_len2
        self.stride1 = stride1
        self.stride2 = stride2
        self.padding_patch = padding_patch

        patch_num1 = int((context_window - patch_len1) / stride1 + 1)
        patch_num2 = int((context_window - patch_len2) / stride2 + 1)
        if padding_patch == 'end':
            self.padding_patch_layer1 = nn.ReplicationPad1d((0, stride1))
            self.padding_patch_layer2 = nn.ReplicationPad1d((0, stride2))
            patch_num1 += 1
            patch_num2 += 1

        # 两种尺度拼接后的总 patch 数
        patch_num_total = patch_num1 + patch_num2

        '''外部投影：两个 patch_len 需要两把不同的投影矩阵'''
        self.W_P1 = nn.Linear(patch_len1, d_model)
        self.W_P2 = nn.Linear(patch_len2, d_model)

        '''共享编码器：一个 TSTiEncoder 处理拼接后的全部 patch'''
        self.backbone = TSTiEncoder(c_in, patch_num=patch_num_total, patch_len=patch_len1,
                                    external_proj=True,  # 外部已投影，encoder 内部不再做 W_P
                                    max_seq_len=max_seq_len,
                                    n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                                    attn_dropout=attn_dropout, dropout=dropout, act=act,
                                    key_padding_mask=key_padding_mask, padding_var=padding_var,
                                    attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm,
                                    store_attn=store_attn, pe=pe, learn_pe=learn_pe, verbose=verbose, **kwargs)

        '''ChannelMix：跨变量混合（自适应开关 + 自适应隐层宽度）'''
        # 开关：变量数 > 10 且 channel_mix > 0 时启用（exchange 的 8 变量启用后明显退化）
        # 隐层宽度：max(d_ff, 2*c_in)，避免高维数据集出现降维瓶颈
        self.channel_mix = channel_mix
        self.d_ff_mix = max(d_ff, 2 * c_in)
        self.auto_channel_mix = (c_in > 10) and (channel_mix > 0)
        if self.auto_channel_mix:
            self.channel_mix_layer = ChannelMix(c_in, self.d_ff_mix, dropout=0.1)
            print(f"[Adaptive ChannelMix] Enabled: {c_in} variables, "
                  f"d_ff {d_ff} -> {self.d_ff_mix} ({self.d_ff_mix / c_in:.2f}x)")
        elif channel_mix > 0:
            print(f"[Adaptive ChannelMix] Skipped: {c_in} variables <= 10, mixing may hurt performance")

        '''Head：输入是拼接后的总 patch 数，输出 context_window（与原版一致）'''
        self.head_nf = d_model * patch_num_total
        self.n_vars = c_in
        self.head_type = head_type
        self.individual = individual
        if head_type == 'flatten':
            self.head = Flatten_Head(self.individual, self.n_vars, self.head_nf, context_window,
                                     head_dropout=head_dropout)

    def forward(self, x):  # x: [B, N, seq_len]
        # norm
        if self.revin:
            x = x.permute(0, 2, 1)
            x = self.revin_layer(x, 'norm')
            x = x.permute(0, 2, 1)

        # 两种尺度的 patching
        if self.padding_patch == 'end':
            z = self.padding_patch_layer1(x)
            y = self.padding_patch_layer2(x)
        else:
            z, y = x, x

        z = z.unfold(dimension=-1, size=self.patch_len1, step=self.stride1)  # [B,N,P1,patch_len1]
        y = y.unfold(dimension=-1, size=self.patch_len2, step=self.stride2)  # [B,N,P2,patch_len2]

        # 分别投影到 d_model
        z = self.W_P1(z)  # [B,N,P1,d_model]
        y = self.W_P2(y)  # [B,N,P2,d_model]

        # 拼接后交给同一个编码器
        z = torch.cat([z, y], dim=2)  # [B,N,P1+P2,d_model]
        z = self.backbone(z)          # [B,N,d_model,P1+P2]

        # 通道交叉（V7：d_ff 随变量数自适应）
        if self.auto_channel_mix:
            z = self.channel_mix_layer(z)

        # head + projection
        z = self.head(z)              # [B,N,context_window]
        z = self.projection(z)        # [B,N,target_window]

        # denorm
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'denorm')
            z = z.permute(0, 2, 1)

        return z
