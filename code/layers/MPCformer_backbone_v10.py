__all__ = ['PatchTST_backbone_v10']

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from layers.MPCformer_layers import *
from layers.RevIN import RevIN
from layers.MPCformer_v5_backbone import TSTiEncoder, Flatten_Head
from layers.TSMixer import TSMixer


class PatchTST_backbone_v10(nn.Module):
    """
    MPC_V10: 在 V9 基础上把 TSMixer 的 dropout 从 0.9 定为 0.1（唯一差别）

    命名说明（与 V9 的版本分工）：
        - V9  = V6 共享编码器 + 输出空间 TSMixer(dropout=0.9)，忠实复刻原版取值
        - V10 = 同 V9 结构，TSMixer dropout 固定 0.1（本版不引入 CLI 参数，
                避免改动原版 run_longExp.py 的参数表）

    V6 的问题定位（已有实验证据）：
        - V6 开 ChannelMix 在 solar(137变量) 上 MSE 0.498，原版 0.213 → 崩 134%
        - V6 关 ChannelMix 在 solar 上 MSE 0.206 → 反赢原版 3.5%
        - 结论：共享编码器没问题，崩的是 latent 空间的 ChannelMix

    为什么 V10 用 0.1（相对 V9 的 0.9）：
        - 原版 MPCformer_backbone.py 硬编码 0.9；v5 backbone 用 0.1
        - 0.9 会清零 90% 单元并把存活单元放大 1/(1-p)=10 倍，
          残差分支≈强噪声修正，实测 solar-96 MSE 0.2075，
          反而劣于完全不做混合的 0.1982（V6 关 CM）
        - 0.1 与 v5 / TSMixer 文献同量级，也与本项目 fc_dropout=0.2 匹配

    V10 的组成（相对 V6）：
        1. 去掉 ChannelMix（latent 空间跨变量混合）
        2. 引入 TSMixer，放在 head(context_window) 之后、projection 之前（输出空间）
           结构：TSMixer(c_in, F.relu, n_block=1, dropout1=0.1, hidden_layer)
        3. 其余（共享编码器、RevIN、head→projection 链）与 V6 完全一致

    数据流：
        patch1 -> W_P1 \
                        concat -> 共享 TSTiEncoder -> head(context_window)
        patch2 -> W_P2 /                                         |
                                                               TSMixer（输出空间通道混合, dropout=0.1）
                                                                  |
                                                            projection(target_window)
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
                 subtract_last=False, verbose:bool=False, hidden_layer:int=64, channel_mix:int=0,
                 **kwargs):

        super().__init__()

        # RevIN：与原版一致
        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # 与原版一致：head 先输出 context_window，再由 projection 映射到 target_window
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

        '''共享编码器：一个 TSTiEncoder 处理拼接后的全部 patch（与 V6 完全一致）'''
        self.backbone = TSTiEncoder(c_in, patch_num=patch_num_total, patch_len=patch_len1,
                                    external_proj=True,
                                    max_seq_len=max_seq_len,
                                    n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                                    attn_dropout=attn_dropout, dropout=dropout, act=act,
                                    key_padding_mask=key_padding_mask, padding_var=padding_var,
                                    attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm,
                                    store_attn=store_attn, pe=pe, learn_pe=learn_pe, verbose=verbose, **kwargs)

        '''V10 改动：TSMixer 放在 head 之后、projection 之前（输出空间通道混合）
           activation=F.relu, n_block=1 与原版一致；dropout 固定 0.1（V9 为 0.9）'''
        self.TSMixer = TSMixer(c_in, F.relu, 1, 0.1, hidden_layer)

        '''Head：输入是拼接后的总 patch 数，输出 context_window（与 V6/原版一致）'''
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

        # 拼接后交给同一个共享编码器
        z = torch.cat([z, y], dim=2)  # [B,N,P1+P2,d_model]
        z = self.backbone(z)          # [B,N,d_model,P1+P2]

        # head 输出 context_window
        z = self.head(z)              # [B,N,context_window]

        # V9 改动：输出空间 TSMixer 通道混合（原版同款，替代 V6 的 latent ChannelMix）
        z = self.TSMixer(z)           # [B,N,context_window]

        # projection 到 target_window
        z = self.projection(z)        # [B,N,target_window]

        # denorm
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'denorm')
            z = z.permute(0, 2, 1)

        return z
