# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from layers.MPCformer_v5_backbone import PatchTST_backbone_v5
from layers.MPCformer_layers import series_decomp, series_decomp_multi
from layers.RevIN import RevIN
from layers.TSMixer import TSMixer

class Model(nn.Module):
    """
    MPC_V5: 共享编码器的多尺度融合
    - 季节分支：双尺度 patching + 共享编码器（拼接后统一编码）
    - 趋势分支：身份编码 + 3层MLP（与原版相同）
    """
    def __init__(self, configs, max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, d_v:Optional[int]=None, norm:str='BatchNorm', attn_dropout:float=0.,
                 act:str="gelu", key_padding_mask:bool='auto',padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True,
                 pre_norm:bool=False, store_attn:bool=False, pe:str='zeros', learn_pe:bool=True, pretrain_head:bool=False, head_type = 'flatten', verbose:bool=False, **kwargs):

        super().__init__()

        # load parameters
        c_in = configs.enc_in
        self.trend_emb = nn.Parameter(torch.empty(configs.enc_in,32))
        nn.init.xavier_uniform_(self.trend_emb)
        context_window = configs.seq_len
        target_window = configs.pred_len
        hidden_layer = configs.hidden_layer

        n_layers = configs.e_layers
        n_heads = configs.n_heads
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout

        individual = configs.individual
        Md = configs.Md

        patch_len1 = configs.patch_len1
        patch_len2 = configs.patch_len2
        stride1 = configs.stride1
        stride2 = configs.stride2
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        kernel_size = configs.kernel_size
        decomp_kernel = configs.decomp_kernel

        # 分解
        self.decompsition = series_decomp(kernel_size)
        self.decompsition2 = series_decomp_multi(decomp_kernel)  # decomp_kernel 是列表 [17, 49]
        self.Md = Md

        # V5: 共享编码器 backbone
        self.model = PatchTST_backbone_v5(c_in=c_in, context_window=context_window, target_window=target_window,
                                          patch_len1=patch_len1, patch_len2=patch_len2, stride1=stride1, stride2=stride2,
                                          max_seq_len=max_seq_len,
                                          n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                                          attn_dropout=attn_dropout, dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                          attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                          pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch=padding_patch,
                                          pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                          subtract_last=subtract_last, verbose=verbose, hidden_layer=hidden_layer, channel_mix=configs.channel_mix, **kwargs)

        # 趋势分支（与原版相同）
        self.trend = nn.Sequential(
            nn.Linear(33, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, 1)
        )
        # 时间维投影：seq_len -> pred_len，与季节分支长度对齐
        self.trend_proj = nn.Linear(context_window, target_window)

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x: [Batch, Input length, Channel]

        # 分解
        res_init, trend_init = self.decompsition2(x)
        # res_init: [B, T, C], trend_init: [B, T, C]

        # 季节分支：V5 共享编码器
        res = self.model(res_init.permute(0,2,1))  # [B, C, T] -> [B, C, pred_len]
        res = res.permute(0,2,1)  # [B, pred_len, C]

        # 趋势分支：身份编码 + MLP
        trend_enc = trend_init.permute(0,2,1)  # [B, C, T]
        B, N, T = trend_enc.shape

        # 身份编码
        trend_emb_expanded = self.trend_emb.unsqueeze(0).unsqueeze(2).expand(B, N, T, 32)  # [B, N, T, 32]
        trend_input = torch.cat([trend_enc.unsqueeze(-1), trend_emb_expanded], dim=-1)  # [B, N, T, 33]

        # 3层 MLP
        trend = self.trend(trend_input)  # [B, N, T, 1]
        trend = trend.squeeze(-1)  # [B, N, T]
        trend = self.trend_proj(trend)  # [B, N, pred_len]
        trend = trend.permute(0,2,1)  # [B, pred_len, N]

        # 融合
        x = res + trend  # [B, pred_len, C]

        return x
