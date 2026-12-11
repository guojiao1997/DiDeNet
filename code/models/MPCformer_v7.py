# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor

from layers.MPCformer_backbone_v7 import PatchTST_backbone_v7
from layers.MPCformer_layers import series_decomp, series_decomp_multi
from layers.RevIN import RevIN


class Model(nn.Module):
    """
    MPC_V7: 与 V6 完全一致，唯一差别是 backbone 里 ChannelMix 的隐层宽度自适应
    （d_ff_mix = max(d_ff, 2 * c_in)），避免 electricity/traffic 这类高维数据集被降维压缩。

    与原版 MPCformer.py 一致的部分：
    - 趋势分支：RevIN norm -> 身份编码(trend_attach) + 残差 -> 3 层 MLP 时间投影 -> RevIN denorm
    - 分解方式：decomposition=1 时按 Md 选择多核 / 单核滑动平均
    - 输出：季节分支 + 趋势分支相加后转置成 [B, T, N]

    唯一差别：self.model_res 换成 PatchTST_backbone_v7
    """
    def __init__(self, configs, max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, d_v:Optional[int]=None,
                 norm:str='BatchNorm', attn_dropout:float=0., act:str="gelu", key_padding_mask:bool='auto',
                 padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True,
                 pre_norm:bool=False, store_attn:bool=False, pe:str='zeros', learn_pe:bool=True,
                 pretrain_head:bool=False, head_type='flatten', verbose:bool=False, **kwargs):

        super().__init__()

        # load parameters
        c_in = configs.enc_in
        # 变量身份编码：每个变量一个 32 维可学习向量
        self.trend_emb = nn.Parameter(torch.empty(configs.enc_in, 32))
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
        patch_len3 = configs.patch_len3
        stride1 = configs.stride1
        stride2 = configs.stride2
        stride3 = configs.stride3
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        decomposition = configs.decomposition
        kernel_size = configs.kernel_size
        decomp_kernel = configs.decomp_kernel

        # channel_transformer（原版保留的配置项，V7 不使用，仅保持参数读取一致）
        output_attention1 = configs.output_attention1
        d_model1 = configs.seq_len
        factor1 = configs.factor1
        dropout1 = configs.dropout1
        n_heads1 = configs.n_heads1
        d_ff1 = configs.d_ff1
        activation1 = configs.activation1
        e_layers1 = configs.e_layers1

        # 趋势分支用的 RevIN（与原版相同）
        self.revin_trend = RevIN(configs.enc_in)

        # 趋势分支：时间维投影 seq_len -> d_model -> d_model -> pred_len（与原版相同）
        self.trend = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.pred_len)
        )
        self.trend_attach = nn.Linear(33, 1)

        # 季节分支：V7 backbone（共享编码器 + 自适应 ChannelMix）
        self.model_res = PatchTST_backbone_v7(
            c_in=c_in, context_window=context_window, target_window=target_window,
            patch_len1=patch_len1, patch_len2=patch_len2, patch_len3=patch_len3,
            stride1=stride1, stride2=stride2, stride3=stride3,
            max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v,
            d_ff=d_ff, norm=norm, attn_dropout=attn_dropout, dropout=dropout, act=act,
            key_padding_mask=key_padding_mask, padding_var=padding_var, attn_mask=attn_mask,
            res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn, pe=pe, learn_pe=learn_pe,
            fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch=padding_patch,
            pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
            subtract_last=subtract_last, verbose=verbose, hidden_layer=hidden_layer,
            channel_mix=configs.channel_mix, **kwargs)

        # 分解模块（与原版相同的选择逻辑）
        self.decomposition = decomposition
        if self.decomposition:
            if Md == 1:
                self.decomp_module = series_decomp_multi(decomp_kernel)
            else:
                self.decomp_module = series_decomp(kernel_size)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x: [Batch, Input length, Channel]
        if self.decomposition:
            # 1. 滑动平均分解
            res_init, trend_init = self.decomp_module(x)  # res_init/trend_init: [B, T, N]

            # 2. 季节分支：共享编码器 backbone
            res_init = res_init.permute(0, 2, 1)          # [B, N, T]
            res = self.model_res(res_init)                # [B, N, target]

            # 3. 趋势分支：归一化 -> 身份编码 + 残差 -> 时间投影 -> 反归一化
            trend_enc = self.revin_trend(trend_init, 'norm')
            trend_emb = self.trend_attach(
                torch.concat(
                    [trend_enc.unsqueeze(-1),
                     self.trend_emb.expand(trend_enc.shape[0], trend_enc.shape[1], *self.trend_emb.shape)],
                    dim=-1
                )
            ).squeeze(-1) + trend_enc
            trend_out = self.trend(trend_emb.permute(0, 2, 1))  # [B, N, target]
            trend_out = trend_out.permute(0, 2, 1)              # [B, target, N]
            trend = self.revin_trend(trend_out, 'denorm')
            trend = trend.permute(0, 2, 1)                      # [B, N, target]

            # 4. 融合
            x = res + trend                                     # [B, N, target]
            x = x.permute(0, 2, 1)                              # [B, target, N]

        return x
