__all__ = ['PatchTST_backbone_v5']

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from layers.MPCformer_layers import *
from layers.RevIN import RevIN
from layers.TSMixer import TSMixer


# Cell
class ChannelMix(nn.Module):
    """跨变量混合：在 latent 空间的变量轴上做 Linear + GELU + 残差"""
    def __init__(self, n_vars, d_ff, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(n_vars)
        self.mlp = nn.Sequential(
            nn.Linear(n_vars, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, n_vars),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: [B, N, d_model, patch_num]
        B, N, D, P = x.shape
        # permute: [B, P, D, N]
        x = x.permute(0, 3, 2, 1)
        # LayerNorm on N
        x = self.norm(x)
        # MLP + residual
        x = x + self.mlp(x)
        # permute back: [B, N, D, P]
        x = x.permute(0, 3, 2, 1)
        return x


class PatchTST_backbone_v5(nn.Module):
    """
    MPC_V5: 共享编码器的多尺度融合
    - 两个不同 patch_len 的序列分别投影到 d_model
    - 拼接后送进同一个 TSTiEncoder（共享编码器）
    - 外部投影（external_proj=True），encoder 内部不再做 W_P
    """
    def __init__(self, c_in:int, context_window:int, target_window:int, patch_len1:int, patch_len2:int, stride1:int, stride2:int,
                 max_seq_len:Optional[int]=1024,
                 n_layers:int=3, d_model=128, n_heads=16, d_k:Optional[int]=None, d_v:Optional[int]=None,
                 d_ff:int=256, norm:str='BatchNorm', attn_dropout:float=0., dropout:float=0., act:str="gelu", key_padding_mask:bool='auto',
                 padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True, pre_norm:bool=False, store_attn:bool=False,
                 pe:str='zeros', learn_pe:bool=True, fc_dropout:float=0., head_dropout = 0, padding_patch = None,
                 pretrain_head:bool=False, head_type = 'flatten', individual = False, revin = True, affine = True, subtract_last = False,
                 verbose:bool=False, hidden_layer=int, channel_mix=0, **kwargs):

        super().__init__()

        # RevIn
        self.revin = revin
        if self.revin: self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        self.TSMixer = TSMixer(c_in, F.gelu, 1, 0.1, hidden_layer)

        self.projection = nn.Linear(context_window, target_window, bias=True)

        '''Multi Patching - 双尺度参数'''
        self.patch_len1 = patch_len1
        self.patch_len2 = patch_len2
        self.stride1 = stride1
        self.stride2 = stride2
        self.padding_patch = padding_patch

        # 计算两种 patch 的数量
        patch_num1 = int((context_window - patch_len1) / stride1 + 1)
        patch_num2 = int((context_window - patch_len2) / stride2 + 1)
        if padding_patch == 'end':
            self.padding_patch_layer1 = nn.ReplicationPad1d((0, stride1))
            self.padding_patch_layer2 = nn.ReplicationPad1d((0, stride2))
            patch_num1 += 1
            patch_num2 += 1

        # 总 patch 数 = 细尺度 + 粗尺度
        patch_num_total = patch_num1 + patch_num2

        '''外部投影层：两把"翻译词典"（不同 patch_len 需要不同投影）'''
        self.W_P1 = nn.Linear(patch_len1, d_model)  # 细尺度投影
        self.W_P2 = nn.Linear(patch_len2, d_model)  # 粗尺度投影

        '''共享编码器：一个 TSTiEncoder 处理所有 patch'''
        self.backbone = TSTiEncoder(c_in, patch_num=patch_num_total, patch_len=patch_len1,  # patch_len 参数仅用于兼容，实际用 external_proj
                                external_proj=True,  # 关键：外部已投影，encoder 内部不再做 W_P
                                max_seq_len=max_seq_len,
                                n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                                attn_dropout=attn_dropout, dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                pe=pe, learn_pe=learn_pe, verbose=verbose, **kwargs)

        '''ChannelMix：跨变量混合（自适应开关）'''
        # 自适应逻辑：变量数 > 7 时启用，否则跳过
        # 基于消融实验：ETTh1（7变量）混合有害，Weather（21变量）混合有效
        self.channel_mix = channel_mix
        self.auto_channel_mix = (c_in > 7) and (channel_mix > 0)  # 变量数阈值 7
        if self.auto_channel_mix:
            self.channel_mix_layer = ChannelMix(c_in, d_ff, dropout=0.1)
            print(f"[Auto ChannelMix] Enabled: {c_in} variables > 7")
        elif channel_mix > 0:
            print(f"[Auto ChannelMix] Skipped: {c_in} variables <= 7, mixing may hurt performance")

        '''Head：处理拼接后的总 patch 数'''
        self.head_nf = d_model * patch_num_total
        self.n_vars = c_in
        self.head_type = head_type
        self.individual = individual

        if head_type == 'flatten':
            self.head = Flatten_Head(self.individual, self.n_vars, self.head_nf, target_window, head_dropout=head_dropout)


    def forward(self, z):  # z: [bs x nvars x seq_len]
        # norm
        if self.revin:
            z = z.permute(0,2,1)
            z = self.revin_layer(z, 'norm')
            z = z.permute(0,2,1)

        # 分别做两种尺度的 patching
        if self.padding_patch == 'end':
            z1 = self.padding_patch_layer1(z)
            z2 = self.padding_patch_layer2(z)
        else:
            z1 = z
            z2 = z

        # unfold: [bs x nvars x seq_len] -> [bs x nvars x patch_num x patch_len]
        z1 = z1.unfold(dimension=-1, size=self.patch_len1, step=self.stride1)  # 细尺度
        z2 = z2.unfold(dimension=-1, size=self.patch_len2, step=self.stride2)  # 粗尺度

        # 外部投影：分别投影到 d_model
        z1 = self.W_P1(z1)  # [bs x nvars x patch_num1, d_model]
        z2 = self.W_P2(z2)  # [bs x nvars x patch_num2, d_model]

        # 拼接：patch_num1 + patch_num2 = patch_num_total
        z = torch.cat([z1, z2], dim=2)  # [bs x nvars x patch_num_total, d_model]

        # 共享编码器：一个 backbone 处理所有 patch
        z = self.backbone(z)  # [bs x nvars x d_model, patch_num_total]

        # ChannelMix：跨变量混合（自适应）
        if self.auto_channel_mix:
            z = self.channel_mix_layer(z)  # [bs x nvars x d_model, patch_num_total]

        # head
        z = self.head(z)  # [bs x nvars x target_window]

        # denorm
        if self.revin:
            z = z.permute(0,2,1)
            z = self.revin_layer(z, 'denorm')
            z = z.permute(0,2,1)

        return z


class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        super().__init__()

        self.individual = individual
        self.n_vars = n_vars

        if self.individual:
            self.linears = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.flattens = nn.ModuleList()
            for i in range(self.n_vars):
                self.flattens.append(nn.Flatten(start_dim=-2))
                self.linears.append(nn.Linear(nf, target_window))
                self.dropouts.append(nn.Dropout(head_dropout))
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear = nn.Linear(nf, target_window)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num_total]
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:,i,:,:])
                z = self.linears[i](z)
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)
        else:
            x = self.flatten(x)
            x = self.linear(x)
            x = self.dropout(x)
        return x


class TSTiEncoder(nn.Module):
    """
    支持 external_proj 的 TSTiEncoder
    - external_proj=True: 外部已完成投影，直接 reshape + 位置编码
    - external_proj=False: 内部做 W_P 投影（原版行为）
    """
    def __init__(self, c_in, patch_num, patch_len, max_seq_len=1024,
                 n_layers=3, d_model=128, n_heads=16, d_k=None, d_v=None,
                 d_ff=256, norm='BatchNorm', attn_dropout=0., dropout=0., act="gelu", store_attn=False,
                 key_padding_mask='auto', padding_var=None, attn_mask=None, res_attention=True, pre_norm=False,
                 pe='zeros', learn_pe=True, verbose=False, external_proj: bool = False, **kwargs):

        super().__init__()

        self.patch_num = patch_num
        self.patch_len = patch_len
        self.external_proj = external_proj

        # 如果不用外部投影，内部创建 W_P
        if not external_proj:
            self.W_P = nn.Linear(patch_len, d_model)

        # Positional encoding：长度 = patch_num_total
        q_len = patch_num
        self.seq_len = q_len
        self.W_pos = positional_encoding(pe, learn_pe, q_len, d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

        # Encoder
        self.encoder = TSTEncoder(q_len, d_model, n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout, dropout=dropout,
                                   pre_norm=pre_norm, activation=act, res_attention=res_attention, n_layers=n_layers, store_attn=store_attn)


    def forward(self, x) -> Tensor:
        # x: [bs x nvars x patch_num_total, d_model] (external_proj=True)
        # 或 [bs x nvars x patch_num, patch_len] (external_proj=False)

        n_vars = x.shape[1]

        if not self.external_proj:
            # 内部投影模式（原版）
            x = x.permute(0,1,3,2)  # [bs x nvars x patch_len x patch_num]
            x = self.W_P(x)         # [bs x nvars x patch_num, d_model]
        else:
            # 外部投影模式：输入已经是 [bs x nvars x patch_num_total, d_model]
            pass

        # reshape: [bs * nvars x patch_num_total, d_model]
        u = torch.reshape(x, (x.shape[0]*x.shape[1], x.shape[2], x.shape[3]))

        # 位置编码 + dropout
        u = self.dropout(u + self.W_pos)

        # Encoder
        z = self.encoder(u)  # [bs * nvars x patch_num_total, d_model]

        # reshape back: [bs x nvars x patch_num_total, d_model]
        z = torch.reshape(z, (-1, n_vars, z.shape[-2], z.shape[-1]))

        # permute: [bs x nvars x d_model, patch_num_total]
        z = z.permute(0,1,3,2)

        return z


class TSTEncoder(nn.Module):
    def __init__(self, q_len, d_model, n_heads, d_k=None, d_v=None, d_ff=None,
                 norm='BatchNorm', attn_dropout=0., dropout=0., activation='gelu',
                 res_attention=False, n_layers=1, pre_norm=False, store_attn=False):
        super().__init__()

        self.layers = nn.ModuleList([TSTEncoderLayer(q_len, d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm,
                                                      attn_dropout=attn_dropout, dropout=dropout,
                                                      activation=activation, res_attention=res_attention,
                                                      pre_norm=pre_norm, store_attn=store_attn) for i in range(n_layers)])
        self.res_attention = res_attention

    def forward(self, src:Tensor, key_padding_mask:Optional[Tensor]=None, attn_mask:Optional[Tensor]=None):
        output = src
        scores = None
        if self.res_attention:
            for mod in self.layers: output, scores = mod(output, prev=scores, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            return output
        else:
            for mod in self.layers: output = mod(output, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            return output


class TSTEncoderLayer(nn.Module):
    def __init__(self, q_len, d_model, n_heads, d_k=None, d_v=None, d_ff=256, store_attn=False,
                 norm='BatchNorm', attn_dropout=0, dropout=0., bias=True, activation="gelu", res_attention=False, pre_norm=False):
        super().__init__()
        assert not d_model%n_heads, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v

        # Multi-Head attention
        self.res_attention = res_attention
        self.self_attn = _MultiheadAttention(d_model, n_heads, d_k, d_v, attn_dropout=attn_dropout, proj_dropout=dropout, res_attention=res_attention)

        # Add & Norm
        self.dropout_attn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_attn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        else:
            self.norm_attn = nn.LayerNorm(d_model)

        # Position-wise Feed-Forward
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff, bias=bias),
                                get_activation_fn(activation),
                                nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model, bias=bias))

        # Add & Norm
        self.dropout_ffn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_ffn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        else:
            self.norm_ffn = nn.LayerNorm(d_model)

        self.pre_norm = pre_norm
        self.store_attn = store_attn


    def forward(self, src:Tensor, prev:Optional[Tensor]=None, key_padding_mask:Optional[Tensor]=None, attn_mask:Optional[Tensor]=None) -> Tensor:

        # Multi-Head attention sublayer
        if self.pre_norm:
            src = self.norm_attn(src)
        if self.res_attention:
            src2, attn, scores = self.self_attn(src, src, src, prev, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        else:
            src2, attn = self.self_attn(src, src, src, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        if self.store_attn:
            self.attn = attn
        src = src + self.dropout_attn(src2)
        if not self.pre_norm:
            src = self.norm_attn(src)

        # Feed-forward sublayer
        if self.pre_norm:
            src = self.norm_ffn(src)
        src2 = self.ff(src)
        src = src + self.dropout_ffn(src2)
        if not self.pre_norm:
            src = self.norm_ffn(src)

        if self.res_attention:
            return src, scores
        else:
            return src


class _MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None, res_attention=False, attn_dropout=0., proj_dropout=0., qkv_bias=True, lsa=False):
        super().__init__()
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v

        self.n_heads, self.d_k, self.d_v = n_heads, d_k, d_v

        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=qkv_bias)

        self.res_attention = res_attention
        self.sdp_attn = _ScaledDotProductAttention(d_model, n_heads, attn_dropout=attn_dropout, res_attention=self.res_attention, lsa=lsa)

        self.to_out = nn.Sequential(nn.Linear(n_heads * d_v, d_model), nn.Dropout(proj_dropout))


    def forward(self, Q:Tensor, K:Optional[Tensor]=None, V:Optional[Tensor]=None, prev:Optional[Tensor]=None,
                key_padding_mask:Optional[Tensor]=None, attn_mask:Optional[Tensor]=None):

        bs = Q.size(0)
        if K is None: K = Q
        if V is None: V = Q

        q_s = self.W_Q(Q).view(bs, -1, self.n_heads, self.d_k).transpose(1,2)
        k_s = self.W_K(K).view(bs, -1, self.n_heads, self.d_k).permute(0,2,3,1)
        v_s = self.W_V(V).view(bs, -1, self.n_heads, self.d_v).transpose(1,2)

        if self.res_attention:
            output, attn_weights, attn_scores = self.sdp_attn(q_s, k_s, v_s, prev=prev, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        else:
            output, attn_weights = self.sdp_attn(q_s, k_s, v_s, key_padding_mask=key_padding_mask, attn_mask=attn_mask)

        output = output.transpose(1, 2).contiguous().view(bs, -1, self.n_heads * self.d_v)
        output = self.to_out(output)

        if self.res_attention: return output, attn_weights, attn_scores
        else: return output, attn_weights


class _ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout=0., res_attention=False, lsa=False):
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        head_dim = d_model // n_heads
        self.scale = nn.Parameter(torch.tensor(head_dim ** -0.5), requires_grad=lsa)
        self.lsa = lsa

    def forward(self, q:Tensor, k:Tensor, v:Tensor, prev:Optional[Tensor]=None, key_padding_mask:Optional[Tensor]=None, attn_mask:Optional[Tensor]=None):

        attn_scores = torch.matmul(q, k) * self.scale

        if prev is not None: attn_scores = attn_scores + prev

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores.masked_fill_(attn_mask, -np.inf)
            else:
                attn_scores += attn_mask

        if key_padding_mask is not None:
            attn_scores.masked_fill_(key_padding_mask.unsqueeze(1).unsqueeze(2), -np.inf)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        output = torch.matmul(attn_weights, v)

        if self.res_attention: return output, attn_weights, attn_scores
        else: return output, attn_weights
