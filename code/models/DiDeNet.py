"""DiDeNet: the model reported in the paper.

This file contains the exact implementation used to produce the reported
results (formerly named MPCformer.py). `models/MPCformer.py` is kept as a
compatibility shim that re-exports this class for the historical scripts and
the MPCformer_* variants.
"""

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from layers.MPCformer_backbone import PatchTST_backbone
from layers.MPCformer_layers import series_decomp, series_decomp_multi
from layers.RevIN import RevIN
from layers.TSMixer import TSMixer

class Model(nn.Module):
    def __init__(self, configs, max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, d_v:Optional[int]=None, norm:str='BatchNorm', attn_dropout:float=0., 
                 act:str="gelu", key_padding_mask:bool='auto',padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True,
                 pre_norm:bool=False, store_attn:bool=False, pe:str='zeros', learn_pe:bool=True, pretrain_head:bool=False, head_type = 'flatten', verbose:bool=False, **kwargs):
        
        super().__init__()
        
        # load parameters
        c_in = configs.enc_in   # ETTH1  7 告诉backbone  每个时间点有几个变量
        # 变量id嵌入参数，这是用nn.Parameter定义的，是一个可学习的参数
        self.trend_emb = nn.Parameter(torch.empty(configs.enc_in,32)) # 造一块7*32 的空矩阵， 每个变量配一个32维向量    
        nn.init.xavier_uniform_(self.trend_emb) # xavire_uniform  用Xavier方法初始化数值（一种让训练稳定的经典初始化） 
        context_window = configs.seq_len#336 看多少历史
        target_window = configs.pred_len# 96，预测多远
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
        stride2 = configs.stride2
        stride1 = configs.stride1
        stride3 = configs.stride3
        padding_patch = configs.padding_patch
        
        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last
        
        decomposition = configs.decomposition
        kernel_size = configs.kernel_size
        decomp_kernel = configs.decomp_kernel

        self.revin_trend = RevIN(configs.enc_in)
        # self.TSMixer = TSMixer(c_in, F.relu, 2, 0.9)
        # self.TSMixer = TSMixer(c_in, F.relu, 1, 0.9, hidden_layer) # 初始化CCM模块；

        #channel_transformer
        output_attention1 = configs.output_attention1
        d_model1 = configs.seq_len
        factor1 = configs.factor1
        dropout1 = configs.dropout1
        n_heads1 = configs.n_heads1
        d_ff1 = configs.d_ff1
        activation1 = configs.activation1
        e_layers1 = configs.e_layers1

        hidden_layer = configs.hidden_layer

        # all trend
        self.trend = nn.Sequential(
                nn.Linear(configs.seq_len, configs.d_model),
                nn.ReLU(),
                nn.Linear(configs.d_model, configs.d_model),
                nn.ReLU(),
                nn.Linear(configs.d_model, configs.pred_len)
            )
        self.trend_attach = nn.Linear(33,1)

        
        # all seasonal（多余的代码，无用的）
        self.model_res = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len1=patch_len1, patch_len2=patch_len2, patch_len3=patch_len3, stride1=stride1, stride2=stride2, stride3 = stride3,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var, 
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, output_attention1=output_attention1, d_model1=d_model1, factor1=factor1, dropout1=dropout1, n_heads1=n_heads1, d_ff1=d_ff1, activation1=activation1, e_layers1=e_layers1, hidden_layer=hidden_layer,**kwargs)




        # model
        # 把数据分成趋势和周期模式两个部分。
        self.decomposition = decomposition
        if self.decomposition:
            if Md == 1:
                self.decomp_module = series_decomp_multi(decomp_kernel)# 多核分解
            else:
                self.decomp_module = series_decomp(kernel_size)#单核分解

                # 这个是最重要的部分—— patch TST  风格的transformer （分patch  +注意力） 在MP从FORMER _BACKBONE     中实现。***重点下面的foward forward 时用的是这一段不是上一段
            self.model_res = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len1=patch_len1, patch_len2=patch_len2, patch_len3=patch_len3, stride1=stride1, stride2=stride2, stride3 = stride3,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var, 
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, output_attention1=output_attention1, d_model1=d_model1, factor1=factor1, dropout1=dropout1, n_heads1=n_heads1, d_ff1=d_ff1, activation1=activation1, e_layers1=e_layers1, hidden_layer=hidden_layer,**kwargs)

            self.trend = nn.Sequential(#     趋势预测MLP       三层全连接层 直接把336长度映射到96
                nn.Linear(configs.seq_len, configs.d_model),
                nn.ReLU(),
                nn.Linear(configs.d_model, configs.d_model),
                nn.ReLU(),
                nn.Linear(configs.d_model, configs.pred_len)
            )
            self.trend_attach = nn.Linear(33,1)
            
    
    
    def forward(self, x):           # x: [Batch, Input length, Channel]
        # # 这里先进行了归一化
        # x = self.revin_trend(x, 'norm')

        if self.decomposition:
            '''1.3_inverse'''
            # res_init, trend_init = self.decomp_module(x)
            # trend_init = trend_init.permute(0, 2, 1) # res: [B, N, Target length]
            # trend = self.model_res(trend_init) # res: [B, N, Target length]
            # # res = self.TSMixer(res)

            # # trend
            # res_enc = self.revin_trend(res_init, 'norm')
            # # trend_enc = trend_init
            # trend_emb = self.trend_attach(
            #     torch.concat(
            #         [res_enc.unsqueeze(-1), self.trend_emb.expand(res_enc.shape[0], res_enc.shape[1], *self.trend_emb.shape)],
            #         dim=-1
            #     )
            # ).squeeze(-1)+res_enc
            # trend_out = self.trend(trend_emb.permute(0, 2, 1)) # (B,N,T)
            # # trend = trend_out
            # trend_out=trend_out.permute(0, 2, 1) # (B,T,N)
            # # # trend_out = self.trend(trend_enc.permute(0, 2, 1)).permute(0, 2, 1)
            # res = self.revin_trend(trend_out, 'denorm')
            # res = res.permute(0, 2, 1) # trend: [B, N, Target length]
            # # trend = self.TSMixer(trend) # 此时的CCM作用于trend特征分析完毕后。

            # x = res + trend # x: [B, N, Target length]
            # # x = self.TSMixer(x) # 此时的CCM作用于时间特征学习完毕之后；

            # x = x.permute(0, 2, 1)  # x: [Batch, Target length, Channel]

            # res
            res_init, trend_init = self.decomp_module(x) #  （32，336，7）
            res_init = res_init.permute(0, 2, 1) # res: [B, N, Target length]   (32,336,7)_ (32,7,336)
            # 跳进backbone
            res = self.model_res(res_init) # res: [B, N, Target length]  patch TST backbone     (32,7,336)_(32,7,96)   `self.model_res` 就是`PatchTST_backbone` ，是整个模型最重的部分。它内部会：
            #1. 把每个变量的 336 长度序列切成多个 patch（小段）；2. 给 patch 加位置编码；3. 过几层 Transformer encoder（注意力捕捉 patch 间的关系）；4. flatten 后用 Linear 把 patch 序列投影成 96 个预测点。
            # res = self.TSMixer(res)

            # trend   直接把 32 维身份证拼上再压回 1 维，相当于让模型学习"每个变量该用什么权重融合自己的数值和身份证信息"。残差连接保证原始趋势信息不丢失。**************是否自己写的，很难自己写出！！
            trend_enc = self.revin_trend(trend_init, 'norm')# 1、归一化
            trend_emb = self.trend_attach(# `rend_attach` 是一个`nn.Linear(33, 1)` ：把 33 维压回 1 维 → (32, 336, 7, 1)；   `.squeeze(-1)` → (32, 336, 7)；
                torch.concat(
                    [trend_enc.unsqueeze(-1), self.trend_emb.expand(trend_enc.shape[0], trend_enc.shape[1], *self.trend_emb.shape)],#`trend_enc.unsqueeze(-1)` → (32, 336, 7, 1 )：给每个时间点每个变量的值加一个维度；
                    dim=-1  # `self.trend_emb` 是 (7, 32)，expand 后 → (32, 336, 7, 32 )：每个变量的 32 维身份证；  concat 后 → (32, 336, 7, 33 )：每个位置变成"1个数值 + 32维身份证"。
                )
            ).squeeze(-1)+trend_enc# 2 变量身份证压缩+残差;   
            trend_out = self.trend(trend_emb.permute(0, 2, 1)) # (B,N,T)；  3、MLP 预测        _ (32,7,336)把变量放中间，时间放最后    ； self.trend3层LINEAR  ：336——16——16——96
            trend_out=trend_out.permute(0, 2, 1) # (B,T,N)   ；4 转置  （32，7，96）——（32，96.7）
            # # trend_out = self.trend(trend_enc.permute(0, 2, 1)).permute(0, 2, 1)
            trend = self.revin_trend(trend_out, 'denorm')# 5、反归一化
            trend = trend.permute(0, 2, 1) # trend: [B, N, Target length]    # 6 转置准备相加    （32，96，7）——（32，7，96）  
            #趋势分支 = 归一化 → 用 trend_attach 把变量身份证融合进数值 → 3 层 MLP 预测 → 反归一化 → 转置准备相加。
            # trend = self.TSMixer(trend) # 此时的CCM作用于trend特征分析完毕后。

            x = res + trend # x: [B, N, Target length]
            # x = self.TSMixer(x) # 此时的CCM作用于时间特征学习完毕之后；

            x = x.permute(0, 2, 1)  # x: [Batch, Target length, Channel]
            '''trend no vid'''
            # trend_out = self.trend(trend_enc.permute(0, 2, 1))
            # # # 此时的CCM作用于trend特征分析完毕后。
            # # trend = self.TSMixer(trend_out)
            # trend_out = trend_out.permute(0, 2, 1)
            # trend = self.revin_trend(trend_out, 'denorm')
            # trend = trend.permute(0, 2, 1) # trend: [B, N, Target length]

            # x = res + trend # x: [B, N, Target length]
            # # x = self.TSMixer(x) # 此时的CCM作用于时间特征学习完毕之后；

            # x = x.permute(0, 2, 1)  # x: [Batch, Target length, Channel]

        else:
            ''' all seasonal '''
            # x = x.permute(0,2,1)    # x: [Batch, Channel, Target length]
            # res = self.model_res(x)
            # # x = self.TSMixer(x) # 虽然默认就是使用时序分解的，我debug的时候也是走的时序分解那部分分支，但这里还是加一段；
            # res = res.permute(0,2,1)    # x: [Batch, Target length, Channel]

            # ''' all trend '''
            # x = x.permute(0,2,1) 
            # trend_enc = self.revin_trend(x, 'norm')
            # trend_emb = self.trend_attach(
            #     torch.concat(
            #         [trend_enc.unsqueeze(-1), self.trend_emb.expand(trend_enc.shape[0], trend_enc.shape[1], *self.trend_emb.shape)],
            #         dim=-1
            #     )
            # ).squeeze(-1)+trend_enc
            # trend_out = self.trend(trend_emb.permute(0, 2, 1)) # (B,N,T)
            # trend_out=trend_out.permute(0, 2, 1) # (B,T,N)
            # # # trend_out = self.trend(trend_enc.permute(0, 2, 1)).permute(0, 2, 1)
            # trend = self.revin_trend(trend_out, 'denorm')

            # y = res + trend
            # x = y
        # # 这里再反归一回来。
        # x = self.revin_trend(x, 'denorm')
        return x