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
        c_in = configs.enc_in
        # 变量id嵌入参数，这是用nn.Parameter定义的，是一个可学习的参数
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




        # model
        # 把数据分成趋势和周期模式两个部分。
        self.decomposition = decomposition
        if self.decomposition:
            if Md == 1:
                self.decomp_module = series_decomp_multi(decomp_kernel)
            else:
                self.decomp_module = series_decomp(kernel_size)
            self.model_res = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len1=patch_len1, patch_len2=patch_len2, patch_len3=patch_len3, stride1=stride1, stride2=stride2, stride3 = stride3,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var, 
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, output_attention1=output_attention1, d_model1=d_model1, factor1=factor1, dropout1=dropout1, n_heads1=n_heads1, d_ff1=d_ff1, activation1=activation1, e_layers1=e_layers1, hidden_layer=hidden_layer,**kwargs)

            self.trend = nn.Sequential(
                nn.Linear(configs.seq_len, configs.d_model),
                nn.ReLU(),
                nn.Linear(configs.d_model, configs.d_model),
                nn.ReLU(),
                nn.Linear(configs.d_model, configs.pred_len)
            )
            self.trend_attach = nn.Linear(33,1)
            
    
    
    def forward(self, x):           # x: [Batch, Input length, Channel]

        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init = res_init.permute(0, 2, 1) # res: [B, N, Target length]
            res = self.model_res(res_init) # res: [B, N, Target length]
            # res = self.TSMixer(res)

            # trend
            trend_enc = self.revin_trend(trend_init, 'norm')
            trend_emb = self.trend_attach(
                torch.concat(
                    [trend_enc.unsqueeze(-1), self.trend_emb.expand(trend_enc.shape[0], trend_enc.shape[1], *self.trend_emb.shape)],
                    dim=-1
                )
            ).squeeze(-1)+trend_enc
            trend_out = self.trend(trend_emb.permute(0, 2, 1)) # (B,N,T)
            trend_out=trend_out.permute(0, 2, 1) # (B,T,N)
            # # trend_out = self.trend(trend_enc.permute(0, 2, 1)).permute(0, 2, 1)
            trend = self.revin_trend(trend_out, 'denorm')
            trend = trend.permute(0, 2, 1) # trend: [B, N, Target length]
            # trend = self.TSMixer(trend) # 此时的CCM作用于trend特征分析完毕后。

            x = res + trend # x: [B, N, Target length]
            # x = self.TSMixer(x) # 此时的CCM作用于时间特征学习完毕之后；

            x = x.permute(0, 2, 1)  # x: [Batch, Target length, Channel]

        else:
            x = x.permute(0,2,1)    # x: [Batch, Channel, Target length]
            x = self.model(x)
            # x = self.TSMixer(x) # 虽然默认就是使用时序分解的，我debug的时候也是走的时序分解那部分分支，但这里还是加一段；
            x = x.permute(0,2,1)    # x: [Batch, Target length, Channel]
        
        return x