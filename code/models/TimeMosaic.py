"""TimeMosaic (2026 baseline) — adaptive multi-granularity patching + segment decoding.

Port of the official implementation (https://github.com/BenchCouncil/TimeMosaic)
into this benchmark's interface.  Only interface-level changes:

* `nn.Module.training` is not shadowed by the config flag (renamed `is_train`),
  otherwise `.eval()` would silently flip the model's behaviour.
* `forward` returns the forecast tensor only, and accepts `x_mark` because the
  official model uses it in the CD / CDP / CDA / CI+ channel modes.

All hyper-parameters come from the official `run.py` / `*.sh` scripts:
`--patch_len_list`, `--channel`, `--pre96/192/336/720`, `--num_latent_token`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Transformer_EncDec import Encoder
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from layers.RevIN import RevIN


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1,
                 activation="relu", num_latent_token=0):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.num_latent_token = num_latent_token

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        q = self.mask_last_tokens(x)
        new_x, attn = self.attention(q, x, x, attn_mask)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn

    def mask_last_tokens(self, x):
        if self.num_latent_token > 0:
            x = x.clone()
            x[:, :self.num_latent_token, :] = 0
        return x


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class AdaptivePatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len_list, mode='fixed', dropout=0.0,
                 seq_len=96, in_channels=1, training=True):
        super().__init__()
        self.patch_len_list = patch_len_list
        self.mode = mode
        self.max_patch_len = max(patch_len_list)
        self.min_patch_len = min(patch_len_list)
        self.region_num = seq_len // self.max_patch_len
        self.d_model = d_model
        self.in_channels = in_channels
        self.is_train = training

        self.register_buffer('target_ratio', torch.ones(len(patch_len_list)) / len(patch_len_list))

        self.region_cls = nn.Sequential(
            nn.Linear(self.max_patch_len, 64),
            nn.ReLU(),
            nn.Linear(64, len(patch_len_list)),
        )
        self.embeddings = nn.ModuleList([
            nn.Linear(patch_len, d_model, bias=False) for patch_len in patch_len_list
        ])
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                       # x: [B, C, L]
        B, C, L = x.shape
        assert L == self.region_num * self.max_patch_len, \
            f"Expected seq_len={self.region_num * self.max_patch_len}, but got {L}"

        x = x.reshape(B * C, self.region_num, self.max_patch_len)
        all_patches, cls_pred_list, cls_soft_list = [], [], []

        for region_idx in range(self.region_num):
            region = x[:, region_idx, :]
            cls_logits = self.region_cls(region)

            if self.is_train:
                cls_soft = F.gumbel_softmax(cls_logits, tau=0.5, hard=True, dim=-1)
            else:
                cls_pred = torch.argmax(cls_logits, dim=-1)
                cls_soft = F.one_hot(cls_pred, num_classes=len(self.patch_len_list)).float()

            cls_soft_list.append(cls_soft)
            cls_pred_list.append(cls_soft.argmax(dim=-1))

            patch_emb_list = []
            for idx, patch_len in enumerate(self.patch_len_list):
                patches = region.unfold(-1, patch_len, patch_len)
                if self.mode == 'fixed':
                    target_patch_num = self.max_patch_len // self.min_patch_len
                    repeat = target_patch_num - patches.size(1)
                    if repeat > 0:
                        patches = patches.repeat_interleave(repeat + 1, dim=1)[:, :target_patch_num, :]
                patch_emb_list.append(self.embeddings[idx](patches))

            patch_emb_stack = torch.stack(patch_emb_list, dim=0)
            cls_soft_trans = cls_soft.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)
            all_patches.append((patch_emb_stack * cls_soft_trans).sum(dim=0))

        x_patch = torch.cat(all_patches, dim=1)
        x_patch = x_patch + self.position_embedding(x_patch)
        x_patch = self.dropout(x_patch)

        all_cls_pred = torch.cat(cls_pred_list, dim=0)
        self.latest_cls_soft = torch.cat(cls_soft_list, dim=0)
        return x_patch, C, all_cls_pred


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        return self.dropout(self.linear(self.flatten(x)))


class Model(nn.Module):
    def __init__(self, configs, patch_len=16, stride=8):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.is_train = configs.is_training

        plist = configs.patch_len_list
        self.patch_len_list = eval(plist) if isinstance(plist, str) else list(plist)
        self.patch_len_list = sorted(self.patch_len_list)

        # official: per-horizon segment length (--pre96/--pre192/--pre336/--pre720)
        seg_fallback = int(getattr(configs, 'segment', 16))
        seg_map = {
            96: int(getattr(configs, 'pre96', seg_fallback)),
            192: int(getattr(configs, 'pre192', seg_fallback)),
            336: int(getattr(configs, 'pre336', seg_fallback)),
            720: int(getattr(configs, 'pre720', seg_fallback)),
        }
        self.seg_len = seg_map.get(configs.pred_len, int(getattr(configs, 'pre12', 12)))
        self.num_segs = self.pred_len // self.seg_len
        self.channel = getattr(configs, 'channel', 'CI')

        self.patch_embedding = AdaptivePatchEmbedding(
            d_model=configs.d_model,
            patch_len_list=self.patch_len_list,
            mode='fixed',
            dropout=configs.dropout,
            seq_len=configs.seq_len,
            in_channels=configs.enc_in,
            training=configs.is_training,
        )

        self.num_latent_token = configs.num_latent_token
        self.prompt_embeddings = nn.Embedding(self.num_latent_token * self.num_segs, self.d_model)
        nn.init.xavier_uniform_(self.prompt_embeddings.weight)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor,
                                      attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2)),
        )

        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                    configs.embed, configs.freq, configs.dropout)

        self.head_nf = configs.d_model * int((configs.seq_len - patch_len) / stride + 2)
        self.patch_num = int((configs.seq_len - patch_len) / stride + 2)

        self.heads = nn.ModuleList([
            FlattenHead(configs.enc_in, self.head_nf, self.seg_len, head_dropout=configs.dropout)
            for _ in range(self.num_segs)
        ])

        self.revin = False
        self.revin_layer = RevIN(configs.enc_in, affine=True, subtract_last=False)

        self.mask_ratio = getattr(configs, 'mask_ratio', 0)
        self.mask_ratio_patch = getattr(configs, 'mask_ratio_patch', 0)
        self.mask_reconstruct_head = None
        if self.mask_ratio > 0:
            self.mask_ratio_patch = 0
            self.mask_reconstruct_head = FlattenHead(configs.enc_in, self.head_nf,
                                                     configs.seq_len, head_dropout=configs.dropout)
        elif self.mask_ratio_patch > 0:
            self.mask_ratio = 0

    def forecast(self, x_enc, x_mark_enc, mask=None):
        if self.revin:
            x_enc = self.revin_layer(x_enc, 'norm')
        else:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        if self.mask_ratio > 0 and self.training and mask is not None:
            x_enc[mask] = 0.0

        B, C = x_enc.shape[0], x_enc.shape[2]
        if self.channel == "CI":
            extra_token = self.enc_embedding(x_enc, None).view(-1, 1, self.d_model)
        elif self.channel == "CD":
            x_pool = x_enc.mean(dim=2)
            extra_token = self.enc_embedding(x_pool.unsqueeze(-1), None).mean(dim=1, keepdim=True)
            extra_token = extra_token.repeat_interleave(C, dim=0)
        elif self.channel == "CDP":
            x_pool = x_enc.mean(dim=2)
            channel_token = self.enc_embedding(x_pool.unsqueeze(-1), None).mean(dim=1, keepdim=True)
            channel_token = channel_token.repeat_interleave(C, dim=0)
            cal_tokens = self.enc_embedding(x_enc, x_mark_enc)[:, C:, :].repeat_interleave(C, dim=0)
            extra_token = torch.cat([channel_token, cal_tokens], dim=1)
        elif self.channel == "CDA":
            extra_token = self.enc_embedding(x_enc, x_mark_enc).repeat_interleave(C, dim=0)
        elif self.channel == "CI+":
            global_tokens = self.enc_embedding(x_enc, x_mark_enc)
            var_tokens = global_tokens[:, :C, :].reshape(-1, 1, self.d_model)
            cal_tokens = global_tokens[:, C:, :].repeat_interleave(C, dim=0)
            extra_token = torch.cat([var_tokens, cal_tokens], dim=1)
        else:
            raise ValueError('unknown channel mode: %s' % self.channel)

        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars, cls_pred = self.patch_embedding(x_enc)

        if self.mask_ratio > 0 and self.training:
            enc_mask = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
            dec_mask = self.mask_reconstruct_head(enc_mask.permute(0, 1, 3, 2)).permute(0, 2, 1)
        elif self.mask_ratio_patch > 0 and self.training and mask is not None:
            enc_out[mask] = 0.0
            dec_mask = None
        else:
            dec_mask = None

        enc_out = torch.cat([enc_out, extra_token], dim=1)

        seg_outputs = []
        for i in range(self.num_segs):
            prompt = self.prompt_embeddings.weight[
                i * self.num_latent_token:(i + 1) * self.num_latent_token]
            prompt = prompt.unsqueeze(0).expand(B * C, -1, -1)

            segment_out, _ = self.encoder(torch.cat([prompt, enc_out], dim=1))
            segment_out = segment_out[:, self.num_latent_token:self.num_latent_token + self.patch_num, :]
            segment_out = torch.reshape(segment_out, (B, C, self.d_model, self.patch_num))
            seg_outputs.append(self.heads[i](segment_out))

        dec_out = torch.cat(seg_outputs, dim=2).permute(0, 2, 1)

        if self.revin:
            dec_out = self.revin_layer(dec_out, 'denorm')
        else:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out, cls_pred, dec_mask

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        dec_out, cls_pred, dec_mask = self.forecast(x_enc, x_mark_enc, mask)
        return dec_out[:, -self.pred_len:, :]
