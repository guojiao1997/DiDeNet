"""MPCformer + frequency branch (option C): seasonal branch keeps the original
two-branch MPCformer, and a third, lightweight spectral branch adds a
frequency-differencing correction to the forecast.

Design notes
------------
* The frequency branch reads the *seasonal residual* produced by the existing
  multi-kernel decomposition (`x - trend`), not the raw series: the raw series
  is dominated by low-frequency energy, which would swamp the spectral-shift
  signal we want.
* Fusion is a zero-initialised residual gate:
      out = res + trend + alpha * freq
  With `alpha = 0` the model is numerically identical to `models/MPCformer.py`
  at step 0, so any gain is attributable to the spectral term rather than to a
  re-balanced fusion.
* `models/MPCformer.py` is NOT modified; this file only subclasses it.
"""
from typing import Optional

import torch
import torch.nn as nn

from models.MPCformer import Model as _MPCformerBase


class FrequencyBranch(nn.Module):
    """Frequency Wave Modeling on the seasonal residual (DTAF-style, adapted).

    Per-variate patch embedding -> rFFT over the patch axis -> keep the top-k
    bins whose amplitude changes most between neighbouring frequencies ->
    iFFT -> lightweight projection -> horizon.
    """

    def __init__(self, seq_len, pred_len, patch_len=16, stride=8,
                 d_f=16, proj=8, k=2, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.k = k
        self.pad = nn.ReplicationPad1d((0, stride))
        self.embed = nn.Linear(patch_len, d_f, bias=False)
        self.proj = nn.Linear(d_f, proj)
        self.dropout = nn.Dropout(dropout)
        # number of patches produced by ReplicationPad1d + unfold
        self.n_patch = (seq_len + stride - patch_len) // stride + 1
        self.head = nn.Linear(proj * self.n_patch, pred_len)

    def forward(self, x):                       # x: [B, L, C]
        x = x.permute(0, 2, 1)                  # [B, C, L]
        x = self.pad(x)
        x = x.unfold(-1, self.patch_len, self.stride)      # [B, C, N, P]
        B, C, N, P = x.shape

        h = self.embed(x.reshape(B * C, N, P))  # [B*C, N, d_f]
        h = self.dropout(h)

        freq = torch.fft.rfft(h, dim=1)                     # [B*C, F, d_f]
        mag = torch.abs(freq)
        wave = torch.zeros_like(mag)
        # spectral drift: how much the amplitude jumps between adjacent bins
        wave[:, 1:, :] = torch.exp(mag[:, 1:, :] - mag[:, :-1, :])

        k = max(1, min(self.k, wave.shape[1] - 1))
        _, idx = torch.topk(wave, k, dim=1)
        mask = torch.zeros_like(freq, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        mask[:, 0, :] = True                                # keep DC

        filtered = torch.where(mask, freq, torch.zeros_like(freq))
        hf = torch.fft.irfft(filtered, n=N, dim=1)          # [B*C, N, d_f]

        hf = self.dropout(self.proj(hf))
        out = self.head(hf.flatten(1))                      # [B*C, pred]
        return out.reshape(B, C, -1)                        # [B, C, pred]


class Model(_MPCformerBase):
    def __init__(self, configs, **kwargs):
        super().__init__(configs, **kwargs)
        self.freq_branch = FrequencyBranch(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            patch_len=int(getattr(configs, 'patch_len', 16)),
            stride=int(getattr(configs, 'stride', 8)),
            k=int(getattr(configs, 'freq_k', 2)),
            dropout=configs.dropout,
        )
        # variant switch:
        #   base  : scalar gate, seasonal input, raw scale (first attempt)
        #   short : same as base but the gate is frozen at 0 (short-circuit control)
        #   A     : per-channel gate + output normalised by the channel scale
        #   B     : A + high-frequency input (seasonal minus its moving average)
        self.variant = str(getattr(configs, 'freq_variant', 'base'))
        per_channel = self.variant in ('A', 'B')
        n_alpha = configs.enc_in if per_channel else 1
        # zero-init gate: the model starts numerically identical to MPCformer
        self.alpha = nn.Parameter(torch.zeros(n_alpha))
        if self.variant == 'short':
            self.alpha.requires_grad_(False)
        self.scale_norm = per_channel
        self.use_hf_input = self.variant == 'B'
        self.avg_kernel = 25

    def _high_pass(self, x):                    # x: [B, L, C]
        pad = (self.avg_kernel - 1) // 2
        trend = nn.functional.avg_pool1d(
            nn.functional.pad(x.permute(0, 2, 1), (pad, pad), mode='replicate'),
            kernel_size=self.avg_kernel, stride=1,
        ).permute(0, 2, 1)
        return x - trend

    def forward(self, x):                       # x: [B, L, C]
        if not self.decomposition:
            res = self.model_res(x.permute(0, 2, 1))
            freq = self.freq_branch(x)
            return (res + self.alpha * freq).permute(0, 2, 1)

        res_init, trend_init = self.decomp_module(x)

        # --- original seasonal branch (PatchTST backbone) ---
        res = self.model_res(res_init.permute(0, 2, 1))     # [B, C, pred]

        # --- original trend branch (variable identity embedding) ---
        trend_enc = self.revin_trend(trend_init, 'norm')
        trend_emb = self.trend_attach(
            torch.concat(
                [trend_enc.unsqueeze(-1),
                 self.trend_emb.expand(trend_enc.shape[0], trend_enc.shape[1], *self.trend_emb.shape)],
                dim=-1,
            )
        ).squeeze(-1) + trend_enc
        trend_out = self.trend(trend_emb.permute(0, 2, 1)).permute(0, 2, 1)
        trend = self.revin_trend(trend_out, 'denorm').permute(0, 2, 1)

        # --- spectral branch ---
        freq_in = self._high_pass(res_init) if self.use_hf_input else res_init
        freq = self.freq_branch(freq_in)                    # [B, C, pred]
        if self.scale_norm:
            # standardise the branch output per channel over the batch, instead
            # of dividing by a per-sample std (near-constant channels explode)
            m = freq.mean(dim=0, keepdim=True)
            s = freq.std(dim=0, keepdim=True) + 1e-5
            freq = (freq - m) / s
        if self.alpha.numel() == 1:
            x = res + trend + self.alpha * freq
        else:
            x = res + trend + self.alpha.view(1, -1, 1) * freq
        return x.permute(0, 2, 1)

