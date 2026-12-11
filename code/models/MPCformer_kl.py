"""MPCformer + KL stationarity penalty on the seasonal component.

Zero extra parameters.  The only change is that `forward` also computes a
closed-form KL between adjacent patch distributions of the (per-component
normalised) seasonal component and exposes it as `self.aux_loss`; the training
loop adds `kl_weight * aux_loss` to the data loss.

Rationale: after decomposition the seasonal component should be stationary.
Whatever drift survives the decomposition is exactly what should be penalised.
The trend branch is left alone -- drift is its job.

models/MPCformer.py is NOT modified.
"""
import torch
import torch.nn as nn

from models.MPCformer import Model as _MPCformerBase


class Model(_MPCformerBase):
    def __init__(self, configs, **kwargs):
        super().__init__(configs, **kwargs)
        self.patch_len = int(getattr(configs, 'patch_len', 16))
        self.stride = int(getattr(configs, 'stride', 8))
        self.kl_target = str(getattr(configs, 'kl_target', 'input'))
        self.aux_loss = None

    def _kl_penalty(self, season):              # season: [B, L, C]
        x = season.permute(0, 2, 1)             # [B, C, L]
        # per-component normalisation (same statistics a component-wise RevIN uses)
        mu0 = x.mean(dim=-1, keepdim=True)
        sd0 = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
        x = (x - mu0) / sd0

        if x.shape[-1] < self.patch_len + self.stride:
            return x.new_zeros(())
        patches = x.unfold(-1, self.patch_len, self.stride)   # [B, C, N, P]
        mu = patches.mean(dim=-1)                             # [B, C, N]
        sigma = patches.var(dim=-1).clamp_min(1e-8).sqrt()    # [B, C, N]

        s_prev, s_next = sigma[..., :-1], sigma[..., 1:]
        m_prev, m_next = mu[..., :-1], mu[..., 1:]
        kl = (torch.log(s_next) - torch.log(s_prev)
              + (s_prev ** 2 + (m_prev - m_next) ** 2) / (2 * s_next ** 2) - 0.5)
        return kl.mean()

    def forward(self, x):                       # x: [B, L, C]
        res_init, trend_init = self.decomp_module(x)

        # --- seasonal branch (unchanged) ---
        res = self.model_res(res_init.permute(0, 2, 1))       # [B, C, pred]

        # --- trend branch (unchanged) ---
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

        # --- stationarity penalty on the seasonal component only ---
        # 'input' : analytic seasonal component (fixed decomposition -> zero grad)
        # 'pred'  : the *learned* seasonal forecast, so the penalty can actually
        #           shape the network (this is the meaningful variant)
        if self.kl_target == 'pred':
            self.aux_loss = self._kl_penalty(res.permute(0, 2, 1))
        else:
            self.aux_loss = self._kl_penalty(res_init)

        x = res + trend
        return x.permute(0, 2, 1)
