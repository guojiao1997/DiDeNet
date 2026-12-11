"""MPCformer with shared (DTAF-style) normalisation: the input is normalised
once, everything happens in normalised space, and the forecast is de-normalised
at the very end.

Contrast with models/MPCformer.py, where the raw series is decomposed first and
each branch then applies its own RevIN statistics.  Since both the moving-average
decomposition and RevIN are linear, the *order* alone is a no-op; what actually
changes here is that the seasonal and trend branches share one set of statistics.

models/MPCformer.py is NOT modified.
"""
import torch
import torch.nn as nn

from models.MPCformer import Model as _MPCformerBase


class Model(_MPCformerBase):
    def __init__(self, configs, **kwargs):
        super().__init__(configs, **kwargs)

    def forward(self, x):                       # x: [B, L, C]
        if not self.decomposition:
            res = self.model_res(x.permute(0, 2, 1))
            return res.permute(0, 2, 1)

        # ---- shared normalisation, done once ----
        mean = x.mean(dim=1, keepdim=True)                    # [B, 1, C]
        std = x.std(dim=1, keepdim=True).clamp_min(1e-5)      # [B, 1, C]
        xn = (x - mean) / std

        res_init, trend_init = self.decomp_module(xn)

        # ---- seasonal branch (backbone keeps its own internal RevIN) ----
        res = self.model_res(res_init.permute(0, 2, 1))       # [B, C, pred]

        # ---- trend branch, no extra normalisation / de-normalisation ----
        trend_emb = self.trend_attach(
            torch.concat(
                [trend_init.unsqueeze(-1),
                 self.trend_emb.expand(trend_init.shape[0], trend_init.shape[1], *self.trend_emb.shape)],
                dim=-1,
            )
        ).squeeze(-1) + trend_init
        # self.trend maps [B, C, L] -> [B, C, pred]; no RevIN round-trip here
        trend_out = self.trend(trend_emb.permute(0, 2, 1))     # [B, C, pred]

        # ---- fuse in normalised space, de-normalise once ----
        out = res + trend_out
        out = out * std.permute(0, 2, 1) + mean.permute(0, 2, 1)
        return out.permute(0, 2, 1)
