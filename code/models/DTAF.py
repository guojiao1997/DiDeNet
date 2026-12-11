"""DTAF (AAAI'26) — Temporal Stabilization + Frequency Differencing.

Port of the official implementation
(https://github.com/decisionintelligence/DTAF,
`ts_benchmark/baselines/dtaf`) into this benchmark's interface.

Only interface-level changes:

* the two debug `torch.save(...)` calls inside `TFS.forward` were removed
  (they wrote GPU tensors to disk on every forward pass);
* the model now reads its hyper-parameters from an argparse Namespace with
  `dtaf_*` prefixes, so this repository's existing arguments are untouched;
* `forward` returns the forecast tensor only `[B, pred_len, C]`.

Official defaults come from `DEFAULT_TRANSFORMER_BASED_HYPER_PARAMS` and the
per-dataset / per-horizon values in `scripts/DTAF/*.sh`.

Note: the reference code applies `frequency_attention` to both branches
(`H_t` and `H_f`); `temporal_attention` is defined but unused.  That behaviour
is kept unchanged on purpose.
"""
from types import SimpleNamespace

import torch
import torch.nn as nn

from layers.dtaf_layers.model import DTAF as _DTAF


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        heads = int(getattr(configs, 'dtaf_heads', 0)) or int(configs.n_heads)

        cfg = SimpleNamespace(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            patch_len=int(getattr(configs, 'patch_len', 16)),
            stride=int(getattr(configs, 'stride', 8)),
            d_model=configs.d_model,
            dropout=configs.dropout,
            e_layers=configs.e_layers,
            heads=heads,
            k=int(getattr(configs, 'dtaf_k', 1)),
            expert_num=int(getattr(configs, 'dtaf_expert_num', 2)),
            kan_div=int(getattr(configs, 'dtaf_kan_div', 4)),
            aggregated_norm=int(getattr(configs, 'dtaf_aggregated_norm', 1)),
            moving_avg=int(getattr(configs, 'moving_avg', 25)),
            enc_in=configs.enc_in,
            # ablation switches (default: full model)
            use_fwm=bool(int(getattr(configs, 'dtaf_use_fwm', 1))),
            use_moe=bool(int(getattr(configs, 'dtaf_use_moe', 1))),
        )
        self.model = _DTAF(cfg)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, y=None):
        # `y` is passed by this repository's training loop only; DTAF does not use it.
        out, _ = self.model(x_enc)
        return out[:, -self.pred_len:, :]
