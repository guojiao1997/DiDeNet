"""GTR (2026 baseline) — Global Temporal Representation.

Faithful port of the official implementation
(https://github.com/macovaseas/GTR) into this benchmark's model interface.

Deviation from the official script (documented for the paper):
the official GTR receives `cycle_index` from its own data pipeline, i.e. the
phase of each sample inside the dominant period.  This benchmark's DataLoader
only exposes `x_mark`, so the phase is recovered from the time stamp:
    day_fraction = (hour + minute/60) / 24
    cycle_index  = floor(day_fraction * cycle) % cycle
For hourly data with cycle=24 this is exactly hour-of-day.
When `x_mark` is unavailable the phase degrades to 0 (shared query template).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GTRBlock(nn.Module):
    def __init__(self, d_series, c, CI=False, period_len=24):
        super(GTRBlock, self).__init__()
        self.agg = False
        self.period_len = period_len
        self.c = c
        self.linear = nn.Linear(d_series, d_series)
        self.CI = CI
        if self.CI:
            self.ds_convs = nn.ModuleList(
                [nn.Conv2d(in_channels=1, out_channels=1,
                           kernel_size=(2, 1 + 2 * (self.period_len // 2)),
                           stride=1, padding=(0, self.period_len // 2),
                           padding_mode="zeros", bias=False)
                 for _ in range(self.c)]
            )
        else:
            self.conv2d = nn.Conv2d(in_channels=1, out_channels=1,
                                    kernel_size=(2, 1 + 2 * (self.period_len // 2)),
                                    stride=1, padding=(0, self.period_len // 2),
                                    padding_mode="zeros", bias=False)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x, q):
        _, C, S = x.shape
        global_query = self.linear(q)                      # (B, C, S)

        if self.agg:
            weight = F.softmax(global_query, dim=1)
            global_query = torch.sum(global_query * weight, dim=1, keepdim=True)
            global_query = global_query.repeat(1, C, 1)

        out = torch.stack([x, global_query], dim=2)         # (B, C, 2, S)

        if self.CI:
            conv_outs = [self.ds_convs[i](out[:, i, :, :].unsqueeze(1))
                         for i in range(self.c)]
            conv_out = torch.cat(conv_outs, dim=1)          # (B, C, 1, S)
            conv_out = conv_out.squeeze(2)
        else:
            out = out.reshape(-1, 1, 2, S)
            conv_out = self.conv2d(out)
            conv_out = conv_out.reshape(-1, C, S)

        return self.dropout(conv_out)


def _cycle_index(x_mark, cycle, device):
    """Recover the phase inside the dominant period from time stamps."""
    if x_mark is None or cycle <= 1:
        return torch.zeros(x_mark.size(0), dtype=torch.long, device=device) \
            if x_mark is not None else None

    first = x_mark[:, 0, :]                  # first step of the input window
    f = first.size(-1)
    hour = (first[:, 0] + 0.5) * 23.0        # HourOfDay occupies column 0
    minute = torch.zeros_like(hour)
    if f >= 5:                                # minutely frequency adds MinuteOfHour at col 0
        minute = (first[:, 0] + 0.5) * 59.0
        hour = (first[:, 1] + 0.5) * 23.0
    day_frac = torch.clamp((hour + minute / 60.0) / 24.0, 0.0, 1.0 - 1e-6)
    idx = torch.floor(day_frac * cycle).long() % cycle
    return idx


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle = int(getattr(configs, 'cycle', 24))

        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = bool(getattr(configs, 'use_revin', 1))
        self.individual = bool(getattr(configs, 'individual', 0))

        self.Q = nn.Parameter(torch.zeros(self.cycle, self.enc_in), requires_grad=True)
        self.GTR = GTRBlock(d_series=self.seq_len, c=self.enc_in,
                            CI=self.individual, period_len=self.cycle)
        self.input_proj = nn.Linear(self.seq_len, self.d_model)

        self.model = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len),
        )

    def forward(self, x, x_mark=None, *args, **kwargs):
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        x_input = x.permute(0, 2, 1)                       # (B, C, S)

        gather_index = _cycle_index(x_mark, self.cycle, x.device)
        if gather_index is None:
            gather_index = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        gather_index = (gather_index.view(-1, 1) +
                        torch.arange(self.seq_len, device=x.device).view(1, -1)) % self.cycle
        query_input = self.Q[gather_index].permute(0, 2, 1)  # (B, C, S)

        global_information = self.GTR(x_input, query_input)

        input_proj = self.input_proj(x_input + global_information)
        hidden = self.model(input_proj)
        output = self.output_proj(hidden + input_proj).permute(0, 2, 1)

        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean
        return output
