#!/usr/bin/env python
"""Build the lookback-96 comparison table: original vs v6 (vs v7 where it differs)."""
import os
import re

ROOT = '/mnt/ha/bd2/4.MPCformer'
BASE = os.path.join(ROOT, 'logsnew96', 'LongForecasting')
SWEEP = os.path.join(ROOT, 'logs_sweep96')
GATE = {'v6': os.path.join(ROOT, 'logs_v6_lb96_tst', 'LongForecasting', 'Elec_lb96_v6_tst.log'),
        'v7': os.path.join(ROOT, 'logs_v7_lb96_tst', 'LongForecasting', 'Elec_lb96_v7_tst.log')}

DS = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'weather', 'Electricity',
      'solar_energy', 'traffic']
PL = [96, 192, 336, 720]


def score(path):
    if not os.path.exists(path):
        return None
    txt = open(path, errors='ignore').read()
    m = re.findall(r'mse:([0-9.]+),\s*mae:([0-9.]+)', txt)
    if not m:
        return None
    return float(m[-1][0]), float(m[-1][1])


def fmt(x):
    return '—' if x is None else '%.4f' % x


def delta(v, b):
    if v is None or b is None:
        return '—'
    d = (v - b) / b * 100.0
    return ('%+.1f%%' % d) + (' ★' if d < 0 else '')


def main():
    out = ['# Lookback 96 comparison (mse / mae)', '',
           '★ = better than original', '']
    for ds in DS:
        rows = []
        any_row = False
        for pl in PL:
            base = score(os.path.join(BASE, 'MPCformer_%s_96_%d.log' % (ds, pl)))
            if pl == 96 and ds == 'Electricity':
                v6 = score(GATE['v6'])
                v7 = score(GATE['v7'])
            else:
                v6 = score(os.path.join(SWEEP, 'v6', '%s_96_%d.log' % (ds, pl)))
                v7 = score(os.path.join(SWEEP, 'v7', '%s_96_%d.log' % (ds, pl)))
            if base is None and v6 is None and v7 is None:
                continue
            any_row = True
            rows.append('| %d | %s / %s | %s / %s | %s | %s / %s | %s |' % (
                pl,
                fmt(base[0]) if base else '—', fmt(base[1]) if base else '—',
                fmt(v6[0]) if v6 else '—', fmt(v6[1]) if v6 else '—',
                delta(v6[0] if v6 else None, base[0] if base else None),
                fmt(v7[0]) if v7 else '—', fmt(v7[1]) if v7 else '—',
                delta(v7[0] if v7 else None, base[0] if base else None)))
        if any_row:
            out += ['## %s' % ds, '',
                    '| pred_len | 原版 mse/mae | v6 mse/mae | Δmse | v7 mse/mae | Δmse |',
                    '|---|---|---|---|---|---|'] + rows + ['']
    text = '\n'.join(out)
    dst = os.path.join(SWEEP, 'SUMMARY.md')
    with open(dst, 'w') as f:
        f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
