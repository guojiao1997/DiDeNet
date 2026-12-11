#!/usr/bin/env python
"""Sequential lookback-96 sweep driver for MPCformer_v9 / MPCformer_v10.

For every (dataset, pred_len) it reads the ORIGINAL baseline log
(logsnew96/LongForecasting/MPCformer_<ds>_96_<pl>.log), extracts the exact
hyper-parameters used there, and re-runs the same config with the model
swapped to v9/v10.  That guarantees per-dataset alignment with the paper
baseline instead of hand-copied numbers.

Usage:
    python scripts/sweep96_v10_driver.py --gpu 1 --model v10
    python scripts/sweep96_v10_driver.py --gpu 1 --model v10 --datasets traffic
"""
import argparse
import ast
import os
import subprocess
import sys
import time

ROOT = '/mnt/ha/bd2/4.MPCformer'
PY = '/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python'
BASE_DIR = os.path.join(ROOT, 'logsnew96', 'LongForecasting')

# (log dataset name, job order) -- ordered cheapest / highest value first
ORDER = []
for ds in ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2']:
    ORDER += [(ds, pl) for pl in [96, 192, 336, 720]]
ORDER += [('weather', pl) for pl in [96, 192, 336, 720]]
ORDER += [('Electricity', pl) for pl in [96, 192, 336, 720]]
ORDER += [('solar_energy', pl) for pl in [96, 192, 336, 720]]
ORDER += [('traffic', pl) for pl in [96, 192, 336, 720]]

# keys we must not forward (overridden below or meaningless here)
SKIP = {'model', 'model_id', 'checkpoints', 'des', 'itr', 'is_training',
        'gpu', 'gpu_type', 'use_gpu', 'seq_len', 'pred_len', 'loss',
        'output_folder'}


def parse_namespace(log_path):
    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            if 'Namespace(' in line:
                body = line[line.index('Namespace(') + len('Namespace('):]
                body = body[:body.rindex(')')]
                break
        else:
            raise RuntimeError('no Namespace in %s' % log_path)
    parts, depth, cur = [], 0, ''
    for ch in body:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur)
            cur = ''
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    out = {}
    for p in parts:
        if '=' not in p:
            continue
        k, v = p.split('=', 1)
        k, v = k.strip(), v.strip()
        if v == 'None':
            out[k] = None
            continue
        try:
            out[k] = ast.literal_eval(v)
        except Exception:
            out[k] = v.strip("'\"")
    return out


def gpu_free(index, limit_mib=20000, tries=10000, gap=30):
    for _ in range(tries):
        try:
            out = subprocess.check_output(
                ['nvidia-smi', '--id=%d' % index,
                 '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                text=True).strip()
            if int(out) < limit_mib:
                return True
        except Exception:
            pass
        time.sleep(gap)
    return False


def build_argv(ns, model, ds, pl, ckpt, log_path, seed):
    argv = [PY, '-u', 'run_longExp.py']
    for k, v in ns.items():
        if k in SKIP or v is None or isinstance(v, (list, dict)):
            continue
        if isinstance(v, bool):
            continue
        argv += ['--' + k, str(v)]
    argv += [
        '--random_seed', str(seed),
        '--is_training', '1',
        '--seq_len', '96',
        '--pred_len', str(pl),
        '--model', 'MPCformer_' + model,
        '--model_id', '%s_96_%d_%s' % (ds, pl, model),
        '--checkpoints', ckpt,
        '--des', 'Exp',
        '--loss', 'mse',
        '--channel_mix', '1',
        '--itr', '1',
    ]
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--model', required=True, choices=['v9', 'v10'])
    ap.add_argument('--seed', type=int, default=2021)
    ap.add_argument('--datasets', default='',
                    help='comma separated subset, e.g. Electricity,solar_energy')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, 'logs_sweep96', args.model)
    ckpt = os.path.join(ROOT, 'checkpoints_sweep96_%s' % args.model)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt, exist_ok=True)

    only = set(x.strip() for x in args.datasets.split(',') if x.strip())
    todo = []
    for ds, pl in ORDER:
        if only and ds not in only:
            continue
        log = os.path.join(out_dir, '%s_96_%d.log' % (ds, pl))
        if os.path.exists(log):
            if 'mse:' in open(log, errors='ignore').read():
                continue
            if time.time() - os.path.getmtime(log) < 1800:
                continue   # another job is still writing it
        todo.append((ds, pl, log))
    print('[gpu%d] %s: %d jobs queued' % (args.gpu, args.model, len(todo)),
          flush=True)

    if args.dry_run:
        ds, pl, log = todo[0]
        base = os.path.join(BASE_DIR, 'MPCformer_%s_96_%d.log' % (ds, pl))
        ns = parse_namespace(base)
        print(' '.join(build_argv(ns, args.model, ds, pl, ckpt, log, args.seed)))
        return

    if not gpu_free(args.gpu):
        print('[gpu%d] never freed, abort' % args.gpu, flush=True)
        return

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    for i, (ds, pl, log) in enumerate(todo, 1):
        base = os.path.join(BASE_DIR, 'MPCformer_%s_96_%d.log' % (ds, pl))
        if not os.path.exists(base):
            print('[skip] no baseline log %s' % base, flush=True)
            continue
        ns = parse_namespace(base)
        argv = build_argv(ns, args.model, ds, pl, ckpt, log, args.seed)
        print('[gpu%d] (%d/%d) %s pl=%d start %s'
              % (args.gpu, i, len(todo), ds, pl, time.strftime('%H:%M:%S')),
              flush=True)
        t0 = time.time()
        with open(log, 'w') as f:
            rc = subprocess.call(argv, cwd=ROOT, env=env, stdout=f,
                                 stderr=subprocess.STDOUT)
        print('[gpu%d] %s pl=%d rc=%d %.1fh'
              % (args.gpu, ds, pl, rc, (time.time() - t0) / 3600.0), flush=True)
    print('[gpu%d] %s QUEUE DONE' % (args.gpu, args.model), flush=True)


if __name__ == '__main__':
    sys.exit(main())
