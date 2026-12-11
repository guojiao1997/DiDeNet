#!/usr/bin/env python
"""Multi-seed sweep for the paper's main model (MPCformer / DiDeNet).

For every (dataset, pred_len) it reads the reference run in
logsnew96/LongForecasting/MPCformer_<ds>_96_<pl>.log (seed 2021), copies its
exact hyper-parameters and re-runs the same configuration with a different
--random_seed.  That keeps the seed replicates byte-identical to the reported
single-run setting, so mean ± std is comparable with the paper table.

Usage:
    python scripts/seed_sweep_mpcformer.py --gpu 0 --seeds 2022
    python scripts/seed_sweep_mpcformer.py --gpu 1 --seeds 2023
    python scripts/seed_sweep_mpcformer.py --gpu 1 --seeds 2022 --datasets ETTh1 --dry_run
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep96_v10_driver import parse_namespace, gpu_free, SKIP, PY, ROOT, BASE_DIR

ORDER = []
for ds in ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2']:
    ORDER += [(ds, pl) for pl in [96, 192, 336, 720]]
ORDER += [('weather', pl) for pl in [96, 192, 336, 720]]
ORDER += [('solar_energy', pl) for pl in [96, 192, 336, 720]]
ORDER += [('Electricity', pl) for pl in [96, 192, 336, 720]]
ORDER += [('traffic', pl) for pl in [96, 192, 336, 720]]   # heaviest last


def build_argv(ns, ds, pl, ckpt, seed):
    argv = [PY, '-u', 'run_longExp.py']
    for k, v in ns.items():
        if k in SKIP or k == 'random_seed' or v is None or isinstance(v, (list, dict, bool)):
            continue
        argv += ['--' + k, str(v)]
    argv += [
        '--random_seed', str(seed),
        '--is_training', '1',
        '--seq_len', '96',
        '--pred_len', str(pl),
        '--model', 'MPCformer',
        '--model_id', '%s_96_%d_s%d' % (ds, pl, seed),
        '--checkpoints', ckpt,
        '--des', 'seed%d' % seed,
        '--loss', 'mse',
        '--itr', '1',
    ]
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--seeds', required=True, help='comma separated, e.g. 2022,2023')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    out_dir = os.path.join(ROOT, 'logs_seed')
    os.makedirs(out_dir, exist_ok=True)
    only = set(x.strip() for x in args.datasets.split(',') if x.strip())
    todo = [(ds, pl) for ds, pl in ORDER if not only or ds in only]

    total = 0
    for seed in seeds:
        ckpt = os.path.join(ROOT, 'checkpoints_seed', 's%d' % seed)
        os.makedirs(ckpt, exist_ok=True)
        jobs = []
        for ds, pl in todo:
            log = os.path.join(out_dir, 'MPCformer_s%d_%s_96_%d.log' % (seed, ds, pl))
            if os.path.exists(log):
                txt = open(log, errors='ignore').read()
                if 'mse:' in txt:
                    continue
            jobs.append((ds, pl, log))
        if not jobs:
            print('[gpu%d] seed %d: nothing to do' % (args.gpu, seed), flush=True)
            continue
        print('[gpu%d] seed %d: %d jobs queued' % (args.gpu, seed, len(jobs)), flush=True)
        ref = os.path.join(BASE_DIR, 'MPCformer_%s_96_96.log')
        for i, (ds, pl, log) in enumerate(jobs, 1):
            ref_log = os.path.join(BASE_DIR, 'MPCformer_%s_96_%d.log' % (ds, pl))
            ns = parse_namespace(ref_log)
            argv = build_argv(ns, ds, pl, ckpt, seed)
            if args.dry_run:
                print(' '.join(argv))
                continue
            if not gpu_free(args.gpu):
                print('[gpu%d] never freed, abort' % args.gpu, flush=True)
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
            print('[gpu%d] %s s=%d (%d/%d) start %s'
                  % (args.gpu, ds, seed, i, len(jobs), time.strftime('%H:%M:%S')),
                  flush=True)
            t0 = time.time()
            with open(log, 'w') as fh:
                rc = subprocess.call(argv, cwd=ROOT, env=env, stdout=fh,
                                     stderr=subprocess.STDOUT)
            print('[gpu%d] %s s=%d pl=%d rc=%d %.1fh'
                  % (args.gpu, ds, seed, pl, rc, (time.time() - t0) / 3600.0),
                  flush=True)
            total += 1
    print('[gpu%d] QUEUE DONE, %d runs' % (args.gpu, total), flush=True)


if __name__ == '__main__':
    main()
