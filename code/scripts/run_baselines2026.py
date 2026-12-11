"""One-shot launcher for the 2026 baselines (GTR / TimeMosaic) quick comparison.

Guarded by an exclusive lock so that duplicate invocations of the launching
command cannot start a second set of training processes (which would interleave
two writers into the same log file).
"""
import fcntl
import os
import subprocess
import sys
import time

ROOT = '/mnt/ha/bd2/4.MPCformer'
PY = '/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python'
LOGDIR = os.path.join(ROOT, 'logs_baseline2026')

ETTH1 = dict(data='ETTh1', data_path='ETTh1.csv', freq='h', enc_in=7, cycle=24,
             n_heads=4, d_model=16, d_ff=128, dropout=0.3,
             lradj='type3', pct_start=0.3, patience=100)
ETTM1 = dict(data='ETTm1', data_path='ETTm1.csv', freq='t', enc_in=7, cycle=144,
             n_heads=16, d_model=128, d_ff=256, dropout=0.2,
             lradj='TST', pct_start=0.4, patience=20)

JOBS = [
    ('GTR', 'ETTh1', 0, ETTH1),
    ('GTR', 'ETTm1', 0, ETTM1),
    ('TimeMosaic', 'ETTh1', 1, ETTH1),
    ('TimeMosaic', 'ETTm1', 1, ETTM1),
]


def build(model, ds, cfg):
    argv = [PY, '-u', 'run_longExp.py',
            '--model', model, '--data', cfg['data'],
            '--data_path', cfg['data_path'], '--root_path', './dataset/',
            '--features', 'M', '--target', 'OT', '--freq', cfg['freq'],
            '--seq_len', '96', '--label_len', '48', '--pred_len', '96',
            '--enc_in', str(cfg['enc_in']), '--cycle', str(cfg['cycle']),
            '--n_heads', str(cfg['n_heads']), '--d_model', str(cfg['d_model']),
            '--d_ff', str(cfg['d_ff']), '--dropout', str(cfg['dropout']),
            '--e_layers', '3', '--batch_size', '128', '--learning_rate', '0.0001',
            '--train_epochs', '100', '--patience', str(cfg['patience']),
            '--lradj', cfg['lradj'], '--pct_start', str(cfg['pct_start']),
            '--loss', 'mse', '--is_training', '1', '--des', 'bl2026',
            '--use_gpu', 'True',
            '--model_id', '%s_96_96_%s' % (ds, model)]
    return argv


def main():
    import torch
    print('cuda_available=%s count=%s' % (torch.cuda.is_available(), torch.cuda.device_count()),
          flush=True)
    os.makedirs(LOGDIR, exist_ok=True)
    lock = open('/tmp/bl_once.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('another instance is already running, exit', flush=True)
        return

    procs = []
    for model, ds, gpu, cfg in JOBS:
        log = os.path.join(LOGDIR, '%s_%s_96_96.log' % (model, ds))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        fh = open(log, 'w')
        p = subprocess.Popen(build(model, ds, cfg), cwd=ROOT, env=env,
                             stdout=fh, stderr=subprocess.STDOUT)
        print('[gpu%d] %s %s pid=%d start %s'
              % (gpu, model, ds, p.pid, time.strftime('%H:%M:%S')), flush=True)
        procs.append((model, ds, p, fh))

    for model, ds, p, fh in procs:
        rc = p.wait()
        fh.close()
        print('%s %s rc=%d done %s' % (model, ds, rc, time.strftime('%H:%M:%S')), flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
