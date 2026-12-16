# Reproducing the experiments

## Repository layout

- Repository root: the 12 gzip-compressed benchmark datasets used in the
  paper, `CHECKSUMS.sha256` (restored files), `CHECKSUMS_GZ.sha256`
  (archives), `SOURCES.md` (original data sources), `LICENSE`, `CITATION.cff`.
- `code/`: the DiDeNet implementation, training entry point, experiment
  scripts and plotting utilities. `code/README.md` documents every argument
  and script in detail.
- `code/comparison/`: result tables used in the paper.

## 1. Restore the datasets

From the repository root:

```bash
git clone https://github.com/guojiao1997/DiDeNet.git
cd DiDeNet

sha256sum -c CHECKSUMS_GZ.sha256
gzip -dk *.gz
sha256sum -c CHECKSUMS.sha256

mkdir -p code/dataset
mv *.csv *.txt code/dataset/
```

`code/dataset/` is ignored by git; decompressed files stay local. Training
scripts default to `--root_path ./dataset/`, so run them from inside `code/`.

## 2. Environment

Python 3.10 with PyTorch 2.5.1 (CUDA 12.1), plus `numpy pandas scipy
matplotlib openpyxl`. On a fresh machine:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scipy matplotlib openpyxl
```

Use `np.inf` (not `np.Inf`) for NumPy 2.0 compatibility.

## 3. Run

```bash
cd code
python -u run_longExp.py \
    --is_training 1 \
    --root_path ./dataset/ --data_path ETTh1.csv \
    --model MPCformer --data ETTh1 --features M \
    --seq_len 336 --label_len 48 --pred_len 96 --enc_in 7 \
    --e_layers 2 --n_heads 8 --d_model 16 --d_ff 2048 \
    --train_epochs 100 --patience 10 \
    --batch_size 128 --learning_rate 0.0001 --des Exp
```

Experiment scripts for all benchmarks are under `code/scripts/`,
`code/scripts_solar/` and `code/comparison_experiments/scripts/`; see
`code/README.md` for the full parameter list.

## Notes

- Some scripts under `code/comparison_experiments/scripts/` and `code/scripts/`
  still contain paths from the original compute server
  (`/mnt/ha/bd2/4.MPCformer`, `/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python`).
  Replace them with your local paths before running.
- The model is called `DiDeNet` in the paper and `MPCformer` in the code,
  experiment scripts and result tables; these are the same method, not two
  models. The registered identifier is `--model MPCformer`
  (`code/exp/exp_main.py`), which loads `code/models/MPCformer.py` and is the
  implementation used for every reported result.
  `code/models/DiDeNet.py` carries the paper name and shares the same forward
  path for the decomposition setting used here, but it is not registered in
  the model registry; `--model DiDeNet` will raise a `KeyError`. Keep the
  `--model MPCformer` flag in the commands above unchanged.
- Third-party baseline code is not redistributed here: obtain DTAF from its
  original repository. Modules adapted from Autoformer, xPatch and DTAF under
  `code/layers/` and `code/models/` remain subject to their original licences;
  see `LICENSE`.
- The datasets are third-party public benchmarks. Cite the original sources
  listed in `SOURCES.md`, not this mirror.
