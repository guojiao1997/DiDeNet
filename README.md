# DiDeNet — code and datasets

Code and the exact dataset copies used in the long-term time series
forecasting paper. The model is called **DiDeNet** in the paper; `MPCformer`
is its internal identifier in the code, experiment scripts and result tables.

**Model name and reproduction:** the registered model identifier is
`--model DiDeNet` (see `code/exp/exp_main.py`), which loads
`code/models/DiDeNet.py` — the implementation used for every reported result.
`MPCformer` was the internal name of the same model during development and is
kept as a compatibility alias in the model registry and in
`code/models/MPCformer.py`, so the historical experiment scripts, the
`MPCformer_*` variant modules and result directories still work. Variant
module names (`MPCformer_v5`, `MPCformer_freq`, ...) and server-side result
directory names are internal labels and are not renamed.

## Repository contents

| Path | Contents |
| --- | --- |
| `*.gz` (root) | 12 gzip-compressed benchmark datasets (77 MiB total) |
| `CHECKSUMS_GZ.sha256` | checksums of the archives |
| `CHECKSUMS.sha256` | checksums of the restored raw files |
| `SOURCES.md` | original sources and citation of each dataset |
| `code/` | DiDeNet implementation, training entry point, scripts, plotting utilities (`code/README.md` has full usage) |
| `code/comparison/` | result tables used in the paper |
| `REPRODUCE.md` | step-by-step reproduction instructions |
| `LICENSE`, `CITATION.cff` | MIT licence and citation metadata |

## Data availability

**These are third-party public datasets, not data collected by the authors.**
This repository mirrors the exact copies used for the paper so the results can
be reproduced. Please cite the original sources listed in `SOURCES.md` and
check their licence terms before redistributing or reusing them.

```bash
git clone https://github.com/guojiao1997/DiDeNet.git
cd DiDeNet

sha256sum -c CHECKSUMS_GZ.sha256   # verify the downloaded archives
gzip -dk *.gz                      # decompress, keeping the .gz files
sha256sum -c CHECKSUMS.sha256     # verify the restored raw files
```

The commands above work in Git Bash on Windows. In PowerShell, use 7-Zip or
`git bash -c "gzip -dk *.gz"`; verification can be done with `Get-FileHash`.
See `REPRODUCE.md` for where to place the restored files before training.

The 12 raw files total 477 MiB, and `solar_AL.txt` (172 MiB) and `traffic.csv`
(130 MiB) exceed GitHub's 100 MiB limit for ordinary git objects. To keep the
repository self-contained with no external storage and no Git LFS dependency,
each file is provided as a gzip archive (largest 29 MiB). Decompression
restores the original files byte for byte.

## Code availability

The implementation and the scripts reproducing the experiments are in
`code/`, released under the MIT licence (`LICENSE`), with third-party adapted
modules remaining under their original licences. Environment setup, run
commands and notes on server-specific paths are in `REPRODUCE.md`. The
baseline implementation follows Autoformer (Wu et al. 2021;
https://github.com/thuml/Autoformer).

## Dataset files

| Archive | Archive size | Restored file | Raw size | Benchmark |
| --- | ---: | --- | ---: | --- |
| solar_AL.txt.gz | 8.4 MiB | solar_AL.txt | 171.68 MiB | Solar-Energy (Alabama, 137 sites) |
| traffic.csv.gz | 29 MiB | traffic.csv | 130.16 MiB | Traffic (PeMS, 862 sensors) |
| electricity.csv.gz | 18 MiB | electricity.csv | 91.15 MiB | Electricity (321 clients) |
| ECL.csv.gz | 17 MiB | ECL.csv | 50.87 MiB | Electricity Consuming Load |
| ETTm1.csv.gz | 1.5 MiB | ETTm1.csv | 9.88 MiB | ETT minute-level, set 1 |
| ETTm2.csv.gz | 1.5 MiB | ETTm2.csv | 9.23 MiB | ETT minute-level, set 2 |
| weather.csv.gz | 2.2 MiB | weather.csv | 6.90 MiB | Weather (21 indicators, 10-min) |
| ETTh1.csv.gz | 404 KiB | ETTh1.csv | 2.47 MiB | ETT hourly, set 1 |
| ETTh2.csv.gz | 430 KiB | ETTh2.csv | 2.31 MiB | ETT hourly, set 2 |
| WTH.csv.gz | 363 KiB | WTH.csv | 2.01 MiB | Weather (hourly subset) |
| exchange_rate.csv.gz | 189 KiB | exchange_rate.csv | 0.61 MiB | Exchange rate (8 countries) |
| national_illness.csv.gz | 26 KiB | national_illness.csv | 0.06 MiB | ILI (CDC FluView) |

`electricity.csv` and `ECL.csv` are different-granularity/format versions of
the same UCI electricity data used across LTSF papers; confirm which one your
scripts load before citing it.
