# Dataset provenance

Each raw file `<name>` is distributed as a gzip archive `<name>.gz`; run
`gzip -dk <name>.gz` to restore it. The table below refers to the restored
filenames. `CHECKSUMS.sha256` verifies the restored files and
`CHECKSUMS_GZ.sha256` verifies the archives.

Every file in this directory is a publicly available third-party benchmark.
Re-hosting a copy here does **not** make it the authors' own dataset. The
paper must cite the original sources below and state that these are reused
public benchmarks.

Source attribution follows the conventions of the LTSF literature
(Autoformer / Informer / LSTNet). **Verify each entry against the exact URL you
downloaded from and check the redistribution licence before publication.**

| Local file | Benchmark | Commonly cited original source | Suggested citation |
| --- | --- | --- | --- |
| ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv | ETT (Electricity Transformer Temperature) | ETDataset, https://github.com/zhouhaoyi/ETDataset | Zhou et al. (2021) Informer, AAAI |
| electricity.csv, ECL.csv | Electricity / ECL (321 clients) | UCI Electricity Load Diagrams, processed and distributed by Autoformer (Google Drive) and https://github.com/laiguokun/multivariate-time-series-data | Wu et al. (2021) Autoformer, NeurIPS; Lai et al. (2018) LSTNet, SIGIR |
| exchange_rate.csv | Exchange (8 countries, daily) | LSTNet repository, https://github.com/laiguokun/multivariate-time-series-data | Lai et al. (2018) LSTNet, SIGIR |
| traffic.csv | Traffic (PeMS, 862 sensors, hourly) | Caltrans PeMS, processed and distributed by Autoformer | Wu et al. (2021) Autoformer, NeurIPS |
| solar_AL.txt | Solar-Energy, Alabama (137 sites, 10-min) | LSTNet repository, https://github.com/laiguokun/multivariate-time-series-data | Lai et al. (2018) LSTNet, SIGIR |
| weather.csv | Weather (21 indicators, 10-min, 2020) | Distributed by Autoformer (Max Planck Institute for Biogeochemistry weather station data) | Wu et al. (2021) Autoformer, NeurIPS |
| WTH.csv | Weather hourly subset | Distributed with Informer / Autoformer benchmark packages | Zhou et al. (2021) Informer, AAAI |
| national_illness.csv | ILI (influenza-like illness, weekly) | CDC FluView, https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html ; processed by Autoformer | Wu et al. (2021) Autoformer, NeurIPS |

## Reference entries (name-year style for Soft Computing)

Lai G, Chang WC, Yang Y, Liu H (2018) Modeling long- and short-term temporal
patterns with deep neural networks. In: SIGIR 2018, pp 95-104.

Wu H, Xu J, Wang J, Long M (2021) Autoformer: Decomposition transformers with
auto-correlation for long-term series forecasting. NeurIPS 34:22419-22430.

Zhou H, Zhang S, Peng J, Zhang S, Li J, Xiong H, Zhang W (2021) Informer:
Beyond efficient transformer for long sequence time-series forecasting.
AAAI 35(12):11106-11115.

## Compliance notes

- Autoformer's code repository is MIT licensed; the datasets it distributes are
  third-party data and their licences are separate from the code licence.
- Do not describe these files as "datasets generated during the current study".
- If any source forbids redistribution, remove that file from the public
  repository and replace it with a download script plus a checksum.
