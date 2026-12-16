# Long-term Forecasting: DiDeNet vs 2026 Baselines (seed 2021)

Unified protocol: `seq_len=96`, `pred_len ∈ {96,192,336,720}`, 8 datasets × 4 horizons = 32 cells. Bold = best in the row (lower is better).

## Per-cell results (MSE / MAE)

| Dataset | Horizon | DiDeNet MSE | DiDeNet MAE | TimeMosaic MSE | TimeMosaic MAE | DTAF MSE | DTAF MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3822 | 0.3926 | 0.3770 | 0.3954 | **0.3767** | **0.3852** |
| ETTh1 | 192 | 0.4430 | 0.4269 | 0.4260 | 0.4260 | **0.4242** | **0.4162** |
| ETTh1 | 336 | 0.4819 | 0.4399 | **0.4637** | 0.4475 | 0.4653 | **0.4333** |
| ETTh1 | 720 | 0.4782 | 0.4621 | 0.5082 | 0.4919 | **0.4740** | **0.4572** |
| ETTh1 | **mean** | 0.4463 | 0.4304 | 0.4438 | 0.4402 | **0.4351** | **0.4230** |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh2 | 96 | 0.2974 | 0.3419 | 0.3029 | 0.3489 | **0.2892** | **0.3327** |
| ETTh2 | 192 | **0.3675** | 0.3835 | 0.4007 | 0.4051 | 0.3683 | **0.3828** |
| ETTh2 | 336 | **0.3780** | **0.4026** | 0.4140 | 0.4265 | 0.4083 | 0.4184 |
| ETTh2 | 720 | 0.4176 | 0.4347 | 0.4274 | 0.4426 | **0.4088** | **0.4288** |
| ETTh2 | **mean** | **0.3651** | 0.3907 | 0.3862 | 0.4057 | 0.3686 | **0.3907** |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTm1 | 96 | 0.3138 | 0.3410 | 0.3268 | 0.3655 | **0.3092** | **0.3392** |
| ETTm1 | 192 | **0.3632** | **0.3677** | 0.3684 | 0.3846 | 0.3647 | 0.3703 |
| ETTm1 | 336 | **0.3904** | **0.3891** | 0.4008 | 0.4060 | 0.3912 | 0.3905 |
| ETTm1 | 720 | **0.4483** | **0.4265** | 0.4620 | 0.4409 | 0.4567 | 0.4280 |
| ETTm1 | **mean** | **0.3789** | **0.3811** | 0.3895 | 0.3992 | 0.3805 | 0.3820 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTm2 | 96 | **0.1724** | 0.2517 | 0.1800 | 0.2621 | 0.1740 | **0.2505** |
| ETTm2 | 192 | **0.2372** | **0.2949** | 0.2471 | 0.3069 | 0.2429 | 0.2980 |
| ETTm2 | 336 | **0.2985** | **0.3343** | 0.3064 | 0.3437 | 0.3054 | 0.3373 |
| ETTm2 | 720 | **0.3934** | **0.3906** | 0.4043 | 0.4010 | 0.4027 | 0.3942 |
| ETTm2 | **mean** | **0.2754** | **0.3179** | 0.2844 | 0.3284 | 0.2812 | 0.3200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weather | 96 | **0.1636** | **0.2006** | 0.1733 | 0.2136 | 0.1732 | 0.2054 |
| Weather | 192 | **0.2066** | **0.2429** | 0.2220 | 0.2561 | 0.2187 | 0.2487 |
| Weather | 336 | **0.2636** | **0.2858** | 0.2765 | 0.2959 | 0.2744 | 0.2890 |
| Weather | 720 | **0.3378** | **0.3347** | 0.3541 | 0.3480 | 0.3505 | 0.3397 |
| Weather | **mean** | **0.2429** | **0.2660** | 0.2565 | 0.2784 | 0.2542 | 0.2707 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Electricity | 96 | **0.1579** | **0.2483** | 0.1723 | 0.2703 | 0.1830 | 0.2565 |
| Electricity | 192 | **0.1693** | 0.2613 | 0.1823 | 0.2767 | 0.1818 | **0.2589** |
| Electricity | 336 | **0.1880** | **0.2788** | 0.1992 | 0.2893 | 0.2033 | 0.2810 |
| Electricity | 720 | **0.2134** | **0.3012** | 0.2350 | 0.3220 | 0.2414 | 0.3112 |
| Electricity | **mean** | **0.1821** | **0.2724** | 0.1972 | 0.2896 | 0.2024 | 0.2769 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solar | 96 | **0.2130** | **0.2490** | 0.2241 | 0.2740 | 0.2578 | 0.2801 |
| Solar | 192 | **0.2415** | **0.2857** | 0.2537 | 0.2928 | 0.3049 | 0.2939 |
| Solar | 336 | **0.2533** | **0.2916** | 0.2720 | 0.2996 | 0.3382 | 0.3182 |
| Solar | 720 | **0.2456** | **0.2813** | 0.2724 | 0.3017 | 0.3111 | 0.2973 |
| Solar | **mean** | **0.2383** | **0.2769** | 0.2555 | 0.2920 | 0.3030 | 0.2974 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Traffic | 96 | **0.4495** | **0.2602** | 0.4692 | 0.3089 | 0.4884 | 0.2823 |
| Traffic | 192 | **0.4648** | **0.2680** | 0.4746 | 0.3110 | 0.4902 | 0.2843 |
| Traffic | 336 | **0.4798** | **0.2754** | 0.4907 | 0.3182 | 0.5082 | 0.2901 |
| Traffic | 720 | **0.5155** | **0.2950** | 0.5270 | 0.3362 | 0.5440 | 0.3068 |
| Traffic | **mean** | **0.4774** | **0.2747** | 0.4904 | 0.3186 | 0.5077 | 0.2909 |
|---|---:|---:|---:|---:|---:|---:|---:|

## Dataset-mean summary

| Dataset | MPC MSE | TM MSE | DTAF MSE | MPC MAE | TM MAE | DTAF MAE |
|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | 0.4463 | 0.4438 | **0.4351** | 0.4304 | 0.4402 | **0.4230** |
| ETTh2 | **0.3651** | 0.3862 | 0.3686 | 0.3907 | 0.4057 | **0.3907** |
| ETTm1 | **0.3789** | 0.3895 | 0.3805 | **0.3811** | 0.3992 | 0.3820 |
| ETTm2 | **0.2754** | 0.2844 | 0.2812 | **0.3179** | 0.3284 | 0.3200 |
| Weather | **0.2429** | 0.2565 | 0.2542 | **0.2660** | 0.2784 | 0.2707 |
| Electricity | **0.1821** | 0.1972 | 0.2024 | **0.2724** | 0.2896 | 0.2769 |
| Solar | **0.2383** | 0.2555 | 0.3030 | **0.2769** | 0.2920 | 0.2974 |
| Traffic | **0.4774** | 0.4904 | 0.5077 | **0.2747** | 0.3186 | 0.2909 |

## Win counts (32 cells; lower = better)

| Model | MSE wins | MAE wins |
|---|---:|---:|
| DiDeNet | 25 | 22 |
| TimeMosaic | 1 | 0 |
| DTAF | 6 | 10 |
| ties | 0 | 0 |

## Overall average (8 datasets equally weighted)

- **MSE**: DiDeNet=**0.3258** / TimeMosaic=0.3379 / DTAF=0.3416
- **MAE**: DiDeNet=**0.3263** / TimeMosaic=0.3440 / DTAF=0.3314

## Table notes / caveats

1. **Loss mismatch**: DTAF is trained with its official **L1** loss; DiDeNet and TimeMosaic use **MSE**. Not strictly apples-to-apples — treat DTAF comparisons as indicative.
2. **Unified `seq_len=96`**: DTAF's official configs use `seq_len=512`; we kept 96 to match the paper protocol. All other hyper-parameters of DTAF are taken verbatim from its official per-dataset scripts (`external/DTAF-main/scripts/DTAF/*.sh`).
3. **Solar (DTAF)**: DTAF ships no official Solar config, so its Solar cells use the **default** hyper-parameters — flagged as non-official; do not over-claim on Solar.
4. **Single seed (2021)**, consistent with the paper appendix. Differences <1% are within training noise — describe as *comparable* rather than *outperforms*. Borderline cells ETTh2-96 and ETTm1-96 were additionally verified on seeds 2022/2023 (see `training_cost_32cells.csv` supplement rows).
5. **Hardware**: NVIDIA RTX A6000 (48 GB).
6. DTAF per-cell logs: `logs_dtaf/`; TimeMosaic per-cell logs: `logs_timemosaic_official/`; DiDeNet per-cell logs (historical key `MPCformer`): `logsnew96/LongForecasting/`.
