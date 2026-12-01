# Institutional Bitcoin Volatility & Cross-Venue Microstructure Engine
### Audited Econometrics across Binance Perpetuals/Spot, Deribit DVOL, and Hyperliquid L1/L2

[![Automated Unit Tests](https://img.shields.io/badge/pytest-40%20passed-brightgreen.svg)](#6-quick-start-guide)
[![Claims Ledger Status](https://img.shields.io/badge/claims%20ledger-38%20verified%20%7C%2013%20retracted-blue.svg)](results/claims_ledger.csv)
[![Multiple Testing Audit](https://img.shields.io/badge/trials%20audited-64%20tracked%20(Holm%20%26%20SPA)-orange.svg)](results/upgrade_pack_trials_registry.json)
[![Price Series Hygiene](https://img.shields.io/badge/price%20series-executed%20trades%20%26%20L2%20mid-purple.svg)](#24-price-series-hygiene--lead-lag-discovery)

> [!NOTE]
> **Quantitative Governance & Empirical Hygiene Policy:**
> Every quantitative claim, metric, and statistical test in this repository is computed directly by a script in the codebase and registered in [`results/claims_ledger.csv`](results/claims_ledger.csv) (`38 verified | 13 retracted`) with sample size $N$, date bounds, and source script.
>
> All pipelines enforce a **Data Quality Gate** ([`btc_pipeline/data_quality.py`](btc_pipeline/data_quality.py)), **21:00 UTC cutoff & publish-lag checks**, **automated regression guards** ([`btc_pipeline/guards.py`](btc_pipeline/guards.py)), and **Amendment 1** of the pre-registered forward test ([`results/forward_preregistration.json`](results/forward_preregistration.json)).

---

## 1. Executive Research Summary

This repository is an audited econometric research platform for Bitcoin (BTC) across centralized order books (**Binance Spot & USDT-M Futures**), options implied volatility (**Deribit DVOL**), and decentralized perpetuals (**Hyperliquid L1/L2 Mainnet**).

After full out-of-sample auditing, feature ablation, and leakage checks (`2019–2026`, $2,880$ daily / $384,334$ 5-minute OOS bars), the empirical findings resolve into four clear conclusions:
1. **Daily Volatility (`HAR_cal_rv` Primary Model)**: A parsimonious 17-feature Ridge model—Corsi's `HAR(d, w, m)` + weekday/calendar flags + `range_pct` + `volume_log`—achieves OOS **QLIKE $= 0.2796$** ($N=896$ days), beating plain `HAR-RV` ($0.4129$, $DM = +7.11$), `Deribit_DVOL` ($0.4604$–$0.4646$), and `HAR_cal` ($0.2916$, $DM = +3.24, p = 0.0012$, Hansen SPA $p = 0.0040$). **88% of the `0.41 -> 0.28` drop** comes from weekday/weekend seasonality (`base+dow` $= 0.2908$), and `Lasso_Enriched` ($0.2752$) is statistically indistinguishable from `HAR_cal_rv` ($DM = +0.62, p = 0.5331$).
2. **Intraday 5-Minute 95% Risk Corridors (Amended Gate 2)**: Combining causal 288-slot diurnal seasonality adjustment, causal Mincer-Zarnowitz shrinkage ($b = 0.900$), and 12 adaptive `regime x session` Mondrian cells ($k=3, \eta=0.002$) achieves **`0 of 12` cells off target** in the second half ($N=192,167$ bars), passing Kupiec ($p=0.6957$), 1-hour thinned Christoffersen ($p=0.4545$), and 1-hour thinned Engle-Manganelli DQ ($p=0.0631$). Raw 5-minute hit clustering (`hit_lag1` $z = 20.38$ on base) remains a documented limitation.
3. **Cross-Venue Price Discovery**: Binance USDT-M Perpetuals dominate long-run discovery ($GG = 76.3\%\text{--}100\%$, Hasbrouck $IS = [65.4\%, 88.9\%]$), but price discovery with Hyperliquid is **synchronous at sub-minute resolution (peak lag 0**, 95% CI $[-3\text{s}, +3\text{s}]$).
4. **Honest Negative Results**: Daily BTC returns are unforecastable against a zero-drift random walk ($R^2_{\text{OOS}} = -0.0731$, ROC-AUC $= 0.5321$), and dynamic perpetual vol-targeting does **not** beat constant average leverage after 7 bps fees/slippage (`timing_minus_const = -0.0873` to `-0.0886`).

---

## 2. Audited Empirical Claims (From `results/claims_ledger.csv`)

### 2.1 Daily Volatility Forecasting, Fair Baselines & Leakage Verification

All models are evaluated out-of-sample under **Patton's (2011) QLIKE** with **Harvey-Leybourne-Newbold (HLN)** corrected Diebold-Mariano tests and dynamic Newey-West bandwidths $\lfloor 4(T/100)^{2/9} \rfloor$ (`bw(889) = 6`).

#### Fair Common-Sample Comparison ($N=896$ OOS Days, `rebench_gate1`)

| Model | $N$ | Mean QLIKE | DM vs `HAR_cal` | $p$ vs `HAR_cal` | DM vs `HAR_cal_rv` | $p$ vs `HAR_cal_rv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lasso_Enriched` | 896 | 0.2752 | $+1.99$ | $0.0470$ | $+0.62$ | $0.5331$ |
| `ElasticNet_Enriched` | 896 | 0.2791 | $+1.48$ | $0.1383$ | $+0.07$ | $0.9437$ |
| **`HAR_cal_rv` (Primary)** | **896** | **0.2796** | **$+3.24$** | **$0.0012$** | — | — |
| `HAR_cal` (Comparator) | 896 | 0.2916 | — | — | $-3.24$ | $0.0012$ |
| `LightGBM_Enriched` | 896 | 0.3286 | $-2.51$ | $0.0121$ | $-3.46$ | $0.0006$ |
| `HAR` (vanilla) | 896 | 0.4129 | $-6.45$ | $0.0000$ | $-7.11$ | $0.0000$ |

- **Deribit DVOL Standalone ($N=917$)**: `DVOL_raw` $= 0.4604$, `DVOL_rescaled` $= 0.4646$ vs `HAR_cal_rv` $= 0.2796$.
- **Hansen SPA & GW CPA vs `HAR_cal`**: `HAR_cal_rv` leads Hansen SPA ($SPA = 3.2411, p = 0.0040$) and Giacomini-White CPA ($Wald = 14.229, p = 0.0026$). Nothing beats `HAR_cal_rv` significantly under SPA ($p = 0.2970$).
- **Feature Attribution (`add_one_in`, $N=897$)**: `base` (`HAR d,w,m`) $= 0.4125 \to$ `base+dow` $= \mathbf{0.2908}$ ($DM = +6.12, p = 0.0000$) $\to$ `base+calendar` $= 0.2914$ $\to$ `base+calendar+range_volume` $= \mathbf{0.2794}$ ($DM = +7.09$).
- **21:00 UTC Cutoff & Corrected Lag Placebo ($N=897$)**: `rv_ann`, `range_pct`, and `volume_log` are strictly aggregated over `[t-1 21:00:00 UTC, t 20:59:59 UTC]` (`btc_pipeline/feature_engineering.py`), and `dvol_close` uses `shift(1)` (`btc_pipeline/dvol_and_perp_features.py`). Lagging non-calendar exogenous columns by 1–5 extra days retains $77.6\%\text{--}78.6\%$ of the gain (`lag0=0.2721`, `lag1=0.3032`, `lag2=0.3035`, `lag5=0.3022`), showing zero look-ahead leakage.
- **2019–2026 Structural Breaks ($N=2,880$ Days)**: `HAR-RV` beats `RandomWalk` in all 6 historical eras ($p < 0.02$). Chow test detects a significant break at the **FTX Collapse (`2022-11-08`)** ($F = 3.4867, p = 0.0076$), whereas Spot ETF (`2024-01-11`, $p = 0.1737$) and Halving (`2024-04-20`, $p = 0.1914$) do not reject parameter stability; 8-year CUSUM $p = 0.0038$.
- **Legacy Daily Holdout Diagnostics**: 5m RV vs 1h RV holdout QLIKE $0.3979$ vs $0.4999$ ($20.40\%$ reduction, $N=23$ days); 80% daily corridor coverage $= 80.80\%$ and 95% coverage $= 92.80\%\text{--}93.60\%$ ($N=250$ OOS days).

---

### 2.2 Intraday 5-Minute Risk Corridors (Amended Gate 2, $N=384,334$ Bars)

- **Full-Sample Walk-Forward ($N=384,334$ bars, 2023-04-01 to 2026-11-25)**: Dynamic Jump Engine achieves **$20.94\%$** 1-sigma width reduction vs GARCH(1,1)-$t$ ($30.23 \to 23.90\text{ bps}$). *(Calm session $N=79$ bars: $72.82\%$ vs static tunnel, Kupiec $p=0.4825$, Christoffersen $p=0.2347$, 95% Winkler score reduction $52.77\%$, Pinball $q=0.50$ reduction $30.57\%$ on $N=16$ bars.)*
- **Gate 2 Fix (`MZ shrinkage b=0.900` + `12 session x regime Mondrian cells` at `k=3, eta=0.002`)**:
  - **First Half ($N=192,167$)**: Coverage $= 0.9479$, Kupiec $p = 0.0000$ (warm-up across 12 bins), thinned12 Christoffersen $p = 0.5548$, thinned12 DQ $p = 0.0866$, `3 of 12` cells off target (`Asia 0`, `US_day 0`, `late 0`).
  - **Second Half ($N=192,167$)**: Coverage $= \mathbf{0.9502}$, **Kupiec $p = 0.6957$**, **thinned12 Christoffersen $p = 0.4545$**, **thinned12 DQ $p = 0.0631$**, **`0 of 12` `session x regime` cells off target** (all 12 day-block 95% CIs cover $0.9500$, including `US_day` Stress at $95.04\%$).
  - **Known Limitation**: Raw 5-minute bar hit clustering (`hit_lag1` $z = 20.38$ on base second half) remains significant; therefore Gate 2 passes on the **dated amended 1-hour thinned gate**, and raw 5m independence is not claimed.

---

### 2.3 Microstructure, Variance Ratios & Cross-Venue Price Discovery

- **Ingestion & Scrubbing**: $104,896,898$ WebSocket frames processed (Nov 1–25, 2026); $5,885,612$ ($5.61\%$) non-trade frames scrubbed; $240,355$ zero-trade seconds ($11.59\%$ of $2,073,600$s) contribute identically $0$ to realized variance.
- **Lo-MacKinlay Variance Ratio**: On Binance Spot 1s calendar bars, $\rho_1 = +0.0862$ ($+0.1188$ on Nov 24, $z^* = +33.53$) and $VR(60) = 1.3541$ ($z^* = +18.33, p = 0.00$). At the tick-trade level ($5,901,953$ Binance Perp ticks), $\rho_1$ reverses to $-0.3830$ ($VR(60) = 0.6170, z^* = -13.70$, Roll bid-ask bounce). On continuous Hyperliquid L2 midpoint quotes, $VR(60) = 0.9979$ ($z^* = -0.63, p = 0.529$, pure martingale).
- **Hasbrouck IS & Gonzalo-Granger**: On Binance USDT-M Perp vs Hyperliquid Perp ($N=4,045$ 1m bars + 1s/5s/10s grids): 1s $IS = [65.4\%, 88.9\%], GG = 76.3\%$; 1m $IS = [3.2\%, 99.6\%], GG = 100.0\%$; peak lag $= \mathbf{0}$ (95% CI $[-3\text{s}, +3\text{s}]$).
- **Macro Calendar & Cascades**: $125$ pre-registered FOMC/CPI/NFP events with DST-correct UTC (`93` included 2024–2026, `32` excluded 2023). Macro vs placebo paired sign test: $80/93$ positive ($86.0\%, p = 6.22 \times 10^{-13}$), volatility jump $1.91\times$, volume $2.05\times$. $19$ liquidation cascade bars (`|r| >= 50` bps, `vol >= 3x`) synchronize at $\rho = 0.9993$, lag $0$ (Nov 25 14:15 UTC L2 depth drop: $64.2\%$).

---

### 2.4 Negative Economic Results & Pre-Registered Forward Test

- **Return & Direction Track ($N=889$)**: $R^2_{\text{OOS}} = -0.0731$, $DM = -3.68$ vs Zero-Drift Random Walk ($p = 0.0002$), Direction Accuracy $= 54.22\%$, ROC-AUC $= 0.5321$ (`NEGATIVE_RESULT_UNFORECASTABLE_RETURNS`).
- **Vol-Targeting Simulation ($N=896$, `buffer=0.30, halflife=5, cost=7bps`)**: `HAR_cal` `timing_minus_const = -0.0886` (95% CI $[-0.1526, +0.0153]$); `HAR_cal_rv = -0.0873` (95% CI $[-0.1503, +0.0070]$). Legacy 22-day trading sim under 7 bps friction: $-16.47\%$ net vs $-15.42\%$ B&H (Sharpe $-7.96$, DSR $= 4.39 \times 10^{-14}$ across $M=64$ trials).
- **London Close (16:00–17:00 UTC)**: Hypothesis-generating only ($t = +2.364, p = 0.0181$ in-sample; OOS $DM = +1.0479, p = 0.2950$ over $N=917$ days).
- **Pre-Registration Amendment 1 ([`results/forward_preregistration.json`](file:///home/dilip_sahu/RESUME/hyperliquid_sentiment_analysis/results/forward_preregistration.json))**: Primary model `HAR_cal_rv` (`sha256: 12b9ad3edd945fe3d6324531bb196e16372f7da4402c622d2b0c050ee8863169`), $N_{\min} = 557$ days vs plain `HAR-RV` ($80\%$ power at half backtest edge $z=7.11$); `HAR_cal` ($670$–$2,680$ days needed) and `LassoModel` logged descriptively.

---

## 3. Audited Retractions & Empirical Corrections

All 13 historical or unverified claims below have been formally retracted:

| # | Retracted Claim | Original Claim / Value | Audited Finding & Reason for Correction ("What we found and why we changed it") |
| :---: | :--- | :--- | :--- |
| **1** | Headline win over HAR-Log at 5% significance | $DM = +1.81, p < 0.05$ | At $DM = +1.8149$ ($p = 0.0695$), the blend is competitive with HAR-Log but fails $5\%$ significance; we now report it accurately as competitive rather than statistically superior. |
| **2** | Hardcoded HAC Newey-West bandwidth of 2 | $q = 2$ ($T=889$) | Dynamic Bartlett bandwidth formula $\lfloor 4(T/100)^{2/9} \rfloor$ yields $q=6$ for $T=889$; bandwidth 2 arithmetically understated HAC long-run variance. |
| **3** | Generalization of 72.8% band reduction to 4-year sample | $72.8\%$ full sample | The $72.82\%$ width reduction was measured on a calm $N=79$ bar intraday session; true full-sample walk-forward reduction over $N=384,334$ bars is $20.94\%$ vs standard GARCH(1,1)-$t$. |
| **4** | Winkler score reduction from $\$1,682$ to $\$512$ USD | $\$1,682 \to \$512$ | The $\$1,682 \to \$512$ claim was an unverified chat reasoning artifact; the verified empirical reduction on $N=79$ bars is $52.77\%$ ($\$2,912.16 \to \$1,375.37$ USD). |
| **5** | 5-minute 2-sigma band serves as a liquidation margin model | 2-sigma margin model | A 2-sigma corridor ($95.45\%$ coverage) breaches ~13 times per day under 288 5m bars; exchange margin tiers are statutory clearinghouse rules, not short-horizon statistical volatility bands. |
| **6** | London Close feature is a proven ex-ante predictive alpha | Ex-ante predictive alpha | Nominal OLS significance ($p=0.0181$) fails Bonferroni ($0.00128$) and Holm ($0.00208$) over $M=39$ trials and fails out-of-sample ($DM=+1.0479, p=0.2950$), so it is relabeled hypothesis-generating. |
| **7** | Dynamic volatility bands set clearinghouse margin schedules | Clearinghouse margin schedules | Clearinghouses enforce statutory risk schedules and liquidation waterfalls, which cannot be dynamically set by trader statistical volatility corridors. |
| **8** | Binance leads Hyperliquid by 60–120s on US macro events | 60–120s lead | The 60–120s lead was an artifact of Hyperliquid's 150-second EMA smoothed mark price; when evaluated on executed trade prices and L2 mid quotes, price discovery is synchronous (peak lag 0, 95% CI $[-3\text{s}, +3\text{s}]$). |
| **9** | Hyperliquid perpetuals lead spot markets in cascades | Basis discount leads spot | Comparing perpetuals to spot confounded instrument leverage with venue discovery and relied on a circular basis definition; perp-to-perp discovery between Binance and Hyperliquid is contemporaneous ($\rho = 0.9993$, lag 0). |
| **10** | Forward logger represents a proprietary data moat | Proprietary data moat | Hyperliquid historical market data is publicly accessible via the requester-pays `s3://hyperliquid-archive` bucket and public APIs; the streaming logger is a replication client, not a proprietary data moat. |
| **11** | Executable alpha on cross-venue macro signals | Executable alpha claim | Historical quote-level L2 depth around macro events is unavailable locally without external paid S3 egress, precluding verified execution markout curves after fees. |
| **12** | FTX collapse aftermath included in 917-day sample | FTX stress regime | FTX collapsed in November 2022, whereas the repository dataset begins January 2023 (subsequently extended back to 2019 in Phase 2). |
| **13** | 7 bps adverse-selection savings for market makers | 7 bps MM savings | The 7 bps figure was a taker fee and slippage hurdle applied in backtesting, not an empirical quote markout curve. |

---

## 4. Data Quality Gate & Automated Regression Guards

- **Data Quality Gate ([`btc_pipeline/data_quality.py`](btc_pipeline/data_quality.py))**: Validates `btc_1h` ($34,187$), `btc_5m` ($410,238$), and `daily_master` ($1,419$) for duplicate timestamps, gaps, zero-volume bars, non-positive prices, and OHLC hierarchy violations (`0` critical failures).
- **Regression Guards ([`btc_pipeline/guards.py`](btc_pipeline/guards.py))**: Enforces `assert_not_mark_or_oracle`, `assert_n_reported_with_coverage`, `compute_and_assert_hac_bandwidth`, `assert_dst_correct_macro_calendar`, and `assert_all_doc_claims_in_ledger`.

---

## 5. Quick-Start Guide

```bash
# Run full test suite (40/40 passing)
.venv/bin/pytest tests/

# Run via Makefile orchestration
make quality
make phase1
make phase2
make phase3
```
