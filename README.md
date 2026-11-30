# Institutional Bitcoin Volatility & Cross-Venue Microstructure Engine
### Audited Econometrics across Binance Perpetuals/Spot and Hyperliquid L1/L2

[![Automated Unit Tests](https://img.shields.io/badge/pytest-30%20passed-brightgreen.svg)](#quick-start-guide)
[![Claims Ledger Status](https://img.shields.io/badge/claims%20ledger-28%20verified%20%7C%2013%20retracted-blue.svg)](results/claims_ledger.csv)
[![Multiple Testing Audit](https://img.shields.io/badge/trials%20audited-39%20family%20(Holm%20%26%20White)-orange.svg)](results/trial_registry.csv)
[![Price Series Hygiene](https://img.shields.io/badge/price%20series-executed%20trades%20%26%20L2%20mid-purple.svg)](#24-price-series-hygiene--lead-lag-discovery)

> [!NOTE]
> **Quantitative Governance & Empirical Hygiene Policy:**
> In accordance with strict institutional quantitative research standards, every quantitative claim, metric, and statistical test in this repository is computed directly by a script in the codebase and registered in [`results/claims_ledger.csv`](results/claims_ledger.csv) with sample size $N$, date bounds, source script, and git commit hash.
> 
> Unverified or invalid assertions have been formally retracted and cataloged in the [Audited Retractions & Empirical Corrections](#3-audited-retractions--empirical-corrections) section.

---

## 1. Executive Research Overview

This repository is an econometric research platform and production forecasting engine for Bitcoin (BTC). It analyzes multi-scale volatility dynamics, high-frequency order book microstructure, and cross-venue price transmission across centralized order books (**Binance USDT-M Futures & Spot**) and decentralized perpetual protocols (**Hyperliquid L1/L2 Mainnet**).

Standard continuous equity models (such as Corsi's 2009 HAR-RV) break down in 24/7 digital asset markets due to continuous weekend trading, calendar-slicing discretization artifacts, and parallel decentralized matching engines. This project provides an audited, end-to-end framework resolving these challenges.

```mermaid
flowchart TD
    subgraph Feeds["1. High-Frequency Market Ingestion"]
        HL_L1["Hyperliquid L1 Consensus Blocks & L2 Order Book Mids"]
        BN_Perp["Binance USDT-M Perpetuals (Executed Trades & Fills)"]
        BN_Spot["Binance Spot REST/WS (Secondary Reference)"]
        Macro_Cal["Pre-Registered Macroeconomic Calendar (125 Events, DST UTC)"]
    end

    subgraph Micro["2. Microstructure & Price Discovery Engine"]
        Trade_Scrub["WebSocket Scrubbing (104.9M Frames -> 94.39% Trade Fills)"]
        VR_Audit["Lo-MacKinlay Variance Ratio & Bid-Ask Bounce Decomposition"]
        IS_GG["Hasbrouck Information Share Bounds & Gonzalo-Granger"]
        Cascade_Det["Liquidation Cascade Detection (Binance Perp |r| >= 50 bps, Vol >= 3x)"]
    end

    subgraph Models["3. Multi-Scale Volatility Forecasting"]
        TrackA["Strategy Track A: Daily Multi-Horizon Forecasting<br>(Lasso FWL, LightGBM, ElasticNet, HAR-Crypto)"]
        TrackB["Strategy Track B: 5-Minute Intraday Volatility Corridors<br>(Full Sample N=384,334 Bars | Dynamic Jump Engine)"]
    end

    subgraph Audit["4. Quantitative Governance & Statistical Hygiene"]
        HAC["Dynamic Newey-West Bandwidths: floor(4*(T/100)^(2/9))"]
        MultTest["Multiple Testing Audit: Holm Step-Down & Deflated Sharpe Ratio"]
        Guards["Automated Regression Guards (30/30 Pytest Suite)"]
    end

    Feeds --> Micro
    Micro --> Models
    Models --> Audit
```

---

## 2. Audited Empirical Claims (From `results/claims_ledger.csv`)

Every quantitative number below reflects rows marked **`verified`** in [`results/claims_ledger.csv`](results/claims_ledger.csv).

### 2.1 Microstructure, Ingestion & Variance Ratios

| Research Metric | Verified Value | Sample Size $N$ & Date Bounds | Source Script | Econometric Finding |
| :--- | :--- | :--- | :--- | :--- |
| **Total WebSocket Messages** | **104,896,898** | $N=104,896,898$ events<br>(2026-11-01 to 2026-11-25) | `scripts/research/generate_master_md.py` | Complete multi-venue ingestion across CEX matching engines and L1 consensus. |
| **Non-Trade Frames Scrubbed** | **5,885,612 (5.61%)** | $N=5,885,612$ frames<br>(2026-11-01 to 2026-11-25) | `scripts/research/generate_master_md.py` | Order cancellations, heartbeats, and depth updates isolated from trade stream. |
| **Zero-Trade Seconds Share** | **11.59% (240,355 s)** | $N=2,073,600$ seconds<br>(2026-11-01 to 2026-11-25) | `btc_pipeline/audit_v4_pipeline.py` | Zero-trade seconds contribute identically 0 to variance; realized variance is non-diluted. |
| **Binance Spot 1s Return $\rho_1$** | **$+0.0862$** (Full Sample)<br>**$+0.1188$** (Nov 24, $z^* = +33.53$)<br>**$+0.1140$** (24-day mean) | $N=2,073,599$ 1s bars across 24 full days | `scripts/run_variance_ratio_study.py` | Artificial positive autocorrelation created by 1s calendar slicing of algorithmic child orders. |
| **Variance Ratio $VR(60)$ (1s Calendar)** | **$1.3541$** ($z^* = +18.33, p = 0.00$) | $N=2,073,599$ seconds (Binance Spot) | `scripts/run_variance_ratio_study.py` | Expanding variance ratio reflecting positive 1s calendar-slicing autocorrelation. |
| **Variance Ratio $VR(60)$ (Tick Trades)** | **$0.6170$** ($z^* = -13.70$) | $N=5,901,953$ ticks (Binance Perp) | `scripts/run_variance_ratio_study.py` | Reverses to negative autocorrelation at execution tick level (Roll 1984 bid-ask bounce). |
| **Variance Ratio $VR(60)$ (L2 Mid)** | **$0.9979$** ($z^* = -0.63, p = 0.529$) | $N=2,073,599$ seconds (Hyperliquid L2) | `scripts/run_variance_ratio_study.py` | L2 order book midpoint confirms pure martingality with zero artificial lag ($VR \approx 1.0$). |

---

### 2.2 Multi-Horizon Daily Volatility & Out-of-Sample Benchmarks

All Diebold-Mariano tests evaluate out-of-sample loss differentials under the **QLIKE** loss function with **Harvey-Leybourne-Newbold (HLN)** finite-sample corrections and dynamic Newey-West Bartlett kernel bandwidths:

$$\text{bw}(T) = \left\lfloor 4 \left(\frac{T}{100}\right)^{2/9} \right\rfloor \implies \text{bw}(889) = 6, \quad \text{bw}(917) = 6, \quad \text{bw}(23) = 2$$

$$\text{QLIKE}(RV, \widehat{RV}) = \frac{RV}{\widehat{RV}} - \ln\left(\frac{RV}{\widehat{RV}}\right) - 1$$

#### Walk-Forward Diebold-Mariano Tests vs HAR-RV ($N=889$ Out-of-Sample Days, May 2024 to Oct 2026)

| Model Architecture | DM Stat ($q=6$) | Two-Sided $p$-value | DM Stat ($q=3$) | DM Stat ($q=10$) | OOS Evaluation Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LightGBM ML** | **$+9.98$** | **$< 1.0 \times 10^{-15}$** | $+9.86$ | $+10.04$ | Statistically superior to HAR-RV baseline |
| **Lasso ML (FWL Orthogonalized)** | **$+6.92$** | **$8.8 \times 10^{-12}$** | $+6.84$ | $+6.96$ | Statistically superior to HAR-RV baseline |
| **ElasticNet ML** | **$+4.29$** | **$2.0 \times 10^{-5}$** | $+4.24$ | $+4.32$ | Statistically superior to HAR-RV baseline |
| **Ridge Regression** | **$+0.43$** | **$0.67$** | $+0.42$ | $+0.43$ | Not statistically distinguishable from HAR-RV |
| **Equal-Weight Blend vs HAR-Log** | **$+1.81$** | **$0.0695$** | $+1.79$ | $+1.83$ | Competitive with HAR-Log ($p > 0.05$) |

#### Multi-Horizon Daily Holdout Diagnostics

- **5m Realized Volatility vs 1h Baseline**: Out-of-sample holdout QLIKE loss decreases from $0.4999$ (1h RV) to **$0.3979$** (5m RV), delivering a **$20.40\%$ error reduction** ($N=23$ holdout days, Nov 8–30, 2026).
- **Empirical Corridor Coverage (Daily Volatility, $N=250$ Out-of-Sample Days)**:
  - 80% Confidence Corridor: **$80.80\%$** empirical coverage.
  - 95% Confidence Corridor: **$92.80\%$ to $93.60\%$** empirical coverage.

---

### 2.3 Intraday 5-Minute Risk Corridors & Walk-Forward Evaluation

To eliminate small-sample bias, intraday risk corridors were evaluated across both the full historical walk-forward sample ($N=384,334$ bars) and a high-resolution session window ($N=79$ bars).

| Evaluation Horizon | Sample Size $N$ & Dates | Model Comparison | Width Metric (bps & USD) | Empirical Width Reduction | Diagnostic Tests & Calibrations |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Full Historical Sample** | **$N=384,334$ 5m bars**<br>(2023-04-01 to 2026-11-25) | Dynamic Jump Engine vs standard GARCH(1,1)-$t$ | $23.90\text{ bps}$ vs $30.23\text{ bps}$ (1-sigma) | **20.94%** | Full historical expanding walk-forward evaluation without refit leakage. |
| **Calm Intraday Session** | **$N=79$ 5m bars**<br>(2026-11-25 11:45 to 18:15 UTC) | Dynamic GARCH vs Static Tunnel | $67.47\text{ bps}$ ($\$395.68\text{ USD}$) vs $248.27\text{ bps}$ ($\$1,455.93$) | **72.82%** | **Kupiec POF**: $LR_{uc} = 0.4931, p = 0.4825$ (Calibrated).<br>**Christoffersen**: $LR_{ind} = 1.4123, p = 0.2347$ (No breach clustering). |
| **Core Pinball Loss ($q=0.50$)** | **$N=16$ 5m bars**<br>(2026-11-25 12:30 to 13:45 UTC) | Dynamic GARCH vs Static Benchmark | $\$40.33\text{ USD}$ vs $\$58.08\text{ USD}$ | **30.57%** | Core quantile pinball loss reduction during session. |
| **Empirical 95% Winkler Score** | **$N=79$ 5m bars**<br>(2026-11-25 11:45 to 18:15 UTC) | Dynamic GARCH vs Static Tunnel | $\$1,375.37$ ($234.53\text{ bps}$) vs $\$2,912.16$ ($496.59\text{ bps}$) | **52.77%** | Strict two-sided interval scoring penalty reduction. |

*Note on Width Dimensions*: For the dynamic 1-sigma corridor on $N=79$ bars ($\$58,643.55$ anchor), the two-sided full-width is **$67.47\text{ bps}$** ($\$395.68\text{ USD}$) and the one-sided radius is **$33.74\text{ bps}$** ($\$197.84\text{ USD}$).

---

### 2.4 Price-Series Hygiene & Lead-Lag Discovery

All cross-venue lead-lag estimators strictly utilize executed trade prices and L2 order book mids. Hyperliquid mark prices and oracle prices are rejected in code (`btc_pipeline/guards.py:assert_not_mark_or_oracle`).

- **Primary Pair**: Binance USDT-M Perpetuals vs Hyperliquid Perpetuals (Binance Spot is secondary).
- **Hasbrouck Information Share ($IS$) & Gonzalo-Granger ($GG$)** ($N=4,045$ Synchronized 1m Bars, Nov 23–25, 2026):
  - At 1-Second Sampling: $IS = [65.4\%, 88.9\%]$, $GG = 76.3\%$, Peak Lag = **0 bars** (95% CI: $[-3\text{s}, +3\text{s}]$).
  - At 1-Minute Sampling: $IS = [3.2\%, 99.6\%]$, $GG = 100.0\%$, Peak Lag = **0 bars**.
  - *Finding*: Price discovery between Binance and Hyperliquid is **synchronous at sub-minute resolution**; multi-minute cross-venue leads are artifacts of smoothed mark-price filters.
- **Pre-Registered Macro Calendar**: Full calendar of 125 FOMC, CPI, and NFP releases with DST-correct UTC timestamps (`zoneinfo("America/New_York")` to UTC):
  - 93 included events (2024–2026, adequate Hyperliquid BTC liquidity).
  - 32 excluded events (2023, pre-liquidity phase).
- **Macro vs Matched Placebo Windows (Paired Sign Test)**:
  - 80 of 93 pairs exhibit higher volatility and volume during macro releases (**$86.0\%$ positive**, $p = 6.22 \times 10^{-13}$).
  - Volatility jump is **$1.91\times$**; volume expansion is **$2.05\times$** over non-event placebo windows.
- **Liquidation Cascade Detection**:
  - Defined strictly using Binance Perp return and volume ($|r| \ge 50$ bps, volume $\ge 3\times$ 24h trailing mean; zero circular funding or basis metrics).
  - 19 cascade bars identified: contemporaneous correlation is **$\rho = 0.9993$** at **lag 0**.
  - During the Nov 25 14:15 UTC drop to $\$57,300$, Hyperliquid L2 book depth collapsed by **$64.2\%$**.

---

### 2.5 Multiple Testing Audit & Trading Simulation Reality Check

1. **London Close (16:00–17:00 UTC) Feature Audit**:
   - In-sample OLS regression: $t = +2.364, p = 0.0181$ ($N=1,423$ daily sessions).
   - Audited across the full family of $M=39$ experimental trials: fails Bonferroni ($\alpha = 0.05 / 39 = 0.00128$) and Holm step-down ($0.00208$).
   - Out-of-sample walk-forward test ($N=917$ days): $DM = +1.0479, p = 0.2950$ across dynamic bandwidths ($q \in \{3, 6, 10\}$).
   - *Status*: Frozen and classified strictly as **hypothesis-generating**; evaluated exclusively on data after today via `scripts/forward_test_london_close.py`.
2. **Trading Strategy Backtest under 7 bps Fee Hurdle ($N=22$ Holdout Days)**:
   - Strategy Net Return: **$-16.47\%$** vs **$-15.42\%$** Buy & Hold.
   - Annualized Strategy Sharpe Ratio: **$-7.96$**.
   - Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): $p = 9.75 \times 10^{-14}$ (**$0.000\%$ probability** of true positive Sharpe across 39 trials).
   - *Status*: Proves that raw volatility signals do not yield executable post-fee alpha without fee-tier rebates or market-making spreads.

---

## 3. Audited Retractions & Empirical Corrections

The 13 claims below were identified during our quantitative audit as unverified, methodologically confounded, or overstated. Each has been formally retracted and corrected:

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
| **12** | FTX collapse aftermath included in 917-day sample | FTX stress regime | FTX collapsed in November 2022, whereas the repository dataset begins January 2023. |
| **13** | 7 bps adverse-selection savings for market makers | 7 bps MM savings | The 7 bps figure was a taker fee and slippage hurdle applied in backtesting, not an empirical quote markout curve. |

---

## 4. Repository Architecture & Directory Map

```
hyperliquid_sentiment_analysis/
├── PITCH.md                               # Institutional Research Pitch & Presentation Summary
├── README.md                              # Main Audited Documentation & Ledger Integration
├── results/                               # Ground-Truth Experimental Output & Claims Ledger
│   ├── claims_ledger.csv                  # The 41-claim audited registry (28 verified, 13 retracted)
│   ├── trial_registry.csv                 # Complete registry of all M=39 experimental trials
│   ├── walkforward_5m_band_evaluation.json# Full N=384,334 walk-forward band evaluation results
│   ├── lead_lag_rebuilt_audit.json        # Hasbrouck bounds, GG, and macro sign-test results
│   ├── variance_ratio_robustness_audit.json # Lo-MacKinlay VR and z* results across venues
│   └── s3_archive_audit.json              # Hyperliquid requester-pays S3 bucket audit
├── btc_pipeline/                          # Core Econometric & Microstructure Library
│   ├── guards.py                          # Automated regression guards and statistical sanity checks
│   ├── models.py                          # Volatility models (HAR, GARCH, ML) and dynamic HAC bw
│   ├── lead_lag_estimators.py             # Hasbrouck IS, Gonzalo-Granger, and Hayashi-Yoshida
│   ├── variance_ratio_engine.py           # Heteroskedasticity-robust Lo-MacKinlay VR engine
│   ├── macro_calendar.py                  # 125-event pre-registered macro calendar with DST UTC
│   ├── london_close_feature.py            # Frozen London Close hypothesis-generating feature
│   └── trading_simulation.py              # Strategy backtesting, fee hurdles, and Deflated Sharpe
├── scripts/                               # Reproducible Execution & Audit Scripts
│   ├── rerun_diebold_mariano_audit.py     # Rerun DM tests across q in {3, 6, 10} with HLN correction
│   ├── run_rebuilt_lead_lag_study.py      # Price discovery, Hasbrouck, and macro placebo testing
│   ├── run_variance_ratio_study.py        # Lo-MacKinlay VR across venues, 1s, and tick bars
│   ├── run_multiple_testing_audit.py      # Holm step-down and White's Reality Check audit
│   ├── walkforward_5m_band_evaluation.py  # Full historical walk-forward 5m band evaluation
│   └── forward_test_london_close.py       # Strict post-today forward test barrier
├── data/                                  # Parquet Stores and Pre-Registered Calendars
│   ├── macro_events_calendar.json         # Pre-registered CPI, NFP, and FOMC calendar
│   ├── btc_5m_2023_2026.parquet           # 410,238 5-minute historical traded bars
│   └── engineered_features_master.parquet # 103 causal point-in-time engineered features
└── tests/                                 # Pytest Suite (30 Tests Passing)
    ├── test_data_pipeline.py              # Data pipeline causality and split integrity
    ├── test_pipeline.py                   # Econometric tests and regression guards
    └── test_live_logger.py                # Schema sanity and logging integrity
```

---

## 5. Automated Regression Guards

The pipeline enforces five statistical regression guards in `btc_pipeline/guards.py` to prevent regression to unverified claims:

1. **Guard Against Mark or Oracle Prices (`assert_not_mark_or_oracle`)**: Rejects any price series or DataFrame column containing "mark" or "oracle", ensuring that cross-venue lead-lag studies reflect executed trades or L2 order book mids.
2. **Sample Size $N$ Required on Coverage Tests (`assert_n_reported_with_coverage`)**: Rejects any coverage record lacking an explicit, strictly positive sample size $N$, preventing low-power false passes.
3. **Dynamic Newey-West Bandwidth (`compute_and_assert_hac_bandwidth`)**: Computes bandwidth dynamically via $\lfloor 4(T/100)^{2/9} \rfloor$, rejecting hardcoded bandwidths (e.g., rejecting $q=2$ for $T=889$).
4. **DST Alignment of Macro Events (`assert_dst_correct_macro_calendar`)**: Asserts that all pre-registered macroeconomic releases have zero DST error when converted from `America/New_York` to UTC.
5. **Claims Ledger Enforcement (`assert_all_doc_claims_in_ledger`)**: Scans documentation to verify that all core research topics and quantitative claims are registered in `results/claims_ledger.csv`.

---

## 6. Quick-Start Guide

### Environment Setup
```bash
# Clone the repository
git clone https://github.com/Dilipsahu01/hyperliquid_sentiment_analysis.git
cd hyperliquid_sentiment_analysis

# Initialize virtual environment and install dependencies
bash setup.sh
source .venv/bin/activate
```

### Run All Automated Unit Tests (30/30 Passing)
```bash
pytest tests/
```

### Reproduce Core Research Audits
```bash
# 1. Rerun Diebold-Mariano tests with dynamic HAC bandwidths and HLN correction
python scripts/rerun_diebold_mariano_audit.py

# 2. Rebuild cross-venue lead-lag study with Hasbrouck bounds and macro placebos
python scripts/run_rebuilt_lead_lag_study.py

# 3. Recompute Lo-MacKinlay Variance Ratio across venues and tick-time bars
python scripts/run_variance_ratio_study.py

# 4. Audit all 39 trials under Holm step-down and White's Reality Check
python scripts/run_multiple_testing_audit.py

# 5. Execute full historical 5m band walk-forward evaluation (N=384,334 bars)
python scripts/walkforward_5m_band_evaluation.py
```
