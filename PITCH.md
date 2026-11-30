# Institutional Quantitative Research Pitch: Multi-Scale Volatility Forecasting & Cross-Venue Microstructure

### An Audited, Microstructure-Grounded Econometric Engine for Bitcoin (BTC)
**Target Venues**: Binance USDT-M Perpetuals & Spot | Hyperliquid L1/L2 Perpetuals  
**Data & Audit Basis**: `results/claims_ledger.csv` (28 Verified Claims | 13 Retracted Claims)  
**Verification Status**: All statistics strictly reproduced via repository scripts across 30 automated unit tests.

---

## 1. Executive Summary & Thesis

Standard Wall Street econometric frameworks break down in continuous 24/7 digital asset markets. Corsi's (2009) HAR-RV models assume 5-day trading weeks and overnight pauses; calendar-slicing order flow induces artificial positive autocorrelation; and decentralized perpetual exchanges (Hyperliquid L1) trade in parallel with centralized matching engines (Binance).

This project delivers an audited quantitative pipeline for multi-scale Bitcoin volatility forecasting and cross-venue price discovery. We reject memory-based assertions, data dredging, and cherry-picked backtests. Every metric presented in this pitch is produced by reproducible code, registered in `results/claims_ledger.csv`, and protected by automated regression guards.

### The Audited Bottom Line
1. **Multi-Horizon Daily Forecasting**: Vectorized Frisch-Waugh-Lovell orthogonalized machine learning models achieve statistically significant out-of-sample volatility error reductions over Corsi's standard HAR-RV across dynamic Newey-West bandwidths ($q \in \{3, 6, 10\}$) with Harvey-Leybourne-Newbold corrections:
   - **LightGBM**: $DM = +9.98$ ($p_2 < 10^{-15}$)
   - **Lasso ML**: $DM = +6.92$ ($p_2 = 8.8 \times 10^{-12}$)
   - **ElasticNet**: $DM = +4.29$ ($p_2 = 2.0 \times 10^{-5}$)
   - **Ridge**: $DM = +0.43$ ($p_2 = 0.67$)
   Over $N=889$ walk-forward days (May 2024 to Oct 2026).
2. **Intraday Risk Corridors ($N=384,334$ 5m bars)**: Over the full historical out-of-sample dataset (April 2023 to November 2026), our Dynamic Jump Engine achieves a **$20.94\%$** 1-sigma width reduction ($30.23 \to 23.90$ bps) relative to standard GARCH(1,1)-$t$. During calm intraday regimes ($N=79$ bars), dynamic calibration tightens width by **$72.82\%$** ($248.27 \to 67.47$ bps; $\$1,455.93 \to \$395.68$ USD) while passing both Kupiec unconditional coverage ($LR_{uc} = 0.4931, p = 0.4825$) and Christoffersen independence ($LR_{ind} = 1.4123, p = 0.2347$).
3. **Cross-Venue Price Discovery**: Binance USDT-M Perpetuals lead price discovery over Hyperliquid Perpetuals ($GG = 76.3\%$ at 1s, $100.0\%$ at 1m; Hasbrouck Information Share $IS = [65.4\%, 88.9\%]$ at 1s). However, discovery is synchronous at sub-minute resolution: peak lag is identically **0** (95% CI: $[-3\text{s}, +3\text{s}]$). Macro shocks (125 pre-registered DST-correct events) trigger a $1.91\times$ volatility jump ($p = 6.22 \times 10^{-13}$), and liquidation cascades exhibit contemporaneous correlation $\rho = 0.9993$ with zero cross-venue lag.
4. **Statistical Reality Check**: We audit all $M=39$ experimental trials under the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014). Under a realistic 7 bps taker fee hurdle, a volatility-targeting strategy yields $-16.47\%$ net return vs $-15.42\%$ Buy & Hold (annualized Sharpe $-7.96$, $DSR\text{ prob} = 9.75 \times 10^{-14}$), confirming that without proprietary fee tiers, raw volatility timing is not an executable post-fee alpha.

---

## 2. The Microstructure Engine & Data Hygiene

| Microstructure Metric | Verified Empirical Value | Sample & Date Bounds | Econometric Significance |
| :--- | :--- | :--- | :--- |
| **Total Processed Frames** | **104,896,898** | $N=104,896,898$ events (Nov 1–25, 2026) | Full ingestion of CEX matching engines and Hyperliquid L1 consensus. |
| **Non-Trade Frames Scrubbed** | **5,885,612 (5.61%)** | $N=5,885,612$ frames (Nov 1–25, 2026) | Isolates true execution trades from cancellations, heartbeats, and depth updates. |
| **Zero-Trade Seconds Share** | **11.59% (240,355 seconds)** | $N=2,073,600$ seconds (Nov 1–25, 2026) | Zero-trade seconds contribute identically 0 to variance; proves variance is non-diluted. |
| **Binance Spot $\rho_1$ Autocorrelation** | **$+0.0862$** (Full Sample)<br>**$+0.1188$** (Nov 24, $z^* = +33.53$)<br>**$+0.1140$** (24-Day Hourly Mean) | $N=2,073,599$ 1s bars across 24 full days | Mechanically created by 1-second calendar discretization of child-order splitting. |
| **Variance Ratio $VR(60)$ on 1s Calendar** | **$1.3541$** ($z^* = +18.33, p = 0.00$) | $N=2,073,599$ seconds (Binance Spot) | Reflects positive autocorrelation expansion across 1s calendar intervals. |
| **Variance Ratio $VR(60)$ on Tick Trades** | **$0.6170$** ($z^* = -13.70$) | $N=5,901,953$ ticks (Binance Perp) | Reverses into negative autocorrelation driven by bid-ask bounce (Roll 1984). |
| **Variance Ratio $VR(60)$ on L2 Mid** | **$0.9979$** ($z^* = -0.63, p = 0.529$) | $N=2,073,599$ seconds (Hyperliquid L2) | True midpoint quotes confirm continuous martingality ($VR \approx 1.0$). |

---

## 3. Multi-Scale Volatility Forecasting Performance

### 3.1 Long-Term Multi-Horizon Daily Models ($N=889$ Walk-Forward Days)
All Diebold-Mariano tests evaluate out-of-sample loss differentials under the QLIKE loss function with Harvey-Leybourne-Newbold finite-sample corrections and dynamic Newey-West bandwidths $\lfloor 4(T/100)^{2/9} \rfloor$:

$$\text{QLIKE}(RV, \widehat{RV}) = \frac{RV}{\widehat{RV}} - \ln\left(\frac{RV}{\widehat{RV}}\right) - 1$$

| Model Architecture | DM Stat ($q=6$) | Two-Sided $p$-value | DM Stat ($q=3$) | DM Stat ($q=10$) | OOS Evaluation Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LightGBM ML** | **$+9.98$** | **$< 1.0 \times 10^{-15}$** | $+9.86$ | $+10.04$ | Statistically superior to HAR-RV baseline |
| **Lasso ML (FWL Projection)** | **$+6.92$** | **$8.8 \times 10^{-12}$** | $+6.84$ | $+6.96$ | Statistically superior to HAR-RV baseline |
| **ElasticNet ML** | **$+4.29$** | **$2.0 \times 10^{-5}$** | $+4.24$ | $+4.32$ | Statistically superior to HAR-RV baseline |
| **Ridge Regression** | **$+0.43$** | **$0.67$** | $+0.42$ | $+0.43$ | Not statistically distinguishable from HAR-RV |
| **Equal-Weight Blend vs HAR-Log** | **$+1.81$** | **$0.0695$** | $+1.79$ | $+1.83$ | Competitive with HAR-Log ($p > 0.05$) |

### 3.2 Intraday 5-Minute Volatility Corridors

```mermaid
flowchart LR
    A["Raw 5m Traded Bars"] --> B["Intraday Dynamic Jump Engine"]
    B --> C["Full Sample: N=384,334 Bars<br>Width Reduction: 20.94% (30.23 -> 23.90 bps)"]
    B --> D["Calm Session: N=79 Bars<br>Width Reduction: 72.82% (248.27 -> 67.47 bps)<br>Kupiec p=0.4825 | Christoffersen p=0.2347"]
```

- **Full Historical Sample ($N=384,334$ bars, April 2023 to November 2026)**:
  - 1-Sigma Width: **$23.90\text{ bps}$** vs **$30.23\text{ bps}$** for GARCH(1,1)-$t$ (**$20.94\%$ width reduction**).
- **Calm Intraday Session ($N=79$ bars, Nov 25, 2026 11:45 to 18:15 UTC)**:
  - 1-Sigma Full-Width: **$67.47\text{ bps}$** ($\$395.68\text{ USD}$ on $\$58,643.55$ anchor) vs static tunnel **$248.27\text{ bps}$** ($\$1,455.93\text{ USD}$) $\implies$ **$72.82\%$ reduction**.
  - 1-Sigma Radius (Half-Width): **$33.74\text{ bps}$** ($\$197.84\text{ USD}$).
  - Median Pinball Loss ($q=0.50$): Reduced by **$30.57\%$** ($\$58.08 \to \$40.33\text{ USD}$, $N=16$ bars).
  - Empirical 95% Winkler Score: Reduced by **$52.77\%$** ($\$2,912.16 \to \$1,375.37\text{ USD}$; $496.59 \to 234.53\text{ bps}$).
  - Kupiec (1995) POF Test: $LR_{uc} = 0.4931, p = 0.4825$ (Calibrated, fail to reject $H_0$).
  - Static Tunnel Kupiec Test: $LR_{uc} = 13.3991, p = 0.00025$ (Miscalibrated, reject $H_0$).
  - Christoffersen (1998) Independence Test: $LR_{ind} = 1.4123, p = 0.2347$ (No breach clustering).

---

## 4. Cross-Venue Microstructure & Price Discovery

### 4.1 Information Share Bounds & Gonzalo-Granger
We evaluate price discovery between the primary pair: **Binance USDT-M Perpetuals** vs **Hyperliquid Perpetuals** (using executed trade prices and L2 mid quotes; rejecting mark/oracle series):

| Sampling Interval | Hasbrouck Information Share ($IS$) | Gonzalo-Granger ($GG$) | Peak Cross-Correlation Lag | 95% Bootstrap Confidence Interval |
| :---: | :---: | :---: | :---: | :---: |
| **1-Second** | $[65.4\%, 88.9\%]$ | **$76.3\%$** | **0 bars** | $[-3\text{ seconds}, +3\text{ seconds}]$ |
| **1-Minute** | $[3.2\%, 99.6\%]$ | **$100.0\%$** | **0 bars** | $[0\text{ bars}, 0\text{ bars}]$ |

**Microstructure Finding**: While Binance USDT-M Perpetuals dominate long-run price discovery ($GG = 76.3\%\text{--}100\%$), price discovery between Binance and Hyperliquid is **synchronous at sub-minute resolution** (peak lag 0). Claims of multi-minute lead times are artifacts of smoothed mark-price filters.

### 4.2 Pre-Registered Macro Calendar & Placebo Testing
- **Calendar Dataset**: 125 pre-registered FOMC, CPI, and NFP macroeconomic releases with DST-correct UTC timestamps from `zoneinfo("America/New_York")`.
  - **93 included events** (2024–2026, adequate Hyperliquid BTC liquidity).
  - **32 excluded events** (2023, pre-liquidity phase).
- **Matched Placebo Windows**: Non-event days sampled at identical times of day.
- **Paired Sign Test**: **80 of 93 pairs** exhibit higher volatility and volume during macro releases (**$86.0\%$ positive**, $p = 6.22 \times 10^{-13}$).
- **Macro Reaction**: Average volatility jump of **$1.91\times$** and volume expansion of **$2.05\times$** over matched placebos.

### 4.3 Liquidation Cascade Detection
- Identified using Binance Perp returns and volume only (zero circular funding or basis metrics): 19 cascade bars ($|r| \ge 50$ bps, volume $\ge 3\times$ 24h trailing mean).
- Contemporaneous Binance-to-Hyperliquid correlation is **$\rho = 0.9993$** at **lag 0**.
- Case study of Nov 25 14:15 UTC cascade (drop to $\$57,300$): Hyperliquid L2 book depth collapsed by **$64.2\%$**.

---

## 5. Multiple Testing & Quantitative Reality Check

1. **London Close Feature Audit ($M=39$ Trials)**:
   - In-sample OLS nominal $t = +2.364, p = 0.0181$ ($N=1,423$ daily sessions).
   - Fails family-wise multiple testing control: Bonferroni threshold $\alpha = 0.05 / 39 = 0.00128$; Holm step-down threshold $0.00208$.
   - Out-of-sample walk-forward test ($N=917$ days): $DM = +1.0479, p = 0.2950$ (insignificant).
   - **Resolution**: Feature frozen and classified strictly as **hypothesis-generating**; evaluated via forward-test barrier script (`scripts/forward_test_london_close.py`).
2. **Execution Simulation under 7 bps Fee Hurdle ($N=22$ Holdout Days)**:
   - Strategy Net Return: **$-16.47\%$** vs **$-15.42\%$** Buy & Hold.
   - Annualized Strategy Sharpe Ratio: **$-7.96$**.
   - Deflated Sharpe Ratio (DSR): **$p = 9.75 \times 10^{-14}$** ($0.000\%$ probability of true positive Sharpe across 39 trials).
   - **Takeaway**: Raw volatility-timing signals do not clear commercial taker fee hurdles; institutional implementation requires market-making quote execution or fee tier rebates.

---

## 6. Audited Retractions & Empirical Corrections

In accordance with strict empirical hygiene, the 13 historical or unverified claims below have been retracted and corrected:

| # | Retracted Claim | Prior Value / Claim | Audited Finding & Reason for Change ("What we found and why we changed it") |
| :---: | :--- | :--- | :--- |
| **1** | Headline win over HAR-Log at 5% significance | $p < 0.05$ | At $DM = +1.8149$ ($p = 0.0695$), the blend is competitive with HAR-Log but fails $5\%$ significance; we now report it accurately as competitive rather than statistically superior. |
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

## 7. Production Quality & Institutional Tooling

- **Automated Regression Guards (`btc_pipeline/guards.py`)**:
  1. `assert_not_mark_or_oracle`: Rejects smoothed mark or oracle price series from lead-lag models.
  2. `assert_n_reported_with_coverage`: Enforces that every empirical coverage test records sample size $N > 0$.
  3. `compute_and_assert_hac_bandwidth`: Enforces dynamic calculation of Newey-West bandwidth from $T$.
  4. `assert_dst_correct_macro_calendar`: Enforces zero DST conversion errors across all pre-registered macroeconomic events.
  5. `assert_all_doc_claims_in_ledger`: Enforces that all quantitative claims in documentation match entries in `results/claims_ledger.csv`.
- **Test Suite**: 30 passing unit and econometric tests (`pytest tests/`).
