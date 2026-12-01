# Institutional Quantitative Research Pitch: BTC Volatility & Cross-Venue Microstructure

**Venues & Feeds**: Binance Spot/USDT-M Perps | Deribit DVOL | Hyperliquid L1/L2  
**Audit Basis**: [`results/claims_ledger.csv`](results/claims_ledger.csv) (`38 Verified | 13 Retracted`) | **Tests**: `40/40` passing (`pytest tests/`)  
**Pre-Registration**: [`results/forward_preregistration.json`](results/forward_preregistration.json) (Amendment 1, `sha256: 12b9ad3e...`)

---

## 1. The Core Thesis & Audited Bottom Line

In 24/7 digital asset markets, **first moments (returns/direction) are near-efficient and unforecastable**, while **second moments (volatility, weekday/diurnal liquidity cycles, and tail corridors) are strongly structured**. Every claim below is script-verified and leakage-tested:

1. **Daily Volatility (`HAR_cal_rv` Primary Model, $N=896$ OOS Days)**:
   - A parsimonious 17-feature Ridge (`HAR(d,w,m)` + weekday/calendar flags + `range_pct` + `volume_log`) achieves **QLIKE $= 0.2796$**, beating plain `HAR-RV` ($0.4129$, $DM = +7.11$), `Deribit_DVOL` ($0.4604$–$0.4646$), and `HAR_cal` ($0.2916$, $DM = +3.24, p = 0.0012$, Hansen SPA $p = 0.0040$).
   - **Feature Attribution**: $88\%$ of the `0.41 -> 0.28` drop comes from weekday/weekend seasonality (`base+dow = 0.2908`); `Lasso_Enriched` ($0.2752$) is statistically indistinguishable from `HAR_cal_rv` ($p = 0.5331$).
   - **Leakage Cleared**: `rv_ann`, `range_pct`, `volume_log` are strictly cut at `21:00 UTC`; `dvol_close` is lagged `t-1`; corrected `lag_placebo` retains $77.6\%\text{--}78.6\%$ of gain across lags 1–5.
2. **Intraday 5-Minute 95% Risk Corridors ($N=384,334$ Bars)**:
   - Causal 288-slot diurnal adjustment + causal MZ shrinkage ($b = 0.900$) + 12 adaptive `regime x session` Mondrian cells ($k=3, \eta=0.002$) achieves **`0 of 12` cells off target** in the second half ($N=192,167$), passing Kupiec ($p = 0.6957$), 1-hour thinned Christoffersen ($p = 0.4545$), and 1-hour thinned DQ ($p = 0.0631$). Raw 5m hit clustering (`hit_lag1` $z = 20.38$) is documented as a known limitation.
3. **Cross-Venue Price Discovery ($N=4,045$ 1m Bars + 1s/5s/10s Grids)**:
   - Binance USDT-M Perps lead long-run discovery ($GG = 76.3\%\text{--}100\%$, $IS = [65.4\%, 88.9\%]$), but Binance and Hyperliquid synchronize at **lag 0** (95% CI $[-3\text{s}, +3\text{s}]$; cascades $\rho = 0.9993$).
   - Calendar 1s slicing induces spurious $\rho_1 = +0.0862$ ($VR(60) = 1.3541$), which reverses to Roll bid-ask bounce on tick trades ($VR(60) = 0.6170$) and pure martingality on L2 mid ($VR(60) = 0.9979, p = 0.529$).
4. **Honest Negative Results**:
   - **Returns**: Unforecastable vs Zero-Drift RW ($R^2_{\text{OOS}} = -0.0731$, ROC-AUC $= 0.5321$).
   - **Vol-Targeting**: Does not beat constant leverage after 7 bps fees/slippage (`timing_minus_const = -0.0873` to `-0.0886`).
   - **London Close**: Hypothesis-generating only (OOS $DM = +1.0479, p = 0.2950$).

---

## 2. Audited Retractions (13 Historical Claims Corrected)

| # | Retracted Claim | Audited Correction ("What we found and why we changed it") |
| :---: | :--- | :--- |
| **1** | Headline win over HAR-Log ($p<0.05$) | $DM = +1.8149$ ($p = 0.0695$) fails $5\%$ significance; reported as competitive. |
| **2** | HAC bandwidth $= 2$ for $T=889$ | Formula $\lfloor 4(889/100)^{2/9} \rfloor = 6$; bandwidth 2 understated HAC variance. |
| **3** | 72.8% band reduction on 4-year sample | $72.82\%$ was on calm $N=79$ session; full-sample ($N=384,334$) reduction vs GARCH is $20.94\%$. |
| **4** | Winkler $\$1,682 \to \$512$ USD | Unverified chat artifact; verified $N=79$ reduction is $\$2,912.16 \to \$1,375.37$ ($52.77\%$). |
| **5** | 5m 2-sigma liquidation margin model | Breaches ~13 times/day; margin tiers are statutory clearinghouse rules. |
| **6** | London Close ex-ante alpha | Fails Bonferroni/Holm across trials and fails OOS ($p = 0.2950$); hypothesis-generating only. |
| **7** | Vol bands set clearinghouse margins | Clearinghouses set fixed statutory tiers, not statistical trader corridors. |
| **8** | Binance leads Hyperliquid by 60–120s | Artifact of 150s EMA mark price; executed trades synchronize at lag 0 (95% CI $[-3\text{s}, +3\text{s}]$). |
| **9** | HL perps lead spot in cascades | Confounded instrument leverage with venue discovery; perp-to-perp discovery is lag 0. |
| **10** | Forward logger as data moat | Hyperliquid data is public via requester-pays `s3://hyperliquid-archive` and public APIs. |
| **11** | Executable macro lead alpha | Quote-level L2 markouts unavailable locally without paid S3 egress. |
| **12** | FTX aftermath in 917-day sample | Original sample began Jan 2023 (FTX collapsed Nov 2022; extended to 2019 in Phase 2). |
| **13** | 7 bps market-maker savings | Was simulated taker fee/slippage hurdle, not a quote markout curve. |
