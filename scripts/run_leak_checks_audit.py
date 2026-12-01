"""
scripts/run_leak_checks_audit.py

Executes all 6 diagnostics from leak_checks.py against our local datasets
and saves the structured output to results/leak_checks_audit.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

import upgrade_pack as up
import leak_checks as lc
from btc_pipeline.dvol_and_perp_features import build_phase2_daily_feature_matrix
from btc_pipeline.models import get_feature_columns
from btc_pipeline.intraday_seasonality import run_seasonality_adjusted_ewma_5m


def main():
    print("=" * 70)
    print("RUNNING leak_checks.py DIAGNOSTIC SUITE")
    print("=" * 70)

    reg = up.TrialRegistry("results/upgrade_pack_trials_registry.json")

    df_p2 = build_phase2_daily_feature_matrix().set_index("cutoff_date").sort_index()
    df_p2["dvol"] = df_p2["dvol_close"]
    y_next = df_p2["rv"].shift(-1)

    extra_cols = ["funding_rate_8h", "perp_basis_bps", "is_macro_event_day", "sqrt_rq", "rv_pos", "rv_neg"]
    X_small = up.har_features(df_p2["rv"]).join(
        np.log((df_p2["dvol"] / 100.0) ** 2 / 365.0).rename("dvol")
    ).join(df_p2[extra_cols])

    feat_cols_big = get_feature_columns(df_p2.reset_index())
    X_big = df_p2[feat_cols_big].copy()

    common = X_small.dropna().index.intersection(X_big.dropna().index).intersection(y_next.dropna().index)
    X_small_c = X_small.loc[common]
    X_big_c = X_big.loc[common]
    y_c = y_next.loc[common]

    # 1. two_by_two
    print("\n--- 1. TWO-BY-TWO (Ridge/Lasso x Small/Big) ---")
    t2x2 = lc.two_by_two(X_small_c, X_big_c, y_c, lasso_alpha=0.005, ridge_alpha=10.0, min_train=500, refit_every=7)
    print(t2x2.to_string(index=False))

    # 2. lag_placebo
    print("\n--- 2. LAG PLACEBO (0, 1, 2, 5 extra days on non-HAR columns) ---")
    own_har = {"rv", "rv_w", "rv_m", "rv_7d", "rv_30d", "rv_ann", "rv_ann_w", "rv_ann_m", "rv_ann_7d", "rv_ann_30d"}
    cross_cols = [c for c in X_big_c.columns if c not in own_har]
    har_fc = up.expanding_log_ridge(up.har_features(df_p2["rv"]).loc[common], y_c, min_train=500, refit_every=7, alpha=10.0)
    t_lag = lc.lag_placebo(
        X_big_c, y_c, lambda: Lasso(alpha=0.005, max_iter=20000),
        cross_cols, har_fc=har_fc, lags=(0, 1, 2, 5), min_train=500, refit_every=7,
    )
    print(t_lag.to_string())

    # 3. lasso_report
    print("\n--- 3. LASSO FEATURE & GROUP REPORT ---")
    lc.lasso_report(X_big_c, y_c, alpha=0.005, group_of=lambda c: c.split("_")[0], top=15)

    # 4. calibration_report
    lasso_fc = lc.expanding_sk(X_big_c, y_c, lambda: Lasso(alpha=0.005, max_iter=20000), min_train=500, refit_every=7)
    print("\n--- 4. CALIBRATION BY YEAR: HAR vs Lasso_Enriched ---")
    cal_har = lc.calibration_report(y_c, har_fc)
    cal_las = lc.calibration_report(y_c, lasso_fc)
    print("HAR:\n", cal_har.to_string(index=False))
    print("Lasso_Enriched:\n", cal_las.to_string(index=False))

    # 5. vt_vs_constant
    ret_next = (df_p2["daily_ret"].shift(-1) / 100.0).loc[common]
    print("\n--- 5. VOL-TIMING VS CONSTANT LEVERAGE (buffer=0.30, halflife=5, cost=7bps) ---")
    vt_h = lc.vt_vs_constant(ret_next, har_fc, buffer=0.30, halflife=5, cost_bps=7.0)
    vt_l = lc.vt_vs_constant(ret_next, lasso_fc, buffer=0.30, halflife=5, cost_bps=7.0)
    print("HAR:", vt_h)
    print("Lasso_Enriched:", vt_l)

    # 6. gate2_grid + dq_coefs + worst_cells
    df_5m = pd.read_parquet("data/btc_5m_2023_2026.parquet").copy()
    df_5m["open_time"] = pd.to_datetime(df_5m["open_time"], utc=True)
    df_5m = df_5m.sort_values("open_time").reset_index(drop=True)
    df_5m["ret_dec"] = np.log(df_5m["close"].astype(float)).diff()
    df_5m = df_5m.dropna(subset=["ret_dec"]).reset_index(drop=True)

    sig_bps, _ = run_seasonality_adjusted_ewma_5m(df_5m["open_time"], df_5m["ret_dec"].values * 10000.0)
    warmup = max(288, len(df_5m) - 384334)
    idx_5m = pd.DatetimeIndex(df_5m["open_time"].iloc[warmup:])
    ret_5m = pd.Series(df_5m["ret_dec"].values[warmup:], index=idx_5m)
    sig_5m = pd.Series(sig_bps[warmup:] / 10000.0, index=idx_5m)

    print("\n--- 6. GATE 2 FIRST-HALF / SECOND-HALF GRID (k in {3,5}, eta in {0.002, 0.005, 0.01}) ---")
    tbl, store = lc.gate2_grid(ret_5m, sig_5m, registry=reg)
    print(tbl.to_string(index=False))

    miss, half, bins, hours = store[(3, 0.005)]
    dq_z = lc.dq_coefs(miss, np.log(half))
    w_cells = lc.worst_cells(miss, hours, bins)
    print("\nDQ Regressor Z-scores (k=3, eta=0.005):\n", dq_z)
    print("\nWorst (hour, regime) cells (k=3, eta=0.005):\n", w_cells)

    out = {
        "two_by_two": t2x2.to_dict(orient="records"),
        "lag_placebo": t_lag.reset_index().to_dict(orient="records"),
        "calibration_har": cal_har.to_dict(orient="records"),
        "calibration_lasso": cal_las.to_dict(orient="records"),
        "vt_vs_constant_har": vt_h,
        "vt_vs_constant_lasso": vt_l,
        "gate2_grid": tbl.to_dict(orient="records"),
        "dq_z_scores_k3_eta005": dq_z.to_dict(),
        "worst_cells_k3_eta005": w_cells.reset_index().to_dict(orient="records"),
    }
    Path("results/leak_checks_audit.json").write_text(json.dumps(out, indent=2, default=str))
    print("\nSaved results/leak_checks_audit.json")


if __name__ == "__main__":
    main()
