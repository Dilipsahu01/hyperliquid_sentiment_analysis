"""
scripts/run_followup3_audit.py

Executes all 4 diagnostics from followup3.py:
1. add_one_in (HAR + calendar, range_volume, dvol_vrp, fng, calendar+range_volume)
2. Corrected lag_placebo (calendar dummies excluded from cols_to_lag)
3. gate2_final (fixed k=3, eta=0.002 across base, +us_open, +recent_miss, +both)
4. realized_vol_stability (return-free CV of rolling realized vol)
Saves results/followup3_audit.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

import upgrade_pack as up
import leak_checks as lc
import followup3 as f3
from btc_pipeline.dvol_and_perp_features import build_phase2_daily_feature_matrix
from btc_pipeline.models import get_feature_columns
from btc_pipeline.intraday_seasonality import run_seasonality_adjusted_ewma_5m


def main():
    print("=" * 70)
    print("RUNNING followup3.py DIAGNOSTIC SUITE")
    print("=" * 70)

    reg = up.TrialRegistry("results/upgrade_pack_trials_registry.json")

    df_p2 = build_phase2_daily_feature_matrix().set_index("cutoff_date").sort_index()
    df_p2["dvol"] = df_p2["dvol_close"]
    y_next = df_p2["rv"].shift(-1)

    har = up.har_features(df_p2["rv"])
    df_p2 = df_p2.join(har)

    feat_cols_big = get_feature_columns(df_p2.reset_index())
    X_big = df_p2[feat_cols_big].copy()
    common = X_big.dropna().index.intersection(y_next.dropna().index)
    X_c = X_big.loc[common]
    y_c = y_next.loc[common]

    # Identify all calendar columns
    dow_cols = [c for c in X_c.columns if c.startswith("dow_") or c.startswith("is_")]
    cal_cols = sorted(list(set(dow_cols)))
    groups = {
        "calendar": cal_cols,
        "range_volume": ["range_pct", "volume_log"],
        "dvol_vrp": ["dvol_close", "vrp_dvol_minus_rv"],
        "fng": ["fng_val", "fng_diff1"],
        "calendar+range_volume": cal_cols + ["range_pct", "volume_log"],
    }

    # 1. add_one_in
    print("\n--- 1. ADD-ONE-IN ABLATION (Ridge on HAR + one group at a time) ---")
    t_add = f3.add_one_in(X_c, y_c, ["d", "w", "m"], groups, ridge_alpha=10.0, min_train=500, refit_every=7)
    print(t_add.to_string(index=False))

    # 2. Corrected lag_placebo (calendar columns NOT lagged)
    print("\n--- 2. CORRECTED LAG PLACEBO (calendar columns excluded from lag) ---")
    non_lag_cols = set(["d", "w", "m", "rv", "rv_w", "rv_m", "rv_7d", "rv_30d", "rv_ann", "rv_ann_w", "rv_ann_m", "rv_ann_7d", "rv_ann_30d"] + cal_cols)
    cross_cols = [c for c in X_c.columns if c not in non_lag_cols]
    har_fc = up.expanding_log_ridge(X_c[["d", "w", "m"]], y_c, min_train=500, refit_every=7, alpha=10.0)
    t_lag = lc.lag_placebo(
        X_c, y_c, lambda: Lasso(alpha=0.005, max_iter=20000),
        cross_cols, har_fc=har_fc, lags=(0, 1, 2, 5), min_train=500, refit_every=7,
    )
    print(t_lag.to_string())

    # 3. realized_vol_stability
    lasso_fc = lc.expanding_sk(X_c, y_c, lambda: Lasso(alpha=0.005, max_iter=20000), min_train=500, refit_every=7)
    ret_next = (df_p2["daily_ret"].shift(-1) / 100.0).loc[common]
    print("\n--- 3. REALIZED VOL STABILITY (return-free CV of rolling 30d vol) ---")
    rvs_har = f3.realized_vol_stability(ret_next, har_fc, buffer=0.30, halflife=5, cost_bps=7.0)
    rvs_las = f3.realized_vol_stability(ret_next, lasso_fc, buffer=0.30, halflife=5, cost_bps=7.0)
    print("HAR:", rvs_har)
    print("Lasso_Enriched:", rvs_las)

    # 4. gate2_final (fixed k=3, eta=0.002)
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

    print("\n--- 4. GATE 2 FINAL (fixed k=3, eta=0.002; judge on 'second' rows) ---")
    tbl_g2, store_g2 = f3.gate2_final(ret_5m, sig_5m, k=3, eta=0.002, registry=reg)
    print(tbl_g2.to_string(index=False))

    # Print DQ z-scores & worst cells for +both
    miss_b, half_b, bins_b, hours_b = store_g2["+both"]
    cut = len(miss_b) // 2
    dq_z_both = lc.dq_coefs(miss_b[cut:], np.log(half_b[cut:]))
    w_cells_both = lc.worst_cells(miss_b[cut:], hours_b[cut:], bins_b[cut:])
    print("\nDQ Z-scores (+both, second half):\n", dq_z_both)
    print("\nWorst cells (+both, second half):\n", w_cells_both)

    out = {
        "calendar_cols_used": cal_cols,
        "add_one_in": t_add.to_dict(orient="records"),
        "corrected_lag_placebo": t_lag.reset_index().to_dict(orient="records"),
        "realized_vol_stability": {"HAR": rvs_har, "Lasso_Enriched": rvs_las},
        "gate2_final": tbl_g2.to_dict(orient="records"),
        "dq_z_scores_both_second": dq_z_both.to_dict(),
        "worst_cells_both_second": w_cells_both.reset_index().to_dict(orient="records"),
    }
    Path("results/followup3_audit.json").write_text(json.dumps(out, indent=2, default=str))
    print("\nSaved results/followup3_audit.json")


if __name__ == "__main__":
    main()
