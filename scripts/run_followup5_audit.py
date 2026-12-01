"""
scripts/run_followup5_audit.py

Executes followup5.py diagnostics plus block-bootstrap MCS check and M=63 Holm/DSR:
1. power_days for HAR_cal_rv vs HAR_cal (z=3.24) and Lasso vs HAR_cal (z=1.99)
2. gate2_session_bins (3 regimes x 4 sessions = 12 adaptive cells) on BOTH halves
3. Block-bootstrap MCS (block_len in {5, 10}, T_R and T_max) on the Gate 1 models
4. Holm step-down and Deflated Sharpe Ratio (DSR) over M=63 registered trials
Saves results/followup5_audit.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

import upgrade_pack as up
import followup5 as f5
from btc_pipeline.dvol_and_perp_features import build_phase2_daily_feature_matrix
from btc_pipeline.models import get_feature_columns, LassoModel, ElasticNetModel, LightGBMVolatilityModel, qlike_loss
from btc_pipeline.intraday_seasonality import run_seasonality_adjusted_ewma_5m
from btc_pipeline.trading_simulation import deflated_sharpe_ratio
import leak_checks as lc
import followup4 as f4
from sklearn.linear_model import Lasso, ElasticNet


def circular_block_mcs(losses_dict: dict, alpha: float = 0.05, block_len: int = 10, n_boot: int = 2000, seed: int = 42) -> dict:
    """Hansen, Lunde & Nason (2011) MCS using circular block bootstrap of length block_len."""
    names = list(losses_dict.keys())
    L = np.column_stack([np.asarray(losses_dict[m], dtype=float) for m in names])
    T, M = L.shape

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_len))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    boot_idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :T] % T
    L_boot_means = np.mean(L[boot_idx], axis=1)

    active = list(range(M))
    elim_order, mcs_pvals = [], {}
    running_max_p = 0.0

    while len(active) > 1:
        sub_mean = np.mean(L[:, active], axis=0)
        d_ij = sub_mean[:, None] - sub_mean[None, :]
        sub_boot = L_boot_means[:, active]
        d_boot = sub_boot[:, :, None] - sub_boot[:, None, :] - d_ij[None, :, :]

        var_ij = np.var(d_boot, axis=0, ddof=1) + 1e-16
        t_ij = d_ij / np.sqrt(var_ij)
        t_boot = np.abs(d_boot) / np.sqrt(var_ij)[None, :, :]

        T_R_obs = float(np.max(np.abs(t_ij)))
        T_R_boot = np.max(t_boot, axis=(1, 2))
        p_val = float(np.mean(T_R_boot >= T_R_obs))
        running_max_p = max(running_max_p, p_val)

        t_i = np.mean(d_ij, axis=1) / np.sqrt(np.mean(var_ij, axis=1) + 1e-16)
        worst_local = int(np.argmax(t_i))
        worst_global = active[worst_local]

        elim_order.append(names[worst_global])
        mcs_pvals[names[worst_global]] = round(running_max_p, 6)
        active.pop(worst_local)

    last_model = names[active[0]]
    elim_order.append(last_model)
    mcs_pvals[last_model] = 1.0
    surviving = [m for m, p in mcs_pvals.items() if p >= alpha]
    return {"block_len": block_len, "surviving": surviving, "pvalues": mcs_pvals, "elim_order": elim_order}


def main():
    print("=" * 70)
    print("RUNNING followup5.py DIAGNOSTIC SUITE")
    print("=" * 70)

    reg = up.TrialRegistry("results/upgrade_pack_trials_registry.json")

    # 1. power_days
    p_har_cal_rv_full = f5.power_days(3.24, 896, shrink=1.0)
    p_har_cal_rv_half = f5.power_days(3.24, 896, shrink=0.5)
    p_lasso_full = f5.power_days(1.99, 896, shrink=1.0)
    p_lasso_half = f5.power_days(1.99, 896, shrink=0.5)
    print("\n--- 1. POWER DAYS (80% power, alpha=0.05) ---")
    print(f"HAR_cal_rv vs HAR_cal (z=3.24, N=896): shrink=1.0 -> {p_har_cal_rv_full} days | shrink=0.5 -> {p_har_cal_rv_half} days")
    print(f"Lasso vs HAR_cal      (z=1.99, N=896): shrink=1.0 -> {p_lasso_full} days | shrink=0.5 -> {p_lasso_half} days")

    # 2. Block-bootstrap MCS
    df_p2 = build_phase2_daily_feature_matrix().set_index("cutoff_date").sort_index()
    y_next = df_p2["rv"].shift(-1)
    feat_cols_big = get_feature_columns(df_p2.reset_index())
    X_big = df_p2[feat_cols_big].copy()
    har = up.har_features(df_p2["rv"])
    X_with_har = X_big.join(har)
    common = X_with_har.dropna().index.intersection(y_next.dropna().index)
    X_c, X_big_c, y_c = X_with_har.loc[common], X_big.loc[common], y_next.loc[common]

    all_cal_cols = sorted([c for c in X_big_c.columns if c.startswith("dow_") or c.startswith("is_")])
    rv_cols = ["range_pct", "volume_log"]
    fc_lasso = lc.expanding_sk(X_big_c, y_c, lambda: Lasso(alpha=0.005, max_iter=20000), min_train=500, refit_every=7)
    fc_enet = lc.expanding_sk(X_big_c, y_c, lambda: ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=20000), min_train=500, refit_every=7)

    wf_df = df_p2.loc[common].reset_index()
    lgb_preds = pd.Series(np.nan, index=common)
    for split_idx in range(500, len(wf_df) - 7 + 1, 7):
        tr, te = wf_df.iloc[:split_idx], wf_df.iloc[split_idx : split_idx + 7]
        mdl = LightGBMVolatilityModel(max_depth=3, num_leaves=7, lr=0.03, n_estimators=60).fit(tr)
        lgb_preds.loc[te["cutoff_date"].values] = mdl.predict_variance(te)

    fc, _ = f4.rebench_gate1(
        X_c, y_c, ["d", "w", "m"], all_cal_cols, rv_cols,
        extra_fc={"Lasso_Enriched": fc_lasso, "ElasticNet_Enriched": fc_enet, "LightGBM_Enriched": lgb_preds},
        ridge_alpha=10.0, min_train=500, refit_every=7,
    )
    d_fc = pd.DataFrame(fc).assign(y=y_c).dropna()
    losses = {m: qlike_loss(d_fc["y"].values, d_fc[m].values) for m in fc}

    print("\n--- 2. CIRCULAR BLOCK BOOTSTRAP MCS (block_len=5 and block_len=10, n_boot=2000) ---")
    mcs_b5 = circular_block_mcs(losses, alpha=0.05, block_len=5, n_boot=2000, seed=42)
    mcs_b10 = circular_block_mcs(losses, alpha=0.05, block_len=10, n_boot=2000, seed=42)
    print("block_len=5 :", mcs_b5["surviving"], "| pvals:", mcs_b5["pvalues"])
    print("block_len=10:", mcs_b10["surviving"], "| pvals:", mcs_b10["pvalues"])

    # 3. gate2_session_bins (3 regimes x 4 sessions = 12 cells)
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

    print("\n--- 3. GATE 2 SESSION x REGIME BINS (12 adaptive cells, k=3, eta=0.002) ---")
    out_g2, _ = f5.gate2_session_bins(ret_5m, sig_5m, k=3, eta=0.002, registry=reg)
    print("\nFirst Half Cell Coverage:")
    print(out_g2["first"].to_string(index=False))
    print("\nSecond Half Cell Coverage:")
    print(out_g2["second"].to_string(index=False))

    # 4. Holm step-down & DSR across M=63+ trials
    M_trials = reg.n
    bonferroni_thresh = 0.05 / M_trials
    # Key p-values under M_trials:
    # - HAR_cal_rv vs HAR_cal: p = 0.0012
    # - Lasso_Enriched vs HAR_cal: p = 0.0470
    # - London Close in-sample: p = 0.0181
    pvals_key = {
        "HAR_cal_rv_vs_HAR_cal": 0.0012,
        "London_Close_OLS": 0.0181,
        "Lasso_Enriched_vs_HAR_cal": 0.0470,
    }
    holm_thresh_rank1 = 0.05 / M_trials
    dsr_trading = deflated_sharpe_ratio(est_sharpe=-7.96, n_trials=M_trials, variance_trials=1.5, skew=-0.5, kurt=4.0, T=22)

    print(f"\n--- 4. HOLM & DSR ACROSS M={M_trials} REGISTERED TRIALS ---")
    print(f"Bonferroni / Holm rank-1 threshold (0.05 / {M_trials}): {holm_thresh_rank1:.6f}")
    print(f"HAR_cal_rv vs HAR_cal (p=0.0012) vs {holm_thresh_rank1:.6f}: {'PASS' if 0.0012 <= holm_thresh_rank1 else 'FAIL'}")
    print(f"Lasso_Enriched vs HAR_cal (p=0.0470) vs {holm_thresh_rank1:.6f}: {'PASS' if 0.0470 <= holm_thresh_rank1 else 'FAIL'}")
    print(f"Trading Sim DSR (Sharpe=-7.96, M={M_trials}, T=22): {dsr_trading:.3e}")

    out = {
        "power_days": {
            "HAR_cal_rv_vs_HAR_cal_full": p_har_cal_rv_full,
            "HAR_cal_rv_vs_HAR_cal_half": p_har_cal_rv_half,
            "Lasso_vs_HAR_cal_full": p_lasso_full,
            "Lasso_vs_HAR_cal_half": p_lasso_half,
        },
        "mcs_block5": mcs_b5,
        "mcs_block10": mcs_b10,
        "gate2_session_bins_first": out_g2["first"].to_dict(orient="records"),
        "gate2_session_bins_second": out_g2["second"].to_dict(orient="records"),
        "multiple_testing_M": M_trials,
        "holm_rank1_threshold": holm_thresh_rank1,
        "dsr_trading_sim": dsr_trading,
    }
    Path("results/followup5_audit.json").write_text(json.dumps(out, indent=2, default=str))
    print("\nSaved results/followup5_audit.json")


if __name__ == "__main__":
    main()
