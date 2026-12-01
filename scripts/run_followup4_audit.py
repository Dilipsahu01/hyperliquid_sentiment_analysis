"""
scripts/run_followup4_audit.py

Executes all diagnostics from followup4.py and the user's Gate 1 / Gate 2 follow-up checks:
1. rebench_gate1 (HAR, HAR_cal, HAR_cal_rv + Lasso_Enriched, ElasticNet_Enriched, LightGBM_Enriched)
2. Hansen SPA, 95% MCS, and Giacomini-White CPA with HAR_cal (and HAR_cal_rv) as benchmark
3. dow-vs-events split via add_one_in
4. Vol-timing comparison against HAR_cal (vt_vs_constant)
5. dq_coefs on base config's second half + session_cell_coverage on second half of base config
6. Register new trials in TrialRegistry
Saves results/followup4_audit.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, ElasticNet

import upgrade_pack as up
import leak_checks as lc
import followup3 as f3
import followup4 as f4
from btc_pipeline.dvol_and_perp_features import build_phase2_daily_feature_matrix
from btc_pipeline.models import get_feature_columns, LightGBMVolatilityModel, qlike_loss
from btc_pipeline.model_comparison import hansen_spa_test, model_confidence_set, giacomini_white_cpa_test
from btc_pipeline.intraday_seasonality import run_seasonality_adjusted_ewma_5m


def main():
    print("=" * 70)
    print("RUNNING followup4.py DIAGNOSTIC SUITE")
    print("=" * 70)

    reg = up.TrialRegistry("results/upgrade_pack_trials_registry.json")

    df_p2 = build_phase2_daily_feature_matrix().set_index("cutoff_date").sort_index()
    df_p2["dvol"] = df_p2["dvol_close"]
    y_next = df_p2["rv"].shift(-1)

    # Keep exact feature set without joining d/w/m into X_big (consistent with leak_checks.py)
    feat_cols_big = get_feature_columns(df_p2.reset_index())
    X_big = df_p2[feat_cols_big].copy()
    har = up.har_features(df_p2["rv"])
    X_with_har = X_big.join(har)

    common = X_with_har.dropna().index.intersection(y_next.dropna().index)
    X_c = X_with_har.loc[common]
    X_big_c = X_big.loc[common]
    y_c = y_next.loc[common]

    all_cal_cols = sorted([c for c in X_big_c.columns if c.startswith("dow_") or c.startswith("is_")])
    dow_cols = sorted([c for c in all_cal_cols if c.startswith("dow_") or c in {"is_friday", "is_sunday", "is_monday", "is_weekend"}])
    ev_cols = sorted([c for c in all_cal_cols if c not in dow_cols])
    rv_cols = ["range_pct", "volume_log"]

    # Build ML forecasts on the exact same common index
    fc_lasso = lc.expanding_sk(X_big_c, y_c, lambda: Lasso(alpha=0.005, max_iter=20000), min_train=500, refit_every=7)
    fc_enet = lc.expanding_sk(X_big_c, y_c, lambda: ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=20000), min_train=500, refit_every=7)

    # LightGBM expanding forecast on common index
    wf_df = df_p2.loc[common].reset_index()
    lgb_preds = pd.Series(np.nan, index=common)
    for split_idx in range(500, len(wf_df) - 7 + 1, 7):
        tr = wf_df.iloc[:split_idx]
        te = wf_df.iloc[split_idx : split_idx + 7]
        mdl = LightGBMVolatilityModel(max_depth=3, num_leaves=7, lr=0.03, n_estimators=60).fit(tr)
        lgb_preds.loc[te["cutoff_date"].values] = mdl.predict_variance(te)

    # 1. rebench_gate1
    fc, tbl_g1 = f4.rebench_gate1(
        X_c, y_c, ["d", "w", "m"], all_cal_cols, rv_cols,
        extra_fc={
            "Lasso_Enriched": fc_lasso,
            "ElasticNet_Enriched": fc_enet,
            "LightGBM_Enriched": lgb_preds,
        },
        ridge_alpha=10.0, min_train=500, refit_every=7,
    )
    print("\n--- 1. REBENCH GATE 1 (vs HAR_cal and HAR_cal_rv) ---")
    print(tbl_g1.to_string(index=False))

    # Align common valid evaluation rows for SPA, MCS, GW
    d_fc = pd.DataFrame(fc).assign(y=y_c).dropna()
    losses = {m: qlike_loss(d_fc["y"].values, d_fc[m].values) for m in fc}
    state_rv = df_p2.loc[d_fc.index, "rv"].values

    spa_vs_cal = hansen_spa_test(losses["HAR_cal"], {m: l for m, l in losses.items() if m != "HAR_cal"}, n_boot=1000, seed=42)
    spa_vs_cal_rv = hansen_spa_test(losses["HAR_cal_rv"], {m: l for m, l in losses.items() if m != "HAR_cal_rv"}, n_boot=1000, seed=42)
    mcs_res = model_confidence_set(losses, alpha=0.05, n_boot=1000, seed=42)

    gw_vs_cal = {}
    for m in ["Lasso_Enriched", "ElasticNet_Enriched", "LightGBM_Enriched", "HAR_cal_rv"]:
        gw_vs_cal[m] = giacomini_white_cpa_test(losses["HAR_cal"], losses[m], state_instrument=state_rv)

    print("\n--- 2. SPA / MCS / GW WITH HAR_cal AS BENCHMARK ---")
    print(f"Hansen SPA vs HAR_cal: stat={spa_vs_cal['spa_stat']:.4f}, best={spa_vs_cal['best_candidate']}, p_consistent={spa_vs_cal['p_consistent']:.4f}")
    print(f"Hansen SPA vs HAR_cal_rv: stat={spa_vs_cal_rv['spa_stat']:.4f}, best={spa_vs_cal_rv['best_candidate']}, p_consistent={spa_vs_cal_rv['p_consistent']:.4f}")
    print(f"95% MCS Surviving Models: {mcs_res['surviving_models']}")
    print("MCS p-values:", mcs_res["mcs_pvalues"])
    for m, g in gw_vs_cal.items():
        print(f"GW CPA ({m} vs HAR_cal): Wald={g['gw_wald_stat']:.3f}, p={g['p_value']:.4f}")

    # 3. dow vs events split
    print("\n--- 3. DOW vs EVENTS SPLIT (add_one_in on HAR d,w,m) ---")
    t_dow_ev = f3.add_one_in(X_c, y_c, ["d", "w", "m"], {"dow": dow_cols, "events": ev_cols}, ridge_alpha=10.0, min_train=500, refit_every=7)
    print(t_dow_ev.to_string(index=False))

    # 4. Vol-timing re-check against HAR_cal
    ret_next = (df_p2["daily_ret"].shift(-1) / 100.0).loc[d_fc.index]
    print("\n--- 4. VOL-TIMING vs CONSTANT LEVERAGE (HAR_cal & HAR_cal_rv) ---")
    vt_cal = lc.vt_vs_constant(ret_next, fc["HAR_cal"].loc[d_fc.index], buffer=0.30, halflife=5, cost_bps=7.0)
    vt_cal_rv = lc.vt_vs_constant(ret_next, fc["HAR_cal_rv"].loc[d_fc.index], buffer=0.30, halflife=5, cost_bps=7.0)
    print("HAR_cal:", vt_cal)
    print("HAR_cal_rv:", vt_cal_rv)

    # 5. Gate 2 base config second-half dq_coefs + session_cell_coverage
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

    _, store_g2 = f3.gate2_final(ret_5m, sig_5m, k=3, eta=0.002)
    miss_base, half_base, bins_base, _ = store_g2["base"]
    cut = len(miss_base) // 2

    print("\n--- 5. GATE 2 BASE CONFIG (k=3, eta=0.002) SECOND HALF: DQ_COEFS & SESSION_CELL_COVERAGE ---")
    dq_z_base_2nd = lc.dq_coefs(miss_base[cut:], np.log(half_base[cut:]))
    print("DQ Z-scores (base, second half):\n", dq_z_base_2nd)
    sess_cells = f4.session_cell_coverage(miss_base[cut:], idx_5m[cut:], bins_base[cut:])
    print("\nSession x Regime Coverage (base, second half):")
    print(sess_cells.to_string(index=False))

    # Register new trials
    for tname in ["rebench_HAR_cal", "rebench_HAR_cal_rv", "ablate_dow_only", "ablate_events_only"]:
        reg.add(tname, "added in followup4")

    out = {
        "rebench_gate1": tbl_g1.to_dict(orient="records"),
        "hansen_spa_vs_har_cal": spa_vs_cal,
        "hansen_spa_vs_har_cal_rv": spa_vs_cal_rv,
        "mcs_95": mcs_res,
        "gw_cpa_vs_har_cal": gw_vs_cal,
        "dow_vs_events": t_dow_ev.to_dict(orient="records"),
        "vt_vs_constant_har_cal": vt_cal,
        "vt_vs_constant_har_cal_rv": vt_cal_rv,
        "dq_z_scores_base_second_half": dq_z_base_2nd.to_dict(),
        "session_cell_coverage_base_second_half": sess_cells.to_dict(orient="records"),
        "total_trials_registered": reg.n,
    }
    Path("results/followup4_audit.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nTotal trials registered: {reg.n}")
    print("Saved results/followup4_audit.json")


if __name__ == "__main__":
    main()
