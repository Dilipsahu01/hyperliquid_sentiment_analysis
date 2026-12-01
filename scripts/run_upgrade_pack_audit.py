"""
scripts/run_upgrade_pack_audit.py

Runs upgrade_pack.py (Parts A, B, C, D) against our local datasets and models,
saving reproducible results to results/upgrade_pack_audit.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

import upgrade_pack as up
from btc_pipeline.dvol_and_perp_features import build_phase2_daily_feature_matrix
from btc_pipeline.models import LassoModel, get_feature_columns
from btc_pipeline.intraday_seasonality import run_seasonality_adjusted_ewma_5m


def main():
    print("=" * 70)
    print("RUNNING upgrade_pack.py AGAINST PROJECT DATA")
    print("=" * 70)

    # Seed TrialRegistry with existing 39 trials + new ones
    reg_path = Path("results/upgrade_pack_trials_registry.json")
    if reg_path.exists():
        reg_path.unlink()
    reg = up.TrialRegistry(str(reg_path))
    with open("results/trial_registry.json") as f:
        existing_trials = json.load(f)
    for t in existing_trials:
        reg.add(t.get("trial_id", t.get("model_name", str(t))), "legacy_39")

    # ------------------------------------------------------------------ PART A
    df_p2 = build_phase2_daily_feature_matrix()
    df_p2 = df_p2.set_index("cutoff_date").sort_index()
    df_p2["dvol"] = df_p2["dvol_close"]
    extra_cols = ["funding_rate_8h", "perp_basis_bps", "is_macro_event_day", "sqrt_rq", "rv_pos", "rv_neg"]

    fc, y_next = up.run_baselines(df_p2, extra_cols=extra_cols, min_train=500, refit_every=7, alpha=10.0, registry=reg)

    # Add our walk-forward Lasso_Enriched forecast on the exact same common sample
    wf_df = df_p2.reset_index()
    feat_cols = get_feature_columns(wf_df)
    lasso_preds = pd.Series(np.nan, index=df_p2.index)
    for split_idx in range(500, len(wf_df) - 7 + 1, 7):
        tr = wf_df.iloc[:split_idx]
        te = wf_df.iloc[split_idx : split_idx + 7]
        mdl = LassoModel(alpha=0.005).fit(tr)
        lasso_preds.loc[te["cutoff_date"].values] = mdl.predict_variance(te)
    fc["Lasso_Enriched"] = lasso_preds.loc[y_next.index]

    comp_df = up.compare(fc, y_next, ref=("HAR", "DVOL_rescaled"))
    print("\n--- PART A: Common-Sample Baseline Comparison ---")
    print(comp_df.to_string(index=False))

    X_ablate = up.har_features(df_p2["rv"]).join(
        np.log((df_p2["dvol"] / 100.0) ** 2 / 365.0).rename("dvol")
    ).join(df_p2[extra_cols])
    groups = {
        "dvol": ["dvol"],
        "funding_basis": ["funding_rate_8h", "perp_basis_bps"],
        "macro": ["is_macro_event_day"],
        "harq_shar": ["sqrt_rq", "rv_pos", "rv_neg"],
    }
    ablate_df = up.ablate(X_ablate.loc[y_next.index], y_next, groups, registry=reg, min_train=500, refit_every=7, alpha=10.0)
    print("\n--- PART A: Feature-Group Ablation (Ridge HARX_full) ---")
    print(ablate_df.to_string(index=False))

    # ------------------------------------------------------------------ PART B
    ret_next = (df_p2["daily_ret"].shift(-1) / 100.0).loc[y_next.index]
    vt_fc = {k: fc[k] for k in ["HAR", "DVOL_rescaled", "HARX_full", "Lasso_Enriched"]}
    best_params, _ = up.tune_buffer(ret_next, vt_fc, holdout_start="2025-10-01", cost_bps=7.0, registry=reg)
    cost_df = up.cost_sweep(
        ret_next, vt_fc, costs=(2, 4, 7),
        buffer=float(best_params["buffer"]),
        halflife=int(best_params["halflife"]),
    )
    print(f"\n--- PART B: Tuned Buffer={best_params['buffer']}, Halflife={int(best_params['halflife'])} (pre-2025-10-01) ---")
    print(cost_df.to_string(index=False))

    # ------------------------------------------------------------------ PART C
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

    print("\n--- PART C: Gate 2 Mondrian + MZ Shrinkage Band Evaluation (N=384,334 bars) ---")
    gate2_df = up.run_gate2(ret_5m, sig_5m, alpha=0.05, eta=0.005, thin=12)
    print(gate2_df.T.to_string())

    out = {
        "trial_registry_count": reg.n,
        "part_a_comparison": comp_df.to_dict(orient="records"),
        "part_a_ablation": ablate_df.to_dict(orient="records"),
        "part_b_tuned_params": best_params,
        "part_b_cost_sweep": cost_df.to_dict(orient="records"),
        "part_c_gate2": gate2_df.to_dict(orient="index"),
    }
    Path("results/upgrade_pack_audit.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nTotal trials tracked in registry: {reg.n}")
    print("Saved results/upgrade_pack_audit.json")


if __name__ == "__main__":
    main()
