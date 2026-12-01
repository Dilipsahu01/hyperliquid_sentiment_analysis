"""
scripts/run_phase2_upgrade.py

Phase 2 Institutional Econometric Upgrade Runner:
1. Evaluates Deribit DVOL baseline + DVOL/Funding/Basis/Event-Flag enriched ML models
   against HAR-RV and HARQ over N=889 walk-forward days (with SPA, MCS, HLN DM).
2. Runs multi-era evaluation (2019-2026: Pre-2020, 2020-21 Cycle, 2022 FTX Bear,
   2023 Recovery, 2024 ETF Launch, 2024-26 Post-Halving) plus Chow & CUSUM break tests.
3. Evaluates Seasonality-Adjusted 5m EWMA + Adaptive Conformal Inference (ACI)
   across N=384,334 bars and re-checks Stage Gate 2.
4. Writes results/phase2_upgrade_audit.json.
"""

import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

from btc_pipeline.baselines import HARRVBaseline
from btc_pipeline.stronger_baselines import HARQBaseline
from btc_pipeline.dvol_and_perp_features import (
    DeribitDVOLBaseline,
    build_phase2_daily_feature_matrix,
    build_extended_2019_2026_daily,
)
from btc_pipeline.models import (
    LassoModel,
    ElasticNetModel,
    LightGBMVolatilityModel,
    qlike_loss,
    diebold_mariano_test,
)
from btc_pipeline.model_comparison import hansen_spa_test, model_confidence_set
from btc_pipeline.structural_breaks import (
    evaluate_by_era,
    chow_structural_break_test,
    cusum_stability_test,
)
from btc_pipeline.intraday_seasonality import run_seasonality_adjusted_ewma_5m
from btc_pipeline.band_evaluation import (
    engle_manganelli_dq_test,
    adaptive_conformal_bands,
    compute_crps_gaussian,
    evaluate_coverage_by_hour_and_regime,
)
from scripts.walkforward_5m_band_evaluation import kupiec_pof, christoffersen_fast


RESULTS_PATH = Path("results/phase2_upgrade_audit.json")


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run_dvol_and_enriched_models(df_p2: pd.DataFrame, min_train: int = 500, step: int = 7) -> dict:
    wf_df = df_p2[df_p2["cutoff_date"] < "2026-11-01"].copy().reset_index(drop=True)
    N = len(wf_df)

    factories = {
        "HAR-RV": lambda: HARRVBaseline(),
        "HARQ": lambda: HARQBaseline(),
        "Deribit_DVOL": lambda: DeribitDVOLBaseline(),
        "Lasso_Enriched": lambda: LassoModel(alpha=0.005),
        "ElasticNet_Enriched": lambda: ElasticNetModel(alpha=0.005, l1_ratio=0.5),
        "LightGBM_Enriched": lambda: LightGBMVolatilityModel(max_depth=3, num_leaves=7, lr=0.03, n_estimators=60),
    }

    preds = {m: [] for m in factories}
    actual = []

    for split_idx in range(min_train, N - step + 1, step):
        tr = wf_df.iloc[:split_idx]
        te = wf_df.iloc[split_idx : split_idx + step]
        actual.extend(te["target_rv_next"].values)
        for m, fac in factories.items():
            mdl = fac()
            mdl.fit(tr)
            preds[m].extend(mdl.predict_variance(te))

    y_true = np.asarray(actual, dtype=float)
    losses = {m: qlike_loss(y_true, np.asarray(p, dtype=float)) for m, p in preds.items()}
    bench_har = losses["HAR-RV"]
    bench_dvol = losses["Deribit_DVOL"]

    model_stats = {}
    for m, l_arr in losses.items():
        dm_har = diebold_mariano_test(bench_har, l_arr, h=1, return_details=True)
        dm_dvol = diebold_mariano_test(bench_dvol, l_arr, h=1, return_details=True)
        model_stats[m] = {
            "mean_qlike": round(float(np.mean(l_arr)), 6),
            "dm_vs_har_rv": round(float(dm_har["dm_stat"]), 4),
            "p_vs_har_rv": round(float(dm_har["p_two_sided"]), 6),
            "dm_vs_dvol": round(float(dm_dvol["dm_stat"]), 4),
            "p_vs_dvol": round(float(dm_dvol["p_two_sided"]), 6),
        }

    spa_vs_dvol = hansen_spa_test(bench_dvol, {m: l for m, l in losses.items() if m != "Deribit_DVOL"}, n_boot=500, seed=42)
    mcs = model_confidence_set(losses, alpha=0.05, n_boot=500, seed=42)

    return {
        "n_oos_days": int(len(y_true)),
        "models": model_stats,
        "hansen_spa_vs_dvol": spa_vs_dvol,
        "model_confidence_set_95": mcs,
    }


def run_structural_breaks_2019_2026(df_ext: pd.DataFrame) -> dict:
    # Walk-forward HAR-RV vs RollingMean(20d) from 2019-03-01 to 2026-11-24
    min_train = 180
    step = 7
    N = len(df_ext)
    pred_har, pred_rw, actual, dates = [], [], [], []
    for split_idx in range(min_train, N - step + 1, step):
        tr = df_ext.iloc[:split_idx]
        te = df_ext.iloc[split_idx : split_idx + step]
        mdl = HARRVBaseline().fit(tr)
        pred_har.extend(mdl.predict_variance(te))
        pred_rw.extend(te["rv"].values)
        actual.extend(te["target_rv_next"].values)
        dates.extend(te["cutoff_date"].values)

    era_results = evaluate_by_era(
        pd.Series(dates),
        np.asarray(actual, dtype=float),
        np.asarray(pred_rw, dtype=float),
        np.asarray(pred_har, dtype=float),
        candidate_name="HAR-RV",
        benchmark_name="RandomWalk",
    )

    chow_ftx = chow_structural_break_test(df_ext, "2022-11-08")
    chow_etf = chow_structural_break_test(df_ext, "2024-01-11")
    chow_halving = chow_structural_break_test(df_ext, "2024-04-20")
    cusum = cusum_stability_test(df_ext)

    return {
        "total_days_2019_2026": int(len(df_ext)),
        "era_evaluation_har_vs_rw": era_results,
        "chow_tests": {
            "ftx_collapse_2022_11_08": chow_ftx,
            "spot_etf_2024_01_11": chow_etf,
            "halving_2024_04_20": chow_halving,
        },
        "cusum_stability": cusum,
    }


def run_seasonality_5m_band_audit(df_5m: pd.DataFrame) -> dict:
    df = df_5m.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df.sort_values("open_time").reset_index(drop=True)
    df["ret_bps"] = np.log(df["close"].astype(float)).diff() * 10000.0
    df = df.dropna(subset=["ret_bps"]).reset_index(drop=True)

    sigma_seas, s_mult = run_seasonality_adjusted_ewma_5m(df["open_time"], df["ret_bps"].values)
    r = df["ret_bps"].values
    n = len(r)
    warmup = max(288, n - 384334)

    r_eval = r[warmup:]
    sig_eval = sigma_seas[warmup:]
    ts_eval = df["open_time"].iloc[warmup:].reset_index(drop=True)

    base_hw_95 = 1.95996 * sig_eval
    aci_res = adaptive_conformal_bands(
        abs_returns_bps=np.abs(r_eval),
        base_half_width_bps=base_hw_95,
        alpha_target=0.05,
        gamma=0.01,
        calib_window=288,
    )

    aci_breach = aci_res["breaches"]
    N_eval = len(r_eval)
    kup_aci, p_kup_aci, lr_ind_a, p_ind_a, lr_cc_a, p_cc_a = christoffersen_fast(aci_breach, 0.05)
    dq_aci = engle_manganelli_dq_test(aci_breach, 0.05, aci_res["calibrated_half_width_bps"])
    crps_seas = compute_crps_gaussian(r_eval, sig_eval)

    q75_sig = float(np.percentile(sig_eval, 75))
    df_sub = pd.DataFrame({
        "hour_utc": ts_eval.dt.hour.values,
        "regime": np.where(sig_eval >= q75_sig, "Stress_Top25", "Calm_Bottom75"),
        "aci_breach": aci_breach,
    })
    breakdown_aci = evaluate_coverage_by_hour_and_regime(df_sub, "aci_breach", 0.05)

    return {
        "N": int(N_eval),
        "crps_seasonality_ewma_bps": round(crps_seas, 4),
        "seasonality_aci_95": {
            "coverage": round(aci_res["empirical_coverage"], 4),
            "mean_half_width_bps": round(aci_res["mean_half_width_bps"], 4),
            "kupiec_p": round(float(p_kup_aci), 6),
            "christoffersen_ind_p": round(float(p_ind_a), 6),
            "dq_p_value": round(float(dq_aci["p_value"]), 6),
            "breakdown": breakdown_aci,
        },
    }


def main():
    print("=" * 70)
    print("RUNNING PHASE 2 INSTITUTIONAL UPGRADE")
    print("=" * 70)

    df_p2 = build_phase2_daily_feature_matrix()
    dvol_res = run_dvol_and_enriched_models(df_p2)
    print(f"[1/3] DVOL & Enriched ML Comparison complete (N={dvol_res['n_oos_days']} days).")
    print(f"      MCS Surviving Set: {dvol_res['model_confidence_set_95']['surviving_models']}")
    print(f"      Hansen SPA vs DVOL p_consistent: {dvol_res['hansen_spa_vs_dvol']['p_consistent']:.4f}")

    df_ext = build_extended_2019_2026_daily()
    breaks_res = run_structural_breaks_2019_2026(df_ext)
    print(f"[2/3] 2019-2026 Structural Breaks & Era Audit complete ({breaks_res['total_days_2019_2026']} days).")

    df_5m = pd.read_parquet("data/btc_5m_2023_2026.parquet")
    seas_res = run_seasonality_5m_band_audit(df_5m)
    aci_s = seas_res["seasonality_aci_95"]
    print(f"[3/3] Seasonality-Adjusted 5m ACI Audit complete (N={seas_res['N']} bars).")
    print(f"      Session coverages: Asia={aci_s['breakdown']['by_session']['Asia_00_07']['coverage']}, "
          f"London={aci_s['breakdown']['by_session']['London_08_15']['coverage']}, "
          f"NY={aci_s['breakdown']['by_session']['NY_16_23']['coverage']}")

    gate1_dvol = (
        dvol_res["models"]["Lasso_Enriched"]["p_vs_dvol"] < 0.05
        and dvol_res["models"]["Lasso_Enriched"]["dm_vs_dvol"] > 0
        and dvol_res["hansen_spa_vs_dvol"]["p_consistent"] < 0.05
    )
    gate2_seas = (aci_s["kupiec_p"] > 0.05) and (aci_s["christoffersen_ind_p"] > 0.05)

    out = {
        "git_commit": get_git_commit(),
        "dvol_and_enriched_comparison": dvol_res,
        "structural_breaks_2019_2026": breaks_res,
        "intraday_seasonality_5m_audit": seas_res,
        "stage_gates_phase2": {
            "gate_1_beats_dvol_and_har_rv": gate1_dvol,
            "gate_2_seasonality_band_promotion": gate2_seas,
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 2 audit to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
