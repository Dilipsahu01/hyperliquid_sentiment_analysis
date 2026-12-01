"""
scripts/run_phase3_upgrade.py

Phase 3 Institutional Upgrade Runner:
1. Separate Return & Direction Track benchmarked against Zero-Drift Random Walk.
2. Nested Walk-Forward Discipline (inner-CV alpha, purge/embargo, expanding vs rolling,
   and timestamp-availability / publish-lag audit).
3. Volatility-Targeting Economic Value Simulation (fees, slippage, funding, CEG, turnover).
4. Pre-Registered Forward Test Specification (config hash, power calculation, Stage Gate 3).
5. Writes results/phase3_upgrade_audit.json.
"""

import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

from btc_pipeline.dvol_and_perp_features import build_phase2_daily_feature_matrix
from btc_pipeline.return_direction_track import run_return_direction_track
from btc_pipeline.walk_forward_discipline import run_nested_expanding_vs_rolling
from btc_pipeline.vol_targeting_sim import evaluate_vol_targeting_strategy
from btc_pipeline.forward_preregistration import (
    compute_minimum_sample_size_power,
    generate_preregistered_forward_spec,
)
from btc_pipeline.baselines import HARRVBaseline
from btc_pipeline.models import LassoModel, qlike_loss


RESULTS_PATH = Path("results/phase3_upgrade_audit.json")


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    print("=" * 70)
    print("RUNNING PHASE 3 INSTITUTIONAL UPGRADE")
    print("=" * 70)

    df_p2 = build_phase2_daily_feature_matrix()

    # 1. Separate Return / Direction Track
    ret_track = run_return_direction_track(df_p2)
    print(f"[1/4] Return/Direction Track: verdict={ret_track['verdict']} (R2_oos={ret_track['return_r2_oos']}, AUC={ret_track['direction_roc_auc']})")

    # 2. Nested Walk-Forward Discipline
    wf_disc = run_nested_expanding_vs_rolling(df_p2)
    print(f"[2/4] Nested Walk-Forward: Expanding QLIKE={wf_disc['expanding_nested_qlike']} vs Rolling={wf_disc['rolling_500d_nested_qlike']} (p={wf_disc['p_expanding_vs_rolling']})")

    # 3. Volatility-Targeting Economic Value Simulation (N=889 OOS days)
    wf = df_p2[df_p2["cutoff_date"] < "2026-11-01"].copy().reset_index(drop=True)
    min_train, step = 500, 7
    N = len(wf)
    sig_har, sig_lasso, rets_next, funds_next, var_har, var_lasso, var_true = [], [], [], [], [], [], []
    wf["ret_next_dec"] = wf["daily_ret"].shift(-1) / 100.0
    wf["fund_next"] = wf["funding_rate_8h"].shift(-1).fillna(0.0)
    wf = wf.dropna(subset=["ret_next_dec"]).reset_index(drop=True)

    for split_idx in range(min_train, len(wf) - step + 1, step):
        tr = wf.iloc[:split_idx]
        te = wf.iloc[split_idx : split_idx + step]
        m_h = HARRVBaseline().fit(tr)
        m_l = LassoModel(alpha=0.005).fit(tr)
        sig_har.extend(m_h.predict(te))
        sig_lasso.extend(m_l.predict(te))
        var_har.extend(m_h.predict_variance(te))
        var_lasso.extend(m_l.predict_variance(te))
        var_true.extend(te["target_rv_next"].values)
        rets_next.extend(te["ret_next_dec"].values)
        funds_next.extend(te["fund_next"].values)

    vt_har = evaluate_vol_targeting_strategy(np.array(rets_next), np.array(sig_har), np.array(funds_next))
    vt_lasso = evaluate_vol_targeting_strategy(np.array(rets_next), np.array(sig_lasso), np.array(funds_next))
    print(f"[3/4] Vol-Targeting Sim: Lasso Sharpe={vt_lasso['annualized_sharpe']}, CE gain vs B&H={vt_lasso['ce_gain_vs_bh']}, Turnover={vt_lasso['annualized_turnover']}x/yr")

    # 4. Pre-Registered Forward Test & Stage Gate 3
    loss_diff = qlike_loss(np.array(var_true), np.array(var_har)) - qlike_loss(np.array(var_true), np.array(var_lasso))
    n_min = compute_minimum_sample_size_power(float(np.mean(loss_diff)), float(np.std(loss_diff, ddof=1)))

    gate1_passed = False
    gate2_passed = False
    p2_path = Path("results/phase2_upgrade_audit.json")
    if p2_path.exists():
        with open(p2_path) as f:
            p2 = json.load(f)
        gate1_passed = bool(p2["stage_gates_phase2"]["gate_1_beats_dvol_and_har_rv"])
        gate2_passed = bool(p2["stage_gates_phase2"]["gate_2_seasonality_band_promotion"])

    model_cfg = {
        "model_family": "LassoModel",
        "alpha": 0.005,
        "features": "phase2_daily_dvol_funding_basis_harq_shar_macro",
        "target": "target_rv_next",
        "cutoff_utc": "21:00",
    }
    prereg = generate_preregistered_forward_spec(
        model_config=model_cfg,
        n_min_days=n_min,
        gate1_passed=gate1_passed,
        gate2_passed=gate2_passed,
    )
    print(f"[4/4] Forward Pre-Registration: N_min={n_min} days, hash={prereg['model_config_sha256'][:12]}..., status={prereg['promotion_status']}")

    out = {
        "git_commit": get_git_commit(),
        "return_direction_track": ret_track,
        "walk_forward_discipline": wf_disc,
        "vol_targeting_simulation": {
            "har_rv": vt_har,
            "lasso_enriched": vt_lasso,
        },
        "forward_preregistration": prereg,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 3 audit to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
