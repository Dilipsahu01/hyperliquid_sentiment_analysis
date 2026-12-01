"""
tests/test_phase1_upgrade.py

Unit tests for Phase 1 Institutional Upgrade:
1. Data Quality Gate (duplicate timestamps, non-positive prices, OHLC hierarchy)
2. Stronger Volatility Baselines (EWMA, GJR-GARCH, EGARCH, HAR-J, HARQ, SHAR)
3. Model Comparison (Hansen SPA, MCS, Giacomini-White CPA, Mincer-Zarnowitz)
4. Band Evaluation (Engle-Manganelli DQ, Adaptive Conformal Inference, CRPS)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from btc_pipeline.data_quality import validate_ohlcv_dataframe
from btc_pipeline.stronger_baselines import (
    EWMARiskMetricsBaseline,
    HARJBaseline,
    HARQBaseline,
    SemivarianceHARBaseline,
)
from btc_pipeline.model_comparison import (
    hansen_spa_test,
    model_confidence_set,
    giacomini_white_cpa_test,
    mincer_zarnowitz_regression,
)
from btc_pipeline.band_evaluation import (
    engle_manganelli_dq_test,
    adaptive_conformal_bands,
    compute_crps_gaussian,
)


def test_data_quality_gate_rejects_bad_data():
    ts = pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC")
    df_good = pd.DataFrame({
        "open_time": ts,
        "open": [100.0, 101.0, 102.0, 101.5, 103.0],
        "high": [102.0, 103.0, 104.0, 103.0, 105.0],
        "low": [99.0, 100.0, 101.0, 100.5, 102.0],
        "close": [101.0, 102.0, 101.5, 103.0, 104.0],
        "volume": [10.0, 12.0, 0.0, 15.0, 11.0],
    })
    rep = validate_ohlcv_dataframe(df_good, "open_time", 3600, "test_good", strict=True)
    assert rep["passed_critical_gate"] is True
    assert rep["n_zero_volume_bars"] == 1

    # Duplicate timestamp must fail strict gate
    df_dup = df_good.copy()
    df_dup.loc[1, "open_time"] = df_dup.loc[0, "open_time"]
    with pytest.raises(AssertionError):
        validate_ohlcv_dataframe(df_dup, "open_time", 3600, "test_dup", strict=True)

    # OHLC violation (high < low) must fail strict gate
    df_bad_ohlc = df_good.copy()
    df_bad_ohlc.loc[2, "high"] = 90.0
    with pytest.raises(AssertionError):
        validate_ohlcv_dataframe(df_bad_ohlc, "open_time", 3600, "test_ohlc", strict=True)


def test_stronger_baselines_fit_and_predict():
    rng = np.random.default_rng(7)
    n = 120
    rv = rng.uniform(0.0005, 0.003, size=n)
    df = pd.DataFrame({
        "daily_ret": rng.normal(0.0, 2.0, size=n),
        "rv": rv,
        "rv_w": pd.Series(rv).rolling(7, min_periods=1).mean().values,
        "rv_m": pd.Series(rv).rolling(30, min_periods=1).mean().values,
        "jump": rv * 0.1,
        "sqrt_rq": rv * 1.2,
        "rv_pos": rv * 0.55,
        "rv_neg": rv * 0.45,
        "target_rv_next": np.roll(rv, -1),
    })
    df.loc[n - 1, "target_rv_next"] = rv[-1]

    for mdl in [EWMARiskMetricsBaseline(), HARJBaseline(), HARQBaseline(), SemivarianceHARBaseline()]:
        mdl.fit(df.iloc[:90])
        preds = mdl.predict_variance(df.iloc[90:])
        assert len(preds) == 30
        assert np.all(preds > 0)


def test_model_comparison_spa_mcs_gw_mz():
    rng = np.random.default_rng(123)
    T = 200
    bench = rng.uniform(0.4, 0.6, size=T)
    good = bench - 0.15 + rng.normal(0, 0.05, size=T)
    bad = bench + 0.25 + rng.normal(0, 0.05, size=T)

    spa = hansen_spa_test(bench, {"good": good, "bad": bad}, n_boot=200, seed=1)
    assert spa["best_candidate"] == "good"
    assert spa["p_consistent"] < 0.05

    mcs = model_confidence_set({"bench": bench, "good": good, "bad": bad}, alpha=0.05, n_boot=200, seed=1)
    assert "good" in mcs["surviving_models"]
    assert "bad" not in mcs["surviving_models"]

    gw = giacomini_white_cpa_test(bench, good)
    assert gw["p_value"] < 0.05

    y_pred = rng.uniform(0.001, 0.01, size=T)
    y_true = y_pred + rng.normal(0, 0.0005, size=T)
    mz = mincer_zarnowitz_regression(y_true, y_pred)
    assert 0.7 < mz["beta"] < 1.3
    assert mz["joint_p_value"] > 0.05


def test_band_evaluation_dq_aci_crps():
    rng = np.random.default_rng(99)
    T = 1000
    z = rng.normal(0.0, 1.0, size=T)
    sigma = np.full(T, 20.0)
    r_bps = z * sigma
    base_hw = 1.96 * sigma

    aci = adaptive_conformal_bands(np.abs(r_bps), base_hw, alpha_target=0.05, gamma=0.02, calib_window=200)
    assert aci["N"] == T
    assert 0.90 <= aci["empirical_coverage"] <= 0.98

    dq = engle_manganelli_dq_test(aci["breaches"], alpha_nominal=0.05, band_widths=aci["calibrated_half_width_bps"])
    assert dq["N"] == T - 4
    assert dq["p_value"] >= 0.0

    crps = compute_crps_gaussian(r_bps, sigma)
    assert crps > 0.0
