"""
tests/test_phase2_upgrade.py

Unit tests for Phase 2 Upgrade:
1. Structural break tests (Chow F-test, CUSUM, era evaluation)
2. Causal intraday diurnal seasonality multiplier (no future leakage)
3. DeribitDVOLBaseline prediction bounds
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from btc_pipeline.structural_breaks import (
    evaluate_by_era,
    chow_structural_break_test,
    cusum_stability_test,
)
from btc_pipeline.intraday_seasonality import compute_causal_diurnal_multipliers
from btc_pipeline.dvol_and_perp_features import DeribitDVOLBaseline


def test_structural_break_chow_and_cusum():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2022-01-01", periods=400, freq="D")
    rv = rng.uniform(0.0005, 0.002, size=400)
    # Inject a structural break in the slope after day 200
    target = np.where(np.arange(400) < 200, 0.5 * rv + 0.0001, 2.0 * rv + 0.001) + rng.normal(0, 1e-4, 400)
    df = pd.DataFrame({
        "cutoff_date": dates,
        "rv": rv,
        "rv_w": pd.Series(rv).rolling(7, min_periods=1).mean().values,
        "rv_m": pd.Series(rv).rolling(30, min_periods=1).mean().values,
        "target_rv_next": target,
    })

    chow = chow_structural_break_test(df, break_date=str(dates[200].date()))
    assert chow["break_detected_5pct"] is True
    assert chow["p_value"] < 0.01

    cusum = cusum_stability_test(df)
    assert cusum["N"] == 400

    eras = evaluate_by_era(dates, np.maximum(target, 1e-5), rv, np.maximum(target * 0.99, 1e-5))
    assert len(eras) >= 1


def test_causal_intraday_seasonality_no_future_leakage():
    ts = pd.date_range("2024-01-01", periods=288 * 20, freq="5min", tz="UTC")
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 10.0, size=len(ts))

    mult_1 = compute_causal_diurnal_multipliers(ts, r, lookback_days=14, min_days=7)

    # Perturb the final day violently; multipliers for earlier days must be bit-identical
    r_mod = r.copy()
    r_mod[-288:] *= 100.0
    mult_2 = compute_causal_diurnal_multipliers(ts, r_mod, lookback_days=14, min_days=7)

    np.testing.assert_allclose(mult_1[:-288], mult_2[:-288], rtol=0.0, atol=0.0)


def test_deribit_dvol_baseline():
    df = pd.DataFrame({"dvol_close": [50.0, 65.0], "dvol_var": [(0.50 ** 2) / 365.0, (0.65 ** 2) / 365.0]})
    mdl = DeribitDVOLBaseline().fit(df)
    np.testing.assert_allclose(mdl.predict(df), [0.50, 0.65])
    np.testing.assert_allclose(mdl.predict_variance(df), [(0.50 ** 2) / 365.0, (0.65 ** 2) / 365.0])
