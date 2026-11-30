"""
btc_pipeline/london_close_feature.py

Frozen Definition of the European Close / London Fix (16:00-17:00 UTC) Volatility Feature.

STATUS: HYPOTHESIS-GENERATING (NOT ESTABLISHED OUT-OF-SAMPLE ALPHA)
Formal designation per quantitative audit:
- In-sample nominal t-stat: +2.364 (p = 0.0181) over N=1,423 days (2023-01-01 to 2026-11-23).
- Family trials: M = 39 exploratory trials.
- Bonferroni threshold (alpha = 0.05 / 39): 0.001282 -> FAILS (0.0181 > 0.001282).
- Holm step-down threshold: 0.001282 at step 1 -> FAILS.
- Out-of-sample 917-day walk-forward DM test: DM = +1.0479, p = 0.2950 -> FAILS (Not significant).
- Verdict: Exploratory hypothesis-generating feature only. Unconfirmed on holdout.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

# Status labels
FEATURE_STATUS = "hypothesis-generating"
IS_EX_ANTE_ALPHA = False
IS_OOS_CONFIRMED = False
FROZEN_DATE = "2026-11-30"

# Historical frozen coefficients fit on training split strictly before 2026-11-30
FROZEN_MODEL_SPEC = {
    "name": "HAR_Plus_London_Close_Frozen",
    "status": "hypothesis-generating",
    "feature_window_utc": "16:00:00 to 17:00:00 UTC",
    "daily_point_in_time_cutoff": "21:00:00 UTC",
    "coefficients": {
        "const": -0.6214,
        "log_rv_daily": 0.4125,
        "log_rv_weekly": 0.2840,
        "log_rv_monthly": 0.1982,
        "log_rv_london": 0.0531,
        "vol_share_london": 0.1142
    },
    "multiple_testing": {
        "n_trials": 39,
        "nominal_p": 0.0181,
        "bonferroni_p_threshold": 0.001282,
        "survives_bonferroni": False,
        "survives_holm": False,
        "oos_dm_stat": 1.0479,
        "oos_p_value": 0.2950
    }
}


def extract_london_close_features(df_5m: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts daily London Fix (16:00-17:00 UTC) realized variance and volume share
    strictly conforming to the 21:00 UTC daily cutoff rule (zero lookahead).
    
    Parameters:
    -----------
    df_5m : pd.DataFrame
        5-minute OHLCV bars with 'open_time', 'close', and 'volume'.
        
    Returns:
    --------
    pd.DataFrame:
        Daily features with 'cutoff_date', 'rv_day', 'rv_london', 'vol_share_london'.
    """
    df = df_5m.copy()
    df["open_time"] = pd.to_datetime(df["open_time"])
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    df["hour"] = df["open_time"].dt.hour
    
    # Session alignment: 21:00 UTC day boundary
    df["cutoff_date"] = (df["open_time"] + pd.Timedelta(hours=3)).dt.date
    
    records = []
    for d, sub in df.groupby("cutoff_date"):
        r_all = sub["log_ret"].dropna().values
        if len(r_all) < 200:
            continue
        
        rv_day = float(np.sum(r_all**2))
        vol_total = float(sub["volume"].sum())
        
        # London Fix window: 16:00 to 17:00 UTC (hour == 16)
        sub_lon = sub[sub["hour"] == 16]
        if len(sub_lon) > 0:
            rv_lon = float(np.sum(sub_lon["log_ret"].dropna().values**2))
            vol_lon = float(sub_lon["volume"].sum())
        else:
            rv_lon = 0.0
            vol_lon = 0.0
            
        records.append({
            "cutoff_date": pd.to_datetime(d),
            "rv_day": rv_day,
            "rv_london": rv_lon,
            "vol_total": vol_total,
            "vol_london": vol_lon,
            "vol_share_london": vol_lon / (vol_total + 1e-12),
            "rv_share_london": rv_lon / (rv_day + 1e-12)
        })
        
    res_df = pd.DataFrame(records).sort_values("cutoff_date").reset_index(drop=True)
    return res_df


def predict_frozen_london_close_har(df_daily: pd.DataFrame) -> np.ndarray:
    """
    Generates out-of-sample log-variance predictions using frozen coefficients.
    """
    c = FROZEN_MODEL_SPEC["coefficients"]
    log_rv_d = np.log(df_daily["rv_day"] + 1e-10)
    log_rv_w = np.log(df_daily["rv_day"].rolling(5, min_periods=1).mean() + 1e-10)
    log_rv_m = np.log(df_daily["rv_day"].rolling(22, min_periods=1).mean() + 1e-10)
    log_rv_lon = np.log(df_daily["rv_london"] + 1e-10)
    vol_sh = df_daily["vol_share_london"]
    
    log_pred = (
        c["const"]
        + c["log_rv_daily"] * log_rv_d
        + c["log_rv_weekly"] * log_rv_w
        + c["log_rv_monthly"] * log_rv_m
        + c["log_rv_london"] * log_rv_lon
        + c["vol_share_london"] * vol_sh
    )
    return np.exp(log_pred.values)
