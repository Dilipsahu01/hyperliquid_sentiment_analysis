"""
btc_pipeline/intraday_seasonality.py

Strictly Causal Intraday Diurnal Seasonality Adjustment for 5m Volatility Bands (Point 3).
Eliminates the Asia/London/NY 24-hour volatility U-curve distortion prior to
EWMA volatility filtering and Adaptive Conformal Inference (ACI).
"""

from typing import Tuple
import numpy as np
import pandas as pd


def compute_causal_diurnal_multipliers(
    open_time_utc: pd.Series,
    returns_bps: np.ndarray,
    lookback_days: int = 60,
    min_days: int = 14,
) -> np.ndarray:
    """
    Compute strictly causal 288-slot (5-minute) diurnal volatility multipliers s_t.
    At calendar day d, uses only realized squared returns from days [d - lookback_days, d - 1].
    Normalized so the daily mean of s^2 equals 1.0.
    """
    ts = pd.Series(pd.to_datetime(open_time_utc, utc=True))
    slots = (ts.dt.hour * 12 + ts.dt.minute // 5).values
    dates = ts.dt.date.values
    r2 = np.asarray(returns_bps, dtype=float) ** 2

    df_tmp = pd.DataFrame({"date": dates, "slot": slots, "r2": r2})
    daily_slot = df_tmp.groupby(["date", "slot"], sort=True)["r2"].mean().unstack(fill_value=np.nan)
    daily_slot = daily_slot.reindex(columns=range(288))

    # Trailing rolling mean shifted by 1 day (strictly causal)
    rolling_slot_var = (
        daily_slot.rolling(window=lookback_days, min_periods=min_days)
        .mean()
        .shift(1)
    )
    row_means = rolling_slot_var.mean(axis=1).replace(0.0, np.nan)
    rel_var = rolling_slot_var.div(row_means, axis=0).fillna(1.0)
    # Clip extreme multipliers to [0.4, 2.5]^2 for numerical stability
    rel_sig = np.sqrt(np.clip(rel_var.values, 0.16, 6.25))

    date_to_idx = {d: i for i, d in enumerate(daily_slot.index)}
    row_idx = np.array([date_to_idx[d] for d in dates], dtype=int)
    return rel_sig[row_idx, slots]


def run_seasonality_adjusted_ewma_5m(
    open_time_utc: pd.Series,
    returns_bps: np.ndarray,
    lam: float = 0.94,
    lookback_days: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deseasonalize 5m returns by causal diurnal multiplier s_t, filter EWMA variance,
    and re-seasonalize predictive sigma_t = sigma_deseas_t * s_t.
    Returns (sigma_pred_bps, diurnal_multiplier).
    """
    r = np.asarray(returns_bps, dtype=float)
    s_mult = compute_causal_diurnal_multipliers(open_time_utc, r, lookback_days=lookback_days)
    r_deseas = r / s_mult

    n = len(r)
    ewma_var = np.empty(n, dtype=float)
    v = float(np.var(r_deseas[:288]))
    for i in range(n):
        ewma_var[i] = max(v, 1e-4)
        v = lam * v + (1.0 - lam) * (r_deseas[i] ** 2)

    sigma_pred_bps = np.sqrt(ewma_var) * s_mult
    return sigma_pred_bps, s_mult
