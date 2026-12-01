"""
btc_pipeline/data_quality.py

Automated Data Quality Gate (Point 9) executed prior to modeling and evaluation.
Validates:
1. Duplicate timestamps
2. Missing timestamps / exchange outages relative to expected grid
3. Zero-volume bars
4. Bad ticks (non-positive prices, OHLC hierarchy violations, NaN/Inf, extreme spikes)
"""

from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd


def validate_ohlcv_dataframe(
    df: pd.DataFrame,
    timestamp_col: str,
    expected_freq_seconds: int,
    dataset_name: str,
    max_single_bar_ret: float = 0.35,
    strict: bool = True,
) -> Dict:
    """
    Run automated schema, continuity, and microstructure sanity checks on an OHLCV dataframe.
    """
    if timestamp_col not in df.columns:
        raise AssertionError(f"[{dataset_name}] Missing timestamp column '{timestamp_col}'")

    ts = pd.to_datetime(df[timestamp_col], utc=True)
    n_rows = len(df)
    if n_rows == 0:
        raise AssertionError(f"[{dataset_name}] Dataframe is empty")

    # 1. Monotonicity & duplicate timestamps
    n_duplicates = int(ts.duplicated().sum())
    is_monotonic = bool(ts.is_monotonic_increasing)

    # 2. Missing timestamps / exchange outages
    diffs_sec = ts.sort_values().diff().dropna().dt.total_seconds()
    gap_mask = diffs_sec > (expected_freq_seconds * 1.5)
    n_gap_events = int(gap_mask.sum())
    missing_bars_est = int(
        np.sum(np.maximum(0, np.round(diffs_sec[gap_mask] / expected_freq_seconds) - 1))
    ) if n_gap_events > 0 else 0
    max_gap_seconds = float(diffs_sec.max()) if len(diffs_sec) > 0 else 0.0

    # 3. Zero-volume bars
    n_zero_vol = int((df["volume"] <= 0).sum()) if "volume" in df.columns else 0
    zero_vol_pct = float(100.0 * n_zero_vol / n_rows)

    # 4. Bad ticks (prices <= 0, OHLC violations, NaNs, extreme spikes)
    price_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
    n_non_positive = int((df[price_cols] <= 0).any(axis=1).sum()) if price_cols else 0
    n_nans = int(df[price_cols].isna().any(axis=1).sum()) if price_cols else 0

    n_ohlc_violations = 0
    if all(c in df.columns for c in ["open", "high", "low", "close"]):
        bad_hl = df["high"] < df["low"]
        bad_ho = df["high"] < df[["open", "close"]].max(axis=1) - 1e-8
        bad_lo = df["low"] > df[["open", "close"]].min(axis=1) + 1e-8
        n_ohlc_violations = int((bad_hl | bad_ho | bad_lo).sum())

    n_extreme_ticks = 0
    if "close" in df.columns and n_rows > 1:
        log_ret = np.log(df["close"].astype(float)).diff().abs()
        n_extreme_ticks = int((log_ret > max_single_bar_ret).sum())

    passed_critical = (
        n_duplicates == 0
        and is_monotonic
        and n_non_positive == 0
        and n_nans == 0
        and n_ohlc_violations == 0
    )

    report = {
        "dataset": dataset_name,
        "n_rows": n_rows,
        "start_utc": str(ts.min()),
        "end_utc": str(ts.max()),
        "expected_freq_seconds": expected_freq_seconds,
        "n_duplicates": n_duplicates,
        "is_monotonic": is_monotonic,
        "n_gap_events": n_gap_events,
        "missing_bars_est": missing_bars_est,
        "max_gap_seconds": max_gap_seconds,
        "n_zero_volume_bars": n_zero_vol,
        "zero_volume_pct": round(zero_vol_pct, 4),
        "n_non_positive_prices": n_non_positive,
        "n_price_nans": n_nans,
        "n_ohlc_violations": n_ohlc_violations,
        "n_extreme_ticks": n_extreme_ticks,
        "passed_critical_gate": passed_critical,
    }

    if strict and not passed_critical:
        raise AssertionError(
            f"[{dataset_name}] Failed Data Quality Gate: "
            f"duplicates={n_duplicates}, monotonic={is_monotonic}, "
            f"non_positive={n_non_positive}, nans={n_nans}, ohlc_violations={n_ohlc_violations}"
        )

    return report


def run_all_data_quality_gates(data_dir: Path = Path("data"), strict: bool = True) -> Dict[str, Dict]:
    """
    Execute the Data Quality Gate across all core local datasets before modeling.
    """
    results = {}

    p_1h = data_dir / "btc_1h_2023_2026.parquet"
    if p_1h.exists():
        df_1h = pd.read_parquet(p_1h)
        results["btc_1h"] = validate_ohlcv_dataframe(
            df_1h, timestamp_col="open_time", expected_freq_seconds=3600, dataset_name="btc_1h", strict=strict
        )

    p_5m = data_dir / "btc_5m_2023_2026.parquet"
    if p_5m.exists():
        df_5m = pd.read_parquet(p_5m)
        results["btc_5m"] = validate_ohlcv_dataframe(
            df_5m, timestamp_col="open_time", expected_freq_seconds=300, dataset_name="btc_5m", strict=strict
        )

    p_daily = data_dir / "engineered_features_master.parquet"
    if p_daily.exists():
        df_daily = pd.read_parquet(p_daily)
        results["daily_master"] = validate_ohlcv_dataframe(
            df_daily, timestamp_col="cutoff_date", expected_freq_seconds=86400, dataset_name="daily_master", strict=strict
        )

    return results
