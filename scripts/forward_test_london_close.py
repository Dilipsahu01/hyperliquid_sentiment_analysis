#!/usr/bin/env python3
"""
scripts/forward_test_london_close.py

Strict Forward-Testing Engine for the Frozen London Close (16:00-17:00 UTC) Feature.
STATUS: Evaluates hypothesis-generating feature strictly on out-of-sample data AFTER TODAY.

STRICT TEMPORAL BARRIER:
Data strictly required to have timestamp > 2026-11-30 23:59:59 UTC.
Any observation on or before 2026-11-30 is rejected by strict assertion.
"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json
import argparse
import datetime
from typing import Dict, Optional
import numpy as np
import pandas as pd

from btc_pipeline.london_close_feature import (
    FROZEN_MODEL_SPEC,
    extract_london_close_features,
    predict_frozen_london_close_har
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Strict immutable cutoff date: today is 2026-11-30
FROZEN_TIME_BARRIER_UTC = pd.to_datetime("2026-11-30 23:59:59", utc=True)


def qlike_loss(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """QLIKE loss array: loss_t = (y_true / y_pred) - ln(y_true / y_pred) - 1."""
    ratio = y_true / np.maximum(y_pred, 1e-8)
    return ratio - np.log(np.maximum(ratio, 1e-8)) - 1.0


def validate_forward_data_barrier(df_dates: pd.Series) -> None:
    """Strictly enforces that all evaluated observations occur after 2026-11-30."""
    dates = pd.to_datetime(df_dates, utc=True)
    min_date = dates.min()
    assert min_date > FROZEN_TIME_BARRIER_UTC, (
        f"STRICT TEMPORAL BARRIER VIOLATION: Dataset contains observations from {min_date}, "
        f"which is on or before frozen barrier {FROZEN_TIME_BARRIER_UTC}. "
        "The London Close forward-test must evaluate strictly on forward data after today (2026-11-30)."
    )


def run_forward_test(forward_data_path: Optional[str] = None, simulate_forward_bars: bool = False) -> Dict:
    print("=" * 80)
    print("FROZEN FORWARD TEST: LONDON CLOSE (16:00-17:00 UTC) REGIME FEATURE")
    print(f"Evaluation Barrier: Strictly dates > {FROZEN_TIME_BARRIER_UTC.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print("Feature Status:     HYPOTHESIS-GENERATING (Frozen 2026-11-30)")
    print("=" * 80)
    
    if forward_data_path and Path(forward_data_path).exists():
        print(f"\n1. Ingesting incoming forward data from {forward_data_path}...")
        df_raw = pd.read_parquet(forward_data_path) if forward_data_path.endswith(".parquet") else pd.read_csv(forward_data_path)
    elif simulate_forward_bars:
        print("\n1. Simulation Mode: Generating synthetic post-barrier forward bars (Dec 01 - Dec 07, 2026)...")
        # Generate 7 days of 5m bars strictly starting 2026-12-01 00:00:00 UTC
        start_ts = pd.to_datetime("2026-12-01 00:00:00", utc=True)
        times = pd.date_range(start_ts, periods=7 * 288, freq="5min")
        np.random.seed(101)
        px_walk = 59000.0 * np.exp(np.cumsum(np.random.normal(0, 0.002, len(times))))
        vol_walk = np.random.lognormal(2.5, 0.8, len(times))
        df_raw = pd.DataFrame({
            "open_time": times,
            "open": px_walk,
            "high": px_walk * 1.001,
            "low": px_walk * 0.999,
            "close": px_walk,
            "volume": vol_walk
        })
    else:
        print("\nNo forward dataset supplied. Ready for incoming post-2026-11-30 live data feeds.")
        summary = {
            "status": "ready_for_ingestion",
            "barrier_utc": FROZEN_TIME_BARRIER_UTC.isoformat(),
            "frozen_feature_spec": FROZEN_MODEL_SPEC
        }
        with open(RESULTS_DIR / "london_close_forward_test.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary
        
    # Enforce strict temporal barrier
    validate_forward_data_barrier(df_raw["open_time"])
    print("  [OK] Temporal Barrier Verified: All observations are strictly after 2026-11-30.")
    
    # Extract session features
    df_daily = extract_london_close_features(df_raw)
    validate_forward_data_barrier(df_daily["cutoff_date"])
    
    if len(df_daily) < 2:
        print("Insufficient forward days accumulated for OOS loss evaluation (requires >= 2 forward days).")
        return {"status": "insufficient_forward_days", "n_days": len(df_daily)}
        
    # Compute baseline HAR predictions
    c = FROZEN_MODEL_SPEC["coefficients"]
    log_rv_d = np.log(df_daily["rv_day"] + 1e-10)
    log_rv_w = np.log(df_daily["rv_day"].rolling(5, min_periods=1).mean() + 1e-10)
    log_rv_m = np.log(df_daily["rv_day"].rolling(22, min_periods=1).mean() + 1e-10)
    
    # Baseline HAR (without London Close)
    pred_har_log = c["const"] + c["log_rv_daily"] * log_rv_d + c["log_rv_weekly"] * log_rv_w + c["log_rv_monthly"] * log_rv_m
    pred_har = np.exp(pred_har_log)
    
    # Candidate HAR + Frozen London Close
    pred_london = predict_frozen_london_close_har(df_daily)
    
    # Evaluate on forward days (excluding last day since target is t+1)
    y_true = df_daily["rv_day"].shift(-1).dropna().values
    p_har = pred_har[:-1].values
    p_lon = pred_london[:-1]
    
    loss_har = qlike_loss(y_true, p_har)
    loss_lon = qlike_loss(y_true, p_lon)
    
    mean_qlike_har = float(np.mean(loss_har))
    mean_qlike_lon = float(np.mean(loss_lon))
    qlike_diff = mean_qlike_har - mean_qlike_lon
    
    print("\nForward Evaluation Results:")
    print(f"  • Forward Evaluation Days:       {len(y_true)}")
    print(f"  • Baseline HAR-RV QLIKE Loss:    {mean_qlike_har:.4f}")
    print(f"  • HAR + London Close QLIKE Loss: {mean_qlike_lon:.4f}")
    print(f"  • Incremental Advantage:         {qlike_diff:+.4f} ({qlike_diff/mean_qlike_har*100:+.2f}%)")
    
    forward_results = {
        "timestamp_test_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "temporal_barrier_utc": FROZEN_TIME_BARRIER_UTC.isoformat(),
        "n_forward_days": len(y_true),
        "date_start": df_daily["cutoff_date"].iloc[0].strftime("%Y-%m-%d"),
        "date_end": df_daily["cutoff_date"].iloc[-1].strftime("%Y-%m-%d"),
        "baseline_har_qlike": mean_qlike_har,
        "london_close_har_qlike": mean_qlike_lon,
        "qlike_advantage": qlike_diff,
        "is_statistically_significant": False,  # Requires DM test once N >= 30 days
        "status": "hypothesis-generating_live_evaluation"
    }
    
    with open(RESULTS_DIR / "london_close_forward_test.json", "w") as f:
        json.dump(forward_results, f, indent=2)
    print(f"[OK] Forward test metrics saved to {RESULTS_DIR / 'london_close_forward_test.json'}")
    
    return forward_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forward test London Close feature on data after 2026-11-30.")
    parser.add_argument("--data", type=str, default=None, help="Path to forward data parquet/csv")
    parser.add_argument("--simulate", action="store_true", help="Run simulation test on synthetic post-barrier dates")
    args = parser.parse_args()
    run_forward_test(forward_data_path=args.data, simulate_forward_bars=args.simulate)
