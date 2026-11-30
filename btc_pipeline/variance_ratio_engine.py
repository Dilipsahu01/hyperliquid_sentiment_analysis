"""
btc_pipeline/variance_ratio_engine.py

Lo-MacKinlay (1988) Heteroskedasticity-Robust Variance Ratio Engine.
Computes overlapping variance ratio VR(q), heteroskedasticity-robust variance V*(q),
asymptotic test statistic z*(q), two-sided p-values, and first-order autocorrelation rho_1.

Textbook Reference:
Lo, A. W., & MacKinlay, A. C. (1988). "Stock Market Prices Do Not Follow Random Walks:
Evidence from a Simple Specification Test." The Review of Financial Studies, 1(1), 41-66.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats


def lo_mackinlay_vr(log_prices: np.ndarray, q: int) -> Dict[str, float]:
    """
    Computes overlapping Lo-MacKinlay (1988) Variance Ratio VR(q)
    and the heteroskedasticity-robust test statistic z*(q).
    
    Parameters:
    -----------
    log_prices : np.ndarray
        Array of log prices p_t = ln(P_t) of length N = nq + 1.
    q : int
        Aggregation factor (q >= 2).
        
    Returns:
    --------
    dict with:
        q: int
        vr: float (Variance Ratio VR(q))
        m_r: float (vr - 1.0)
        v_star: float (Heteroskedasticity-robust asymptotic variance)
        z_stat: float (z*(q) statistic ~ N(0, 1))
        p_val: float (Two-sided p-value)
        rho_1: float (First-order autocorrelation of 1-period returns)
        n_obs: int (Total observations T)
    """
    p = np.asarray(log_prices, dtype=np.float64)
    T = len(p) - 1
    if T < q + 2:
        return {
            "q": int(q), "vr": 1.0, "m_r": 0.0, "v_star": 0.0,
            "z_stat": 0.0, "p_val": 1.0, "rho_1": 0.0, "n_obs": int(T)
        }
    
    r = np.diff(p)
    mu = (p[-1] - p[0]) / float(T)
    dev = r - mu
    sum_sq_dev = float(np.sum(dev**2))
    
    if sum_sq_dev <= 1e-16:
        return {
            "q": int(q), "vr": 1.0, "m_r": 0.0, "v_star": 0.0,
            "z_stat": 0.0, "p_val": 1.0, "rho_1": 0.0, "n_obs": int(T)
        }
    
    sigma_a2 = sum_sq_dev / float(T - 1)
    
    # Overlapping q-period returns
    rq = p[q:] - p[:-q]
    m = float(q) * float(T - q + 1) * (1.0 - float(q) / float(T))
    sigma_c2 = float(np.sum((rq - float(q) * mu)**2)) / m
    vr = sigma_c2 / sigma_a2
    m_r = vr - 1.0
    
    # Heteroskedasticity-robust variance V*(q)
    denom = sum_sq_dev**2
    v_star = 0.0
    for j in range(1, q):
        weight = 2.0 * float(q - j) / float(q)
        delta_j = float(np.sum((dev[j:]**2) * (dev[:-j]**2))) / denom
        v_star += (weight**2) * delta_j
        
    z_stat = m_r / np.sqrt(v_star) if v_star > 1e-16 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    
    # First-order autocorrelation
    rho_1 = float(np.sum(dev[1:] * dev[:-1]) / sum_sq_dev)
    
    return {
        "q": int(q),
        "vr": float(vr),
        "m_r": float(m_r),
        "v_star": float(v_star),
        "z_stat": float(z_stat),
        "p_val": float(p_val),
        "rho_1": float(rho_1),
        "n_obs": int(T)
    }


def compute_multi_horizon_vr(log_prices: np.ndarray, q_list: List[int] = [2, 5, 10, 30, 60]) -> Dict[int, Dict[str, float]]:
    """Evaluates Lo-MacKinlay VR across a list of horizons."""
    return {q: lo_mackinlay_vr(log_prices, q) for q in q_list}


def build_trade_time_bars(prices: np.ndarray, trades_per_bar: int = 50, trade_counts: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Constructs trade-time (transaction-time) bars.
    
    If trade_counts is provided (e.g., trade count per 1s interval),
    samples prices at cumulative trade increments of trades_per_bar.
    If trade_counts is None, treats prices as tick-by-tick trades and samples every trades_per_bar.
    """
    prices = np.asarray(prices, dtype=np.float64)
    if trade_counts is None:
        # Tick-by-tick trades
        idx = np.arange(0, len(prices), trades_per_bar)
        if idx[-1] != len(prices) - 1:
            idx = np.append(idx, len(prices) - 1)
        return prices[idx]
    
    trade_counts = np.asarray(trade_counts, dtype=np.int64)
    cum_trades = np.cumsum(trade_counts)
    total_trades = cum_trades[-1]
    
    if total_trades < trades_per_bar:
        return prices
    
    target_trades = np.arange(trades_per_bar, total_trades + 1, trades_per_bar)
    indices = np.searchsorted(cum_trades, target_trades)
    indices = np.unique(indices)
    
    # Prepend first price
    all_indices = np.concatenate([[0], indices])
    return prices[all_indices]


def compute_hourly_vr_profile(
    df: pd.DataFrame,
    price_col: str,
    time_col: str = "timestamp_utc",
    trade_col: Optional[str] = "trades",
    trades_per_bar: int = 50,
    q_list: List[int] = [2, 5, 10]
) -> pd.DataFrame:
    """
    Computes rho_1 and VR(q) broken down by hour of day (00:00 to 23:00 UTC)
    for both calendar bars and trade-time bars.
    
    Operates strictly within unbroken (date, hour) blocks to avoid overnight/inter-day jumps.
    If multiple dates are present, returns the mean and dispersion across dates for each hour.
    """
    df = df.copy()
    df["dt"] = pd.to_datetime(df[time_col])
    df["date"] = df["dt"].dt.date
    df["hour"] = df["dt"].dt.hour
    
    dates = df["date"].unique()
    hourly_records = {hr: {"cal_rhos": [], "cal_vr2": [], "cal_z2": [], "trade_rhos": [], "trade_vr2": [], "trade_z2": [], "n_cal": [], "n_tr": []} for hr in range(24)}
    
    for d in dates:
        df_d = df[df["date"] == d]
        for hr in range(24):
            sub = df_d[df_d["hour"] == hr]
            if len(sub) < 100:
                continue
            
            # 1. Calendar bars
            p_cal = np.log(sub[price_col].values)
            res_cal_2 = lo_mackinlay_vr(p_cal, 2)
            hourly_records[hr]["cal_rhos"].append(res_cal_2["rho_1"])
            hourly_records[hr]["cal_vr2"].append(res_cal_2["vr"])
            hourly_records[hr]["cal_z2"].append(res_cal_2["z_stat"])
            hourly_records[hr]["n_cal"].append(len(p_cal) - 1)
            
            # 2. Trade-time bars
            tc = sub[trade_col].values if (trade_col and trade_col in sub.columns) else None
            p_trade_raw = build_trade_time_bars(sub[price_col].values, trades_per_bar=trades_per_bar, trade_counts=tc)
            p_trade = np.log(p_trade_raw)
            if len(p_trade) > 5:
                res_tr_2 = lo_mackinlay_vr(p_trade, 2)
                hourly_records[hr]["trade_rhos"].append(res_tr_2["rho_1"])
                hourly_records[hr]["trade_vr2"].append(res_tr_2["vr"])
                hourly_records[hr]["trade_z2"].append(res_tr_2["z_stat"])
                hourly_records[hr]["n_tr"].append(len(p_trade) - 1)
                
    rows = []
    for hr in range(24):
        rec = hourly_records[hr]
        if not rec["cal_rhos"]:
            continue
        rows.append({
            "hour_utc": hr,
            "days_evaluated": len(rec["cal_rhos"]),
            "mean_calendar_bars": float(np.mean(rec["n_cal"])),
            "mean_cal_rho_1": float(np.mean(rec["cal_rhos"])),
            "std_cal_rho_1": float(np.std(rec["cal_rhos"])),
            "min_cal_rho_1": float(np.min(rec["cal_rhos"])),
            "max_cal_rho_1": float(np.max(rec["cal_rhos"])),
            "mean_cal_vr_2": float(np.mean(rec["cal_vr2"])),
            "mean_cal_z_2": float(np.mean(rec["cal_z2"])),
            "mean_trade_bars": float(np.mean(rec["n_tr"])) if rec["n_tr"] else 0.0,
            "mean_trade_rho_1": float(np.mean(rec["trade_rhos"])) if rec["trade_rhos"] else 0.0,
            "std_trade_rho_1": float(np.std(rec["trade_rhos"])) if rec["trade_rhos"] else 0.0,
            "mean_trade_vr_2": float(np.mean(rec["trade_vr2"])) if rec["trade_vr2"] else 1.0,
            "mean_trade_z_2": float(np.mean(rec["trade_z2"])) if rec["trade_z2"] else 0.0,
        })
        
    return pd.DataFrame(rows)
