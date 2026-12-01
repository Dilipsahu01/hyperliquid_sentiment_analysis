"""
btc_pipeline/structural_breaks.py

Regime & Structural Break Diagnostics (Point 6):
1. Era-by-era OOS evaluation (Pre-2020, 2020-2021 Cycle, 2022 FTX Bear,
   2023 Recovery, 2024 ETF Launch, 2024-2026 Post-Halving)
2. Chow (1960) structural break F-test at regime dates
3. Brown-Durbin-Evans (1975) CUSUM stability test on recursive OLS residuals
"""

from typing import Dict, List
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from btc_pipeline.models import qlike_loss, diebold_mariano_test


ERAS = [
    ("Pre_2020", "2019-01-01", "2019-12-31"),
    ("2020_2021_Cycle", "2020-01-01", "2021-12-31"),
    ("2022_FTX_Bear", "2022-01-01", "2022-12-31"),
    ("2023_Recovery", "2023-01-01", "2024-01-10"),
    ("2024_ETF_PreHalving", "2024-01-11", "2024-04-19"),
    ("2024_2026_PostHalving", "2024-04-20", "2026-12-31"),
]


def evaluate_by_era(
    dates: pd.Series,
    y_true_var: np.ndarray,
    pred_benchmark_var: np.ndarray,
    pred_candidate_var: np.ndarray,
    candidate_name: str = "Candidate",
    benchmark_name: str = "HAR-RV",
) -> List[Dict]:
    """
    Evaluate QLIKE and HLN-corrected Diebold-Mariano statistics separately across historical eras.
    """
    dt = pd.to_datetime(dates)
    loss_b = qlike_loss(y_true_var, pred_benchmark_var)
    loss_c = qlike_loss(y_true_var, pred_candidate_var)

    out = []
    for era_name, start_s, end_s in ERAS:
        mask = (dt >= pd.Timestamp(start_s)) & (dt <= pd.Timestamp(end_s))
        n_era = int(mask.sum())
        if n_era < 10:
            continue
        dm = diebold_mariano_test(loss_b[mask], loss_c[mask], h=1, return_details=True)
        out.append({
            "era": era_name,
            "start": start_s,
            "end": end_s,
            "N": n_era,
            f"{benchmark_name}_qlike": round(float(np.mean(loss_b[mask])), 5),
            f"{candidate_name}_qlike": round(float(np.mean(loss_c[mask])), 5),
            "dm_stat": round(float(dm["dm_stat"]), 4),
            "p_two_sided": round(float(dm["p_two_sided"]), 6),
        })
    return out


def chow_structural_break_test(
    df: pd.DataFrame,
    break_date: str,
    feature_cols: List[str] = ["rv", "rv_w", "rv_m"],
    target_col: str = "target_rv_next",
    date_col: str = "cutoff_date",
) -> Dict:
    """
    Chow (1960) F-test for structural break in HAR-RV parameters at break_date.
    """
    dt = pd.to_datetime(df[date_col])
    bp = pd.Timestamp(break_date)
    mask1 = dt < bp
    mask2 = dt >= bp
    n1, n2 = int(mask1.sum()), int(mask2.sum())
    k = len(feature_cols) + 1

    if n1 <= k + 5 or n2 <= k + 5:
        return {"break_date": break_date, "f_stat": 0.0, "p_value": 1.0, "n1": n1, "n2": n2}

    X_all = sm.add_constant(df[feature_cols].values)
    y_all = df[target_col].values

    rss_pooled = float(np.sum(sm.OLS(y_all, X_all).fit().resid ** 2))
    rss1 = float(np.sum(sm.OLS(y_all[mask1], X_all[mask1]).fit().resid ** 2))
    rss2 = float(np.sum(sm.OLS(y_all[mask2], X_all[mask2]).fit().resid ** 2))

    rss_split = rss1 + rss2
    denom = max(rss_split, 1e-16)
    f_stat = float(((rss_pooled - rss_split) / k) / (denom / (n1 + n2 - 2 * k)))
    p_val = float(1.0 - stats.f.cdf(max(0.0, f_stat), dfn=k, dfd=n1 + n2 - 2 * k))

    return {
        "break_date": break_date,
        "f_stat": round(f_stat, 4),
        "p_value": round(p_val, 6),
        "n1": n1,
        "n2": n2,
        "break_detected_5pct": bool(p_val < 0.05),
    }


def cusum_stability_test(
    df: pd.DataFrame,
    feature_cols: List[str] = ["rv", "rv_w", "rv_m"],
    target_col: str = "target_rv_next",
) -> Dict:
    """
    Brown-Durbin-Evans (1975) CUSUM test on OLS residuals.
    """
    from statsmodels.stats.diagnostic import breaks_cusumolsresid

    X = sm.add_constant(df[feature_cols].values)
    y = df[target_col].values
    ols_res = sm.OLS(y, X).fit()
    stat, p_val, _ = breaks_cusumolsresid(ols_res.resid, ddof=X.shape[1])
    return {
        "cusum_stat": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "N": int(len(y)),
        "unstable_at_5pct": bool(p_val < 0.05),
    }
