"""
btc_pipeline/band_evaluation.py

Advanced Intraday Band Evaluation & Conformal Calibration (Point 7):
1. Engle & Manganelli (2004) Dynamic Quantile (DQ) test
2. Gibbs & Candes (2021) Adaptive Conformal Inference (ACI) for time-series bands
3. Continuous Ranked Probability Score (CRPS) for Gaussian predictive distributions
4. Conditional coverage breakdown by UTC hour and volatility regime
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats


def engle_manganelli_dq_test(
    breach_indicators: np.ndarray,
    alpha_nominal: float,
    band_widths: Optional[np.ndarray] = None,
    n_lags: int = 4,
) -> Dict:
    """
    Engle & Manganelli (2004) Dynamic Quantile (DQ) test.
    Tests H0: E[Hit_t | Omega_{t-1}] = 0 where Hit_t = I_t - alpha_nominal.
    Regresses Hit_t on [1, Hit_{t-1}, ..., Hit_{t-n_lags}, width_t].
    """
    I = np.asarray(breach_indicators, dtype=float)
    T = len(I)
    if T <= n_lags + 5 or alpha_nominal <= 0.0 or alpha_nominal >= 1.0:
        return {"dq_stat": 0.0, "p_value": 1.0, "df": 1, "N": T}

    hit = I - alpha_nominal
    y = hit[n_lags:]
    cols = [np.ones(len(y))]
    for lag in range(1, n_lags + 1):
        cols.append(hit[n_lags - lag : T - lag])
    if band_widths is not None:
        w = np.asarray(band_widths, dtype=float)[n_lags:]
        w_std = (w - np.mean(w)) / (np.std(w) + 1e-12)
        cols.append(w_std)

    X = np.column_stack(cols)
    k = X.shape[1]
    try:
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta_hat = XtX_inv @ (X.T @ y)
        dq_stat = float((beta_hat.T @ (X.T @ X) @ beta_hat) / (alpha_nominal * (1.0 - alpha_nominal)))
    except Exception:
        dq_stat = 0.0

    p_val = float(1.0 - stats.chi2.cdf(max(0.0, dq_stat), df=k))
    return {
        "dq_stat": dq_stat,
        "p_value": p_val,
        "df": k,
        "N": len(y),
    }


def adaptive_conformal_bands(
    abs_returns_bps: np.ndarray,
    base_half_width_bps: np.ndarray,
    alpha_target: float = 0.05,
    gamma: float = 0.01,
    calib_window: int = 288,
) -> Dict:
    """
    Gibbs & Candes (2021) Adaptive Conformal Inference (ACI) over multiplicative
    non-conformity scores s_t = |r_t| / base_half_width_t.
    Strictly causal: at step t, uses only scores from [t - calib_window, t - 1].
    """
    r_abs = np.asarray(abs_returns_bps, dtype=float)
    w = np.maximum(np.asarray(base_half_width_bps, dtype=float), 1e-6)
    T = len(r_abs)

    scores = r_abs / w
    calibrated_hw = np.copy(w)
    alpha_t = alpha_target
    err_series = np.zeros(T, dtype=int)
    alpha_trace = np.zeros(T, dtype=float)

    for t in range(T):
        if t < 20:
            q_mult = 1.0
        else:
            start = max(0, t - calib_window)
            hist_scores = scores[start:t]
            q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
            q_mult = float(np.quantile(hist_scores, q_level))

        calibrated_hw[t] = w[t] * q_mult
        err = int(r_abs[t] > calibrated_hw[t])
        err_series[t] = err
        alpha_trace[t] = alpha_t

        # Online ACI step
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err), 0.001, 0.50))

    return {
        "calibrated_half_width_bps": calibrated_hw,
        "breaches": err_series,
        "alpha_trace": alpha_trace,
        "empirical_coverage": float(1.0 - np.mean(err_series)),
        "mean_half_width_bps": float(np.mean(calibrated_hw)),
        "N": T,
    }


def compute_crps_gaussian(y_true_bps: np.ndarray, sigma_pred_bps: np.ndarray, mu_bps: float = 0.0) -> float:
    """
    Exact Continuous Ranked Probability Score (CRPS) for N(mu, sigma^2) predictive distributions.
    Lower is better.
    """
    y = np.asarray(y_true_bps, dtype=float)
    sig = np.maximum(np.asarray(sigma_pred_bps, dtype=float), 1e-6)
    z = (y - mu_bps) / sig
    crps = sig * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def evaluate_coverage_by_hour_and_regime(
    df_eval: pd.DataFrame,
    breach_col: str,
    alpha_nominal: float,
    hour_col: str = "hour_utc",
    regime_col: str = "regime",
) -> Dict:
    """
    Compute conditional coverage, sample size N, and DQ test p-values broken down
    by UTC hour (and session) and volatility regime.
    """
    by_session = {}
    if hour_col in df_eval.columns:
        hours = df_eval[hour_col].values
        sessions = {
            "Asia_00_07": (hours >= 0) & (hours < 8),
            "London_08_15": (hours >= 8) & (hours < 16),
            "NY_16_23": (hours >= 16) & (hours <= 23),
        }
        for s_name, mask in sessions.items():
            sub = df_eval.loc[mask, breach_col].values
            if len(sub) > 20:
                dq = engle_manganelli_dq_test(sub, alpha_nominal)
                by_session[s_name] = {
                    "N": int(len(sub)),
                    "coverage": round(float(1.0 - np.mean(sub)), 4),
                    "dq_p_value": round(dq["p_value"], 6),
                }

    by_regime = {}
    if regime_col in df_eval.columns:
        for reg_name, grp in df_eval.groupby(regime_col):
            sub = grp[breach_col].values
            if len(sub) > 20:
                dq = engle_manganelli_dq_test(sub, alpha_nominal)
                by_regime[str(reg_name)] = {
                    "N": int(len(sub)),
                    "coverage": round(float(1.0 - np.mean(sub)), 4),
                    "dq_p_value": round(dq["p_value"], 6),
                }

    return {"by_session": by_session, "by_regime": by_regime}
