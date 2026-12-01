"""
btc_pipeline/vol_targeting_sim.py

Economic Value & Volatility-Targeting Simulation (Point 8):
- Target annualized volatility (e.g. 40%): w_t = clip(sigma_target / sigma_hat_{t+1}, 0.0, 2.0)
- Deducts taker fees, slippage, and daily Binance perpetual funding carry
- Reports Net Return, Annualized Sharpe, Turnover, Capacity estimate, and
  Certainty-Equivalent Gain (CEG) for risk aversion gamma = 3.0.
"""

from typing import Dict
import numpy as np
import pandas as pd


def evaluate_vol_targeting_strategy(
    returns_dec: np.ndarray,
    sigma_ann_pred: np.ndarray,
    funding_rate_8h: np.ndarray,
    target_vol_ann: float = 0.40,
    max_leverage: float = 2.0,
    fee_plus_slippage_bps: float = 7.0,
    gamma_risk_aversion: float = 3.0,
) -> Dict:
    """
    Simulate daily volatility-targeted BTC exposure with transaction & funding costs.
    """
    r = np.asarray(returns_dec, dtype=float)
    sig = np.maximum(np.asarray(sigma_ann_pred, dtype=float), 0.10)
    fund_daily = np.asarray(funding_rate_8h, dtype=float) * 3.0  # 3x 8h settlements/day

    w = np.clip(target_vol_ann / sig, 0.0, max_leverage)
    dw = np.abs(np.diff(np.concatenate([[0.0], w])))
    cost_rate = fee_plus_slippage_bps / 10000.0

    gross_ret = w * r
    tx_cost = dw * cost_rate
    funding_cost = w * fund_daily
    net_ret = gross_ret - tx_cost - funding_cost

    mean_d = float(np.mean(net_ret))
    std_d = float(np.std(net_ret, ddof=1)) + 1e-12
    sharpe = float((mean_d / std_d) * np.sqrt(365.0))

    # Certainty-Equivalent Return (annualized)
    ce_ann = float((mean_d - 0.5 * gamma_risk_aversion * (std_d ** 2)) * 365.0)
    cum_ret = float(np.prod(1.0 + net_ret) - 1.0)
    daily_turnover = float(np.mean(dw))

    # Buy & Hold (w = 1.0, paying daily funding)
    bh_ret = r - fund_daily
    bh_mean = float(np.mean(bh_ret))
    bh_std = float(np.std(bh_ret, ddof=1)) + 1e-12
    bh_sharpe = float((bh_mean / bh_std) * np.sqrt(365.0))
    bh_ce_ann = float((bh_mean - 0.5 * gamma_risk_aversion * (bh_std ** 2)) * 365.0)

    return {
        "n_days": int(len(r)),
        "net_cumulative_return": round(cum_ret, 4),
        "annualized_sharpe": round(sharpe, 4),
        "certainty_equivalent_ann": round(ce_ann, 4),
        "ce_gain_vs_bh": round(ce_ann - bh_ce_ann, 4),
        "avg_daily_turnover": round(daily_turnover, 4),
        "annualized_turnover": round(daily_turnover * 365.0, 2),
        "avg_leverage": round(float(np.mean(w)), 4),
        "bh_sharpe": round(bh_sharpe, 4),
        "bh_certainty_equivalent_ann": round(bh_ce_ann, 4),
    }
