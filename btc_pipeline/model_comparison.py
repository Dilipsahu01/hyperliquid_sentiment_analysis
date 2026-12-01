"""
btc_pipeline/model_comparison.py

Advanced Econometric Model Comparison Suite (Point 4):
1. Hansen (2005) Superior Predictive Ability (SPA) test
2. Hansen, Lunde & Nason (2011) Model Confidence Set (MCS)
3. Giacomini & White (2006) Conditional Predictive Ability (CPA) test
4. Mincer-Zarnowitz (1969) calibration regression with HAC standard errors
"""

from typing import Dict, List, Optional
import numpy as np
import statsmodels.api as sm
from scipy import stats

from btc_pipeline.models import compute_newey_west_bandwidth


def _stationary_bootstrap_indices(T: int, n_boot: int, avg_block_len: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index matrix (n_boot x T)."""
    p_stop = 1.0 / max(1.0, avg_block_len)
    idx = np.empty((n_boot, T), dtype=int)
    idx[:, 0] = rng.integers(0, T, size=n_boot)
    for t in range(1, T):
        restart = rng.random(n_boot) < p_stop
        idx[:, t] = np.where(restart, rng.integers(0, T, size=n_boot), (idx[:, t - 1] + 1) % T)
    return idx


def _hac_variance_1d(x: np.ndarray, bw: int) -> float:
    """Newey-West Bartlett kernel HAC variance of sample mean * T."""
    T = len(x)
    xc = x - np.mean(x)
    gamma0 = float(np.mean(xc * xc))
    var = gamma0
    for lag in range(1, min(bw, T - 1) + 1):
        w = 1.0 - lag / (bw + 1.0)
        cov = float(np.mean(xc[lag:] * xc[: T - lag]))
        var += 2.0 * w * cov
    return max(var, 1e-16)


def hansen_spa_test(
    loss_benchmark: np.ndarray,
    candidate_losses: Dict[str, np.ndarray],
    n_boot: int = 1000,
    avg_block_len: float = 10.0,
    seed: int = 42,
) -> Dict:
    """
    Hansen (2005) Superior Predictive Ability (SPA) test.
    H0: Benchmark is not inferior to any of the M candidate models.
    Returns consistent (SPA_c), lower (SPA_l), and upper (SPA_u) p-values.
    """
    bench = np.asarray(loss_benchmark, dtype=float)
    names = list(candidate_losses.keys())
    T = len(bench)
    M = len(names)
    d = np.column_stack([bench - np.asarray(candidate_losses[m], dtype=float) for m in names])  # T x M

    bw = compute_newey_west_bandwidth(T)
    d_bar = np.mean(d, axis=0)
    omega_sq = np.array([_hac_variance_1d(d[:, j], bw) for j in range(M)])
    se = np.sqrt(omega_sq / T)

    t_stats = np.sqrt(T) * d_bar / np.sqrt(omega_sq)
    stat_obs = float(max(0.0, np.max(t_stats)))

    # Hansen (2005) recentering thresholds
    thresh_c = -np.sqrt(omega_sq / T * 2.0 * np.log(np.log(max(T, 3))))
    mu_c = np.where(d_bar < thresh_c, d_bar, 0.0)
    mu_l = np.minimum(d_bar, 0.0)
    mu_u = np.zeros(M)

    rng = np.random.default_rng(seed)
    boot_idx = _stationary_bootstrap_indices(T, n_boot, avg_block_len, rng)
    boot_means = np.mean(d[boot_idx], axis=1)  # n_boot x M

    def _p_val(mu_null: np.ndarray) -> float:
        z_boot = np.sqrt(T) * (boot_means - d_bar + mu_null) / np.sqrt(omega_sq)
        t_boot = np.maximum(0.0, np.max(z_boot, axis=1))
        return float(np.mean(t_boot >= stat_obs))

    best_idx = int(np.argmax(t_stats))
    return {
        "spa_stat": stat_obs,
        "best_candidate": names[best_idx],
        "p_consistent": _p_val(mu_c),
        "p_lower": _p_val(mu_l),
        "p_upper": _p_val(mu_u),
        "n_candidates": M,
        "T": T,
        "n_boot": n_boot,
    }


def model_confidence_set(
    losses_dict: Dict[str, np.ndarray],
    alpha: float = 0.05,
    n_boot: int = 1000,
    avg_block_len: float = 10.0,
    seed: int = 42,
) -> Dict:
    """
    Hansen, Lunde & Nason (2011) Model Confidence Set (MCS) using the Range statistic T_R.
    Iteratively eliminates the worst-performing model until H0 of equal predictive ability
    cannot be rejected at significance level alpha.
    """
    names = list(losses_dict.keys())
    L = np.column_stack([np.asarray(losses_dict[m], dtype=float) for m in names])
    T, M = L.shape

    rng = np.random.default_rng(seed)
    boot_idx = _stationary_bootstrap_indices(T, n_boot, avg_block_len, rng)
    L_boot_means = np.mean(L[boot_idx], axis=1)  # n_boot x M

    active = list(range(M))
    elim_order = []
    mcs_pvals = {}
    running_max_p = 0.0

    while len(active) > 1:
        sub_L = L[:, active]
        sub_mean = np.mean(sub_L, axis=0)
        k = len(active)

        # Pairwise loss differentials d_{ij} = L_i - L_j
        d_ij = sub_mean[:, None] - sub_mean[None, :]  # k x k
        sub_boot = L_boot_means[:, active]
        d_boot = sub_boot[:, :, None] - sub_boot[:, None, :] - d_ij[None, :, :]  # n_boot x k x k

        var_ij = np.var(d_boot, axis=0, ddof=1) + 1e-16
        t_ij = d_ij / np.sqrt(var_ij)
        t_boot = np.abs(d_boot) / np.sqrt(var_ij)[None, :, :]

        T_R_obs = float(np.max(np.abs(t_ij)))
        T_R_boot = np.max(t_boot, axis=(1, 2))
        p_val = float(np.mean(T_R_boot >= T_R_obs))

        running_max_p = max(running_max_p, p_val)

        # Eliminate model with largest average standardized loss difference
        t_i = np.mean(d_ij, axis=1) / np.sqrt(np.mean(var_ij, axis=1) + 1e-16)
        worst_local = int(np.argmax(t_i))
        worst_global = active[worst_local]

        elim_order.append(names[worst_global])
        mcs_pvals[names[worst_global]] = round(running_max_p, 6)
        active.pop(worst_local)

    # Last surviving model gets p = 1.0
    last_model = names[active[0]]
    elim_order.append(last_model)
    mcs_pvals[last_model] = 1.0

    surviving_set = [m for m, p in mcs_pvals.items() if p >= alpha]
    return {
        "alpha": alpha,
        "surviving_models": surviving_set,
        "mcs_pvalues": mcs_pvals,
        "elimination_order": elim_order,
        "T": T,
        "n_boot": n_boot,
    }


def giacomini_white_cpa_test(
    loss_benchmark: np.ndarray,
    loss_candidate: np.ndarray,
    state_instrument: Optional[np.ndarray] = None,
) -> Dict:
    """
    Giacomini & White (2006) Conditional Predictive Ability (CPA) test.
    Tests H0: E[h_t * (L_bench_{t+1} - L_cand_{t+1})] = 0
    using instruments h_t = [1, d_t, state_t].
    """
    d = np.asarray(loss_benchmark, dtype=float) - np.asarray(loss_candidate, dtype=float)
    T = len(d)
    if T < 10:
        return {"gw_wald_stat": 0.0, "p_value": 1.0, "df": 1, "T": T}

    d_t = d[1:]
    d_lag = d[:-1]
    if state_instrument is not None:
        s_lag = np.asarray(state_instrument, dtype=float)[:-1]
        s_lag = (s_lag - np.mean(s_lag)) / (np.std(s_lag) + 1e-12)
        H = np.column_stack([np.ones(len(d_t)), d_lag, s_lag])
    else:
        H = np.column_stack([np.ones(len(d_t)), d_lag])

    Z = H * d_t[:, None]  # (T-1) x q
    n, q = Z.shape
    z_bar = np.mean(Z, axis=0)
    bw = compute_newey_west_bandwidth(n)

    # HAC covariance of Z
    Zc = Z - z_bar
    S = (Zc.T @ Zc) / n
    for lag in range(1, min(bw, n - 1) + 1):
        w = 1.0 - lag / (bw + 1.0)
        Gamma = (Zc[lag:].T @ Zc[: n - lag]) / n
        S += w * (Gamma + Gamma.T)

    try:
        S_inv = np.linalg.pinv(S)
        wald_stat = float(n * (z_bar @ S_inv @ z_bar))
    except Exception:
        wald_stat = 0.0

    p_val = float(1.0 - stats.chi2.cdf(max(0.0, wald_stat), df=q))
    return {
        "gw_wald_stat": wald_stat,
        "p_value": p_val,
        "df": q,
        "T": n,
        "bandwidth": bw,
    }


def mincer_zarnowitz_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Mincer-Zarnowitz (1969) forecast calibration regression:
    y_true = alpha + beta * y_pred + eps (with Newey-West HAC covariance).
    Tests joint H0: alpha = 0 and beta = 1.
    """
    y = np.asarray(y_true, dtype=float)
    x = np.asarray(y_pred, dtype=float)
    T = len(y)
    bw = compute_newey_west_bandwidth(T)

    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": bw})

    alpha_hat = float(res.params[0])
    beta_hat = float(res.params[1])
    se_alpha = float(res.bse[0])
    se_beta = float(res.bse[1])

    # Joint Wald test H0: alpha = 0, beta = 1
    R = np.eye(2)
    r_vec = np.array([0.0, 1.0])
    diff = res.params - r_vec
    try:
        cov = res.cov_params()
        wald_stat = float(diff @ np.linalg.pinv(cov) @ diff)
        joint_p = float(1.0 - stats.chi2.cdf(max(0.0, wald_stat), df=2))
    except Exception:
        wald_stat = 0.0
        joint_p = 1.0

    return {
        "alpha": alpha_hat,
        "beta": beta_hat,
        "se_alpha": se_alpha,
        "se_beta": se_beta,
        "r2": float(res.rsquared),
        "joint_wald_stat": wald_stat,
        "joint_p_value": joint_p,
        "bandwidth": bw,
        "T": T,
    }
