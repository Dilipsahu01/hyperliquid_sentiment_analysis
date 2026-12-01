"""
btc_pipeline/stronger_baselines.py

Stronger Econometric Volatility Baselines (Point 2):
1. EWMARiskMetricsBaseline (lambda = 0.94)
2. GJRGARCHBaseline (GJR-GARCH(1,1,1) with Student-t innovations)
3. EGARCHBaseline (EGARCH(1,1) with Student-t innovations)
4. HARJBaseline (HAR-RV + discontinuous jump variation)
5. HARQBaseline (Bollerslev, Patton, Quaedvlieg 2016 Realized Quarticity attenuation)
6. SemivarianceHARBaseline (Patton & Sheppard 2015 upside/downside RV+ and RV-)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model


def enrich_daily_with_harq_shar(df_daily: pd.DataFrame, df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Causally compute Realized Quarticity (RQ) and Signed Semivariances (RV+, RV-)
    from hourly bars strictly up to each day's 21:00 UTC cutoff.
    """
    b1h = df_1h.copy()
    b1h["open_time"] = pd.to_datetime(b1h["open_time"], utc=True)
    b1h = b1h.sort_values("open_time").reset_index(drop=True)
    b1h["ret"] = np.log(b1h["close"].astype(float)).diff()
    b1h = b1h.dropna(subset=["ret"]).copy()

    # Map each 1h bar to its 21:00 UTC cutoff_date:
    # Bars with hour < 21 belong to that calendar date's 21:00 UTC cutoff;
    # Bars with hour >= 21 belong to the next calendar date's 21:00 UTC cutoff.
    shifted_ts = b1h["open_time"] + pd.Timedelta(hours=3)
    b1h["cutoff_date"] = shifted_ts.dt.tz_localize(None).dt.normalize()

    b1h["r2"] = b1h["ret"] ** 2
    b1h["r4"] = b1h["ret"] ** 4
    b1h["r2_pos"] = np.where(b1h["ret"] > 0.0, b1h["r2"], 0.0)
    b1h["r2_neg"] = np.where(b1h["ret"] < 0.0, b1h["r2"], 0.0)

    agg = b1h.groupby("cutoff_date").agg(
        n_bars=("r2", "count"),
        rq_sum=("r4", "sum"),
        rv_pos=("r2_pos", "sum"),
        rv_neg=("r2_neg", "sum"),
    ).reset_index()

    # RQ = (M / 3) * sum(r_i^4)
    agg["rq"] = (agg["n_bars"] / 3.0) * agg["rq_sum"]
    agg["sqrt_rq"] = np.sqrt(np.maximum(agg["rq"], 0.0))

    out = df_daily.copy()
    out["cutoff_date"] = pd.to_datetime(out["cutoff_date"]).dt.normalize()
    out = out.merge(agg[["cutoff_date", "rq", "sqrt_rq", "rv_pos", "rv_neg"]], on="cutoff_date", how="left")
    out["rq"] = out["rq"].fillna(out["rv"] ** 2)
    out["sqrt_rq"] = out["sqrt_rq"].fillna(out["rv"])
    out["rv_pos"] = out["rv_pos"].fillna(0.5 * out["rv"])
    out["rv_neg"] = out["rv_neg"].fillna(0.5 * out["rv"])
    return out


class EWMARiskMetricsBaseline:
    """RiskMetrics (1996) Exponentially Weighted Moving Average variance (lambda=0.94)."""

    def __init__(self, lam: float = 0.94):
        self.lam = lam
        self.name = f"EWMA_{lam:.2f}"
        self.init_var = None

    def fit(self, train_df: pd.DataFrame):
        r_dec = train_df["daily_ret"].values / 100.0
        self.init_var = float(np.var(r_dec)) if len(r_dec) > 1 else 1e-4
        return self

    def predict_variance(self, df: pd.DataFrame) -> np.ndarray:
        r_dec = df["daily_ret"].values / 100.0
        n = len(r_dec)
        vars_out = np.empty(n, dtype=float)
        v = self.init_var if self.init_var is not None else float(np.var(r_dec))
        for i in range(n):
            v = self.lam * v + (1.0 - self.lam) * (r_dec[i] ** 2)
            vars_out[i] = max(v, 1e-8)
        return vars_out

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.sqrt(self.predict_variance(df) * 365.0)


class _ArchFamilyBaseline:
    """Shared wrapper for arch-package GARCH-family models (GJR-GARCH, EGARCH)."""

    def __init__(self, name: str, vol_type: str, o_lag: int = 0):
        self.name = name
        self.vol_type = vol_type
        self.o_lag = o_lag
        self.res = None
        self.last_var = None

    def fit(self, train_df: pd.DataFrame):
        returns = train_df["daily_ret"].values
        try:
            am = arch_model(returns, vol=self.vol_type, p=1, o=self.o_lag, q=1, dist="StudentsT", rescale=False)
            self.res = am.fit(disp="off", show_warning=False)
            forecasts = self.res.forecast(horizon=1)
            self.last_var = float(forecasts.variance.dropna().iloc[-1, 0])
        except Exception:
            self.last_var = float(np.var(returns))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.res is not None:
            try:
                am = arch_model(df["daily_ret"].values, vol=self.vol_type, p=1, o=self.o_lag, q=1, dist="StudentsT", rescale=False)
                fitted = am.fix(self.res.params)
                cond_var = fitted.conditional_volatility ** 2
                vol_ann = np.sqrt(cond_var * 365.0) / 100.0
                return np.maximum(vol_ann, 0.05)
            except Exception:
                pass
        vol_ann = np.sqrt(self.last_var * 365.0) / 100.0
        return np.full(len(df), max(vol_ann, 0.05))

    def predict_variance(self, df: pd.DataFrame) -> np.ndarray:
        vol_ann = self.predict(df)
        return (vol_ann ** 2) / 365.0


class GJRGARCHBaseline(_ArchFamilyBaseline):
    """Glosten-Jagannathan-Runkle GARCH(1,1,1) with Student-t innovations."""

    def __init__(self):
        super().__init__(name="GJR-GARCH(1,1,1)-t", vol_type="Garch", o_lag=1)


class EGARCHBaseline(_ArchFamilyBaseline):
    """Nelson (1991) EGARCH(1,1) with Student-t innovations."""

    def __init__(self):
        super().__init__(name="EGARCH(1,1)-t", vol_type="EGARCH", o_lag=0)


class HARJBaseline:
    """Andersen, Bollerslev & Diebold (2007) HAR-RV-J with discontinuous jump component."""

    def __init__(self):
        self.name = "HAR-J"
        self.params = None

    def fit(self, train_df: pd.DataFrame):
        X = sm.add_constant(train_df[["rv", "rv_w", "rv_m", "jump"]].values)
        y = train_df["target_rv_next"].values
        mask = ~np.isnan(y)
        res = sm.OLS(y[mask], X[mask]).fit()
        self.params = res.params
        return self

    def predict_variance(self, df: pd.DataFrame) -> np.ndarray:
        X = sm.add_constant(df[["rv", "rv_w", "rv_m", "jump"]].values, has_constant="add")
        return np.maximum(X @ self.params, 1e-8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.sqrt(self.predict_variance(df) * 365.0)


class HARQBaseline:
    """
    Bollerslev, Patton & Quaedvlieg (2016) HARQ model:
    RV_{t+1} = b0 + b1 * RV_t + b1Q * (RV_t * sqrt(RQ_t)) + bw * RV_w + bm * RV_m
    """

    def __init__(self):
        self.name = "HARQ"
        self.params = None
        self.rq_cap = None

    def _design(self, df: pd.DataFrame, rq_cap: float) -> np.ndarray:
        sqrt_rq = np.minimum(df["sqrt_rq"].values, rq_cap)
        rv_x_rq = df["rv"].values * sqrt_rq
        return sm.add_constant(
            np.column_stack([df["rv"].values, rv_x_rq, df["rv_w"].values, df["rv_m"].values]),
            has_constant="add",
        )

    def fit(self, train_df: pd.DataFrame):
        self.rq_cap = float(np.nanpercentile(train_df["sqrt_rq"].values, 99.0))
        X = self._design(train_df, self.rq_cap)
        y = train_df["target_rv_next"].values
        mask = ~np.isnan(y)
        res = sm.OLS(y[mask], X[mask]).fit()
        self.params = res.params
        return self

    def predict_variance(self, df: pd.DataFrame) -> np.ndarray:
        X = self._design(df, self.rq_cap)
        return np.maximum(X @ self.params, 1e-8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.sqrt(self.predict_variance(df) * 365.0)


class SemivarianceHARBaseline:
    """
    Patton & Sheppard (2015) SHAR model:
    RV_{t+1} = b0 + b_pos * RV^+_t + b_neg * RV^-_t + bw * RV_w + bm * RV_m
    """

    def __init__(self):
        self.name = "SHAR"
        self.params = None

    def fit(self, train_df: pd.DataFrame):
        X = sm.add_constant(train_df[["rv_pos", "rv_neg", "rv_w", "rv_m"]].values)
        y = train_df["target_rv_next"].values
        mask = ~np.isnan(y)
        res = sm.OLS(y[mask], X[mask]).fit()
        self.params = res.params
        return self

    def predict_variance(self, df: pd.DataFrame) -> np.ndarray:
        X = sm.add_constant(df[["rv_pos", "rv_neg", "rv_w", "rv_m"]].values, has_constant="add")
        return np.maximum(X @ self.params, 1e-8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.sqrt(self.predict_variance(df) * 365.0)
