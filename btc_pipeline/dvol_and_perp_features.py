"""
btc_pipeline/dvol_and_perp_features.py

Phase 2 External Features & Deribit DVOL Baseline (Points 2, 3, 6):
1. DeribitDVOLBaseline: Implied volatility benchmark from Deribit DVOL
2. Causal merger of DVOL, Binance Futures funding rate, Perp-Spot basis,
   and scheduled macro/ETF/halving event flags strictly respecting 21:00 UTC cutoff
3. Extended 2019-2026 daily RV builder for full structural-break & era analysis
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from btc_pipeline.stronger_baselines import enrich_daily_with_harq_shar


class DeribitDVOLBaseline:
    """
    Market-implied variance forecast from Deribit BTC DVOL index:
    var_pred_{t+1} = (DVOL_t / 100)^2 / 365.
    """

    def __init__(self):
        self.name = "Deribit_DVOL"

    def fit(self, train_df: pd.DataFrame):
        return self

    def predict_variance(self, df: pd.DataFrame) -> np.ndarray:
        return np.maximum(df["dvol_var"].values, 1e-8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.maximum(df["dvol_close"].values / 100.0, 0.05)


def build_phase2_daily_feature_matrix(data_dir: Path = Path("data")) -> pd.DataFrame:
    """
    Build enriched daily feature matrix with DVOL, funding rates, perp-spot basis,
    and scheduled macro/regime flags strictly aligned to the 21:00 UTC cutoff.
    """
    df = pd.read_parquet(data_dir / "engineered_features_master.parquet")
    df_1h = pd.read_parquet(data_dir / "btc_1h_2023_2026.parquet")
    df = enrich_daily_with_harq_shar(df, df_1h)
    df["cutoff_date"] = pd.to_datetime(df["cutoff_date"]).dt.normalize()

    # 1. Deribit DVOL (daily close; lagged 1 day if needed, or aligned to cutoff_date)
    dvol_path = data_dir / "deribit_dvol_daily.parquet"
    if dvol_path.exists():
        dvol = pd.read_parquet(dvol_path).copy()
        dvol["cutoff_date"] = pd.to_datetime(dvol["date"]).dt.normalize()
        # Use previous day's 00:00 UTC close (or prior DVOL) to guarantee zero 21:00 UTC lookahead
        dvol["dvol_close_causal"] = dvol["dvol_close"].shift(1).bfill()
        dvol["dvol_var"] = (dvol["dvol_close_causal"] / 100.0) ** 2 / 365.0
        dvol["dvol_chg_1d"] = dvol["dvol_close_causal"].diff().fillna(0.0)
        df = df.merge(
            dvol[["cutoff_date", "dvol_close_causal", "dvol_var", "dvol_chg_1d"]].rename(
                columns={"dvol_close_causal": "dvol_close"}
            ),
            on="cutoff_date",
            how="left",
        )
        df["dvol_close"] = df["dvol_close"].ffill().bfill()
        df["dvol_var"] = df["dvol_var"].ffill().bfill()
        df["dvol_chg_1d"] = df["dvol_chg_1d"].fillna(0.0)
        df["vrp_dvol_minus_rv"] = df["dvol_var"] - df["rv"]

    # 2. Binance Futures 8h Funding Rate strictly <= 21:00 UTC cutoff
    fund_path = data_dir / "binance_funding_btc.parquet"
    if fund_path.exists():
        fund = pd.read_parquet(fund_path).copy()
        fund["funding_time"] = pd.to_datetime(fund["funding_time"], utc=True)
        shifted = fund["funding_time"] + pd.Timedelta(hours=3)
        fund["cutoff_date"] = shifted.dt.tz_localize(None).dt.normalize()
        f_daily = fund.groupby("cutoff_date").agg(
            funding_rate_8h=("funding_rate", "mean"),
            funding_rate_abs=("funding_rate", lambda x: float(np.mean(np.abs(x)))),
        ).reset_index()
        f_daily["funding_rate_3d_ma"] = f_daily["funding_rate_8h"].rolling(3, min_periods=1).mean()
        df = df.merge(f_daily, on="cutoff_date", how="left")
        for col in ["funding_rate_8h", "funding_rate_abs", "funding_rate_3d_ma"]:
            df[col] = df[col].ffill().fillna(0.0)

    # 3. Perp-Spot Basis (bps) at 20:00 UTC bar (strictly < 21:00 UTC cutoff)
    perp_path = data_dir / "binance_perp_1h_2023_2026.parquet"
    if perp_path.exists():
        perp = pd.read_parquet(perp_path).copy()
        perp["open_time"] = pd.to_datetime(perp["open_time"], utc=True)
        spot = df_1h[["open_time", "close"]].rename(columns={"close": "spot_close"})
        spot["open_time"] = pd.to_datetime(spot["open_time"], utc=True)
        m = perp[["open_time", "close"]].rename(columns={"close": "perp_close"}).merge(spot, on="open_time", how="inner")
        m["basis_bps"] = ((m["perp_close"] - m["spot_close"]) / m["spot_close"]) * 10000.0
        shifted = m["open_time"] + pd.Timedelta(hours=3)
        m["cutoff_date"] = shifted.dt.tz_localize(None).dt.normalize()
        b_daily = m.groupby("cutoff_date").agg(
            perp_basis_bps=("basis_bps", "last"),
            perp_basis_mean_bps=("basis_bps", "mean"),
        ).reset_index()
        df = df.merge(b_daily, on="cutoff_date", how="left")
        df["perp_basis_bps"] = df["perp_basis_bps"].ffill().fillna(0.0)
        df["perp_basis_mean_bps"] = df["perp_basis_mean_bps"].ffill().fillna(0.0)

    # 4. Scheduled macro event flags + ETF/halving/weekend dummies
    cal_path = data_dir / "macro_events_calendar.json"
    if cal_path.exists():
        with open(cal_path) as f:
            raw = json.load(f)
        events = raw["events"] if isinstance(raw, dict) and "events" in raw else raw
        ev_df = pd.DataFrame(events)
        ev_df["ev_date"] = pd.to_datetime(ev_df["timestamp_utc"].str.replace(" UTC", "", regex=False)).dt.normalize()
        fomc_dates = set(ev_df.loc[ev_df["category"] == "FOMC", "ev_date"])
        cpi_dates = set(ev_df.loc[ev_df["category"] == "CPI", "ev_date"])
        nfp_dates = set(ev_df.loc[ev_df["category"] == "NFP", "ev_date"])
        df["is_fomc_day"] = df["cutoff_date"].isin(fomc_dates).astype(float)
        df["is_cpi_day"] = df["cutoff_date"].isin(cpi_dates).astype(float)
        df["is_nfp_day"] = df["cutoff_date"].isin(nfp_dates).astype(float)
        df["is_macro_event_day"] = ((df["is_fomc_day"] + df["is_cpi_day"] + df["is_nfp_day"]) > 0).astype(float)

    df["is_etf_era"] = (df["cutoff_date"] >= pd.Timestamp("2024-01-11")).astype(float)
    df["is_post_halving"] = (df["cutoff_date"] >= pd.Timestamp("2024-04-20")).astype(float)
    df["is_weekend"] = df["cutoff_date"].dt.dayofweek.isin([5, 6]).astype(float)

    return df


def build_extended_2019_2026_daily(data_dir: Path = Path("data")) -> pd.DataFrame:
    """
    Build daily 21:00 UTC realized variance dataset from 2019-01-01 to 2026-11-24
    for multi-era structural break analysis (Pre-2020, 2020-21, FTX 2022, ETF 2024, Post-Halving).
    """
    df_1h = pd.read_parquet(data_dir / "btc_1h_2019_2026.parquet").copy()
    df_1h["open_time"] = pd.to_datetime(df_1h["open_time"], utc=True)
    df_1h = df_1h.sort_values("open_time").reset_index(drop=True)
    df_1h["ret"] = np.log(df_1h["close"].astype(float)).diff()
    df_1h = df_1h.dropna(subset=["ret"]).copy()

    shifted = df_1h["open_time"] + pd.Timedelta(hours=3)
    df_1h["cutoff_date"] = shifted.dt.tz_localize(None).dt.normalize()
    df_1h["r2"] = df_1h["ret"] ** 2

    daily = df_1h.groupby("cutoff_date").agg(rv=("r2", "sum"), n_bars=("r2", "count")).reset_index()
    daily = daily[daily["n_bars"] >= 20].sort_values("cutoff_date").reset_index(drop=True)
    daily["rv_w"] = daily["rv"].rolling(7, min_periods=1).mean()
    daily["rv_m"] = daily["rv"].rolling(30, min_periods=1).mean()
    daily["rv_ann"] = np.sqrt(daily["rv"] * 365.0)
    daily["target_rv_next"] = daily["rv"].shift(-1)
    daily = daily.dropna(subset=["target_rv_next"]).reset_index(drop=True)
    return daily
