"""
scripts/fetch_phase2_external_data.py

Fetches verified free public market data for Phase 2:
1. Deribit DVOL daily index (BTC, 2021-03-24 to 2026-11-30)
2. Deribit live options book summary (IV, skew, term structure snapshot)
3. Binance USDT-M Futures BTCUSDT historical funding rates (2019-09-10 to 2026-11-30)
4. Binance Spot BTCUSDT 1h klines extension (2019-01-01 to 2022-12-31) merged with 2023-2026
5. Binance USDT-M Futures BTCUSDT 1h klines (2023-01-01 to 2026-11-25) for perp-spot basis
"""

import json
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _curl_json(url: str, max_time: int = 20) -> dict | list:
    res = subprocess.run(
        ["curl", "-sS", "--max-time", str(max_time), "--retry", "2", url],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def fetch_deribit_dvol() -> pd.DataFrame:
    out_path = DATA_DIR / "deribit_dvol_daily.parquet"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        print(f"[DVOL] Loaded cached {len(df)} rows ({df['date'].min()} to {df['date'].max()})")
        return df

    start_ms = int(pd.Timestamp("2021-03-24", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    rows = []
    cur = start_ms
    chunk_ms = 365 * 86400 * 1000

    while cur < end_ms:
        nxt = min(end_ms, cur + chunk_ms)
        url = (
            f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
            f"?currency=BTC&start_timestamp={cur}&end_timestamp={nxt}&resolution=86400"
        )
        payload = _curl_json(url)
        data = payload.get("result", {}).get("data", [])
        rows.extend(data)
        cur = nxt + 86400 * 1000
        time.sleep(0.15)

    df = pd.DataFrame(rows, columns=["timestamp_ms", "dvol_open", "dvol_high", "dvol_low", "dvol_close"])
    df["date"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    print(f"[DVOL] Saved {len(df)} daily rows ({df['date'].min().date()} to {df['date'].max().date()})")
    return df


def fetch_deribit_options_snapshot() -> dict:
    out_path = DATA_DIR / "deribit_options_snapshot.json"
    url = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"
    payload = _curl_json(url, max_time=25)
    opts = payload.get("result", [])
    records = []
    for o in opts:
        iv = o.get("mark_iv")
        if iv and iv > 0:
            records.append({
                "instrument_name": o.get("instrument_name"),
                "mark_iv": float(iv),
                "open_interest": float(o.get("open_interest") or 0.0),
                "underlying_price": float(o.get("underlying_price") or 0.0),
            })
    summary = {
        "n_active_options": len(records),
        "mean_mark_iv": round(float(np.mean([r["mark_iv"] for r in records])), 2) if records else None,
        "median_mark_iv": round(float(np.median([r["mark_iv"] for r in records])), 2) if records else None,
        "note": "Deribit free public API provides live options chain snapshots and historical DVOL daily index (2021-2026); historical multi-strike option chains require paid archive.",
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Options] Saved live snapshot ({summary['n_active_options']} active contracts, median IV={summary['median_mark_iv']}%)")
    return summary


def fetch_binance_funding() -> pd.DataFrame:
    out_path = DATA_DIR / "binance_funding_btc.parquet"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        print(f"[Funding] Loaded cached {len(df)} rows")
        return df

    start_ms = int(pd.Timestamp("2019-09-10", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    rows = []
    cur = start_ms

    while cur < end_ms:
        url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&startTime={cur}&limit=1000"
        data = _curl_json(url)
        if not data:
            break
        rows.extend(data)
        last_ts = int(data[-1]["fundingTime"])
        if last_ts <= cur or len(data) < 1000:
            break
        cur = last_ts + 1
        time.sleep(0.08)

    df = pd.DataFrame(rows)
    df["funding_time"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["funding_rate"] = df["fundingRate"].astype(float)
    df = df.drop_duplicates(subset=["fundingTime"]).sort_values("fundingTime").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    print(f"[Funding] Saved {len(df)} 8h funding rows ({df['funding_time'].min()} to {df['funding_time'].max()})")
    return df


def _fetch_binance_1h_range(base_url: str, start_str: str, end_str: str, limit: int = 1000) -> pd.DataFrame:
    start_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)
    rows = []
    cur = start_ms

    while cur < end_ms:
        url = f"{base_url}?symbol=BTCUSDT&interval=1h&startTime={cur}&endTime={end_ms}&limit={limit}"
        data = _curl_json(url)
        if not data:
            break
        rows.extend(data)
        last_open = int(data[-1][0])
        if last_open <= cur or len(data) < limit:
            break
        cur = last_open + 3600 * 1000
        time.sleep(0.05)

    cols = [
        "open_time_ms", "open", "high", "low", "close", "volume",
        "close_time_ms", "quote_volume", "trades", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore",
    ]
    df = pd.DataFrame(rows, columns=cols)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    df["open_time"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time_ms"], unit="ms", utc=True)
    df = df.drop(columns=["ignore"], errors="ignore")
    return df.drop_duplicates(subset=["open_time_ms"]).sort_values("open_time_ms").reset_index(drop=True)


def fetch_2019_2026_spot_1h() -> pd.DataFrame:
    out_path = DATA_DIR / "btc_1h_2019_2026.parquet"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        print(f"[Spot 1h 2019-2026] Loaded cached {len(df)} rows")
        return df

    df_pre = _fetch_binance_1h_range(
        "https://api.binance.com/api/v3/klines", "2019-01-01", "2022-12-31 23:59:59", limit=1000
    )
    df_23_26 = pd.read_parquet(DATA_DIR / "btc_1h_2023_2026.parquet").drop(columns=["ignore"], errors="ignore")
    df_all = pd.concat([df_pre, df_23_26], ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["open_time_ms"]).sort_values("open_time_ms").reset_index(drop=True)
    df_all.to_parquet(out_path, index=False)
    print(f"[Spot 1h 2019-2026] Saved {len(df_all)} hourly rows ({df_all['open_time'].min()} to {df_all['open_time'].max()})")
    return df_all


def fetch_perp_1h_basis() -> pd.DataFrame:
    out_path = DATA_DIR / "binance_perp_1h_2023_2026.parquet"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        print(f"[Perp 1h 2023-2026] Loaded cached {len(df)} rows")
        return df

    df_perp = _fetch_binance_1h_range(
        "https://fapi.binance.com/fapi/v1/klines", "2023-01-01", "2026-11-25 12:00:00", limit=1500
    )
    df_perp.to_parquet(out_path, index=False)
    print(f"[Perp 1h 2023-2026] Saved {len(df_perp)} hourly rows ({df_perp['open_time'].min()} to {df_perp['open_time'].max()})")
    return df_perp


def main():
    fetch_deribit_dvol()
    fetch_deribit_options_snapshot()
    fetch_binance_funding()
    fetch_2019_2026_spot_1h()
    fetch_perp_1h_basis()


if __name__ == "__main__":
    main()
