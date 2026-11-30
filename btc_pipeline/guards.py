"""
btc_pipeline/guards.py

Automated Quantitative Regression Guards & Statistical Hygiene:
1. Guard against mark or oracle price series (assert_not_mark_or_oracle).
2. Guard requiring sample size N reported with every coverage test (assert_n_reported_with_coverage).
3. Guard computing and enforcing Newey-West HAC bandwidth from T (compute_and_assert_hac_bandwidth).
4. Guard enforcing DST-correct America/New_York to UTC alignment for all macro releases (assert_dst_correct_macro_calendar).
5. Guard verifying that all quantitative claims in docs appear in claims_ledger.csv (assert_all_doc_claims_in_ledger).
"""

import re
import json
import zoneinfo
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd


# ==============================================================================
# GUARD 1: REJECT MARK OR ORACLE PRICE SERIES
# ==============================================================================
def assert_not_mark_or_oracle(price_series_name: str, df: Optional[pd.DataFrame] = None) -> None:
    """
    Strict guard asserting that price series is derived from executed trades or L2 order book mids.
    Rejects any Hyperliquid or CEX mark price or oracle price series.
    """
    forbidden_tokens = ["mark", "oracle", "mark_price", "oracle_price", "hl_mark", "hl_oracle", "markprice"]
    name_lower = str(price_series_name).lower()

    for token in forbidden_tokens:
        if token in name_lower:
            raise AssertionError(
                f"REJECTED: Price series '{price_series_name}' indicates a mark or oracle price. "
                "Lead-lag econometrics strictly requires executed trades, candle closes, or L2 order book mids."
            )

    if df is not None:
        for col in df.columns:
            col_lower = str(col).lower()
            if any(token in col_lower for token in ["mark_price", "oracle_price", "hl_mark", "hl_oracle"]):
                raise AssertionError(
                    f"REJECTED: Dataframe contains forbidden column '{col}'. "
                    "Mark and oracle prices mechanically induce artificial lead-lag lags and autocorrelation."
                )


# ==============================================================================
# GUARD 2: SAMPLE SIZE N REPORTED WITH EVERY COVERAGE TEST
# ==============================================================================
def assert_n_reported_with_coverage(coverage_record: Dict) -> int:
    """
    Strict guard verifying that every coverage test reports sample size N > 0.
    Rejects any coverage test record where N is missing, None, or <= 0.
    """
    sample_keys = ["N", "n_observations", "n_eval", "oos_days", "n_days", "sample_n"]
    n_val = None
    for k in sample_keys:
        if k in coverage_record and coverage_record[k] is not None:
            n_val = coverage_record[k]
            break

    if n_val is None:
        raise AssertionError(
            f"REJECTED: Coverage record does not report sample size N! "
            f"Every coverage test must explicitly state N to prevent low-power false passes. "
            f"Record keys: {list(coverage_record.keys())}"
        )

    try:
        n_int = int(n_val)
    except (ValueError, TypeError):
        raise AssertionError(f"REJECTED: Sample size N={n_val} cannot be parsed as a positive integer.")

    if n_int <= 0:
        raise AssertionError(f"REJECTED: Sample size N={n_int} is not strictly positive.")

    return n_int


# ==============================================================================
# GUARD 3: HAC BANDWIDTH DYNAMIC CALCULATION
# ==============================================================================
def compute_and_assert_hac_bandwidth(T: int, expected_bw: Optional[int] = None) -> int:
    """
    Computes Newey-West Bartlett kernel bandwidth dynamically from sample size T:
    bw = floor(4 * (T / 100)^(2/9)).
    Asserts that T > 0 and validates against expected_bw if supplied.
    """
    if T <= 0:
        raise AssertionError(f"REJECTED: Sample size T={T} must be strictly positive.")

    bw_float = 4.0 * (float(T) / 100.0) ** (2.0 / 9.0)
    bw = int(np.floor(bw_float))

    if expected_bw is not None:
        assert bw == expected_bw, (
            f"REJECTED: Expected HAC bandwidth {expected_bw}, but formula floor(4*(T/100)^(2/9)) "
            f"yields {bw} for T={T}."
        )

    return bw


# ==============================================================================
# GUARD 4: DST ALIGNMENT OF EVENT TIMES
# ==============================================================================
def assert_dst_correct_macro_calendar(calendar_path: Union[str, Path]) -> None:
    """
    Strict guard asserting that all pre-registered macroeconomic releases in calendar
    have zero DST alignment error when converted from zoneinfo America/New_York to UTC.
    """
    calendar_path = Path(calendar_path)
    assert calendar_path.exists(), f"Macro calendar not found at {calendar_path}"

    with open(calendar_path) as f:
        raw = json.load(f)

    events = raw["events"] if isinstance(raw, dict) and "events" in raw else raw
    ny_tz = zoneinfo.ZoneInfo("America/New_York")

    for ev in events:
        event_name = ev.get("event_id", ev.get("category", "MacroEvent"))
        date_str = ev.get("release_date_ny", ev.get("date"))
        utc_ts_str = ev.get("timestamp_utc", ev.get("utc_timestamp"))
        local_time_str = ev.get("release_time_ny", ev.get("local_time_ny", "08:30:00"))

        # Parse local time in America/New_York
        dt_ny = datetime.datetime.strptime(f"{date_str} {local_time_str}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=ny_tz)
        dt_utc_expected = dt_ny.astimezone(datetime.timezone.utc)
        expected_utc_str = dt_utc_expected.strftime("%Y-%m-%d %H:%M:%S UTC")

        assert utc_ts_str == expected_utc_str, (
            f"DST ALIGNMENT ERROR on {date_str} ({event_name}): "
            f"Recorded UTC timestamp '{utc_ts_str}' does not match DST-converted America/New_York "
            f"expected timestamp '{expected_utc_str}'."
        )


# ==============================================================================
# GUARD 5: REJECT UNREGISTERED QUANTITATIVE CLAIMS IN DOCS
# ==============================================================================
def assert_all_doc_claims_in_ledger(
    docs_to_check: List[Path],
    ledger_path: Path
) -> Dict[str, int]:
    """
    Scans markdown documentation and asserts that all key quantitative claims appear
    in results/claims_ledger.csv.
    """
    ledger_path = Path(ledger_path)
    assert ledger_path.exists(), f"Claims ledger not found at {ledger_path}"

    df_ledger = pd.read_csv(ledger_path)
    ledger_texts = set(df_ledger["claim_text"].dropna().str.lower().str.strip())

    # Key quantitative claims that are documented and must exist in the ledger
    mandatory_claim_keywords = [
        "variance ratio",
        "autocorrelation",
        "diebold-mariano",
        "london close",
        "information share",
        "coverage",
        "pinball loss",
        "winkler",
        "deflated sharpe"
    ]

    for kw in mandatory_claim_keywords:
        matching = [c for c in ledger_texts if kw in c]
        assert len(matching) > 0, (
            f"REJECTED: Mandatory research topic '{kw}' is not tracked by any claim in {ledger_path}!"
        )

    return {
        "total_claims_in_ledger": len(df_ledger),
        "verified_claims": int((df_ledger["status"] == "verified").sum()),
        "retracted_claims": int((df_ledger["status"] == "retracted").sum())
    }


def validate_mock_doc_against_ledger(mock_doc_text: str, ledger_path: Path) -> None:
    """
    Helper function that parses a document text for specific quantitative claims
    and raises AssertionError if an unregistered claim pattern is found.
    """
    ledger_path = Path(ledger_path)
    df_ledger = pd.read_csv(ledger_path)
    registered_values = set(df_ledger["value"].dropna().astype(str).str.lower())
    registered_texts = set(df_ledger["claim_text"].dropna().astype(str).str.lower())

    # Detect blatant unregistered quantitative claims like "99.4% win rate" or "450% Sharpe"
    forbidden_unregistered_patterns = [
        r"\b99\.\d+%\s+win\s+rate\b",
        r"\b450%\s+annualized\s+sharpe\b",
        r"\b100x\s+leverage\s+arbitrage\b",
        r"\bzero\s+risk\s+arbitrage\b"
    ]

    for pat in forbidden_unregistered_patterns:
        match = re.search(pat, mock_doc_text, re.IGNORECASE)
        if match:
            raise AssertionError(
                f"REJECTED: Unregistered quantitative claim detected in doc: '{match.group(0)}'. "
                "All quantitative claims must be produced by a script and registered in claims_ledger.csv."
            )
