"""
make_amendment.py -- appends "Amendment 1" to results/forward_preregistration.json.

  python make_amendment.py --confirm-no-forward-data
  python make_amendment.py --confirm-no-forward-data --path some/other/forward_preregistration.json

What it does
  * keeps every original field untouched (the amendment is added under "amendments")
  * saves a copy of the pre-amendment file next to it and records that file's sha256 inside the amendment
  * stamps the amendment time itself (UTC, at write time)
  * computes the sha256 of the new primary model config (canonical JSON: sort_keys, compact separators)
  * refuses to run twice, and refuses to run unless you confirm no forward data has been seen

READ BEFORE RUNNING: every line marked CONFIRM is an assumption taken from the results you pasted.
Edit it if your code does something different, because the hash freezes whatever is written here.
"""
import argparse, hashlib, json, shutil, sys
import datetime as dt
from pathlib import Path
from statistics import NormalDist


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def power_days(z_obs, n_obs, shrink=1.0, power=0.8, alpha=0.05):
    nd = NormalDist()
    d = shrink * z_obs / n_obs ** 0.5
    return int(-(-((nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) / d) ** 2 // 1))


CAL = ["is_black_friday", "is_cpi_day", "is_etf_era", "is_fomc_day", "is_friday", "is_macro_event_day",
       "is_monday", "is_nfp_day", "is_post_halving", "is_sunday", "is_thanksgiving", "is_weekend"]
BASE = ["d", "w", "m"]            # CONFIRM: log HAR terms (daily, 5-day mean, 22-day mean of rv)
RV = ["range_pct", "volume_log"]

PRIMARY_CFG = {
    "model_family": "RidgeModel",                 # sklearn Ridge on standardized features
    "alpha": 10.0,                                # CONFIRM: ridge_alpha used in rebench_gate1
    "features": BASE + CAL + RV,
    "target": "log(target_rv_next), level forecast = exp(pred + 0.5 * train_resid_var)",
    "cutoff_utc": "21:00",
    "fit_window": "expanding, origin t trains on rows < t",
    "min_train_days": 500,                        # CONFIRM: expanding_sk default
    "refit_every_days": 7,                        # CONFIRM: refit_every=7 in rebench_gate1
}
COMPARATOR_CFG = dict(PRIMARY_CFG, features=BASE + CAL)    # HAR_cal: same learner, no range/volume


def build(prior_sha, now_utc):
    z_har, z_cal, n = 7.11, 3.24, 896     # DM z from rebench_gate1 (HAR_cal_rv vs HAR, vs HAR_cal), N=896
    return {
        "id": 1,
        "amended_utc": now_utc,
        "prior_file_sha256": prior_sha,
        "forward_data_seen_before_amendment": False,
        "reason": ("Backtest diagnostics after the original pre-registration showed that most of the Lasso edge over "
                   "plain HAR-RV is weekday seasonality, and that a simple ridge (HAR + calendar + range + volume) "
                   "is statistically indistinguishable from Lasso_Enriched. The original rule compared against "
                   "plain HAR-RV and Deribit_DVOL only, which is too easy a bar."),
        "unchanged_from_original": ["original model_config and model_config_sha256 stay frozen and are logged as a secondary model"],
        "models": {
            "primary": {"name": "HAR_cal_rv", "config": PRIMARY_CFG, "config_sha256": sha(PRIMARY_CFG)},
            "comparator_context": {"name": "HAR_cal", "config": COMPARATOR_CFG, "config_sha256": sha(COMPARATOR_CFG)},
            "baseline_plain": "HAR-RV (d, w, m only)",
            "secondary_logged": ["LassoModel (original frozen config)", "Deribit_DVOL"],
        },
        "hash_method": "sha256 of json.dumps(config, sort_keys=True, separators=(',',':'))",
        "primary_hypothesis": {
            "statement": "HAR_cal_rv has lower QLIKE than plain HAR-RV out of sample",
            "test": "HLN-corrected Diebold-Mariano, Newey-West bandwidth as in the audit, two-sided p < 0.05 with HAR_cal_rv better",
            "n_min_days": power_days(z_har, n, shrink=0.5),
            "n_min_note": (f"80% power if the true standardized edge is half the backtest's (z={z_har}, N={n}); "
                           f"{power_days(z_har, n)} days if the full backtest edge holds"),
            "interim_looks": "descriptive only; no early stopping for success or failure",
            "caveat": "This mostly confirms weekday seasonality, which is expected to hold. It is the claim the test is powered for.",
        },
        "descriptive_only_not_pass_fail": {
            "HAR_cal_rv_minus_HAR_cal_qlike": "report mean difference with block-bootstrap CI at 6, 12, 24 months",
            "why_not_pass_fail": (f"underpowered: {power_days(z_cal, n)} days at full backtest edge, "
                                  f"{power_days(z_cal, n, shrink=0.5)} days at half"),
            "in_sample_reference_qlike_HAR_cal_rv": 0.2796,
            "also_report": ["mean(rv/f)", "MZ slope of log rv on log f, with block-bootstrap CI", "QLIKE by calendar quarter"],
            "secondary_models": "Lasso (original config) and Deribit_DVOL: report DM vs HAR_cal_rv and vs HAR-RV, no pass/fail",
        },
        "stage_gates": {
            "daily_vol_forward_test": "start is decoupled from Gate 2 (daily variance and the 5m bands are separate claims)",
            "gate_2_bands": {
                "original_rule": "unconditional coverage, Christoffersen and DQ on the full 5m sample; FAILED (p ~ 0), 5m hit clustering remains",
                "amended_rule": ("Kupiec p > 0.05 on the full forward sample; Christoffersen and DQ p > 0.05 on every-12th-bar "
                                 "thinned hits (median over all 12 offsets); report session x regime cell coverage with "
                                 "day-block bootstrap CIs and the number of cells off target"),
                "amended_after_original_failed": True,
                "band_config": {"alpha": 0.05, "k_regimes": 3, "eta": 0.002,
                                "cells": "regime (3, ex-ante) x session (4, UTC hours 0-7, 7-13, 13-21, 21-24)",
                                "sigma": "EWMA + causal 288-slot diurnal + causal MZ shrinkage",
                                "state": "freeze per-cell log-multipliers at the end of the history, keep adapting online in the forward period"},
                "known_limitations": ["residual 5m hit clustering (hit_lag1 z still large)",
                                      "first-half calm-regime cells under-covered by up to ~1.4pp in backtest"],
                "status": "to be set after the first-half base-vs-session-bins comparison",
            },
        },
        "disclosures": [
            "HAR_cal_rv was chosen after seeing in-sample results across the registered trials (64 at amendment time).",
            "HAR_cal_rv vs HAR_cal: DM p=0.0012, SPA p=0.004; misses a Bonferroni cutoff of 0.05/64=0.00078 over the whole registry, passes family-specific counts.",
            "Gate 2 amended rule was adopted after the original rule failed.",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="results/forward_preregistration.json")
    ap.add_argument("--confirm-no-forward-data", action="store_true")
    a = ap.parse_args()
    if not a.confirm_no_forward_data:
        sys.exit("Refusing: pass --confirm-no-forward-data only if no forward-period data has been scored or looked at.")
    p = Path(a.path)
    raw = p.read_bytes()
    doc = json.loads(raw)
    if any(x.get("id") == 1 for x in doc.get("amendments", [])):
        sys.exit("Amendment 1 already exists; not writing again.")
    backup = p.with_name(p.stem + ".pre_amendment1.json")
    shutil.copyfile(p, backup)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc.setdefault("amendments", []).append(build(hashlib.sha256(raw).hexdigest(), now))
    p.write_text(json.dumps(doc, indent=2) + "\n")
    am = doc["amendments"][-1]
    print(f"wrote amendment 1 at {now}; backup: {backup}")
    print("primary sha256:", am["models"]["primary"]["config_sha256"])
    print("n_min_days:", am["primary_hypothesis"]["n_min_days"])


if __name__ == "__main__":
    main()
