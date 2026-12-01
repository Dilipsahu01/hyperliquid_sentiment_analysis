"""
btc_pipeline/forward_preregistration.py

Pre-Registered Forward Test Specification & Power Calculation (Point 10):
- Freezes model config & SHA-256 hash prior to forward test
- Computes minimum sample size N_min for 80% statistical power at alpha = 0.05
- Enforces Stage Gate 3 (only promotes to forward test if Gates 1 & 2 both pass)
"""

import hashlib
import json
from pathlib import Path
from typing import Dict
import numpy as np
from scipy import stats


def compute_minimum_sample_size_power(
    expected_mean_loss_diff: float,
    loss_diff_std: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """
    Two-sided one-sample t-test power calculation for minimum forward days N_min.
    """
    if expected_mean_loss_diff <= 0 or loss_diff_std <= 0:
        return 365
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    n_req = ((z_alpha + z_beta) * loss_diff_std / expected_mean_loss_diff) ** 2
    return int(np.ceil(n_req))


def generate_preregistered_forward_spec(
    model_config: Dict,
    n_min_days: int,
    gate1_passed: bool,
    gate2_passed: bool,
    out_path: Path = Path("results/forward_preregistration.json"),
) -> Dict:
    """
    Freeze model hash, minimum sample size, and exact pass/fail rule.
    """
    cfg_str = json.dumps(model_config, sort_keys=True)
    cfg_hash = hashlib.sha256(cfg_str.encode("utf-8")).hexdigest()
    gate3_ready = bool(gate1_passed and gate2_passed)

    spec = {
        "preregistered_utc": "2026-12-01T00:00:00Z",
        "model_config": model_config,
        "model_config_sha256": cfg_hash,
        "minimum_sample_size_days": n_min_days,
        "pass_fail_rule": (
            "Model passes forward test iff HLN-corrected DM vs HAR-RV p < 0.05 "
            "AND HLN-corrected DM vs Deribit_DVOL p < 0.05 on QLIKE over N >= N_min."
        ),
        "stage_gate_1_daily_passed": gate1_passed,
        "stage_gate_2_bands_passed": gate2_passed,
        "stage_gate_3_promoted_to_live_forward": gate3_ready,
        "promotion_status": (
            "PROMOTED_TO_FORWARD_TEST"
            if gate3_ready
            else "HELD_AT_GATE_2_CONDITIONAL_BAND_INDEPENDENCE_REQUIRED"
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(spec, f, indent=2)
    return spec
