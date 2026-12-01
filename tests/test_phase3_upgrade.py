"""
tests/test_phase3_upgrade.py

Unit tests for Phase 3 Upgrade:
1. Vol-targeting simulation (turnover, certainty-equivalent return, funding deduction)
2. Power calculation & pre-registered SHA-256 config hash
3. Publish-lag availability rules
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from btc_pipeline.vol_targeting_sim import evaluate_vol_targeting_strategy
from btc_pipeline.forward_preregistration import (
    compute_minimum_sample_size_power,
    generate_preregistered_forward_spec,
)
from btc_pipeline.walk_forward_discipline import check_publish_lag_availability


def test_vol_targeting_sim_metrics():
    rng = np.random.default_rng(1)
    n = 100
    rets = rng.normal(0.001, 0.02, size=n)
    sigs = np.full(n, 0.40)
    funds = np.full(n, 0.0001)

    res = evaluate_vol_targeting_strategy(rets, sigs, funds)
    assert res["n_days"] == n
    assert "certainty_equivalent_ann" in res
    assert "annualized_turnover" in res
    assert res["avg_leverage"] == 1.0


def test_forward_preregistration_hash_and_power(tmp_path):
    n_min = compute_minimum_sample_size_power(expected_mean_loss_diff=0.10, loss_diff_std=0.35)
    assert 50 <= n_min <= 150

    out_p = tmp_path / "prereg.json"
    spec = generate_preregistered_forward_spec(
        model_config={"alpha": 0.005},
        n_min_days=n_min,
        gate1_passed=True,
        gate2_passed=False,
        out_path=out_p,
    )
    assert len(spec["model_config_sha256"]) == 64
    assert spec["stage_gate_3_promoted_to_live_forward"] is False
    assert out_p.exists()


def test_publish_lag_audit():
    df = pd.DataFrame({
        "dvol_close": [50.0],
        "funding_rate_8h": [0.0001],
        "QQQ_ret": [0.01],
        "fng_val": [55.0],
    })
    res = check_publish_lag_availability(df)
    assert res["all_rules_verified"] is True
