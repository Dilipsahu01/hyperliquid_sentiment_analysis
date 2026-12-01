"""
btc_pipeline/return_direction_track.py

Separate Return & Direction Forecast Track (Point 1).
Benchmarked strictly against a Zero-Drift Random Walk (E[r_{t+1}] = 0).
Reports negative results transparently when returns are unforecastable.
"""

from typing import Dict
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

from btc_pipeline.models import get_feature_columns, diebold_mariano_test


def run_return_direction_track(df: pd.DataFrame, min_train: int = 500, step: int = 7) -> Dict:
    """
    Walk-forward evaluation of next-day BTC return and direction prediction
    strictly against a Zero-Drift Random Walk baseline.
    """
    wf = df[df["cutoff_date"] < "2026-11-01"].copy().reset_index(drop=True)
    wf["target_ret_next_pct"] = wf["daily_ret"].shift(-1)
    wf = wf.dropna(subset=["target_ret_next_pct", "target_dir_next"]).reset_index(drop=True)

    feat_cols = get_feature_columns(wf)
    assert not any(c.startswith("target_") for c in feat_cols), "Target column leaked into features!"
    N = len(wf)

    pred_ret_ridge, pred_dir_prob, y_ret_true, y_dir_true = [], [], [], []
    for split_idx in range(min_train, N - step + 1, step):
        tr = wf.iloc[:split_idx]
        te = wf.iloc[split_idx : split_idx + step]

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[feat_cols].values)
        X_te = scaler.transform(te[feat_cols].values)

        reg = Ridge(alpha=100.0).fit(X_tr, tr["target_ret_next_pct"].values)
        clf = LogisticRegression(C=0.05, max_iter=500).fit(X_tr, tr["target_dir_next"].values.astype(int))

        pred_ret_ridge.extend(reg.predict(X_te))
        pred_dir_prob.extend(clf.predict_proba(X_te)[:, 1])
        y_ret_true.extend(te["target_ret_next_pct"].values)
        y_dir_true.extend(te["target_dir_next"].values.astype(int))

    y_r = np.asarray(y_ret_true, dtype=float)
    p_r = np.asarray(pred_ret_ridge, dtype=float)
    y_d = np.asarray(y_dir_true, dtype=int)
    p_d_prob = np.asarray(pred_dir_prob, dtype=float)
    p_d = (p_d_prob >= 0.5).astype(int)

    # Zero-drift random walk baseline: return prediction = 0.0
    mse_rw = y_r ** 2
    mse_ridge = (y_r - p_r) ** 2
    r2_oos = float(1.0 - np.sum(mse_ridge) / max(np.sum(mse_rw), 1e-12))
    dm_res = diebold_mariano_test(mse_rw, mse_ridge, h=1, return_details=True)

    acc = float(accuracy_score(y_d, p_d))
    auc = float(roc_auc_score(y_d, p_d_prob))

    beats_zero_drift = bool(dm_res["dm_stat"] > 0 and dm_res["p_two_sided"] < 0.05)
    return {
        "track": "Separate_Return_And_Direction_Track",
        "baseline": "Zero_Drift_Random_Walk",
        "n_oos_days": int(len(y_r)),
        "return_r2_oos": round(r2_oos, 6),
        "return_dm_vs_zero_drift": round(float(dm_res["dm_stat"]), 4),
        "return_dm_p_value": round(float(dm_res["p_two_sided"]), 6),
        "direction_accuracy": round(acc, 4),
        "direction_roc_auc": round(auc, 4),
        "beats_zero_drift_5pct": beats_zero_drift,
        "verdict": "POSITIVE_SIGNAL" if beats_zero_drift else "NEGATIVE_RESULT_UNFORECASTABLE_RETURNS",
    }
