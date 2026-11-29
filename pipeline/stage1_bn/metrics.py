"""Scoring (prereg §1.5): ECE (cxsim 10-bin), AUROC, Brier, calibration slope / intercept, null-floor ECE."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from cxsim import stats

CLIP = 1e-6


def _newton_logistic(X, y, offset=None, maxit=50):
    b = np.zeros(X.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(maxit):
        p = expit(X @ b + off)
        W = np.clip(p * (1 - p), 1e-10, None)
        H = (X * W[:, None]).T @ X + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """slope b from logit P(y)=a+b*logit(p); intercept a' from logit P(y)=a'+offset(logit(p))."""
    y = np.asarray(y, float)
    lp = logit(np.clip(p, CLIP, 1 - CLIP))
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    try:
        slope = _newton_logistic(np.column_stack([np.ones_like(lp), lp]), y)[1]
        icpt = _newton_logistic(np.ones((len(y), 1)), y, offset=lp)[0]
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    return float(slope), float(icpt)


def null_floor_ece(p, draws: int = 200, seed: int = 20261129) -> float:
    """Mean ECE of p against y* ~ Bernoulli(p): the finite-sample ECE of a perfectly calibrated predictor."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float)
    return float(np.mean([stats.ece((rng.random(len(p)) < p).astype(float), p) for _ in range(draws)]))


def score(y, p, p_ref=None) -> dict:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    if len(y) == 0:
        return {"n_eval": 0}
    slope, icpt = calibration_slope_intercept(y, p)
    out = {
        "n_eval": int(len(y)),
        "prevalence": float(y.mean()),
        "mean_p": float(p.mean()),
        "bias": float(p.mean() - y.mean()),
        "ece": stats.ece(y, p),
        "auroc": stats.auroc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "cal_slope": slope,
        "cal_intercept": icpt,
        "ece_null": null_floor_ece(p),
    }
    out["excess_ece_null"] = out["ece"] - out["ece_null"]
    if p_ref is not None:
        out["ece_bayes"] = stats.ece(y, np.asarray(p_ref, float))
        out["excess_ece_bayes"] = out["ece"] - out["ece_bayes"]
    return out
