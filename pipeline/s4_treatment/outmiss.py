"""Outcome-missingness injector (prereg §5.5). cxsim never masks Response; S4 masks it inside the pipeline.

logit P(Response missing) = alpha + 0.6*OTT_over_56d - 0.3*z(Hemoglobin) + 0.4*1[FIGO >= IIIC1] + 0.3*1[Age >= 65]
                            (+ 0.8*(1 - Response) for MNAR-outcome).

alpha is solved per run so that the realised share of missing outcomes is 10%: one uniform per row is drawn with
seed 10,000 + run seed, and alpha is the root of mean(u < p(alpha)) - 0.10 (a monotone step function).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

FIGO_IIIC1 = 6
TARGET = 0.10


def lin_pred(obs: pd.DataFrame, mode: str) -> np.ndarray:
    hb = obs["Hemoglobin"].to_numpy(float)
    lp = (0.6 * obs["OTT_over_56d"].to_numpy(float) - 0.3 * (hb - hb.mean()) / hb.std()
          + 0.4 * (obs["FIGO_Stage"].to_numpy(float) >= FIGO_IIIC1) + 0.3 * (obs["Age"].to_numpy(float) >= 65))
    if mode == "MNAR":
        lp = lp + 0.8 * (1 - obs["Response"].to_numpy(float))
    elif mode != "MAR":
        raise ValueError(mode)
    return lp


def mask_outcome(obs: pd.DataFrame, mode: str, seed: int, target: float = TARGET) -> np.ndarray:
    """Boolean mask: True = Response missing."""
    lp = lin_pred(obs, mode)
    u = np.random.default_rng(10_000 + seed).random(len(obs))
    lo, hi = -20.0, 20.0
    k = int(round(target * len(obs)))
    for _ in range(200):                       # bisection on the count of masked rows
        mid = 0.5 * (lo + hi)
        c = int((u < expit(mid + lp)).sum())
        if c < k:
            lo = mid
        elif c > k:
            hi = mid
        else:
            break
    return u < expit(mid + lp)
