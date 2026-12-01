"""Multiple imputation by chained equations (prereg §5.2) with an optional delta (tipping-point) shift (§5.3).

* Targets: the 7 binary genomic columns (logistic), ``HRD_Score`` (predictive mean matching, k = 5),
  ``PD_L1_CPS`` (multinomial), and optionally ``Response`` (logistic; outcome-missingness arm §5.5).
* Predictors: every baseline covariate X, Treatment (one-hot), Response, both test indicators, the delivery nodes
  (auxiliary only), and the current values of the other targets. The Response model also gets Treatment x
  {HRD>=42, CPS>=1, HPV_Integration} so that it is congenial with the analysis model.
* Proper imputation: every conditional model is refitted on a bootstrap resample of the rows where its target is
  observed before drawing (approximate Bayesian bootstrap of the parameters).
* Only masked cells are ever written. Imputed in the full cohort; restricted to E_a by the caller.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cohort import BIN_GEN, DELIVERY, HRD_CUT, INDICATORS, Scaler, _onehot, routine_block
from .models import logit_fit, logit_predict, mlogit_fit, mlogit_predict, ridge_fit, ridge_predict


def _gen_block(F: pd.DataFrame, sc: Scaler, skip: str) -> np.ndarray:
    cols = []
    for v in BIN_GEN:
        if v != skip:
            cols.append(F[v].to_numpy(float)[:, None])
    if skip != "HRD_Score":
        h = F["HRD_Score"].to_numpy(float)
        cols += [((h - sc.mu["HRD_Score"]) / sc.sd["HRD_Score"])[:, None], (h >= HRD_CUT).astype(float)[:, None]]
    if skip != "PD_L1_CPS":
        cols.append(_onehot(F["PD_L1_CPS"].to_numpy(float), [0, 1, 2]))
    if skip != "Response":
        cols.append(F["Response"].to_numpy(float)[:, None])
    return np.hstack(cols)


def mice(F: pd.DataFrame, sc: Scaler, m: int = 20, cycles: int = 10, seed: int = 0, delta: float = 0.0,
         targets_extra: tuple[str, ...] = (), k_pmm: int = 5) -> list[pd.DataFrame]:
    """Return m completed copies of F. ``delta`` shifts the BRCA1_2 imputation logit among Panel_Ordered == 0."""
    targets = BIN_GEN + ["HRD_Score", "PD_L1_CPS"] + list(targets_extra)
    miss = {v: F[v].isna().to_numpy() for v in targets}
    targets = [v for v in targets if miss[v].any()]
    R, _ = routine_block(F, sc)
    T = F["T"].to_numpy(int)
    Th = np.column_stack([T == 1, T == 2]).astype(float)
    static = np.hstack([R, Th, F[INDICATORS].to_numpy(float), F[["Brachytherapy", "OTT_over_56d"]].to_numpy(float),
                        sc.z(F, "Cisplatin_Cycles")[:, None]])
    untested = F["Panel_Ordered"].to_numpy(int) == 0
    out = []
    for i in range(m):
        rng = np.random.default_rng([seed, i, 7177])
        G = F.copy()
        for v in targets:                                   # initial fill: random observed values
            obs_vals = F.loc[~miss[v], v].to_numpy()
            G.loc[miss[v], v] = rng.choice(obs_vals, size=miss[v].sum())
        for _ in range(cycles):
            for v in targets:
                P = np.hstack([static, _gen_block(G, sc, v)])
                if v == "Response":
                    mods = np.column_stack([(G["HRD_Score"].to_numpy(float) >= HRD_CUT),
                                            (G["PD_L1_CPS"].to_numpy(float) >= 1),
                                            G["HPV_Integration"].to_numpy(float)]).astype(float)
                    P = np.hstack([P, (Th[:, :, None] * mods[:, None, :]).reshape(len(P), -1)])
                o = np.flatnonzero(~miss[v])
                bs = rng.choice(o, size=len(o), replace=True)
                mis = miss[v]
                y = F[v].to_numpy(float)
                if v == "PD_L1_CPS":
                    mod = mlogit_fit(P[bs], y[bs].astype(int))
                    pr = mlogit_predict(mod, P[mis], 3)
                    u = rng.random(mis.sum())[:, None]
                    G.loc[mis, v] = (u > np.cumsum(pr, axis=1)).sum(axis=1).astype(float)
                elif v == "HRD_Score":
                    b_hat = ridge_fit(P[o], y[o])
                    b_star = ridge_fit(P[bs], y[bs])
                    yo, ym = ridge_predict(b_hat, P[o]), ridge_predict(b_star, P[mis])
                    order = np.argsort(yo)
                    ys = yo[order]
                    pos = np.searchsorted(ys, ym)
                    cand = np.clip(pos[:, None] + np.arange(-k_pmm, k_pmm)[None, :], 0, len(ys) - 1)
                    dist = np.abs(ys[cand] - ym[:, None])
                    dist[:, 1:][cand[:, 1:] == cand[:, :-1]] = np.inf      # duplicates from clipping
                    near = np.take_along_axis(cand, np.argsort(dist, axis=1)[:, :k_pmm], axis=1)
                    pick = near[np.arange(len(near)), rng.integers(0, k_pmm, len(near))]
                    G.loc[mis, v] = y[o][order[pick]]
                else:
                    b = logit_fit(P[bs], y[bs])
                    off = np.where(untested[mis], delta, 0.0) if (v == "BRCA1_2" and delta != 0.0) else 0.0
                    p = logit_predict(b, P[mis], off)
                    G.loc[mis, v] = (rng.random(mis.sum()) < p).astype(float)
        out.append(G)
    return out


def rubin(est: np.ndarray, var: np.ndarray) -> dict:
    """Rubin's rules: pooled estimate, total variance, fraction of missing information (large-sample form)."""
    est, var = np.asarray(est, float), np.asarray(var, float)
    m = len(est)
    qbar, ubar = est.mean(), var.mean()
    b = est.var(ddof=1) if m > 1 else 0.0
    t = ubar + (1 + 1 / m) * b
    fmi = (1 + 1 / m) * b / t if t > 0 else 0.0
    return {"est": float(qbar), "se": float(np.sqrt(t)), "fmi": float(fmi)}
