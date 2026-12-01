"""Cross-fitted AIPW, g-computation, naive contrast and proximal 2SLS (prereg §4.4-4.5).

All functions work on the rows of one era-eligible population E_a and return per-row building blocks so that the
caller can form ATE, ATT, stratum (CATE) and trimmed contrasts from the same nuisance fits.
"""
from __future__ import annotations

import numpy as np

from .cohort import outcome_design
from .models import logit_fit, logit_predict, mlogit_fit, mlogit_predict

CLIP = 0.01


def folds_for(n: int, seed: int, k: int = 5) -> np.ndarray:
    rng = np.random.default_rng([seed, 5501])
    return rng.permutation(np.arange(n) % k)


def propensity(Xp: np.ndarray, T: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Cross-fitted 3-level propensity (multinomial logistic, L2 C = 1). Returns unclipped (n, 3)."""
    E = np.zeros((len(T), 3))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        E[te] = mlogit_predict(mlogit_fit(Xp[tr], T[tr]), Xp[te], 3)
    return E


def outcome(Xo: np.ndarray, mods: np.ndarray, T: np.ndarray, Y: np.ndarray, folds: np.ndarray | None,
            a: int, w: np.ndarray | None = None, fit_rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """mu_a(X), mu_0(X) from a logistic outcome model on [X, T, T x modifiers]. Cross-fitted when folds is given.
    ``fit_rows`` restricts fitting (e.g. observed outcomes); ``w`` are fitting weights (IPCW)."""
    n = len(T)
    D = outcome_design(Xo, mods, T)
    Da, D0 = outcome_design(Xo, mods, np.full(n, a)), outcome_design(Xo, mods, np.zeros(n, int))
    fr = np.ones(n, bool) if fit_rows is None else fit_rows
    w = np.ones(n) if w is None else w
    Yf = np.nan_to_num(Y)
    mua, mu0 = np.zeros(n), np.zeros(n)
    if folds is None:
        b = logit_fit(D[fr], Yf[fr], w[fr])
        return logit_predict(b, Da), logit_predict(b, D0)
    for k in np.unique(folds):
        tr, te = (folds != k) & fr, folds == k
        b = logit_fit(D[tr], Yf[tr], w[tr])
        mua[te], mu0[te] = logit_predict(b, Da[te]), logit_predict(b, D0[te])
    return mua, mu0


def aipw_blocks(T, Y, a, e, mua, mu0, r=None, pi=None) -> dict:
    """Per-row AIPW pieces. ``r``/``pi``: outcome-observed indicator and its probability (IPCW, §5.5)."""
    ea, e0 = np.clip(e[:, a], CLIP, 1.0), np.clip(e[:, 0], CLIP, 1.0)
    Yf = np.nan_to_num(Y)
    ra = np.ones(len(T)) if r is None else r / pi
    Ia, I0 = (T == a).astype(float), (T == 0).astype(float)
    phi = mua - mu0 + Ia * ra * (Yf - mua) / ea - I0 * ra * (Yf - mu0) / e0
    # doubly robust ATT numerator: treated contribute Y - mu_0 (written as mu_a - mu_0 + residual so that the IPCW
    # version stays valid), untreated contribute the odds-weighted residual
    att_num = Ia * (mua - mu0) + Ia * ra * (Yf - mua) - I0 * ra * (ea / e0) * (Yf - mu0)
    return {"phi": phi, "att_num": att_num, "Ia": Ia, "ea_raw": e[:, a], "e0_raw": e[:, 0],
            "n_clip": int(((e[:, a] < CLIP) | (e[:, 0] < CLIP)).sum())}


def mean_se(x: np.ndarray, sel: np.ndarray | None = None) -> tuple[float, float]:
    x = x if sel is None else x[sel]
    if len(x) < 2:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def att_se(b: dict) -> tuple[float, float]:
    pa = b["Ia"].mean()
    psi = b["att_num"].mean() / pa
    inf = (b["att_num"] - b["Ia"] * psi) / pa
    return float(psi), float(inf.std(ddof=1) / np.sqrt(len(inf)))


def estimands_from_blocks(b: dict, strata: np.ndarray | None, trim: np.ndarray) -> dict:
    """{estimand: (est, var)} for ATE, ATT, CATE+, CATE-, CATEdiff, ATE_trim."""
    out = {}
    est, se = mean_se(b["phi"]); out["ATE"] = (est, se ** 2)
    est, se = att_se(b); out["ATT"] = (est, se ** 2)
    est, se = mean_se(b["phi"], trim); out["ATE_trim"] = (est, se ** 2)
    if strata is not None:
        p, sp = mean_se(b["phi"], strata == 1)
        m, sm = mean_se(b["phi"], strata == 0)
        out["CATE+"], out["CATE-"], out["CATEdiff"] = (p, sp ** 2), (m, sm ** 2), (p - m, sp ** 2 + sm ** 2)
    return out


def naive(T, Y, a) -> tuple[float, float]:
    y1, y0 = Y[T == a], Y[T == 0]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return float(est), float(se)


# --------------------------------------------------------------------------- g-computation
def gcomp_point(Xo, mods, T, Y, a, strata=None, trim=None, rows=None) -> dict:
    idx = np.arange(len(T)) if rows is None else rows
    mua, mu0 = outcome(Xo[idx], mods[idx], T[idx], Y[idx], None, a)
    d = mua - mu0
    out = {"ATE": d.mean(), "ATT": d[T[idx] == a].mean()}
    if trim is not None:
        out["ATE_trim"] = d[trim[idx]].mean() if trim[idx].any() else np.nan
    if strata is not None:
        s = strata[idx]
        out["CATE+"], out["CATE-"] = d[s == 1].mean(), d[s == 0].mean()
        out["CATEdiff"] = out["CATE+"] - out["CATE-"]
    return out


def gcomp(Xo, mods, T, Y, a, rng, n_boot=100, strata=None, trim=None) -> dict:
    """Point estimate + bootstrap variance (resampling E_a rows) for one completed dataset."""
    pt = gcomp_point(Xo, mods, T, Y, a, strata, trim)
    boots = {k: [] for k in pt}
    n = len(T)
    for _ in range(n_boot):
        rows = rng.integers(0, n, n)
        bt = gcomp_point(Xo, mods, T, Y, a, strata, trim, rows)
        for k in pt:
            boots[k].append(bt[k])
    return {k: (float(pt[k]), float(np.nanvar(boots[k], ddof=1))) for k in pt}


# --------------------------------------------------------------------------- proximal 2SLS
def _ols(D, y):
    return np.linalg.lstsq(D, y, rcond=None)[0]


def pci_point(Z, W, A, X, Y, a, rows=None) -> float:
    idx = np.arange(len(Y)) if rows is None else rows
    one = np.ones((len(idx), 1))
    Ah = np.column_stack([A[idx] == 1, A[idx] == 2]).astype(float)
    D1 = np.hstack([one, Z[idx, None], Ah, X[idx]])
    What = D1 @ _ols(D1, W[idx])
    D2 = np.hstack([one, What[:, None], Ah, X[idx]])
    beta = _ols(D2, Y[idx])
    return float(beta[1 + a])            # columns: 1, W_hat, A=1, A=2, X...


def pci(Z, W, A, X, Y, a, rng, n_boot=200) -> tuple[float, float]:
    est = pci_point(Z, W, A, X, Y, a)
    n = len(Y)
    bs = [pci_point(Z, W, A, X, Y, a, rng.integers(0, n, n)) for _ in range(n_boot)]
    return est, float(np.var(bs, ddof=1))
