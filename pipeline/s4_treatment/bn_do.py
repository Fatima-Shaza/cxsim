"""BN do-query by truncated factorisation (prereg §4.3), on the unchanged S1b engine.

For each row i and arm a: P(Response = 1 | do(Treatment = a), v_nd,i), where v_nd,i is every observed node of row i
except Treatment and Response. The Treatment CPD is removed from the joint; masked cells and the latent U (G3) are
summed out exactly by the engine's enumeration. Because the modifier (HRD_Score / PD_L1_CPS) is a non-descendant of
Treatment, P(M | v_nd) is the same under every do(a), so stratum contrasts are posterior-weighted:

    CATE+ = sum_i [P(Y=1, M+ | do a, v_i) - P(Y=1, M+ | do 0, v_i)] / sum_i P(M+ | v_i).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from pipeline.s1b_v2.data import HRD_HIGH_BIN
from pipeline.s1b_v2.runner import _cols, fit_bn

MOD = {"PARPi": ("HRD_Score", [HRD_HIGH_BIN]), "ICI": ("PD_L1_CPS", [1, 2])}


def do_query(bn, Xb: np.ndarray, a: int, mod_node: str | None = None, mod_states=()) -> dict:
    """Xb: rows over bn.nodes (-1 = hidden). Returns p_y (P(Y=1|do a, v)), p_ym (P(Y=1, M+|do a, v)), p_m (P(M+|v))."""
    X = Xb.copy()
    t, y = bn.idx["Treatment"], bn.idx["Response"]
    X[:, t] = a
    X[:, y] = -1
    n = len(X)
    p_y, p_ym, p_m = np.zeros(n), np.zeros(n), np.zeros(n)
    mj = bn.idx[mod_node] if mod_node else None
    mset = np.asarray(mod_states)
    for rows, hid in bn._groups(X):
        L = bn._log_joint(X[rows], hid, skip={"Treatment"})
        post = np.exp(L - logsumexp(L, axis=1, keepdims=True))          # (n_g, K)
        cards = [bn.card[bn.nodes[h]] for h in hid]
        cfg = np.unravel_index(np.arange(int(np.prod(cards))), cards)
        yv = cfg[hid.index(y)]
        p_y[rows] = post[:, yv == 1].sum(axis=1)
        if mj is None:
            continue
        if mj in hid:
            mplus = np.isin(cfg[hid.index(mj)], mset)
            p_ym[rows] = post[:, (yv == 1) & mplus].sum(axis=1)
            p_m[rows] = post[:, mplus].sum(axis=1)
        else:
            obs_plus = np.isin(X[rows, mj], mset).astype(float)
            p_ym[rows] = p_y[rows] * obs_plus
            p_m[rows] = obs_plus
    return {"p_y": p_y, "p_ym": p_ym, "p_m": p_m}


def propensity(bn, Xb: np.ndarray) -> np.ndarray:
    """The BN's own P(Treatment | observed v_nd) (Response hidden), used for the trimmed estimand."""
    X = Xb.copy()
    X[:, bn.idx["Response"]] = -1
    return bn.posterior_marginal(X, "Treatment")


def contrasts(bn, nodes, Xd_all: np.ndarray, E: np.ndarray, T: np.ndarray, arm: str, a: int,
              with_prop: bool = True) -> dict:
    """Estimands on E_a from one fitted BN. Xd_all: OBSERVED-column discretised matrix of all rows."""
    Xb = _cols(Xd_all[E], nodes)
    node, states = MOD[arm]
    q1, q0 = do_query(bn, Xb, a, node, states), do_query(bn, Xb, 0, node, states)
    d = q1["p_y"] - q0["p_y"]
    dm = q1["p_ym"] - q0["p_ym"]
    pm = q0["p_m"]
    out = {"ATE": float(d.mean()), "ATT": float(d[T[E] == a].mean()),
           "CATE+": float(dm.sum() / pm.sum()), "CATE-": float((d - dm).sum() / (1 - pm).sum())}
    out["CATEdiff"] = out["CATE+"] - out["CATE-"]
    if with_prop:
        e = propensity(bn, Xb)[:, a]
        trim = (e >= 0.1) & (e <= 0.9)
        out["ATE_trim"] = float(d[trim].mean()) if trim.any() else np.nan
        out["_trim"] = trim
        out["_e"] = e
    return out


def fit(kind: str, run_path, Xd: np.ndarray):
    """kind in {G1, G3}; Xd is the OBSERVED-column matrix (-1 = hidden), all rows of the run."""
    bn, nodes = fit_bn(kind, run_path, Xd)
    return bn, nodes
