"""Baselines (prereg §1.4, Amendment 1 A1.3): B1/B2 (continuous), B1d/B2d (discretised), E2 routine logit."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .data import CARD, GENOMIC, LEVELS, OBSERVED

NUMERIC = ["Age", "Diagnosis_Year", "Hemoglobin", "HRD_Score"]
BINARY = ["HPV_Integration", "PIK3CA", "TP53", "BRCA1_2", "ATM", "RAD51C", "PALB2", "KMT2D_decoy"]
ONEHOT = {"HPV_Genotype": LEVELS["HPV_Genotype"], "Histology": LEVELS["Histology"],
          "FIGO_Stage": [1, 2, 3, 4], "Treatment": LEVELS["Treatment"]}
PREDICTORS = [v for v in OBSERVED if v not in ("Response", "Panel_Ordered")]


def _logit(C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=5000)


def _fit_predict(Xtr, ytr, Xte) -> np.ndarray:
    m = _logit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def _interact(blocks: dict[str, np.ndarray]) -> np.ndarray:
    T = blocks["Treatment"]
    others = np.hstack([b for k, b in blocks.items() if k != "Treatment"])
    n = len(T)
    return np.hstack(list(blocks.values()) + [(T[:, :, None] * others[:, None, :]).reshape(n, -1)])


class ContinuousFeatures:
    """B1/B2 features: standardised numerics, 0/1 binaries, one-hot categoricals (ref dropped), Treatment x all.

    Masked genomic cells are filled with the means of the fitting rows (observed values), before standardising.
    """

    def __init__(self, df_fit: pd.DataFrame):
        self.fill = {v: float(df_fit[v].astype(float).mean()) for v in GENOMIC}
        X = self._raw(df_fit)
        self.mu = {v: X[v].mean() for v in NUMERIC}
        self.sd = {v: X[v].std() or 1.0 for v in NUMERIC}

    def _raw(self, df):
        X = df[PREDICTORS].copy()
        for v in GENOMIC:
            X[v] = X[v].astype(float).fillna(self.fill[v])
        return X

    def transform(self, df) -> np.ndarray:
        X = self._raw(df)
        blocks = {}
        for v in NUMERIC:
            blocks[v] = ((X[v].astype(float) - self.mu[v]) / self.sd[v]).to_numpy()[:, None]
        for v in BINARY:
            blocks[v] = X[v].astype(float).to_numpy()[:, None]
        for v, lv in ONEHOT.items():
            col = X[v].to_numpy()
            if v == "FIGO_Stage":
                col = col.astype(int)
            blocks[v] = np.column_stack([(col == l).astype(float) for l in lv[1:]])
        return _interact(blocks)


class DiscreteFeatures:
    """B1d/B2d features: one-hot of the BN's discretised columns (ref dropped), Treatment x all.

    Masked genomic one-hot cells are filled with the fitting rows' means of those one-hot columns.
    """

    def __init__(self, Xd_fit: np.ndarray):
        self.cols = [OBSERVED.index(v) for v in PREDICTORS]
        oh = self._onehot(Xd_fit)
        self.fill = {v: np.nanmean(oh[v], axis=0) for v in GENOMIC}

    def _onehot(self, Xd):
        out = {}
        for v in PREDICTORS:
            x = Xd[:, OBSERVED.index(v)]
            b = (x[:, None] == np.arange(1, CARD[v])[None, :]).astype(float)
            b[x < 0] = np.nan
            out[v] = b
        return out

    def transform(self, Xd) -> np.ndarray:
        oh = self._onehot(Xd)
        for v in GENOMIC:
            miss = np.isnan(oh[v]).any(axis=1)
            oh[v][miss] = self.fill[v]
        return _interact(oh)


def predict_b1_b2(df_tr, df_te, y_tr, panel_tr, discrete: bool = False, Xd_tr=None, Xd_te=None):
    """Returns {"B1": p, "B2": p} (or B1d/B2d) for the test rows."""
    out = {}
    for name, rows in (("B1", np.ones(len(df_tr), bool)), ("B2", panel_tr == 1)):
        if discrete:
            fe = DiscreteFeatures(Xd_tr[rows])
            out[name + "d"] = _fit_predict(fe.transform(Xd_tr[rows]), y_tr[rows], fe.transform(Xd_te))
        else:
            fe = ContinuousFeatures(df_tr[rows])
            out[name] = _fit_predict(fe.transform(df_tr[rows]), y_tr[rows], fe.transform(df_te))
    return out


ROUTINE = ["Age", "Diagnosis_Year", "HPV_Genotype", "HPV_Integration", "Histology", "Hemoglobin", "FIGO_Stage",
           "Treatment", "Response"]


def routine_design(df, ref) -> np.ndarray:
    cols = []
    for v in ("Age", "Diagnosis_Year", "Hemoglobin"):
        x = df[v].astype(float).to_numpy()
        cols.append(((x - ref[v][0]) / ref[v][1])[:, None])
    for v in ("HPV_Integration", "Response"):
        cols.append(df[v].astype(float).to_numpy()[:, None])
    for v, lv in ONEHOT.items():
        col = df[v].to_numpy()
        if v == "FIGO_Stage":
            col = col.astype(int)
        cols.append(np.column_stack([(col == l).astype(float) for l in lv[1:]]))
    return np.hstack(cols)


def predict_routine_cc(df_tr, df_te, panel_tr, targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """E2 baseline: logistic on routine variables (main effects), fit on Panel_Ordered == 1 training rows."""
    cc = df_tr[panel_tr == 1]
    ref = {v: (cc[v].astype(float).mean(), cc[v].astype(float).std() or 1.0)
           for v in ("Age", "Diagnosis_Year", "Hemoglobin")}
    Xtr, Xte = routine_design(cc, ref), routine_design(df_te, ref)
    return {k: _fit_predict(Xtr, y[panel_tr == 1], Xte) for k, y in targets.items()}
