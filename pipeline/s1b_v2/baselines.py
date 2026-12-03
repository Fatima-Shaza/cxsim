"""S1b baselines on v2 (prereg/s1b_v2_targets.md §3): B1/B2/B2s (continuous), B1d/B2d (discretised), routine logit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.stage1_bn.baselines import _fit_predict, _interact

from .data import CARD, INDICATORS, LEVELS, OBSERVED, TESTED

NUMERIC = ["Age", "Diagnosis_Year", "Hemoglobin", "HRD_Score", "Tumor_Size_cm", "SCC_Ag", "CA125", "Cisplatin_Cycles"]
LOG = {"SCC_Ag", "CA125"}
ONEHOT = {"HPV_Genotype": LEVELS["HPV_Genotype"], "Histology": LEVELS["Histology"], "FIGO_Stage": list(range(1, 9)),
          "Node_Status": [0, 1, 2], "PD_L1_CPS": [0, 1, 2], "Treatment": LEVELS["Treatment"]}
PREDICTORS = [v for v in OBSERVED if v not in ["Response"] + INDICATORS]
BINARY = [v for v in PREDICTORS if v not in NUMERIC and v not in ONEHOT]
MASKED_NUMERIC = [v for v in TESTED if v in NUMERIC or v in BINARY]   # mean-filled before standardising


class ContinuousFeatures:
    """Standardised numerics (log for SCC-Ag/CA-125), 0/1 binaries, one-hot (ref dropped), Treatment x all.

    Masked genomic cells and masked PD_L1_CPS one-hot cells are filled with the fitting rows' observed means.
    """

    def __init__(self, df_fit: pd.DataFrame):
        self.fill = {v: float(df_fit[v].astype(float).mean()) for v in MASKED_NUMERIC}
        oh = self._onehot(df_fit["PD_L1_CPS"], ONEHOT["PD_L1_CPS"])
        self.fill_pdl1 = np.nanmean(oh, axis=0)
        X = self._num(df_fit)
        self.mu = {v: X[v].mean() for v in NUMERIC}
        self.sd = {v: X[v].std() or 1.0 for v in NUMERIC}

    @staticmethod
    def _onehot(s: pd.Series, lv) -> np.ndarray:
        miss = pd.isna(s).to_numpy()
        col = s.astype(float).to_numpy() if not isinstance(lv[0], str) else s.astype(object).to_numpy()
        b = np.column_stack([(col == l).astype(float) for l in lv[1:]])
        b[miss] = np.nan
        return b

    def _num(self, df) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for v in NUMERIC + BINARY:
            x = df[v].astype(float)
            if v in self.fill:
                x = x.fillna(self.fill[v])
            X[v] = np.log(x) if v in LOG else x
        return X

    def transform(self, df) -> np.ndarray:
        X = self._num(df)
        blocks = {v: ((X[v] - self.mu[v]) / self.sd[v]).to_numpy()[:, None] for v in NUMERIC}
        blocks.update({v: X[v].to_numpy()[:, None] for v in BINARY})
        for v, lv in ONEHOT.items():
            b = self._onehot(df[v], lv)
            if v == "PD_L1_CPS":
                miss = np.isnan(b).any(axis=1)
                b[miss] = self.fill_pdl1
            blocks[v] = b
        return _interact(blocks)


class DiscreteFeatures:
    """One-hot of the BN's discretised predictors (ref dropped), Treatment x all; masked cells mean-filled."""

    def __init__(self, Xd_fit: np.ndarray):
        oh = self._onehot(Xd_fit)
        self.fill = {v: np.nanmean(oh[v], axis=0) for v in TESTED}

    @staticmethod
    def _onehot(Xd):
        out = {}
        for v in PREDICTORS:
            x = Xd[:, OBSERVED.index(v)]
            b = (x[:, None] == np.arange(1, CARD[v])[None, :]).astype(float)
            b[x < 0] = np.nan
            out[v] = b
        return out

    def transform(self, Xd) -> np.ndarray:
        oh = self._onehot(Xd)
        for v in TESTED:
            miss = np.isnan(oh[v]).any(axis=1)
            oh[v][miss] = self.fill[v]
        return _interact(oh)


def predict_b(df_tr, df_te, y_tr, panel_tr, pdl1_tr, Xd_tr, Xd_te) -> dict[str, np.ndarray]:
    out = {}
    for name, rows in (("B1", np.ones(len(df_tr), bool)), ("B2", panel_tr == 1),
                       ("B2s", (panel_tr == 1) & (pdl1_tr == 1))):
        fe = ContinuousFeatures(df_tr[rows])
        out[name] = _fit_predict(fe.transform(df_tr[rows]), y_tr[rows], fe.transform(df_te))
        if name != "B2s":
            fd = DiscreteFeatures(Xd_tr[rows])
            out[name + "d"] = _fit_predict(fd.transform(Xd_tr[rows]), y_tr[rows], fd.transform(Xd_te))
    return out


ROUTINE = [v for v in OBSERVED if v not in TESTED + INDICATORS]
R_NUMERIC = [v for v in NUMERIC if v in ROUTINE]
R_ONEHOT = {v: lv for v, lv in ONEHOT.items() if v in ROUTINE}
R_BINARY = [v for v in ROUTINE if v not in R_NUMERIC and v not in R_ONEHOT]


def routine_design(df, ref) -> np.ndarray:
    cols = []
    for v in R_NUMERIC:
        x = df[v].astype(float).to_numpy()
        x = np.log(x) if v in LOG else x
        cols.append(((x - ref[v][0]) / ref[v][1])[:, None])
    for v in R_BINARY:
        cols.append(df[v].astype(float).to_numpy()[:, None])
    for v, lv in R_ONEHOT.items():
        col = df[v].to_numpy()
        if v in ("FIGO_Stage", "Node_Status"):
            col = col.astype(int)
        cols.append(np.column_stack([(col == l).astype(float) for l in lv[1:]]))
    return np.hstack(cols)


def predict_routine_cc(df_tr, df_te, fit_rows: np.ndarray, targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Logistic on routine (never-masked) columns, main effects, fit on ``fit_rows`` (where the target is observed)."""
    cc = df_tr[fit_rows]
    ref = {}
    for v in R_NUMERIC:
        x = cc[v].astype(float)
        x = np.log(x) if v in LOG else x
        ref[v] = (x.mean(), x.std() or 1.0)
    Xtr, Xte = routine_design(cc, ref), routine_design(df_te, ref)
    return {k: _fit_predict(Xtr, y[fit_rows], Xte) for k, y in targets.items()}
