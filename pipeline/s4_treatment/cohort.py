"""S4 target-trial cohort (prereg/s4_treatment_targets.md §4.1-4.2): run loading, era eligibility, truths, designs.

Arms are coded 0 = CCRT, 1 = CCRT+PARPi, 2 = CCRT+ICI (cxsim order). Each add-on comparison uses its own era:
PARPi rows with Diagnosis_Year >= 2018, ICI rows with Diagnosis_Year >= 2021. Treatment stays 3-level.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.s1b_v2.data import CAT_DTYPES, GENOMIC, LEVELS, Run, load_run

ARMS = {"PARPi": 1, "ICI": 2}
ERA = {"PARPi": 2018, "ICI": 2021}
TRT_LEVELS = LEVELS["Treatment"]                     # CCRT, CCRT+PARPi, CCRT+ICI
HRD_CUT = 42
BIN_GEN = [g for g in GENOMIC if g != "HRD_Score"]   # 7 binary genomic columns
MASKED = GENOMIC + ["PD_L1_CPS"]
INDICATORS = ["Panel_Ordered", "PDL1_Ordered"]
DELIVERY = ["Brachytherapy", "Cisplatin_Cycles", "OTT_over_56d"]
ROUTINE_NUM = ["Age", "Hemoglobin", "Tumor_Size_cm", "SCC_Ag", "CA125"]   # SCC_Ag, CA125 enter as logs
ROUTINE_BIN = ["HPV_Integration", "p16_IHC"]
ROUTINE_CAT = {"HPV_Genotype": LEVELS["HPV_Genotype"], "Histology": LEVELS["Histology"],
               "Node_Status": [0, 1, 2], "FIGO_Stage": list(range(1, 9))}
YEARS = list(range(2012, 2024))
LOGV = {"SCC_Ag", "CA125"}


@dataclass
class S4Run:
    run: Run
    po: pd.DataFrame

    @property
    def obs(self):
        return self.run.obs

    @property
    def orc(self):
        return self.run.oracle

    @property
    def seed(self):
        return self.run.seed

    def trt(self) -> np.ndarray:
        return self.obs["Treatment"].map({lv: i for i, lv in enumerate(TRT_LEVELS)}).to_numpy(int)

    def eligible(self, arm: str) -> np.ndarray:
        return self.obs["Diagnosis_Year"].to_numpy(int) >= ERA[arm]

    def ite(self, arm: str) -> np.ndarray:
        col = {"PARPi": "p_Y_do_PARPi", "ICI": "p_Y_do_ICI"}[arm]
        return (self.po[col] - self.po["p_Y_do_CCRT"]).to_numpy(float)

    def true_modifier(self, arm: str) -> np.ndarray:
        if arm == "PARPi":
            return (self.orc["HRD_Score"].to_numpy(float) >= HRD_CUT).astype(int)
        return (self.orc["PD_L1_CPS"].to_numpy(int) >= 1).astype(int)

    def truths(self, arm: str) -> dict:
        """Sample estimands on E_a (prereg §4.2)."""
        E = self.eligible(arm)
        d = self.ite(arm)
        T = self.trt()
        m = self.true_modifier(arm)
        return {"ATE": float(d[E].mean()), "ATT": float(d[E & (T == ARMS[arm])].mean()),
                "CATE+": float(d[E & (m == 1)].mean()), "CATE-": float(d[E & (m == 0)].mean()),
                "CATEdiff": float(d[E & (m == 1)].mean() - d[E & (m == 0)].mean())}


def load(path) -> S4Run:
    run = load_run(path)                     # asserts benchmark_version v2 and the frozen default config hash
    po = pd.read_csv(Path(path) / "potential_outcomes.csv", dtype=CAT_DTYPES)
    assert (po["patient_id"].to_numpy() == run.obs["patient_id"].to_numpy()).all()
    return S4Run(run, po)


# --------------------------------------------------------------------------- numeric frame
def numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """All S4 columns as floats (NaN where masked). Treatment -> T in {0,1,2}."""
    out = pd.DataFrame(index=df.index)
    for v in ["Age", "Diagnosis_Year", "Hemoglobin", "Tumor_Size_cm", "SCC_Ag", "CA125", "HPV_Integration", "p16_IHC",
              "Node_Status", "FIGO_Stage"] + MASKED + INDICATORS + DELIVERY + ["Response"]:
        out[v] = df[v].astype(float)
    for v in ("HPV_Genotype", "Histology"):
        out[v] = df[v].map({lv: i for i, lv in enumerate(LEVELS[v])}).astype(float)
    out["T"] = df["Treatment"].map({lv: i for i, lv in enumerate(TRT_LEVELS)}).astype(float)
    if "U_access" in df:
        out["U_access"] = df["U_access"].astype(float)
    return out


class Scaler:
    """Standardisation constants for continuous covariates, fitted on a reference frame (the full cohort)."""

    def __init__(self, F: pd.DataFrame):
        self.mu, self.sd = {}, {}
        for v in ROUTINE_NUM + ["HRD_Score", "U_access", "Cisplatin_Cycles"]:
            if v not in F:
                continue
            x = F[v].to_numpy(float)
            x = np.log(x) if v in LOGV else x
            self.mu[v], self.sd[v] = float(np.nanmean(x)), float(np.nanstd(x) or 1.0)

    def z(self, F, v):
        x = F[v].to_numpy(float)
        x = np.log(x) if v in LOGV else x
        return (x - self.mu[v]) / self.sd[v]


def _onehot(x, levels):
    return np.column_stack([(x == l).astype(float) for l in levels[1:]])


def routine_block(F: pd.DataFrame, sc: Scaler, years=True) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    for v in ROUTINE_NUM:
        cols.append(sc.z(F, v)[:, None]); names.append(v)
    for v in ROUTINE_BIN:
        cols.append(F[v].to_numpy(float)[:, None]); names.append(v)
    for v, lv in ROUTINE_CAT.items():
        x = F[v].to_numpy(float)
        lvn = list(range(len(lv))) if isinstance(lv[0], str) else lv
        cols.append(_onehot(x, lvn)); names += [f"{v}={l}" for l in lvn[1:]]
    if years:
        x = F["Diagnosis_Year"].to_numpy(float)
        cols.append(_onehot(x, YEARS)); names += [f"Y{y}" for y in YEARS[1:]]
    return np.hstack(cols), names


def masked_block(F: pd.DataFrame, sc: Scaler, coding: str) -> tuple[np.ndarray, list[str]]:
    """Masked columns + both indicators.

    coding = "value": the (true or imputed) values are used as they are (NaN not allowed).
    coding = "pair":  (indicator, indicator x value) -- what clinicians saw (prereg §5.1 fact 1); NaN allowed.
    coding = "mind":  masked cells set to 0 / reference level (missing-indicator method, §5.3); same as "pair".
    """
    P = F["Panel_Ordered"].to_numpy(float)
    Q = F["PDL1_Ordered"].to_numpy(float)
    gate = coding in ("pair", "mind")
    cols, names = [P[:, None], Q[:, None]], ["Panel_Ordered", "PDL1_Ordered"]
    for v in BIN_GEN:
        x = np.nan_to_num(F[v].to_numpy(float)) * (P if gate else 1)
        cols.append(x[:, None]); names.append(v)
    h = F["HRD_Score"].to_numpy(float)
    hz = np.nan_to_num((h - sc.mu["HRD_Score"]) / sc.sd["HRD_Score"])
    hhi = np.nan_to_num((h >= HRD_CUT).astype(float))
    if gate:
        hz, hhi = hz * P, hhi * P
    cols += [hz[:, None], hhi[:, None]]; names += ["HRD_z", "HRD>=42"]
    c = F["PD_L1_CPS"].to_numpy(float)
    oh = np.nan_to_num(_onehot(c, [0, 1, 2]))
    if gate:
        oh = oh * Q[:, None]
    cols.append(oh); names += ["CPS=1", "CPS=2"]
    if not gate:
        assert not np.isnan(F[MASKED].to_numpy(float)).any(), "value coding needs complete masked columns"
    return np.hstack(cols), names


def modifiers(F: pd.DataFrame, coding: str) -> np.ndarray:
    """The pre-specified effect modifiers (HRD>=42, CPS>=1, HPV_Integration) for the outcome model."""
    h = F["HRD_Score"].to_numpy(float)
    c = F["PD_L1_CPS"].to_numpy(float)
    hhi, cpos = np.nan_to_num((h >= HRD_CUT).astype(float)), np.nan_to_num((c >= 1).astype(float))
    if coding in ("pair", "mind"):
        hhi, cpos = hhi * F["Panel_Ordered"].to_numpy(float), cpos * F["PDL1_Ordered"].to_numpy(float)
    return np.column_stack([hhi, cpos, F["HPV_Integration"].to_numpy(float)])


def design(F: pd.DataFrame, sc: Scaler, coding: str, with_u: bool = False):
    """Baseline covariate matrix X (prereg §4.1). Never includes the delivery nodes."""
    R, rn = routine_block(F, sc)
    M, mn = masked_block(F, sc, coding)
    blocks, names = [R, M], rn + mn
    if with_u:
        blocks.append(sc.z(F, "U_access")[:, None]); names.append("U_access")
    return np.hstack(blocks), names


def outcome_design(X: np.ndarray, mods: np.ndarray, T: np.ndarray) -> np.ndarray:
    """[X, T one-hot, T one-hot x modifiers] (prereg §4.5)."""
    Th = np.column_stack([(T == 1), (T == 2)]).astype(float)
    inter = (Th[:, :, None] * mods[:, None, :]).reshape(len(X), -1)
    return np.hstack([X, Th, inter])
