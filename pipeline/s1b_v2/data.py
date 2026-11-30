"""S1b (benchmark v2): run loading, splits and the pre-registered discretisation (prereg/s1b_v2_targets.md §2)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cxsim.config import FROZEN_CONFIG_HASH_V2, GENOMIC_COLUMNS

OBSERVED = ["Age", "Diagnosis_Year", "HPV_Genotype", "HPV_Integration", "Histology", "p16_IHC", "PIK3CA", "TP53",
            "BRCA1_2", "ATM", "RAD51C", "PALB2", "KMT2D_decoy", "HRD_Score", "PD_L1_CPS", "Hemoglobin",
            "Tumor_Size_cm", "Node_Status", "FIGO_Stage", "SCC_Ag", "CA125", "Panel_Ordered", "PDL1_Ordered",
            "Treatment", "Brachytherapy", "Cisplatin_Cycles", "OTT_over_56d", "Response"]
GENOMIC = list(GENOMIC_COLUMNS)
TESTED = GENOMIC + ["PD_L1_CPS"]           # every column that can be masked
INDICATORS = ["Panel_Ordered", "PDL1_Ordered"]
LEVELS = {
    "HPV_Genotype": ["16", "18", "Other_HR", "Negative"],
    "Histology": ["SCC", "Adeno", "Other"],
    "Treatment": ["CCRT", "CCRT+PARPi", "CCRT+ICI"],
}
CUTS = {                                    # np.digitize cut points (fixed, prereg §2)
    "Diagnosis_Year": [2018, 2021],
    "HRD_Score": [15, 25, 42],
    "Tumor_Size_cm": [4.05, 5.05, 6.05],
    "SCC_Ag": [1.55, 4.05, 10.05],
    "CA125": [15.5, 35.5],
    "Cisplatin_Cycles": [4, 5, 6],
}
OFFSET = {"FIGO_Stage": 1}                 # 1..8 -> 0..7; Node_Status, PD_L1_CPS already 0..2
CARD = {v: 2 for v in OBSERVED}
CARD.update({"Age": 4, "Hemoglobin": 4, "Diagnosis_Year": 3, "HRD_Score": 4, "Tumor_Size_cm": 4, "SCC_Ag": 4,
             "CA125": 3, "Cisplatin_Cycles": 4, "FIGO_Stage": 8, "Node_Status": 3, "PD_L1_CPS": 3,
             "HPV_Genotype": 4, "Histology": 3, "Treatment": 3})
CAT_DTYPES = {"HPV_Genotype": str, "Histology": str, "Treatment": str, "patient_id": str}
HRD_HIGH_BIN = 3


@dataclass
class Run:
    path: Path
    meta: dict
    obs: pd.DataFrame
    oracle: pd.DataFrame
    seed: int
    n: int
    mode: str
    rate: float
    effect_scale: float

    @property
    def panel(self) -> np.ndarray:
        return self.obs["Panel_Ordered"].to_numpy(int)

    @property
    def pdl1(self) -> np.ndarray:
        return self.obs["PDL1_Ordered"].to_numpy(int)


def load_run(path) -> Run:
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["benchmark_version"] == "v2" and meta["default_config_hash"] == FROZEN_CONFIG_HASH_V2, path
    obs = pd.read_csv(path / "observed.csv", dtype=CAT_DTYPES)
    oracle = pd.read_csv(path / "full_oracle.csv", dtype=CAT_DTYPES)
    assert list(obs.columns[1:]) == OBSERVED, path
    assert (obs["patient_id"].to_numpy() == oracle["patient_id"].to_numpy()).all()
    cfg = meta["config"]
    return Run(path, meta, obs, oracle, int(meta["seed"]), int(cfg["n"]), cfg["missingness_mode"],
               float(cfg["target_missing_rate"]), float(cfg["effect_scale"]))


def random_split(run: Run) -> np.ndarray:
    """cxsim's ceiling split, exactly (validate.oracle_ceilings): True = test."""
    return np.random.default_rng(run.seed + 7919).random(len(run.obs)) < 0.5


def temporal_split(run: Run) -> np.ndarray:
    return run.obs["Diagnosis_Year"].to_numpy(int) >= 2021


@dataclass
class Discretiser:
    age_cuts: np.ndarray
    hb_cuts: np.ndarray

    @classmethod
    def fit(cls, df_train: pd.DataFrame) -> "Discretiser":
        q = [0.25, 0.5, 0.75]
        return cls(np.quantile(df_train["Age"].to_numpy(float), q),
                   np.quantile(df_train["Hemoglobin"].to_numpy(float), q))

    def transform(self, df: pd.DataFrame, nodes=OBSERVED) -> np.ndarray:
        """Integer matrix (rows x nodes), -1 where the value is missing."""
        out = np.full((len(df), len(nodes)), -1, dtype=int)
        for j, v in enumerate(nodes):
            s = df[v]
            ok = s.notna().to_numpy()
            if v in LEVELS:
                m = {lv: i for i, lv in enumerate(LEVELS[v])}
                vals = s.map(m)
                assert vals[ok].notna().all(), (v, set(s[ok]) - set(m))
                out[ok, j] = vals[ok].to_numpy(int)
                continue
            x = s.to_numpy(float)
            if v == "Age":
                d = np.digitize(x, self.age_cuts)
            elif v == "Hemoglobin":
                d = np.digitize(x, self.hb_cuts)
            elif v in CUTS:
                d = np.digitize(x, CUTS[v])
            else:
                d = x - OFFSET.get(v, 0)
            out[ok, j] = np.asarray(d)[ok].astype(int)
        assert (out.max(axis=0) < np.array([CARD[v] for v in nodes])).all()
        return out
