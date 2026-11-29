"""Loading a cxsim run, splits and the pre-registered discretisation (prereg §1.2)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cxsim.config import GENOMIC_COLUMNS

OBSERVED = ["Age", "Diagnosis_Year", "HPV_Genotype", "HPV_Integration", "Histology", "PIK3CA", "TP53", "BRCA1_2",
            "ATM", "RAD51C", "PALB2", "KMT2D_decoy", "HRD_Score", "Hemoglobin", "FIGO_Stage", "Panel_Ordered",
            "Treatment", "Response"]
GENOMIC = list(GENOMIC_COLUMNS)
LEVELS = {
    "HPV_Genotype": ["16", "18", "Other_HR", "Negative"],
    "Histology": ["SCC", "Adeno", "Other"],
    "Treatment": ["CCRT", "CCRT+PARPi", "CCRT+ICI"],
}
YEAR_CUTS = [2018, 2021]          # {<=2017, 2018-2020, >=2021}
HRD_CUTS = [15, 25, 42]           # {0-14, 15-24, 25-41, >=42}
CARD = {v: 2 for v in OBSERVED}
CARD.update({"Age": 4, "Hemoglobin": 4, "Diagnosis_Year": 3, "HRD_Score": 4, "FIGO_Stage": 4,
             "HPV_Genotype": 4, "Histology": 3, "Treatment": 3})
CAT_DTYPES = {"HPV_Genotype": str, "Histology": str, "Treatment": str, "patient_id": str}


@dataclass
class Run:
    path: Path
    meta: dict
    obs: pd.DataFrame        # observed.csv (NaN where masked)
    oracle: pd.DataFrame     # full_oracle.csv (scoring only)
    seed: int
    n: int
    mode: str
    rate: float
    effect_scale: float

    @property
    def panel(self) -> np.ndarray:
        return self.obs["Panel_Ordered"].to_numpy(int)


def load_run(path) -> Run:
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["benchmark_version"] == "v1" and meta["default_config_hash"] == "d7feaefda1efd552", path
    obs = pd.read_csv(path / "observed.csv", dtype=CAT_DTYPES)
    oracle = pd.read_csv(path / "full_oracle.csv", dtype=CAT_DTYPES)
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
            elif v == "Diagnosis_Year":
                d = np.digitize(x, YEAR_CUTS)
            elif v == "HRD_Score":
                d = np.digitize(x, HRD_CUTS)
            elif v == "FIGO_Stage":
                d = x - 1
            else:
                d = x
            out[ok, j] = np.asarray(d)[ok].astype(int)
        return out
