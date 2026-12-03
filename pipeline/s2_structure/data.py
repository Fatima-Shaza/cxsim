"""S2 (benchmark v2): run discovery, input encodings and the tier knowledge (prereg/s2_structure_targets.md §2).

Three encodings of the same 28 observed nodes are used:

* ``discretised`` -- an exact re-implementation of ``cxsim.validate.discretise_for_ci`` from the CSV files
  (complete oracle values). Used by PC / FCI / GES (G^2, BDeu), as ``run_baselines`` does.
* ``numeric`` -- integer codes for categorical columns, raw values elsewhere. Used by the continuous-optimisation
  learners (NOTEARS-MLP, DAG-GNN), TabCausal and MVPC (Fisher-Z). ``masked=True`` reads ``observed.csv`` and keeps
  NaN in masked cells.
* ``tetrad_mixed`` -- discrete columns as integer codes, continuous as floats; causal-cmd types columns by their
  number of distinct values. Used by BOSS-FCI / GRaSP-FCI with the degenerate-Gaussian score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cxsim.config import FROZEN_CONFIG_HASH_V2, HRD_THRESHOLD
from pipeline.s1b_v2.data import CAT_DTYPES, LEVELS, OBSERVED

RUN_ROOTS = (Path("/home/ubuntu/cxsim/runs/suite_v2"), Path("/home/ubuntu/cxsim/runs/suite_v2_ext"))
RARE = ("BRCA1_2", "ATM", "RAD51C", "PALB2")

# variable types for the mixed-data learners (prereg §2.2)
CONTINUOUS = ["Age", "Diagnosis_Year", "HRD_Score", "Hemoglobin", "Tumor_Size_cm", "SCC_Ag", "CA125",
              "Cisplatin_Cycles"]
DISCRETE = [v for v in OBSERVED if v not in CONTINUOUS]


def run_name(n: int, mode: str, rate: float, es: float, seed: int) -> str:
    return f"v2_fudan_n{n}_{mode}_r{rate:.2f}_es{es:g}_seed{seed}"


def find_run(n: int, mode: str, rate: float, es: float, seed: int) -> Path:
    name = run_name(n, mode, rate, es, seed)
    for root in RUN_ROOTS:
        if (root / name).is_dir():
            return root / name
    raise FileNotFoundError(name)


def check_meta(path: Path) -> dict:
    meta = json.loads((Path(path) / "metadata.json").read_text())
    assert meta["benchmark_version"] == "v2", path
    assert meta["default_config_hash"] == FROZEN_CONFIG_HASH_V2, path
    return meta


def tiers(path: Path) -> dict[str, int]:
    t = json.loads((Path(path) / "tiers.json").read_text())["tiers"]
    return {v: int(t[v]) for v in OBSERVED}


def _frame(path: Path, masked: bool) -> pd.DataFrame:
    f = "observed.csv" if masked else "full_oracle.csv"
    df = pd.read_csv(Path(path) / f, dtype=CAT_DTYPES)
    return df[OBSERVED].copy()


def numeric(path: Path, masked: bool = False) -> pd.DataFrame:
    """Categoricals to their cxsim integer codes (order of ``cxsim.config`` levels); NaN kept when masked."""
    df = _frame(path, masked)
    for c, lv in LEVELS.items():
        codes = df[c].map({l: i for i, l in enumerate(lv)})
        assert codes.notna().all(), c
        df[c] = codes.astype(int)
    out = df.astype(float)
    if not masked:
        assert not out.isna().any().any(), path
    return out


def discretised(path: Path) -> np.ndarray:
    """Exactly ``cxsim.validate.discretise_for_ci`` (v2 branch) applied to the complete oracle values."""
    o = numeric(path, masked=False)
    cols = []
    for v in OBSERVED:
        x = o[v].to_numpy(float)
        if v == "Age":
            x = np.digitize(x, np.quantile(x, [0.25, 0.5, 0.75]))
        elif v == "Diagnosis_Year":
            x = np.digitize(x, [2015, 2018, 2021])
        elif v == "HRD_Score":
            x = np.digitize(x, [15, 25, HRD_THRESHOLD])
        elif v in ("Hemoglobin", "Time_to_Relapse", "Tumor_Size_cm", "SCC_Ag", "CA125"):
            x = np.digitize(x, np.quantile(x, [0.25, 0.5, 0.75]))
        elif v == "FIGO_Stage":
            x = x - 1
        elif v == "Cisplatin_Cycles":
            x = np.digitize(x, [4, 5, 6])
        cols.append(x.astype(int))
    return np.column_stack(cols).astype(float)


TETRAD_NUM_CATEGORIES = 8
TETRAD_DISCRETE = DISCRETE + ["Cisplatin_Cycles"]   # 7 values (0-6): causal-cmd types it as discrete


def tetrad_mixed(path: Path) -> pd.DataFrame:
    """causal-cmd types a column as discrete iff it has <= numCategories (8) distinct values; checked here."""
    o = numeric(path, masked=False)
    df = pd.DataFrame(index=o.index)
    for v in OBSERVED:
        k = o[v].nunique()
        if v in TETRAD_DISCRETE:
            assert k <= TETRAD_NUM_CATEGORIES, (v, k)
            df[v] = o[v].astype(int)
        else:
            assert k > TETRAD_NUM_CATEGORIES, (v, k)
            df[v] = o[v]
    return df


def standardised(X: np.ndarray) -> np.ndarray:
    sd = np.nanstd(X, axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - np.nanmean(X, axis=0)) / sd


def tier_forbidden(path: Path) -> np.ndarray:
    """F[i, j] = True when i -> j points from a higher tier to a lower one (forbidden by tiers.json)."""
    t = tiers(path)
    tv = np.array([t[v] for v in OBSERVED])
    return tv[:, None] > tv[None, :]
