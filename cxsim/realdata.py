"""Distributional comparison against **real** rows (e.g. a TCGA-CESC download from cBioPortal).

Spec rule: KS / TVD are computed only against real patient-level rows, never against published
summary numbers. Published prevalences belong in the config targets (checked by
:func:`cxsim.validate.marginal_table`), not here.

Usage
-----
1. Download the TCGA-CESC clinical and mutation tables from cBioPortal (study
   ``cesc_tcga_pan_can_atlas_2018``) and merge them into one patient-level table.
2. Rename the columns to cxsim names (``column_map``) and recode values (``recode``).
   :data:`CBIOPORTAL_COLUMN_MAP` is a starting point. The cBioPortal column names change
   between releases. TODO verify against the file you download.
3. Compare with the synthetic external cohort: ``compare_to_real(generate(cfg, shift="tcga_like").observed, real)``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#: cBioPortal (PanCancer Atlas) column -> cxsim column. TODO verify against your download.
CBIOPORTAL_COLUMN_MAP: dict[str, str] = {
    "AGE": "Age",
    "Diagnosis Age": "Age",
    "HISTOLOGICAL_DIAGNOSIS": "Histology",
    "Cancer Type Detailed": "Histology",
    "AJCC_PATHOLOGIC_TUMOR_STAGE": "FIGO_Stage",
    "Neoplasm Disease Stage American Joint Committee on Cancer Code": "FIGO_Stage",
    "HPV_TYPE": "HPV_Genotype",
}

CONTINUOUS = ("Age", "HRD_Score", "Hemoglobin", "Time_to_Relapse")
CATEGORICAL = ("HPV_Genotype", "HPV_Integration", "Histology", "PIK3CA", "TP53", "BRCA1_2", "ATM", "RAD51C", "PALB2",
               "KMT2D_decoy", "FIGO_Stage", "Panel_Ordered", "Treatment", "Response", "Event")


def tvd(a: pd.Series, b: pd.Series) -> float:
    """Total-variation distance between two categorical samples (NaN dropped)."""
    pa = a.dropna().astype(str).value_counts(normalize=True)
    pb = b.dropna().astype(str).value_counts(normalize=True)
    keys = pa.index.union(pb.index)
    return float(0.5 * np.abs(pa.reindex(keys, fill_value=0) - pb.reindex(keys, fill_value=0)).sum())


def load_real(path: str | Path, column_map: dict[str, str] | None = None,
              recode: dict[str, dict] | None = None) -> pd.DataFrame:
    """Read a real CSV/TSV (cBioPortal ``#`` comment lines skipped), rename and recode to cxsim names."""
    path = Path(path)
    sep = "\t" if path.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, comment="#")
    df = df.rename(columns={k: v for k, v in (column_map or CBIOPORTAL_COLUMN_MAP).items() if k in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    for col, mapping in (recode or {}).items():
        if col in df:
            df[col] = df[col].map(mapping)
    return df


def compare_to_real(synthetic: pd.DataFrame, real: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """KS (continuous) or TVD + chi-square (categorical) for every column present in both tables."""
    rows = []
    for c in synthetic.columns:
        if c not in real.columns or c == "patient_id":
            continue
        s, r = synthetic[c], real[c]
        n_s, n_r = int(s.notna().sum()), int(r.notna().sum())
        if n_s == 0 or n_r == 0:
            continue
        if c in CONTINUOUS:
            res = stats.ks_2samp(pd.to_numeric(s, errors="coerce").dropna(), pd.to_numeric(r, errors="coerce").dropna())
            rows.append(dict(variable=c, test="KS", statistic=float(res.statistic), p=float(res.pvalue),
                             n_synthetic=n_s, n_real=n_r, differs=res.pvalue < alpha))
        elif c in CATEGORICAL:
            tab = pd.crosstab(pd.concat([s.dropna().astype(str), r.dropna().astype(str)]),
                              np.r_[np.zeros(n_s), np.ones(n_r)])
            p = float(stats.chi2_contingency(tab)[1]) if tab.shape[0] > 1 else 1.0
            rows.append(dict(variable=c, test="TVD", statistic=tvd(s, r), p=p, n_synthetic=n_s, n_real=n_r,
                             differs=p < alpha))
    return pd.DataFrame(rows)
