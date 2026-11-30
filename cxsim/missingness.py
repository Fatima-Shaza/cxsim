"""Panel-ordering (R indicator) mechanism and masking of genomic columns.

``Panel_Ordered`` is the explicit "was the genomic panel ordered?" node. When it is 0, every
column in :data:`GENOMIC_COLUMNS` is NaN in ``observed.csv``.

Modes (named correctly):

* ``MCAR``: constant probability; no parents.
* ``MAR``: depends only on always-observed variables (Age, Diagnosis_Year, FIGO_Stage).
  Missingness that depends on observed stage and age is **MAR, not MNAR**.
* ``MNAR`` (default): depends on the latent ``U_access`` **and** on the true value of
  ``BRCA1_2`` (unrecorded family history raises testing). Because ``BRCA1_2`` is itself one of
  the masked columns, this is *self-masking* MNAR. Age and Diagnosis_Year are also parents
  (younger patients and later years are tested more), so the temporal drift in testing
  comes from the SCM.
* ``none``: every panel ordered (small HRD/BRCA cohort).

The intercept is solved per cohort so the **realised** missing rate hits the target: one
uniform is drawn per patient, then the intercept is bisected until mean(u >= p) is as close as
possible to the target. This matches the target within 1/N.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special

from .config import GENOMIC_COLUMNS, SimConfig


def panel_parents(cfg: SimConfig) -> tuple[str, ...]:
    return {
        "MCAR": (),
        "MAR": ("Age", "Diagnosis_Year", "FIGO_Stage"),
        "MNAR": ("Age", "Diagnosis_Year", "U_access", "BRCA1_2"),
        "none": (),
    }[cfg.missingness_mode]


def panel_node(cfg: SimConfig, NodeSpec, Term):
    s = cfg.scaled
    mode = cfg.missingness_mode
    age10 = lambda pa: (pa["Age"] - 50.0) / 10.0  # noqa: E731
    year = lambda pa: pa["Diagnosis_Year"] - 2017.5  # noqa: E731
    terms = []
    if mode in ("MAR", "MNAR"):
        terms += [Term("age_dec", ("Age",), s("b_age_panel"), age10),
                  Term("year", ("Diagnosis_Year",), s("b_year_panel"), year)]
    if mode == "MAR":
        if cfg.version == "v1":
            terms.append(Term("FIGO", ("FIGO_Stage",), s("b_figo_panel"), lambda pa: pa["FIGO_Stage"] - 2.5))
        else:  # v2: eight FIGO 2018 levels -> prognostic severity score
            from .scm_v2 import figo_severity
            terms.append(Term("FIGO severity", ("FIGO_Stage",), s("b_figo_panel"), figo_severity))
    if mode == "MNAR":
        terms += [Term("U_access", ("U_access",), s("b_u_panel"), lambda pa: pa["U_access"]),
                  Term("BRCA1_2 (self-masking)", ("BRCA1_2",), s("b_brca_panel"), lambda pa: pa["BRCA1_2"])]
    return NodeSpec("Panel_Ordered", "3", "bernoulli", panel_parents(cfg), terms=terms,
                    description=f"R indicator: genomic panel ordered ({mode})")


# ------------------------------------------------------------------ v2: PD-L1 test indicator
def pdl1_parents(cfg: SimConfig) -> tuple[str, ...]:
    return {"MCAR": (), "MAR": ("Diagnosis_Year", "FIGO_Stage"), "MNAR": ("Diagnosis_Year", "U_access"),
            "none": ()}[cfg.missingness_mode]


def pdl1_node(cfg: SimConfig, NodeSpec, Term):
    """v2 ``PDL1_Ordered``: PD-L1 IHC ordered mainly once ICI exists (era term, observed year).

    MCAR: constant. MAR: era + FIGO severity (observed). MNAR: era + latent access ``U_access``
    (not self-masking: the true PD-L1 value does not drive testing). The intercept is solved on the
    reference population so P(tested | year >= ici_year) hits ``target_pdl1_tested_era`` (MCAR:
    ``target_pdl1_tested_mcar`` overall).
    """
    s = cfg.scaled
    mode = cfg.missingness_mode
    terms = []
    if mode in ("MAR", "MNAR"):
        terms.append(Term("ICI era", ("Diagnosis_Year",), s("b_era_pdl1"),
                          lambda pa: (pa["Diagnosis_Year"] >= cfg.ici_year).astype(float)))
    if mode == "MAR":
        from .scm_v2 import figo_severity
        terms.append(Term("FIGO severity", ("FIGO_Stage",), s("b_figo_pdl1"), figo_severity))
    if mode == "MNAR":
        terms.append(Term("U_access", ("U_access",), s("b_u_pdl1"), lambda pa: pa["U_access"]))
    return NodeSpec("PDL1_Ordered", "3", "bernoulli", pdl1_parents(cfg), terms=terms,
                    description=f"R indicator: PD-L1 IHC ordered ({mode})")


def sample_pdl1(cfg: SimConfig, spec, pa, params: dict, rng: np.random.Generator, n: int, aux: dict,
                calibrating: bool) -> np.ndarray:
    from .scm import linear_predictor

    u = rng.random(n)
    if cfg.missingness_mode == "none":
        params["PDL1_Ordered"] = float("inf")
        aux["p_PDL1"] = np.ones(n)
        return np.ones(n, dtype=np.int64)
    lp = linear_predictor(spec, pa, n)
    if calibrating:
        if cfg.missingness_mode == "MCAR":
            params["PDL1_Ordered"] = float(special.logit(cfg.target_pdl1_tested_mcar))
        else:
            era = pa["Diagnosis_Year"] >= cfg.ici_year
            params["PDL1_Ordered"] = optimize.brentq(
                lambda a: special.expit(a + lp[era]).mean() - cfg.target_pdl1_tested_era, -40, 40, xtol=1e-12)
    p = special.expit(params["PDL1_Ordered"] + lp)
    aux["p_PDL1"] = p
    return (u < p).astype(np.int64)


def mask_map(cfg: SimConfig) -> dict[str, tuple[str, ...]]:
    """``{test-ordered indicator: columns it masks}`` for this benchmark version."""
    if cfg.version == "v1":
        return {"Panel_Ordered": GENOMIC_COLUMNS}
    from .config import V2_MASKS
    return dict(V2_MASKS)


def solve_realised_intercept(u: np.ndarray, lp: np.ndarray, target_missing: float) -> float:
    """Bisect the intercept a so that mean(u >= expit(a + lp)) is closest to ``target_missing``."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        miss = np.mean(u >= special.expit(mid + lp))
        if miss > target_missing:
            lo = mid
        else:
            hi = mid
    cands = [lo, hi]
    errs = [abs(np.mean(u >= special.expit(c + lp)) - target_missing) for c in cands]
    return float(cands[int(np.argmin(errs))])


def sample_panel(cfg: SimConfig, spec, pa, params: dict, rng: np.random.Generator, n: int, aux: dict,
                 calibrating: bool) -> np.ndarray:
    from .scm import linear_predictor  # local import to avoid a cycle

    u = rng.random(n)
    if cfg.missingness_mode == "none":
        params["Panel_Ordered"] = float("inf")
        aux["p_Panel"] = np.ones(n)
        return np.ones(n, dtype=np.int64)
    lp = linear_predictor(spec, pa, n)
    if calibrating:  # reference population: match the expected rate
        a = optimize.brentq(lambda a: 1 - special.expit(a + lp).mean() - cfg.target_missing_rate, -40, 40)
    else:
        a = solve_realised_intercept(u, lp, cfg.target_missing_rate)
    params["Panel_Ordered"] = a
    p = special.expit(a + lp)
    aux["p_Panel"] = p
    return (u < p).astype(np.int64)


def apply_mask(df: pd.DataFrame, masks: dict[str, tuple[str, ...]] | None = None) -> pd.DataFrame:
    """Set tested columns to NaN wherever their indicator is 0 (default: genomic panel, v1)."""
    out = df.copy()
    for ind, cols in (masks or {"Panel_Ordered": GENOMIC_COLUMNS}).items():
        miss = out[ind] == 0
        for c in cols:
            out[c] = out[c].astype("Int64")
            out.loc[miss, c] = pd.NA
    return out
