"""High-level generators: Fudan-like cohort, external / OOD cohorts, temporal split."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (BENCHMARK_VERSION, GENOMIC_COLUMNS, HIST_LEVELS, HPV_LEVELS, TRT_LEVELS, SimConfig, tcga_like_overrides)
from .groundtruth import GroundTruth, build_ground_truth
from .missingness import apply_mask, mask_map
from .scm import ate_summary, build_nodes, calibrate, params_as_arrays, potential_outcomes, simulate

BINARY_COLS = ("HPV_Integration", "PIK3CA", "TP53", "BRCA1_2", "ATM", "RAD51C", "PALB2", "KMT2D_decoy",
               "Panel_Ordered", "Response", "Event")
#: benchmark-v2 integer columns (binary or small ordinal)
V2_INT_COLS = ("p16_IHC", "PDL1_Ordered", "Brachytherapy", "OTT_over_56d", "Node_Status", "PD_L1_CPS",
               "Cisplatin_Cycles")


class ReversalError(AssertionError):
    """The naive and true treatment effects do not have opposite signs."""


@dataclass
class Cohort:
    cfg: SimConfig
    observed: pd.DataFrame
    oracle: pd.DataFrame
    potential: pd.DataFrame
    gt: GroundTruth
    metadata: dict
    numeric: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    params: dict = field(default_factory=dict)
    nodes: list = field(default_factory=list)


def _to_frame(data: dict[str, np.ndarray], nodes) -> pd.DataFrame:
    df = pd.DataFrame({nd.name: data[nd.name] for nd in nodes})
    df.insert(0, "patient_id", [f"SIM{i:06d}" for i in range(len(df))])
    df["HPV_Genotype"] = pd.Categorical.from_codes(df["HPV_Genotype"], HPV_LEVELS)
    df["Histology"] = pd.Categorical.from_codes(df["Histology"], HIST_LEVELS)
    df["Treatment"] = pd.Categorical.from_codes(df["Treatment"], TRT_LEVELS)
    for c in BINARY_COLS + ("FIGO_Stage", "HRD_Score", "Diagnosis_Year") + V2_INT_COLS:
        if c in df:
            df[c] = df[c].astype("Int64")
    return df


def _positivity_log(cfg: SimConfig, aux: dict, year: np.ndarray) -> dict:
    log = {}
    for lbl, gate in (("PARPi", cfg.parpi_year), ("ICI", cfg.ici_year)):
        ps = aux[f"ps_{lbl}"]
        log[lbl] = {
            "structural_zero_n": int((ps == 0).sum()),
            "structural_zero_rule": f"Diagnosis_Year < {gate}",
            "near_violation_n(ps<0.01)": int(((ps > 0) & (ps < 0.01)).sum()),
            "min_positive_ps": float(ps[ps > 0].min()) if (ps > 0).any() else None,
        }
    msg = (f"positivity: P(PARPi)=0 for {log['PARPi']['structural_zero_n']} patients "
           f"(year<{cfg.parpi_year}); P(ICI)=0 for {log['ICI']['structural_zero_n']} (year<{cfg.ici_year})")
    log["message"] = msg
    return log


def _ood_overrides(cfg: SimConfig, n: int, rng: np.random.Generator):
    k = int(round(cfg.ood_fraction * n))
    rows = rng.choice(n, size=k, replace=False)
    mask = np.zeros(n, bool)
    mask[rows] = True
    age = np.round(rng.uniform(22, 27, size=k), 1)
    one = np.ones(k, dtype=np.int64)
    # Very young, HPV-negative, rare histology, BRCA1_2 + RAD51C + TP53 co-altered: essentially
    # absent from the training support (expected frequency << 1 per 4,000).
    return mask, {
        "Age": (mask, age),
        "HPV_Genotype": (mask, 3 * one),
        "Histology": (mask, 2 * one),
        "BRCA1_2": (mask, one),
        "RAD51C": (mask, one),
        "TP53": (mask, one),
    }


def generate(cfg: SimConfig | None = None, shift: str | None = None) -> Cohort:
    """Generate one cohort.

    shift=None          Fudan-like training cohort (cfg as given)
    shift="tcga_like"   Western-like external cohort: same mechanisms, shifted exogenous laws
    shift="mechanism"   OOD cohort: PIK3CA -> Response effect x3 plus ``ood_fraction`` rare profiles
    """
    cfg = cfg or SimConfig()
    cfg.validate()
    base = cfg
    mechanism = None
    if shift is None:
        run_cfg = cfg
        cal = calibrate(cfg)
    elif shift == "tcga_like":
        run_cfg = cfg.replace(**tcga_like_overrides())
        cal = calibrate(run_cfg, base=base, free={"HPV_Genotype", "Histology"})
    elif shift == "mechanism":
        run_cfg = cfg.replace(cohort="mechanism")
        mechanism = "pik3ca"
        cal = calibrate(run_cfg, mechanism=mechanism, base=base, free=set())
    else:
        raise ValueError(f"unknown shift {shift!r}")

    nodes = build_nodes(run_cfg, mechanism)
    params = params_as_arrays(cal["params"])
    rng = np.random.default_rng(cfg.seed)
    overrides, ood_mask = None, np.zeros(cfg.n, bool)
    if shift == "mechanism":
        ood_mask, overrides = _ood_overrides(run_cfg, cfg.n, rng)
    sim = simulate(run_cfg, params, cfg.n, rng, nodes, overrides=overrides)
    data, aux = sim.data, sim.aux
    po = potential_outcomes(run_cfg, nodes, sim.params, data, aux["u_Response"])

    # ---------------------------------------------------------- treatment-effect ground truth
    ates = ate_summary(run_cfg, data, po, aux["p_Response"])
    ref = cal["reference_ates"]
    reversal = {}
    for arm in ("PARPi", "ICI"):
        scm_naive, scm_true = ref[arm]["naive_expected"], ref[arm]["true_ATE"]
        reversal[arm] = {
            "scm_naive": scm_naive, "scm_true_ATE": scm_true,
            "scm_opposite_signs": bool(np.sign(scm_naive) == -np.sign(scm_true) != 0),
            "sample_naive": ates[arm]["naive"], "sample_true_ATE": ates[arm]["true_ATE"],
            "sample_opposite_signs": bool(np.sign(ates[arm]["naive"]) == -np.sign(ates[arm]["true_ATE"]) != 0),
        }
    if cfg.assert_reversal and shift is None:
        bad = [a for a, r in reversal.items() if not r["scm_opposite_signs"]]
        if bad:
            raise ReversalError(f"confounding reversal not achieved at SCM level for {bad}: {reversal}")
        bad_s = [a for a, r in reversal.items() if not r["sample_opposite_signs"]]
        if bad_s:
            warnings.warn(f"reversal holds at SCM level but not in this finite sample for {bad_s} "
                          f"(n={cfg.n}); see metadata['reversal']")

    # ---------------------------------------------------------------------- frames
    oracle = _to_frame(data, nodes)
    oracle["p_Response"] = aux["p_Response"]
    oracle["u_Response"] = aux["u_Response"]
    oracle["p_Panel_Ordered"] = aux["p_Panel"]
    if "p_PDL1" in aux:  # benchmark v2
        oracle["p_PDL1_Ordered"] = aux["p_PDL1"]
        oracle["T_local_extent"] = aux["T_local_extent"]
    for lbl in ("CCRT", "PARPi", "ICI"):
        oracle[f"ps_{lbl}"] = aux[f"ps_{lbl}"]
    oracle["is_ood"] = ood_mask.astype(int)
    oracle["temporal_split"] = np.where(data["Diagnosis_Year"] >= cfg.temporal_test_year, "test", "train")

    obs_cols = ["patient_id"] + [nd.name for nd in nodes if not nd.latent]
    masks = mask_map(run_cfg)
    observed = apply_mask(oracle[obs_cols], masks)

    potential = pd.DataFrame({"patient_id": oracle["patient_id"], **po})
    for c in ("Y_do_CCRT", "Y_do_PARPi", "Y_do_ICI"):
        potential[c] = potential[c].astype("Int64")

    gt = build_ground_truth(run_cfg, nodes)
    numeric = dict(data)
    numeric.update({k: v for k, v in aux.items() if isinstance(v, np.ndarray)})

    miss_rate = float((data["Panel_Ordered"] == 0).mean())
    yr = data["Diagnosis_Year"]
    metadata = {
        "benchmark_version": BENCHMARK_VERSION if run_cfg.version == "v1" else run_cfg.version,
        "config_hash": run_cfg.structural_key(),
        "default_config_hash": type(run_cfg)().structural_key(),
        "seed": cfg.seed,
        "shift": shift or "none",
        "config": run_cfg.to_dict(),
        "base_config_key": base.structural_key(),
        "calibrated_params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sim.params.items()},
        "missingness": {
            "mode": run_cfg.missingness_mode,
            "target_rate": run_cfg.target_missing_rate if run_cfg.missingness_mode != "none" else 0.0,
            "realised_rate": miss_rate,
            "panel_parents": list(next(nd for nd in nodes if nd.name == "Panel_Ordered").parents),
            "solved_intercept": sim.params.get("Panel_Ordered"),
            "by_column": {c: float(observed[c].isna().mean()) for cols in masks.values() for c in cols},
            "by_split": {s: float((data["Panel_Ordered"][m] == 0).mean())
                         for s, m in (("train", yr < cfg.temporal_test_year), ("test", yr >= cfg.temporal_test_year))
                         if m.any()},
        },
        "treatment_effects": {"sample": ates, "scm_reference": ref, "reference_n": cal["reference_n"]},
        "reversal": reversal,
        "positivity": _positivity_log(run_cfg, aux, yr),
        "hrd_clipped_at_max": aux.get("hrd_clipped", 0),
        "n_ood_rows": int(ood_mask.sum()),
        "mechanism_shift": "PIK3CA->Response x%.1f" % run_cfg.mechanism_pik3ca_multiplier if mechanism else None,
        "latents": gt.latents,
        **({"v2": _v2_metadata(run_cfg, data, aux)} if run_cfg.version == "v2" else {}),
        "notes": [
            "BRCA1_2 is modelled as a root node (somatic or germline alteration called by the panel); "
            "it has no parents, so germline-cannot-have-parents holds either way.",
            "Treatment depends on HRD_Score only through 1[Panel_Ordered=1 and HRD>=42].",
            "Intercepts are solved on a reference population (calibration_seed) and frozen; shifted cohorts reuse "
            "the Fudan intercepts except where a shift is declared.",
        ],
    }
    from .validate import marginal_table  # late import (validate imports cohort)
    metadata["marginals"] = marginal_table(run_cfg, oracle, observed).to_dict(orient="records")
    return Cohort(run_cfg, observed, oracle, potential, gt, metadata, numeric, sim.params, nodes)


def _v2_metadata(cfg, data, aux) -> dict:
    from .config import FIGO2018_LABELS, NODE_LEVELS, PDL1_LEVELS, T_LOCAL_LABELS
    yr = data["Diagnosis_Year"]
    era = yr >= cfg.ici_year
    return {
        "figo2018_codes": FIGO2018_LABELS, "node_levels": dict(enumerate(NODE_LEVELS)),
        "pdl1_levels": dict(enumerate(PDL1_LEVELS)), "t_local_levels": dict(enumerate(T_LOCAL_LABELS)),
        "pdl1_testing": {"rate_pre_ici_era": float(data["PDL1_Ordered"][~era].mean()) if (~era).any() else None,
                         "rate_ici_era": float(data["PDL1_Ordered"][era].mean()) if era.any() else None},
        "notes": [
            "FIGO 2018: IVA if T4a; else IIIC2 if para-aortic nodes; else IIIC1 if pelvic nodes; else the local "
            "T category (T1b3/T2a2 split into IB3/IIA2 by a size-dependent draw). A T1b3/T2a2 tumour <= 4 cm "
            "without nodes is moved to T2b (scope rule). T_local_extent is in full_oracle.csv.",
            "PARPi + CCRT is a hypothetical, trial-only arm; ICI + CCRT is trial-era (low uptake) from ici_year.",
            "Treatment-delivery nodes do not depend on Treatment, so do(Treatment) potential outcomes are exact.",
        ],
    }


def generate_external(cfg: SimConfig | None = None, shift: str = "tcga_like") -> Cohort:
    """External cohort for zero-shot transfer (``tcga_like``) or abstention scoring (``mechanism``)."""
    return generate(cfg or SimConfig(), shift=shift)


def temporal_split(cohort: Cohort) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = Diagnosis_Year < temporal_test_year, test = later (drift comes from the SCM)."""
    yr = cohort.observed["Diagnosis_Year"]
    t = cohort.cfg.temporal_test_year
    return cohort.observed[yr < t].copy(), cohort.observed[yr >= t].copy()


def small_cohort_config(n: int = 150, seed: int = 1, version: str = "v1") -> SimConfig:
    """HRD/BRCA side project: N = 100-200, every panel ordered (fully observed genomics)."""
    from .config import config_for_version
    if not 100 <= n <= 200:
        raise ValueError("small-cohort mode expects 100 <= n <= 200")
    return config_for_version(version, n=n, seed=seed, cohort="hrd_brca", missingness_mode="none")
