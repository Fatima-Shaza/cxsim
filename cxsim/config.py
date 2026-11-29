"""Single configuration dataclass for the cxsim structural causal model (SCM).

Every number that enters a structural equation lives here. Conventions
---------------------------------------------------------------------
* ``b_<parent>_<child>`` fields are *slopes* (log-odds, log-mean ratio, ordinal-logit
  latent units, or g/dL, as stated in the comment). They are multiplied by
  ``effect_scale`` when the model is built, so the benchmark grid can shrink every
  causal effect at once. Two kinds of edge are deliberately **not** scaled:

  - the per-genotype integration probabilities (``p_integration``), which are
    defined directly by their target marginals, and
  - the treatment-era gates (``parpi_year`` / ``ici_year``), which are hard
    positivity constraints (probability exactly 0), not effect sizes.

* Intercepts and cut-points are **not** set by hand. They are solved by
  :func:`cxsim.scm.calibrate` on a large reference population so that the realised
  marginals hit the ``target_*`` values below, for any ``effect_scale``.
* ``# TODO verify`` marks a starting value that still needs to be checked against the
  literature or against the real Fudan / TCGA-CESC rows. The references given are the
  rationale for the *direction* and rough size of each effect, not a fitted estimate.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

HPV_LEVELS: tuple[str, ...] = ("16", "18", "Other_HR", "Negative")
HIST_LEVELS: tuple[str, ...] = ("SCC", "Adeno", "Other")
TRT_LEVELS: tuple[str, ...] = ("CCRT", "CCRT+PARPi", "CCRT+ICI")
TRT_SHORT: tuple[str, ...] = ("CCRT", "PARPi", "ICI")
FIGO_LABELS: dict[int, str] = {1: "IB3/IIA2", 2: "IIB", 3: "III", 4: "IVA"}

#: Columns produced by the targeted sequencing panel; NaN when ``Panel_Ordered == 0``.
GENOMIC_COLUMNS: tuple[str, ...] = (
    "BRCA1_2", "ATM", "RAD51C", "PALB2", "TP53", "PIK3CA", "KMT2D_decoy", "HRD_Score",
)
#: Low-frequency DNA-repair genes, scored separately ("rare-gene F1").
RARE_GENES: tuple[str, ...] = ("BRCA1_2", "ATM", "RAD51C", "PALB2")
#: HR-pathway genes whose alteration counts as HR deficiency under ``parpi_benefit_rule="hrd_or_gene"``.
HR_GENES: tuple[str, ...] = ("BRCA1_2", "ATM", "RAD51C", "PALB2")
MISSINGNESS_MODES: tuple[str, ...] = ("MCAR", "MAR", "MNAR", "none")
HRD_THRESHOLD: int = 42  # Myriad-style genomic-instability cut-off for HR deficiency

#: Frozen benchmark release. Results are only comparable across runs with the same version AND config hash.
BENCHMARK_VERSION: str = "v1"
#: ``SimConfig().structural_key()`` at the v1 freeze (tests fail if the defaults drift). Frozen 2026-11-29.
FROZEN_CONFIG_HASH: str = "d7feaefda1efd552"


@dataclass
class SimConfig:
    """All run options, exogenous distributions, targets and structural coefficients."""

    # ------------------------------------------------------------------ run options
    n: int = 4000
    seed: int = 1
    missingness_mode: str = "MNAR"          # MCAR | MAR | MNAR | none
    target_missing_rate: float = 0.40       # P(Panel_Ordered = 0); spec range 0.3-0.5
    effect_scale: float = 1.0               # multiplies every b_* slope
    simulate_survival: bool = False         # adds Time_to_Relapse / Event (+2 latents)
    include_hemoglobin: bool = True         # routine lab; gives a pure <-> edge in every mode
    parpi_benefit_rule: str = "hrd"         # "hrd": HRD>=42 only | "hrd_or_gene": HRD>=42 or any HR_GENES altered
    cohort: str = "fudan"                   # fudan | tcga_like | mechanism | hrd_brca
    calibration_n: int = 200_000            # reference population for solving intercepts
    calibration_seed: int = 20240601        # fixed: intercepts do not depend on the run seed
    assert_reversal: bool = True            # raise if naive and true ATE do not have opposite signs
    missing_rate_tolerance: float = 0.01    # realised P(Panel_Ordered=0) must be within +-1 pp

    # ---------------------------------------------------------- exogenous (root) laws
    u_access_mean: float = 0.0   # latent socio-economic access / frailty, N(mean, 1)
    age_mean: float = 50.0       # Chinese LACC cohorts: median age ~50. TODO verify against Fudan
    age_sd: float = 11.0         # TODO verify
    age_min: float = 22.0
    age_max: float = 85.0
    year_min: int = 2012
    year_max: int = 2023
    year_weight_slope: float = 0.03  # relative weight 1 + slope*(year-2012): referrals rise slowly. TODO verify

    # --------------------------------------------------------------- marginal targets
    # HPV genotype in invasive cervical cancer, China: HPV16 ~60%, HPV18 ~10%. (Chen 2015 meta-analysis;
    # de Sanjose 2010 Lancet Oncol.) HPV-negative ~5-8%. TODO verify
    target_hpv: tuple[float, float, float, float] = (0.60, 0.10, 0.23, 0.07)
    # Integration frequency by genotype: HPV18 almost always integrated, HPV16 ~70%
    # (Vinokurova 2008; TCGA-CESC 2017 Nature). HPV-negative tumours cannot integrate (exact 0).
    p_integration: tuple[float, float, float] = (0.70, 0.90, 0.60)  # (16, 18, Other_HR). TODO verify
    target_histology: tuple[float, float, float] = (0.82, 0.14, 0.04)  # SCC / Adeno / Other. TODO verify
    target_pik3ca: float = 0.28        # TCGA-CESC PIK3CA ~26-30%. TODO verify
    target_tp53: float = 0.065         # TP53 rare in HPV+ disease, ~5-8% overall. TODO verify
    p_brca1_2: float = 0.06            # somatic or germline BRCA1/2 alteration called by panel. TODO verify
    p_atm: float = 0.05                # TODO verify
    p_rad51c: float = 0.010            # rare (~1%). TODO verify
    p_palb2: float = 0.010             # rare (~1%); PALB2 is a BRCA2 partner in HR repair. TODO verify
    p_kmt2d_decoy: float = 0.10        # KMT2D mutated ~10-15% in CESC; here an independent decoy. TODO verify
    target_hrd_median: float = 25.0    # HRD scar score median. TODO verify
    hrd_nb_dispersion: float = 3.5     # negative-binomial size r (smaller = more skew). TODO verify
    hrd_max: int = 100
    target_figo: tuple[float, float, float, float] = (0.15, 0.40, 0.35, 0.10)  # IB3/IIA2, IIB, III, IVA. TODO verify
    target_parpi_share_eligible: float = 0.12   # P(PARPi | year >= 2018). synthetic, TODO verify
    target_ici_share_eligible: float = 0.30     # P(ICI | year >= 2021). synthetic, TODO verify
    target_response: float = 0.75     # 3-month complete response after CCRT ~70-80%. TODO verify
    hb_mean: float = 12.0             # baseline haemoglobin g/dL (intercept, not calibrated). TODO verify
    hb_sd: float = 1.4                # TODO verify

    # ------------------------------------------------------------------ eras
    parpi_year: int = 2018   # PARPi add-on probability is exactly 0 before this year
    ici_year: int = 2021     # ICI add-on probability is exactly 0 before this year
    temporal_test_year: int = 2021  # Diagnosis_Year >= this -> temporal test split

    # ---------------------------------------------------- structural slopes (scaled)
    # Age -> HPV_Genotype (multinomial log-odds per decade vs HPV16). Older women carry relatively
    # more non-16 and HPV-negative tumours (Arbyn 2014; Rodriguez-Carunchio 2015). TODO verify
    b_age_hpv18: float = 0.10
    b_age_hpvother: float = 0.15
    b_age_hpvneg: float = 0.35
    # HPV_Genotype -> Histology (multinomial log-odds vs SCC). HPV18 enriches adenocarcinoma
    # (Clifford 2003); HPV-negative tumours are enriched for gastric-type adeno / rare histology.
    b_hpv18_adeno: float = 1.6
    b_hpvneg_adeno: float = 1.4
    b_hpv18_other: float = 0.8
    b_hpvneg_other: float = 1.2
    # PIK3CA: helical-domain APOBEC mutations, more frequent in SCC than adeno (TCGA-CESC 2017).
    b_hpv16_pik3ca: float = 0.20      # WEAK edge (HPV_Genotype -> PIK3CA). TODO verify
    b_adeno_pik3ca: float = -0.55
    b_other_pik3ca: float = -0.30
    # TP53: mutated mainly in HPV-negative disease (E6 degrades p53 in HPV+).
    b_hpvneg_tp53: float = 2.8
    # HRD_Score negative-binomial log-mean ratios. Biallelic BRCA loss gives high scar scores
    # (Telli 2016), but these nodes are "any alteration called by the panel" (mono- and biallelic,
    # VUS included), so the average effect is much weaker. Benchmark-v1 values were TUNED FOR
    # DIFFICULTY: PC rare-gene F1 = 0.63 +- 0.16 at N=4000 (target 0.5-0.7), leaving room for the
    # brief's claimed +10-20% F1 gain. TODO verify against Fudan panel data.
    b_brca_hrd: float = 0.25
    b_atm_hrd: float = 0.15
    b_rad51c_hrd: float = 0.30
    b_palb2_hrd: float = 0.20
    b_integration_hrd: float = 0.08   # WEAK edge: integration-associated genomic instability. TODO verify
    # Latent access -> haemoglobin (g/dL per SD): nutrition / chronic blood loss / late presentation.
    b_u_hb: float = 0.85               # benchmark v1: all U_access slopes x1.4 vs. the first draft
    # FIGO_Stage proportional-odds latent (logit units; positive = higher stage).
    b_hpv18_figo: float = 0.45        # HPV18 / adeno present later (less cytology-detectable). TODO verify
    b_hpvneg_figo: float = 0.55
    b_adeno_figo: float = 0.45
    b_other_figo: float = 0.40
    b_u_figo: float = -1.00           # better access -> earlier detection
    # Panel_Ordered (log-odds). MAR terms use observed covariates only; MNAR adds U and true BRCA1_2.
    b_age_panel: float = -0.30        # per decade: younger patients tested more. TODO verify
    b_year_panel: float = 0.15        # per year: testing uptake rises (drives temporal drift)
    b_figo_panel: float = 0.35        # MAR only: per stage level
    b_u_panel: float = 1.10           # MNAR: access raises testing
    b_brca_panel: float = 1.50        # MNAR self-masking: unrecorded family history -> ordered
    # Treatment (multinomial log-odds vs CCRT). Confounding by indication: sicker (higher stage,
    # lower access/frailer) patients are steered to add-on trials / off-label add-ons.
    # U_access slopes were raised x1.4 for benchmark v1 so that, at effect_scale 0.5 and N=4000, the
    # naive-vs-true reversal holds in ~95% of seeds (was 60-80%) and the latent check passes ~85%.
    b_figo_parpi: float = 1.00        # per stage level
    b_u_parpi: float = -1.55
    b_age_parpi: float = -0.25        # per decade: younger, fitter patients offered add-on trials. TODO verify
    b_hrdobs_parpi: float = 2.50      # observed HRD >= 42 (requires Panel_Ordered = 1)
    b_figo_ici: float = 1.10
    b_u_ici: float = -1.25
    b_age_ici: float = -0.25          # per decade. TODO verify
    # Response (log-odds of 3-month complete response).
    b_parpi_hrdhigh: float = 0.90     # TRUE PARPi effect when HR-deficient (spec), 0 otherwise
    b_ici_base: float = 0.20          # TRUE ICI effect when HPV_Integration = 0 (spec)
    b_ici_integration_extra: float = 0.30  # +0.3 -> 0.5 total when integrated (spec)
    b_figo_resp: float = -0.75        # per stage level (strong prognostic factor)
    b_hrd_resp: float = -0.15         # per 10 HRD points: genomic-instability aggressiveness. TODO verify sign
    b_pik3ca_resp: float = -0.40      # PIK3CA linked to radio-resistance (Wright 2013). TODO verify
    b_adeno_resp: float = -0.50       # adeno less radiosensitive. TODO verify
    b_other_resp: float = -0.40
    b_age_resp: float = -0.05         # WEAK edge, per decade. TODO verify
    b_u_resp: float = 0.85            # access / frailty -> treatment completion
    b_integration_resp: float = -0.40  # integration -> poorer response (Vernon 1997). TODO verify
    b_hb_resp: float = 0.25           # per g/dL: anaemia -> tumour hypoxia -> radio-resistance
    # Survival (optional). log-hazard = h0 - surv_kappa * (Response linear predictor without intercept)
    weibull_shape: float = 1.2
    surv_kappa: float = 0.8
    weibull_h0: float = -4.6          # starting value only; re-solved by calibrate() to hit target_rfs_36m
    target_rfs_36m: float = 0.65      # 3-year relapse-free survival after CCRT for LACC ~60-70%. TODO verify
    study_end_year: float = 2025.0    # administrative censoring date
    target_median_followup: float = 36.0  # months; dropout rate solved to hit this

    # --------------------------------------------------- weak / rare bookkeeping
    weak_edges: tuple[tuple[str, str], ...] = (
        ("HPV_Integration", "HRD_Score"),
        ("HPV_Genotype", "PIK3CA"),
        ("Age", "Response"),
    )

    # ------------------------------------------------------------- shift options
    ood_fraction: float = 0.02               # share of rare-profile rows in the mechanism-shift cohort
    mechanism_pik3ca_multiplier: float = 3.0  # PIK3CA -> Response effect multiplied in the OOD cohort

    # ---------------------------------------------------------------- helpers
    def scaled(self, name: str) -> float:
        """Return slope ``name`` multiplied by ``effect_scale``."""
        return float(getattr(self, name)) * self.effect_scale

    def validate(self) -> None:
        if self.missingness_mode not in MISSINGNESS_MODES:
            raise ValueError(f"missingness_mode must be one of {MISSINGNESS_MODES}")
        if self.missingness_mode != "none" and not (0.0 < self.target_missing_rate < 1.0):
            raise ValueError("target_missing_rate must be in (0, 1)")
        if self.parpi_benefit_rule not in ("hrd", "hrd_or_gene"):
            raise ValueError("parpi_benefit_rule must be 'hrd' or 'hrd_or_gene'")
        for name in ("target_hpv", "target_histology", "target_figo"):
            if abs(sum(getattr(self, name)) - 1) > 1e-9:
                raise ValueError(f"{name} must sum to 1")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def structural_key(self) -> str:
        """Hash of everything except run-level fields; used to cache calibration."""
        d = self.to_dict()
        for k in ("n", "seed", "assert_reversal"):
            d.pop(k)
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def replace(self, **kw: Any) -> "SimConfig":
        return dataclasses.replace(self, **kw)


def tcga_like_overrides() -> dict[str, Any]:
    """Exogenous shifts for the Western-like external cohort (TCGA-CESC / MSK-IMPACT flavour).

    Only root distributions, genotype/histology intercepts (via new targets) and the ordering
    policy change; every structural slope, cut-point and the Response/Treatment intercepts are
    held at their Fudan values, so the cohort tests transportability.
    """
    return dict(
        cohort="tcga_like",
        target_hpv=(0.62, 0.18, 0.12, 0.08),   # HPV18 15-20%, fewer other HR types. TODO verify
        target_histology=(0.76, 0.20, 0.04),   # adeno ~20%. TODO verify
        age_mean=53.0, age_sd=13.0,            # older per spec. TODO verify
        u_access_mean=0.30,                    # different access distribution
        target_missing_rate=0.10,              # panels ordered for ~90%
    )
