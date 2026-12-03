"""Benchmark-v2 node specifications (see :class:`cxsim.config.SimConfigV2`).

v2 keeps every v1 node and mechanism (HPV, somatic genes, HRD, the panel MNAR mechanism, the
latent ``U_access``, the PARPi/ICI era gates) and adds the routine LACC work-up and treatment
delivery. Sampling, calibration and potential outcomes reuse :mod:`cxsim.scm`.

Tiers: ``L`` latent | ``0`` Age, Year | ``1`` HPV | ``2`` tumour biology | ``3`` baseline work-up and
test-ordered indicators | ``4`` Treatment | ``5`` delivery | ``6`` outcome.

Delivery nodes (tier 5) have no Treatment parent, so ``do(Treatment)`` leaves them unchanged and the
potential outcomes computed by :func:`cxsim.scm.potential_outcomes` are exact.
"""
from __future__ import annotations

import numpy as np
from scipy import special

from . import missingness
from .config import HIST_LEVELS, HPV_LEVELS, SimConfig, TRT_LEVELS

#: FIGO 2018 code -> prognostic severity used in linear predictors (code 0 unused).
FIGO_SEVERITY = np.array([np.nan, 0.0, 0.25, 1.0, 2.0, 2.0, 1.5, 2.5, 3.0])
SEV_CENTER = 1.5


def figo_severity(pa) -> np.ndarray:
    return FIGO_SEVERITY[np.asarray(pa["FIGO_Stage"]).astype(int)] - SEV_CENTER


def build_nodes_v2(cfg: SimConfig, mechanism: str | None = None) -> list:
    from .scm import ARM_ICI, ARM_PARPI, HRD_THRESHOLD, NodeSpec, Term, _dec, _eq, _hr_deficient

    s = cfg.scaled
    nodes: list[NodeSpec] = []
    age10 = _dec("Age", 50.0, 10.0)
    size5 = _dec("Tumor_Size_cm", 5.0, 1.0)

    nodes.append(NodeSpec("U_access", "L", "normal_root", (), latent=True,
                          description="latent socio-economic access / frailty, N(mu,1); dropped from observed data"))
    nodes.append(NodeSpec("Age", "0", "age_root", (), description="age at diagnosis (years)"))
    nodes.append(NodeSpec("Diagnosis_Year", "0", "year_root", (), description="calendar year of diagnosis"))

    # ---------------------------------------------------------------- tier 1: HPV (as v1)
    nodes.append(NodeSpec("HPV_Genotype", "1", "multinomial", ("Age",), levels=HPV_LEVELS, terms=[
        Term("age_dec->18", ("Age",), s("b_age_hpv18"), age10, 1, "multinomial log-odds vs HPV16 per decade"),
        Term("age_dec->Other_HR", ("Age",), s("b_age_hpvother"), age10, 2, "multinomial log-odds vs HPV16 per decade"),
        Term("age_dec->Negative", ("Age",), s("b_age_hpvneg"), age10, 3, "multinomial log-odds vs HPV16 per decade"),
    ], description="dominant HR-HPV genotype (single categorical node)"))
    p16i, p18i, poi = cfg.p_integration
    nodes.append(NodeSpec("HPV_Integration", "1", "bernoulli", ("HPV_Genotype",), terms=[
        Term("HPV18", ("HPV_Genotype",), special.logit(p18i) - special.logit(p16i), _eq("HPV_Genotype", 1)),
        Term("Other_HR", ("HPV_Genotype",), special.logit(poi) - special.logit(p16i), _eq("HPV_Genotype", 2)),
        Term("Negative_gate", ("HPV_Genotype",), -np.inf, _eq("HPV_Genotype", 3), unit="gate",
             rationale="no virus -> no integration (probability exactly 0)"),
    ]))

    # ---------------------------------------------------------------- tier 2: tumour biology
    nodes.append(NodeSpec("Histology", "2", "multinomial", ("HPV_Genotype",), levels=HIST_LEVELS, terms=[
        Term("HPV18->Adeno", ("HPV_Genotype",), s("b_hpv18_adeno"), _eq("HPV_Genotype", 1), 1),
        Term("Neg->Adeno", ("HPV_Genotype",), s("b_hpvneg_adeno"), _eq("HPV_Genotype", 3), 1),
        Term("HPV18->Other", ("HPV_Genotype",), s("b_hpv18_other"), _eq("HPV_Genotype", 1), 2),
        Term("Neg->Other", ("HPV_Genotype",), s("b_hpvneg_other"), _eq("HPV_Genotype", 3), 2),
    ]))
    nodes.append(NodeSpec("p16_IHC", "2", "bernoulli", ("HPV_Genotype",), terms=[
        Term("HPVneg", ("HPV_Genotype",), special.logit(cfg.p_p16_hpvneg) - special.logit(cfg.p_p16_hpvpos),
             _eq("HPV_Genotype", 3), rationale="near-deterministic surrogate of HR-HPV (E7 -> p16 overexpression)"),
    ], description="p16 block-positive on IHC (routine, always observed)"))
    nodes.append(NodeSpec("PIK3CA", "2", "bernoulli", ("HPV_Genotype", "Histology"), terms=[
        Term("HPV16", ("HPV_Genotype",), s("b_hpv16_pik3ca"), _eq("HPV_Genotype", 0)),
        Term("Adeno", ("Histology",), s("b_adeno_pik3ca"), _eq("Histology", 1)),
        Term("OtherHist", ("Histology",), s("b_other_pik3ca"), _eq("Histology", 2)),
    ]))
    nodes.append(NodeSpec("TP53", "2", "bernoulli", ("HPV_Genotype",), terms=[
        Term("HPVneg", ("HPV_Genotype",), s("b_hpvneg_tp53"), _eq("HPV_Genotype", 3)),
    ]))
    for g in ("BRCA1_2", "ATM", "RAD51C", "PALB2", "KMT2D_decoy"):
        nodes.append(NodeSpec(g, "2", "bernoulli", (), description="root: no parents"))
    nodes.append(NodeSpec("HRD_Score", "2", "negbin", ("BRCA1_2", "ATM", "RAD51C", "PALB2", "HPV_Integration"), terms=[
        Term("BRCA1_2", ("BRCA1_2",), s("b_brca_hrd"), lambda pa: pa["BRCA1_2"], unit="log-mean ratio"),
        Term("ATM", ("ATM",), s("b_atm_hrd"), lambda pa: pa["ATM"], unit="log-mean ratio"),
        Term("RAD51C", ("RAD51C",), s("b_rad51c_hrd"), lambda pa: pa["RAD51C"], unit="log-mean ratio"),
        Term("PALB2", ("PALB2",), s("b_palb2_hrd"), lambda pa: pa["PALB2"], unit="log-mean ratio"),
        Term("Integration", ("HPV_Integration",), s("b_integration_hrd"), lambda pa: pa["HPV_Integration"],
             unit="log-mean ratio"),
    ]))
    nodes.append(NodeSpec("PD_L1_CPS", "2", "ordinal", ("HPV_Genotype", "Histology"), levels=(0, 1, 2), terms=[
        Term("Adeno", ("Histology",), s("b_adeno_pdl1"), _eq("Histology", 1), unit="ordinal logit"),
        Term("OtherHist", ("Histology",), s("b_other_pdl1"), _eq("Histology", 2), unit="ordinal logit"),
        Term("HPVneg", ("HPV_Genotype",), s("b_hpvneg_pdl1"), _eq("HPV_Genotype", 3), unit="ordinal logit"),
    ], description="PD-L1 combined positive score band: 0 = CPS<1, 1 = 1-9, 2 = >=10 (masked unless PDL1_Ordered)"))

    # ---------------------------------------------------------------- tier 3: baseline work-up
    if cfg.include_hemoglobin:
        nodes.append(NodeSpec("Hemoglobin", "3", "gaussian", ("U_access",), terms=[
            Term("U_access", ("U_access",), s("b_u_hb"), lambda pa: pa["U_access"], unit="g/dL per SD"),
        ], description="baseline haemoglobin (g/dL), routine lab"))
    nodes.append(NodeSpec("Tumor_Size_cm", "3", "lognormal", ("Histology", "U_access"), terms=[
        Term("Adeno", ("Histology",), s("b_adeno_size"), _eq("Histology", 1), unit="log-cm"),
        Term("U_access", ("U_access",), s("b_u_size"), lambda pa: pa["U_access"], unit="log-cm"),
    ], description="maximal tumour diameter on MRI (cm)"))
    nodes.append(NodeSpec("Node_Status", "3", "ordinal", ("Tumor_Size_cm", "Histology"), levels=(0, 1, 2), terms=[
        Term("size_cm", ("Tumor_Size_cm",), s("b_size_node"), size5, unit="ordinal logit"),
        Term("Adeno", ("Histology",), s("b_adeno_node"), _eq("Histology", 1), unit="ordinal logit"),
    ], description="nodal status on MRI/PET-CT: 0 none, 1 pelvic, 2 para-aortic"))

    def node_is(level):
        return lambda pa: (pa["Node_Status"] == level).astype(float)

    nodes.append(NodeSpec("FIGO_Stage", "3", "figo2018",
                          ("Tumor_Size_cm", "Node_Status", "HPV_Genotype", "Histology", "U_access"),
                          levels=tuple(range(1, 9)), terms=[
        # category None: linear predictor of the local-extent (T) proportional-odds latent
        Term("size_cm", ("Tumor_Size_cm",), s("b_size_t"), size5, unit="ordinal logit (T extent)",
             rationale="also drives IB3 vs IIA2 within T1b3/T2a2"),
        Term("HPV18", ("HPV_Genotype",), s("b_hpv18_t"), _eq("HPV_Genotype", 1), unit="ordinal logit (T extent)"),
        Term("HPVneg", ("HPV_Genotype",), s("b_hpvneg_t"), _eq("HPV_Genotype", 3), unit="ordinal logit (T extent)"),
        Term("Adeno", ("Histology",), s("b_adeno_t"), _eq("Histology", 1), unit="ordinal logit (T extent)"),
        Term("OtherHist", ("Histology",), s("b_other_t"), _eq("Histology", 2), unit="ordinal logit (T extent)"),
        Term("U_access", ("U_access",), s("b_u_t"), lambda pa: pa["U_access"], unit="ordinal logit (T extent)"),
        # category "rule": deterministic FIGO 2018 composition (not part of the linear predictor)
        Term("pelvic nodes -> IIIC1 (unless IVA)", ("Node_Status",), 1.0, node_is(1), "rule",
             "deterministic FIGO 2018 rule"),
        Term("para-aortic nodes -> IIIC2 (unless IVA)", ("Node_Status",), 1.0, node_is(2), "rule",
             "deterministic FIGO 2018 rule"),
        Term("<=4 cm & N0 -> not IB3/IIA2", ("Tumor_Size_cm", "Node_Status"), 1.0,
             lambda pa: ((pa["Tumor_Size_cm"] <= 4.0) & (pa["Node_Status"] == 0)).astype(float), "rule",
             "deterministic scope rule (IB2/IIA1 are not locally advanced)"),
    ], description="FIGO 2018 stage: 1 IB3, 2 IIA2, 3 IIB, 4 IIIA, 5 IIIB, 6 IIIC1, 7 IIIC2, 8 IVA"))
    nodes.append(NodeSpec("SCC_Ag", "3", "lognormal", ("Histology", "Tumor_Size_cm", "Node_Status", "FIGO_Stage"),
                          terms=[
        Term("Adeno", ("Histology",), s("b_adeno_scc"), _eq("Histology", 1), unit="log-ratio"),
        Term("OtherHist", ("Histology",), s("b_other_scc"), _eq("Histology", 2), unit="log-ratio"),
        Term("size_cm", ("Tumor_Size_cm",), s("b_size_scc"), size5, unit="log-ratio"),
        Term("nodes", ("Node_Status",), s("b_node_scc"), lambda pa: pa["Node_Status"], unit="log-ratio"),
        Term("FIGO severity", ("FIGO_Stage",), s("b_figosev_scc"), figo_severity, unit="log-ratio"),
    ], description="pre-treatment serum SCC-Ag (ng/mL); reference cut-off 1.5"))
    nodes.append(NodeSpec("CA125", "3", "lognormal", ("Histology", "Tumor_Size_cm", "Node_Status"), terms=[
        Term("Adeno", ("Histology",), s("b_adeno_ca125"), _eq("Histology", 1), unit="log-ratio"),
        Term("size_cm", ("Tumor_Size_cm",), s("b_size_ca125"), size5, unit="log-ratio"),
        Term("nodes", ("Node_Status",), s("b_node_ca125"), lambda pa: pa["Node_Status"], unit="log-ratio"),
    ], description="pre-treatment serum CA-125 (U/mL); reference cut-off 35"))
    nodes.append(missingness.panel_node(cfg, NodeSpec, Term))
    nodes.append(missingness.pdl1_node(cfg, NodeSpec, Term))

    # ---------------------------------------------------------------- tier 4: treatment decision
    hr_par, hr_fn = _hr_deficient(cfg.parpi_benefit_rule)
    nodes.append(NodeSpec("Treatment", "4", "treatment",
                          ("FIGO_Stage", "Age", "Diagnosis_Year", "U_access", "HRD_Score", "Panel_Ordered",
                           "PD_L1_CPS", "PDL1_Ordered"),
                          levels=TRT_LEVELS, terms=[
        Term("PARPi_era_gate", ("Diagnosis_Year",), -np.inf,
             lambda pa: (pa["Diagnosis_Year"] < cfg.parpi_year), 1, "gate",
             f"PARPi unavailable before {cfg.parpi_year}: probability exactly 0 (hypothetical trial-only arm)"),
        Term("FIGO severity", ("FIGO_Stage",), s("b_figo_parpi"), figo_severity, 1),
        Term("U_access", ("U_access",), s("b_u_parpi"), lambda pa: pa["U_access"], 1),
        Term("age_dec", ("Age",), s("b_age_parpi"), age10, 1),
        Term("observed_HRD>=42", ("Panel_Ordered", "HRD_Score"), s("b_hrdobs_parpi"),
             lambda pa: (pa["Panel_Ordered"] == 1) & (pa["HRD_Score"] >= HRD_THRESHOLD), 1,
             rationale="HRD only influences the choice when the panel was ordered"),
        Term("ICI_era_gate", ("Diagnosis_Year",), -np.inf,
             lambda pa: (pa["Diagnosis_Year"] < cfg.ici_year), 2, "gate",
             f"ICI unavailable before {cfg.ici_year}: probability exactly 0"),
        Term("FIGO severity", ("FIGO_Stage",), s("b_figo_ici"), figo_severity, 2),
        Term("U_access", ("U_access",), s("b_u_ici"), lambda pa: pa["U_access"], 2),
        Term("age_dec", ("Age",), s("b_age_ici"), age10, 2),
        Term("observed_CPS>=1", ("PDL1_Ordered", "PD_L1_CPS"), s("b_pdl1obs_ici"),
             lambda pa: (pa["PDL1_Ordered"] == 1) & (pa["PD_L1_CPS"] >= 1), 2,
             rationale="PD-L1 only influences the choice when it was tested"),
    ]))

    # ---------------------------------------------------------------- tier 5: treatment delivery
    hb_par = ("Hemoglobin",) if cfg.include_hemoglobin else ()
    hb12 = _dec("Hemoglobin", 12.0, 1.0)
    nodes.append(NodeSpec("Brachytherapy", "5", "bernoulli", ("Diagnosis_Year", "U_access"), terms=[
        Term("U_access", ("U_access",), s("b_u_brachy"), lambda pa: pa["U_access"]),
        Term("year", ("Diagnosis_Year",), s("b_year_brachy"), lambda pa: pa["Diagnosis_Year"] - 2017.5),
    ], description="brachytherapy boost delivered"))
    cis_terms = [Term("U_access", ("U_access",), s("b_u_cis"), lambda pa: pa["U_access"], unit="logit per cycle"),
                 Term("age_dec", ("Age",), s("b_age_cis"), age10, unit="logit per cycle")]
    ott_terms = [Term("U_access", ("U_access",), s("b_u_ott"), lambda pa: pa["U_access"]),
                 Term("age_dec", ("Age",), s("b_age_ott"), age10)]
    if cfg.include_hemoglobin:
        cis_terms.append(Term("Hb-12", ("Hemoglobin",), s("b_hb_cis"), hb12, unit="logit per cycle"))
        ott_terms.append(Term("Hb-12", ("Hemoglobin",), s("b_hb_ott"), hb12))
    nodes.append(NodeSpec("Cisplatin_Cycles", "5", "binomial6", ("Age", "U_access") + hb_par, terms=cis_terms,
                          description="weekly cisplatin cycles received (0-6), Binomial(6, p)"))
    nodes.append(NodeSpec("OTT_over_56d", "5", "bernoulli", ("Age", "U_access") + hb_par, terms=ott_terms,
                          description="overall radiotherapy treatment time > 56 days"))

    # ---------------------------------------------------------------- tier 6: outcome
    pik = s("b_pik3ca_resp") * (cfg.mechanism_pik3ca_multiplier if mechanism == "pik3ca" else 1.0)
    resp_terms = [
        Term("PARPi x HR-deficient", ("Treatment",) + hr_par, s("b_parpi_hrdhigh"),
             lambda pa: (pa["Treatment"] == ARM_PARPI) & hr_fn(pa), rationale="true heterogeneous PARPi effect"),
        Term("ICI", ("Treatment",), s("b_ici_base"), _eq("Treatment", ARM_ICI)),
        Term("ICI x CPS>=1", ("Treatment", "PD_L1_CPS"), s("b_ici_cps1"),
             lambda pa: (pa["Treatment"] == ARM_ICI) & (pa["PD_L1_CPS"] >= 1),
             rationale="main ICI effect modifier (true PD-L1, tested or not)"),
        Term("ICI x CPS>=10", ("Treatment", "PD_L1_CPS"), s("b_ici_cps10"),
             lambda pa: (pa["Treatment"] == ARM_ICI) & (pa["PD_L1_CPS"] >= 2)),
        Term("ICI x Integration", ("Treatment", "HPV_Integration"), s("b_ici_integration_extra"),
             lambda pa: (pa["Treatment"] == ARM_ICI) * pa["HPV_Integration"]),
        Term("FIGO severity", ("FIGO_Stage",), s("b_figosev_resp"), lambda pa: figo_severity(pa) + SEV_CENTER - 1.0),
        Term("para-aortic", ("Node_Status",), s("b_pa_node_resp"), node_is(2)),
        Term("size_cm", ("Tumor_Size_cm",), s("b_size_resp"), size5),
        Term("log SCC-Ag", ("SCC_Ag",), s("b_scc_resp"), lambda pa: np.log(pa["SCC_Ag"]) - np.log(4.0)),
        Term("HRD/10", ("HRD_Score",), s("b_hrd_resp"), _dec("HRD_Score", 25.0, 10.0)),
        Term("PIK3CA", ("PIK3CA",), pik, lambda pa: pa["PIK3CA"]),
        Term("Adeno", ("Histology",), s("b_adeno_resp"), _eq("Histology", 1)),
        Term("OtherHist", ("Histology",), s("b_other_resp"), _eq("Histology", 2)),
        Term("age_dec", ("Age",), s("b_age_resp"), age10),
        Term("U_access", ("U_access",), s("b_u_resp"), lambda pa: pa["U_access"]),
        Term("Integration", ("HPV_Integration",), s("b_integration_resp"), lambda pa: pa["HPV_Integration"]),
        Term("Brachytherapy", ("Brachytherapy",), s("b_brachy_resp"), lambda pa: pa["Brachytherapy"]),
        Term("OTT>56d", ("OTT_over_56d",), s("b_ott_resp"), lambda pa: pa["OTT_over_56d"]),
        Term("cisplatin cycles-5", ("Cisplatin_Cycles",), s("b_cis_resp"), _dec("Cisplatin_Cycles", 5.0, 1.0)),
    ]
    if cfg.include_hemoglobin:
        resp_terms.append(Term("Hb-12", ("Hemoglobin",), s("b_hb_resp"), hb12))
    resp_parents = tuple(dict.fromkeys(p for t in resp_terms for p in t.parents))
    nodes.append(NodeSpec("Response", "6", "bernoulli", resp_parents, terms=resp_terms,
                          description="complete response at 3 months"))
    if cfg.simulate_survival:
        haz_terms = [Term(t.name, t.parents, -cfg.surv_kappa * t.coef, t.fn, unit="log-hazard")
                     for t in resp_terms]
        nodes.append(NodeSpec("T_relapse", "6", "weibull", resp_parents, terms=haz_terms, latent=True,
                              description="latent true time to relapse (months)"))
        nodes.append(NodeSpec("C_censor", "6", "censor", ("Diagnosis_Year",), latent=True,
                              description="latent censoring time: administrative + dropout"))
        nodes.append(NodeSpec("Time_to_Relapse", "6", "min_time", ("T_relapse", "C_censor")))
        nodes.append(NodeSpec("Event", "6", "event", ("T_relapse", "C_censor")))
    return nodes
