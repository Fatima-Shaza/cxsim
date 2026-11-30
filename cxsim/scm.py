"""Structural causal model: node specifications, sampling, calibration, potential outcomes.

Design
------
Each node is a :class:`NodeSpec` with a declared parent tuple and a list of
:class:`Term` objects. Every term is ``coef * fn(pa)`` where ``pa`` is a dict that holds
**only the declared parents** (:class:`ParentView`). A term that reads any other column
raises ``KeyError``. This guarantees that the ground-truth graph files, which are built
from the same ``parents`` tuples, agree with the code that generates the data.

Exogenous noise is drawn node by node in tier order from the single
``numpy.random.Generator`` that the caller passes in. Binary and categorical nodes use
one uniform per patient (inverse-CDF sampling), so potential outcomes can reuse the
Response uniform (common random numbers).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
from scipy import optimize, special, stats

from . import missingness
from .config import HR_GENES, HRD_THRESHOLD, HPV_LEVELS, HIST_LEVELS, TRT_LEVELS, SimConfig

LATENT_NODES: tuple[str, ...] = ("U_access", "T_relapse", "C_censor")
ARM_CCRT, ARM_PARPI, ARM_ICI = 0, 1, 2


class ParentView(dict):
    """dict that raises a clear error when a structural equation reads a non-parent."""

    def __init__(self, node: str, data: Mapping[str, np.ndarray], parents: tuple[str, ...]):
        super().__init__({p: data[p] for p in parents})
        self.node = node

    def __missing__(self, key: str):  # pragma: no cover - only hit by a coding error
        raise KeyError(f"structural equation of {self.node!r} read {key!r}, which is not a declared parent")


@dataclass
class Term:
    """One additive component ``coef * fn(pa)`` of a node's linear predictor.

    ``coef = -inf`` marks a hard gate: rows where ``fn != 0`` get probability exactly 0.
    """

    name: str
    parents: tuple[str, ...]
    coef: float
    fn: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    category: int | None = None
    unit: str = "log-odds"
    rationale: str = ""

    def value(self, pa: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.asarray(self.fn(pa), dtype=float)


@dataclass
class NodeSpec:
    name: str
    tier: str  # "L", "0", "1", "2", "3"
    kind: str
    parents: tuple[str, ...]
    terms: list[Term] = field(default_factory=list)
    levels: tuple | None = None
    latent: bool = False
    description: str = ""


# ----------------------------------------------------------------------------- helpers
def _eq(col: str, level: int) -> Callable:
    return lambda pa: (pa[col] == level).astype(float)


def _dec(col: str, center: float, scale: float) -> Callable:
    return lambda pa: (pa[col] - center) / scale


def _hr_deficient(rule: str) -> tuple[tuple[str, ...], Callable]:
    if rule == "hrd":
        return ("HRD_Score",), lambda pa: (pa["HRD_Score"] >= HRD_THRESHOLD)
    parents = ("HRD_Score",) + HR_GENES
    return parents, lambda pa: (pa["HRD_Score"] >= HRD_THRESHOLD) | np.any([pa[g] == 1 for g in HR_GENES], axis=0)


def linear_predictor(spec: NodeSpec, pa: Mapping[str, np.ndarray], n: int, category: int | None = None) -> np.ndarray:
    lp = np.zeros(n)
    blocked = np.zeros(n, dtype=bool)
    for t in spec.terms:
        if t.category != category:
            continue
        v = t.value(pa)
        if np.isinf(t.coef):
            blocked |= v != 0
        else:
            lp += t.coef * v
    lp[blocked] = -np.inf
    return lp


# ----------------------------------------------------------------------- node builder
def build_nodes(cfg: SimConfig, mechanism: str | None = None) -> list[NodeSpec]:
    """Return the node list in generation (tier) order.

    ``mechanism="pik3ca"`` multiplies the PIK3CA -> Response (and hazard) slope by
    ``cfg.mechanism_pik3ca_multiplier``: the single mechanism change of the OOD cohort.
    Benchmark-v2 configs (:class:`cxsim.config.SimConfigV2`) are built by :mod:`cxsim.scm_v2`.
    """
    if cfg.version == "v2":
        from .scm_v2 import build_nodes_v2
        return build_nodes_v2(cfg, mechanism)
    s = cfg.scaled
    nodes: list[NodeSpec] = []
    age10 = _dec("Age", 50.0, 10.0)

    nodes.append(NodeSpec("U_access", "L", "normal_root", (), latent=True,
                          description="latent socio-economic access / frailty, N(mu,1); dropped from observed data"))
    nodes.append(NodeSpec("Age", "0", "age_root", (), description="age at diagnosis (years)"))
    nodes.append(NodeSpec("Diagnosis_Year", "0", "year_root", (), description="calendar year of diagnosis"))

    nodes.append(NodeSpec("HPV_Genotype", "1", "multinomial", ("Age",), levels=HPV_LEVELS, terms=[
        Term("age_dec->18", ("Age",), s("b_age_hpv18"), age10, 1, "multinomial log-odds vs HPV16 per decade"),
        Term("age_dec->Other_HR", ("Age",), s("b_age_hpvother"), age10, 2, "multinomial log-odds vs HPV16 per decade"),
        Term("age_dec->Negative", ("Age",), s("b_age_hpvneg"), age10, 3, "multinomial log-odds vs HPV16 per decade"),
    ], description="dominant HR-HPV genotype (single categorical node)"))

    p16, p18, po = cfg.p_integration
    nodes.append(NodeSpec("HPV_Integration", "1", "bernoulli", ("HPV_Genotype",), terms=[
        Term("HPV18", ("HPV_Genotype",), special.logit(p18) - special.logit(p16), _eq("HPV_Genotype", 1)),
        Term("Other_HR", ("HPV_Genotype",), special.logit(po) - special.logit(p16), _eq("HPV_Genotype", 2)),
        Term("Negative_gate", ("HPV_Genotype",), -np.inf, _eq("HPV_Genotype", 3), unit="gate",
             rationale="no virus -> no integration (probability exactly 0)"),
    ]))

    nodes.append(NodeSpec("Histology", "2", "multinomial", ("HPV_Genotype",), levels=HIST_LEVELS, terms=[
        Term("HPV18->Adeno", ("HPV_Genotype",), s("b_hpv18_adeno"), _eq("HPV_Genotype", 1), 1),
        Term("Neg->Adeno", ("HPV_Genotype",), s("b_hpvneg_adeno"), _eq("HPV_Genotype", 3), 1),
        Term("HPV18->Other", ("HPV_Genotype",), s("b_hpv18_other"), _eq("HPV_Genotype", 1), 2),
        Term("Neg->Other", ("HPV_Genotype",), s("b_hpvneg_other"), _eq("HPV_Genotype", 3), 2),
    ]))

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

    if cfg.include_hemoglobin:
        nodes.append(NodeSpec("Hemoglobin", "3", "gaussian", ("U_access",), terms=[
            Term("U_access", ("U_access",), s("b_u_hb"), lambda pa: pa["U_access"], unit="g/dL per SD"),
        ], description="baseline haemoglobin (g/dL), routine lab"))

    nodes.append(NodeSpec("FIGO_Stage", "3", "ordinal", ("HPV_Genotype", "Histology", "U_access"), levels=(1, 2, 3, 4), terms=[
        Term("HPV18", ("HPV_Genotype",), s("b_hpv18_figo"), _eq("HPV_Genotype", 1), unit="ordinal logit"),
        Term("HPVneg", ("HPV_Genotype",), s("b_hpvneg_figo"), _eq("HPV_Genotype", 3), unit="ordinal logit"),
        Term("Adeno", ("Histology",), s("b_adeno_figo"), _eq("Histology", 1), unit="ordinal logit"),
        Term("OtherHist", ("Histology",), s("b_other_figo"), _eq("Histology", 2), unit="ordinal logit"),
        Term("U_access", ("U_access",), s("b_u_figo"), lambda pa: pa["U_access"], unit="ordinal logit"),
    ]))

    nodes.append(missingness.panel_node(cfg, NodeSpec, Term))

    hr_par, hr_fn = _hr_deficient(cfg.parpi_benefit_rule)
    nodes.append(NodeSpec("Treatment", "3", "treatment",
                          ("FIGO_Stage", "Age", "Diagnosis_Year", "U_access", "HRD_Score", "Panel_Ordered"),
                          levels=TRT_LEVELS, terms=[
        Term("PARPi_era_gate", ("Diagnosis_Year",), -np.inf,
             lambda pa: (pa["Diagnosis_Year"] < cfg.parpi_year), 1, "gate",
             f"PARPi unavailable before {cfg.parpi_year}: probability exactly 0"),
        Term("FIGO", ("FIGO_Stage",), s("b_figo_parpi"), _dec("FIGO_Stage", 2.5, 1.0), 1),
        Term("U_access", ("U_access",), s("b_u_parpi"), lambda pa: pa["U_access"], 1),
        Term("age_dec", ("Age",), s("b_age_parpi"), age10, 1),
        Term("observed_HRD>=42", ("Panel_Ordered", "HRD_Score"), s("b_hrdobs_parpi"),
             lambda pa: (pa["Panel_Ordered"] == 1) & (pa["HRD_Score"] >= HRD_THRESHOLD), 1,
             rationale="HRD only influences the choice when the panel was ordered"),
        Term("ICI_era_gate", ("Diagnosis_Year",), -np.inf,
             lambda pa: (pa["Diagnosis_Year"] < cfg.ici_year), 2, "gate",
             f"ICI unavailable before {cfg.ici_year}: probability exactly 0"),
        Term("FIGO", ("FIGO_Stage",), s("b_figo_ici"), _dec("FIGO_Stage", 2.5, 1.0), 2),
        Term("U_access", ("U_access",), s("b_u_ici"), lambda pa: pa["U_access"], 2),
        Term("age_dec", ("Age",), s("b_age_ici"), age10, 2),
    ]))

    pik = s("b_pik3ca_resp") * (cfg.mechanism_pik3ca_multiplier if mechanism == "pik3ca" else 1.0)
    resp_terms = [
        Term("PARPi x HR-deficient", ("Treatment",) + hr_par, s("b_parpi_hrdhigh"),
             lambda pa: (pa["Treatment"] == ARM_PARPI) & hr_fn(pa), rationale="true heterogeneous PARPi effect"),
        Term("ICI", ("Treatment",), s("b_ici_base"), _eq("Treatment", ARM_ICI)),
        Term("ICI x Integration", ("Treatment", "HPV_Integration"), s("b_ici_integration_extra"),
             lambda pa: (pa["Treatment"] == ARM_ICI) * pa["HPV_Integration"]),
        Term("FIGO", ("FIGO_Stage",), s("b_figo_resp"), _dec("FIGO_Stage", 1.0, 1.0)),
        Term("HRD/10", ("HRD_Score",), s("b_hrd_resp"), _dec("HRD_Score", 25.0, 10.0)),
        Term("PIK3CA", ("PIK3CA",), pik, lambda pa: pa["PIK3CA"]),
        Term("Adeno", ("Histology",), s("b_adeno_resp"), _eq("Histology", 1)),
        Term("OtherHist", ("Histology",), s("b_other_resp"), _eq("Histology", 2)),
        Term("age_dec", ("Age",), s("b_age_resp"), age10),
        Term("U_access", ("U_access",), s("b_u_resp"), lambda pa: pa["U_access"]),
        Term("Integration", ("HPV_Integration",), s("b_integration_resp"), lambda pa: pa["HPV_Integration"]),
    ]
    if cfg.include_hemoglobin:
        resp_terms.append(Term("Hb-12", ("Hemoglobin",), s("b_hb_resp"), _dec("Hemoglobin", 12.0, 1.0)))
    resp_parents = tuple(dict.fromkeys(p for t in resp_terms for p in t.parents))
    nodes.append(NodeSpec("Response", "3", "bernoulli", resp_parents, terms=resp_terms,
                          description="complete response at 3 months"))

    if cfg.simulate_survival:
        haz_terms = [Term(t.name, t.parents, -cfg.surv_kappa * t.coef, t.fn, unit="log-hazard")
                     for t in resp_terms]
        nodes.append(NodeSpec("T_relapse", "3", "weibull", resp_parents, terms=haz_terms, latent=True,
                              description="latent true time to relapse (months)"))
        nodes.append(NodeSpec("C_censor", "3", "censor", ("Diagnosis_Year",), latent=True,
                              description="latent censoring time: administrative + dropout"))
        nodes.append(NodeSpec("Time_to_Relapse", "3", "min_time", ("T_relapse", "C_censor")))
        nodes.append(NodeSpec("Event", "3", "event", ("T_relapse", "C_censor")))
    return nodes


def node_map(nodes: list[NodeSpec]) -> dict[str, NodeSpec]:
    return {nd.name: nd for nd in nodes}


# ---------------------------------------------------------------------- calibration
def _softmax_probs(spec: NodeSpec, pa, n: int, intercepts: np.ndarray) -> np.ndarray:
    K = len(spec.levels)
    logits = np.zeros((n, K))
    for k in range(1, K):
        logits[:, k] = intercepts[k] + linear_predictor(spec, pa, n, k)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def _ipf_intercepts(spec, pa, n, target, eligible=None, iters=500) -> np.ndarray:
    K = len(spec.levels)
    b = np.zeros(K)
    target = np.asarray(target, float)
    for _ in range(iters):
        P = _softmax_probs(spec, pa, n, b)
        if eligible is None:
            m = P.mean(axis=0)
            step = np.log(target / m)
            step -= step[0]
        else:
            step = np.zeros(K)
            for k, (mask, t) in eligible.items():
                step[k] = np.log(t / P[mask, k].mean()) - np.log((1 - t) / (1 - P[mask, k].mean()))
        b[1:] += step[1:]
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def _calibrate_node(cfg: SimConfig, spec: NodeSpec, pa, n: int, data) -> object:
    name = spec.name
    if name == "HPV_Genotype":
        return _ipf_intercepts(spec, pa, n, cfg.target_hpv)
    if name == "Histology":
        return _ipf_intercepts(spec, pa, n, cfg.target_histology)
    if name in ("PIK3CA", "TP53", "Response"):
        target = {"PIK3CA": cfg.target_pik3ca, "TP53": cfg.target_tp53, "Response": cfg.target_response}[name]
        lp = linear_predictor(spec, pa, n)
        return optimize.brentq(lambda a: special.expit(a + lp).mean() - target, -30, 30, xtol=1e-12)
    if name == "HRD_Score":
        lp = linear_predictor(spec, pa, n)
        r, m = cfg.hrd_nb_dispersion, cfg.target_hrd_median

        def f(a):
            mu = np.exp(a + lp)
            p = r / (r + mu)
            return 0.5 * (stats.nbinom.cdf(m - 1, r, p).mean() + stats.nbinom.cdf(m, r, p).mean()) - 0.5
        return optimize.brentq(f, 0.0, 6.0, xtol=1e-10)
    if name == "FIGO_Stage" and spec.kind == "ordinal":
        eta = linear_predictor(spec, pa, n)
        cum = np.cumsum(cfg.target_figo)[:-1]
        return np.array([optimize.brentq(lambda c: special.expit(c - eta).mean() - t, -30, 30, xtol=1e-12)
                         for t in cum])
    if name in V2_ORDINAL_TARGETS:
        eta = linear_predictor(spec, pa, n)
        cum = np.cumsum(getattr(cfg, V2_ORDINAL_TARGETS[name]))[:-1]
        return np.array([optimize.brentq(lambda c: special.expit(c - eta).mean() - t, -30, 30, xtol=1e-12)
                         for t in cum])
    if spec.kind == "figo2018":
        # cumulative targets of the FINAL local-extent category; the scope rule only moves T1b3/T2a2 -> T2b,
        # so P(T <= 0) depends on the first cut-point alone and P(T <= k), k >= 1, on cut-point k alone.
        eta = linear_predictor(spec, pa, n)
        small = ((pa["Tumor_Size_cm"] <= 4.0) & (pa["Node_Status"] == 0)).astype(float)
        cum = np.cumsum(cfg.target_t_local)[:-1]
        cuts = [optimize.brentq(lambda c: (special.expit(c - eta) * (1 - small)).mean() - cum[0], -30, 30,
                                xtol=1e-12)]
        cuts += [optimize.brentq(lambda c: special.expit(c - eta).mean() - t, -30, 30, xtol=1e-12) for t in cum[1:]]
        return np.array(cuts)
    if name in V2_BERNOULLI_TARGETS:
        target = getattr(cfg, V2_BERNOULLI_TARGETS[name])
        lp = linear_predictor(spec, pa, n)
        return optimize.brentq(lambda a: special.expit(a + lp).mean() - target, -30, 30, xtol=1e-12)
    if spec.kind == "binomial6":
        lp = linear_predictor(spec, pa, n)
        return optimize.brentq(lambda a: 6 * special.expit(a + lp).mean() - cfg.target_cis_mean, -30, 30, xtol=1e-12)
    if name == "Treatment":
        year = data["Diagnosis_Year"]
        elig = {1: (year >= cfg.parpi_year, cfg.target_parpi_share_eligible),
                2: (year >= cfg.ici_year, cfg.target_ici_share_eligible)}
        return _ipf_intercepts(spec, pa, n, None, eligible=elig)
    raise KeyError(name)


CALIBRATED = ("HPV_Genotype", "Histology", "PIK3CA", "TP53", "HRD_Score", "FIGO_Stage", "Treatment", "Response",
              "C_censor", "T_relapse",
              # benchmark v2
              "PD_L1_CPS", "Node_Status", "Tumor_Size_cm", "SCC_Ag", "CA125", "PDL1_Ordered", "Brachytherapy",
              "OTT_over_56d", "Cisplatin_Cycles")
#: Calibrated nodes whose intercept is solved inside the sampler (they need their own noise draw).
IN_SAMPLER = ("C_censor", "T_relapse", "Tumor_Size_cm", "SCC_Ag", "CA125", "PDL1_Ordered")
V2_ORDINAL_TARGETS = {"PD_L1_CPS": "target_pdl1", "Node_Status": "target_nodes"}
V2_BERNOULLI_TARGETS = {"Brachytherapy": "target_brachy", "OTT_over_56d": "target_ott"}
#: v2 log-normal nodes: (median target, log-sd, lower clip, upper clip, decimals)
V2_LOGNORMAL = {"Tumor_Size_cm": ("target_size_median", "size_log_sd", "size_min", "size_max", 1),
                "SCC_Ag": ("target_scc_median", "scc_log_sd", 0.1, 500.0, 1),
                "CA125": ("target_ca125_median", "ca125_log_sd", 1.0, 5000.0, 0)}


def fixed_intercepts(cfg: SimConfig) -> dict[str, object]:
    """Intercepts set directly from config (not solved)."""
    return {
        "HPV_Integration": float(special.logit(cfg.p_integration[0])),
        "BRCA1_2": float(special.logit(cfg.p_brca1_2)),
        "ATM": float(special.logit(cfg.p_atm)),
        "RAD51C": float(special.logit(cfg.p_rad51c)),
        "PALB2": float(special.logit(cfg.p_palb2)),
        "KMT2D_decoy": float(special.logit(cfg.p_kmt2d_decoy)),
        "Hemoglobin": cfg.hb_mean,
        "T_relapse": cfg.weibull_h0,
        **({"p16_IHC": float(special.logit(cfg.p_p16_hpvpos))} if cfg.version == "v2" else {}),
    }


# ------------------------------------------------------------------------- sampling
def _sample_node(cfg: SimConfig, spec: NodeSpec, pa, params: dict, rng: np.random.Generator, n: int,
                 data: dict, aux: dict, calibrating: bool) -> np.ndarray:
    k = spec.kind
    name = spec.name
    if k == "normal_root":
        return cfg.u_access_mean + rng.standard_normal(n)
    if k == "age_root":
        x = cfg.age_mean + cfg.age_sd * rng.standard_normal(n)
        bad = (x < cfg.age_min) | (x > cfg.age_max)
        while bad.any():  # rejection sampling = truncated normal
            x[bad] = cfg.age_mean + cfg.age_sd * rng.standard_normal(bad.sum())
            bad = (x < cfg.age_min) | (x > cfg.age_max)
        return np.round(x, 1)
    if k == "year_root":
        years = np.arange(cfg.year_min, cfg.year_max + 1)
        w = 1 + cfg.year_weight_slope * (years - cfg.year_min)
        return rng.choice(years, size=n, p=w / w.sum())
    if k == "bernoulli":
        if name == "Panel_Ordered":
            return missingness.sample_panel(cfg, spec, pa, params, rng, n, aux, calibrating)
        if name == "PDL1_Ordered":
            return missingness.sample_pdl1(cfg, spec, pa, params, rng, n, aux, calibrating)
        u = rng.random(n)
        p = special.expit(params[name] + linear_predictor(spec, pa, n))
        if name == "Response":
            aux["u_Response"] = u
            aux["p_Response"] = p
        return (u < p).astype(np.int64)
    if k in ("multinomial", "treatment"):
        u = rng.random(n)
        P = _softmax_probs(spec, pa, n, params[name])
        if k == "treatment":
            for j, lvl in enumerate(("CCRT", "PARPi", "ICI")):
                aux[f"ps_{lvl}"] = P[:, j]
        idx = (u[:, None] > np.cumsum(P, axis=1)[:, :-1]).sum(axis=1)
        return idx.astype(np.int64)
    if k == "ordinal":
        u = rng.random(n)
        eta = linear_predictor(spec, pa, n)
        cum = special.expit(params[name][None, :] - eta[:, None])  # P(Y <= k)
        return (spec.levels[0] + (u[:, None] > cum).sum(axis=1)).astype(np.int64)
    if k == "figo2018":
        return _sample_figo2018(cfg, spec, pa, params, rng, n, aux)
    if k == "lognormal":
        med, sd, lo, hi, dec = V2_LOGNORMAL[name]
        g = lambda v: getattr(cfg, v) if isinstance(v, str) else v  # noqa: E731
        z = linear_predictor(spec, pa, n) + g(sd) * rng.standard_normal(n)
        if calibrating:  # intercept so that the median hits the target exactly on the reference population
            params[name] = float(np.log(g(med)) - np.median(z))
        return np.round(np.clip(np.exp(params[name] + z), g(lo), g(hi)), dec)
    if k == "binomial6":
        p = special.expit(params[name] + linear_predictor(spec, pa, n))
        return rng.binomial(6, p).astype(np.int64)
    if k == "negbin":
        mu = np.exp(params[name] + linear_predictor(spec, pa, n))
        lam = rng.gamma(cfg.hrd_nb_dispersion, mu / cfg.hrd_nb_dispersion)
        y = rng.poisson(lam)
        aux["hrd_clipped"] = int((y > cfg.hrd_max).sum())
        return np.minimum(y, cfg.hrd_max).astype(np.int64)  # clip only where the bound is reached
    if k == "gaussian":
        return np.round(params[name] + linear_predictor(spec, pa, n) + cfg.hb_sd * rng.standard_normal(n), 1)
    if k == "weibull":
        e = rng.exponential(size=n)
        lp0 = linear_predictor(spec, pa, n)
        if calibrating:  # solve the baseline log-hazard so that mean S(36 months) = target_rfs_36m
            t36 = 36.0 ** cfg.weibull_shape
            params[name] = optimize.brentq(
                lambda h: np.exp(-t36 * np.exp(h + lp0)).mean() - cfg.target_rfs_36m, -30, 10, xtol=1e-10)
        lp = params[name] + lp0
        return (e / np.exp(lp)) ** (1.0 / cfg.weibull_shape)
    if k == "censor":
        v = rng.random(n)
        e = rng.exponential(size=n)
        admin = (cfg.study_end_year - (pa["Diagnosis_Year"] + v)) * 12.0
        if calibrating:
            params[name] = optimize.brentq(
                lambda r: np.median(np.minimum(admin, e / r)) - cfg.target_median_followup, 1e-6, 10)
        return np.minimum(admin, e / params[name])
    if k == "min_time":
        return np.round(np.minimum(pa["T_relapse"], pa["C_censor"]), 2)
    if k == "event":
        return (pa["T_relapse"] <= pa["C_censor"]).astype(np.int64)
    raise ValueError(k)


def _sample_figo2018(cfg, spec, pa, params, rng, n, aux) -> np.ndarray:
    """FIGO 2018 stage from a local-extent T latent (proportional odds) plus the nodal rule."""
    u, u2 = rng.random(n), rng.random(n)
    eta = linear_predictor(spec, pa, n)
    cum = special.expit(params[spec.name][None, :] - eta[:, None])
    T = (u[:, None] > cum).sum(axis=1)
    size, node = pa["Tumor_Size_cm"], pa["Node_Status"]
    T = np.where((T == 0) & (size <= 4.0) & (node == 0), 1, T)  # scope rule: IB2/IIA1 is not LACC
    p_iia2 = special.expit(special.logit(cfg.p_iia2_given_low) + cfg.scaled("b_size_iia2") * (size - 5.0))
    local = np.select([T == 0, T == 1, T == 2, T == 3], [np.where(u2 < p_iia2, 2, 1), 3, 4, 5], 8)
    figo = np.where(T == 4, 8, np.where(node == 2, 7, np.where(node == 1, 6, local)))
    aux["T_local_extent"] = T.astype(np.int64)
    return figo.astype(np.int64)


@dataclass
class SimResult:
    data: dict[str, np.ndarray]
    aux: dict[str, object]
    params: dict[str, object]
    nodes: list[NodeSpec]


def simulate(cfg: SimConfig, params: dict, n: int, rng: np.random.Generator, nodes: list[NodeSpec],
             overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
             calibrating: bool = False, calibrate_only: set[str] | None = None) -> SimResult:
    """Sample every node in tier order.

    ``overrides`` maps node -> (row mask, values): a per-row hard intervention do(X=x) applied
    right after the node is sampled, so all descendants respond through the SCM.
    """
    params = dict(params)
    data: dict[str, np.ndarray] = {}
    aux: dict[str, object] = {}
    for spec in nodes:
        pa = ParentView(spec.name, data, spec.parents)
        if calibrating and spec.name in CALIBRATED and spec.name not in IN_SAMPLER and (
                calibrate_only is None or spec.name in calibrate_only):
            params[spec.name] = _calibrate_node(cfg, spec, pa, n, data)
        do_cal = calibrating and (calibrate_only is None or spec.name in calibrate_only)
        data[spec.name] = _sample_node(cfg, spec, pa, params, rng, n, data, aux, do_cal)
        if overrides and spec.name in overrides:
            mask, vals = overrides[spec.name]
            col = data[spec.name].copy()
            col[mask] = vals
            data[spec.name] = col
    return SimResult(data, aux, params, nodes)


# --------------------------------------------------------------- potential outcomes
def response_probability(cfg: SimConfig, nodes: list[NodeSpec], params: dict, data: Mapping[str, np.ndarray],
                         arm: int | None = None) -> np.ndarray:
    """p(Response = 1 | parents), optionally under do(Treatment = arm)."""
    spec = node_map(nodes)["Response"]
    d = dict(data)
    n = len(d["Age"])
    if arm is not None:
        d["Treatment"] = np.full(n, arm, dtype=np.int64)
    pa = ParentView("Response", d, spec.parents)
    return special.expit(params["Response"] + linear_predictor(spec, pa, n))


def potential_outcomes(cfg, nodes, params, data, u_response) -> dict[str, np.ndarray]:
    out = {}
    for arm, lbl in enumerate(("CCRT", "PARPi", "ICI")):
        p = response_probability(cfg, nodes, params, data, arm)
        out[f"p_Y_do_{lbl}"] = p
        out[f"Y_do_{lbl}"] = (u_response < p).astype(np.int64)  # common random numbers
    return out


def ate_summary(cfg: SimConfig, data, po, p_obs=None) -> dict[str, dict[str, float]]:
    """True ATE (oracle) vs naive unadjusted difference, add-on arm vs CCRT, probability scale.

    ``naive`` uses the observed Y. ``naive_expected`` uses the true p(Y) of the realised arm
    (same estimand, less Monte-Carlo noise).
    """
    T = data["Treatment"]
    Y = data["Response"]
    year = data["Diagnosis_Year"]
    res: dict[str, dict[str, float]] = {}
    for arm, lbl, gate in ((1, "PARPi", cfg.parpi_year), (2, "ICI", cfg.ici_year)):
        d = po[f"p_Y_do_{lbl}"] - po["p_Y_do_CCRT"]
        elig = year >= gate
        r = {
            "true_ATE": float(d.mean()),
            "true_ATE_eligible_era": float(d[elig].mean()),
            "true_ATT": float(d[T == arm].mean()) if (T == arm).any() else float("nan"),
            "naive": float(Y[T == arm].mean() - Y[T == 0].mean()) if (T == arm).any() else float("nan"),
            "n_treated": int((T == arm).sum()),
        }
        if p_obs is not None and (T == arm).any():
            r["naive_expected"] = float(p_obs[T == arm].mean() - p_obs[T == 0].mean())
        res[lbl] = r
    addon = T > 0
    d_any = np.where(T == 2, po["p_Y_do_ICI"], po["p_Y_do_PARPi"])  # each patient's own add-on arm
    res["any_addon"] = {
        "naive": float(Y[addon].mean() - Y[~addon].mean()) if addon.any() else float("nan"),
        "true_ATT": float((d_any - po["p_Y_do_CCRT"])[addon].mean()) if addon.any() else float("nan"),
    }
    return res


# -------------------------------------------------------------------- calibration API
def calibrate(cfg: SimConfig, mechanism: str | None = None, base: SimConfig | None = None,
              free: set[str] | None = None) -> dict:
    """Solve intercepts/cut-points on a reference population of ``cfg.calibration_n``.

    * Fudan default (``base is None``): every node in :data:`CALIBRATED` is solved.
    * Shifted cohorts (``base`` given): intercepts come from ``base`` (the Fudan config) and
      only the nodes in ``free`` are re-solved against ``cfg``'s targets, so the structural
      mechanisms stay identical (transportability).

    Also returns SCM-level (reference-population) ATEs used by the reversal assertion.
    """
    key = (cfg.structural_key(), mechanism, base.structural_key() if base else None,
           tuple(sorted(free)) if free else None)
    if key not in _CAL_CACHE:
        _CAL_CACHE[key] = _calibrate_impl(cfg, mechanism, base, free)
    return copy.deepcopy(_CAL_CACHE[key])


_CAL_CACHE: dict = {}


def _calibrate_impl(cfg: SimConfig, mechanism, base, free) -> dict:
    nodes = build_nodes(cfg, mechanism)
    params = fixed_intercepts(cfg)
    if base is not None:
        base_params = calibrate(base)["params"]
        params.update(params_as_arrays({k: v for k, v in base_params.items() if k != "Panel_Ordered"}))
    rng = np.random.default_rng(cfg.calibration_seed)
    only = None if base is None else set(free or ())
    if base is not None:
        only.add("Panel_Ordered")
    sim = simulate(cfg, params, cfg.calibration_n, rng, nodes, calibrating=True, calibrate_only=only)
    po = potential_outcomes(cfg, nodes, sim.params, sim.data, sim.aux["u_Response"])
    ates = ate_summary(cfg, sim.data, po, sim.aux["p_Response"])
    params = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in sim.params.items()}
    params.pop("Panel_Ordered", None)
    return {"params": params, "reference_ates": ates, "reference_n": cfg.calibration_n}


def params_as_arrays(params: dict) -> dict:
    return {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in params.items()}


__all__ = ["build_nodes", "simulate", "calibrate", "potential_outcomes", "ate_summary", "NodeSpec", "Term",
           "LATENT_NODES", "response_probability", "params_as_arrays", "node_map", "linear_predictor"]
