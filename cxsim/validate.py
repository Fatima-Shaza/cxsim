"""Built-in validation of a generated cohort (spec section 7). Runs automatically after ``generate``.

Checks
1. marginal targets (target vs realised table, tolerance assertions)
2. graph faithfulness: each true edge detectable given the other parents; local Markov CI tests
   for every missing edge on complete oracle data (U_access included)
3. decoy independence (all |Spearman| < 0.05)
4. latent check: FIGO_Stage vs Panel_Ordered (and Hemoglobin) associated, independent given U
5. MNAR check: Panel_Ordered depends on true BRCA1_2 given all observed pre-treatment covariates
6. confounding reversal
7. oracle ceilings for Response AUROC / ECE
8. causal-learn PC / GES / FCI baselines with tier knowledge (skipped if causal-learn is absent)
"""
from __future__ import annotations

import contextlib
import io
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats
from .config import GENOMIC_COLUMNS, HPV_LEVELS, HIST_LEVELS, HRD_THRESHOLD, RARE_GENES, SimConfig
from .scm import LATENT_NODES, NodeSpec, ParentView, node_map

SURVIVAL_NODES = ("T_relapse", "C_censor", "Time_to_Relapse", "Event")


# ------------------------------------------------------------------------ 1. marginals
def _tol_p(p: float, n: int) -> float:
    return max(0.015, 3 * np.sqrt(max(p * (1 - p), 1e-4) / max(n, 1)))


def marginal_table(cfg: SimConfig, oracle: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Target-vs-realised table. Injected OOD rows (``is_ood == 1``) are excluded: they are off-support by design."""
    if "is_ood" in oracle:
        keep = (oracle["is_ood"] == 0).to_numpy()
        oracle, observed = oracle[keep], observed[keep]
    n = len(oracle)
    rows: list[dict[str, Any]] = []
    shifted = cfg.cohort in ("tcga_like", "mechanism")
    exo_checked = {"Age", "HPV_Genotype", "Histology", "Panel_Ordered", "HPV_Integration", "BRCA1_2", "ATM",
                   "RAD51C", "PALB2", "KMT2D_decoy"}

    def add(var, stat, target, realised, tol, lo=None, hi=None):
        checked = (not shifted) or var in exo_checked
        if lo is not None:
            ok = lo <= realised <= hi
        else:
            ok = abs(realised - target) <= tol
        rows.append(dict(variable=var, statistic=stat, target=target if lo is None else f"[{lo}, {hi}]",
                         realised=round(float(realised), 4), tolerance=round(float(tol), 4) if lo is None else None,
                         checked=checked, ok=bool(ok) if checked else None))

    add("Age", "mean", cfg.age_mean, oracle["Age"].mean(), 1.0)
    add("Age", "sd", cfg.age_sd, oracle["Age"].std(), 1.0)
    for lvl, t in zip(HPV_LEVELS, cfg.target_hpv):
        add("HPV_Genotype", f"P({lvl})", t, (oracle["HPV_Genotype"] == lvl).mean(), _tol_p(t, n))
    for lvl, t in zip(HPV_LEVELS, list(cfg.p_integration) + [0.0]):
        m = oracle["HPV_Genotype"] == lvl
        if m.sum() > 0:
            add("HPV_Integration", f"P(int|{lvl})", t, oracle.loc[m, "HPV_Integration"].mean(), _tol_p(t, m.sum()))
    for lvl, t in zip(HIST_LEVELS, cfg.target_histology):
        add("Histology", f"P({lvl})", t, (oracle["Histology"] == lvl).mean(), _tol_p(t, n))
    for c, t in (("PIK3CA", cfg.target_pik3ca), ("TP53", cfg.target_tp53), ("BRCA1_2", cfg.p_brca1_2),
                 ("ATM", cfg.p_atm), ("RAD51C", cfg.p_rad51c), ("PALB2", cfg.p_palb2), ("KMT2D_decoy", cfg.p_kmt2d_decoy)):
        add(c, "prevalence", t, oracle[c].mean(), _tol_p(t, n))
    add("HRD_Score", "median", cfg.target_hrd_median, oracle["HRD_Score"].median(), 3.0)
    band = 3 * np.sqrt(0.15 * 0.85 / max(n, 1))  # sampling slack around the 10-20% target band
    add("HRD_Score", f"P(>={HRD_THRESHOLD})", None, (oracle["HRD_Score"] >= HRD_THRESHOLD).mean(), 0,
        round(0.10 - band, 4), round(0.20 + band, 4))
    if cfg.version == "v1":
        for k, t in enumerate(cfg.target_figo, start=1):
            add("FIGO_Stage", f"P({k})", t, (oracle["FIGO_Stage"] == k).mean(), _tol_p(t, n))
    else:
        _v2_marginals(cfg, oracle, n, add, rows)
    if cfg.missingness_mode != "none":
        add("Panel_Ordered", "P(not ordered)", cfg.target_missing_rate, (oracle["Panel_Ordered"] == 0).mean(),
            cfg.missing_rate_tolerance)
    yr = oracle["Diagnosis_Year"]
    e1, e2 = yr >= cfg.parpi_year, yr >= cfg.ici_year
    add("Treatment", f"P(PARPi|year>={cfg.parpi_year})", cfg.target_parpi_share_eligible,
        (oracle.loc[e1, "Treatment"] == "CCRT+PARPi").mean(), _tol_p(cfg.target_parpi_share_eligible, e1.sum()))
    add("Treatment", f"P(ICI|year>={cfg.ici_year})", cfg.target_ici_share_eligible,
        (oracle.loc[e2, "Treatment"] == "CCRT+ICI").mean(), _tol_p(cfg.target_ici_share_eligible, e2.sum()))
    add("Treatment", f"P(PARPi|year<{cfg.parpi_year}) [must be 0]", 0.0,
        (oracle.loc[~e1, "Treatment"] == "CCRT+PARPi").mean(), 0.0)
    add("Treatment", f"P(ICI|year<{cfg.ici_year}) [must be 0]", 0.0,
        (oracle.loc[~e2, "Treatment"] == "CCRT+ICI").mean(), 0.0)
    add("Response", "P(CR)", cfg.target_response, oracle["Response"].mean(), _tol_p(cfg.target_response, n))
    if "Hemoglobin" in oracle:
        add("Hemoglobin", "mean", cfg.hb_mean + cfg.b_u_hb * cfg.effect_scale * cfg.u_access_mean,
            oracle["Hemoglobin"].mean(), 0.15)
    if "T_relapse" in oracle:
        rows.append(dict(variable="T_relapse", statistic="P(relapse-free at 36 months)", target=cfg.target_rfs_36m,
                         realised=round(float((oracle["T_relapse"] > 36).mean()), 4), tolerance=_tol_p(cfg.target_rfs_36m, n),
                         checked=not shifted,
                         ok=bool(abs((oracle["T_relapse"] > 36).mean() - cfg.target_rfs_36m) <= _tol_p(cfg.target_rfs_36m, n))))
    if "Time_to_Relapse" in oracle:
        rows.append(dict(variable="C_censor", statistic="median follow-up (months)",
                         target=cfg.target_median_followup, realised=round(float(np.median(oracle["C_censor"])), 2),
                         tolerance=3.0, checked=not shifted,
                         ok=bool(abs(np.median(oracle["C_censor"]) - cfg.target_median_followup) <= 3.0)))
    return pd.DataFrame(rows)


def _v2_marginals(cfg: SimConfig, oracle: pd.DataFrame, n: int, add, rows: list) -> None:
    from .config import CA125_CUTOFF, FIGO2018_LABELS, NODE_LEVELS, PDL1_LEVELS, SCC_AG_CUTOFF, T_LOCAL_LABELS
    for k, t in enumerate(cfg.target_t_local):
        add("T_local_extent", f"P({T_LOCAL_LABELS[k]})", t, (oracle["T_local_extent"] == k).mean(), _tol_p(t, n))
    for k, lbl in FIGO2018_LABELS.items():  # realised FIGO 2018 shares: implied by T and nodes, not a target
        rows.append(dict(variable="FIGO_Stage", statistic=f"P({lbl}) [implied]", target=None,
                         realised=round(float((oracle["FIGO_Stage"] == k).mean()), 4), tolerance=None,
                         checked=False, ok=None))
    f, nd, T = oracle["FIGO_Stage"], oracle["Node_Status"], oracle["T_local_extent"]
    rule = np.where(T == 4, 8, np.where(nd == 2, 7, np.where(nd == 1, 6, f)))
    add("FIGO_Stage", "FIGO 2018 rule violations (IIIC iff nodes unless IVA) [must be 0]", 0.0,
        float((rule != f).mean() + ((nd == 0) & f.isin([6, 7])).mean()), 0.0)
    add("FIGO_Stage", "P(IB3/IIA2 with size<=4 cm & N0) [must be 0]", 0.0,
        float((f.isin([1, 2]) & (oracle["Tumor_Size_cm"] <= 4.0) & (nd == 0)).mean()), 0.0)
    for k, t in enumerate(cfg.target_nodes):
        add("Node_Status", f"P({NODE_LEVELS[k]})", t, (nd == k).mean(), _tol_p(t, n))
    for k, t in enumerate(cfg.target_pdl1):
        add("PD_L1_CPS", f"P({PDL1_LEVELS[k]})", t, (oracle["PD_L1_CPS"] == k).mean(), _tol_p(t, n))
    rel = lambda med, sd: max(0.06, 3 * 1.2533 * sd / np.sqrt(max(n, 1))) * med  # noqa: E731  (median SE)
    add("Tumor_Size_cm", "median", cfg.target_size_median, oracle["Tumor_Size_cm"].median(),
        rel(cfg.target_size_median, cfg.size_log_sd))
    add("SCC_Ag", "median (ng/mL)", cfg.target_scc_median, oracle["SCC_Ag"].median(),
        rel(cfg.target_scc_median, cfg.scc_log_sd))
    rows.append(dict(variable="SCC_Ag", statistic=f"P(>{SCC_AG_CUTOFF}) in SCC [implied]", target=None,
                     realised=round(float((oracle.loc[oracle["Histology"] == "SCC", "SCC_Ag"] > SCC_AG_CUTOFF).mean()), 4),
                     tolerance=None, checked=False, ok=None))
    add("CA125", "median (U/mL)", cfg.target_ca125_median, oracle["CA125"].median(),
        max(1.5, rel(cfg.target_ca125_median, cfg.ca125_log_sd)))
    rows.append(dict(variable="CA125", statistic=f"P(>{CA125_CUTOFF:g}) [implied]", target=None,
                     realised=round(float((oracle["CA125"] > CA125_CUTOFF).mean()), 4), tolerance=None,
                     checked=False, ok=None))
    hpvpos = oracle["HPV_Genotype"] != "Negative"
    for lbl, m, t in (("HPV+", hpvpos, cfg.p_p16_hpvpos), ("HPV-", ~hpvpos, cfg.p_p16_hpvneg)):
        if m.sum() > 0:
            add("p16_IHC", f"P(p16+|{lbl})", t, oracle.loc[m, "p16_IHC"].mean(), _tol_p(t, m.sum()))
    era = oracle["Diagnosis_Year"] >= cfg.ici_year
    if cfg.missingness_mode in ("MAR", "MNAR"):
        add("PDL1_Ordered", f"P(tested|year>={cfg.ici_year})", cfg.target_pdl1_tested_era,
            oracle.loc[era, "PDL1_Ordered"].mean(), _tol_p(cfg.target_pdl1_tested_era, era.sum()))
        rows.append(dict(variable="PDL1_Ordered", statistic=f"P(tested|year<{cfg.ici_year}) [implied]", target=None,
                         realised=round(float(oracle.loc[~era, "PDL1_Ordered"].mean()), 4), tolerance=None,
                         checked=False, ok=None))
    elif cfg.missingness_mode == "MCAR":
        add("PDL1_Ordered", "P(tested)", cfg.target_pdl1_tested_mcar, oracle["PDL1_Ordered"].mean(),
            _tol_p(cfg.target_pdl1_tested_mcar, n))
    add("Brachytherapy", "P(delivered)", cfg.target_brachy, oracle["Brachytherapy"].mean(), _tol_p(cfg.target_brachy, n))
    add("OTT_over_56d", "P(OTT>56d)", cfg.target_ott, oracle["OTT_over_56d"].mean(), _tol_p(cfg.target_ott, n))
    add("Cisplatin_Cycles", "mean", cfg.target_cis_mean, oracle["Cisplatin_Cycles"].mean(),
        max(0.05, 3 * 1.2 / np.sqrt(max(n, 1))))


# ------------------------------------------------------------- design matrices for tests
def term_columns(spec: NodeSpec, data: dict[str, np.ndarray]) -> tuple[np.ndarray, list[tuple[str, ...]]]:
    pa = ParentView(spec.name, data, spec.parents)
    seen, cols, owners = set(), [], []
    for t in spec.terms:
        key = (t.name, t.parents)
        if key in seen:
            continue
        seen.add(key)
        cols.append(t.value(pa).astype(float))
        owners.append(t.parents)
    n = len(next(iter(data.values())))
    X = np.column_stack(cols) if cols else np.zeros((n, 0))
    return X, owners


#: v2 nodes encoded on the log scale (log-normal labs and tumour size).
LOG_ENCODED = ("Tumor_Size_cm", "SCC_Ag", "CA125")


def encode(name: str, x: np.ndarray) -> np.ndarray:
    if name in ("HPV_Genotype", "Histology", "Treatment"):
        K = int(x.max()) + 1
        return np.eye(max(K, 2))[x.astype(int)][:, 1:]
    if name == "FIGO_Stage" and np.nanmax(x) > 4:  # v2 FIGO 2018 (8 non-monotone levels): one-hot
        return np.eye(9)[np.asarray(x).astype(int)][:, 2:]
    if name in ("Node_Status", "PD_L1_CPS"):
        return np.eye(3)[np.asarray(x).astype(int)][:, 1:]
    if name in LOG_ENCODED:
        return np.log(np.asarray(x, float)).reshape(-1, 1)
    return np.asarray(x, float).reshape(-1, 1)


def family_of(spec: NodeSpec) -> tuple[str, int | None]:
    return {
        "bernoulli": ("binomial", None), "multinomial": ("multinomial", len(spec.levels or ())),
        "treatment": ("multinomial", 3), "ordinal": ("ordinal", len(spec.levels or (1, 2, 3, 4))),
        "negbin": ("poisson", None), "figo2018": ("multinomial", 8), "lognormal": ("gaussian", None),
        "binomial6": ("gaussian", None),
        "gaussian": ("gaussian", None), "normal_root": ("gaussian", None), "age_root": ("gaussian", None),
        "year_root": ("gaussian", None),
    }.get(spec.kind, (None, None))


def _y_for(spec: NodeSpec, y: np.ndarray) -> np.ndarray:
    if spec.kind in ("ordinal", "figo2018"):
        return y - spec.levels[0]
    if spec.kind == "lognormal":
        return np.log(y)
    return y


# ----------------------------------------------------------------- 2. faithfulness
def faithfulness(cohort, alpha: float = 0.01) -> dict[str, pd.DataFrame]:
    data = cohort.numeric
    nodes = [nd for nd in cohort.nodes if nd.name not in SURVIVAL_NODES]
    nm = node_map(cohort.nodes)
    dag = cohort.gt.full_dag
    weak = set(map(tuple, cohort.cfg.weak_edges))
    edge_rows, ci_rows = [], []
    for spec in nodes:
        fam, K = family_of(spec)
        if fam is None:
            continue
        y = _y_for(spec, np.asarray(data[spec.name], float))
        X, owners = term_columns(spec, data)
        for p in spec.parents:
            keep = [i for i, o in enumerate(owners) if p not in o]
            Xr = X[:, keep]
            stat, pv = stats.lrt(fam, y, X, Xr, K)
            mstat, mpv = stats.lrt(fam, y, encode(p, data[p]), np.zeros((len(y), 0)), K)
            edge_rows.append(dict(parent=p, child=spec.name, stat=round(stat, 2), p_conditional=pv,
                                  p_marginal=mpv, detected=pv < alpha, weak=(p, spec.name) in weak,
                                  rare_gene=p in RARE_GENES or spec.name in RARE_GENES,
                                  latent_parent=p in LATENT_NODES))
        nondesc = set(dag.nodes) - dag.descendants(spec.name) - set(spec.parents) - set(SURVIVAL_NODES)
        for x in sorted(nondesc):
            Xf = np.column_stack([X, encode(x, data[x])])
            stat, pv = stats.lrt(fam, y, Xf, X, K)
            ci_rows.append(dict(node=spec.name, non_descendant=x, given="Pa(node)", stat=round(stat, 2), p=pv))
    edges = pd.DataFrame(edge_rows)
    ci = pd.DataFrame(ci_rows)
    m = max(len(ci), 1)
    ci["reject_bonferroni_0.05"] = ci["p"] < 0.05 / m
    return {"edges": edges, "local_markov": ci}


# ------------------------------------------------------------------ 3-6 specific checks
def decoy_check(cohort) -> dict:
    d = cohort.numeric
    n = len(d["KMT2D_decoy"])
    thr = 0.05 if n >= 4000 else max(0.05, 4 / np.sqrt(n))
    out = {}
    for k in cohort.gt.full_dag.nodes:
        if k == "KMT2D_decoy":
            continue
        rho = sps.spearmanr(d["KMT2D_decoy"], d[k]).statistic
        out[k] = float(0.0 if np.isnan(rho) else rho)
    mx = max(abs(v) for v in out.values())
    children = cohort.gt.full_dag.children("KMT2D_decoy")
    return {"max_abs_spearman": mx, "threshold": thr, "ok": bool(mx < thr and not children
                                                                   and not cohort.gt.full_dag.parents["KMT2D_decoy"]),
            "spearman": out, "note": "threshold relaxed to 4/sqrt(n) below n=4000" if thr > 0.05 else ""}


def latent_check(cohort) -> dict:
    d = cohort.numeric
    obs = cohort.observed
    nm = node_map(cohort.nodes)
    res = {}
    pairs = []
    panel = nm["Panel_Ordered"]
    if "U_access" in panel.parents and "FIGO_Stage" not in panel.parents:
        pairs.append(("FIGO_Stage", "Panel_Ordered"))
    if "Hemoglobin" in nm:
        pairs.append(("FIGO_Stage", "Hemoglobin"))
        if "U_access" in panel.parents:
            pairs.append(("Hemoglobin", "Panel_Ordered"))
    for a, b in pairs:
        # marginal association in OBSERVED data
        if b == "Panel_Ordered":
            tab = pd.crosstab(obs[a], obs[b])
            p_marg = float(sps.chi2_contingency(tab)[1])
        else:
            p_marg = float(sps.spearmanr(obs[a].astype(float), obs[b].astype(float)).pvalue)
        # conditional independence in ORACLE data: b ~ Pa(b) (includes U) + a
        spec = nm[b]
        fam, K = family_of(spec)
        X, _ = term_columns(spec, d)
        _, p_cond = stats.lrt(fam, _y_for(spec, np.asarray(d[b], float)), np.column_stack([X, encode(a, d[a])]), X, K)
        res[f"{a} <-> {b}"] = {"p_marginal_observed": p_marg, "p_given_U_and_parents_oracle": p_cond,
                               "ok": bool(p_marg < 0.01 and p_cond > 0.001)}
    if not pairs:
        res["note"] = "no pure bidirected pair through U in this configuration"
    return res


def mnar_check(cohort) -> dict:
    d = cohort.numeric
    y = d["Panel_Ordered"].astype(float)
    cols = [encode("Age", d["Age"]), encode("Diagnosis_Year", d["Diagnosis_Year"]),
            encode("FIGO_Stage", d["FIGO_Stage"]), encode("HPV_Genotype", d["HPV_Genotype"]),
            encode("Histology", d["Histology"])]
    if "Hemoglobin" in d:
        cols.append(encode("Hemoglobin", d["Hemoglobin"]))
    for v in ("Tumor_Size_cm", "Node_Status", "SCC_Ag", "CA125", "p16_IHC"):  # v2 baseline work-up
        if v in d:
            cols.append(encode(v, d[v]))
    Xo = np.column_stack(cols)
    stat, p = stats.lrt("binomial", y, np.column_stack([Xo, d["BRCA1_2"]]), Xo)
    _, b = stats.logistic_loglik(np.column_stack([Xo, d["BRCA1_2"]]), y)
    mode = cohort.cfg.missingness_mode
    expect = mode == "MNAR"
    return {"mode": mode, "brca_log_odds_given_observed": float(b[-1]), "lrt_stat": stat, "p": p,
            "expected_dependence": expect, "ok": bool((p < 0.01) == expect) if mode != "none" else True}


def reversal_check(cohort) -> dict:
    r = cohort.metadata["reversal"]
    return {"ok": all(v["scm_opposite_signs"] for v in r.values()), **r}


# ----------------------------------------------------------------- 7. oracle ceilings
def oracle_ceilings(cohort) -> dict:
    d = cohort.numeric
    spec = node_map(cohort.nodes)["Response"]
    y = d["Response"].astype(int)
    rng = np.random.default_rng(cohort.cfg.seed + 7919)
    te = rng.random(len(y)) < 0.5
    out = {"a_bayes_optimal_with_U": {"auroc": stats.auroc(y[te], d["p_Response"][te]),
                                      "ece": stats.ece(y[te], d["p_Response"][te])}}
    pa = ParentView("Response", d, spec.parents)
    from .missingness import mask_map
    cols, cols_miss = [], []
    masks = mask_map(cohort.cfg)
    for t in spec.terms:
        if "U_access" in t.parents:
            continue
        v = t.value(pa)
        cols.append(v)
        for ind, mcols in masks.items():
            if set(t.parents) & set(mcols):
                v = np.where(d[ind] == 1, v, 0.0)
        cols_miss.append(v)
    cols_miss += [d[ind].astype(float) for ind in masks]
    for key, X in (("b_true_observed_parents_complete", np.column_stack(cols)),
                   ("c_true_observed_parents_with_missingness", np.column_stack(cols_miss))):
        p = stats.predict_logistic(X[~te], y[~te], X[te])
        out[key] = {"auroc": stats.auroc(y[te], p), "ece": stats.ece(y[te], p)}
    out["note"] = ("50/50 random split; (b)/(c) are logistic fits on the true observed-parent features "
                   "(U omitted); (c) zeroes tested features when their indicator is 0 and adds the indicators")
    return out


# ---------------------------------------------------------------- 8. baselines
def discretise_for_ci(cohort) -> tuple[np.ndarray, list[str]]:
    o = cohort.numeric
    names = cohort.gt.observed
    cols = []
    for v in names:
        x = np.asarray(o[v], float)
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
    return np.column_stack(cols).astype(float), names


def run_baselines(cohort, alpha: float = 0.01, include_ges: bool = True) -> dict:
    try:
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.search.ConstraintBased.FCI import fci
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.search.ScoreBased.GES import ges
        from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    except ImportError:
        return {"skipped": "causal-learn not installed"}
    from . import score

    X, names = discretise_for_ci(cohort)
    tiers = {v: int(cohort.gt.tiers[v]) for v in names}
    bk = BackgroundKnowledge()
    for v in names:
        bk.add_node_to_tier(GraphNode(v), tiers[v])
    gt = score.GroundTruthGraphs.from_cohort(cohort)
    out: dict[str, Any] = {"data": "complete oracle values of observed nodes (U dropped), discretised, G^2 test",
                           "alpha": alpha}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):  # causal-learn prints BK steps
        warnings.simplefilter("ignore")
        t0 = time.time()
        cg = pc(X, alpha, "gsq", background_knowledge=bk, node_names=names, show_progress=False)
        out["PC"] = score.score_cpdag(score.cpdag_from_causallearn(cg.G.graph), gt)
        out["PC"]["seconds"] = round(time.time() - t0, 1)
        if include_ges:
            t0 = time.time()
            rec = ges(X, score_func="local_score_BDeu", node_names=names)
            out["GES"] = score.score_cpdag(score.cpdag_from_causallearn(rec["G"].graph), gt)
            out["GES"]["seconds"] = round(time.time() - t0, 1)
            out["GES"]["note"] = "causal-learn GES has no background-knowledge option; run unconstrained"
        t0 = time.time()
        G, _ = fci(X, "gsq", alpha, background_knowledge=bk, node_names=names, show_progress=False)
        out["FCI"] = score.score_pag(score.marks_from_causallearn(G.graph), gt, tiered=True)
        out["FCI"]["seconds"] = round(time.time() - t0, 1)
    return out


# ----------------------------------------------------------------------- driver
def run_all(cohort, baselines: bool = True, faithfulness_tests: bool = True, verbose: bool = True) -> dict:
    rep: dict[str, Any] = {}
    mt = marginal_table(cohort.cfg, cohort.oracle, cohort.observed)
    rep["marginals"] = mt.to_dict(orient="records")
    rep["marginals_ok"] = bool(mt.loc[mt["checked"], "ok"].all())
    if faithfulness_tests:
        f = faithfulness(cohort)
        rep["edge_tests"] = f["edges"].to_dict(orient="records")
        rep["local_markov"] = f["local_markov"].to_dict(orient="records")
        rep["undetected_edges"] = f["edges"].loc[~f["edges"]["detected"],
                                                 ["parent", "child", "weak", "rare_gene"]].to_dict("records")
        rep["local_markov_failures"] = f["local_markov"].loc[f["local_markov"]["reject_bonferroni_0.05"]].to_dict("records")
    rep["decoy"] = decoy_check(cohort)
    rep["latent"] = latent_check(cohort)
    rep["mnar"] = mnar_check(cohort)
    rep["reversal"] = reversal_check(cohort)
    rep["oracle_ceilings"] = oracle_ceilings(cohort)
    if baselines:
        rep["baselines"] = run_baselines(cohort)
    if verbose:
        print_report(rep, mt, f if faithfulness_tests else None)
    return rep


def _fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def print_report(rep: dict, mt: pd.DataFrame, f: dict | None) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print("\n== 1. Marginal targets ==")
    print(mt.to_string(index=False))
    if f is not None:
        e = f["edges"].copy()
        e["p_conditional"] = e["p_conditional"].map(lambda v: f"{v:.1e}")
        e["p_marginal"] = e["p_marginal"].map(lambda v: f"{v:.1e}")
        print("\n== 2a. Edge detectability (LRT of each parent given the other parents, oracle data) ==")
        print(e.to_string(index=False))
        lm = f["local_markov"]
        print(f"\n== 2b. Local Markov CI tests: {len(lm)} tests, "
              f"{int(lm['reject_bonferroni_0.05'].sum())} rejections at Bonferroni 0.05; "
              f"{int((lm['p'] < 0.01).sum())} raw p<0.01 (expected ~{0.01 * len(lm):.1f})")
        if lm["reject_bonferroni_0.05"].any():
            print(lm[lm["reject_bonferroni_0.05"]].to_string(index=False))
    d = rep["decoy"]
    print(f"\n== 3. Decoy: max |Spearman| = {d['max_abs_spearman']:.4f} (thr {d['threshold']:.3f}) ok={d['ok']}")
    print("\n== 4. Latent check ==")
    for k, v in rep["latent"].items():
        print(f"  {k}: {v}")
    print(f"\n== 5. MNAR check: {rep['mnar']}")
    r = rep["reversal"]
    print("\n== 6. Confounding reversal (probability scale, add-on vs CCRT) ==")
    for arm in ("PARPi", "ICI"):
        v = r[arm]
        print(f"  {arm}: SCM naive {v['scm_naive']:+.4f} vs true ATE {v['scm_true_ATE']:+.4f} | "
              f"sample naive {v['sample_naive']:+.4f} vs true {v['sample_true_ATE']:+.4f} | ok={v['scm_opposite_signs']}")
    print("\n== 7. Oracle ceilings for Response ==")
    for k, v in rep["oracle_ceilings"].items():
        if isinstance(v, dict):
            print(f"  {k}: AUROC {v['auroc']:.3f}  ECE {v['ece']:.3f}")
    if "baselines" in rep:
        print("\n== 8. Baselines ==")
        b = rep["baselines"]
        if "skipped" in b:
            print("  skipped:", b["skipped"])
        for alg in ("PC", "GES", "FCI"):
            if alg in b:
                print(f"  {alg}: " + ", ".join(f"{k}={_fmt(v)}" for k, v in b[alg].items() if not isinstance(v, (dict, list))))
