"""S4 runner: every pre-registered method for one cxsim run, one job type at a time; process pool over (job, run).

Jobs (each writes one JSON per run under <out>/cache/<job>/, so an interrupted grid resumes where it stopped):
    main   naive, aipw_mi, gcomp_mi, aipw_mind, aipw_cc, aipw_mi_delta, aipw_complete, aipw_oracle_u, pci_mnar
    bng1   bn_g1 (+ 50-resample bootstrap) and bn_g1_complete
    bng3   bn_g3 (latent U, 5 EM restarts; no CI)
    outy   outcome-missingness arm (§5.5): aipw_mi_ipcw, aipw_mi_y, bn_g1 under MAR- and MNAR-outcome

    OMP_NUM_THREADS=1 .venv/bin/python -m pipeline.s4_treatment.runner --grid primary --jobs main bng1 bng3 outy
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from pipeline.s1b_v2.data import Discretiser

from . import bn_do
from .cohort import ARMS, DELIVERY, ERA, HRD_CUT, Scaler, design, load, modifiers, numeric_frame
from .estimators import (CLIP, aipw_blocks, estimands_from_blocks, folds_for, gcomp, naive, outcome, pci,
                         propensity)
from .mice import mice, rubin
from .models import logit_fit, logit_predict
from .outmiss import mask_outcome

M_IMP = 20
DELTAS = [-0.5, -1.0, -1.5, -2.0]
N_BOOT_BN = 50
RUNS = Path("/home/ubuntu/cxsim/runs")


# --------------------------------------------------------------------------- helpers
def ident(r, path) -> dict:
    return dict(run=Path(path).name, suite=Path(path).parent.name, n=r.run.n, mode=r.run.mode, rate=r.run.rate,
                es=r.run.effect_scale, seed=r.seed)


def truth_for(r, arm, estimand, trim=None, rows=None):
    E = r.eligible(arm)
    if estimand == "ATE_trim":
        d = r.ite(arm)[E]
        return float(d[trim].mean()) if trim is not None and trim.any() else np.nan
    if estimand == "ATE_tested":
        d = r.ite(arm)[E]
        return float(d[rows].mean())
    return r.truths(arm)[estimand]


def emit(rows, base, method, arm, res: dict, r, trim=None, extra=None, ci=None):
    """res: {estimand: (est, se)}; ci: {estimand: (lo, hi)} overrides the Wald interval."""
    for k, (est, se) in res.items():
        if k.startswith("_"):
            continue
        lo, hi = (ci or {}).get(k, (est - 1.96 * se, est + 1.96 * se))
        rows.append(dict(base, method=method, arm=arm, estimand=k, est=est, se=se, lo=lo, hi=hi,
                         truth=truth_for(r, arm, k, trim), **(extra or {})))


def pool(per_imp: list[dict]) -> tuple[dict, dict]:
    """Rubin-pool {estimand: (est, var)} over imputations -> ({estimand: (est, total var)}, {estimand: fmi})."""
    keys = per_imp[0].keys()
    out, fmi = {}, {}
    for k in keys:
        p = rubin([d[k][0] for d in per_imp], [d[k][1] for d in per_imp])
        out[k], fmi[k] = (p["est"], p["se"] ** 2), p["fmi"]
    return out, fmi


def smd(X, T, a, w):
    s = (T == a) | (T == 0)
    out = []
    for j in range(X.shape[1]):
        x = X[s, j]
        t, ww = T[s], w[s]
        m1 = np.average(x[t == a], weights=ww[t == a]); m0 = np.average(x[t == 0], weights=ww[t == 0])
        sd = np.sqrt((x[t == a].var() + x[t == 0].var()) / 2)
        out.append(0.0 if sd == 0 else (m1 - m0) / sd)
    return np.array(out)


def aipw_mi_arm(imps_E, sc, T, Y, a, e, folds, arm, trim, r_obs=None, pi=None, fit_rows=None, w_fit=None):
    per, per_fmi_src = [], []
    for G in imps_E:
        Xo, _ = design(G, sc, "value")
        mods = modifiers(G, "value")
        Yi = G["Response"].to_numpy(float) if Y is None else Y
        mua, mu0 = outcome(Xo, mods, T, Yi, folds, a, w=w_fit, fit_rows=fit_rows)
        b = aipw_blocks(T, Yi, a, e, mua, mu0, r_obs, pi)
        strata = strata_from(G, arm)
        per.append(estimands_from_blocks(b, strata, trim))
    return pool(per)


def strata_from(G, arm):
    if arm == "PARPi":
        return (G["HRD_Score"].to_numpy(float) >= HRD_CUT).astype(int)
    return (G["PD_L1_CPS"].to_numpy(float) >= 1).astype(int)


# --------------------------------------------------------------------------- job: main
def job_main(path: str) -> dict:
    t0 = time.time()
    r = load(path)
    base = ident(r, path)
    F, Fo = numeric_frame(r.obs), numeric_frame(r.orc)
    sc, sco = Scaler(F), Scaler(Fo)
    T, Y = F["T"].to_numpy(int), F["Response"].to_numpy(float)
    imps = mice(F, sc, m=M_IMP, seed=r.seed)
    rows, diag, tip = [], [], []
    year = F["Diagnosis_Year"].to_numpy(int)
    era = np.where(year >= 2021, "2021+", np.where(year >= 2018, "2018-20", "pre2018"))
    md = dict(base, arm="all", kind="masking")
    for t in range(3):
        for e_ in ("pre2018", "2018-20", "2021+"):
            s = (T == t) & (era == e_)
            md[f"panel_masked_T{t}_{e_}"] = float((F["Panel_Ordered"][s] == 0).mean()) if s.any() else np.nan
            md[f"pdl1_masked_T{t}_{e_}"] = float((F["PDL1_Ordered"][s] == 0).mean()) if s.any() else np.nan
    diag.append(md)

    for arm, a in ARMS.items():
        E = r.eligible(arm)
        TE, YE = T[E], Y[E]
        FE, FoE = F[E].reset_index(drop=True), Fo[E].reset_index(drop=True)
        impsE = [G[E].reset_index(drop=True) for G in imps]
        folds = folds_for(E.sum(), r.seed)
        Xp, pn = design(FE, sc, "pair")
        e = propensity(Xp, TE, folds)
        trim = (e[:, a] >= 0.1) & (e[:, a] <= 0.9)

        est, se = naive(TE, YE, a)
        emit(rows, base, "naive", arm, {"ATE": (est, se)}, r)

        res, fmi = aipw_mi_arm(impsE, sc, TE, YE, a, e, folds, arm, trim)
        emit(rows, base, "aipw_mi", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim)
        for k in rows[-len(res):]:
            k["fmi"] = fmi[k["estimand"]]

        rng = np.random.default_rng([r.seed, a, 77])
        per = []
        for G in impsE:
            Xo, _ = design(G, sc, "value")
            per.append(gcomp(Xo, modifiers(G, "value"), TE, YE, a, rng, 100, strata_from(G, arm), trim))
        res, fmi = pool(per)
        emit(rows, base, "gcomp_mi", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim)

        # missing-indicator: masked cells -> 0 / reference, gated by the indicator, in both nuisance models
        Xm, _ = design(FE, sc, "mind")
        mua, mu0 = outcome(Xm, modifiers(FE, "mind"), TE, YE, folds, a)
        b = aipw_blocks(TE, YE, a, e, mua, mu0)
        res = estimands_from_blocks(b, None, trim)
        emit(rows, base, "aipw_mind", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim)

        # complete case: tested for the arm's marker
        ind = "Panel_Ordered" if arm == "PARPi" else "PDL1_Ordered"
        cc = FE[ind].to_numpy(int) == 1
        Fc = FE[cc].reset_index(drop=True)
        fc = folds_for(cc.sum(), r.seed)
        Xc, _ = design(Fc, sc, "mind")
        ec = propensity(Xc, TE[cc], fc)
        mua, mu0 = outcome(Xc, modifiers(Fc, "mind"), TE[cc], YE[cc], fc, a)
        b = aipw_blocks(TE[cc], YE[cc], a, ec, mua, mu0)
        trc = (ec[:, a] >= 0.1) & (ec[:, a] <= 0.9)
        res = estimands_from_blocks(b, strata_from(Fc, arm), trc)
        trim_full = np.zeros(E.sum(), bool); trim_full[np.flatnonzero(cc)[trc]] = True
        emit(rows, base, "aipw_cc", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim_full)
        est_cc, var_cc = res["ATE"]
        rows.append(dict(base, method="aipw_cc", arm=arm, estimand="ATE_tested", est=est_cc, se=np.sqrt(var_cc),
                         lo=est_cc - 1.96 * np.sqrt(var_cc), hi=est_cc + 1.96 * np.sqrt(var_cc),
                         truth=float(r.ite(arm)[E][cc].mean())))

        # complete data (no masking, no U): pair-coded propensity is identical to the observed one
        Xv, _ = design(FoE, sco, "value")
        mua, mu0 = outcome(Xv, modifiers(FoE, "value"), TE, YE, folds, a)
        b = aipw_blocks(TE, YE, a, e, mua, mu0)
        res = estimands_from_blocks(b, r.true_modifier(arm)[E], trim)
        emit(rows, base, "aipw_complete", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim)

        # oracle: true U_access added, no masking
        XpU, _ = design(FoE, sco, "pair", with_u=True)
        eU = propensity(XpU, TE, folds)
        XvU, _ = design(FoE, sco, "value", with_u=True)
        mua, mu0 = outcome(XvU, modifiers(FoE, "value"), TE, YE, folds, a)
        b = aipw_blocks(TE, YE, a, eU, mua, mu0)
        trU = (eU[:, a] >= 0.1) & (eU[:, a] <= 0.9)
        res = estimands_from_blocks(b, r.true_modifier(arm)[E], trU)
        emit(rows, base, "aipw_oracle_u", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trU)

        # proximal 2SLS, MNAR only: Z = PDL1_Ordered, W = Hemoglobin
        if r.run.mode == "MNAR":
            rngp = np.random.default_rng([r.seed, a, 91])
            per = []
            for G in impsE:
                Xg, names = design(G, sc, "value")
                keep = [j for j, nm in enumerate(names) if nm not in ("Hemoglobin", "PDL1_Ordered")]
                per.append({"ATE": pci(G["PDL1_Ordered"].to_numpy(float), G["Hemoglobin"].to_numpy(float), TE,
                                       Xg[:, keep], YE, a, rngp, 200)})
            res, _ = pool(per)
            emit(rows, base, "pci_mnar", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r)

        # diagnostics (§5.6), from the primary aipw_mi propensity
        ea_c, e0_c = np.clip(e[:, a], CLIP, 1), np.clip(e[:, 0], CLIP, 1)
        w = np.where(TE == a, 1 / ea_c, np.where(TE == 0, 1 / e0_c, 0.0))
        s_w, s_u = smd(Xp, TE, a, w), smd(Xp, TE, a, np.ones(len(TE)))
        diag.append(dict(base, arm=arm, kind="aipw", n_E=int(E.sum()), n_treated=int((TE == a).sum()),
                         share_e_lt_001=float((e[:, a] < 0.01).mean()), share_e_gt_099=float((e[:, a] > 0.99).mean()),
                         n_near_positivity=int(((e[:, a] < CLIP) | (e[:, 0] < CLIP)).sum()),
                         n_trim=int(trim.sum()), smd_max_weighted=float(np.abs(s_w).max()),
                         smd_max_unweighted=float(np.abs(s_u).max()),
                         smd_panel_weighted=float(s_w[pn.index("Panel_Ordered")]),
                         smd_pdl1_weighted=float(s_w[pn.index("PDL1_Ordered")]),
                         fmi_ATE=float(rows_fmi(rows, arm)),
                         masked_panel_E=float((FE["Panel_Ordered"] == 0).mean()),
                         masked_pdl1_E=float((FE["PDL1_Ordered"] == 0).mean())))

        # tipping point (§5.3): delta-adjusted MI of BRCA1_2 among the untested, PARPi only
        if arm == "PARPi":
            base_rows = {x["estimand"]: x["est"] for x in rows if x["method"] == "aipw_mi" and x["arm"] == arm}
            tip.append(dict(base, delta=0.0, ATE=base_rows["ATE"], CATEp=base_rows["CATE+"],
                            CATEm=base_rows["CATE-"]))
            for dlt in DELTAS:
                imps_d = mice(F, sc, m=M_IMP, seed=r.seed, delta=dlt)
                res, _ = aipw_mi_arm([G[E].reset_index(drop=True) for G in imps_d], sc, TE, YE, a, e, folds, arm,
                                     trim)
                emit(rows, base, "aipw_mi_delta", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim,
                     extra={"delta": dlt})
                tip.append(dict(base, delta=dlt, ATE=res["ATE"][0], CATEp=res["CATE+"][0], CATEm=res["CATE-"][0]))
            untested = F["Panel_Ordered"].to_numpy(int) == 0
            p_true = Fo["BRCA1_2"].to_numpy(float)[untested].mean()
            p_mar = np.mean([G["BRCA1_2"].to_numpy(float)[untested].mean() for G in imps])
            lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
            for t_ in tip:
                t_.update(delta_true=float(lg(p_true) - lg(p_mar)), p_brca_untested_true=float(p_true),
                          p_brca_untested_mar=float(p_mar))
    return {"rows": rows, "diag": diag, "tip": tip, "seconds": time.time() - t0}


def rows_fmi(rows, arm):
    for x in rows:
        if x["method"] == "aipw_mi" and x["arm"] == arm and x["estimand"] == "ATE":
            return x.get("fmi", np.nan)
    return np.nan


# --------------------------------------------------------------------------- jobs: BN
def _bn_rows(rows, base, method, r, bn, nodes, Xd, T, extra=None, boot=None):
    for arm, a in ARMS.items():
        E = r.eligible(arm)
        c = bn_do.contrasts(bn, nodes, Xd, E, T, arm, a)
        trim = c["_trim"]
        ci = {}
        res = {}
        for k in ("ATE", "ATT", "CATE+", "CATE-", "CATEdiff", "ATE_trim"):
            se = np.nan
            if boot is not None and k in boot[arm]:
                bs = np.asarray(boot[arm][k], float)
                bs = bs[np.isfinite(bs)]
                if len(bs) > 1:
                    se = float(bs.std(ddof=1))
                    ci[k] = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)))
            res[k] = (c[k], se)
        if not ci:
            ci = {k: (np.nan, np.nan) for k in res}
        emit(rows, base, method, arm, res, r, trim, extra=extra, ci=ci)


def _em_diag(base, method, bn, secs):
    return dict(base, arm="all", kind="em", method=method, n_iter=bn.n_iter,
                final_loglik_per_row=bn.history[-1] if bn.history else np.nan,
                converged=bool(bn.n_iter < 200), logit_cpds=",".join(bn.logit_nodes()), seconds=round(secs, 1))


def job_bng1(path: str, n_boot: int = N_BOOT_BN) -> dict:
    t0 = time.time()
    r = load(path)
    base = ident(r, path)
    disc = Discretiser.fit(r.obs)
    Xd, Xo = disc.transform(r.obs), disc.transform(r.orc)
    T = r.trt()
    rows, diag = [], []
    t1 = time.time()
    bn, nodes = bn_do.fit("G1", path, Xd)
    diag.append(_em_diag(base, "bn_g1", bn, time.time() - t1))
    boot = {arm: {} for arm in ARMS}
    rng = np.random.default_rng([r.seed, 4242])
    n_fail = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(Xd), len(Xd))
        try:
            bb, nb = bn_do.fit("G1", path, Xd[idx])
            for arm, a in ARMS.items():
                c = bn_do.contrasts(bb, nb, Xd[idx], r.eligible(arm)[idx], T[idx], arm, a, with_prop=False)
                for k in ("ATE", "ATT", "CATE+", "CATE-", "CATEdiff"):
                    boot[arm].setdefault(k, []).append(c[k])
        except Exception:
            n_fail += 1
    _bn_rows(rows, base, "bn_g1", r, bn, nodes, Xd, T, boot=boot)
    diag[-1]["boot_failures"] = n_fail
    t1 = time.time()
    bnc, nodes = bn_do.fit("G1", path, Xo)
    diag.append(_em_diag(base, "bn_g1_complete", bnc, time.time() - t1))
    _bn_rows(rows, base, "bn_g1_complete", r, bnc, nodes, Xo, T)
    return {"rows": rows, "diag": diag, "tip": [], "seconds": time.time() - t0}


def job_bng3(path: str) -> dict:
    t0 = time.time()
    r = load(path)
    base = ident(r, path)
    Xd = Discretiser.fit(r.obs).transform(r.obs)
    T = r.trt()
    rows, diag = [], []
    bn, nodes = bn_do.fit("G3", path, Xd)
    diag.append(_em_diag(base, "bn_g3", bn, time.time() - t0))
    _bn_rows(rows, base, "bn_g3", r, bn, nodes, Xd, T)
    return {"rows": rows, "diag": diag, "tip": [], "seconds": time.time() - t0}


# --------------------------------------------------------------------------- job: outcome missingness
def job_outy(path: str) -> dict:
    t0 = time.time()
    r = load(path)
    rows, diag = [], []
    T = r.trt()
    for ymode in ("MAR", "MNAR"):
        base = dict(ident(r, path), ymode=ymode)
        miss = mask_outcome(r.obs, ymode, r.seed)
        obs = r.obs.copy()
        obs.loc[miss, "Response"] = np.nan
        F = numeric_frame(obs)
        sc = Scaler(F)
        Y = F["Response"].to_numpy(float)
        R = (~miss).astype(float)
        diag.append(dict(base, arm="all", kind="outcome_mask", rate=float(miss.mean()),
                         rate_among_Y0=float(miss[r.obs["Response"] == 0].mean()),
                         rate_among_Y1=float(miss[r.obs["Response"] == 1].mean())))
        imps = mice(F, sc, m=M_IMP, seed=r.seed, targets_extra=("Response",))
        for arm, a in ARMS.items():
            E = r.eligible(arm)
            TE, YE, RE = T[E], Y[E], R[E]
            FE = F[E].reset_index(drop=True)
            impsE = [G[E].reset_index(drop=True) for G in imps]
            folds = folds_for(E.sum(), r.seed)
            Xp, _ = design(FE, sc, "pair")
            e = propensity(Xp, TE, folds)
            trim = (e[:, a] >= 0.1) & (e[:, a] <= 0.9)
            # IPCW: observation model on X, Treatment and the delivery nodes, cross-fitted, per imputation
            per = []
            for G in impsE:
                Xo, _ = design(G, sc, "value")
                Th = np.column_stack([TE == 1, TE == 2]).astype(float)
                Dv = np.hstack([Xo, Th, G[["Brachytherapy", "OTT_over_56d"]].to_numpy(float),
                                sc.z(G, "Cisplatin_Cycles")[:, None]])
                pi = np.zeros(len(TE))
                for k in np.unique(folds):
                    tr, te = folds != k, folds == k
                    pi[te] = logit_predict(logit_fit(Dv[tr], RE[tr]), Dv[te])
                pi = np.clip(pi, CLIP, 1.0)
                mods = modifiers(G, "value")
                mua, mu0 = outcome(Xo, mods, TE, YE, folds, a, w=1 / pi, fit_rows=RE == 1)
                b = aipw_blocks(TE, YE, a, e, mua, mu0, RE, pi)
                per.append(estimands_from_blocks(b, strata_from(G, arm), trim))
            res, _ = pool(per)
            emit(rows, base, "aipw_mi_ipcw", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim)
            res, _ = aipw_mi_arm(impsE, sc, TE, None, a, e, folds, arm, trim)
            emit(rows, base, "aipw_mi_y", arm, {k: (v[0], np.sqrt(v[1])) for k, v in res.items()}, r, trim)
        disc = Discretiser.fit(obs)
        Xd = disc.transform(obs)
        t1 = time.time()
        bn, nodes = bn_do.fit("G1", path, Xd)
        diag.append(_em_diag(base, "bn_g1", bn, time.time() - t1))
        _bn_rows(rows, base, "bn_g1", r, bn, nodes, Xd, T)
    return {"rows": rows, "diag": diag, "tip": [], "seconds": time.time() - t0}


JOBS = {"main": job_main, "bng1": job_bng1, "bng3": job_bng3, "outy": job_outy}
COST = {"main": 1000, "bng3": 100, "bng1": 10, "outy": 4}   # queue priority: main first (early checks), then longest-first


# --------------------------------------------------------------------------- grids
def grid(name: str) -> list[str]:
    out = []
    if name == "primary":
        for root, seeds in (("suite_v2", range(1, 11)), ("suite_v2_ext", range(11, 31)),
                            ("suite_v2_ext_es05", range(11, 31))):
            for d in sorted((RUNS / root).iterdir()):
                if d.is_dir() and "_n4000_" in d.name and int(d.name.split("seed")[-1]) in seeds:
                    out.append(str(d))
    elif name == "n20k":
        out = [str(d) for d in sorted((RUNS / "suite_v2_n20k").iterdir()) if d.is_dir()]
    else:
        raise ValueError(name)
    return out


def _run(job, path, out):
    f = Path(out) / "cache" / job / (Path(path).name + ".json")
    if f.exists():
        return "cached"
    res = JOBS[job](path)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.rename(f)
    return f"{res['seconds']:.0f}s"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="primary")
    ap.add_argument("--jobs", nargs="+", default=["main", "bng1", "bng3", "outy"])
    ap.add_argument("--out", default="results/s4_treatment")
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--filter", default="")
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    runs = [p for p in grid(args.grid) if args.filter in Path(p).name]
    out = Path(args.out) / (args.grid if args.grid != "primary" else "")
    tasks = []
    for job in args.jobs:
        for p in runs:
            if job == "outy" and "_es1_" not in Path(p).name:
                continue                                # §5.5: es 1.0 cells only
            if not (out / "cache" / job / (Path(p).name + ".json")).exists():
                tasks.append((job, p))
    tasks.sort(key=lambda t: -COST[t[0]])
    print(f"{len(tasks)} tasks ({args.grid}: {len(runs)} runs; jobs {args.jobs})", flush=True)
    t0 = time.time()
    fails = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_run, j, p, str(out)): (j, p) for j, p in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            j, p = futs[f]
            try:
                msg = f.result()
            except Exception:
                msg = "FAILED"
                fails.append({"job": j, "path": p, "error": traceback.format_exc()})
            print(f"[{i}/{len(tasks)}] {j} {Path(p).name} {msg} (elapsed {time.time() - t0:.0f}s)", flush=True)
    ff = out / f"failures_{'_'.join(args.jobs)}.json"
    ff.parent.mkdir(parents=True, exist_ok=True)
    ff.write_text(json.dumps(fails, indent=1))
    print(f"done: {len(tasks)} tasks, {len(fails)} failures, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
