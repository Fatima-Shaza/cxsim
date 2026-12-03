"""S4 analysis: collate per-run caches, apply the pre-registered decision rule (prereg §6) verbatim, write §9 files.

    .venv/bin/python -m pipeline.s4_treatment.analyze --out results/s4_treatment
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CELLS = [(m, r) for m in ("MCAR", "MAR", "MNAR") for r in (0.3, 0.5)]
ARMS = ["PARPi", "ICI"]
SCALES = [1.0, 0.5]
PRIMARY = ["bn_g3"]
SECONDARY = ["bn_g1", "aipw_mi", "gcomp_mi", "aipw_mind", "aipw_cc"]
REFERENCE = ["aipw_complete", "bn_g1_complete", "aipw_oracle_u", "naive"]
OUTY = ["aipw_mi_ipcw", "aipw_mi_y", "bn_g1"]
E3_METHODS = ["bn_g3", "bn_g1", "aipw_mi", "aipw_cc"]
ORDER = {"supported": 2, "mixed": 1, "not supported": 0}


# --------------------------------------------------------------------------- collation
def collate(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    rows, diag, tip, missing = [], [], [], []
    for grid_dir, armset in ((out, "primary"), (out / "n20k", "n20k")):
        for job in ("main", "bng1", "bng3", "outy"):
            d = grid_dir / "cache" / job
            if not d.exists():
                continue
            for f in sorted(d.glob("*.json")):
                res = json.loads(f.read_text())
                for x in res["rows"]:
                    x["armset"] = armset if job != "outy" else f"outY_{x['ymode']}"
                    x["job"] = job
                    rows.append(x)
                for x in res["diag"]:
                    x["armset"] = armset if job != "outy" else f"outY_{x['ymode']}"
                    x["job"] = job
                    diag.append(x)
                for x in res["tip"]:
                    x["armset"] = armset
                    tip.append(x)
    R = pd.DataFrame(rows)
    for c in ("est", "se", "lo", "hi", "truth"):
        R[c] = pd.to_numeric(R[c], errors="coerce")
    return R, pd.DataFrame(diag), pd.DataFrame(tip), missing


# --------------------------------------------------------------------------- rule helpers
def wil_greater(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.all(x == 0):
        return 1.0
    return float(wilcoxon(x, alternative="greater").pvalue)


def wil_less(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.all(x == 0):
        return 1.0
    return float(wilcoxon(x, alternative="less").pvalue)


def holm(p: dict) -> dict:
    keys = sorted(p, key=lambda k: p[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def series(R, armset, method, arm, es, mode, rate, estimand):
    s = R[(R.armset == armset) & (R.method == method) & (R.arm == arm) & (R.es == es) & (R["mode"] == mode)
          & (np.isclose(R.rate, rate)) & (R.estimand == estimand)]
    if "delta" in s:
        s = s[s["delta"].isna()]
    return s.set_index("seed")["est"].astype(float)


def truth_mean(R, armset, method, arm, es, mode, rate, estimand) -> float:
    s = R[(R.armset == armset) & (R.method == method) & (R.arm == arm) & (R.es == es) & (R["mode"] == mode)
          & np.isclose(R.rate, rate) & (R.estimand == estimand)]
    return float(s.truth.mean()) if len(s) else np.nan


def family_verdict(cells: list[dict]) -> str:
    nt = sum(c["verdict"] == "not testable" for c in cells)
    if nt >= 4:
        return "not testable"
    t = [c["verdict"] for c in cells if c["verdict"] != "not testable"]
    if all(v == "supported" for v in t):
        return "supported"
    if all(v == "not supported" for v in t):
        return "not supported"
    return "mixed"


def decide(R, armset, method, arm, es, estimand="ATE", gate_armset="primary", use_naive_gate=True,
           cells=CELLS, endpoint="E1") -> tuple[list[dict], str]:
    out, pvals = [], {}
    for mode, rate in cells:
        th = series(R, armset, method, arm, es, mode, rate, estimand)
        orc = series(R, gate_armset, "aipw_oracle_u", arm, es, mode, rate, estimand)
        nav = series(R, gate_armset, "naive", arm, es, mode, rate, "ATE")
        ok = th.index.intersection(orc.index)
        ok = [s for s in ok if np.isfinite(th[s]) and np.isfinite(orc[s])]
        thv, orv = th.loc[ok].to_numpy(), orc.loc[ok].to_numpy()
        c = dict(endpoint=endpoint, armset=armset, method=method, arm=arm, es=es, mode=mode, rate=rate,
                 estimand=estimand, n_valid=len(ok), n_method=int(np.isfinite(th).sum()),
                 mean_est=float(np.mean(thv)) if len(ok) else np.nan,
                 mean_truth=truth_mean(R, armset, method, arm, es, mode, rate, estimand),
                 S=float(np.mean(thv > 0)) if len(ok) else np.nan,
                 S_oracle=float(np.mean(orv > 0)) if len(ok) else np.nan,
                 p_naive_less=wil_less(nav.to_numpy()) if use_naive_gate else np.nan,
                 mean_naive=float(nav.mean()) if use_naive_gate else np.nan,
                 p_oracle=wil_greater(orv), p_raw=wil_greater(thv) if len(ok) else np.nan)
        reasons = []
        if use_naive_gate and (c["p_naive_less"] >= 0.05 or c["mean_naive"] >= 0):
            reasons.append("naive not reversed")
        if c["p_oracle"] >= 0.05:
            reasons.append("oracle fails")
        if len(ok) < 24:
            reasons.append(f"only {len(ok)} valid seeds")
        c["not_testable_reason"] = "; ".join(reasons)
        c["testable"] = not reasons
        if c["testable"]:
            pvals[(mode, rate)] = c["p_raw"]
        out.append(c)
    ph = holm(pvals) if pvals else {}
    for c in out:
        c["p_holm"] = ph.get((c["mode"], c["rate"]), np.nan)
        c["E1b_S_ge_095"] = bool(c["S"] >= 0.95) if np.isfinite(c["S"]) else False
        if not c["testable"]:
            c["verdict"] = "not testable"
        elif c["mean_est"] <= 0:
            c["verdict"] = "not supported"
        elif c["p_holm"] < 0.05 and c["S"] >= c["S_oracle"] - 0.10:
            c["verdict"] = "supported"
        else:
            c["verdict"] = "partially supported"
    return out, family_verdict(out)


# --------------------------------------------------------------------------- summaries
def summarise(R: pd.DataFrame) -> pd.DataFrame:
    keys = ["armset", "method", "arm", "es", "mode", "rate", "estimand", "delta"]
    R = R.copy()
    if "delta" not in R:
        R["delta"] = np.nan
    R["delta"] = R["delta"].fillna(0.0).where(R.method == "aipw_mi_delta", np.nan)
    R["err"] = R.est - R.truth
    R["cover"] = np.where(np.isfinite(R.lo) & np.isfinite(R.hi), (R.lo <= R.truth) & (R.truth <= R.hi), np.nan)
    g = R.groupby(keys, dropna=False)
    S = g.agg(n=("est", lambda x: int(np.isfinite(x).sum())), mean_est=("est", "mean"), sd_est=("est", "std"),
              mean_truth=("truth", "mean"), bias=("err", "mean"),
              rmse=("err", lambda e: float(np.sqrt(np.nanmean(np.square(e))))),
              S=("est", lambda x: float(np.mean(np.asarray(x) > 0))),
              coverage=("cover", lambda c: float(np.nanmean(c)) if np.isfinite(c).any() else np.nan),
              mean_se=("se", "mean")).reset_index()
    nb = S[(S.method == "naive") & (S.estimand == "ATE")][["armset", "arm", "es", "mode", "rate", "bias"]]
    nb = nb.rename(columns={"bias": "bias_naive"})
    S = S.merge(nb, on=["armset", "arm", "es", "mode", "rate"], how="left")
    S["bias_reduction_vs_naive"] = np.where(S.estimand == "ATE", 1 - S.bias.abs() / S.bias_naive.abs(), np.nan)
    return S


def cost_of_missingness(R) -> pd.DataFrame:
    out = []
    P = R[(R.armset == "primary") & (R.estimand == "ATE")]
    for (m_mi, m_c) in (("aipw_mi", "aipw_complete"), ("bn_g1", "bn_g1_complete")):
        for arm in ARMS:
            for es in SCALES:
                for mode, rate in CELLS:
                    sel = (P.arm == arm) & (P.es == es) & (P["mode"] == mode) & np.isclose(P.rate, rate)
                    a = P[sel & (P.method == m_mi)].set_index("seed")
                    b = P[sel & (P.method == m_c)].set_index("seed")
                    ix = a.index.intersection(b.index)
                    d = (a.loc[ix, "est"] - a.loc[ix, "truth"]).abs() - (b.loc[ix, "est"] - b.loc[ix, "truth"]).abs()
                    out.append(dict(pair=f"{m_mi} - {m_c}", arm=arm, es=es, mode=mode, rate=rate, n=len(ix),
                                    mean_abs_err_diff=float(d.mean()), median=float(d.median()),
                                    share_worse=float((d > 0).mean()), lt_001=bool(abs(d.mean()) < 0.01)))
    return pd.DataFrame(out)


def tipping(T: pd.DataFrame) -> pd.DataFrame:
    """Per run: delta* = smallest |delta| at which the PARPi ATE sign or the CATE ordering changes vs delta = 0."""
    out = []
    for run, g in T[T.armset == "primary"].groupby("run"):
        g = g.sort_values("delta", ascending=False)        # 0, -0.5, ..., -2
        b = g.iloc[0]
        s0, o0 = np.sign(b.ATE), b.CATEp > b.CATEm
        dstar, what = np.nan, ""
        for _, x in g.iloc[1:].iterrows():
            ch = []
            if np.sign(x.ATE) != s0:
                ch.append("ATE sign")
            if (x.CATEp > x.CATEm) != o0:
                ch.append("CATE ordering")
            if ch:
                dstar, what = x.delta, "+".join(ch)
                break
        row = {k: b[k] for k in ("run", "mode", "rate", "es", "seed", "delta_true", "p_brca_untested_true",
                                 "p_brca_untested_mar")}
        for _, x in g.iterrows():
            row[f"ATE_d{x.delta:+.1f}"] = x.ATE
            row[f"CATEdiff_d{x.delta:+.1f}"] = x.CATEp - x.CATEm
        row.update(delta_star=dstar, change=what, delta_true_in_grid=bool(-2.0 <= b.delta_true <= 0.0))
        out.append(row)
    return pd.DataFrame(out)


def large_sample(R, cells_primary: pd.DataFrame) -> pd.DataFrame:
    out = []
    N = R[(R.armset == "n20k") & (R.estimand == "ATE")]
    for (method, arm, es, mode, rate), g in N.groupby(["method", "arm", "es", "mode", "rate"]):
        g = g[g.get("delta", pd.Series(np.nan, index=g.index)).isna()] if "delta" in g else g
        x = g.est.to_numpy(float)
        x = x[np.isfinite(x)]
        pc = cells_primary[(cells_primary.method == method) & (cells_primary.arm == arm) & (cells_primary.es == es)
                           & (cells_primary["mode"] == mode) & np.isclose(cells_primary.rate, rate)
                           & (cells_primary.endpoint == "E1")]
        if not len(x):          # aipw_mi_delta: only delta-shifted rows exist (tipping point), no plain estimate
            continue
        v4k = pc.verdict.iloc[0] if len(pc) else "n/a (reference, no verdict)"
        mean = float(x.mean())
        if mean <= 0:
            interp = "persistent (bias-driven) reversal"
        elif v4k in ("not supported", "partially supported"):
            interp = "noise-limited"
        elif v4k == "supported":
            interp = "correct sign at both N"
        else:
            interp = f"positive mean at N=20k (N=4000 cell: {v4k})"
        out.append(dict(method=method, arm=arm, es=es, mode=mode, rate=rate, n=len(x), mean_est=mean,
                        mean_truth=float(g.truth.mean()), bias=float(np.nanmean(g.est - g.truth)),
                        S=float(np.mean(x > 0)) if len(x) else np.nan, verdict_at_n4000=v4k,
                        interpretation=interp))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/s4_treatment")
    args = ap.parse_args(argv)
    out = Path(args.out)
    R, D, T, _ = collate(out)
    R.to_csv(out / "runs.csv", index=False)
    D.to_csv(out / "diagnostics.csv", index=False)
    S = summarise(R)
    S.to_csv(out / "summary.csv", index=False)

    cells, fams = [], []
    def add(fam_cells, verdict, role, **kw):
        cells.extend(dict(c, role=role) for c in fam_cells)
        f = fam_cells[0]
        fams.append(dict(endpoint=f["endpoint"], armset=f["armset"], method=f["method"], arm=f["arm"], es=f["es"],
                         role=role, verdict=verdict,
                         n_testable=sum(c["verdict"] != "not testable" for c in fam_cells),
                         cells=", ".join(f"{c['mode']}{c['rate']}:{c['verdict']}" for c in fam_cells), **kw))

    for method in PRIMARY + SECONDARY + REFERENCE:
        if method in ("naive", "aipw_oracle_u"):
            continue
        role = "primary" if method in PRIMARY else ("secondary" if method in SECONDARY else "reference")
        for arm in ARMS:
            for es in SCALES:
                c, v = decide(R, "primary", method, arm, es)
                add(c, v, role)
    for ym in ("MAR", "MNAR"):
        for method in OUTY:
            for arm in ARMS:
                c, v = decide(R, f"outY_{ym}", method, arm, 1.0, cells=CELLS)
                add(c, v, f"secondary (outcome-missingness {ym}-outcome)")
    for arm in ARMS:
        for es in SCALES:
            c, v = decide(R, "primary", "pci_mnar", arm, es, cells=[("MNAR", 0.3), ("MNAR", 0.5)])
            add(c, "descriptive", "exploratory (MNAR only)", rule_family_verdict=v)
    for method in E3_METHODS:
        for arm in ARMS:
            for es in SCALES:
                c, v = decide(R, "primary", method, arm, es, estimand="CATEdiff", use_naive_gate=False,
                              endpoint="E3")
                add(c, v, "secondary (E3)" if method != "aipw_cc" else "comparator (E3)")
    C, Fm = pd.DataFrame(cells), pd.DataFrame(fams)
    C.to_csv(out / "decisions_cells.csv", index=False)
    Fm.to_csv(out / "decisions_families.csv", index=False)

    prim = Fm[(Fm.role == "primary") & (Fm.endpoint == "E1")]
    tv = [v for v in prim.verdict if v != "not testable"]
    claim = "not testable" if not tv else min(tv, key=lambda v: ORDER[v])
    headline = {"claim": "TTE + explicit hidden-confounder edges eliminate confounding reversals (brief §3)",
                "claim_verdict": claim,
                "primary_families": {f"bn_g3 {r.arm} es{r.es}": r.verdict for r in prim.itertuples()},
                "n_runs_primary": int(R[R.armset == "primary"].run.nunique()),
                "n_runs_n20k": int(R[R.armset == "n20k"].run.nunique())}
    sec = Fm[(Fm.endpoint == "E1") & (Fm.role != "primary")]
    headline["secondary_families"] = {f"{r.method} [{r.armset}] {r.arm} es{r.es}": r.verdict
                                      for r in sec.itertuples()}
    e3 = Fm[Fm.endpoint == "E3"]
    headline["E3_families"] = {f"{r.method} {r.arm} es{r.es}": r.verdict for r in e3.itertuples()}
    (out / "headline.json").write_text(json.dumps(headline, indent=1))

    if len(T):
        TP = tipping(T)
        TP.to_csv(out / "tipping_point.csv", index=False)
    cost_of_missingness(R).to_csv(out / "cost_of_missingness.csv", index=False)
    if (R.armset == "n20k").any():
        large_sample(R, C).to_csv(out / "large_sample.csv", index=False)
    print(json.dumps({k: headline[k] for k in ("claim_verdict", "primary_families")}, indent=1))


if __name__ == "__main__":
    main()
