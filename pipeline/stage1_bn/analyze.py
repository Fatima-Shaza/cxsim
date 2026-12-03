"""Stage 1 analysis: summary.csv, pre-registered decision rule (prereg §3 as amended by Amendment 1), report tables.

    .venv/bin/python -m pipeline.stage1_bn.analyze
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CELLS = [(m, r) for m in ("MCAR", "MAR", "MNAR") for r in (0.3, 0.5)]
METRICS = ["ece", "excess_ece_bayes", "excess_ece_null", "ece_null", "auroc", "brier", "cal_slope",
           "cal_intercept", "bias", "mean_p", "prevalence", "n_eval"]
KEYS = ["n", "effect_scale", "mode", "rate", "split", "method", "endpoint", "subgroup"]


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj.tolist()


def seed_set(df: pd.DataFrame, which: str) -> pd.DataFrame:
    return df[df.seed <= 10] if which == "seeds1-10" else df


def primary_frame(runs: pd.DataFrame, endpoint: str, which: str) -> pd.DataFrame:
    d = runs[(runs.n == 4000) & (runs.effect_scale == 1.0) & (runs.split == "random") &
             (runs.endpoint == endpoint) & (runs.subgroup == "PO0")]
    return seed_set(d, which)


def compare(d: pd.DataFrame, bn: str, base: str, excess_col: str, metric: str = "ece", holm_correct=True,
            gate=True) -> pd.DataFrame:
    rows = []
    for mode, rate in CELLS:
        c = d[(d["mode"] == mode) & (d.rate == rate)]
        a = c[c.method == base].set_index("seed")
        b = c[c.method == bn].set_index("seed")
        seeds = a.index.intersection(b.index)
        a, b = a.loc[seeds], b.loc[seeds]
        eb, ebn = a[metric].to_numpy(), b[metric].to_numpy()
        exb = a[excess_col].to_numpy()
        r_max = exb.mean() / a["ece"].mean()
        p_gate = wilcoxon(exb, alternative="greater").pvalue if len(exb) else np.nan
        R = (eb.mean() - ebn.mean()) / eb.mean()
        R_perseed = np.mean((eb - ebn) / eb)
        diff = eb - ebn
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        rows.append(dict(mode=mode, rate=rate, baseline=base, method=bn, n_seeds=len(seeds),
                         base_mean=eb.mean(), base_sd=eb.std(ddof=1), bn_mean=ebn.mean(), bn_sd=ebn.std(ddof=1),
                         base_excess_mean=exb.mean(), base_excess_sd=exb.std(ddof=1),
                         R_max=r_max, p_gate=p_gate, R=R, R_mean_perseed=R_perseed, p=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.tolist()) if holm_correct else out.p
    out["testable"] = (out.R_max >= 0.30) & (out.p_gate < 0.05) if gate else True
    out["verdict"] = [cell_verdict(t, R, ph) for t, R, ph in zip(out.testable, out.R, out.p_holm)]
    return out


def cell_verdict(testable, R, p_holm) -> str:
    if not testable:
        return "not testable"
    if R >= 0.30 and p_holm < 0.05:
        return "supported"
    if (0.10 <= R < 0.30 and p_holm < 0.05) or (R >= 0.30 and p_holm >= 0.05):
        return "partially supported"
    return "not supported"


def family_verdict(cells: pd.DataFrame) -> str:
    v = cells.verdict.tolist()
    if sum(x == "not testable" for x in v) >= 4:
        return "not testable"
    t = [x for x in v if x != "not testable"]
    if all(x == "supported" for x in t):
        return "supported"
    if all(x == "not supported" for x in t):
        return "not supported"
    return "mixed"


def headline(v1: str, v2: str) -> str:
    if "not testable" in (v1, v2):
        return "not testable"
    rank = {"supported": 2, "mixed": 1, "not supported": 0}
    return min((v1, v2), key=rank.get)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for which in ("all", "seeds1-10"):
        d = runs if which == "all" else runs[runs.seed <= 10]
        if which == "seeds1-10":  # only meaningful as a replicate where >10 seeds exist
            d = d[(d.n == 4000) & (d.effect_scale == 1.0)]
        g = d.groupby(KEYS, dropna=False)
        m = g[METRICS].mean().add_suffix("_mean")
        s = g[METRICS].std(ddof=1).add_suffix("_sd")
        o = pd.concat([m, s], axis=1)
        o.insert(0, "n_seeds", g.size())
        o.insert(0, "seeds", which)
        parts.append(o.reset_index())
    return pd.concat(parts, ignore_index=True)


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def cell_table(summ: pd.DataFrame, endpoint, subgroup, methods, metric, split="random", seeds="all", n=4000,
               es=1.0, d=3) -> str:
    s = summ[(summ.seeds == seeds) & (summ.n == n) & (summ.effect_scale == es) & (summ.split == split) &
             (summ.endpoint == endpoint) & (summ.subgroup == subgroup)]
    hdr = "| method | " + " | ".join(f"{m} {r}" for m, r in CELLS) + " |"
    lines = [hdr, "|---" * (len(CELLS) + 1) + "|"]
    for meth in methods:
        row = [meth]
        for mode, rate in CELLS:
            x = s[(s.method == meth) & (s["mode"] == mode) & (s.rate == rate)]
            row.append(fmt(x[f"{metric}_mean"].iloc[0], x[f"{metric}_sd"].iloc[0], d) if len(x) else "–")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def ceilings_table(idx: pd.DataFrame) -> str:
    s = idx[(idx.n == 4000) & (idx.effect_scale == 1.0)]
    lines = ["| ceiling | " + " | ".join(f"{m} {r}" for m, r in CELLS) + " |", "|---" * 7 + "|"]
    for tag, lab in (("a", "(a) Bayes-optimal with U"), ("b", "(b) true obs. parents, complete"),
                     ("c", "(c) true obs. parents, with missingness")):
        for met in ("auroc", "ece"):
            row = [f"{lab} {met.upper()}"]
            for mode, rate in CELLS:
                x = s[(s.missingness_mode == mode) & (s.target_missing_rate == rate)][f"ceiling_{tag}_{met}"]
                row.append(fmt(x.mean(), x.std(ddof=1)))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def cmp_table(c: pd.DataFrame) -> str:
    cols = ["mode", "rate", "n_seeds", "base", "bn", "base_excess", "R_max", "p_gate", "R", "R_mean_perseed",
            "p", "p_holm", "verdict"]
    lines = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for _, r in c.iterrows():
        lines.append("| " + " | ".join([
            r["mode"], f"{r.rate}", f"{r.n_seeds}", fmt(r.base_mean, r.base_sd), fmt(r.bn_mean, r.bn_sd),
            fmt(r.base_excess_mean, r.base_excess_sd), f"{r.R_max:.2f}", f"{r.p_gate:.3g}", f"{r.R:+.2f}",
            f"{r.R_mean_perseed:+.2f}", f"{r.p:.3g}", f"{r.p_holm:.3g}", r.verdict]) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/stage1")
    args = ap.parse_args(argv)
    res = Path(args.res)
    runs = pd.read_csv(res / "runs.csv")
    summ = summarise(runs)
    summ.to_csv(res / "summary.csv", index=False)

    idx = pd.concat([pd.read_csv("runs/suite_v1/suite_index.csv"), pd.read_csv("runs/suite_v1_ext/suite_index.csv")])
    out = []
    decisions = []
    for which in ("all", "seeds1-10"):
        e1 = primary_frame(runs, "E1", which)
        e2 = primary_frame(runs, "E2a_HRDhi", which)
        fam = {
            "E1 vs B1": compare(e1, "BN-G1", "B1", "excess_ece_bayes"),
            "E1 vs B2": compare(e1, "BN-G1", "B2", "excess_ece_bayes"),
            "E2a vs routine_logit_cc": compare(e2, "BN-G1", "routine_logit_cc", "excess_ece_null"),
        }
        fv = {k: family_verdict(v) for k, v in fam.items()}
        hl = headline(fv["E1 vs B1"], fv["E1 vs B2"])
        label = "PRIMARY (seeds 1–30)" if which == "all" else "REPLICATE (seeds 1–10, frozen suite)"
        out.append(f"## Decision rule: {label}\n\n**E1 headline: {hl}**. "
                   + "; ".join(f"{k}: **{v}**" for k, v in fv.items()) + "\n")
        for k, v in fam.items():
            out.append(f"### {k}\n\n{cmp_table(v)}\n")
            v = v.assign(family=k, seeds=which)
            decisions.append(v)
        # sensitivity: R on excess ECE
        sens = {"E1 vs B1 (excess ECE)": compare(e1, "BN-G1", "B1", "excess_ece_bayes", metric="excess_ece_bayes"),
                "E1 vs B2 (excess ECE)": compare(e1, "BN-G1", "B2", "excess_ece_bayes", metric="excess_ece_bayes")}
        for k, v in sens.items():
            out.append(f"### Sensitivity, {k} ({which})\n\n{cmp_table(v)}\n")
            decisions.append(v.assign(family=k, seeds=which))
        if which == "all":
            expl = {
                "E1 BN-G2 vs B1": compare(e1, "BN-G2", "B1", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G2 vs B2": compare(e1, "BN-G2", "B2", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G1 vs B1d": compare(e1, "BN-G1", "B1d", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G1 vs B2d": compare(e1, "BN-G1", "B2d", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G1 vs B3 (value of indicator)": compare(e1, "BN-G1", "B3", "excess_ece_bayes",
                                                               holm_correct=False, gate=False),
                "E2a BN-G2 vs routine_logit_cc": compare(e2, "BN-G2", "routine_logit_cc", "excess_ece_null",
                                                         holm_correct=False),
                "E2b BN-G1 vs routine_logit_cc": compare(primary_frame(runs, "E2b_BRCA", which), "BN-G1",
                                                         "routine_logit_cc", "excess_ece_null", holm_correct=False),
            }
            out.append("## Exploratory comparisons (seeds 1–30, no Holm; p_holm column = raw p)\n")
            for k, v in expl.items():
                out.append(f"### {k}\n\n{cmp_table(v)}\n")
                decisions.append(v.assign(family=k, seeds=which))
    pd.concat(decisions).to_csv(res / "decisions.csv", index=False)

    tabs = ["## Oracle ceilings (validation.json), N=4000, es=1, seeds 1–30\n", ceilings_table(idx), ""]
    e1m = ["BN-G1", "BN-G2", "BN-G3", "B3", "B1", "B2", "B1d", "B2d", "bn_g1_complete"]
    for sg in ("PO0", "all", "PO1"):
        for met, lab in (("ece", "ECE"), ("excess_ece_bayes", "excess ECE vs p_Response"), ("auroc", "AUROC"),
                         ("cal_slope", "calibration slope"), ("brier", "Brier")):
            tabs.append(f"### E1 {lab}, subgroup {sg}, N=4000, es=1, random split, seeds 1–30\n")
            tabs.append(cell_table(summ, "E1", sg, e1m, met))
            tabs.append("")
    e2m = ["BN-G1", "BN-G2", "BN-G3", "B3", "routine_logit_cc"]
    for ep in ("E2a_HRDhi", "E2b_BRCA"):
        for met, lab in (("ece", "ECE"), ("excess_ece_null", "excess ECE vs calibrated-null floor"),
                         ("auroc", "AUROC"), ("bias", "mean(p) − prevalence"), ("prevalence", "true prevalence")):
            tabs.append(f"### {ep} {lab}, Panel_Ordered = 0 test rows, N=4000, es=1, seeds 1–30\n")
            tabs.append(cell_table(summ, ep, "PO0", e2m, met))
            tabs.append("")
    for split, es, n in (("temporal", 1.0, 4000), ("random", 0.5, 4000), ("random", 1.0, 2000),
                         ("random", 1.0, 500)):
        tabs.append(f"### Secondary: E1 ECE, PO0, split={split}, es={es}, N={n}\n")
        tabs.append(cell_table(summ, "E1", "PO0", e1m, "ece", split=split, es=es, n=n))
        tabs.append("")
        tabs.append(f"### Secondary: E2a ECE, PO0, split={split}, es={es}, N={n}\n")
        tabs.append(cell_table(summ, "E2a_HRDhi", "PO0", e2m, "ece", split=split, es=es, n=n))
        tabs.append("")
    (res / "tables.md").write_text("\n".join(out) + "\n\n# Tables\n\n" + "\n".join(tabs))
    print("\n".join(out[:1]))


if __name__ == "__main__":
    main()
