"""S1b analysis: same decision rule as Stage 1 (functions imported verbatim), v2 data, extra exploratory rows.

    .venv/bin/python -m pipeline.s1b_v2.analyze
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline.stage1_bn.analyze import (cell_table, ceilings_table, cmp_table, compare, family_verdict, headline,
                                        primary_frame, summarise)


def e2c_frame(runs, which):
    d = runs[(runs.n == 4000) & (runs.effect_scale == 1.0) & (runs.split == "random") &
             (runs.endpoint == "E2c_PDL1pos") & (runs.subgroup == "PD0")]
    return d[d.seed <= 10] if which == "seeds1-10" else d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/s1b_v2")
    ap.add_argument("--runs-root", default="runs")
    args = ap.parse_args(argv)
    res = Path(args.res)
    runs = pd.read_csv(res / "runs.csv")
    summ = summarise(runs)
    summ.to_csv(res / "summary.csv", index=False)
    rr = Path(args.runs_root)
    idx = pd.concat([pd.read_csv(rr / "suite_v2/suite_index.csv"), pd.read_csv(rr / "suite_v2_ext/suite_index.csv")])

    out, decisions = [], []
    for which in ("all", "seeds1-10"):
        e1 = primary_frame(runs, "E1", which)
        e2 = primary_frame(runs, "E2a_HRDhi", which)
        fam = {"E1 vs B1": compare(e1, "BN-G1", "B1", "excess_ece_bayes"),
               "E1 vs B2": compare(e1, "BN-G1", "B2", "excess_ece_bayes"),
               "E2a vs routine_logit_cc": compare(e2, "BN-G1", "routine_logit_cc", "excess_ece_null")}
        fv = {k: family_verdict(v) for k, v in fam.items()}
        hl = headline(fv["E1 vs B1"], fv["E1 vs B2"])
        label = "PRIMARY (seeds 1–30)" if which == "all" else "REPLICATE (seeds 1–10)"
        out.append(f"## Decision rule: {label}\n\n**E1 headline: {hl}**. "
                   + "; ".join(f"{k}: **{v}**" for k, v in fv.items()) + "\n")
        for k, v in fam.items():
            out.append(f"### {k}\n\n{cmp_table(v)}\n")
            decisions.append(v.assign(family=k, seeds=which))
        for k, (b, col) in {"E1 vs B1 (excess ECE)": ("B1", "excess_ece_bayes"),
                            "E1 vs B2 (excess ECE)": ("B2", "excess_ece_bayes")}.items():
            v = compare(e1, "BN-G1", b, col, metric=col)
            out.append(f"### Sensitivity, {k} ({which})\n\n{cmp_table(v)}\n")
            decisions.append(v.assign(family=k, seeds=which))
        if which == "all":
            expl = {
                "E1 BN-G2 vs B1": compare(e1, "BN-G2", "B1", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G2 vs B2": compare(e1, "BN-G2", "B2", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G1 vs B2s (strict complete case)": compare(e1, "BN-G1", "B2s", "excess_ece_bayes",
                                                                  holm_correct=False),
                "E1 BN-G1 vs B1d": compare(e1, "BN-G1", "B1d", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G1 vs B2d": compare(e1, "BN-G1", "B2d", "excess_ece_bayes", holm_correct=False),
                "E1 BN-G1 vs B3 (value of indicators)": compare(e1, "BN-G1", "B3", "excess_ece_bayes",
                                                                holm_correct=False, gate=False),
                "E2a BN-G2 vs routine_logit_cc": compare(e2, "BN-G2", "routine_logit_cc", "excess_ece_null",
                                                         holm_correct=False),
                "E2b BN-G1 vs routine_logit_cc": compare(primary_frame(runs, "E2b_BRCA", which), "BN-G1",
                                                         "routine_logit_cc", "excess_ece_null", holm_correct=False),
                "E2c BN-G1 vs routine_logit_cc (PD-L1)": compare(e2c_frame(runs, which), "BN-G1",
                                                                 "routine_logit_cc", "excess_ece_null",
                                                                 holm_correct=False),
            }
            out.append("## Exploratory comparisons (seeds 1–30, no Holm; p_holm column = raw p)\n")
            for k, v in expl.items():
                out.append(f"### {k}\n\n{cmp_table(v)}\n")
                decisions.append(v.assign(family=k, seeds=which))
    pd.concat(decisions).to_csv(res / "decisions.csv", index=False)

    tabs = ["## Oracle ceilings (validation.json), N=4000, es=1, seeds 1–30\n", ceilings_table(idx), ""]
    e1m = ["BN-G1", "BN-G2", "BN-G3", "B3", "B1", "B2", "B2s", "B1d", "B2d", "bn_g1_complete"]
    for sg in ("PO0", "ANY0", "all", "PO1"):
        for met, lab in (("ece", "ECE"), ("excess_ece_bayes", "excess ECE vs p_Response"), ("auroc", "AUROC"),
                         ("cal_slope", "calibration slope"), ("brier", "Brier")):
            tabs += [f"### E1 {lab}, subgroup {sg}, N=4000, es=1, random split, seeds 1–30\n",
                     cell_table(summ, "E1", sg, e1m, met), ""]
    e2m = ["BN-G1", "BN-G2", "BN-G3", "B3", "routine_logit_cc"]
    for ep, sg in (("E2a_HRDhi", "PO0"), ("E2b_BRCA", "PO0"), ("E2c_PDL1pos", "PD0")):
        for met, lab in (("ece", "ECE"), ("excess_ece_null", "excess ECE vs calibrated-null floor"),
                         ("auroc", "AUROC"), ("bias", "mean(p) − prevalence"), ("prevalence", "true prevalence")):
            tabs += [f"### {ep} {lab}, subgroup {sg}, N=4000, es=1, seeds 1–30\n",
                     cell_table(summ, ep, sg, e2m, met), ""]
    for split, es, n in (("temporal", 1.0, 4000), ("random", 0.5, 4000), ("random", 1.0, 2000),
                         ("random", 1.0, 500)):
        tabs += [f"### Secondary: E1 ECE, PO0, split={split}, es={es}, N={n}\n",
                 cell_table(summ, "E1", "PO0", e1m, "ece", split=split, es=es, n=n), "",
                 f"### Secondary: E2a ECE, PO0, split={split}, es={es}, N={n}\n",
                 cell_table(summ, "E2a_HRDhi", "PO0", e2m, "ece", split=split, es=es, n=n), ""]
    (res / "tables.md").write_text("\n".join(out) + "\n\n# Tables\n\n" + "\n".join(tabs))
    print("\n".join(out[:1]))


if __name__ == "__main__":
    main()
