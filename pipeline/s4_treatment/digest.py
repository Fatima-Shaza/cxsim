"""Print the compact tables quoted in REPORT.md from the analysis outputs (no new statistics)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 400)
pd.set_option("display.max_columns", 40)
M = ["naive", "bn_g3", "bn_g1", "aipw_mi", "gcomp_mi", "aipw_mind", "aipw_cc", "aipw_complete", "bn_g1_complete",
     "aipw_oracle_u", "pci_mnar"]


def r3(df):
    return df.round(3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/s4_treatment")
    o = Path(ap.parse_args(argv).out)
    H = json.loads((o / "headline.json").read_text())
    print("## headline\n", json.dumps({k: H[k] for k in ("claim_verdict", "primary_families")}, indent=1))
    C = pd.read_csv(o / "decisions_cells.csv")
    F = pd.read_csv(o / "decisions_families.csv")
    print("\n## families (E1 + E3)")
    print(F[["endpoint", "armset", "method", "arm", "es", "verdict", "n_testable", "cells"]].to_string(index=False))

    e1 = C[(C.endpoint == "E1") & (C.armset == "primary")]
    print("\n## not-testable reasons, primary E1 (all methods share the gate; shown for bn_g3)")
    g = e1[e1.method == "bn_g3"]
    print(g.groupby(["arm", "es"]).not_testable_reason.value_counts(dropna=False).to_string())
    print("\n## oracle S and p, naive mean, per cell (bn_g3 rows)")
    print(r3(g[["arm", "es", "mode", "rate", "mean_truth", "mean_naive", "S_oracle", "p_oracle", "mean_est", "S",
                "p_holm", "verdict"]]).to_string(index=False))

    print("\n## cell verdict counts by method x arm x es (primary E1)")
    print(e1.groupby(["method", "arm", "es"]).verdict.value_counts().unstack(fill_value=0).to_string())

    print("\n## E1b: cells with S >= 0.95 / cells, and mean S vs mean S_oracle")
    print(r3(e1.groupby(["method", "arm", "es"]).agg(cells_S95=("E1b_S_ge_095", "sum"), n=("S", "size"),
                                                      mean_S=("S", "mean"), mean_S_oracle=("S_oracle", "mean")))
          .to_string())

    S = pd.read_csv(o / "summary.csv")
    S = S[S.delta.isna()] if "delta" in S else S
    for est in ("ATE", "ATT", "ATE_trim", "ATE_tested", "CATE+", "CATE-"):
        P = S[(S.armset == "primary") & (S.estimand == est)]
        if not len(P):
            continue
        print(f"\n## E2 {est}: mean over the 6 cells, by method x arm x es")
        t = P.groupby(["arm", "es", "method"]).agg(bias=("bias", "mean"), rmse=("rmse", "mean"), S=("S", "mean"),
                                                   cov=("coverage", "mean"), bias_red=("bias_reduction_vs_naive", "mean"),
                                                   truth=("mean_truth", "mean"), est=("mean_est", "mean"))
        print(r3(t).to_string())
    print("\n## E2 ATE by mode (bias), primary")
    P = S[(S.armset == "primary") & (S.estimand == "ATE")]
    print(r3(P.pivot_table(index=["arm", "es", "method"], columns="mode", values="bias", aggfunc="mean")).to_string())
    print("\n## aipw_cc and aipw_mind |bias| by mode vs aipw_mi")
    print(r3(P[P.method.isin(["aipw_mi", "aipw_mind", "aipw_cc", "aipw_complete"])].assign(ab=lambda d: d.bias.abs())
             .pivot_table(index=["arm", "mode"], columns="method", values="ab", aggfunc="mean")).to_string())

    e3 = C[C.endpoint == "E3"]
    print("\n## E3 cells: share of seeds with correct ordering (S on CATEdiff), oracle S, verdict")
    print(r3(e3[["method", "arm", "es", "mode", "rate", "mean_truth", "mean_est", "S", "S_oracle", "verdict"]])
          .to_string(index=False))
    print("\n## E3 S by mode (mean over rate, es)")
    print(r3(e3.pivot_table(index=["arm", "method"], columns="mode", values="S", aggfunc="mean")).to_string())

    CM = pd.read_csv(o / "cost_of_missingness.csv")
    print("\n## cost of missingness by pair x arm x mode (mean over rate, es)")
    print(r3(CM.groupby(["pair", "arm", "mode"]).agg(diff=("mean_abs_err_diff", "mean"), worse=("share_worse", "mean"),
                                                     all_lt001=("lt_001", "all"))).to_string())

    TP = pd.read_csv(o / "tipping_point.csv")
    print("\n## tipping point by mode")
    TP["has_tip"] = TP.delta_star.notna()
    print(r3(TP.groupby("mode").agg(n=("run", "size"), share_tip=("has_tip", "mean"),
                                   delta_true_mean=("delta_true", "mean"), delta_true_sd=("delta_true", "std"),
                                   delta_true_min=("delta_true", "min"), delta_true_max=("delta_true", "max"),
                                   in_grid=("delta_true_in_grid", "mean"),
                                   p_true=("p_brca_untested_true", "mean"), p_mar=("p_brca_untested_mar", "mean")))
          .to_string())
    print(TP.groupby(["mode", "change"]).size().to_string())
    print("\n## tipping: ATE and CATEdiff mean by delta (all runs)")
    cols = [c for c in TP.columns if c.startswith(("ATE_d", "CATEdiff_d"))]
    print(r3(TP.groupby("mode")[cols].mean()).T.to_string())

    print("\n## outcome-missingness arm: ATE")
    Q = S[S.armset.str.startswith("outY") & (S.estimand == "ATE")]
    print(r3(Q.groupby(["armset", "arm", "method"]).agg(bias=("bias", "mean"), rmse=("rmse", "mean"), S=("S", "mean"),
                                                        cov=("coverage", "mean"))).to_string())
    ref = S[(S.armset == "primary") & (S.estimand == "ATE") & (S.es == 1.0) & S.method.isin(["aipw_mi", "bn_g1"])]
    print("reference (primary, es1):")
    print(r3(ref.groupby(["arm", "method"]).agg(bias=("bias", "mean"), rmse=("rmse", "mean"), S=("S", "mean"),
                                                cov=("coverage", "mean"))).to_string())

    print("\n## pci_mnar")
    print(r3(S[(S.method == "pci_mnar") & (S.estimand == "ATE")][["arm", "es", "rate", "mean_est", "sd_est",
                                                                   "mean_truth", "bias", "rmse", "S", "coverage"]])
          .to_string(index=False))

    D = pd.read_csv(o / "diagnostics.csv")
    print("\n## diagnostics")
    A = D[(D.kind == "aipw") & (D.armset == "primary")]
    print(r3(A.groupby(["arm", "mode"])[["n_E", "n_treated", "share_e_lt_001", "share_e_gt_099", "n_near_positivity",
                                        "n_trim", "smd_max_unweighted", "smd_max_weighted", "fmi_ATE",
                                        "masked_panel_E", "masked_pdl1_E"]].mean()).to_string())
    B = D[D.kind == "em"] if "em" in set(D.kind) else D[D.n_iter.notna()]
    print(r3(B.groupby(["armset", "method"]).agg(n=("run", "size"), conv=("converged", "mean"),
                                                 iters=("n_iter", "mean"), sec=("seconds", "mean"),
                                                 sec_max=("seconds", "max"))).to_string())
    Mk = D[D.kind == "masking"]
    mc = [c for c in Mk.columns if c.startswith(("panel_masked", "pdl1_masked"))]
    print(r3(Mk.groupby("mode")[mc].mean()).T.to_string())
    Y = D[D.ymode.notna()] if "ymode" in D else D.iloc[:0]
    if len(Y):
        print(r3(Y.groupby("ymode")[["rate_among_Y0", "rate_among_Y1"]].mean()).to_string())

    ls = o / "large_sample.csv"
    if ls.exists():
        L = pd.read_csv(ls)
        print("\n## large sample (N=20k)")
        print(r3(L.groupby(["arm", "es", "method"]).agg(n=("n", "sum"), mean_est=("mean_est", "mean"),
                                                       truth=("mean_truth", "mean"), bias=("bias", "mean"),
                                                       S=("S", "mean"))).to_string())
        print(L[["method", "arm", "es", "mode", "verdict_at_n4000", "interpretation"]].to_string(index=False))


if __name__ == "__main__":
    main()
