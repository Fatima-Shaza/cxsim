"""S2 analysis: summaries and the pre-registered decision rule (prereg/s2_structure_targets.md §6).

    python -m pipeline.s2_structure.analyze --grid primary
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats as sps

from .runner import MODES, OUT, RATES

PRIMARY_CONTENDER = "boss_fci_boot"
SCRATCH_GNN = ("dag_gnn", "notears_mlp")
CONTENDERS = ("boss_fci_boot", "boss_fci", "boss_fci_top10", "grasp_fci", "tabcausal_v3_zs", "tabcausal_v3_tier_ci",
              "tabcausal_base_zs", "tabcausal_base_tier_ci", "mvpc")
BASELINES = ("dag_gnn", "notears_mlp", "pc", "fci", "ges")
METRICS = ("false_edges", "n_edges", "mag_precision", "mag_recall", "mag_f1", "rare_f1", "rare_false_edges",
           "cx_shd_vs_cpdag", "cx_shd_vs_pag", "cx_arrowhead_f1", "cx_tail_f1", "cx_bidirected_recall",
           "cx_rare_gene_f1", "seconds")

FE_MIN_BASELINE = 2.0        # gate: baseline must make >= 2 false edges per run on average
F1_MAX_BASELINE = 0.90       # gate: baseline rare-gene F1 must leave >= 0.10 headroom
MIN_PAIRS = 8                # gate: >= 8 of 10 seeds with both fits
RECALL_GUARD = 0.10
ORDER = {"supported": 3, "mixed": 2, "not supported": 1}


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return list(adj)


def wilcoxon_p(b: np.ndarray, c: np.ndarray) -> float:
    d = np.asarray(b, float) - np.asarray(c, float)
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(b, c).pvalue)


def cell_verdict_fe(fe_b, fe_c, p_holm, rec_b, rec_c) -> tuple[str, float]:
    mb, mc = float(np.mean(fe_b)), float(np.mean(fe_c))
    if mb < FE_MIN_BASELINE:
        return "not testable", float("nan")
    R = (mb - mc) / mb
    if R >= 0.25 and p_holm < 0.05:
        v = "supported"
    elif (0.10 <= R < 0.25 and p_holm < 0.05) or (R >= 0.25 and p_holm >= 0.05):
        v = "partially supported"
    else:
        v = "not supported"
    if v == "supported" and float(np.mean(rec_c)) < float(np.mean(rec_b)) - RECALL_GUARD:
        v = "partially supported"
    return v, R


def cell_verdict_f1(f_b, f_c, p_holm) -> tuple[str, float]:
    mb, mc = float(np.mean(f_b)), float(np.mean(f_c))
    if mb > F1_MAX_BASELINE:
        return "not testable", float("nan")
    D = mc - mb
    if D >= 0.10 and p_holm < 0.05:
        v = "supported"
    elif (0.03 <= D < 0.10 and p_holm < 0.05) or (D >= 0.10 and p_holm >= 0.05):
        v = "partially supported"
    else:
        v = "not supported"
    return v, D


def family_verdict(cells: list[str]) -> str:
    if sum(c == "not testable" for c in cells) >= 4:
        return "not testable"
    t = [c for c in cells if c != "not testable"]
    if all(c == "supported" for c in t):
        return "supported"
    if all(c == "not supported" for c in t):
        return "not supported"
    return "mixed"


def weaker(a: str, b: str) -> str:
    if a == "not testable":
        return b
    if b == "not testable":
        return a
    return a if ORDER[a] <= ORDER[b] else b


def family(df: pd.DataFrame, contender: str, baseline: str, endpoint: str) -> pd.DataFrame:
    rows = []
    for mode in MODES:
        for rate in RATES:
            cell = df[(df["mode"] == mode) & (df["rate"] == rate)]
            b = cell[cell["method"] == baseline].set_index("seed")
            c = cell[cell["method"] == contender].set_index("seed")
            ok = [s for s in b.index.intersection(c.index)
                  if not (pd.notna(b.at[s, "failed"]) if "failed" in b else False)
                  and not (pd.notna(c.at[s, "failed"]) if "failed" in c else False)]
            col = "false_edges" if endpoint == "E1" else "rare_f1"
            xb, xc = b.loc[ok, col].to_numpy(float), c.loc[ok, col].to_numpy(float)
            row = dict(mode=mode, rate=rate, endpoint=endpoint, contender=contender, baseline=baseline,
                       n_pairs=len(ok), mean_baseline=np.mean(xb) if len(ok) else np.nan,
                       sd_baseline=np.std(xb, ddof=1) if len(ok) > 1 else np.nan,
                       mean_contender=np.mean(xc) if len(ok) else np.nan,
                       sd_contender=np.std(xc, ddof=1) if len(ok) > 1 else np.nan,
                       p=wilcoxon_p(xb, xc) if len(ok) else 1.0)
            if endpoint == "E1":
                row["recall_baseline"] = b.loc[ok, "mag_recall"].mean()
                row["recall_contender"] = c.loc[ok, "mag_recall"].mean()
                row["mean_ratio_per_seed"] = float(np.mean((xb - xc) / np.where(xb > 0, xb, np.nan))) if len(ok) else np.nan
            else:
                row["relative_gain"] = (row["mean_contender"] - row["mean_baseline"]) / row["mean_baseline"] \
                    if row["mean_baseline"] else np.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].tolist())
    verdicts, effects = [], []
    for _, r in out.iterrows():
        if r["n_pairs"] < MIN_PAIRS:
            verdicts.append("not testable")
            effects.append(np.nan)
            continue
        cell = df[(df["mode"] == r["mode"]) & (df["rate"] == r["rate"])]
        b = cell[cell["method"] == baseline].set_index("seed")
        c = cell[cell["method"] == contender].set_index("seed")
        if endpoint == "E1":
            v, e = cell_verdict_fe([r["mean_baseline"]], [r["mean_contender"]], r["p_holm"],
                                   [r["recall_baseline"]], [r["recall_contender"]])
        else:
            v, e = cell_verdict_f1([r["mean_baseline"]], [r["mean_contender"]], r["p_holm"])
        verdicts.append(v)
        effects.append(e)
    out["effect"] = effects               # E1: R (relative reduction); E2: absolute F1 gain
    out["verdict"] = verdicts
    return out


def decisions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells, fams = [], []
    for contender in CONTENDERS:
        if contender not in set(df["method"]):
            continue
        for baseline in BASELINES:
            for ep in ("E1", "E2"):
                f = family(df, contender, baseline, ep)
                primary = contender == PRIMARY_CONTENDER and baseline in SCRATCH_GNN
                f["primary"] = primary
                cells.append(f)
                fams.append(dict(contender=contender, baseline=baseline, endpoint=ep, primary=primary,
                                 verdict=family_verdict(f["verdict"].tolist()),
                                 cells=";".join(f"{m}/{r}:{v}" for m, r, v in zip(f["mode"], f["rate"], f["verdict"]))))
    return pd.concat(cells, ignore_index=True), pd.DataFrame(fams)


def headline(fams: pd.DataFrame) -> dict:
    out = {}
    for ep in ("E1", "E2"):
        v = [fams[(fams.contender == PRIMARY_CONTENDER) & (fams.baseline == b) & (fams.endpoint == ep)]["verdict"]
             .iloc[0] for b in SCRATCH_GNN]
        out[ep] = weaker(v[0], v[1])
    a, b = out["E1"], out["E2"]
    if a == b == "supported":
        out["claim"] = "supported"
    elif a == "not testable" and b == "not testable":
        out["claim"] = "not testable"
    elif {a, b} <= {"not supported", "not testable"}:
        out["claim"] = "not supported"
    else:
        out["claim"] = "partially supported"
    return out


def summary(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["failed"].isna()] if "failed" in df else df
    cols = [m for m in METRICS if m in ok]
    g = ok.groupby(["method", "mode", "rate"])[cols]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(g.size().rename("n_runs"))
    nf = (df.groupby(["method", "mode", "rate"])["failed"].apply(lambda x: x.notna().sum()).rename("n_failed")
          if "failed" in df else None)
    if nf is not None:
        s = s.join(nf)
    return s.reset_index()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="primary")
    a = ap.parse_args(argv)
    df = pd.read_csv(OUT / f"runs_{a.grid}.csv")
    if "failed" not in df:
        df["failed"] = np.nan
    summary(df).to_csv(OUT / f"summary_{a.grid}.csv", index=False)
    cells, fams = decisions(df)
    cells.to_csv(OUT / f"decisions_cells_{a.grid}.csv", index=False)
    fams.to_csv(OUT / f"decisions_families_{a.grid}.csv", index=False)
    h = headline(fams)
    pd.Series(h).to_json(OUT / f"headline_{a.grid}.json", indent=2)
    print(fams[fams.primary].to_string())
    print(h)


if __name__ == "__main__":
    main()
