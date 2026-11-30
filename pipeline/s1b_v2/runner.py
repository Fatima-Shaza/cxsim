"""S1b runner (benchmark v2): every method x split x endpoint x subgroup for one cxsim run; process pool over runs.

    OMP_NUM_THREADS=1 .venv/bin/python -m pipeline.s1b_v2.runner --workers 26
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
import pandas as pd

from pipeline.stage1_bn import metrics
from pipeline.stage1_bn.bn import BN

from . import baselines, graphs
from .data import CARD, HRD_HIGH_BIN, OBSERVED, Discretiser, load_run, random_split, temporal_split


def _cols(X: np.ndarray, nodes: list[str]) -> np.ndarray:
    out = np.full((len(X), len(nodes)), -1, int)
    for j, v in enumerate(nodes):
        if v in OBSERVED:
            out[:, j] = X[:, OBSERVED.index(v)]
    return out


def make_bn(kind: str, run_path, X_tr: np.ndarray):
    latent = []
    if kind == "G1":
        pa = graphs.g1_true_directed(run_path)
    elif kind == "B3":
        pa = graphs.b3_no_indicators(run_path)
    elif kind == "G2":
        pa = graphs.g2_oracle_imap(run_path)
    elif kind == "G3":
        nodes, pa = graphs.g3_latent_u(run_path)
        latent = ["U_access"]
    else:
        raise ValueError(kind)
    if kind != "G3":
        nodes = [v for v in OBSERVED if v in pa]
    card = {v: CARD.get(v, 3) for v in nodes}  # U_access: 3 states
    return BN.build(nodes, card, pa, _cols(X_tr, nodes)), nodes, latent


def fit_bn(kind, run_path, X_tr, n_restarts: int = 5):
    bn, nodes, latent = make_bn(kind, run_path, X_tr)
    Xb = _cols(X_tr, nodes)
    if not latent:
        return bn.fit(Xb), nodes
    best, best_ll = None, -np.inf
    for r in range(n_restarts):
        cand, _, _ = make_bn(kind, run_path, X_tr)
        cand.fit(Xb, latent=latent, rng=np.random.default_rng(1000 + r))
        if cand.history[-1] > best_ll:
            best, best_ll = cand, cand.history[-1]
    return best, nodes


def identifiability(bn, nodes, X_tr, oracle_tr, panel_tr) -> dict:
    """EM estimates vs oracle truth on training rows (MNAR self-masking diagnostic, as Stage 1 prereg §5.2)."""
    Xb = _cols(X_tr, nodes)
    z = panel_tr == 0
    true_brca = oracle_tr["BRCA1_2"].to_numpy(int)
    true_hrd_hi = (oracle_tr["HRD_Score"].to_numpy(float) >= 42).astype(int)
    out = dict(est_P_BRCA_given_PO0=float(bn.posterior_marginal(Xb[z], "BRCA1_2")[:, 1].mean()),
               true_P_BRCA_given_PO0=float(true_brca[z].mean()),
               est_P_HRDhi_given_PO0=float(bn.posterior_marginal(Xb[z], "HRD_Score")[:, HRD_HIGH_BIN].mean()),
               true_P_HRDhi_given_PO0=float(true_hrd_hi[z].mean()))
    if "Panel_Ordered" in nodes:
        pa = bn.parents["Panel_Ordered"]
        cpd = bn.cpds["Panel_Ordered"]
        for b in (0, 1):
            pv = [np.full(len(Xb), b) if p == "BRCA1_2" else Xb[:, nodes.index(p)] for p in pa]
            if any((v < 0).any() for v in pv):
                out[f"est_P_PO1_given_BRCA{b}"] = np.nan
                continue
            out[f"est_P_PO1_given_BRCA{b}"] = float(np.exp(cpd.log_proba(pv))[:, 1].mean()) if pa else \
                float(np.exp(cpd.log_proba([]))[1])
            out[f"true_P_PO1_given_BRCA{b}"] = float(panel_tr[true_brca == b].mean())
        out["BRCA_is_parent_of_PO"] = "BRCA1_2" in pa
    return out


def run_one(path: str, do_g3: bool = False, do_temporal: bool = True) -> dict:
    t0 = time.time()
    run = load_run(path)
    ident = dict(n=run.n, mode=run.mode, rate=run.rate, effect_scale=run.effect_scale, seed=run.seed,
                 suite=Path(path).parent.name)
    rows, idrows, diag = [], [], []
    obs, orc = run.obs, run.oracle
    panel, pdl1 = run.panel, run.pdl1
    y = obs["Response"].to_numpy(int)
    p_bayes = orc["p_Response"].to_numpy(float)
    hrd_hi_true = (orc["HRD_Score"].to_numpy(float) >= 42).astype(int)
    brca_true = orc["BRCA1_2"].to_numpy(int)
    pdl1_pos_true = (orc["PD_L1_CPS"].to_numpy(int) >= 1).astype(int)
    splits = {"random": random_split(run)}
    if do_temporal:
        splits["temporal"] = temporal_split(run)

    for split, te in splits.items():
        tr = ~te
        disc = Discretiser.fit(obs[tr])
        Xd, Xo = disc.transform(obs), disc.transform(orc)
        te0, tep = te & (panel == 0), te & (pdl1 == 0)
        p_e1, p_e2 = {}, {}
        kinds = ["G1", "G2", "B3"] + (["G3"] if do_g3 else [])
        for kind in kinds:
            t1 = time.time()
            bn, nodes = fit_bn(kind, path, Xd[tr])
            name = {"G1": "BN-G1", "G2": "BN-G2", "G3": "BN-G3", "B3": "B3"}[kind]
            p_e1[name] = bn.posterior_marginal(_cols(Xd[te], nodes), "Response")[:, 1]
            X0 = _cols(Xd[te0], nodes)
            p_e2[name] = {"E2a_HRDhi": bn.posterior_marginal(X0, "HRD_Score")[:, HRD_HIGH_BIN],
                          "E2b_BRCA": bn.posterior_marginal(X0, "BRCA1_2")[:, 1],
                          "E2c_PDL1pos": 1 - bn.posterior_marginal(_cols(Xd[tep], nodes), "PD_L1_CPS")[:, 0]}
            diag.append(dict(ident, split=split, method=name, n_iter=bn.n_iter,
                             final_loglik_per_row=bn.history[-1] if bn.history else np.nan,
                             logit_cpds=",".join(bn.logit_nodes()), seconds=round(time.time() - t1, 1)))
            if split == "random":
                idrows.append(dict(ident, method=name, **identifiability(bn, nodes, Xd[tr], orc[tr], panel[tr])))

        bnc, nodes = fit_bn("G1", path, Xo[tr])
        p_e1["bn_g1_complete"] = bnc.posterior_marginal(_cols(Xo[te], nodes), "Response")[:, 1]
        p_e1.update(baselines.predict_b(obs[tr], obs[te], y[tr], panel[tr], pdl1[tr], Xd[tr], Xd[te]))

        # routine baseline: genomic targets fit on Panel_Ordered==1 rows, PD-L1 on PDL1_Ordered==1 rows (no leakage)
        rc = baselines.predict_routine_cc(obs[tr], obs[te0], panel[tr] == 1,
                                          {"E2a_HRDhi": hrd_hi_true[tr], "E2b_BRCA": brca_true[tr]})
        rc.update(baselines.predict_routine_cc(obs[tr], obs[tep], pdl1[tr] == 1, {"E2c_PDL1pos": pdl1_pos_true[tr]}))
        p_e2["routine_logit_cc"] = rc

        pan_te, pd_te = panel[te], pdl1[te]
        subgroups = (("all", np.ones(te.sum(), bool)), ("PO0", pan_te == 0), ("PO1", pan_te == 1),
                     ("ANY0", (pan_te == 0) | (pd_te == 0)))
        for m, p in p_e1.items():
            for sg, sel in subgroups:
                rows.append(dict(ident, split=split, method=m, endpoint="E1", subgroup=sg,
                                 **metrics.score(y[te][sel], p[sel], p_bayes[te][sel])))
        for m, d in p_e2.items():
            for ep, p in d.items():
                if ep == "E2c_PDL1pos":
                    truth, sg = pdl1_pos_true[tep], "PD0"
                else:
                    truth, sg = (hrd_hi_true if ep == "E2a_HRDhi" else brca_true)[te0], "PO0"
                rows.append(dict(ident, split=split, method=m, endpoint=ep, subgroup=sg, **metrics.score(truth, p)))
    return {"rows": rows, "ident": idrows, "diag": diag, "seconds": time.time() - t0, "path": path}


def list_runs(roots) -> list[str]:
    out = []
    for r in roots:
        out += sorted(str(p) for p in Path(r).iterdir() if p.is_dir() and (p / "observed.csv").exists())
    return out


def is_primary(name: str) -> bool:
    return "_n4000_" in name and "_es1_" in name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["runs/suite_v2", "runs/suite_v2_ext"])
    ap.add_argument("--out", default="results/s1b_v2")
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--filter", default="")
    ap.add_argument("--g3", action="store_true", help="G3 on primary cells, seeds 1-10 (prereg §3)")
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    runs = []
    for r in list_runs(args.roots):
        name = Path(r).name
        seed = int(name.split("seed")[-1])
        if args.filter not in name:
            continue
        if "suite_v2_ext" in r and not (is_primary(name) and seed >= 11):  # ext suite: only the 6 primary cells
            continue
        runs.append(r)
    runs.sort(key=lambda r: -int(Path(r).name.split("_n")[1].split("_")[0]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, ident, diag, fails = [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {}
        for r in runs:
            name = Path(r).name
            g3 = args.g3 and is_primary(name) and int(name.split("seed")[-1]) <= 10
            futs[ex.submit(run_one, r, g3)] = r
        for i, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
                rows += res["rows"]; ident += res["ident"]; diag += res["diag"]
            except Exception:
                fails.append({"path": futs[f], "error": traceback.format_exc()})
            if i % 20 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} runs, {time.time() - t0:.0f}s, {len(fails)} failures", flush=True)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(ident).to_csv(out / "identifiability.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "fit_diagnostics.csv", index=False)
    (out / "failures.json").write_text(json.dumps(fails, indent=1))
    print(f"done: {len(rows)} rows, {len(fails)} failures, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
