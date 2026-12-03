"""Stage 1 runner: every method x split x endpoint x subgroup for one cxsim run; process pool over runs.

    OMP_NUM_THREADS=1 .venv/bin/python -m pipeline.stage1_bn.runner --workers 26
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

from . import baselines, graphs, metrics
from .bn import BN
from .data import CARD, OBSERVED, Discretiser, load_run, random_split, temporal_split

HRD_HIGH_BIN = 3  # HRD_Score >= 42
PRIMARY = dict(n=4000, effect_scale=1.0)


def _cols(X: np.ndarray, nodes: list[str]) -> np.ndarray:
    """Reorder / select observed-node columns for a BN over `nodes`; latent nodes become all -1."""
    out = np.full((len(X), len(nodes)), -1, int)
    for j, v in enumerate(nodes):
        if v in OBSERVED:
            out[:, j] = X[:, OBSERVED.index(v)]
    return out


def make_bn(kind: str, run_path, X_tr: np.ndarray):
    """Returns (bn, nodes, latent) for kind in {G1, G2, G3, B3}."""
    latent = []
    if kind in ("G1", "B3"):
        pa = graphs.g1_true_directed(run_path)
        if kind == "B3":
            pa = graphs.drop_node(pa, "Panel_Ordered")
        nodes = [v for v in OBSERVED if v in pa]
    elif kind == "G2":
        pa = graphs.g2_oracle_imap(run_path)
        nodes = [v for v in OBSERVED if v in pa]
    elif kind == "G3":
        nodes, pa = graphs.g3_latent_u(run_path)
        latent = ["U_access"]
    else:
        raise ValueError(kind)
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
        ll = cand.history[-1]
        if ll > best_ll:
            best, best_ll = cand, ll
    return best, nodes


def identifiability(bn, nodes, X_tr, oracle_tr, panel_tr) -> dict:
    """EM estimates vs oracle truth on the training rows (MNAR self-masking diagnostic, prereg §5.2)."""
    Xb = _cols(X_tr, nodes)
    out = {}
    z = panel_tr == 0
    true_brca = oracle_tr["BRCA1_2"].to_numpy(int)
    true_hrd_hi = (oracle_tr["HRD_Score"].to_numpy(float) >= 42).astype(int)
    pb = bn.posterior_marginal(Xb[z], "BRCA1_2")[:, 1]
    ph = bn.posterior_marginal(Xb[z], "HRD_Score")[:, HRD_HIGH_BIN]
    out.update(est_P_BRCA_given_PO0=float(pb.mean()), true_P_BRCA_given_PO0=float(true_brca[z].mean()),
               est_P_HRDhi_given_PO0=float(ph.mean()), true_P_HRDhi_given_PO0=float(true_hrd_hi[z].mean()))
    if "Panel_Ordered" in nodes:
        po = "Panel_Ordered"
        pa = bn.parents[po]
        cpd = bn.cpds[po]
        for b in (0, 1):
            pv = [np.full(len(Xb), b) if p == "BRCA1_2" else Xb[:, nodes.index(p)] for p in pa]
            if any((v < 0).any() for v in pv):  # another masked parent (not expected) -> skip
                out[f"est_P_PO1_given_BRCA{b}"] = np.nan
                continue
            out[f"est_P_PO1_given_BRCA{b}"] = float(np.exp(cpd.log_proba(pv))[:, 1].mean()) if pa else \
                float(np.exp(cpd.log_proba([]))[1])
        for b in (0, 1):
            out[f"true_P_PO1_given_BRCA{b}"] = float(panel_tr[true_brca == b].mean())
        out["BRCA_is_parent_of_PO"] = "BRCA1_2" in pa
    return out


def run_one(path: str, do_g3: bool = True, do_temporal: bool = True) -> dict:
    t0 = time.time()
    run = load_run(path)
    ident = dict(n=run.n, mode=run.mode, rate=run.rate, effect_scale=run.effect_scale, seed=run.seed,
                 suite=Path(path).parent.name)
    rows, idrows, diag = [], [], []
    obs, orc = run.obs, run.oracle
    panel = run.panel
    y = obs["Response"].to_numpy(int)
    p_bayes = orc["p_Response"].to_numpy(float)
    hrd_hi_true = (orc["HRD_Score"].to_numpy(float) >= 42).astype(int)
    brca_true = orc["BRCA1_2"].to_numpy(int)
    splits = {"random": random_split(run)}
    if do_temporal:
        splits["temporal"] = temporal_split(run)

    for split, te in splits.items():
        tr = ~te
        disc = Discretiser.fit(obs[tr])
        Xd = disc.transform(obs)
        Xo = disc.transform(orc)  # complete oracle values of observed nodes (reference + scoring only)
        p_e1, p_e2 = {}, {}
        te0 = te & (panel == 0)

        kinds = ["G1", "G2", "B3"] + (["G3"] if do_g3 else [])
        for kind in kinds:
            t1 = time.time()
            bn, nodes = fit_bn(kind, path, Xd[tr])
            name = {"G1": "BN-G1", "G2": "BN-G2", "G3": "BN-G3", "B3": "B3"}[kind]
            Xte = _cols(Xd[te], nodes)
            p_e1[name] = bn.posterior_marginal(Xte, "Response")[:, 1]
            X0 = _cols(Xd[te0], nodes)
            p_e2[name] = {"E2a_HRDhi": bn.posterior_marginal(X0, "HRD_Score")[:, HRD_HIGH_BIN],
                          "E2b_BRCA": bn.posterior_marginal(X0, "BRCA1_2")[:, 1]}
            diag.append(dict(ident, split=split, method=name, n_iter=bn.n_iter,
                             final_loglik_per_row=bn.history[-1] if bn.history else np.nan,
                             logit_cpds=",".join(bn.logit_nodes()), seconds=round(time.time() - t1, 1)))
            if split == "random":
                idrows.append(dict(ident, method=name, **identifiability(bn, nodes, Xd[tr], orc[tr], panel[tr])))

        # no-missingness reference: BN-G1 on complete oracle training rows, complete test evidence
        bnc, nodes = fit_bn("G1", path, Xo[tr])
        p_e1["bn_g1_complete"] = bnc.posterior_marginal(_cols(Xo[te], nodes), "Response")[:, 1]

        p_e1.update(baselines.predict_b1_b2(obs[tr], obs[te], y[tr], panel[tr]))
        p_e1.update(baselines.predict_b1_b2(obs[tr], obs[te], y[tr], panel[tr], discrete=True,
                                            Xd_tr=Xd[tr], Xd_te=Xd[te]))
        rc = baselines.predict_routine_cc(obs[tr], obs[te0], panel[tr],
                                          {"E2a_HRDhi": hrd_hi_true[tr], "E2b_BRCA": brca_true[tr]})
        # NB: routine_cc fits on Panel_Ordered==1 rows only, where these genomic values are observed (no leakage)
        p_e2["routine_logit_cc"] = rc

        pan_te = panel[te]
        for m, p in p_e1.items():
            for sg, sel in (("all", np.ones(te.sum(), bool)), ("PO0", pan_te == 0), ("PO1", pan_te == 1)):
                rows.append(dict(ident, split=split, method=m, endpoint="E1", subgroup=sg,
                                 **metrics.score(y[te][sel], p[sel], p_bayes[te][sel])))
        for m, d in p_e2.items():
            for ep, p in d.items():
                truth = (hrd_hi_true if ep == "E2a_HRDhi" else brca_true)[te0]
                rows.append(dict(ident, split=split, method=m, endpoint=ep, subgroup="PO0",
                                 **metrics.score(truth, p)))
    return {"rows": rows, "ident": idrows, "diag": diag, "seconds": time.time() - t0, "path": path}


def list_runs(roots) -> list[str]:
    out = []
    for r in roots:
        out += sorted(str(p) for p in Path(r).iterdir() if p.is_dir() and (p / "observed.csv").exists())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["runs/suite_v1", "runs/suite_v1_ext"])
    ap.add_argument("--out", default="results/stage1")
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--filter", default="", help="substring filter on run folder names")
    ap.add_argument("--no-g3", action="store_true")
    ap.add_argument("--g3-primary-only", action="store_true", help="G3 only on N=4000, es=1, random+temporal")
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    runs = [r for r in list_runs(args.roots) if args.filter in Path(r).name]
    runs.sort(key=lambda r: -int(Path(r).name.split("_n")[1].split("_")[0]))  # slow N=4000 runs first
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, ident, diag, fails = [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {}
        for r in runs:
            g3 = not args.no_g3 and (not args.g3_primary_only or ("_n4000_" in r and "_es1_" in r))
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
