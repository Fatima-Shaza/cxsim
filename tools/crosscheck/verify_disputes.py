"""Prove or refute every PAG mark on which Tetrad disagrees with cxsim (cxsim: circle, Tetrad: tail).

A tail at X on edge X-Y in a PAG claims "X is an ancestor of Y in EVERY Markov-equivalent MAG". So for each
disputed endpoint we check:

1. the true MAG has a tail there (if it had an arrowhead, Tetrad's tail would simply be wrong);
2. a witness MAG exists with an ARROWHEAD there that is ancestral (acyclic, no undirected edges, no
   X <-> Y with X an ancestor of Y), has the same skeleton, and is
3. Markov equivalent to the true MAG under the EXACT criterion of Spirtes & Richardson (1996) /
   Ali, Richardson & Spirtes (2009): same skeleton, same unshielded colliders, same collider status on
   every common discriminating path (``cxsim.graph.markov_equivalent``; no d-separation code involved).

If all three hold, the mark varies across the equivalence class: the circle is correct.
``--msep-spotcheck K`` additionally confirms the first K witnesses by exhaustive m-separation
(every pair, every conditioning set) using networkx.is_d_separator, an independent implementation.

    python tools/crosscheck/verify_disputes.py [--results crosscheck_results.json] [--tiered]
"""
from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cxsim import SimConfig
from cxsim.graph import ARROW, TAIL, _is_ancestral, find_arrowhead_witness, mag_as_dag, markov_equivalent
from cxsim.groundtruth import build_ground_truth
from cxsim.scm import build_nodes

HERE = Path(__file__).resolve().parent


def cfg_from_tag(tag: str) -> SimConfig:
    mode, surv, hb, rule = tag.split("-")
    return SimConfig(missingness_mode=mode, simulate_survival=surv == "surv1", include_hemoglobin=hb == "hb1",
                     parpi_benefit_rule=rule)


def _msep_pair(args):
    import networkx as nx
    nodes, M1, M2, i, j = args
    gs = []
    for M in (M1, M2):
        d = mag_as_dag(nodes, M)
        G = nx.DiGraph()
        G.add_nodes_from(d.nodes)
        G.add_edges_from((p, c) for c, ps in d.parents.items() for p in ps)
        gs.append(G)
    rest = [v for k, v in enumerate(nodes) if k not in (i, j)]
    n = 0
    for r in range(len(rest) + 1):
        for z in itertools.combinations(rest, r):
            n += 1
            z = set(z)
            if nx.is_d_separator(gs[0], {nodes[i]}, {nodes[j]}, z) != nx.is_d_separator(gs[1], {nodes[i]}, {nodes[j]}, z):
                return n, False
    return n, True


def msep_exhaustive(nodes, M1, M2) -> tuple[bool, int]:
    jobs = [(nodes, M1, M2, i, j) for i, j in itertools.combinations(range(len(nodes)), 2)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_msep_pair, jobs))
    return all(ok for _, ok in res), sum(n for n, _ in res)


def _verify(args):
    tag, edge, at, tiered = args
    cfg = cfg_from_tag(tag)
    gt = build_ground_truth(cfg, build_nodes(cfg))
    pag = gt.pag_tiered if tiered else gt.pag
    ix, nodes = gt.pag.idx, gt.observed
    other = next(v for v in edge.split(" - ") if v != at)
    rec = {"config": tag, "edge": edge, "mark_at": at,
           "true_mag_mark": {TAIL: "tail", ARROW: "arrow"}[int(gt.mag.M[ix[other], ix[at]])]}
    W = find_arrowhead_witness(pag, gt.mag, at, other)
    rec["witness"] = W is not None
    if W is not None:
        rec["ancestral"] = _is_ancestral(nodes, W)
        rec["arrowhead_at_mark"] = bool(W[ix[other], ix[at]] == ARROW)
        rec["equivalent_exact"] = markov_equivalent(gt.mag.M, W)
        # with tier knowledge the witness must also respect the tiers (no later-tier ancestor of earlier-tier)
        if tiered:
            rec["respects_tiers"] = _respects_tiers(nodes, W, gt.tiers)
    rec["circle_proven"] = bool(rec["true_mag_mark"] == "tail" and rec.get("witness") and rec.get("ancestral")
                                and rec.get("arrowhead_at_mark") and rec.get("equivalent_exact")
                                and rec.get("respects_tiers", True))
    return rec, (W.tolist() if W is not None else None)


def _respects_tiers(nodes, M, tiers) -> bool:
    from cxsim.graph import DAG
    n = len(nodes)
    d = DAG(list(nodes), {nodes[j]: tuple(nodes[i] for i in range(n) if M[i, j] == ARROW and M[j, i] == TAIL)
                          for j in range(n)})
    return all(int(tiers[a]) <= int(tiers[b]) for b in nodes for a in d.ancestors({b}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="crosscheck_results.json")
    ap.add_argument("--tiered", action="store_true", help="verify against cxsim's tier-aware PAG")
    ap.add_argument("--msep-spotcheck", type=int, default=0, help="confirm the first K witnesses by exhaustive m-sep")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = json.loads((HERE / a.results).read_text())
    jobs = [(c["config"], d["edge"], d["mark_at"], a.tiered) for c in res["configs"] for d in c["differences"]]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(_verify, jobs))
    recs = [r for r, _ in out]
    for r in recs:
        print(f"{r['config']:30s} {r['edge']:34s} mark@{r['mark_at']:15s} MAG:{r['true_mag_mark']:5s} "
              f"witness={r['witness']} exact_equiv={r.get('equivalent_exact')} -> circle proven={r['circle_proven']}")
    spot = []
    for (r, W), _ in zip(out, range(a.msep_spotcheck)):
        if W is None:
            continue
        cfg = cfg_from_tag(r["config"])
        gt = build_ground_truth(cfg, build_nodes(cfg))
        ok, n = msep_exhaustive(gt.observed, gt.mag.M, np.array(W))
        spot.append({"config": r["config"], "edge": r["edge"], "mark_at": r["mark_at"], "msep_equivalent": ok,
                     "n_tests": n})
        print(f"  m-sep spot check {r['config']} {r['edge']} @{r['mark_at']}: equivalent={ok} ({n:,} tests)", flush=True)
    n_ok = sum(r["circle_proven"] for r in recs)
    summary = {"tool_compared": res.get("tool"), "pag": "tiered" if a.tiered else "untiered",
               "n_disputed": len(recs), "circles_proven": n_ok, "not_proven": len(recs) - n_ok,
               "true_mag_tail_at_all": all(r["true_mag_mark"] == "tail" for r in recs),
               "msep_spotchecks": spot}
    name = a.out or ("verify_disputes_tiered.json" if a.tiered else "verify_disputes.json")
    (HERE / name).write_text(json.dumps({**summary, "records": recs}, indent=2))
    print(f"\n{summary['pag']} PAG: disputed {len(recs)}, circles proven {n_ok}, not proven {len(recs) - n_ok}; "
          f"true MAG tail at every disputed endpoint: {summary['true_mag_tail_at_all']}")
    return 0 if n_ok == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
