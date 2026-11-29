"""Tiered-PAG cross-check: causal-learn oracle FCI (d-separation test on the true DAG) WITH tier background
knowledge vs cxsim's gt_pag_tiered. (Tetrad 7.6.8 DagToPag ignores Knowledge, so it cannot check this PAG.)

    python tools/crosscheck/crosscheck_causallearn_tiered.py      -> crosscheck_results_cl_tiered.json
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cxsim.graph import MarkGraph
from cxsim.groundtruth import build_ground_truth
from cxsim.scm import build_nodes
from cxsim.score import marks_from_causallearn

HERE = Path(__file__).resolve().parent


def run(cfg_tag):
    import networkx as nx
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    from crosscheck_pag import configs  # noqa: F401  (same config list)
    from verify_disputes import cfg_from_tag

    cfg = cfg_from_tag(cfg_tag)
    gt = build_ground_truth(cfg, build_nodes(cfg))
    obs = gt.observed
    allv = obs + gt.latents
    idx = {v: i for i, v in enumerate(allv)}
    G = nx.DiGraph()
    G.add_nodes_from(range(len(allv)))
    G.add_edges_from((idx[p], idx[c]) for c, ps in gt.full_dag.parents.items() for p in ps)
    bk = BackgroundKnowledge()
    for v in obs:
        bk.add_node_to_tier(GraphNode(v), int(gt.tiers[v]))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, _ = fci(np.zeros((10, len(obs))), "d_separation", 0.05, true_dag=G, show_progress=False,
                   background_knowledge=bk, node_names=obs)
    L = marks_from_causallearn(g.graph)
    diffs = [{"edge": f"{obs[i]} - {obs[j]}", "mark_at": obs[j], "cxsim": int(gt.pag_tiered.M[i, j]),
              "tool": int(L[i, j])} for i, j in zip(*np.nonzero(L != gt.pag_tiered.M))]
    return {"config": cfg_tag, "skeleton_equal": bool(np.array_equal(L != 0, gt.pag_tiered.M != 0)),
            "differences": diffs, "tool_pag": MarkGraph(obs, L).to_text().splitlines()}


def main() -> int:
    import sys
    sys.path.insert(0, str(HERE))
    from crosscheck_pag import configs
    tags = [f"{c.missingness_mode}-surv{int(c.simulate_survival)}-hb{int(c.include_hemoglobin)}-{c.parpi_benefit_rule}"
            for c in configs()]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, tags))
    for r in res:
        print(f"{r['config']:30s} skeleton_equal={r['skeleton_equal']} differences={len(r['differences'])}")
    out = {"tool": "causal-learn FCI, d-separation oracle, tier BackgroundKnowledge", "pag": "tiered",
           "total_mark_differences": sum(len(r["differences"]) for r in res), "configs": res}
    (HERE / "crosscheck_results_cl_tiered.json").write_text(json.dumps(out, indent=2))
    print("total mark differences:", out["total_mark_differences"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
