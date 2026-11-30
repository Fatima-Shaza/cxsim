"""S2 scoring (prereg/s2_structure_targets.md §4). Thin layer over ``cxsim.score``.

Common metrics for every learner (DAG/CPDAG or PAG), all against the **true MAG skeleton** over the 28 observed
nodes (= the skeleton of ``gt_pag_tiered``, the attainable target for an observational learner):

* ``false_edges``: learned adjacencies absent from the MAG skeleton (the claim's "false edges");
* ``mag_precision`` / ``mag_recall`` / ``mag_f1``;
* ``rare_f1``: skeleton F1 over pairs touching BRCA1_2, ATM, RAD51C or PALB2, vs the MAG skeleton (identical to
  ``cxsim.score``'s PAG definition; for CPDAG learners ``cxsim.score`` uses ``gt_directed``, which differs under
  MNAR, so its value is kept as ``cx_rare_gene_f1``).

Native ``cxsim.score`` output (``score_cpdag`` vs ``gt_cpdag``, ``score_pag`` vs ``gt_pag_tiered``) is added with
the prefix ``cx_``.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from cxsim import score
from cxsim.graph import NONE

from .data import RARE


def _adj(L: np.ndarray) -> np.ndarray:
    A = np.asarray(L) != 0
    return A | A.T


def common(L: np.ndarray, gt: score.GroundTruthGraphs) -> dict:
    A = _adj(L)
    T = _adj(gt.mag != NONE)
    nodes = gt.nodes
    pairs = list(combinations(range(len(nodes)), 2))
    tp = sum(A[i, j] and T[i, j] for i, j in pairs)
    fp = sum(A[i, j] and not T[i, j] for i, j in pairs)
    fn = sum(T[i, j] and not A[i, j] for i, j in pairs)
    r = score._prf(tp, fp, fn)
    rare = {i for i, v in enumerate(nodes) if v in RARE}
    rp = [(i, j) for i, j in pairs if i in rare or j in rare]
    rtp = sum(A[i, j] and T[i, j] for i, j in rp)
    rfp = sum(A[i, j] and not T[i, j] for i, j in rp)
    rfn = sum(T[i, j] and not A[i, j] for i, j in rp)
    rr = score._prf(rtp, rfp, rfn)
    return {"false_edges": int(fp), "n_edges": int(tp + fp), "n_true_mag_edges": int(tp + fn),
            "mag_precision": r["precision"], "mag_recall": r["recall"], "mag_f1": r["f1"],
            "rare_f1": rr["f1"], "rare_precision": rr["precision"], "rare_recall": rr["recall"],
            "rare_false_edges": int(rfp), "n_true_rare_edges": int(rtp + rfn)}


def score_result(kind: str, L: np.ndarray, gt: score.GroundTruthGraphs) -> dict:
    out = common(L, gt)
    if kind == "cpdag":
        cx = score.score_cpdag(np.asarray(L, int), gt)
    elif kind == "pag":
        cx = score.score_pag(np.asarray(L, int), gt, tiered=True)
    else:
        raise ValueError(kind)
    for k, v in cx.items():
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out["cx_" + k] = float(v)
    return out
