"""Score a learned graph against the ground-truth files of one run.

Three entry points, one per kind of learner:

* :func:`score_cpdag` — plain DAG / CPDAG learners (PC, GES, NOTEARS, ...). Learned matrix
  ``C`` with ``C[i,j]=1, C[j,i]=0`` for i -> j and ``C[i,j]=C[j,i]=1`` for an undirected edge
  (a DAG adjacency matrix is a valid input).
* :func:`score_pag` — latent-aware learners that output a PAG (FCI, AGFN after
  equivalence-class projection). Learned endpoint-mark matrix in this package's convention
  (``M[i,j]`` = mark at j: 1 tail, 2 arrow, 3 circle) or a causal-learn ``G.graph``
  (convert with :func:`marks_from_causallearn`).
* :func:`score_admg` — learners that output an explicit ADMG (directed + bidirected matrices),
  such as an Ancestral GFlowNet sample. Compared with ``gt_directed`` / ``gt_bidirected``.

All metrics are computed over unordered node pairs of the observed nodes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RARE_GENES
from .graph import ARROW, CIRCLE, NONE, TAIL, MarkGraph


@dataclass
class GroundTruthGraphs:
    nodes: list[str]
    directed: np.ndarray
    bidirected: np.ndarray
    mag: np.ndarray
    pag: np.ndarray
    pag_tiered: np.ndarray
    cpdag: np.ndarray

    @classmethod
    def from_cohort(cls, cohort) -> "GroundTruthGraphs":
        g = cohort.gt
        return cls(g.observed, g.directed, g.bidirected, g.mag.M, g.pag.M, g.pag_tiered.M, g.cpdag)

    @classmethod
    def from_dir(cls, run_dir: str | Path) -> "GroundTruthGraphs":
        d = Path(run_dir)
        D = pd.read_csv(d / "gt_directed.csv", index_col=0)
        nodes = list(D.index)
        rd = lambda f: pd.read_csv(d / f, index_col=0).loc[nodes, nodes].to_numpy()  # noqa: E731
        mk = lambda f: MarkGraph.from_json(json.loads((d / f).read_text())).M  # noqa: E731
        return cls(nodes, D.to_numpy(), rd("gt_bidirected.csv"), mk("gt_mag.json"), mk("gt_pag.json"),
                   mk("gt_pag_tiered.json"), rd("gt_cpdag.csv"))


# ------------------------------------------------------------------------ helpers
def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    # F1 is 0 whenever there is something to find or something was predicted but nothing matched;
    # it is undefined (NaN) only when there are no true and no predicted edges
    f = 2 * p * r / (p + r) if tp else (0.0 if (tp + fp) or (tp + fn) else float("nan"))
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def _pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _skeleton_scores(L: np.ndarray, T: np.ndarray, nodes, restrict=None) -> dict:
    tp = fp = fn = 0
    for i, j in _pairs(len(nodes)):
        if restrict is not None and not (nodes[i] in restrict or nodes[j] in restrict):
            continue
        l, t = L[i, j] or L[j, i], T[i, j] or T[j, i]
        tp += bool(l and t)
        fp += bool(l and not t)
        fn += bool(t and not l)
    return _prf(tp, fp, fn)


def cpdag_from_causallearn(graph: np.ndarray) -> np.ndarray:
    """causal-learn GeneralGraph.graph (graph[i,j]=-1, graph[j,i]=1 means i -> j) to CPDAG matrix."""
    n = graph.shape[0]
    C = np.zeros((n, n), dtype=int)
    for i, j in _pairs(n):
        a, b = graph[i, j], graph[j, i]
        if a == 0 and b == 0:
            continue
        if a == -1 and b == 1:
            C[i, j] = 1
        elif a == 1 and b == -1:
            C[j, i] = 1
        else:
            C[i, j] = C[j, i] = 1
    return C


def marks_from_causallearn(graph: np.ndarray) -> np.ndarray:
    """causal-learn PAG (graph[i,j] = endpoint at i: -1 tail, 1 arrow, 2 circle) to M[i,j] = mark at j."""
    conv = {0: NONE, -1: TAIL, 1: ARROW, 2: CIRCLE}
    n = graph.shape[0]
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i != j and graph[i, j] != 0:
                M[i, j] = conv[int(graph[j, i])]
    return M


# ------------------------------------------------------------------------ scorers
def score_cpdag(C: np.ndarray, gt: GroundTruthGraphs) -> dict:
    nodes = gt.nodes
    G = gt.cpdag
    shd = sum((C[i, j], C[j, i]) != (G[i, j], G[j, i]) for i, j in _pairs(len(nodes)))
    sk = _skeleton_scores(C, gt.directed, nodes)
    sk_mag = _skeleton_scores(C, gt.mag != NONE, nodes)
    learned_dir = [(i, j) for i in range(len(nodes)) for j in range(len(nodes)) if C[i, j] and not C[j, i]]
    true_dir = {(i, j) for i in range(len(nodes)) for j in range(len(nodes)) if gt.directed[i, j]}
    tp = sum(e in true_dir for e in learned_dir)
    ori = _prf(tp, len(learned_dir) - tp, len(true_dir) - tp)
    rare = _skeleton_scores(C, gt.directed, nodes, restrict=set(RARE_GENES))
    return {"shd_vs_cpdag": int(shd), "skeleton_precision": sk["precision"], "skeleton_recall": sk["recall"],
            "skeleton_f1": sk["f1"], "skeleton_f1_vs_mag": sk_mag["f1"],
            "orientation_precision": ori["precision"], "orientation_recall": ori["recall"],
            "orientation_f1": ori["f1"], "rare_gene_f1": rare["f1"], "n_learned_edges": int(sk["tp"] + sk["fp"])}


def score_pag(M: np.ndarray, gt: GroundTruthGraphs, tiered: bool = True, both: bool = True) -> dict:
    """Score a learned PAG. Primary target: the tier-aware PAG (learners are given tiers.json).

    With ``both`` the headline metrics against the other PAG are added with suffix ``_untiered``
    (or ``_tiered``), so a learner run without tier knowledge can be compared fairly.
    """
    out = _score_pag_one(M, gt, tiered)
    if both:
        alt = _score_pag_one(M, gt, not tiered)
        sfx = "_tiered" if not tiered else "_untiered"
        for k in ("shd_vs_pag", "arrowhead_f1", "tail_f1", "bidirected_recall"):
            out[k + sfx] = alt[k]
    out["primary_target"] = "gt_pag_tiered" if tiered else "gt_pag"
    return out


def _score_pag_one(M: np.ndarray, gt: GroundTruthGraphs, tiered: bool) -> dict:
    nodes = gt.nodes
    T = gt.pag_tiered if tiered else gt.pag
    n = len(nodes)
    shd = sum((M[i, j], M[j, i]) != (T[i, j], T[j, i]) for i, j in _pairs(n))
    sk = _skeleton_scores(M != NONE, T != NONE, nodes)
    out = {"shd_vs_pag": int(shd), "skeleton_precision": sk["precision"], "skeleton_recall": sk["recall"],
           "skeleton_f1": sk["f1"]}
    for name, mark in (("arrowhead", ARROW), ("tail", TAIL)):
        both = (M != NONE) & (T != NONE)
        tp = int(((M == mark) & (T == mark) & both).sum())
        fp = int(((M == mark) & (T != mark) & both).sum())
        fn = int(((T == mark) & (M != mark) & both).sum())
        r = _prf(tp, fp, fn)
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = r["precision"], r["recall"], r["f1"]
    out["orientation_f1"] = out["arrowhead_f1"]
    # bidirected recall against the <-> edges the reference PAG identifies (the attainable target),
    # and, for information, against every <-> of the true MAG (some are only o-> in the PAG)
    is_bi = lambda G, i, j: G[i, j] == ARROW and G[j, i] == ARROW  # noqa: E731
    bi_pag = [(i, j) for i, j in _pairs(n) if is_bi(T, i, j)]
    bi_mag = [(i, j) for i, j in _pairs(n) if is_bi(gt.mag, i, j)]
    hit = [(i, j) for i, j in _pairs(n) if is_bi(M, i, j)]
    out["bidirected_recall"] = len(set(hit) & set(bi_pag)) / len(bi_pag) if bi_pag else float("nan")
    out["bidirected_recall_vs_mag"] = len(set(hit) & set(bi_mag)) / len(bi_mag) if bi_mag else float("nan")
    out["n_true_bidirected_pag"] = len(bi_pag)
    out["n_true_bidirected_mag"] = len(bi_mag)
    out["bidirected_found"] = [f"{nodes[i]} <-> {nodes[j]}" for i, j in hit if (i, j) in set(bi_mag)]
    out["rare_gene_f1"] = _skeleton_scores(M != NONE, T != NONE, nodes, restrict=set(RARE_GENES))["f1"]
    return out


def score_admg(D: np.ndarray, B: np.ndarray, gt: GroundTruthGraphs) -> dict:
    nodes = gt.nodes
    n = len(nodes)
    ld = {(i, j) for i in range(n) for j in range(n) if D[i, j]}
    td = {(i, j) for i in range(n) for j in range(n) if gt.directed[i, j]}
    d = _prf(len(ld & td), len(ld - td), len(td - ld))
    lb = {(i, j) for i, j in _pairs(n) if B[i, j] or B[j, i]}
    tb = {(i, j) for i, j in _pairs(n) if gt.bidirected[i, j]}
    b = _prf(len(lb & tb), len(lb - tb), len(tb - lb))
    rare = set(RARE_GENES)
    ldr = {e for e in ld if nodes[e[0]] in rare or nodes[e[1]] in rare}
    tdr = {e for e in td if nodes[e[0]] in rare or nodes[e[1]] in rare}
    r = _prf(len(ldr & tdr), len(ldr - tdr), len(tdr - ldr))
    return {"directed_precision": d["precision"], "directed_recall": d["recall"], "directed_f1": d["f1"],
            "bidirected_precision": b["precision"], "bidirected_recall": b["recall"], "bidirected_f1": b["f1"],
            "rare_gene_f1": r["f1"]}


def load_matrix(path: str | Path, nodes: list[str]) -> np.ndarray:
    return pd.read_csv(path, index_col=0).loc[nodes, nodes].to_numpy()


def score_files(run_dir: str | Path, learned: str | Path, kind: str, bidirected: str | Path | None = None,
                fmt: str = "cxsim") -> dict:
    gt = GroundTruthGraphs.from_dir(run_dir)
    learned = Path(learned)
    if kind == "cpdag":
        L = load_matrix(learned, gt.nodes)
        return score_cpdag(cpdag_from_causallearn(L) if fmt == "causallearn" else L, gt)
    if kind == "pag":
        if learned.suffix == ".json":
            mg = MarkGraph.from_json(json.loads(learned.read_text()))
            idx = [mg.nodes.index(v) for v in gt.nodes]
            M = mg.M[np.ix_(idx, idx)]
        else:
            L = load_matrix(learned, gt.nodes)
            M = marks_from_causallearn(L) if fmt == "causallearn" else L
        return score_pag(M, gt)
    if kind == "admg":
        D = load_matrix(learned, gt.nodes)
        B = load_matrix(bidirected, gt.nodes) if bidirected else np.zeros_like(D)
        return score_admg(D, B, gt)
    raise ValueError(kind)
