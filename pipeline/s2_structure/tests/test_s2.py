"""Unit tests for the S2 structure-learning pipeline (run before the grid; prereg §5.1)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cxsim import score
from cxsim.graph import ARROW, CIRCLE, NONE, TAIL
from pipeline.s2_structure import analyze, data, methods, scoring

SMOKE = (2000, "MNAR", 0.3, 1.0, 1)          # off the primary grid (N = 4000)


def _smoke_path():
    try:
        return data.find_run(*SMOKE)
    except FileNotFoundError:
        pytest.skip("benchmark v2 suite not available")


# ------------------------------------------------------------------ Tetrad parsing / knowledge
def test_parse_tetrad_edges_marks():
    nodes = ["A", "B", "C", "D"]
    text = "Graph Nodes:\nA;B;C;D\n\nGraph Edges:\n1. A --> B\n2. B <-> C\n3. C o-> D\n4. A o-o D\n\n"
    M = methods.parse_tetrad_edges(text, nodes)
    a, b, c, d = range(4)
    assert (M[a, b], M[b, a]) == (ARROW, TAIL)
    assert (M[b, c], M[c, b]) == (ARROW, ARROW)
    assert (M[c, d], M[d, c]) == (ARROW, CIRCLE)
    assert (M[a, d], M[d, a]) == (CIRCLE, CIRCLE)
    assert M[a, c] == M[c, a] == NONE


def test_parse_tetrad_ignores_bootstrap_annotations():
    nodes = ["A", "B"]
    text = "Graph Edges:\n1. A --> B [A --> B dd nl]:0.9000;[no edge]:0.1000;[edge]:0.9000 dd nl\n"
    M = methods.parse_tetrad_edges(text, nodes)
    assert (M[0, 1], M[1, 0]) == (ARROW, TAIL)


def test_knowledge_text_tiers_are_one_based_and_complete():
    p = _smoke_path()
    txt = methods.knowledge_text(p)
    lines = txt.splitlines()
    assert lines[:2] == ["/knowledge", "addtemporal"]
    tier_lines = [l for l in lines[2:] if l and l[0].isdigit()]
    names = [v for l in tier_lines for v in l.split()[1:]]
    assert sorted(names) == sorted(data.OBSERVED)
    assert tier_lines[0].split()[0] == "1" and tier_lines[-1].split()[1:] == ["Response"]


# ------------------------------------------------------------------ bootstrap ensemble
def test_bootstrap_majority_and_topk():
    d = 3
    def g(edges):
        M = np.zeros((d, d), int)
        for i, j, mi, mj in edges:
            M[i, j], M[j, i] = mj, mi
        return M
    a = g([(0, 1, TAIL, ARROW)])                     # 0 --> 1
    b = g([(0, 1, CIRCLE, ARROW)])                   # 0 o-> 1
    c = g([(0, 1, TAIL, ARROW), (1, 2, ARROW, ARROW)])
    ens = methods.bootstrap_ensemble([a, a, b, c], top_k=2)
    P, M = ens["edge_probability"], ens["majority"]
    assert P[0, 1] == 1.0 and P[1, 2] == 0.25
    assert (M[0, 1], M[1, 0]) == (ARROW, TAIL)       # modal type: 0 --> 1 (3 of 4)
    assert M[1, 2] == M[2, 1] == NONE                # 1 of 4 < 0.5
    assert ens["top_k"][0] in (0, 1)                 # the modal graph is the most typical


# ------------------------------------------------------------------ TabCausal post-processing
def test_dag_from_probabilities_threshold_two_cycles_and_tiers():
    P = np.array([[0, .9, .2], [.6, 0, .7], [.1, .4, 0]], float)
    A = methods.dag_from_probabilities(P)
    assert A[0, 1] == 1 and A[1, 0] == 0             # 2-cycle keeps the likelier direction
    assert A[1, 2] == 1 and A[0, 2] == A[2, 0] == 0
    F = np.zeros((3, 3), bool)
    F[0, 1] = True                                   # forbid 0 -> 1
    A2 = methods.dag_from_probabilities(P, forbidden=F)
    assert A2[0, 1] == 0 and A2[1, 0] == 1           # falls back to the allowed direction (0.6 > 0.5)


def test_ci_prune_removes_conditionally_independent_edge():
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.integers(0, 2, n)
    x = np.where(rng.random(n) < 0.85, z, 1 - z)
    y = np.where(rng.random(n) < 0.85, z, 1 - z)
    w = rng.integers(0, 2, n)
    X = np.column_stack([x, y, z, w]).astype(float)
    A = np.zeros((4, 4), int)
    A[2, 0] = A[2, 1] = 1                            # z -> x, z -> y (true)
    A[0, 1] = 1                                      # x -> y (false: x _||_ y | z)
    A[0, 3] = 1                                      # x -> w (false: marginally independent)
    P, removed = methods.ci_prune(A, X)
    assert P[2, 0] == 1 and P[2, 1] == 1
    assert P[0, 1] == 0 and P[0, 3] == 0 and removed == 2


# ------------------------------------------------------------------ scoring
def _toy_gt():
    nodes = ["BRCA1_2", "HRD_Score", "Treatment", "Response"]
    D = np.zeros((4, 4), int)
    D[0, 1] = D[1, 2] = D[2, 3] = 1
    mag = np.zeros((4, 4), int)
    for i, j in ((0, 1), (1, 2), (2, 3)):
        mag[i, j], mag[j, i] = ARROW, TAIL
    mag[1, 3] = mag[3, 1] = ARROW                    # a <-> in the MAG only
    return score.GroundTruthGraphs(nodes, D, np.zeros((4, 4), int), mag, mag, mag, D)


def test_common_false_edges_vs_mag_skeleton():
    gt = _toy_gt()
    C = np.zeros((4, 4), int)
    C[0, 1] = 1          # true
    C[1, 3] = 1          # in the MAG skeleton (bidirected) -> not false
    C[0, 3] = 1          # false
    s = scoring.common(C, gt)
    assert s["false_edges"] == 1 and s["n_edges"] == 3 and s["n_true_mag_edges"] == 4
    assert s["rare_false_edges"] == 1
    assert s["rare_f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)   # rare pairs: true {0-1}; learned {0-1, 0-3}


def test_discretisation_reproduces_cxsim_pc_baseline():
    """PC on our re-implemented discretisation reproduces validation.json's PC numbers on the smoke run."""
    p = _smoke_path()
    gt = score.GroundTruthGraphs.from_dir(p)
    r = methods.run_pc(p)
    s = score.score_cpdag(r["matrix"], gt)
    v = json.loads((p / "validation.json").read_text())["baselines"]["PC"]
    for k in ("shd_vs_cpdag", "skeleton_f1", "rare_gene_f1", "n_learned_edges"):
        assert s[k] == pytest.approx(v[k]), k


def test_tetrad_mixed_types():
    p = _smoke_path()
    df = data.tetrad_mixed(p)
    for v in data.TETRAD_DISCRETE:
        assert df[v].nunique() <= data.TETRAD_NUM_CATEGORIES
    for v in data.OBSERVED:
        if v not in data.TETRAD_DISCRETE:
            assert df[v].nunique() > data.TETRAD_NUM_CATEGORIES


# ------------------------------------------------------------------ decision rule
def test_decision_rule_verdicts():
    rng = np.random.default_rng(1)
    b = rng.normal(10, 1, 10)
    assert analyze.cell_verdict_fe(b, b * 0.6, 0.001, rec_b=0.5, rec_c=0.5)[0] == "supported"
    assert analyze.cell_verdict_fe(b, b * 0.6, 0.2, rec_b=0.5, rec_c=0.5)[0] == "partially supported"
    assert analyze.cell_verdict_fe(b, b * 0.6, 0.001, rec_b=0.5, rec_c=0.3)[0] == "partially supported"
    assert analyze.cell_verdict_fe(b, b * 0.95, 0.001, rec_b=0.5, rec_c=0.5)[0] == "not supported"
    assert analyze.cell_verdict_fe(np.full(10, 1.0), np.zeros(10), 0.001, 0.5, 0.5)[0] == "not testable"
    f = np.full(10, 0.3)
    assert analyze.cell_verdict_f1(f, f + 0.15, 0.001)[0] == "supported"
    assert analyze.cell_verdict_f1(f, f + 0.05, 0.001)[0] == "partially supported"
    assert analyze.cell_verdict_f1(f, f - 0.05, 0.001)[0] == "not supported"
    assert analyze.cell_verdict_f1(np.full(10, 0.95), np.full(10, 1.0), 0.001)[0] == "not testable"
    assert analyze.family_verdict(["supported"] * 6) == "supported"
    assert analyze.family_verdict(["not testable"] * 4 + ["supported"] * 2) == "not testable"
    assert analyze.family_verdict(["not supported"] * 5 + ["not testable"]) == "not supported"
    assert analyze.family_verdict(["supported", "not supported"] * 3) == "mixed"
    assert analyze.weaker("supported", "mixed") == "mixed"
    assert analyze.weaker("not testable", "supported") == "supported"
    assert analyze.weaker("not testable", "not testable") == "not testable"
    assert analyze.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
