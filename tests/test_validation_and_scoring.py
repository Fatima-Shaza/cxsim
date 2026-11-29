"""Built-in validation checks, scorers, suite and CLI."""
import contextlib
import io
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cxsim import SimConfig
from cxsim.cli import main
from cxsim.graph import CIRCLE, DAG, TAIL
from cxsim.groundtruth import build_ground_truth
from cxsim.realdata import compare_to_real, tvd
from cxsim.scm import build_nodes
from cxsim.score import GroundTruthGraphs, score_admg, score_cpdag, score_pag
from cxsim.suite import SuiteSpec, make_benchmark_suite
from cxsim.validate import decoy_check, latent_check, marginal_table, mnar_check, oracle_ceilings, run_all


def test_validation_checks(cohort):
    mt = marginal_table(cohort.cfg, cohort.oracle, cohort.observed)
    assert mt.loc[mt["checked"], "ok"].all(), mt[~mt["ok"].astype(bool)]
    assert decoy_check(cohort)["ok"]
    lat = latent_check(cohort)
    assert lat["FIGO_Stage <-> Panel_Ordered"]["ok"]
    m = mnar_check(cohort)
    assert m["ok"] and m["p"] < 1e-6
    ce = oracle_ceilings(cohort)
    a, b, c = (ce[k]["auroc"] for k in ("a_bayes_optimal_with_U", "b_true_observed_parents_complete",
                                         "c_true_observed_parents_with_missingness"))
    assert a > b >= c - 0.01 and 0.6 < c < a < 0.95


@pytest.mark.parametrize("mode", ["MCAR", "MAR"])
def test_mnar_check_negative_for_ignorable_modes(mode):
    from cxsim import generate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = generate(SimConfig(n=4000, seed=2, missingness_mode=mode))
    assert mnar_check(c)["ok"]  # ok means "no dependence on true BRCA1_2", as expected


def test_faithfulness_and_baselines(cohort):
    rep = run_all(cohort, baselines=True, verbose=False)
    strong_missed = [e for e in rep["undetected_edges"] if not e["weak"] and not e["rare_gene"]]
    assert len(strong_missed) <= 2, strong_missed
    assert len(rep["local_markov_failures"]) <= 2
    b = rep["baselines"]
    if "skipped" not in b:
        f1 = b["PC"]["skeleton_f1"]
        assert 0.2 < f1 < 0.95, "benchmark should be neither trivial nor impossible"
        assert 0.0 <= b["FCI"]["bidirected_recall"] <= 1.0


def test_scorers_perfect_on_truth(cohort):
    gt = GroundTruthGraphs.from_cohort(cohort)
    s = score_cpdag(gt.cpdag, gt)
    assert s["shd_vs_cpdag"] == 0 and s["skeleton_f1"] == 1.0 and s["rare_gene_f1"] == 1.0
    p = score_pag(gt.pag_tiered, gt)
    assert p["shd_vs_pag"] == 0 and p["arrowhead_f1"] == 1.0 and p["bidirected_recall"] == 1.0
    assert p["primary_target"] == "gt_pag_tiered" and p["shd_vs_pag_untiered"] > 0
    assert score_pag(gt.pag, gt, tiered=False)["shd_vs_pag"] == 0
    a = score_admg(gt.directed, gt.bidirected, gt)
    assert a["directed_f1"] == a["bidirected_f1"] == 1.0
    empty = score_admg(np.zeros_like(gt.directed), np.zeros_like(gt.directed), gt)
    assert empty["directed_recall"] == 0.0


def _causallearn_oracle_pag(gt, tiered: bool):
    nx = pytest.importorskip("networkx")
    fci = pytest.importorskip("causallearn.search.ConstraintBased.FCI").fci
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    from cxsim.score import marks_from_causallearn

    obs = gt.observed
    allv = obs + gt.latents
    idx = {v: i for i, v in enumerate(allv)}
    G = nx.DiGraph()
    G.add_nodes_from(range(len(allv)))
    G.add_edges_from((idx[p], idx[c]) for c, ps in gt.full_dag.parents.items() for p in ps)
    kw = {}
    if tiered:
        bk = BackgroundKnowledge()
        for v in obs:
            bk.add_node_to_tier(GraphNode(v), int(gt.tiers[v]))
        kw = dict(background_knowledge=bk, node_names=obs)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, _ = fci(np.zeros((10, len(obs))), "d_separation", 0.05, true_dag=G, show_progress=False, **kw)
    return marks_from_causallearn(g.graph)


@pytest.mark.parametrize("tiered", [False, True], ids=["untiered", "tiered"])
@pytest.mark.parametrize("mode,hb,rule", [("MNAR", True, "hrd"), ("MAR", False, "hrd"), ("MCAR", False, "hrd_or_gene")])
def test_pag_against_causallearn_oracle(mode, hb, rule, tiered):
    """causal-learn's oracle FCI agrees with cxsim on every skeleton edge, arrowhead and cxsim tail. Where it
    puts a tail and cxsim a circle, we exhibit an EXACTLY Markov-equivalent MAG (respecting the tiers for the
    tiered PAG) with an arrowhead there, which proves the circle (causal-learn's R10 over-orients).
    """
    from cxsim.graph import find_arrowhead_witness, markov_equivalent, pag_is_consistent_with_mag
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "crosscheck"))
    from verify_disputes import _respects_tiers

    cfg = SimConfig(missingness_mode=mode, include_hemoglobin=hb, parpi_benefit_rule=rule)
    gt = build_ground_truth(cfg, build_nodes(cfg))
    P = gt.pag_tiered if tiered else gt.pag
    L = _causallearn_oracle_pag(gt, tiered)
    assert np.array_equal(L != 0, P.M != 0), "skeletons must agree"
    assert pag_is_consistent_with_mag(P, gt.mag)
    obs = gt.observed
    for j, i in zip(*np.nonzero(L != P.M)):  # M[j, i] = mark at i
        assert P.M[j, i] == CIRCLE and L[j, i] == TAIL, (obs[i], obs[j])
        W = find_arrowhead_witness(P, gt.mag, obs[i], obs[j])
        assert W is not None and W[j, i] == 2 and markov_equivalent(gt.mag.M, W), (obs[i], obs[j])
        if tiered:
            assert _respects_tiers(obs, W, gt.tiers)


def test_exact_equivalence_matches_brute_force():
    """Spirtes-Richardson criterion == exhaustive m-separation on random small MAGs (incl. discriminating paths)."""
    from cxsim.graph import NONE, _is_ancestral, mag_as_dag, mag_from_dag, markov_equivalent, pag_from_mag
    rng = np.random.default_rng(123)
    n_eq = n_neq = 0
    for _ in range(150):
        n_obs, n_lat = rng.integers(5, 8), rng.integers(1, 4)
        names = [f"X{i}" for i in range(n_obs)] + [f"L{i}" for i in range(n_lat)]
        order = list(rng.permutation(names))
        par = {v: tuple(u for u in order[:k] if rng.random() < (0.5 if u[0] == "L" else 0.3))
               for k, v in enumerate(order)}
        mag = mag_from_dag(DAG(names, par), {v for v in names if v[0] == "L"})
        nodes, M1 = mag.nodes, mag.M
        pag = pag_from_mag(mag)

        def sets(i, j):
            rest = [v for k, v in enumerate(nodes) if k not in (i, j)]
            return [set(z) for r in range(len(rest) + 1) for z in itertools.combinations(rest, r)]

        def msep(M):
            g = mag_as_dag(nodes, M)
            return [g.d_separated(nodes[i], nodes[j], z) for i, j in itertools.combinations(range(len(nodes)), 2)
                    for z in sets(i, j)]
        base = msep(M1)
        for k in range(4):
            M2 = pag.M.copy()
            for i, j in zip(*np.nonzero(M2 == CIRCLE)):
                M2[i, j] = rng.choice([TAIL, 2])
            if k >= 2:
                e = list(zip(*np.nonzero(M2 != NONE)))
                i, j = e[rng.integers(len(e))]
                M2[i, j] = 2 if M2[i, j] == TAIL else TAIL
            if np.any((M2 == TAIL) & (M2.T == TAIL)) or not _is_ancestral(nodes, M2):
                continue
            g2 = mag_as_dag(nodes, M2)
            if not all(M2[i, j] != NONE or any(g2.d_separated(nodes[i], nodes[j], z) for z in sets(i, j))
                       for i, j in itertools.combinations(range(len(nodes)), 2)):
                continue  # not maximal
            truth = msep(M2) == base
            assert markov_equivalent(M1, M2) == truth
            n_eq += truth
            n_neq += not truth
    assert n_eq > 50 and n_neq > 50


def test_realdata_compare(cohort):
    real = cohort.observed.sample(300, random_state=0)
    res = compare_to_real(cohort.observed, real)
    assert {"Age", "HPV_Genotype"} <= set(res["variable"])
    assert res.set_index("variable").loc["Age", "test"] == "KS"
    assert tvd(pd.Series(list("aab")), pd.Series(list("abb"))) == pytest.approx(1 / 3)


def test_suite_small(tmp_path):
    spec = SuiteSpec(seeds=(1, 2), ns=(300,), rates=(0.3,), modes=("MNAR",), effect_scales=(1.0,))
    summ = make_benchmark_suite(tmp_path, spec, baselines=False, faithfulness_tests=False, workers=1, verbose=False)
    assert summ["n_seeds"].tolist() == [2]
    idx = pd.read_csv(tmp_path / "suite_index.csv")
    assert len(idx) == 2 and "PARPi_true_ATE" in idx and "realised_missing_rate_mean" in summ
    assert (tmp_path / "suite_headline.csv").exists()


def test_cli_generate_and_score(tmp_path, capsys):
    rc = main(["generate", "--n", "300", "--seed", "4", "--out", str(tmp_path), "--no-baselines", "--quiet"])
    assert rc == 0
    run = next(p for p in tmp_path.iterdir() if p.is_dir())
    for f in ("observed.csv", "full_oracle.csv", "potential_outcomes.csv", "gt_directed.csv", "gt_bidirected.csv",
              "gt_full_dag.csv", "gt_pag.txt", "gt_pag.json", "edges.csv", "tiers.json", "metadata.json"):
        assert (run / f).exists(), f
    capsys.readouterr()
    main(["score", "--run", str(run), "--learned", str(run / "gt_cpdag.csv"), "--kind", "cpdag"])
    res = json.loads(capsys.readouterr().out)
    assert res["shd_vs_cpdag"] == 0
