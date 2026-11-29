"""Tier order, acyclicity, and agreement between ground-truth files and the generator code."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from cxsim import SimConfig
from cxsim.config import GENOMIC_COLUMNS
from cxsim.graph import ARROW, TAIL, pag_is_consistent_with_mag
from cxsim.groundtruth import build_ground_truth
from cxsim.io import write_cohort
from cxsim.scm import ParentView, build_nodes

TIER_RANK = {"L": -1, "0": 0, "1": 1, "2": 2, "3": 3}
CONFIGS = [SimConfig(missingness_mode=m, simulate_survival=s, include_hemoglobin=h, parpi_benefit_rule=r)
           for m, s, h, r in itertools.product(("MCAR", "MAR", "MNAR", "none"), (False, True), (True, False),
                                                ("hrd", "hrd_or_gene"))]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.missingness_mode}-surv{int(c.simulate_survival)}-"
                                                       f"hb{int(c.include_hemoglobin)}-{c.parpi_benefit_rule}")
def test_tiers_order_and_acyclic(cfg):
    nodes = build_nodes(cfg)
    seen = set()
    for nd in nodes:
        for p in nd.parents:
            assert p in seen, f"{p} must be generated before its child {nd.name}"
            assert TIER_RANK[p_tier(nodes, p)] <= TIER_RANK[nd.tier], f"tier violation {p} -> {nd.name}"
        for t in nd.terms:
            assert set(t.parents) <= set(nd.parents), f"term {t.name} of {nd.name} uses an undeclared parent"
        seen.add(nd.name)
    gt = build_ground_truth(cfg, nodes)
    assert gt.full_dag.is_acyclic()
    # observed-node tiers never point backwards in the ADMG either
    for i, j in zip(*np.nonzero(gt.directed)):
        assert TIER_RANK[gt.tiers[gt.observed[i]]] <= TIER_RANK[gt.tiers[gt.observed[j]]]


def p_tier(nodes, name):
    return next(nd.tier for nd in nodes if nd.name == name)


def test_design_rules():
    cfg = SimConfig()
    nodes = {nd.name: nd for nd in build_nodes(cfg)}
    # HPV genotype is ONE categorical node
    assert nodes["HPV_Genotype"].levels == ("16", "18", "Other_HR", "Negative")
    assert not any(n.startswith("HPV16") or n.startswith("HPV18") for n in nodes)
    # germline-like / root genes have no parents; the decoy has no children
    for g in ("BRCA1_2", "ATM", "RAD51C", "PALB2", "KMT2D_decoy"):
        assert nodes[g].parents == ()
    assert not any("KMT2D_decoy" in nd.parents for nd in nodes.values())
    # latent confounds FIGO and Panel_Ordered without a direct edge between them
    assert "U_access" in nodes["FIGO_Stage"].parents and "U_access" in nodes["Panel_Ordered"].parents
    assert "FIGO_Stage" not in nodes["Panel_Ordered"].parents
    assert {"U_access"} <= set(nodes["Treatment"].parents) and {"U_access"} <= set(nodes["Response"].parents)


def test_parent_view_blocks_non_parents():
    pv = ParentView("X", {"a": np.zeros(2), "b": np.ones(2)}, ("a",))
    with pytest.raises(KeyError):
        _ = pv["b"]


def test_bidirected_figo_panel_in_mnar():
    gt = build_ground_truth(SimConfig(), build_nodes(SimConfig()))
    i, j = gt.observed.index("FIGO_Stage"), gt.observed.index("Panel_Ordered")
    assert gt.bidirected[i, j] == gt.bidirected[j, i] == 1
    assert gt.directed[i, j] == gt.directed[j, i] == 0
    assert gt.pag.M[i, j] == ARROW and gt.pag.M[j, i] == ARROW  # identifiable <-> in the PAG


@pytest.mark.parametrize("cfg", CONFIGS[::3], ids=lambda c: f"{c.missingness_mode}-{int(c.simulate_survival)}")
def test_pag_sound(cfg):
    """Every non-circle PAG mark equals the true MAG's mark (with and without tier knowledge)."""
    gt = build_ground_truth(cfg, build_nodes(cfg))
    assert pag_is_consistent_with_mag(gt.pag, gt.mag)
    assert pag_is_consistent_with_mag(gt.pag_tiered, gt.mag)


def test_files_agree_with_generator(cohort, tmp_path):
    out = write_cohort(cohort, tmp_path)
    gt = cohort.gt
    D = pd.read_csv(out / "gt_directed.csv", index_col=0)
    B = pd.read_csv(out / "gt_bidirected.csv", index_col=0)
    F = pd.read_csv(out / "gt_full_dag.csv", index_col=0)
    assert list(D.index) == gt.observed and np.array_equal(D.to_numpy(), gt.directed)
    assert np.array_equal(B.to_numpy(), B.to_numpy().T)
    # full DAG file == parents declared in the NodeSpecs that generated the data
    for nd in cohort.nodes:
        assert set(F.index[F[nd.name] == 1]) == set(nd.parents)
    # edges.csv lists exactly the full-DAG edges (latent-origin edges included)
    e = pd.read_csv(out / "edges.csv")
    assert set(zip(e.parent, e.child)) == {(p, nd.name) for nd in cohort.nodes for p in nd.parents}
    assert set(e.loc[e.weak, ["parent", "child"]].itertuples(index=False, name=None)) == set(cohort.cfg.weak_edges)
    tiers = json.loads((out / "tiers.json").read_text())["tiers"]
    assert tiers == {nd.name: nd.tier for nd in cohort.nodes}
    # every directed ADMG edge between observed nodes that has no latent in between is a DAG edge
    for nd in cohort.nodes:
        for p in nd.parents:
            if p in gt.observed and nd.name in gt.observed:
                assert D.loc[p, nd.name] == 1
    meta = json.loads((out / "metadata.json").read_text())
    for k in ("seed", "config", "marginals", "missingness", "treatment_effects", "reversal", "positivity"):
        assert k in meta


def test_mag_marks_basic(cohort):
    gt = cohort.gt
    i, j = gt.observed.index("BRCA1_2"), gt.observed.index("HRD_Score")
    assert gt.mag.M[i, j] == ARROW and gt.mag.M[j, i] == TAIL


def test_benchmark_v1_frozen_config():
    """Benchmark v1 is frozen: changing any default in SimConfig changes the hash and fails here.
    Do not update the hash to make this pass. Bump BENCHMARK_VERSION and start v2 instead."""
    from cxsim.config import BENCHMARK_VERSION, FROZEN_CONFIG_HASH
    assert BENCHMARK_VERSION == "v1"
    assert SimConfig().structural_key() == FROZEN_CONFIG_HASH
