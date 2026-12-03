"""Benchmark v2: new clinical nodes, FIGO 2018 rule, PD-L1 masking and effect modification, v1 unchanged."""
import hashlib
import itertools
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special

from cxsim import SimConfig, generate
from cxsim.cli import main
from cxsim.config import (FROZEN_CONFIG_HASH, FROZEN_CONFIG_HASH_V2, GENOMIC_COLUMNS, SimConfigV2,
                          config_for_version)
from cxsim.graph import ARROW, pag_is_consistent_with_mag
from cxsim.groundtruth import build_ground_truth
from cxsim.io import write_cohort
from cxsim.scm import build_nodes, node_map
from cxsim.validate import marginal_table, run_all

V2_NEW = ("p16_IHC", "PD_L1_CPS", "Tumor_Size_cm", "Node_Status", "SCC_Ag", "CA125", "PDL1_Ordered",
          "Brachytherapy", "Cisplatin_Cycles", "OTT_over_56d")
DELIVERY = ("Brachytherapy", "Cisplatin_Cycles", "OTT_over_56d")
CONFIGS = [SimConfigV2(missingness_mode=m, simulate_survival=s, include_hemoglobin=h, parpi_benefit_rule=r)
           for m, s, h, r in itertools.product(("MCAR", "MAR", "MNAR", "none"), (False, True), (True, False),
                                                ("hrd", "hrd_or_gene"))]


def _gen(cfg, shift=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(cfg, shift=shift)


# ------------------------------------------------------------------------ v1 untouched
def test_v1_hash_unchanged_and_v2_frozen():
    """v1 stays frozen; v2 has its own frozen hash. Do not edit the hashes to make this pass."""
    assert SimConfig().structural_key() == FROZEN_CONFIG_HASH
    assert SimConfig.version == "v1" and SimConfigV2.version == "v2"
    assert SimConfigV2().structural_key() == FROZEN_CONFIG_HASH_V2
    assert config_for_version("v1").structural_key() == FROZEN_CONFIG_HASH
    assert not set(V2_NEW) & {nd.name for nd in build_nodes(SimConfig())}


def test_v1_output_bit_identical():
    """v1 data generation is byte-for-byte what benchmark-v1 produced (checksums recorded before v2 was added)."""
    c = _gen(SimConfig(n=1000, seed=3))
    h = lambda df: hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]  # noqa: E731
    assert h(c.observed) == "689d40171ac839e1"
    assert h(c.oracle) == "f4a50e919f2e7755"
    assert h(c.potential) == "4128cc8b61f9b971"
    assert c.metadata["benchmark_version"] == "v1"


# ------------------------------------------------------------------------ structure
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.missingness_mode}-surv{int(c.simulate_survival)}-"
                                                       f"hb{int(c.include_hemoglobin)}-{c.parpi_benefit_rule}")
def test_v2_tiers_acyclic_and_pag_sound(cfg):
    rank = {"L": -1, **{str(k): k for k in range(7)}}
    nodes = build_nodes(cfg)
    seen = set()
    for nd in nodes:
        for p in nd.parents:
            assert p in seen, f"{p} must be generated before {nd.name}"
            pt = next(x.tier for x in nodes if x.name == p)
            assert rank[pt] <= rank[nd.tier], f"tier violation {p} -> {nd.name}"
        for t in nd.terms:
            assert set(t.parents) <= set(nd.parents)
        seen.add(nd.name)
    gt = build_ground_truth(cfg, nodes)
    assert gt.full_dag.is_acyclic()
    assert pag_is_consistent_with_mag(gt.pag, gt.mag) and pag_is_consistent_with_mag(gt.pag_tiered, gt.mag)
    for i, j in zip(*np.nonzero(gt.directed)):
        assert rank[gt.tiers[gt.observed[i]]] <= rank[gt.tiers[gt.observed[j]]]


def test_v2_design_rules():
    cfg = SimConfigV2()
    nodes = node_map(build_nodes(cfg))
    tier = {k: v.tier for k, v in nodes.items()}
    assert tier["Treatment"] == "4" and tier["Response"] == "6"
    assert {tier[d] for d in DELIVERY} == {"5"}
    assert tier["PD_L1_CPS"] == "2" and tier["PDL1_Ordered"] == "3" and tier["Node_Status"] == "3"
    # delivery nodes are NOT descendants of Treatment, so do(Treatment) potential outcomes are exact
    gt = build_ground_truth(cfg, list(nodes.values()))
    desc = gt.full_dag.descendants("Treatment")
    assert not set(DELIVERY) & desc
    for d in DELIVERY:
        assert d in nodes["Response"].parents and "U_access" in nodes[d].parents
    assert "Hemoglobin" in nodes["Cisplatin_Cycles"].parents and "Hemoglobin" in nodes["OTT_over_56d"].parents
    # Node_Status precedes FIGO; PD-L1 modifies ICI; latent FIGO <-> Panel_Ordered kept
    assert "Node_Status" in nodes["FIGO_Stage"].parents and "Tumor_Size_cm" in nodes["FIGO_Stage"].parents
    assert {"PD_L1_CPS", "PDL1_Ordered"} <= set(nodes["Treatment"].parents)
    i, j = gt.observed.index("FIGO_Stage"), gt.observed.index("Panel_Ordered")
    assert gt.bidirected[i, j] == 1 and gt.directed[i, j] == gt.directed[j, i] == 0
    assert gt.pag.M[i, j] == ARROW and gt.pag.M[j, i] == ARROW
    assert not gt.full_dag.children("KMT2D_decoy") and not nodes["KMT2D_decoy"].parents


# ------------------------------------------------------------------------ data
def test_v2_new_marginals(cohort_v2):
    mt = marginal_table(cohort_v2.cfg, cohort_v2.oracle, cohort_v2.observed)
    checked = mt[mt["checked"]]
    assert checked["ok"].all(), checked[~checked["ok"].astype(bool)]
    for var in ("T_local_extent", "Node_Status", "PD_L1_CPS", "Tumor_Size_cm", "SCC_Ag", "CA125", "p16_IHC",
                "PDL1_Ordered", "Brachytherapy", "OTT_over_56d", "Cisplatin_Cycles"):
        assert var in set(checked["variable"]), var
    o = cohort_v2.oracle
    # clinical sanity: SCC-Ag raised mostly in squamous tumours; ICI uptake is trial-era low
    scc = o.loc[o["Histology"] == "SCC", "SCC_Ag"]
    adeno = o.loc[o["Histology"] == "Adeno", "SCC_Ag"]
    assert (scc > 1.5).mean() > 0.6 and (adeno > 1.5).mean() < 0.4
    era = o["Diagnosis_Year"] >= cohort_v2.cfg.ici_year
    assert 0.04 <= (o.loc[era, "Treatment"] == "CCRT+ICI").mean() <= 0.12
    assert o["Cisplatin_Cycles"].between(0, 6).all() and o["Tumor_Size_cm"].between(1.5, 12).all()


def test_v2_figo_iiic_consistent_with_nodes(cohort_v2):
    o = cohort_v2.oracle
    f, nd, T = o["FIGO_Stage"], o["Node_Status"], o["T_local_extent"]
    assert set(f.unique()) <= set(range(1, 9))
    assert ((f == 8) == (T == 4)).all()                       # IVA iff T4a
    assert (f[(nd == 1) & (T < 4)] == 6).all()                # pelvic nodes -> IIIC1
    assert (f[(nd == 2) & (T < 4)] == 7).all()                # para-aortic -> IIIC2
    assert not f[nd == 0].isin([6, 7]).any()                  # no IIIC without nodes
    assert not (f.isin([1, 2]) & (o["Tumor_Size_cm"] <= 4.0) & (nd == 0)).any()  # IB3/IIA2 need > 4 cm or nodes
    # node-negative local stages follow T
    loc = {0: {1, 2}, 1: {3}, 2: {4}, 3: {5}}
    for t, codes in loc.items():
        assert f[(nd == 0) & (T == t)].isin(codes).all()


def test_v2_pdl1_effect_modification(cohort_v2):
    c, cfg = cohort_v2, cohort_v2.cfg
    po, d = c.potential, c.numeric
    lo = special.logit(po["p_Y_do_ICI"].to_numpy()) - special.logit(po["p_Y_do_CCRT"].to_numpy())
    cps = d["PD_L1_CPS"]
    expect = (cfg.b_ici_base + cfg.b_ici_cps1 * (cps >= 1) + cfg.b_ici_cps10 * (cps >= 2)
              + cfg.b_ici_integration_extra * d["HPV_Integration"]) * cfg.effect_scale
    assert np.allclose(lo, expect, atol=1e-8)
    gain = po["p_Y_do_ICI"] - po["p_Y_do_CCRT"]
    assert gain[cps == 0].mean() < gain[cps == 1].mean() < gain[cps == 2].mean()
    # consistency: the realised arm's potential outcome is the observed Response
    arm = c.oracle["Treatment"].map({"CCRT": "CCRT", "CCRT+PARPi": "PARPi", "CCRT+ICI": "ICI"})
    y = np.array([po.loc[i, f"Y_do_{a}"] for i, a in enumerate(arm)])
    assert np.array_equal(y, c.oracle["Response"].to_numpy())


def test_v2_masking(cohort_v2):
    obs = cohort_v2.observed
    miss_p = (obs["Panel_Ordered"] == 0).to_numpy(bool)
    for col in GENOMIC_COLUMNS:
        assert np.array_equal(obs[col].isna().to_numpy(), miss_p)
    assert np.array_equal(obs["PD_L1_CPS"].isna().to_numpy(), (obs["PDL1_Ordered"] == 0).to_numpy(bool))
    routine = [x for x in obs.columns if x not in GENOMIC_COLUMNS + ("PD_L1_CPS",)]
    assert not obs[routine].isna().any().any()
    era = obs["Diagnosis_Year"] >= cohort_v2.cfg.ici_year
    assert obs.loc[era, "PDL1_Ordered"].mean() > 4 * obs.loc[~era, "PDL1_Ordered"].mean()
    assert "U_access" not in obs and "T_local_extent" not in obs


def test_v2_validation_and_files(cohort_v2, tmp_path):
    rep = run_all(cohort_v2, baselines=False, faithfulness_tests=False, verbose=False)
    assert rep["marginals_ok"] and rep["decoy"]["ok"] and rep["mnar"]["ok"] and rep["reversal"]["ok"]
    assert all(v["ok"] for v in rep["latent"].values() if isinstance(v, dict))
    out = write_cohort(cohort_v2, tmp_path, validation=rep)
    assert out.name.startswith("v2_")
    F = pd.read_csv(out / "gt_full_dag.csv", index_col=0)
    for nd in cohort_v2.nodes:
        assert set(F.index[F[nd.name] == 1]) == set(nd.parents)
    e = pd.read_csv(out / "edges.csv")
    assert set(zip(e.parent, e.child)) == {(p, nd.name) for nd in cohort_v2.nodes for p in nd.parents}
    tiers = json.loads((out / "tiers.json").read_text())
    assert tiers["benchmark_version"] == "v2" and len(tiers["order"]) == 8
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["benchmark_version"] == "v2" and meta["config_hash"] == FROZEN_CONFIG_HASH_V2
    assert "PD_L1_CPS" in meta["missingness"]["by_column"] and "figo2018_codes" in meta["v2"]


@pytest.mark.parametrize("shift", ["tcga_like", "mechanism"])
def test_v2_shifts(shift):
    c = _gen(SimConfigV2(n=1500, seed=6), shift=shift)
    mt = marginal_table(c.cfg, c.oracle, c.observed)
    assert mt.loc[mt["checked"], "ok"].all()
    assert c.metadata["benchmark_version"] == "v2"


def test_v2_cli(tmp_path):
    rc = main(["generate", "--version", "v2", "--n", "400", "--seed", "4", "--out", str(tmp_path), "--no-baselines",
               "--quiet"])
    assert rc == 0
    run = next(p for p in tmp_path.iterdir() if p.is_dir())
    assert run.name.startswith("v2_fudan_n400")
    assert "SCC_Ag" in pd.read_csv(run / "observed.csv").columns
