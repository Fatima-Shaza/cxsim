import warnings

import numpy as np
import pandas as pd
import pytest

from cxsim import generate, v2_config
from cxsim.io import write_cohort
from pipeline.s1b_v2 import baselines
from pipeline.s1b_v2.data import CARD, OBSERVED, Discretiser, load_run, random_split
from pipeline.s1b_v2.runner import run_one


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = generate(v2_config(n=600, seed=3))
    return write_cohort(c, tmp_path_factory.mktemp("s1b"))


def test_discretiser_and_masks(run_dir):
    run = load_run(run_dir)
    X = Discretiser.fit(run.obs).transform(run.obs)
    assert X.shape == (600, len(OBSERVED))
    for j, v in enumerate(OBSERVED):
        assert X[:, j].max() < CARD[v]
    pd_col = X[:, OBSERVED.index("PD_L1_CPS")]
    assert np.array_equal(pd_col < 0, run.pdl1 == 0)
    assert np.array_equal(X[:, OBSERVED.index("BRCA1_2")] < 0, run.panel == 0)
    routine = [j for j, v in enumerate(OBSERVED) if v not in baselines.ROUTINE]
    assert (np.delete(X, routine, axis=1) >= 0).all()


def test_baseline_features_finite(run_dir):
    run = load_run(run_dir)
    te = random_split(run)
    fe = baselines.ContinuousFeatures(run.obs[~te])
    Z = fe.transform(run.obs)
    assert np.isfinite(Z).all()
    assert "Panel_Ordered" not in baselines.PREDICTORS and "PDL1_Ordered" not in baselines.PREDICTORS


def test_run_one_end_to_end(run_dir):
    res = run_one(str(run_dir), do_g3=False, do_temporal=False)
    r = pd.DataFrame(res["rows"])
    e1 = r[(r.endpoint == "E1") & (r.subgroup == "PO0")]
    assert {"BN-G1", "BN-G2", "B3", "B1", "B2", "B2s", "B1d", "B2d", "bn_g1_complete"} <= set(e1.method)
    assert e1.ece.between(0, 1).all() and e1.auroc.between(0, 1).all()
    assert {"E2a_HRDhi", "E2b_BRCA", "E2c_PDL1pos"} <= set(r.endpoint)
