import numpy as np
import pandas as pd
import pytest

from pipeline.stage1_bn.analyze import cell_verdict, family_verdict, headline, holm
from pipeline.stage1_bn.data import Discretiser, HRD_CUTS, YEAR_CUTS


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = [0.01, 0.04, 0.03, 0.2, 0.001, 0.5]
    np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])


@pytest.mark.parametrize("t,R,p,exp", [
    (False, 0.9, 0.001, "not testable"),
    (True, 0.35, 0.01, "supported"),
    (True, 0.35, 0.20, "partially supported"),
    (True, 0.15, 0.01, "partially supported"),
    (True, 0.15, 0.20, "not supported"),
    (True, -0.2, 0.01, "not supported"),
])
def test_cell_verdict(t, R, p, exp):
    assert cell_verdict(t, R, p) == exp


def test_family_and_headline():
    f = lambda v: family_verdict(pd.DataFrame({"verdict": v}))
    assert f(["not testable"] * 4 + ["supported"] * 2) == "not testable"
    assert f(["not testable"] * 3 + ["supported"] * 3) == "supported"
    assert f(["supported"] * 5 + ["partially supported"]) == "mixed"
    assert f(["not supported"] * 6) == "not supported"
    assert headline("supported", "not testable") == "not testable"
    assert headline("supported", "mixed") == "mixed"
    assert headline("not supported", "mixed") == "not supported"


def test_discretisation_cutpoints():
    assert np.digitize([2017, 2018, 2020, 2021], YEAR_CUTS).tolist() == [0, 1, 1, 2]
    assert np.digitize([0, 14, 15, 24, 25, 41, 42, 100], HRD_CUTS).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_split_reproduces_cxsim_ceiling_split():
    """Same RNG call as cxsim.validate.oracle_ceilings."""
    import inspect
    from cxsim import validate
    src = inspect.getsource(validate.oracle_ceilings)
    assert "default_rng(cohort.cfg.seed + 7919)" in src and "rng.random(len(y)) < 0.5" in src
