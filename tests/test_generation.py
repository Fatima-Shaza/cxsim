"""Data-level properties: missingness, reversal, potential outcomes, dtypes, reproducibility, shifts."""
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from cxsim import SimConfig, generate, small_cohort_config, temporal_split
from cxsim.config import GENOMIC_COLUMNS
from cxsim.scm import calibrate


def _gen(cfg, shift=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(cfg, shift=shift)


@pytest.mark.parametrize("mode,rate", list(itertools.product(("MCAR", "MAR", "MNAR"), (0.3, 0.4, 0.5))))
def test_missing_rate_hits_target(mode, rate):
    c = _gen(SimConfig(n=1500, seed=5, missingness_mode=mode, target_missing_rate=rate))
    realised = (c.observed["Panel_Ordered"] == 0).mean()
    assert abs(realised - rate) <= 0.01
    # genomic columns are NaN exactly where the panel was not ordered; routine columns never NaN
    miss = (c.observed["Panel_Ordered"] == 0).to_numpy(dtype=bool)
    for col in GENOMIC_COLUMNS:
        assert np.array_equal(c.observed[col].isna().to_numpy(), miss)
    routine = [x for x in c.observed.columns if x not in GENOMIC_COLUMNS]
    assert not c.observed[routine].isna().any().any()


@pytest.mark.parametrize("mode,es,rate", list(itertools.product(("MCAR", "MAR", "MNAR"), (0.5, 1.0), (0.3, 0.5))))
def test_reversal_holds_on_grid(mode, es, rate):
    cal = calibrate(SimConfig(missingness_mode=mode, effect_scale=es, target_missing_rate=rate))
    for arm in ("PARPi", "ICI"):
        r = cal["reference_ates"][arm]
        assert r["true_ATE"] > 0 > r["naive_expected"], (arm, r)


def test_reversal_in_sample(cohort):
    for arm in ("PARPi", "ICI"):
        v = cohort.metadata["reversal"][arm]
        assert v["scm_opposite_signs"] and v["sample_opposite_signs"]


def test_observed_hides_latents(cohort):
    assert "U_access" not in cohort.observed and "U_access" in cohort.oracle
    for c in ("p_Response", "ps_PARPi", "u_Response"):
        assert c not in cohort.observed


def test_potential_outcomes_consistency(cohort):
    """Common random numbers: Y(a) for the realised arm equals the observed Response."""
    po, o = cohort.potential, cohort.oracle
    arm = o["Treatment"].astype(str).map({"CCRT": "CCRT", "CCRT+PARPi": "PARPi", "CCRT+ICI": "ICI"})
    y_fact = np.choose(arm.map({"CCRT": 0, "PARPi": 1, "ICI": 2}).to_numpy(),
                       [po["Y_do_CCRT"], po["Y_do_PARPi"], po["Y_do_ICI"]])
    assert np.array_equal(y_fact.astype(int), o["Response"].astype(int).to_numpy())
    p_fact = np.choose(arm.map({"CCRT": 0, "PARPi": 1, "ICI": 2}).to_numpy(),
                       [po["p_Y_do_CCRT"], po["p_Y_do_PARPi"], po["p_Y_do_ICI"]])
    assert np.allclose(p_fact, o["p_Response"])
    # true heterogeneous effects: PARPi only helps HR-deficient tumours; ICI always >= 0.2 log-odds
    lo = lambda p: np.log(p / (1 - p))  # noqa: E731
    d_parp = lo(po["p_Y_do_PARPi"]) - lo(po["p_Y_do_CCRT"])
    hrd_hi = o["HRD_Score"] >= 42
    assert np.allclose(d_parp[hrd_hi], 0.9) and np.allclose(d_parp[~hrd_hi], 0.0)
    d_ici = lo(po["p_Y_do_ICI"]) - lo(po["p_Y_do_CCRT"])
    integ = o["HPV_Integration"] == 1
    assert np.allclose(d_ici[integ], 0.5) and np.allclose(d_ici[~integ], 0.2)


def test_positivity_era_gates(cohort):
    o = cohort.oracle
    assert (o.loc[o["Diagnosis_Year"] < 2018, "ps_PARPi"] == 0).all()
    assert (o.loc[o["Diagnosis_Year"] < 2021, "ps_ICI"] == 0).all()
    assert (o.loc[o["Diagnosis_Year"] < 2018, "Treatment"] != "CCRT+PARPi").all()
    assert cohort.metadata["positivity"]["PARPi"]["structural_zero_n"] > 0


def test_dtypes(cohort):
    ob = cohort.observed
    for c in ("HPV_Genotype", "Histology", "Treatment"):
        assert isinstance(ob[c].dtype, pd.CategoricalDtype)
    for c in ("BRCA1_2", "PIK3CA", "HRD_Score", "FIGO_Stage", "Panel_Ordered", "Response"):
        assert str(ob[c].dtype) == "Int64"
    hrd = cohort.oracle["HRD_Score"]
    assert hrd.min() >= 0 and hrd.max() <= 100 and hrd.mean() > hrd.median()  # right-skewed integer


def test_reproducible():
    a = _gen(SimConfig(n=300, seed=9))
    b = _gen(SimConfig(n=300, seed=9))
    c = _gen(SimConfig(n=300, seed=10))
    pd.testing.assert_frame_equal(a.oracle, b.oracle)
    pd.testing.assert_frame_equal(a.potential, b.potential)
    assert not a.oracle["Age"].equals(c.oracle["Age"])


def test_temporal_split_and_drift(cohort):
    tr, te = temporal_split(cohort)
    assert (tr["Diagnosis_Year"] < 2021).all() and (te["Diagnosis_Year"] >= 2021).all()
    assert te["Panel_Ordered"].mean() > tr["Panel_Ordered"].mean()  # testing uptake rises (SCM drift)
    assert (tr["Treatment"] == "CCRT+ICI").sum() == 0 and (te["Treatment"] == "CCRT+ICI").sum() > 0


def test_external_tcga_like():
    c = _gen(SimConfig(n=4000, seed=3), shift="tcga_like")
    o = c.oracle
    assert 0.15 <= (o["HPV_Genotype"] == "18").mean() <= 0.21
    assert abs((o["Histology"] == "Adeno").mean() - 0.20) < 0.025
    assert abs((o["Panel_Ordered"] == 0).mean() - 0.10) <= 0.01
    assert o["Age"].mean() > 51
    # mechanisms (slopes and Response / Treatment intercepts) are unchanged
    base = calibrate(SimConfig(n=4000, seed=3))["params"]
    assert c.params["Response"] == pytest.approx(base["Response"])
    assert np.allclose(c.params["FIGO_Stage"], base["FIGO_Stage"])


def test_mechanism_ood():
    c = _gen(SimConfig(n=4000, seed=3), shift="mechanism")
    assert c.oracle["is_ood"].sum() == 80
    assert c.metadata["mechanism_shift"].startswith("PIK3CA->Response")
    assert all(r["ok"] is not False for r in c.metadata["marginals"])


def test_small_cohort():
    c = _gen(small_cohort_config(150, 1))
    assert len(c.observed) == 150 and not c.observed.isna().any().any()
    with pytest.raises(ValueError):
        small_cohort_config(50)


def test_survival(cohort_surv):
    ob = cohort_surv.observed
    assert {"Time_to_Relapse", "Event"} <= set(ob.columns)
    assert "T_relapse" not in ob and "C_censor" not in ob
    assert (ob["Time_to_Relapse"] > 0).all() and set(ob["Event"].unique()) <= {0, 1}
    assert all(r["ok"] is not False for r in cohort_surv.metadata["marginals"])
