"""Pre-grid tests required by prereg/s4_treatment_targets.md §7."""
import warnings

import numpy as np
import pandas as pd
import pytest

from cxsim import generate, v2_config
from cxsim.io import write_cohort
from pipeline.stage1_bn.bn import BN
from pipeline.s4_treatment import bn_do
from pipeline.s4_treatment.cohort import ARMS, MASKED, Scaler, design, load, modifiers, numeric_frame
from pipeline.s4_treatment.estimators import aipw_blocks, folds_for, mean_se, outcome, propensity
from pipeline.s4_treatment.mice import mice
from pipeline.s4_treatment.outmiss import mask_outcome


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = generate(v2_config(n=4000, seed=11, missingness_mode="MNAR", effect_scale=1.0))
    return write_cohort(c, tmp_path_factory.mktemp("s4"))


def test_aipw_with_u_recovers_theta(run_dir):
    """AIPW given U_access (no masking) recovers the sample ATE within 2 SE, for both add-ons."""
    r = load(run_dir)
    Fo = numeric_frame(r.orc)
    sc = Scaler(Fo)
    T = Fo["T"].to_numpy(int)
    Y = Fo["Response"].to_numpy(float)
    for arm, a in ARMS.items():
        E = r.eligible(arm)
        FE = Fo[E].reset_index(drop=True)
        folds = folds_for(E.sum(), r.seed)
        e = propensity(design(FE, sc, "pair", with_u=True)[0], T[E], folds)
        Xv = design(FE, sc, "value", with_u=True)[0]
        mua, mu0 = outcome(Xv, modifiers(FE, "value"), T[E], Y[E], folds, a)
        est, se = mean_se(aipw_blocks(T[E], Y[E], a, e, mua, mu0)["phi"])
        theta = r.truths(arm)["ATE"]
        assert abs(est - theta) < 2 * se, (arm, est, se, theta)


def _toy_bn():
    """X -> T, X -> Y, U -> T, U -> Y, T -> Y; X, U roots; U hidden. All binary."""
    nodes = ["X", "U", "Treatment", "Response"]
    card = {v: 2 for v in nodes}
    pa = {"X": [], "U": [], "Treatment": ["X", "U"], "Response": ["X", "U", "Treatment"]}
    bn = BN.build(nodes, card, pa)
    pX, pU = np.array([0.6, 0.4]), np.array([0.3, 0.7])
    pT = np.zeros((2, 2, 2)); pY = np.zeros((2, 2, 2, 2))
    rng = np.random.default_rng(0)
    for x in range(2):
        for u in range(2):
            t1 = rng.uniform(0.1, 0.9); pT[x, u] = [1 - t1, t1]
            for t in range(2):
                y1 = rng.uniform(0.1, 0.9); pY[x, u, t] = [1 - y1, y1]
    for v, th in (("X", pX), ("U", pU), ("Treatment", pT), ("Response", pY)):
        bn.cpds[v].theta, bn.cpds[v].logtheta = th, np.log(th)
    return bn, pX, pU, pT, pY


def test_bn_do_query_matches_truncated_factorisation():
    bn, pX, pU, pT, pY = _toy_bn()
    X = np.array([[0, -1, 0, 0], [1, -1, 1, 1], [0, -1, 1, -1], [1, -1, 0, -1]])
    for a in (0, 1):
        q = bn_do.do_query(bn, X, a, "U", [1])
        for i, x in enumerate(X[:, 0]):
            # truncated factorisation: drop P(T | X, U); U is independent of X, so P(u | x) = P(u)
            hand = sum(pU[u] * pY[x, u, a, 1] for u in range(2))
            assert q["p_y"][i] == pytest.approx(hand, abs=1e-10)
            assert q["p_ym"][i] == pytest.approx(pU[1] * pY[x, 1, a, 1], abs=1e-10)
            assert q["p_m"][i] == pytest.approx(pU[1], abs=1e-10)
            # and it is NOT the observational conditional P(Y | T = a, X), which updates U through T
            post_u = pU * pT[x, :, a] / (pU * pT[x, :, a]).sum()
            cond = sum(post_u[u] * pY[x, u, a, 1] for u in range(2))
            assert abs(cond - hand) > 1e-6


def test_mice_leaves_observed_cells_untouched(run_dir):
    r = load(run_dir)
    F = numeric_frame(r.obs)
    imps = mice(F, Scaler(F), m=2, cycles=2, seed=1)
    for G in imps:
        for v in MASKED:
            o = F[v].notna().to_numpy()
            assert np.array_equal(G[v].to_numpy()[o], F[v].to_numpy()[o])
            assert G[v].notna().all()
        other = [c for c in F.columns if c not in MASKED]
        pd.testing.assert_frame_equal(G[other], F[other])


@pytest.mark.parametrize("mode", ["MAR", "MNAR"])
def test_outcome_mask_rate(run_dir, mode):
    r = load(run_dir)
    for seed in range(1, 6):
        m = mask_outcome(r.obs, mode, seed)
        assert abs(m.mean() - 0.10) <= 0.005
    if mode == "MNAR":   # the MNAR term really makes non-responders more likely to be missing
        y = r.obs["Response"].to_numpy(int)
        assert m[y == 0].mean() > m[y == 1].mean()
