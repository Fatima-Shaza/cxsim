import itertools

import numpy as np
import pytest

from pipeline.stage1_bn.bn import BN, TableCPD

NODES = ["A", "B", "C", "D", "E"]
CARD = {"A": 2, "B": 3, "C": 2, "D": 2, "E": 3}
PARENTS = {"A": [], "B": ["A"], "C": ["A"], "D": ["B", "C"], "E": ["C", "D"]}


def _true_tables(rng):
    th = {}
    for v in NODES:
        shape = tuple(CARD[p] for p in PARENTS[v]) + (CARD[v],)
        th[v] = rng.dirichlet(np.ones(CARD[v]) * 2, size=shape[:-1]) if PARENTS[v] else rng.dirichlet(np.ones(CARD[v]) * 2)
    return th


def _sample(th, n, rng):
    X = np.zeros((n, len(NODES)), int)
    for j, v in enumerate(NODES):
        P = th[v][tuple(X[:, NODES.index(p)] for p in PARENTS[v])] if PARENTS[v] else np.tile(th[v], (n, 1))
        u = rng.random(n)[:, None]
        X[:, j] = (u > np.cumsum(P, axis=1)).sum(axis=1)
    return X


def _brute_marginal(bn, row, target):
    """Sum the full joint over every assignment of the hidden entries, one scalar CPD lookup at a time."""
    hid = [j for j, x in enumerate(row) if x < 0 or NODES[j] == target]
    t = NODES.index(target)
    out = np.zeros(CARD[target])
    for vals in itertools.product(*[range(CARD[NODES[j]]) for j in hid]):
        x = row.copy()
        x[hid] = vals
        lp = 0.0
        for v in NODES:
            pv = [np.array([x[NODES.index(p)]]) for p in PARENTS[v]]
            lpv = bn.cpds[v].log_proba(pv)
            lp += (lpv[0] if PARENTS[v] else lpv)[x[NODES.index(v)]]
        out[x[t]] += np.exp(lp)
    return out / out.sum()


@pytest.mark.parametrize("logit_node", [None, "D"])
def test_enumeration_equals_brute_force(logit_node):
    rng = np.random.default_rng(0)
    th = _true_tables(rng)
    X = _sample(th, 3000, rng)
    force = {logit_node: "logit"} if logit_node else {}
    bn = BN.build(NODES, CARD, PARENTS, X, force_kind=force)
    bn.fit(X, max_iter=1)  # complete data: sets every CPD (including the logistic one)
    for v in NODES:  # tables: use random (non-fitted) parameters so the test is not trivially symmetric
        if isinstance(bn.cpds[v], TableCPD):
            bn.cpds[v].theta = th[v]
            bn.cpds[v].logtheta = np.log(th[v])
    Xq = X[:40].copy()
    mask = rng.random(Xq.shape) < 0.4
    Xq[mask] = -1
    for target in NODES:
        fast = bn.posterior_marginal(Xq, target)
        for i in range(len(Xq)):
            np.testing.assert_allclose(fast[i], _brute_marginal(bn, Xq[i], target), atol=1e-12)


def test_loglik_equals_brute_force():
    rng = np.random.default_rng(1)
    th = _true_tables(rng)
    X = _sample(th, 2000, rng)
    bn = BN.build(NODES, CARD, PARENTS, X)
    bn.fit(X, max_iter=1)
    Xq = X[:30].copy()
    Xq[rng.random(Xq.shape) < 0.3] = -1
    tot = 0.0
    for row in Xq:
        hid = [j for j, x in enumerate(row) if x < 0]
        s = 0.0
        for vals in itertools.product(*[range(CARD[NODES[j]]) for j in hid]):
            x = row.copy()
            x[hid] = vals
            s += np.exp(sum(bn.cpds[v].logtheta[tuple(x[NODES.index(p)] for p in PARENTS[v]) + (x[NODES.index(v)],)]
                            for v in NODES))
        tot += np.log(s)
    assert bn.loglik(Xq) == pytest.approx(tot, abs=1e-9)


def test_em_recovers_cpts_with_mcar_holes():
    rng = np.random.default_rng(2)
    th = _true_tables(rng)
    X = _sample(th, 20000, rng)
    Xm = X.copy()
    for v in ("B", "C", "D"):  # 40% MCAR holes in three interior nodes
        j = NODES.index(v)
        Xm[rng.random(len(X)) < 0.4, j] = -1
    bn = BN.build(NODES, CARD, PARENTS, Xm).fit(Xm, max_iter=500, tol=1e-9)
    assert bn.n_iter > 1
    # the Dirichlet prior makes EM target the posterior, so the likelihood may dip by ~1e-9/row near convergence
    assert all(np.diff(bn.history) > -1e-6)
    err = max(np.abs(bn.cpds[v].theta - th[v]).max() for v in NODES)
    assert err < 0.03, err


def test_em_recovers_logistic_cpd_with_mcar_holes():
    """D | B, C is a true main-effects logistic; EM with a logistic CPD and 40% MCAR holes in B recovers it."""
    rng = np.random.default_rng(3)
    th = _true_tables(rng)
    coef_b, coef_c, b0 = np.array([0.0, 1.0, -1.5]), np.array([0.0, 0.8]), -0.3
    pD1 = 1 / (1 + np.exp(-(b0 + coef_b[:, None] + coef_c[None, :])))       # (B, C)
    th["D"] = np.stack([1 - pD1, pD1], axis=-1)
    X = _sample(th, 20000, rng)
    Xm = X.copy()
    Xm[rng.random(len(X)) < 0.4, NODES.index("B")] = -1
    bn = BN.build(NODES, CARD, PARENTS, Xm, force_kind={"D": "logit"}).fit(Xm, max_iter=300, tol=1e-8)
    assert bn.n_iter > 1
    gb, gc = np.meshgrid(np.arange(3), np.arange(2), indexing="ij")
    est = np.exp(bn.cpds["D"].log_proba([gb, gc]))[..., 1]
    assert np.abs(est - pD1).max() < 0.03
