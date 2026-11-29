"""Small, dependency-free GLM likelihood-ratio tests and prediction metrics (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats


def _add_const(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float).reshape(len(X), -1)
    return np.column_stack([np.ones(len(X)), X])


def _drop_constant_cols(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X.reshape(len(X), 0)
    keep = X.std(axis=0) > 1e-12
    return X[:, keep]


def logistic_loglik(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, maxit: int = 100) -> tuple[float, np.ndarray]:
    X = _add_const(_drop_constant_cols(X))
    b = np.zeros(X.shape[1])
    for _ in range(maxit):
        eta = X @ b
        p = special.expit(eta)
        W = np.clip(p * (1 - p), 1e-10, None)
        g = X.T @ (y - p) - ridge * b
        H = (X * W[:, None]).T @ X + ridge * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = X @ b
    ll = float(np.sum(y * eta - np.logaddexp(0, eta)))
    return ll, b


def multinomial_loglik(X: np.ndarray, y: np.ndarray, K: int, ridge: float = 1e-4) -> float:
    X = _add_const(_drop_constant_cols(X))
    p = X.shape[1]
    Y = np.eye(K)[y.astype(int)]

    def f(theta):
        B = np.column_stack([np.zeros(p), theta.reshape(p, K - 1)])
        L = X @ B
        lse = special.logsumexp(L, axis=1)
        ll = np.sum(Y * L) - lse.sum()
        P = np.exp(L - lse[:, None])
        G = X.T @ (Y - P)
        return -ll + 0.5 * ridge * theta @ theta, -(G[:, 1:].ravel()) + ridge * theta

    res = optimize.minimize(f, np.zeros(p * (K - 1)), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return float(-res.fun)


def ordinal_loglik(X: np.ndarray, y: np.ndarray, K: int) -> float:
    """Proportional-odds (cumulative logit) MLE; y in 0..K-1."""
    X = _drop_constant_cols(np.asarray(X, float).reshape(len(y), -1))
    p = X.shape[1]
    y = y.astype(int)
    cum0 = np.cumsum(np.bincount(y, minlength=K) / len(y))[:-1]
    c0 = special.logit(np.clip(cum0, 1e-4, 1 - 1e-4))
    th0 = np.concatenate([[c0[0]], np.log(np.diff(c0).clip(1e-3))] + [np.zeros(p)])

    def nll(th):
        cuts = np.cumsum(np.concatenate([[th[0]], np.exp(th[1:K - 1])]))
        beta = th[K - 1:]
        eta = X @ beta if p else np.zeros(len(y))
        F = special.expit(np.concatenate([np.full((len(y), 1), -np.inf), cuts[None, :] - eta[:, None],
                                          np.full((len(y), 1), np.inf)], axis=1))
        pr = F[np.arange(len(y)), y + 1] - F[np.arange(len(y)), y]
        return -np.sum(np.log(np.clip(pr, 1e-300, None)))

    res = optimize.minimize(nll, th0, method="BFGS", options={"maxiter": 2000})
    return float(-res.fun)


def poisson_fit(X: np.ndarray, y: np.ndarray, maxit: int = 100) -> tuple[float, float]:
    """Return (deviance, pearson dispersion) of a log-link Poisson GLM."""
    X = _add_const(_drop_constant_cols(X))
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean() + 1e-9)
    for _ in range(maxit):
        mu = np.exp(X @ b)
        g = X.T @ (y - mu)
        H = (X * mu[:, None]).T @ X + 1e-8 * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    mu = np.exp(X @ b)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 2 * np.sum(np.where(y > 0, y * np.log(y / mu), 0) - (y - mu))
    phi = np.sum((y - mu) ** 2 / mu) / (len(y) - X.shape[1])
    return float(dev), float(phi)


def ols_rss(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    X = _add_const(_drop_constant_cols(X))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), X.shape[1]


def lrt(family: str, y: np.ndarray, X_full: np.ndarray, X_red: np.ndarray, K: int | None = None) -> tuple[float, float]:
    """Likelihood-ratio (or F / quasi-F) test of the extra columns in X_full. Returns (stat, p)."""
    X_full = _drop_constant_cols(np.asarray(X_full, float).reshape(len(y), -1))
    X_red = _drop_constant_cols(np.asarray(X_red, float).reshape(len(y), -1))
    df = X_full.shape[1] - X_red.shape[1]
    if df <= 0:
        return 0.0, 1.0
    if family == "binomial":
        l1, _ = logistic_loglik(X_full, y)
        l0, _ = logistic_loglik(X_red, y)
    elif family == "multinomial":
        l1, l0 = multinomial_loglik(X_full, y, K), multinomial_loglik(X_red, y, K)
        df *= K - 1
    elif family == "ordinal":
        l1, l0 = ordinal_loglik(X_full, y, K), ordinal_loglik(X_red, y, K)
    elif family == "poisson":
        d1, phi = poisson_fit(X_full, y)
        d0, _ = poisson_fit(X_red, y)
        F = max(d0 - d1, 0) / df / phi
        return float(F), float(stats.f.sf(F, df, len(y) - X_full.shape[1] - 1))
    elif family == "gaussian":
        r1, p1 = ols_rss(X_full, y)
        r0, _ = ols_rss(X_red, y)
        F = max(r0 - r1, 0) / df / (r1 / (len(y) - p1))
        return float(F), float(stats.f.sf(F, df, len(y) - p1))
    else:
        raise ValueError(family)
    stat = max(2 * (l1 - l0), 0.0)
    return float(stat), float(stats.chi2.sf(stat, df))


# ---------------------------------------------------------------------------- metrics
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def predict_logistic(X_tr, y_tr, X_te) -> np.ndarray:
    Xtr = np.asarray(X_tr, float)
    keep = Xtr.std(axis=0) > 1e-12
    _, b = logistic_loglik(Xtr[:, keep], y_tr)
    return special.expit(_add_const(np.asarray(X_te, float)[:, keep]) @ b)
