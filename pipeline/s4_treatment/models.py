"""Small, fast regression primitives shared by MICE and the estimators."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.special import expit


def logit_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, C: float = 1.0, iters: int = 50,
              offset: np.ndarray | None = None) -> np.ndarray:
    """L2-penalised logistic regression by Newton-IRLS. Same optimum as sklearn LogisticRegression(C=C):
    minimise C * sum_i w_i logloss_i + 0.5 ||beta||^2 (intercept unpenalised). Returns [intercept, beta...]."""
    n, p = X.shape
    Z = np.hstack([np.ones((n, 1)), X])
    w = np.ones(n) if w is None else np.asarray(w, float)
    off = 0.0 if offset is None else offset
    pen = np.full(p + 1, 1.0 / C)
    pen[0] = 0.0
    b = np.zeros(p + 1)
    ybar = np.clip(np.average(y, weights=w), 1e-4, 1 - 1e-4)
    b[0] = np.log(ybar / (1 - ybar))
    for _ in range(iters):
        mu = expit(Z @ b + off)
        g = Z.T @ (w * (y - mu)) - pen * b
        H = (Z * (w * mu * (1 - mu))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(p + 1)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def logit_predict(b: np.ndarray, X: np.ndarray, offset=0.0) -> np.ndarray:
    return expit(b[0] + X @ b[1:] + offset)


def mlogit_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, C: float = 1.0):
    """Multinomial logistic (sklearn lbfgs, L2, C). Returns a fitted model; classes absent from y are handled by
    ``mlogit_predict``."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=C, max_iter=3000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y, sample_weight=w)
    return m


def mlogit_predict(m, X: np.ndarray, K: int) -> np.ndarray:
    P = np.zeros((len(X), K))
    P[:, m.classes_.astype(int)] = m.predict_proba(X)
    return P


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    Z = np.hstack([np.ones((len(X), 1)), X])
    pen = np.full(Z.shape[1], lam)
    pen[0] = 0.0
    return np.linalg.solve(Z.T @ Z + np.diag(pen), Z.T @ y)


def ridge_predict(b, X):
    return b[0] + X @ b[1:]
