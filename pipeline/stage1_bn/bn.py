"""Discrete Bayesian network with tabular / logistic CPDs, EM over hidden cells and exact enumeration inference.

Data are integer matrices ``X`` (rows x nodes) with ``-1`` marking a hidden value (a masked genomic cell, a
latent node, or the prediction target). Rows are grouped by their hidden pattern. Within a group, every joint
configuration of the hidden variables is enumerated (at most a few thousand), and the log joint is evaluated
exactly for each row and configuration. That gives exact posteriors and exact observed-data log-likelihoods.
There is no approximate inference anywhere.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

LOG_FLOOR = np.log(1e-12)


# --------------------------------------------------------------------------- CPDs
class TableCPD:
    """P(child | parents) as a dense table, Dirichlet prior alpha[k] per parent configuration (posterior mean)."""

    kind = "table"

    def __init__(self, card_child: int, card_parents: list[int], alpha: np.ndarray):
        self.card = card_child
        self.pcards = list(card_parents)
        self.alpha = np.asarray(alpha, float)  # (card_child,), same for every parent configuration
        self.shape = tuple(self.pcards) + (self.card,)
        self.set_counts(np.zeros(self.shape))

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.shape))

    def set_counts(self, counts: np.ndarray) -> None:
        c = counts + self.alpha
        self.theta = c / c.sum(axis=-1, keepdims=True)
        self.logtheta = np.log(self.theta)

    def log_proba(self, pvals: list[np.ndarray]) -> np.ndarray:
        """pvals: one int array per parent, all the same shape S. Returns S + (card,)."""
        if not pvals:
            return self.logtheta
        return self.logtheta[tuple(pvals)]

    def fit(self, pvals: list[np.ndarray], y: np.ndarray, w: np.ndarray) -> None:
        flat = np.ravel_multi_index(tuple(pvals) + (y,), self.shape)
        counts = np.bincount(flat, weights=w, minlength=self.n_cells).reshape(self.shape)
        self.set_counts(counts)


class LogitCPD:
    """P(child | parents) by (multinomial) logistic regression on one-hot parents.

    Features: one-hot of every parent (reference level 0 dropped), plus Treatment one-hot x every other parent's
    one-hot when ``interact_idx`` (the position of Treatment among the parents) is given. L2 penalty, sklearn C.
    """

    kind = "logit"

    def __init__(self, card_child: int, card_parents: list[int], interact_idx: int | None = None, C: float = 1.0):
        self.card = card_child
        self.pcards = list(card_parents)
        self.interact_idx = interact_idx
        self.C = C
        self.model = None
        self.classes_ = np.arange(card_child)

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.pcards) * self.card)

    def design(self, pvals: list[np.ndarray]) -> np.ndarray:
        pv = [np.asarray(v).ravel() for v in pvals]
        n = len(pv[0]) if pv else 0
        blocks = []
        for v, k in zip(pv, self.pcards):
            blocks.append((v[:, None] == np.arange(1, k)[None, :]).astype(float))
        X = np.hstack(blocks) if blocks else np.zeros((n, 0))
        if self.interact_idx is not None:
            T = blocks[self.interact_idx]
            others = [b for i, b in enumerate(blocks) if i != self.interact_idx]
            if others:
                O = np.hstack(others)
                X = np.hstack([X, (T[:, :, None] * O[:, None, :]).reshape(n, -1)])
        return X

    def fit(self, pvals: list[np.ndarray], y: np.ndarray, w: np.ndarray) -> None:
        from sklearn.linear_model import LogisticRegression

        X = self.design(pvals)
        y = np.asarray(y).ravel()
        w = np.asarray(w, float).ravel()
        keep = w > 1e-10
        X, y, w = X[keep], y[keep], w[keep]
        present = np.unique(y)
        if len(present) == 1:  # degenerate: constant child in training data
            self.model = ("const", int(present[0]))
            return
        if self.model is None or isinstance(self.model, tuple):
            self.model = LogisticRegression(C=self.C, max_iter=2000, warm_start=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.model.fit(X, y, sample_weight=w)
            except ValueError:  # warm start with a changed class set
                from sklearn.linear_model import LogisticRegression
                self.model = LogisticRegression(C=self.C, max_iter=2000, warm_start=True)
                self.model.fit(X, y, sample_weight=w)

    def log_proba(self, pvals: list[np.ndarray]) -> np.ndarray:
        shape = np.asarray(pvals[0]).shape
        n = int(np.prod(shape))
        out = np.full((n, self.card), np.log(1e-6))
        if isinstance(self.model, tuple):
            out[:, self.model[1]] = 0.0
        else:
            lp = self.model.predict_log_proba(self.design(pvals))
            out[:, self.model.classes_.astype(int)] = lp
        # classes absent from training get probability 1e-6; renormalise
        out = out - logsumexp(out, axis=1, keepdims=True)
        return out.reshape(shape + (self.card,))


# --------------------------------------------------------------------------- network
@dataclass
class BN:
    nodes: list[str]
    card: dict[str, int]
    parents: dict[str, list[str]]
    cpds: dict[str, object] = field(default_factory=dict)
    history: list[float] = field(default_factory=list)
    n_iter: int = 0

    def __post_init__(self):
        self.idx = {v: i for i, v in enumerate(self.nodes)}

    # ------------------------------------------------------------ construction
    @classmethod
    def build(cls, nodes, card, parents, X_train=None, prior_strength: float = 2.0, max_cells: int = 5000,
              C: float = 1.0, interact_with: str | None = "Treatment", force_kind: dict | None = None) -> "BN":
        """Tabular CPD when the CPT has <= max_cells cells, else logistic.

        Prior: alpha_k = prior_strength * m_k, where m is the child's training marginal on observed values with
        +0.5 per state (Amendment 1, A1.4).
        """
        bn = cls(list(nodes), dict(card), {v: list(parents.get(v, [])) for v in nodes})
        force_kind = force_kind or {}
        for v in bn.nodes:
            pa = bn.parents[v]
            pc = [card[p] for p in pa]
            cells = int(np.prod(pc) * card[v]) if pa else card[v]
            kind = force_kind.get(v, "table" if cells <= max_cells else "logit")
            if kind == "table":
                if X_train is not None:
                    col = X_train[:, bn.idx[v]]
                    c = np.bincount(col[col >= 0], minlength=card[v]).astype(float)
                else:
                    c = np.zeros(card[v])
                m = (c + 0.5) / (c.sum() + 0.5 * card[v])
                bn.cpds[v] = TableCPD(card[v], pc, prior_strength * m)
            else:
                ii = pa.index(interact_with) if interact_with in pa and v != interact_with else None
                bn.cpds[v] = LogitCPD(card[v], pc, interact_idx=ii, C=C)
        return bn

    def logit_nodes(self) -> list[str]:
        return [v for v in self.nodes if self.cpds[v].kind == "logit"]

    # ------------------------------------------------------------ enumeration core
    def _groups(self, X: np.ndarray):
        """Yield (row_indices, hidden_node_indices) for each distinct hidden pattern."""
        H = X < 0
        pats, inv = np.unique(H, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        for g, pat in enumerate(pats):
            yield np.flatnonzero(inv == g), [int(j) for j in np.flatnonzero(pat)]

    def _family_values(self, Xg: np.ndarray, hid: list[int], fam: list[int]):
        """Values of the family members on the family's hidden sub-configurations.

        Returns (vals, sub_index): vals[j] has shape (n, Kf) for family member j, and sub_index (K,) maps every
        full hidden configuration to its family sub-configuration.
        """
        n = len(Xg)
        hcards = [self.card[self.nodes[h]] for h in hid]
        fh = [h for h in hid if h in fam]  # hidden family members, in hidden order
        fcards = [self.card[self.nodes[h]] for h in fh]
        Kf = int(np.prod(fcards)) if fh else 1
        sub = np.unravel_index(np.arange(Kf), fcards) if fh else ()
        vals = []
        for f in fam:
            if f in fh:
                vals.append(np.broadcast_to(sub[fh.index(f)][None, :], (n, Kf)))
            else:
                vals.append(np.broadcast_to(Xg[:, f][:, None], (n, Kf)))
        if hid:
            full = np.unravel_index(np.arange(int(np.prod(hcards))), hcards)
            if fh:
                sub_index = np.ravel_multi_index([full[hid.index(h)] for h in fh], fcards)
            else:
                sub_index = np.zeros(len(full[0]), int)
        else:
            sub_index = np.zeros(1, int)
        return vals, sub_index, Kf, fh

    def _log_joint(self, Xg: np.ndarray, hid: list[int], skip: set[str] = frozenset()) -> np.ndarray:
        """(n, K) log joint over every hidden configuration (K = 1 if nothing is hidden)."""
        n = len(Xg)
        K = int(np.prod([self.card[self.nodes[h]] for h in hid])) if hid else 1
        L = np.zeros((n, K))
        for v in self.nodes:
            if v in skip:
                continue
            j = self.idx[v]
            pa = [self.idx[p] for p in self.parents[v]]
            fam = pa + [j]
            vals, sub_index, Kf, fh = self._family_values(Xg, hid, fam)
            lp = self.cpds[v].log_proba(list(vals[:-1])) if pa else \
                np.broadcast_to(self.cpds[v].log_proba([]), (n, Kf, self.card[v]))
            lf = np.take_along_axis(lp, np.asarray(vals[-1])[..., None].astype(int), axis=-1)[..., 0]  # (n, Kf)
            L += np.maximum(lf, LOG_FLOOR)[:, sub_index]
        return L

    # ------------------------------------------------------------ public inference
    def loglik(self, X: np.ndarray) -> float:
        tot = 0.0
        for rows, hid in self._groups(X):
            tot += float(logsumexp(self._log_joint(X[rows], hid), axis=1).sum())
        return tot

    def posterior_marginal(self, X: np.ndarray, target: str) -> np.ndarray:
        """P(target | observed entries of each row), exact; the target is treated as hidden."""
        X = X.copy()
        t = self.idx[target]
        X[:, t] = -1
        out = np.zeros((len(X), self.card[target]))
        for rows, hid in self._groups(X):
            L = self._log_joint(X[rows], hid)
            post = np.exp(L - logsumexp(L, axis=1, keepdims=True))
            cards = [self.card[self.nodes[h]] for h in hid]
            post = post.reshape((len(rows),) + tuple(cards))
            ax = hid.index(t)
            out[rows] = post.sum(axis=tuple(i + 1 for i in range(len(hid)) if i != ax))
        return out

    # ------------------------------------------------------------ learning
    def _expected_stats(self, X: np.ndarray, post_override=None, need_ll: bool = True):
        """E-step: per node, (parent value arrays, child values, weights) over expanded rows; plus log-lik."""
        acc = {v: ([], [], []) for v in self.nodes}
        ll = 0.0
        for rows, hid in self._groups(X):
            Xg = X[rows]
            n = len(rows)
            if hid:
                if post_override is not None:
                    post = post_override(rows, hid)
                else:
                    L = self._log_joint(Xg, hid)
                    lse = logsumexp(L, axis=1, keepdims=True)
                    ll += float(lse.sum())
                    post = np.exp(L - lse)
            else:
                if post_override is None and need_ll:
                    ll += float(self._log_joint(Xg, hid).sum())
                post = np.ones((n, 1))
            for v in self.nodes:
                j = self.idx[v]
                fam = [self.idx[p] for p in self.parents[v]] + [j]
                vals, sub_index, Kf, fh = self._family_values(Xg, hid, fam)
                if fh:
                    # marginalise the posterior onto family sub-configurations: (n,K) @ (K,Kf) indicator
                    ind = np.zeros((len(sub_index), Kf))
                    ind[np.arange(len(sub_index)), sub_index] = 1.0
                    w = post @ ind
                else:
                    w = np.ones((n, 1))
                pv, y, ww = acc[v]
                pv.append([np.asarray(a).ravel() for a in vals[:-1]])
                y.append(np.asarray(vals[-1]).ravel())
                ww.append(w.ravel())
        return acc, ll

    def _m_step(self, acc) -> None:
        for v in self.nodes:
            pvl, yl, wl = acc[v]
            if not yl:
                continue
            npa = len(self.parents[v])
            pv = [np.concatenate([p[i] for p in pvl]).astype(int) for i in range(npa)]
            y = np.concatenate(yl).astype(int)
            w = np.concatenate(wl)
            self.cpds[v].fit(pv, y, w)

    def fit(self, X: np.ndarray, max_iter: int = 200, tol: float = 1e-6, init: str = "complete_case",
            rng: np.random.Generator | None = None, latent: list[str] = ()) -> "BN":
        """EM. Initialisation: complete-case M-step (rows with nothing hidden), or random responsibilities over
        always-latent nodes when ``latent`` is non-empty and no row is complete."""
        X = np.asarray(X, int)
        n = len(X)
        complete = (X >= 0).all(axis=1)
        if latent:
            rng = rng or np.random.default_rng(0)
            lat_idx = {self.idx[v] for v in latent}
            only_latent = ((X < 0).sum(axis=1) == len(lat_idx)) & (X[:, list(lat_idx)] < 0).all(axis=1)

            def rand_post(rows, hid):
                K = int(np.prod([self.card[self.nodes[h]] for h in hid]))
                return rng.dirichlet(np.ones(K), size=len(rows))

            acc, _ = self._expected_stats(X[only_latent], post_override=rand_post)
        elif complete.any():
            acc, _ = self._expected_stats(X[complete], need_ll=False)
        else:
            raise ValueError("no complete rows for complete-case initialisation")
        self._m_step(acc)
        self.history = []
        prev = -np.inf
        for it in range(1, max_iter + 1):
            acc, ll = self._expected_stats(X)
            self.history.append(ll / n)
            self._m_step(acc)
            self.n_iter = it
            if abs(ll / n - prev) < tol:
                break
            prev = ll / n
        return self
