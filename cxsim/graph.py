"""Ground-truth graphs: full DAG, latent projection (ADMG), MAG, PAG and CPDAG.

Edge-mark convention used by :class:`MarkGraph` (and ``gt_pag.json``):
``M[i, j]`` is the mark **at node j** on the edge between i and j.
0 = no edge, 1 = tail (-), 2 = arrowhead (>), 3 = circle (o).
So ``i -> j`` is ``M[i, j] = 2, M[j, i] = 1`` and ``i <-> j`` is ``M[i, j] = M[j, i] = 2``.

PAG construction (exact oracle, no approximation)
-------------------------------------------------
1. MAG from the full DAG with latents and no selection variables (Richardson & Spirtes 2002):
   observed X, Y are adjacent iff they are not d-separated by
   ``An({X, Y}) ∩ O \\ {X, Y}`` (if any separating set exists, this one works). Then
   X -> Y if X ∈ An(Y), Y -> X if Y ∈ An(X), otherwise X <-> Y.
2. PAG = oracle FCI on that MAG: same skeleton, all circles, then R0 (unshielded colliders),
   R1-R4 (R4 = discriminating paths, collider status read from the MAG, which is invariant
   within the Markov equivalence class) and R8-R10 (Zhang 2008). R5-R7 are omitted because
   there is no selection bias. With ``tiers`` given, the tier background knowledge is applied
   after R0 (an arrowhead at the later-tier end) and the rules are re-run.
The tests cross-check this against causal-learn's FCI with a d-separation oracle.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

NONE, TAIL, ARROW, CIRCLE = 0, 1, 2, 3
MARK_NAME = {TAIL: "tail", ARROW: "arrow", CIRCLE: "circle"}
MARK_CHAR_LEFT = {TAIL: "-", ARROW: "<", CIRCLE: "o"}
MARK_CHAR_RIGHT = {TAIL: "-", ARROW: ">", CIRCLE: "o"}


@dataclass
class DAG:
    nodes: list[str]
    parents: dict[str, tuple[str, ...]]

    def adjacency(self) -> np.ndarray:
        idx = {v: i for i, v in enumerate(self.nodes)}
        A = np.zeros((len(self.nodes),) * 2, dtype=int)
        for c, ps in self.parents.items():
            for p in ps:
                A[idx[p], idx[c]] = 1
        return A

    def children(self, v: str) -> list[str]:
        return [c for c, ps in self.parents.items() if v in ps]

    def ancestors(self, vs) -> set[str]:
        out, stack = set(), list(vs)
        while stack:
            v = stack.pop()
            if v in out:
                continue
            out.add(v)
            stack.extend(self.parents.get(v, ()))
        return out

    def descendants(self, v: str) -> set[str]:
        out, stack = set(), [v]
        while stack:
            x = stack.pop()
            if x in out:
                continue
            out.add(x)
            stack.extend(self.children(x))
        return out

    def is_acyclic(self) -> bool:
        indeg = {v: len(self.parents.get(v, ())) for v in self.nodes}
        q = [v for v, d in indeg.items() if d == 0]
        seen = 0
        while q:
            v = q.pop()
            seen += 1
            for c in self.children(v):
                indeg[c] -= 1
                if indeg[c] == 0:
                    q.append(c)
        return seen == len(self.nodes)

    def d_separated(self, x: str, y: str, z: set[str]) -> bool:
        """Moralised-ancestral-graph criterion (Lauritzen)."""
        anc = self.ancestors({x, y} | set(z))
        nbr: dict[str, set[str]] = {v: set() for v in anc}
        for c in anc:
            ps = [p for p in self.parents.get(c, ()) if p in anc]
            for p in ps:
                nbr[p].add(c)
                nbr[c].add(p)
            for a, b in itertools.combinations(ps, 2):
                nbr[a].add(b)
                nbr[b].add(a)
        seen, stack = {x}, [x]
        while stack:
            v = stack.pop()
            for w in nbr[v]:
                if w in z or w in seen:
                    continue
                if w == y:
                    return False
                seen.add(w)
                stack.append(w)
        return True


def dag_from_nodes(nodes) -> DAG:
    return DAG([nd.name for nd in nodes], {nd.name: tuple(nd.parents) for nd in nodes})


# --------------------------------------------------------------------- projection
def latent_projection(dag: DAG, latents: set[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Verma latent projection to an ADMG over observed nodes.

    X -> Y if a directed path X -> ... -> Y has only latent intermediates.
    X <-> Y if some latent L reaches both via directed paths with only latent intermediates.
    """
    obs = [v for v in dag.nodes if v not in latents]
    idx = {v: i for i, v in enumerate(obs)}
    D = np.zeros((len(obs),) * 2, dtype=int)
    B = np.zeros_like(D)

    def reach_through_latents(start: str) -> set[str]:
        out, stack, seen = set(), list(dag.children(start)), set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            if v in latents:
                stack.extend(dag.children(v))
            else:
                out.add(v)
        return out

    for x in obs:
        for y in reach_through_latents(x):
            D[idx[x], idx[y]] = 1
    for lat in latents:
        if lat not in dag.parents:
            continue
        r = sorted(reach_through_latents(lat))
        for a, b in itertools.combinations(r, 2):
            B[idx[a], idx[b]] = B[idx[b], idx[a]] = 1
    return obs, D, B


# ----------------------------------------------------------------------------- MAG
class MarkGraph:
    def __init__(self, nodes: list[str], M: np.ndarray):
        self.nodes = list(nodes)
        self.M = np.array(M, dtype=int)
        self.idx = {v: i for i, v in enumerate(self.nodes)}

    def adj(self, i: int, j: int) -> bool:
        return self.M[i, j] != NONE

    def edges(self):
        n = len(self.nodes)
        for i in range(n):
            for j in range(i + 1, n):
                if self.M[i, j]:
                    yield i, j

    def edge_str(self, i: int, j: int) -> str:
        return f"{self.nodes[i]} {MARK_CHAR_LEFT[self.M[j, i]]}-{MARK_CHAR_RIGHT[self.M[i, j]]} {self.nodes[j]}"

    def to_json(self) -> dict:
        return {
            "convention": "mark_x is the endpoint mark at x, mark_y at y (tail/arrow/circle)",
            "nodes": self.nodes,
            "edges": [{"x": self.nodes[i], "y": self.nodes[j], "mark_x": MARK_NAME[self.M[j, i]],
                       "mark_y": MARK_NAME[self.M[i, j]], "edge": self.edge_str(i, j)} for i, j in self.edges()],
        }

    @classmethod
    def from_json(cls, d: dict) -> "MarkGraph":
        inv = {v: k for k, v in MARK_NAME.items()}
        nodes = d["nodes"]
        idx = {v: i for i, v in enumerate(nodes)}
        M = np.zeros((len(nodes),) * 2, dtype=int)
        for e in d["edges"]:
            i, j = idx[e["x"]], idx[e["y"]]
            M[j, i] = inv[e["mark_x"]]
            M[i, j] = inv[e["mark_y"]]
        return cls(nodes, M)

    def to_text(self) -> str:
        return "\n".join(self.edge_str(i, j) for i, j in self.edges()) + "\n"


def mag_from_dag(dag: DAG, latents: set[str]) -> MarkGraph:
    obs = [v for v in dag.nodes if v not in latents]
    n = len(obs)
    M = np.zeros((n, n), dtype=int)
    for i, j in itertools.combinations(range(n), 2):
        x, y = obs[i], obs[j]
        z = (dag.ancestors({x, y}) - {x, y}) - set(latents)
        if dag.d_separated(x, y, z):
            continue
        anc_y, anc_x = dag.ancestors({y}), dag.ancestors({x})
        if x in anc_y:
            M[i, j], M[j, i] = ARROW, TAIL
        elif y in anc_x:
            M[i, j], M[j, i] = TAIL, ARROW
        else:
            M[i, j] = M[j, i] = ARROW
    return MarkGraph(obs, M)


# ----------------------------------------------------------------------------- PAG
def pag_from_mag(mag: MarkGraph, tiers: dict[str, int] | None = None) -> MarkGraph:
    G = mag.M
    n = len(mag.nodes)
    M = np.where(G != NONE, CIRCLE, NONE)
    adj = lambda a, b: M[a, b] != NONE  # noqa: E731
    is_collider_mag = lambda a, b, c: G[a, b] == ARROW and G[c, b] == ARROW  # noqa: E731

    # R0: unshielded colliders (read from the MAG; invariant over the equivalence class)
    for b in range(n):
        nb = [a for a in range(n) if adj(a, b)]
        for a, c in itertools.combinations(nb, 2):
            if not adj(a, c) and is_collider_mag(a, b, c):
                M[a, b] = M[c, b] = ARROW

    def apply_tiers() -> bool:
        ch = False
        if not tiers:
            return ch
        for i, j in itertools.product(range(n), range(n)):
            if adj(i, j) and tiers[mag.nodes[i]] < tiers[mag.nodes[j]] and M[i, j] == CIRCLE:
                M[i, j] = ARROW  # later-tier node cannot be an ancestor of the earlier one
                ch = True
        return ch

    apply_tiers()

    def pd_edge(a, b) -> bool:  # a *-* b potentially directed a -> b
        return adj(a, b) and M[b, a] != ARROW and M[a, b] != TAIL

    def uncovered_pd_paths(start, end, first_exclude=None, max_len=None):
        """Yield uncovered potentially-directed paths start -> ... -> end (as node lists)."""
        stack = [[start]]
        while stack:
            path = stack.pop()
            last = path[-1]
            for w in range(n):
                if w in path or not pd_edge(last, w):
                    continue
                if len(path) == 1 and first_exclude is not None and w == first_exclude:
                    continue
                if len(path) >= 2 and adj(path[-2], w):
                    continue  # covered
                newp = path + [w]
                if w == end:
                    yield newp
                elif max_len is None or len(newp) < max_len:
                    stack.append(newp)

    def rule4() -> bool:
        ch = False
        for b in range(n):
            for c in range(n):
                if not adj(b, c) or M[c, b] != CIRCLE:  # R4 needs b o-* c (circle at b)
                    continue
                for a in range(n):
                    if a in (b, c) or not (adj(a, b) and adj(a, c)):
                        continue
                    # a must be a collider-on-path parent of c: a -> c and a <-* b
                    if not (M[a, c] == ARROW and M[c, a] == TAIL and M[b, a] == ARROW):
                        continue
                    # BFS backwards from a for d
                    queue = [[b, a]]
                    found = False
                    while queue and not found:
                        path = queue.pop(0)
                        cur = path[-1]
                        for d in range(n):
                            if d in path or d == c or not adj(d, cur) or M[d, cur] != ARROW:
                                continue
                            if not adj(d, c):
                                # discriminating path <d, ..., a, b, c>
                                if is_collider_mag(a, b, c):  # b not in sepset(d, c)
                                    M[a, b] = M[c, b] = M[b, a] = M[b, c] = ARROW
                                else:
                                    M[b, c], M[c, b] = ARROW, TAIL
                                ch = found = True
                                break
                            if M[d, c] == ARROW and M[c, d] == TAIL and M[cur, d] == ARROW:
                                queue.append(path + [d])
                    if found:
                        break
        return ch

    changed = True
    while changed:
        changed = False
        for a, b, c in itertools.permutations(range(n), 3):
            if not (adj(a, b) and adj(b, c)):
                continue
            # R1
            if M[a, b] == ARROW and M[c, b] == CIRCLE and not adj(a, c):
                M[c, b], M[b, c] = TAIL, ARROW
                changed = True
            # R2
            if adj(a, c) and M[a, c] == CIRCLE:
                if (M[a, b] == ARROW and M[b, a] == TAIL and M[b, c] == ARROW) or \
                        (M[a, b] == ARROW and M[b, c] == ARROW and M[c, b] == TAIL):
                    M[a, c] = ARROW
                    changed = True
            # R8
            if adj(a, c) and M[a, c] == ARROW and M[c, a] == CIRCLE:
                if M[b, a] == TAIL and M[a, b] in (ARROW, CIRCLE) and M[b, c] == ARROW and M[c, b] == TAIL:
                    M[c, a] = TAIL
                    changed = True
        # R3
        for b in range(n):
            for a, c in itertools.permutations(range(n), 2):
                if a == b or c == b or adj(a, c) or not (adj(a, b) and adj(c, b)):
                    continue
                if not (M[a, b] == ARROW and M[c, b] == ARROW):
                    continue
                for d in range(n):
                    if d in (a, b, c):
                        continue
                    if adj(a, d) and adj(c, d) and adj(d, b) and M[a, d] == CIRCLE and M[c, d] == CIRCLE \
                            and M[d, b] == CIRCLE:
                        M[d, b] = ARROW
                        changed = True
        if rule4():
            changed = True
        # R9 / R10 for every a o-> c
        for a, c in itertools.permutations(range(n), 2):
            if not (adj(a, c) and M[a, c] == ARROW and M[c, a] == CIRCLE):
                continue
            done = False
            for p in uncovered_pd_paths(a, c, first_exclude=c):  # R9
                if not adj(p[1], c):
                    M[c, a] = TAIL
                    changed = done = True
                    break
            if done:
                continue
            parents_c = [b for b in range(n) if b != a and adj(b, c) and M[b, c] == ARROW and M[c, b] == TAIL]
            for b, d in itertools.combinations(parents_c, 2):
                p1s = [[a, b]] if pd_edge(a, b) else []
                p1s += [p for p in uncovered_pd_paths(a, b, first_exclude=c) if len(p) > 2 and c not in p]
                p2s = [[a, d]] if pd_edge(a, d) else []
                p2s += [p for p in uncovered_pd_paths(a, d, first_exclude=c) if len(p) > 2 and c not in p]
                if any(p1[1] != p2[1] and not adj(p1[1], p2[1]) for p1 in p1s for p2 in p2s):
                    M[c, a] = TAIL
                    changed = done = True
                    break
        if apply_tiers():
            changed = True
    return MarkGraph(mag.nodes, M)


def pag_is_consistent_with_mag(pag: MarkGraph, mag: MarkGraph) -> bool:
    """Every non-circle PAG mark equals the MAG mark and the skeletons agree."""
    if not np.array_equal(pag.M != NONE, mag.M != NONE):
        return False
    fixed = (pag.M != NONE) & (pag.M != CIRCLE)
    return bool(np.all(pag.M[fixed] == mag.M[fixed]))


# --------------------------------------------------------------------------- CPDAG
def cpdag_from_adjacency(nodes: list[str], A: np.ndarray) -> np.ndarray:
    """CPDAG (Meek rules R1-R3) of a DAG.

    Returns C with C[i, j] = 1 and C[j, i] = 0 for a compelled i -> j, and
    C[i, j] = C[j, i] = 1 for a reversible (undirected) edge.
    """
    n = len(nodes)
    skel = (A + A.T) > 0
    C = skel.astype(int)  # start undirected
    for b in range(n):
        ps = [a for a in range(n) if A[a, b]]
        for a, c in itertools.combinations(ps, 2):
            if not skel[a, c]:
                C[b, a] = C[b, c] = 0
    directed = lambda i, j: C[i, j] == 1 and C[j, i] == 0  # noqa: E731
    undirected = lambda i, j: C[i, j] == 1 and C[j, i] == 1  # noqa: E731
    changed = True
    while changed:
        changed = False
        for a, b, c in itertools.permutations(range(n), 3):
            if directed(a, b) and undirected(b, c) and not skel[a, c]:  # R1
                C[c, b] = 0
                changed = True
            if directed(a, b) and directed(b, c) and undirected(a, c):  # R2
                C[c, a] = 0
                changed = True
        for a, b in itertools.permutations(range(n), 2):  # R3
            if not undirected(a, b):
                continue
            cs = [c for c in range(n) if undirected(a, c) and directed(c, b)]
            for c, d in itertools.combinations(cs, 2):
                if not skel[c, d]:
                    C[b, a] = 0
                    changed = True
                    break
    return C


# ------------------------------------------------------------ circle-mark witnesses
def mag_as_dag(nodes: list[str], M: np.ndarray) -> DAG:
    """DAG whose d-separations over ``nodes`` equal the m-separations of MAG ``M`` (a <-> b gets a latent parent)."""
    par: dict[str, list[str]] = {v: [] for v in nodes}
    for i, j in itertools.combinations(range(len(nodes)), 2):
        if M[i, j] == ARROW and M[j, i] == TAIL:
            par[nodes[j]].append(nodes[i])
        elif M[j, i] == ARROW and M[i, j] == TAIL:
            par[nodes[i]].append(nodes[j])
        elif M[i, j] == ARROW and M[j, i] == ARROW:
            lat = f"_L{i}_{j}"
            par[lat] = []
            par[nodes[i]].append(lat)
            par[nodes[j]].append(lat)
        elif M[i, j] != NONE:
            raise ValueError("not a MAG without selection: undirected or circle edge present")
    return DAG(list(par), {k: tuple(v) for k, v in par.items()})


def _is_ancestral(nodes: list[str], M: np.ndarray) -> bool:
    g = mag_as_dag(nodes, M)
    if not g.is_acyclic():
        return False
    n = len(nodes)
    directed = DAG(list(nodes), {nodes[j]: tuple(nodes[i] for i in range(n) if M[i, j] == ARROW and M[j, i] == TAIL)
                                 for j in range(n)})
    for i, j in itertools.combinations(range(n), 2):
        if M[i, j] == ARROW and M[j, i] == ARROW:
            if nodes[i] in directed.ancestors({nodes[j]}) or nodes[j] in directed.ancestors({nodes[i]}):
                return False
    return True


def markov_equivalent_sampled(nodes, M1, M2, max_exact: int = 2, n_random: int = 60, seed: int = 0) -> bool:
    """Same skeleton and identical m-separation for every pair given every set of size <= ``max_exact``
    plus ``n_random`` random sets per pair. (Necessary condition checked exhaustively up to that size.)"""
    if not np.array_equal(M1 != NONE, M2 != NONE):
        return False
    g1, g2 = mag_as_dag(nodes, M1), mag_as_dag(nodes, M2)
    rng = np.random.default_rng(seed)
    for i, j in itertools.combinations(range(len(nodes)), 2):
        rest = [v for k, v in enumerate(nodes) if k not in (i, j)]
        sets = [set(s) for k in range(max_exact + 1) for s in itertools.combinations(rest, k)]
        sets += [{v for v in rest if rng.random() < p} for p in (0.3, 0.6, 0.9) for _ in range(n_random // 3)]
        for z in sets:
            if g1.d_separated(nodes[i], nodes[j], z) != g2.d_separated(nodes[i], nodes[j], z):
                return False
    return True


def find_arrowhead_witness(pag: MarkGraph, mag: MarkGraph, at: str, other: str, max_tries: int = 4096):
    """Search for a MAG Markov-equivalent to ``mag`` with an arrowhead at ``at`` on the edge at-other.

    Used to prove that a PAG circle is genuinely undetermined. Candidates start from the PAG:
    the target circle becomes an arrowhead, every o-o component is oriented in each possible way
    (bounded by ``max_tries``), o-> edges start from the true MAG's marks, and o-> edges that would make the graph
    put ``at`` into An(``other``) (edges from De(at) into An(other)) are turned into <->. Returns the witness mark matrix or ``None``.
    """
    nodes = pag.nodes
    ix = pag.idx
    P = pag.M
    a, c = ix[at], ix[other]
    if P[c, a] != CIRCLE:
        raise ValueError("no circle at that endpoint")
    oo = [(i, j) for i, j in itertools.combinations(range(len(nodes)), 2) if P[i, j] == CIRCLE and P[j, i] == CIRCLE]
    choices = (3 if len(oo) <= 7 else 2)
    for t, combo in enumerate(itertools.product(range(choices), repeat=len(oo))):
        if t >= max_tries:
            break
        M = P.copy()
        for (i, j), ch in zip(oo, combo):
            M[i, j], M[j, i] = [(ARROW, TAIL), (TAIL, ARROW), (ARROW, ARROW)][ch]
        M[c, a] = ARROW
        if M[a, c] == CIRCLE:
            M[a, c] = ARROW
        circ = [(i, j) for i in range(len(nodes)) for j in range(len(nodes)) if M[j, i] == CIRCLE]  # circle at i
        for i, j in circ:
            M[j, i] = mag.M[j, i]  # undetermined o-> marks start from the true MAG
        for _ in range(len(circ) + 1):  # repair: keep `at` out of An(other)
            if _is_ancestral(nodes, M):
                break
            n_ = len(nodes)
            dirm = DAG(list(nodes), {nodes[y]: tuple(nodes[x] for x in range(n_)
                                                     if M[x, y] == ARROW and M[y, x] == TAIL) for y in range(n_)})
            de_at = dirm.descendants(at)
            an_other = dirm.ancestors({other})
            flips = [(i, j) for i, j in circ if M[j, i] == TAIL and M[i, j] == ARROW
                     and nodes[i] in de_at and nodes[j] in an_other]
            direct = [(i, j) for i, j in flips if nodes[j] == other]
            flips = direct or flips  # prefer the minimal change: only edges straight into `other`
            if not flips:
                break
            for i, j in flips:
                M[j, i] = ARROW  # i -> j (from i o-> j) becomes i <-> j
        if _is_ancestral(nodes, M) and markov_equivalent(mag.M, M):  # exact criterion (defined below)
            return M
    return None


# --------------------------------------------------------- exact Markov equivalence
def _is_collider(M: np.ndarray, a: int, b: int, c: int) -> bool:
    """b is a collider on the subpath <a, b, c> (arrowheads at b from both sides)."""
    return M[a, b] == ARROW and M[c, b] == ARROW


def discriminating_paths(M: np.ndarray) -> dict[tuple[int, ...], bool]:
    """All discriminating paths of MAG ``M``, mapped to whether the discriminated vertex is a collider.

    A path u = <X, Q1, ..., Qk, V, Y> (k >= 1) is discriminating for V if X and Y are not adjacent and
    every Qi is a collider on u and a parent of Y (Spirtes & Richardson 1996; Zhang 2008). Paths are
    stored with X first. Enumerated by depth-first search backwards from V; each Qi must satisfy
    Qi -> Y, so the search is short on clinical-size graphs.
    """
    n = M.shape[0]
    adj = M != NONE
    parent_of = lambda q, y: M[q, y] == ARROW and M[y, q] == TAIL  # noqa: E731
    out: dict[tuple[int, ...], bool] = {}
    for y in range(n):
        for v in range(n):
            if v == y or not adj[v, y]:
                continue
            # stack of reversed partial paths [V, Q1, ...]; the last Q must be a collider once extended
            stack = [[v, q] for q in range(n) if q not in (v, y) and adj[q, v] and parent_of(q, y)
                     and M[v, q] == ARROW]
            while stack:
                rev = stack.pop()
                q = rev[-1]
                for x in range(n):
                    if x in rev or x == y or not adj[x, q] or M[x, q] != ARROW:
                        continue  # q must be a collider: arrowhead at q from x as well
                    if not adj[x, y]:
                        path = tuple([x] + rev[::-1] + [y])
                        out[path] = _is_collider(M, rev[1], v, y)  # V's path neighbours: Q1 and Y
                    elif parent_of(x, y) and M[q, x] == ARROW:
                        stack.append(rev + [x])  # x becomes another collider-parent of y
    return out


def markov_equivalent(M1: np.ndarray, M2: np.ndarray) -> bool:
    """Exact Markov equivalence of two MAGs (no selection variables).

    Spirtes & Richardson (1996) / Ali, Richardson & Spirtes (2009): equivalent iff (i) same skeleton,
    (ii) same unshielded colliders, (iii) for every path that is discriminating for V in BOTH graphs,
    V is a collider on it in one iff in the other. Uses no d-separation code, so it is independent of
    :meth:`DAG.d_separated`.
    """
    if not np.array_equal(M1 != NONE, M2 != NONE):
        return False
    n = M1.shape[0]
    adj = M1 != NONE
    for b in range(n):
        nb = [a for a in range(n) if adj[a, b]]
        for a, c in itertools.combinations(nb, 2):
            if not adj[a, c] and _is_collider(M1, a, b, c) != _is_collider(M2, a, b, c):
                return False
    d1, d2 = discriminating_paths(M1), discriminating_paths(M2)
    for path in d1.keys() & d2.keys():
        if d1[path] != d2[path]:
            return False
    return True
