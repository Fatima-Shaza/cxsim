"""S2 learners (prereg/s2_structure_targets.md §3). Each returns ``{"kind": "pag"|"cpdag", "matrix": ndarray, ...}``.

Conventions
* ``cpdag``: ``C[i, j] = 1, C[j, i] = 0`` for i -> j; both 1 for an undirected edge (a DAG is valid input).
* ``pag``: ``M[i, j]`` = endpoint mark at j (``cxsim.graph``: 1 tail, 2 arrow, 3 circle, 0 no edge).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import time
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from cxsim import score
from cxsim.graph import ARROW, CIRCLE, NONE, TAIL

from . import data

REPO = Path(__file__).resolve().parents[2]
JAR = Path("/home/ubuntu/cxsim/tools/crosscheck/causal-cmd-7.6.8-jar-with-dependencies.jar")
SCRATCH = Path(os.environ.get("S2_SCRATCH", "/tmp/s2_structure"))
TABCAUSAL_PY = Path(os.environ.get("S2_TABCAUSAL_PY", SCRATCH / "venv_tabcausal/bin/python"))
GCASTLE_PY = Path(os.environ.get("S2_GCASTLE_PY", SCRATCH / "venv_gcastle/bin/python"))
TABCAUSAL_CKPT = {"v3": Path(os.environ.get("S2_TABCAUSAL_V3", SCRATCH / "ckpt/checkpoints/tabcausal-v3.pt")),
                  "base": Path(os.environ.get("S2_TABCAUSAL_BASE", SCRATCH / "ext/TabCausal/checkpoints/tabcausal-base.pt"))}

ALPHA = 0.01                     # every CI test (PC, FCI, MVPC, Tetrad DG-LRT, TabCausal pruning)
N_BOOT = 100
TETRAD_TIMEOUT = 600             # seconds per causal-cmd call
EXT_TIMEOUT = 1800               # seconds per NOTEARS-MLP / TabCausal call (prereg §3.7)
DAG_GNN_TIMEOUT = 3600           # seconds per DAG-GNN call (prereg §3.7)


# ------------------------------------------------------------------ causal-learn (PC, FCI, GES, MVPC)
def _bk(path):
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    t = data.tiers(path)
    bk = BackgroundKnowledge()
    for v in data.OBSERVED:
        bk.add_node_to_tier(GraphNode(v), t[v])
    return bk


@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def run_pc(path) -> dict:
    from causallearn.search.ConstraintBased.PC import pc
    X = data.discretised(path)
    with _quiet():
        cg = pc(X, ALPHA, "gsq", background_knowledge=_bk(path), node_names=data.OBSERVED, show_progress=False)
    return {"kind": "cpdag", "matrix": score.cpdag_from_causallearn(cg.G.graph)}


def run_fci(path) -> dict:
    from causallearn.search.ConstraintBased.FCI import fci
    X = data.discretised(path)
    with _quiet():
        G, _ = fci(X, "gsq", ALPHA, background_knowledge=_bk(path), node_names=data.OBSERVED, show_progress=False)
    return {"kind": "pag", "matrix": score.marks_from_causallearn(G.graph)}


def run_ges(path) -> dict:
    from causallearn.search.ScoreBased.GES import ges
    X = data.discretised(path)
    with _quiet():
        rec = ges(X, score_func="local_score_BDeu", node_names=data.OBSERVED)
    return {"kind": "cpdag", "matrix": score.cpdag_from_causallearn(rec["G"].graph)}


def run_mvpc(path) -> dict:
    """MVPC on the masked observed.csv (NaN in unmeasured cells), mv_fisherz + permutation-based correction."""
    from causallearn.search.ConstraintBased.PC import pc
    X = data.standardised(data.numeric(path, masked=True).to_numpy())
    with _quiet():
        cg = pc(X, ALPHA, "mv_fisherz", mvpc=True, correction_name="MV_Crtn_Fisher_Z",
                background_knowledge=_bk(path), node_names=data.OBSERVED, show_progress=False)
    return {"kind": "cpdag", "matrix": score.cpdag_from_causallearn(cg.G.graph),
            "missing_fraction": float(np.isnan(X).mean())}


# ------------------------------------------------------------------ Tetrad (BOSS-FCI, GRaSP-FCI)
_EP = {"-": TAIL, "<": ARROW, ">": ARROW, "o": CIRCLE}


def knowledge_text(path) -> str:
    t = data.tiers(path)
    lines = ["/knowledge", "addtemporal"]
    for k in sorted(set(t.values())):
        lines.append(f"{k + 1} " + " ".join(v for v in data.OBSERVED if t[v] == k))
    return "\n".join(lines + ["", "forbiddirect", "", "requiredirect", ""])


def parse_tetrad_edges(text: str, nodes=data.OBSERVED) -> np.ndarray:
    """Parse the ``Graph Edges:`` block of a causal-cmd output file into a mark matrix (M[i, j] = mark at j)."""
    idx = {v: i for i, v in enumerate(nodes)}
    M = np.zeros((len(nodes), len(nodes)), dtype=int)
    block = text.split("Graph Edges:", 1)[1]
    for line in block.splitlines():
        parts = line.strip().split()
        if len(parts) < 4 or not parts[0].rstrip(".").isdigit():
            if parts and not parts[0].rstrip(".").isdigit():
                break
            continue
        a, e, b = parts[1], parts[2], parts[3]
        assert len(e) == 3 and e[1] == "-", line
        i, j = idx[a], idx[b]
        M[j, i] = _EP[e[0]]           # mark at a
        M[i, j] = _EP[e[2]]           # mark at b
    return M


def tetrad_once(alg: str, csv: Path, knowledge: Path, workdir: Path, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.time()
    cmd = ["java", "-Xmx1g", "-XX:+UseSerialGC", "-XX:ActiveProcessorCount=1", "-jar", str(JAR),
           "--algorithm", alg, "--data-type", "mixed", "--dataset", str(csv), "--delimiter", "comma",
           "--numCategories", str(data.TETRAD_NUM_CATEGORIES), "--score", "dg-bic-score", "--test", "dg-lr-test",
           "--knowledge", str(knowledge), "--alpha", str(ALPHA), "--penaltyDiscount", "1",
           "--completeRuleSetUsed", "--seed", str(seed), "--prefix", "g", "--out", str(workdir)]
    subprocess.run(cmd, cwd=workdir, check=True, timeout=TETRAD_TIMEOUT, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    M = parse_tetrad_edges((workdir / "g_out.txt").read_text())
    return M, time.time() - t0


def run_tetrad(alg: str, path, b: int, seed: int) -> dict:
    """b = 0: the full data; b >= 1: bootstrap resample b (rows with replacement, rng(seed * 1000 + b))."""
    df = data.tetrad_mixed(path)
    if b > 0:
        rows = np.random.default_rng(seed * 1000 + b).integers(0, len(df), len(df))
        df = df.iloc[rows].reset_index(drop=True)
    with tempfile.TemporaryDirectory(prefix="s2tet_") as td:
        td = Path(td)
        df.to_csv(td / "d.csv", index=False)
        (td / "k.txt").write_text(knowledge_text(path))
        M, sec = tetrad_once(alg, td / "d.csv", td / "k.txt", td, seed)
    return {"kind": "pag", "matrix": M, "seconds": sec}


def edge_type(M: np.ndarray, i: int, j: int) -> tuple[int, int]:
    """(mark at j, mark at i) for pair i < j; (0, 0) when non-adjacent."""
    return int(M[i, j]), int(M[j, i])


def bootstrap_ensemble(graphs: list[np.ndarray], top_k: int = 10) -> dict:
    """Majority ensemble and top-k consensus graphs over bootstrap PAGs (prereg §3.1).

    * edge probability p_ij = share of resamples with i, j adjacent;
    * majority graph: adjacent iff p_ij >= 0.5, marks = the modal edge type among resamples where adjacent
      (ties broken by the order in which the types were first seen);
    * consensus score of a resample graph = sum over pairs of log f(its edge type for that pair); the top-k
      graphs by this score form the top-k ensemble.
    """
    B = len(graphs)
    d = graphs[0].shape[0]
    counts: dict[tuple[int, int], Counter] = {}
    for i, j in combinations(range(d), 2):
        counts[(i, j)] = Counter(edge_type(G, i, j) for G in graphs)
    P = np.zeros((d, d))
    Mj = np.zeros((d, d), dtype=int)
    for (i, j), c in counts.items():
        present = B - c.get((0, 0), 0)
        P[i, j] = P[j, i] = present / B
        if present / B >= 0.5:
            (mij, mji), _ = max(((k, v) for k, v in c.items() if k != (0, 0)), key=lambda kv: kv[1])
            Mj[i, j], Mj[j, i] = mij, mji
    cons = []
    for G in graphs:
        s = sum(np.log(counts[(i, j)][edge_type(G, i, j)] / B) for i, j in combinations(range(d), 2))
        cons.append(float(s))
    order = list(np.argsort(cons)[::-1][:top_k])
    return {"edge_probability": P, "majority": Mj, "consensus": cons, "top_k": [int(o) for o in order]}


# ------------------------------------------------------------------ external tools (TabCausal, gCastle)
def _ext(py: Path, script: str, args: list[str], timeout: int) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env.update({k: "2" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    subprocess.run([str(py), "-I", str(REPO / "pipeline/s2_structure" / script), *args], check=True,
                   timeout=timeout, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def tabcausal_probabilities(path, ckpt: str = "v3", device: str = "cuda:0") -> tuple[np.ndarray, float]:
    X = data.standardised(data.numeric(path).to_numpy())
    with tempfile.TemporaryDirectory(prefix="s2tc_") as td:
        np.savez(Path(td) / "x.npz", x=X)
        _ext(TABCAUSAL_PY, "ext_tabcausal.py", ["--checkpoint", str(TABCAUSAL_CKPT[ckpt]), "--input",
             str(Path(td) / "x.npz"), "--output", str(Path(td) / "p.npz"), "--device", device], EXT_TIMEOUT)
        z = np.load(Path(td) / "p.npz")
        return z["probabilities"], float(z["seconds"])


def dag_from_probabilities(P: np.ndarray, threshold: float = 0.5, forbidden: np.ndarray | None = None) -> np.ndarray:
    """i -> j iff P[i, j] > threshold and P[i, j] > P[j, i] (a 2-cycle keeps the likelier direction; exact ties
    keep i -> j for i < j). ``forbidden[i, j]`` (tier violations) are zeroed first."""
    P = P.copy()
    np.fill_diagonal(P, 0.0)
    if forbidden is not None:
        P[forbidden] = 0.0
    d = P.shape[0]
    A = np.zeros((d, d), dtype=int)
    for i, j in combinations(range(d), 2):
        if max(P[i, j], P[j, i]) > threshold:
            if P[i, j] >= P[j, i]:
                A[i, j] = 1
            else:
                A[j, i] = 1
    return A


def ci_prune(A: np.ndarray, X: np.ndarray, alpha: float = ALPHA, max_depth: int = 2) -> tuple[np.ndarray, int]:
    """PC-stable-style pruning restricted to the edges of A: remove i - j when i _||_ j | S (G^2 on the discretised
    data) for some S of size <= max_depth drawn from adj(i) \\ {j} or adj(j) \\ {i}. Orientation of kept edges is
    unchanged. Returns the pruned matrix and the number of edges removed."""
    from causallearn.utils.cit import CIT
    test = CIT(X, "gsq")
    A = A.copy()
    d = A.shape[0]
    removed = 0
    for depth in range(max_depth + 1):
        S_adj = (A + A.T) > 0
        drop = []
        for i, j in combinations(range(d), 2):
            if not S_adj[i, j]:
                continue
            for sides in (set(np.flatnonzero(S_adj[i])) - {j}, set(np.flatnonzero(S_adj[j])) - {i}):
                done = False
                for S in combinations(sorted(sides), depth):
                    if test(i, j, list(S)) > alpha:
                        drop.append((i, j))
                        done = True
                        break
                if done:
                    break
        for i, j in set(drop):
            A[i, j] = A[j, i] = 0
            removed += 1
    return A, removed


def run_tabcausal(path, variant: str, ckpt: str = "v3", P: np.ndarray | None = None) -> dict:
    sec = 0.0
    if P is None:
        P, sec = tabcausal_probabilities(path, ckpt)
    if variant == "zs":
        A = dag_from_probabilities(P)
        extra = {}
    elif variant == "tier_ci":
        A = dag_from_probabilities(P, forbidden=data.tier_forbidden(path))
        A, removed = ci_prune(A, data.discretised(path))
        extra = {"ci_removed": removed}
    else:
        raise ValueError(variant)
    return {"kind": "cpdag", "matrix": A, "seconds": sec, "probabilities": P, **extra}


def run_gcastle(path, method: str, device: str = "gpu", seed: int = 0) -> dict:
    X = data.standardised(data.numeric(path).to_numpy())
    with tempfile.TemporaryDirectory(prefix="s2gc_") as td:
        np.savez(Path(td) / "x.npz", x=X)
        _ext(GCASTLE_PY, "ext_gcastle.py", ["--method", method, "--input", str(Path(td) / "x.npz"), "--output",
             str(Path(td) / "a.npz"), "--device", device, "--seed", str(seed)],
             DAG_GNN_TIMEOUT if method == "dag_gnn" else EXT_TIMEOUT)
        z = np.load(Path(td) / "a.npz")
        return {"kind": "cpdag", "matrix": z["adjacency"].astype(int), "seconds": float(z["seconds"])}


def to_jsonable(res: dict) -> dict:
    out = {}
    for k, v in res.items():
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def from_json(path: Path) -> dict:
    d = json.loads(Path(path).read_text())
    d["matrix"] = np.asarray(d["matrix"], dtype=int)
    return d
