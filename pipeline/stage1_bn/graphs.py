"""Graph variants given to the BN (prereg §1.3): G1 true_directed, G2 oracle_imap, G3 latent_U, B3 no indicator."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxsim.graph import DAG

from .data import OBSERVED


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def parents_from_matrix(M: pd.DataFrame, nodes) -> dict[str, list[str]]:
    return {c: [p for p in nodes if p in M.index and M.loc[p, c] == 1] for c in nodes}


def full_dag(run_path) -> DAG:
    F = _read(Path(run_path) / "gt_full_dag.csv")
    nodes = list(F.columns)
    return DAG(nodes, {c: tuple(p for p in nodes if F.loc[p, c] == 1) for c in nodes})


def g1_true_directed(run_path) -> dict[str, list[str]]:
    D = _read(Path(run_path) / "gt_directed.csv")
    return parents_from_matrix(D, OBSERVED)


def g2_oracle_imap(run_path) -> dict[str, list[str]]:
    """Minimal I-map of the observed marginal in generation order (column order of gt_full_dag)."""
    g = full_dag(run_path)
    order = [v for v in g.nodes if v in OBSERVED]
    pa = {}
    for i, x in enumerate(order):
        prev = order[:i]
        pa[x] = [y for y in prev if not g.d_separated(x, y, set(prev) - {y})]
    return pa


def g3_latent_u(run_path) -> tuple[list[str], dict[str, list[str]]]:
    g = full_dag(run_path)
    return list(g.nodes), {v: list(g.parents.get(v, ())) for v in g.nodes}


def drop_node(parents: dict[str, list[str]], node: str) -> dict[str, list[str]]:
    return {c: [p for p in ps if p != node] for c, ps in parents.items() if c != node}


def extra_edges(base: dict, other: dict) -> list[str]:
    return sorted(f"{p}->{c}" for c, ps in other.items() for p in ps if p not in base.get(c, []))
