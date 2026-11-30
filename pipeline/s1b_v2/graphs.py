"""S1b graph variants over the v2 observed nodes (G1 true directed, G2 oracle I-map, G3 latent U, B3 no indicators)."""
from __future__ import annotations

from pathlib import Path

from pipeline.stage1_bn.graphs import _read, drop_node, extra_edges, full_dag, parents_from_matrix  # noqa: F401

from .data import INDICATORS, OBSERVED


def g1_true_directed(run_path) -> dict[str, list[str]]:
    return parents_from_matrix(_read(Path(run_path) / "gt_directed.csv"), OBSERVED)


def g2_oracle_imap(run_path) -> dict[str, list[str]]:
    g = full_dag(run_path)
    order = [v for v in g.nodes if v in OBSERVED]
    return {x: [y for y in order[:i] if not g.d_separated(x, y, set(order[:i]) - {y})] for i, x in enumerate(order)}


def g3_latent_u(run_path) -> tuple[list[str], dict[str, list[str]]]:
    g = full_dag(run_path)
    nodes = [v for v in g.nodes if v in OBSERVED or v == "U_access"]
    return nodes, {v: [p for p in g.parents.get(v, ()) if p in nodes] for v in nodes}


def b3_no_indicators(run_path) -> dict[str, list[str]]:
    pa = g1_true_directed(run_path)
    for ind in INDICATORS:
        pa = drop_node(pa, ind)
    return pa
