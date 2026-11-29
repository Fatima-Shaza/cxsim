"""Build every ground-truth graph object from the node specifications."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RARE_GENES, SimConfig
from .graph import DAG, MarkGraph, cpdag_from_adjacency, dag_from_nodes, latent_projection, mag_from_dag, pag_from_mag
from .scm import NodeSpec


@dataclass
class GroundTruth:
    full_dag: DAG
    latents: list[str]
    observed: list[str]
    directed: np.ndarray      # ADMG directed part, observed nodes
    bidirected: np.ndarray    # ADMG bidirected part (symmetric)
    mag: MarkGraph
    pag: MarkGraph            # pure equivalence class (no background knowledge)
    pag_tiered: MarkGraph     # PAG after adding tier background knowledge
    cpdag: np.ndarray         # CPDAG of the directed part (for plain DAG learners)
    tiers: dict[str, str]
    edges: pd.DataFrame


def _edge_table(cfg: SimConfig, nodes: list[NodeSpec]) -> pd.DataFrame:
    tier = {nd.name: nd.tier for nd in nodes}
    rows = []
    weak = set(map(tuple, cfg.weak_edges))
    for nd in nodes:
        for p in nd.parents:
            terms = [t for t in nd.terms if p in t.parents]
            finite = [t for t in terms if np.isfinite(t.coef)]
            gate = any(not np.isfinite(t.coef) for t in terms)
            if finite:
                main = max(finite, key=lambda t: abs(t.coef))
                eff, unit = round(float(main.coef), 4), main.unit
            elif gate:
                eff, unit = float("-inf"), "gate (probability exactly 0)"
            else:
                eff, unit = float("nan"), {"normal_root": "", "censor": "administrative censoring date",
                                           "min_time": "deterministic min(T, C)",
                                           "event": "deterministic 1[T <= C]"}.get(nd.kind, "deterministic")
            desc = "; ".join(f"{t.name}{'@cat' + str(t.category) if t.category is not None else ''}="
                             f"{'gate' if not np.isfinite(t.coef) else round(float(t.coef), 3)}" for t in terms)
            rows.append(dict(parent=p, child=nd.name, tier_pair=f"{tier[p]}->{tier[nd.name]}",
                             effect=eff, unit=unit, terms=desc, weak=(p, nd.name) in weak,
                             rare_gene=(p in RARE_GENES or nd.name in RARE_GENES),
                             latent_parent=p in ("U_access", "T_relapse", "C_censor"),
                             modifier_only=bool(finite) and all(len(t.parents) > 1 for t in finite)))
    return pd.DataFrame(rows)


def build_ground_truth(cfg: SimConfig, nodes: list[NodeSpec]) -> GroundTruth:
    dag = dag_from_nodes(nodes)
    if not dag.is_acyclic():
        raise AssertionError("structural graph is cyclic")
    latents = [nd.name for nd in nodes if nd.latent]
    obs, D, B = latent_projection(dag, set(latents))
    mag = mag_from_dag(dag, set(latents))
    tiers = {nd.name: nd.tier for nd in nodes}
    num_tiers = {v: int(tiers[v]) for v in obs}
    pag = pag_from_mag(mag)
    pag_t = pag_from_mag(mag, tiers=num_tiers)
    cpdag = cpdag_from_adjacency(obs, D)
    return GroundTruth(dag, latents, obs, D, B, mag, pag, pag_t, cpdag, tiers, _edge_table(cfg, nodes))
