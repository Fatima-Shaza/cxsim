"""NOTEARS-MLP and DAG-GNN (gCastle 1.0.4) -- the "GNN trained from scratch, no hidden confounders" baselines.

Run under the separate gCastle venv so the project venv is untouched:

    <gcastle-venv>/bin/python -I pipeline/s2_structure/ext_gcastle.py --method notears_mlp|dag_gnn \
        --input X.npz --output A.npz [--device gpu|cpu] [--seed 0]

Input ``x`` (n x d, standardised, no NaN). Output ``adjacency`` (d x d, ``[i, j] = 1`` for i -> j), ``weights``
when the method exposes them, and ``seconds``. gCastle defaults are used (prereg §3.4), except DAG-GNN's epochs per augmented-Lagrangian step (100 instead
of 300, to bound wall time); no tiers, no latents.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["notears_mlp", "dag_gnn"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100, help="DAG-GNN epochs per augmented-Lagrangian step")
    a = ap.parse_args()
    os.environ.setdefault("CASTLE_BACKEND", "pytorch")

    import random

    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    from castle.algorithms import DAG_GNN, NotearsNonlinear

    x = np.load(a.input)["x"].astype(np.float64 if a.method == "notears_mlp" else np.float32)
    t0 = time.time()
    if a.method == "notears_mlp":
        m = NotearsNonlinear(model_type="mlp", device_type=a.device)
    else:
        m = DAG_GNN(device_type=a.device, seed=a.seed, epochs=a.epochs)
    m.learn(x)
    A = np.asarray(m.causal_matrix, dtype=int)
    np.fill_diagonal(A, 0)
    w = getattr(m, "weight_causal_matrix", None)
    np.savez(a.output, adjacency=A, weights=np.asarray(w, float) if w is not None else np.zeros_like(A, float),
             seconds=time.time() - t0)


if __name__ == "__main__":
    main()
