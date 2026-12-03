"""Zero-shot TabCausal inference, run as an external tool under TabCausal's own venv (never imported by cxsim).

TabCausal (github.com/LAMDA-Tabular/TabCausal) has no licence file, so none of its code is copied here: this
script only calls its public ``TabCausalPredictor`` API from a separate interpreter.

    <tabcausal-venv>/bin/python -I pipeline/s2_structure/ext_tabcausal.py \
        --checkpoint tabcausal-v3.pt --input X.npz --output P.npz [--device cuda:0] [--max-observations N]

Input ``X.npz`` holds ``x`` (n x d float, no NaN). Output ``P.npz`` holds ``probabilities`` (d x d,
``[i, j]`` = P(i -> j)) and ``seconds``.
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-observations", type=int, default=0)
    a = ap.parse_args()

    import torch
    from tabcausal import TabCausalPredictor

    torch.manual_seed(0)
    x = np.load(a.input)["x"].astype(np.float32)
    assert not np.isnan(x).any()
    t0 = time.time()
    pred = TabCausalPredictor(a.checkpoint, device=a.device, max_observations=a.max_observations or None)
    two = np.stack([x, np.zeros_like(x)], axis=-1)          # channel 1 = intervention flags (none)
    prob = pred.predict_proba(two, batch_size=1)[0]
    np.savez(a.output, probabilities=prob.astype(np.float64), seconds=time.time() - t0,
             load_report=str(pred.load_report))


if __name__ == "__main__":
    main()
