"""Write BENCHMARK_V1.json: the frozen definition of cxsim benchmark v1.

Records the default-config hash, the full default config, a SHA-256 of every source file in
``cxsim/``, the suite grid, and the PAG cross-check / dispute-verification summaries. Run once at freeze
time, then commit and tag. Results produced later are comparable only if their metadata.json has the same
``benchmark_version`` and ``config_hash``, and the package source hashes match this file.

    python tools/freeze_benchmark.py
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

import cxsim
from cxsim import SimConfig
from cxsim.config import BENCHMARK_VERSION
from cxsim.suite import SuiteSpec

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    src = {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "cxsim").glob("*.py"))}
    cc = ROOT / "tools" / "crosscheck"
    summary = {}
    for name in ("crosscheck_results.json", "verify_disputes.json", "crosscheck_results_tiered.json",
                 "crosscheck_results_cl_tiered.json", "verify_disputes_tiered.json"):
        f = cc / name
        if f.exists():
            d = json.loads(f.read_text())
            summary[name] = {k: v for k, v in d.items() if k not in ("configs", "records", "msep_spotchecks")}
    cfg = SimConfig()
    record = {
        "benchmark_version": BENCHMARK_VERSION,
        "package_version": cxsim.__version__,
        "default_config_hash": cfg.structural_key(),
        "default_config": asdict(cfg),
        "suite_grid": asdict(SuiteSpec()),
        "source_sha256": src,
        "source_sha256_combined": hashlib.sha256("".join(src.values()).encode()).hexdigest(),
        "pag_verification": summary,
        "pag_verification_notes": [
            "crosscheck_results_tiered.json is NOT evidence either way: Tetrad 7.6.8 DagToPag returns byte-identical "
            "PAGs with and without Knowledge, i.e. it ignores tiers. The tiered PAG is checked against causal-learn.",
            "Every disputed endpoint (155 untiered vs Tetrad, 672 tiered vs causal-learn) is cxsim circle vs tool "
            "tail; each was proven a circle by an exactly Markov-equivalent, ancestral (and tier-respecting) witness "
            "MAG with an arrowhead at that endpoint (Spirtes-Richardson / Ali-Richardson-Spirtes criterion).",
        ],
        "msep_spotchecks": json.loads((cc / "msep_spotcheck_tiered.json").read_text())
        if (cc / "msep_spotcheck_tiered.json").exists() else [],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__},
    }
    (ROOT / f"BENCHMARK_{BENCHMARK_VERSION.upper()}.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"{BENCHMARK_VERSION}: config hash {record['default_config_hash']}, "
          f"source hash {record['source_sha256_combined'][:16]}")


if __name__ == "__main__":
    main()
