"""Independent check of cxsim's ground-truth PAGs against Tetrad's DagToPag (CMU, complete FCI rule set).

    python tools/crosscheck/crosscheck_pag.py [--jar path/to/causal-cmd-7.6.8-jar-with-dependencies.jar]

Downloads the Tetrad fat jar from Maven Central if needed (SHA-1 checked), runs Java's single-file source
launcher (needs a JDK 11+ with the jdk.compiler module), and compares every endpoint mark for every model
configuration. Writes tools/crosscheck/crosscheck_results.json.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from cxsim import SimConfig
from cxsim.graph import ARROW, CIRCLE, TAIL, MarkGraph
from cxsim.groundtruth import build_ground_truth
from cxsim.scm import build_nodes

HERE = Path(__file__).resolve().parent
JAR_URL = ("https://repo1.maven.org/maven2/io/github/cmu-phil/causal-cmd/7.6.8/"
           "causal-cmd-7.6.8-jar-with-dependencies.jar")
JAR_SHA1 = "a57e467ce03dd5f1e7ac63b4a1d690246801c02e"
MARK = {"TAIL": TAIL, "ARROW": ARROW, "CIRCLE": CIRCLE}


def get_jar(path: Path | None) -> Path:
    path = path or HERE / "causal-cmd-7.6.8-jar-with-dependencies.jar"
    if not path.exists():
        urllib.request.urlretrieve(JAR_URL, path)
    if hashlib.sha1(path.read_bytes()).hexdigest() != JAR_SHA1:
        raise RuntimeError(f"SHA-1 mismatch for {path}")
    return path


def tetrad_pag(gt, jar: Path, tiered: bool = False) -> np.ndarray:
    lines = [f"NODE {v} {int(v in gt.latents)}" for v in gt.full_dag.nodes]
    if tiered:  # same tier background knowledge that cxsim uses for gt_pag_tiered (observed nodes only)
        lines += [f"TIER {v} {int(gt.tiers[v])}" for v in gt.observed]
    lines += [f"EDGE {p} {c}" for c, ps in gt.full_dag.parents.items() for p in ps]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    out = subprocess.run(["java", "-cp", str(jar), str(HERE / "TetradDagToPag.java"), f.name],
                         capture_output=True, text=True, check=True).stdout
    ix = {v: i for i, v in enumerate(gt.observed)}
    M = np.zeros((len(ix),) * 2, dtype=int)
    for line in out.splitlines():
        t = line.split()
        if len(t) != 4 or t[0] not in ix:
            continue
        a, b = ix[t[0]], ix[t[1]]
        M[b, a], M[a, b] = MARK[t[2]], MARK[t[3]]  # M[i, j] = mark at j
    return M


def configs():
    for mode, surv, hb, rule in itertools.product(("MCAR", "MAR", "MNAR", "none"), (False, True), (True, False),
                                                  ("hrd", "hrd_or_gene")):
        yield SimConfig(missingness_mode=mode, simulate_survival=surv, include_hemoglobin=hb,
                        parpi_benefit_rule=rule)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jar", type=Path)
    ap.add_argument("--tiered", action="store_true", help="give Tetrad the tiers; compare with gt_pag_tiered")
    a = ap.parse_args()
    jar = get_jar(a.jar)
    results, n_diff = [], 0
    for cfg in configs():
        gt = build_ground_truth(cfg, build_nodes(cfg))
        T = tetrad_pag(gt, jar, tiered=a.tiered)
        ref = gt.pag_tiered if a.tiered else gt.pag
        tag = f"{cfg.missingness_mode}-surv{int(cfg.simulate_survival)}-hb{int(cfg.include_hemoglobin)}-{cfg.parpi_benefit_rule}"
        diffs = []
        for i, j in zip(*np.nonzero(T != ref.M)):  # mark at j on edge i-j
            diffs.append({"edge": f"{gt.observed[i]} - {gt.observed[j]}", "mark_at": gt.observed[j],
                          "cxsim": int(ref.M[i, j]), "tetrad": int(T[i, j])})
        n_diff += len(diffs)
        results.append({"config": tag, "n_edges": int((ref.M != 0).sum() // 2), "differences": diffs,
                        "tetrad_pag": MarkGraph(gt.observed, T).to_text().splitlines()})
        print(f"{tag:32s} edges={results[-1]['n_edges']:3d} mark differences={len(diffs)}"
              + (f"  {diffs}" if diffs else ""))
    name = "crosscheck_results_tiered.json" if a.tiered else "crosscheck_results.json"
    (HERE / name).write_text(json.dumps(
        {"tool": "Tetrad causal-cmd 7.6.8 DagToPag (complete rule set" + (", tier knowledge)" if a.tiered else ")"),
         "jar_sha1": JAR_SHA1, "pag": "tiered" if a.tiered else "untiered",
         "total_mark_differences": n_diff, "configs": results}, indent=2))
    print(f"\ntotal mark differences: {n_diff}")
    return 0 if n_diff == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
