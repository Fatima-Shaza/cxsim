"""Write one cohort to its own folder (spec section 6)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def run_name(cohort) -> str:
    c = cohort.cfg
    rate = c.target_missing_rate if c.missingness_mode != "none" else 0.0
    v = "" if c.version == "v1" else f"{c.version}_"
    return f"{v}{c.cohort}_n{c.n}_{c.missingness_mode}_r{rate:.2f}_es{c.effect_scale:g}_seed{c.seed}"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else (str(f) if math.isinf(f) else f)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2))


def write_cohort(cohort, out_root: str | Path, validation: dict | None = None, name: str | None = None) -> Path:
    out = Path(out_root) / (name or run_name(cohort))
    out.mkdir(parents=True, exist_ok=True)
    gt = cohort.gt
    cohort.observed.to_csv(out / "observed.csv", index=False)
    cohort.oracle.to_csv(out / "full_oracle.csv", index=False)
    cohort.potential.to_csv(out / "potential_outcomes.csv", index=False)
    cohort.oracle[["patient_id", "Diagnosis_Year", "temporal_split"]].to_csv(out / "temporal_split.csv", index=False)
    obs = gt.observed
    pd.DataFrame(gt.directed, index=obs, columns=obs).to_csv(out / "gt_directed.csv")
    pd.DataFrame(gt.bidirected, index=obs, columns=obs).to_csv(out / "gt_bidirected.csv")
    pd.DataFrame(gt.cpdag, index=obs, columns=obs).to_csv(out / "gt_cpdag.csv")
    allv = gt.full_dag.nodes
    pd.DataFrame(gt.full_dag.adjacency(), index=allv, columns=allv).to_csv(out / "gt_full_dag.csv")
    write_json(out / "gt_mag.json", gt.mag.to_json())
    write_json(out / "gt_pag.json", gt.pag.to_json())
    write_json(out / "gt_pag_tiered.json", gt.pag_tiered.to_json())
    (out / "gt_pag.txt").write_text(
        "# PAG (Markov equivalence class of the observed ADMG/MAG), no background knowledge\n"
        "# marks: '-' tail, '>' or '<' arrowhead, 'o' circle\n" + gt.pag.to_text()
        + "\n# PAG after adding tier background knowledge (tiers.json)\n" + gt.pag_tiered.to_text()
        + "\n# MAG (one member of the class)\n" + gt.mag.to_text())
    (out / "gt_pag_tiered.txt").write_text(
        "# PAG with tier background knowledge (tiers.json): PRIMARY scoring target for learners given tiers\n"
        "# marks: '-' tail, '>' or '<' arrowhead, 'o' circle\n" + gt.pag_tiered.to_text())
    gt.edges.to_csv(out / "edges.csv", index=False)
    write_json(out / "tiers.json", {
        "tiers": {v: gt.tiers[v] for v in allv},
        "observed": obs, "latent": gt.latents,
        "order": (["L (latent)", "0 baseline/germline", "1 viral exposure", "2 somatic & pathway",
                   "3 clinical phenotype, ordering indicator, treatment, outcome"] if cohort.cfg.version == "v1" else
                  ["L (latent)", "0 baseline (age, year)", "1 viral exposure", "2 tumour biology (somatic, IHC)",
                   "3 baseline clinical work-up and test-ordered indicators", "4 treatment decision",
                   "5 treatment delivery", "6 outcome"]),
        "benchmark_version": cohort.cfg.version,
        "rule": "no edge may point from a higher tier to a lower tier; within-tier edges are allowed",
    })
    meta = dict(cohort.metadata)
    meta["files"] = sorted(p.name for p in out.iterdir()) + ["metadata.json"]
    if validation is not None:
        write_json(out / "validation.json", validation)
        meta["validation_summary"] = summarise_validation(validation)
    write_json(out / "metadata.json", meta)
    return out


def summarise_validation(v: dict) -> dict:
    s = {"marginals_ok": v.get("marginals_ok"), "decoy_ok": v.get("decoy", {}).get("ok"),
         "mnar_ok": v.get("mnar", {}).get("ok"), "reversal_ok": v.get("reversal", {}).get("ok")}
    if "undetected_edges" in v:
        s["undetected_edges"] = v["undetected_edges"]
        s["n_local_markov_failures"] = len(v["local_markov_failures"])
    if "baselines" in v:
        s["baselines"] = {k: {m: x for m, x in r.items() if not isinstance(x, (list, dict))}
                          for k, r in v["baselines"].items() if isinstance(r, dict)}
    return s
