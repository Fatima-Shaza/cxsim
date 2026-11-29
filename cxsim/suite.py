"""Benchmark suite: many seeds over a grid of (N, missing rate, mechanism, effect scale).

Results are meant to be reported as mean +- SD over seeds, never from a single draw.
``make_benchmark_suite`` writes one folder per (config, seed) via :func:`cxsim.io.write_cohort`,
plus two tables at the suite root:

* ``suite_index.csv``: one row per run with the headline validation numbers;
* ``suite_summary.csv``: mean and SD of every numeric column over seeds, per grid cell.
"""
from __future__ import annotations

import itertools
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import SimConfig

GRID_KEYS = ("n", "target_missing_rate", "missingness_mode", "effect_scale")


@dataclass(frozen=True)
class SuiteSpec:
    seeds: tuple[int, ...] = tuple(range(1, 11))
    ns: tuple[int, ...] = (500, 2000, 4000)
    rates: tuple[float, ...] = (0.3, 0.5)
    modes: tuple[str, ...] = ("MCAR", "MAR", "MNAR")
    effect_scales: tuple[float, ...] = (0.5, 1.0)

    def configs(self, base: SimConfig | None = None) -> list[SimConfig]:
        base = base or SimConfig()
        return [base.replace(n=n, target_missing_rate=r, missingness_mode=m, effect_scale=e, seed=s)
                for n, r, m, e, s in itertools.product(self.ns, self.rates, self.modes, self.effect_scales, self.seeds)]


def _flatten(rep: dict, cohort) -> dict:
    """Headline numbers of one run (everything numeric, so it can be averaged over seeds)."""
    m = cohort.metadata
    row: dict = {k: getattr(cohort.cfg, k) for k in GRID_KEYS}
    row["seed"] = cohort.cfg.seed
    row["realised_missing_rate"] = m["missingness"]["realised_rate"]
    for arm in ("PARPi", "ICI"):
        s = m["treatment_effects"]["sample"][arm]
        row[f"{arm}_true_ATE"] = s["true_ATE"]
        row[f"{arm}_naive"] = s["naive"]
        row[f"{arm}_n_treated"] = s["n_treated"]
        row[f"{arm}_sample_reversal"] = float(m["reversal"][arm]["sample_opposite_signs"])
        row[f"{arm}_scm_reversal"] = float(m["reversal"][arm]["scm_opposite_signs"])
    if rep:
        row["marginals_ok"] = float(rep["marginals_ok"])
        row["decoy_ok"] = float(rep["decoy"]["ok"])
        row["mnar_ok"] = float(rep["mnar"]["ok"])
        lat = [v["ok"] for v in rep["latent"].values() if isinstance(v, dict)]
        row["latent_ok"] = float(all(lat)) if lat else np.nan
        if "undetected_edges" in rep:
            und = rep["undetected_edges"]
            row["n_undetected_edges"] = len(und)
            row["n_undetected_strong_edges"] = sum(not e["weak"] and not e["rare_gene"] for e in und)
            row["n_undetected_rare_gene_edges"] = sum(e["rare_gene"] for e in und)
            row["n_local_markov_failures"] = len(rep["local_markov_failures"])
        for k, v in rep["oracle_ceilings"].items():
            if isinstance(v, dict):
                tag = k.split("_")[0]
                row[f"ceiling_{tag}_auroc"] = v["auroc"]
                row[f"ceiling_{tag}_ece"] = v["ece"]
        for alg, res in rep.get("baselines", {}).items():
            if isinstance(res, dict):
                for k, v in res.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seconds" \
                            and not k.endswith("_untiered"):
                        row[f"{alg}_{k}"] = v
    return row


def run_one(cfg: SimConfig, out_root: str | Path, validate: bool = True, baselines: bool = True,
            faithfulness_tests: bool = True, external: bool = False, write: bool = True) -> dict:
    """Generate, validate and write one run; return its flattened summary row."""
    from .cohort import generate
    from .io import write_cohort
    from .validate import run_all

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # finite-sample reversal warnings are recorded in metadata
        cohort = generate(cfg)
        rep = run_all(cohort, baselines=baselines, faithfulness_tests=faithfulness_tests,
                      verbose=False) if validate else {}
        path = write_cohort(cohort, out_root, validation=rep or None) if write else None
        if external and write:
            for shift in ("tcga_like", "mechanism"):
                ext = generate(cfg, shift=shift)
                write_cohort(ext, out_root)
    row = _flatten(rep, cohort)
    row["run_dir"] = str(path) if path else ""
    row["seconds"] = round(time.time() - t0, 2)
    return row


def summarise(index: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds of every numeric column, per grid cell."""
    num = index.drop(columns=["seed", "seconds"], errors="ignore").select_dtypes("number")
    num = num.drop(columns=[k for k in GRID_KEYS if k in num], errors="ignore")
    g = pd.concat([index[list(GRID_KEYS)], num], axis=1).groupby(list(GRID_KEYS), dropna=False)
    mean, sd = g.mean(), g.std(ddof=1)
    out = pd.concat({"mean": mean, "sd": sd}, axis=1)
    out.columns = [f"{c}_{stat}" for stat, c in out.columns]
    out.insert(0, "n_seeds", g.size())
    cols = ["n_seeds"] + [c for pair in zip([f"{c}_mean" for c in mean.columns], [f"{c}_sd" for c in mean.columns])
                          for c in pair]
    return out[cols].reset_index()


def format_mean_sd(summary: pd.DataFrame, metrics: Sequence[str], digits: int = 3) -> pd.DataFrame:
    """Compact "mean ± SD" table for reporting."""
    out = summary[list(GRID_KEYS) + ["n_seeds"]].copy()
    for m in metrics:
        if f"{m}_mean" in summary:
            out[m] = [f"{a:.{digits}f} ± {b:.{digits}f}" if np.isfinite(a) else "nan"
                      for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_sd"].fillna(0.0))]
    return out


def make_benchmark_suite(out_root: str | Path = "runs/suite", spec: SuiteSpec | None = None,
                         base: SimConfig | None = None, validate: bool = True, baselines: bool = True,
                         faithfulness_tests: bool = True, external: bool = False,
                         workers: int | None = None, configs: Iterable[SimConfig] | None = None,
                         verbose: bool = True) -> pd.DataFrame:
    """Generate (default) 10 seeds x {500, 2000, 4000} x {0.3, 0.5} x {MCAR, MAR, MNAR} x {0.5x, 1x}.

    That is 360 runs. ``workers`` processes run them in parallel (default: CPU count). Each worker
    calibrates every distinct structural configuration once and caches it. Returns the summary
    table (also written to ``suite_summary.csv``).
    """
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cfgs = list(configs) if configs is not None else (spec or SuiteSpec()).configs(base)
    workers = workers or os.cpu_count() or 1
    rows: list[dict] = []
    t0 = time.time()
    kw = dict(validate=validate, baselines=baselines, faithfulness_tests=faithfulness_tests, external=external)
    if workers == 1:
        for i, c in enumerate(cfgs, 1):
            rows.append(run_one(c, out_root, **kw))
            if verbose:
                print(f"[{i}/{len(cfgs)}] {rows[-1]['run_dir']} ({rows[-1]['seconds']}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_one, c, out_root, **kw): c for c in cfgs}
            for i, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                if verbose:
                    print(f"[{i}/{len(cfgs)}] {rows[-1]['run_dir']} ({rows[-1]['seconds']}s)", flush=True)
    index = pd.DataFrame(rows).sort_values(list(GRID_KEYS) + ["seed"]).reset_index(drop=True)
    index.to_csv(out_root / "suite_index.csv", index=False)
    summary = summarise(index)
    summary.to_csv(out_root / "suite_summary.csv", index=False)
    headline = [m for m in ("PC_skeleton_f1", "PC_orientation_f1", "PC_rare_gene_f1", "FCI_skeleton_f1",
                            "FCI_bidirected_recall", "ceiling_a_auroc", "ceiling_c_auroc",
                            "PARPi_sample_reversal", "ICI_sample_reversal") if f"{m}_mean" in summary]
    format_mean_sd(summary, headline).to_csv(out_root / "suite_headline.csv", index=False)
    if verbose:
        print(f"\nsuite: {len(index)} runs in {time.time() - t0:.0f}s -> {out_root}")
        if headline:
            print(format_mean_sd(summary, headline).to_string(index=False))
    return summary
