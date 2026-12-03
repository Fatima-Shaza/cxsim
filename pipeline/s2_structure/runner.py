"""S2 runner: fit every learner on every run of a grid, cache each fit, then score (prereg §5).

    python -m pipeline.s2_structure.runner fit   --grid primary --workers 8 --gpu-workers 3
    python -m pipeline.s2_structure.runner score --grid primary

Every fit is written to ``results/s2_structure/graphs/<run>/<method>.json`` (bootstrap resamples to
``.../boss_fci_boot/bNNN.json`` until ``score`` packs them into ``boss_fci_boot.npz``). Finished fits are skipped,
so ``fit`` can be stopped and restarted with a different worker count. A failure or time-out is cached as
``{"failed": ...}`` and scored as missing (prereg §5.3).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from cxsim import score

from . import data, methods, scoring

OUT = methods.REPO / "results/s2_structure"
GRAPHS = OUT / "graphs"
MODES = ("MCAR", "MAR", "MNAR")
RATES = (0.3, 0.5)

CPU_METHODS = ("pc", "fci", "ges", "mvpc", "grasp_fci")
GPU_METHODS = ("tabcausal_v3", "tabcausal_base", "notears_mlp", "dag_gnn")


def grid(name: str) -> list[tuple[int, str, float, float, int]]:
    if name == "primary":
        return [(4000, m, r, 1.0, s) for m in MODES for r in RATES for s in range(1, 11)]
    if name == "smoke":
        return [(2000, "MNAR", 0.3, 1.0, 1)]
    if name == "n2000":
        return [(2000, m, r, 1.0, s) for m in MODES for r in RATES for s in range(1, 11)]
    if name == "ext":
        return [(4000, m, r, 1.0, s) for m in MODES for r in RATES for s in range(11, 31)]
    raise ValueError(name)


def _target(run: str, method: str, b: int | None) -> Path:
    if b is None:
        return GRAPHS / run / f"{method}.json"
    return GRAPHS / run / "boss_fci_boot" / f"b{b:03d}.json"


def fit_task(spec: tuple, method: str, b: int | None = None) -> tuple[str, str, float]:
    path = data.find_run(*spec)
    run = path.name
    tgt = _target(run, method, b)
    if tgt.exists():
        return run, method, 0.0
    data.check_meta(path)
    seed = spec[-1]
    t0 = time.time()
    try:
        if method == "pc":
            res = methods.run_pc(path)
        elif method == "fci":
            res = methods.run_fci(path)
        elif method == "ges":
            res = methods.run_ges(path)
        elif method == "mvpc":
            res = methods.run_mvpc(path)
        elif method == "grasp_fci":
            res = methods.run_tetrad("grasp-fci", path, 0, seed)
        elif method == "boss_fci":
            res = methods.run_tetrad("boss-fci", path, b, seed)
        elif method in ("tabcausal_v3", "tabcausal_base"):
            P, sec = methods.tabcausal_probabilities(path, method.split("_")[1])
            res = {"kind": "probabilities", "matrix": np.zeros((28, 28), int), "probabilities": P, "seconds": sec}
        elif method in ("notears_mlp", "dag_gnn"):
            res = methods.run_gcastle(path, method)
        else:
            raise ValueError(method)
        res["wall_seconds"] = time.time() - t0
    except subprocess.TimeoutExpired:
        res = {"failed": "timeout", "wall_seconds": time.time() - t0}
    except subprocess.CalledProcessError as e:
        res = {"failed": "error: " + (e.stderr or b"").decode(errors="replace")[-2000:], "wall_seconds": time.time() - t0}
    except Exception:  # noqa: BLE001 -- cached and reported as a failure
        res = {"failed": traceback.format_exc()[-2000:], "wall_seconds": time.time() - t0}
    tgt.parent.mkdir(parents=True, exist_ok=True)
    tmp = tgt.with_suffix(".tmp")
    tmp.write_text(json.dumps(methods.to_jsonable(res)))
    tmp.rename(tgt)
    return run, method, time.time() - t0


def fit(grid_name: str, workers: int, gpu_workers: int, only: list[str] | None = None) -> None:
    specs = grid(grid_name)
    cpu, gpu = [], []
    for spec in specs:
        for m in CPU_METHODS:
            cpu.append((spec, m, None))
        for b in range(methods.N_BOOT + 1):
            cpu.append((spec, "boss_fci", b))
        for m in GPU_METHODS:
            gpu.append((spec, m, None))
    if only:
        cpu = [t for t in cpu if t[1] in only]
        gpu = [t for t in gpu if t[1] in only]
    todo = [t for t in cpu + gpu if not _target(data.find_run(*t[0]).name, t[1], t[2]).exists()]
    print(f"{len(todo)} fits to do ({len(cpu) + len(gpu)} in grid)", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(workers) as pc_, ProcessPoolExecutor(gpu_workers) as pg:
        futs = [pc_.submit(fit_task, *t) for t in cpu] + [pg.submit(fit_task, *t) for t in gpu]
        for f in as_completed(futs):
            run, m, sec = f.result()
            done += 1
            if sec > 0 and (done % 50 == 0 or m in GPU_METHODS):
                print(f"[{time.time() - t0:7.0f}s] {done}/{len(futs)} {run} {m} {sec:.1f}s", flush=True)
    print(f"fit done in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ scoring
def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def pack_bootstrap(run_dir: Path) -> Path | None:
    npz = run_dir / "boss_fci_boot.npz"
    bdir = run_dir / "boss_fci_boot"
    if npz.exists():
        return npz
    files = sorted(bdir.glob("b*.json")) if bdir.exists() else []
    if len(files) != methods.N_BOOT + 1:
        return None
    G, failed = [], []
    for f in files:
        d = _load(f)
        if "failed" in d:
            failed.append(f.stem)
            G.append(np.full((28, 28), -1, int))
        else:
            G.append(np.asarray(d["matrix"], int))
    G = np.asarray(G, dtype=np.int8)
    ok = [g for k, g in enumerate(G[1:], 1) if f"b{k:03d}" not in failed]
    ens = methods.bootstrap_ensemble([g.astype(int) for g in ok], top_k=10)
    secs = [(_load(f).get("seconds") or 0.0) for f in files]
    np.savez_compressed(npz, graphs=G, edge_probability=ens["edge_probability"], majority=ens["majority"],
                        consensus=np.asarray(ens["consensus"]), top_k=np.asarray(ens["top_k"]),
                        n_failed=len(failed), seconds=np.asarray(secs), nodes=np.asarray(data.OBSERVED))
    return npz


def score_grid(grid_name: str) -> pd.DataFrame:
    rows = []
    for spec in grid(grid_name):
        path = data.find_run(*spec)
        gt = score.GroundTruthGraphs.from_dir(path)
        rd = GRAPHS / path.name
        base = dict(run=path.name, n=spec[0], mode=spec[1], rate=spec[2], effect_scale=spec[3], seed=spec[4])
        results: dict[str, dict] = {}
        for m in ("pc", "fci", "ges", "mvpc", "grasp_fci", "notears_mlp", "dag_gnn"):
            f = rd / f"{m}.json"
            results[m] = _load(f) if f.exists() else {"failed": "missing"}
        for ck in ("v3", "base"):
            f = rd / f"tabcausal_{ck}.json"
            d = _load(f) if f.exists() else {"failed": "missing"}
            for v in ("zs", "tier_ci"):
                name = f"tabcausal_{ck}_{v}"
                if "failed" in d:
                    results[name] = d
                    continue
                r = methods.run_tabcausal(path, v, ck, P=np.asarray(d["probabilities"]))
                results[name] = {"kind": "cpdag", "matrix": r["matrix"], "seconds": d.get("seconds"),
                                 "ci_removed": r.get("ci_removed")}
        npz = pack_bootstrap(rd)
        if npz is None:
            results["boss_fci"] = results["boss_fci_boot"] = {"failed": "missing"}
        else:
            z = np.load(npz)
            secs = z["seconds"]
            results["boss_fci"] = ({"kind": "pag", "matrix": z["graphs"][0].astype(int), "seconds": float(secs[0])}
                                   if z["graphs"][0].min() >= 0 else {"failed": "b000"})
            results["boss_fci_boot"] = {"kind": "pag", "matrix": z["majority"].astype(int),
                                        "seconds": float(secs.sum()), "n_failed": int(z["n_failed"])}
            topk = [scoring.score_result("pag", z["graphs"][k].astype(int), gt) for k in z["top_k"]]
            results["boss_fci_top10"] = {"kind": "precomputed",
                                         "scores": {k: float(np.nanmean([t[k] for t in topk])) for k in topk[0]}}
        for m, d in results.items():
            row = dict(base, method=m)
            if "failed" in d:
                row["failed"] = str(d["failed"])[:200]
            elif d.get("kind") == "precomputed":
                row.update(d["scores"])
            else:
                row.update(scoring.score_result(d["kind"], np.asarray(d["matrix"], int), gt))
                row["seconds"] = d.get("seconds", d.get("wall_seconds"))
                if d.get("ci_removed") is not None:
                    row["ci_removed"] = d["ci_removed"]
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"runs_{grid_name}.csv", index=False)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "score"])
    ap.add_argument("--grid", default="primary")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpu-workers", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        fit(a.grid, a.workers, a.gpu_workers, a.only)
    else:
        df = score_grid(a.grid)
        print(df.groupby("method")[["false_edges", "mag_f1", "rare_f1"]].mean().round(3))


if __name__ == "__main__":
    sys.exit(main())
