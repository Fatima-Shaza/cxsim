"""Command-line interface: ``python -m cxsim {generate,suite,score,compare-real}``.

Examples
--------
python -m cxsim generate --n 4000 --seed 1 --missing MNAR --rate 0.4 --out runs/
python -m cxsim generate --n 4000 --seed 1 --external --out runs/          # + tcga_like and mechanism cohorts
python -m cxsim generate --small 150 --seed 1 --out runs/                  # HRD/BRCA side project
python -m cxsim generate --version v2 --n 4000 --seed 1 --out runs/        # benchmark v2 (clinical work-up)
python -m cxsim suite --out runs/suite --workers 8                        # 10 seeds x full grid
python -m cxsim score --run runs/fudan_n4000_MNAR_r0.40_es1_seed1 --learned my_pag.csv --kind pag --format causallearn
python -m cxsim compare-real --synthetic runs/<run>/observed.csv --real tcga_cesc.tsv
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

from .config import MISSINGNESS_MODES, SimConfig, config_for_version


def _cfg_from_args(a: argparse.Namespace) -> SimConfig:
    if a.small is not None:
        from .cohort import small_cohort_config
        cfg = small_cohort_config(a.small, a.seed, version=a.version)
    else:
        cfg = config_for_version(a.version, n=a.n, seed=a.seed, missingness_mode=a.missing,
                                 target_missing_rate=a.rate)
    return cfg.replace(effect_scale=a.effect_scale, simulate_survival=a.survival,
                       parpi_benefit_rule=a.parpi_rule, assert_reversal=not a.no_assert_reversal)


def cmd_generate(a: argparse.Namespace) -> int:
    from .cohort import generate
    from .io import write_cohort
    from .validate import run_all

    cfg = _cfg_from_args(a)
    shifts = [a.shift] if a.shift else [None]
    if a.external:
        shifts += ["tcga_like", "mechanism"]
    for shift in dict.fromkeys(shifts):
        cohort = generate(cfg, shift=shift)
        rep = None
        if not a.no_validate:
            print(f"\n######## validation: {cohort.cfg.cohort} ########")
            rep = run_all(cohort, baselines=not a.no_baselines, verbose=not a.quiet)
        path = write_cohort(cohort, a.out, validation=rep)
        print(f"wrote {path}")
        if rep is not None and shift is None:
            # structural failures (generator bug) always fail; statistical ones only with --strict,
            # because small N legitimately lacks power (e.g. the MNAR test at N=300)
            structural = [k for k in ("reversal",) if not rep[k]["ok"]]
            statistical = ([] if rep["marginals_ok"] else ["marginals"]) + \
                [k for k in ("decoy", "mnar") if not rep[k]["ok"]]
            if statistical:
                print(f"WARNING: statistical checks not met at n={cohort.cfg.n}: {statistical}", file=sys.stderr)
            if structural or (a.strict and statistical):
                print(f"VALIDATION FAILED: {structural + (statistical if a.strict else [])}", file=sys.stderr)
                return 1
    return 0


def cmd_suite(a: argparse.Namespace) -> int:
    from .suite import SuiteSpec, make_benchmark_suite

    base = config_for_version(a.version)
    spec = SuiteSpec(seeds=tuple(range(a.seed_start, a.seed_start + a.seeds)), ns=tuple(a.ns), rates=tuple(a.rates),
                     modes=tuple(a.modes), effect_scales=tuple(a.effect_scales))
    make_benchmark_suite(a.out, spec, base=base, validate=not a.no_validate, baselines=not a.no_baselines,
                         faithfulness_tests=not a.no_faithfulness, external=a.external, workers=a.workers)
    return 0


def cmd_score(a: argparse.Namespace) -> int:
    from .score import score_files

    res = score_files(a.run, a.learned, a.kind, bidirected=a.bidirected, fmt=a.format)
    print(json.dumps(res, indent=2, default=str))
    return 0


def cmd_compare_real(a: argparse.Namespace) -> int:
    import pandas as pd

    from .realdata import compare_to_real, load_real

    syn = pd.read_csv(a.synthetic)
    real = load_real(a.real, column_map=json.loads(a.column_map) if a.column_map else None)
    res = compare_to_real(syn, real)
    if res.empty:
        print("no shared columns: pass --column-map '{\"real_col\": \"cxsim_col\", ...}'", file=sys.stderr)
        return 1
    print(res.to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cxsim", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate one cohort (plus optional shifted cohorts) and validate it")
    g.add_argument("--version", choices=("v1", "v2"), default="v1", help="benchmark model version (default v1)")
    g.add_argument("--n", type=int, default=4000)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--missing", choices=MISSINGNESS_MODES, default="MNAR")
    g.add_argument("--rate", type=float, default=0.4, help="target P(Panel_Ordered = 0)")
    g.add_argument("--effect-scale", type=float, default=1.0)
    g.add_argument("--survival", action="store_true", help="add Time_to_Relapse / Event")
    g.add_argument("--parpi-rule", choices=("hrd", "hrd_or_gene"), default="hrd")
    g.add_argument("--small", type=int, metavar="N", help="HRD/BRCA small-cohort mode (100-200, fully observed)")
    g.add_argument("--shift", choices=("tcga_like", "mechanism"), help="generate only this shifted cohort")
    g.add_argument("--external", action="store_true", help="also write tcga_like and mechanism cohorts")
    g.add_argument("--no-validate", action="store_true")
    g.add_argument("--no-baselines", action="store_true", help="skip PC/GES/FCI")
    g.add_argument("--no-assert-reversal", action="store_true")
    g.add_argument("--quiet", action="store_true", help="do not print the validation report")
    g.add_argument("--strict", action="store_true", help="exit 1 if any statistical check fails too")
    g.add_argument("--out", default="runs/")
    g.set_defaults(func=cmd_generate)

    s = sub.add_parser("suite", help="seeds x grid benchmark suite (mean +- SD)")
    s.add_argument("--version", choices=("v1", "v2"), default="v1")
    s.add_argument("--out", default="runs/suite")
    s.add_argument("--seeds", type=int, default=10)
    s.add_argument("--seed-start", type=int, default=1)
    s.add_argument("--ns", type=int, nargs="+", default=[500, 2000, 4000])
    s.add_argument("--rates", type=float, nargs="+", default=[0.3, 0.5])
    s.add_argument("--modes", nargs="+", choices=MISSINGNESS_MODES, default=["MCAR", "MAR", "MNAR"])
    s.add_argument("--effect-scales", type=float, nargs="+", default=[0.5, 1.0])
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--external", action="store_true")
    s.add_argument("--no-validate", action="store_true")
    s.add_argument("--no-baselines", action="store_true")
    s.add_argument("--no-faithfulness", action="store_true")
    s.set_defaults(func=cmd_suite)

    c = sub.add_parser("score", help="score a learned graph against a run's ground truth")
    c.add_argument("--run", required=True, help="run folder written by `generate`")
    c.add_argument("--learned", required=True, help="learned matrix CSV (index+header = node names) or PAG JSON")
    c.add_argument("--kind", choices=("cpdag", "pag", "admg"), required=True)
    c.add_argument("--bidirected", help="for --kind admg: learned bidirected matrix CSV")
    c.add_argument("--format", choices=("cxsim", "causallearn"), default="cxsim")
    c.set_defaults(func=cmd_score)

    r = sub.add_parser("compare-real", help="KS / TVD of a synthetic table against real patient rows")
    r.add_argument("--synthetic", required=True)
    r.add_argument("--real", required=True)
    r.add_argument("--column-map", help="JSON dict real column -> cxsim column")
    r.set_defaults(func=cmd_compare_real)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
