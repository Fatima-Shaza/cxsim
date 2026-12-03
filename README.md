# cxsim — synthetic cervical-cancer cohorts with a known causal ground truth

`cxsim` generates synthetic locally-advanced cervical-cancer cohorts (FIGO 2018 IB3–IVA, time zero =
Day 1 of chemoradiation) from a structural causal model (SCM) whose graph, latent confounders,
missingness mechanism and potential outcomes are all known. It exists to validate the
GNN-guided causal Bayesian-network pipeline (TabCausal + Ancestral GFlowNet structure learning,
BN inference with "test ordered?" nodes, do-calculus treatment simulation, VoI, conformal intervals,
OOD abstention) **before** the real Fudan cohort is available. It also scores each of the pipeline's claims.

All coefficients live in one dataclass, `cxsim.config.SimConfig`. Every literature-derived starting value
there is marked `# TODO verify`.

## Install / run

```bash
pip install -e ".[test]"                    # numpy, pandas, scipy (+ networkx, causal-learn for validation)

python -m cxsim generate --n 4000 --seed 1 --missing MNAR --rate 0.4 --out runs/
python -m cxsim generate --n 4000 --seed 1 --external --out runs/   # + tcga_like and mechanism (OOD) cohorts
python -m cxsim generate --small 150 --seed 1 --out runs/           # HRD/BRCA side project (N 100-200, no masking)
python -m cxsim generate --survival ...                             # adds Time_to_Relapse / Event
python -m cxsim suite --out runs/suite --workers 24                 # 10 seeds x 36-cell grid = 360 runs
pytest
```

`generate` validates each cohort automatically (spec §7) and prints the report. It exits 1 on a structural
failure (the reversal not achieved). Statistical checks that small N cannot pass (e.g. MNAR power at N=300)
only print a warning unless you pass `--strict`.

Python API: `cxsim.generate(cfg, shift=None|"tcga_like"|"mechanism")`, `cxsim.temporal_split(cohort)`,
`cxsim.small_cohort_config(n)`, `cxsim.make_benchmark_suite(out, SuiteSpec(...))`,
`cxsim.validate.run_all(cohort)`, `cxsim.score.*`.

## The model in one paragraph

Tiers: **L** `U_access` (latent access/frailty) → **0** `Age`, `Diagnosis_Year` → **1** `HPV_Genotype`
(one categorical node: 16/18/Other_HR/Negative), `HPV_Integration` → **2** `Histology`, `PIK3CA`, `TP53`,
`BRCA1_2`, `ATM`, `RAD51C` and `PALB2` (rare, ~1%), `KMT2D_decoy` (no parents, no children), `HRD_Score`
(negative-binomial integer) → **3** `Hemoglobin`, `FIGO_Stage`, `Panel_Ordered`, `Treatment`, `Response` (+ optional survival).
No edge points to an earlier tier. `BRCA1_2` is a **root** node (somatic or germline call), so
"germline variables have no parents" holds under either reading. `U_access` affects FIGO, Panel_Ordered,
Treatment, Response and Hemoglobin. This gives a pure `FIGO_Stage ↔ Panel_Ordered` edge (no direct edge) and
confounding by indication. PARPi is impossible before 2018 and ICI before 2021 (probability exactly 0).
True effects: PARPi +0.9 log-odds if HRD ≥ 42 (or, with `parpi_benefit_rule="hrd_or_gene"`, any HR gene
altered), else 0. The repair-gene → HRD effects are deliberately weak ("any alteration", not biallelic loss). They
were tuned so PC's rare-gene F1 is about 0.5–0.6 at N=4,000, leaving room for the brief's claimed +10–20% gain. ICI +0.5 if integrated, else +0.2. Intercepts and cut-points are solved on a 200k reference
population, so every target marginal is hit for any `effect_scale`. The calibration asserts that the naive
add-on-vs-CCRT difference has the **opposite sign** to the true ATE.

Missingness (`--missing`): `MCAR` (constant), `MAR` (Age, Diagnosis_Year, FIGO only, all observed),
`MNAR` (default: Age, Year, latent `U_access` **and the true `BRCA1_2`**, i.e. self-masking). The intercept is
solved per cohort so the realised rate is within 1/N of the target.

## Output files (one folder per cohort: `<cohort>_n<N>_<mode>_r<rate>_es<scale>_seed<seed>/`)

| file | contents |
|---|---|
| `observed.csv` | What a hospital sees: no `U_access`, genomic columns NaN where `Panel_Ordered = 0`, indicator column included. Nullable `Int64` for binary/ordinal, categories as strings. |
| `full_oracle.csv` | Every variable before masking (incl. `U_access`, latent survival times), true `p_Response`, propensities `ps_*`, `p_Panel_Ordered`, the Response uniform `u_Response`, `is_ood`, `temporal_split`. |
| `potential_outcomes.csv` | `p_Y_do_CCRT/PARPi/ICI` and sampled `Y_do_*` using common random numbers (one uniform per patient). `Y_do_<realised arm>` equals the observed Response. Ground truth for do-calculus, CATE and counterfactuals. |
| `temporal_split.csv` | `train` = Diagnosis_Year < 2021, `test` = ≥ 2021. The drift (testing uptake, ICI era) comes from the SCM. |
| `gt_directed.csv` | Directed part of the latent projection (ADMG) over observed nodes, `[parent, child] = 1`. |
| `gt_bidirected.csv` | Symmetric ↔ matrix induced by latents (ADMG). |
| `gt_full_dag.csv` | DAG including latent nodes. |
| `gt_cpdag.csv` | CPDAG of the ADMG's directed part: `C[i,j]=1, C[j,i]=0` compelled, both 1 = reversible. **Score plain DAG learners (PC, GES, NOTEARS) against this.** |
| `gt_mag.json` | The MAG (one member of the equivalence class). |
| `gt_pag.json`, `gt_pag_tiered.json` | The **PAG** (Markov equivalence class of the MAG), without and with tier background knowledge. **Score latent-aware learners (FCI, AGFN) against these.** |
| `gt_pag.txt` | Human-readable PAG, tiered PAG and MAG (`-->`, `<->`, `o->`, `o-o`). |
| `gt_pag_tiered.txt` | Human-readable tier-aware PAG: the **primary scoring target**, because learners receive `tiers.json`. |
| `edges.csv` | Every true edge in the full DAG: tier pair, main effect size and unit, all terms, `weak`, `rare_gene`, `latent_parent`, `modifier_only`. |
| `tiers.json` | Tier of every node, for passing tier constraints to a learner. |
| `metadata.json` | Seed, full config, calibrated intercepts, target-vs-realised marginals, missingness by column/split, sample and SCM-level true/naive ATE/ATT, reversal, positivity log, validation summary. |
| `validation.json` | Full validation report (spec §7). |

The suite root also has `suite_index.csv` (one row per run), `suite_summary.csv` (mean and SD over seeds for
every metric, per grid cell) and `suite_headline.csv` (formatted `mean ± SD`).

### Shifted cohorts

* `tcga_like`: same mechanisms, intercepts and slopes, with shifted exogenous laws (HPV18 18%, Other_HR 12%,
  adeno 20%, older, `U_access` mean +0.3, 10% missing). Use it for zero-shot transportability.
* `mechanism`: PIK3CA → Response effect ×3, plus 2% injected rare profiles (age 22–27, HPV-negative,
  rare histology, BRCA1_2 + RAD51C + TP53). `full_oracle.is_ood` labels these rows for scoring the abstention brake.

## Scoring a learned graph

Node order and names come from the `gt_*.csv` headers. Learned matrices are CSVs with node names as both index
and header.

```bash
# plain DAG/CPDAG learner: score against gt_cpdag (SHD), skeleton vs gt_directed, rare-gene F1
python -m cxsim score --run runs/<run> --learned pc_graph.csv --kind cpdag [--format causallearn]

# latent-aware learner that outputs a PAG: endpoint marks vs gt_pag_tiered (arrowhead/tail F1, bidirected recall)
python -m cxsim score --run runs/<run> --learned fci_graph.csv --kind pag --format causallearn
python -m cxsim score --run runs/<run> --learned learned_pag.json --kind pag      # same JSON schema as gt_pag.json

# learner that outputs an explicit ADMG (e.g. an AGFN sample): vs gt_directed + gt_bidirected
python -m cxsim score --run runs/<run> --learned D.csv --bidirected B.csv --kind admg
```

Formats: `cxsim` CPDAG matrices use `C[i,j]=1` for an i→j mark. `cxsim` PAG matrices use `M[i,j]` = mark **at j**
(1 tail, 2 arrow, 3 circle). `--format causallearn` accepts causal-learn's `G.graph` directly.

**Primary target = the tier-aware PAG** (`gt_pag_tiered`), since the pipeline gives learners the tiers. `score_pag` also
reports `shd_vs_pag_untiered`, `arrowhead_f1_untiered`, `tail_f1_untiered` and `bidirected_recall_untiered`
against the tier-free PAG. Report both, and do not penalise orientations that follow from the tiers.

Do not score orientation against the DAG where it is not identifiable. Use the CPDAG for DAG learners and the
PAG for latent-aware learners. A learner that outputs a single ADMG should also be projected to its PAG and
scored with `--kind pag`. `bidirected_recall` in the PAG scorer counts only the ↔ edges the PAG identifies.
`bidirected_recall_vs_mag` counts all ↔ edges of the true MAG.

## Built-in validation (runs on every `generate`)

1. Target-vs-realised marginal table with tolerances (injected OOD rows excluded).
2. Faithfulness: LRT for each true edge given the other parents, plus local-Markov CI tests for every
   non-edge on complete oracle data. Weak edges (`HPV_Integration→HRD_Score`, `HPV_Genotype→PIK3CA`,
   `Age→Response`) and rare-gene edges are reported separately when undetected, because they are near the
detection limit by design.
3. Decoy: max |Spearman| between `KMT2D_decoy` and every variable < 0.05.
4. Latent: `FIGO_Stage`–`Panel_Ordered` (and Hemoglobin pairs) associated in observed data, independent given `U`.
5. MNAR: `Panel_Ordered` depends on true `BRCA1_2` given all observed pre-treatment covariates (and does not under MCAR/MAR).
6. Confounding reversal (SCM level is asserted. The finite-sample result is reported and warned on).
7. Oracle ceilings for Response AUROC/ECE: (a) Bayes-optimal with U, (b) true observed parents on complete data,
   (c) the same with missingness applied.
8. PC, GES and FCI baselines (causal-learn, tier knowledge where supported). They report SHD, precision/recall/F1,
   orientation F1, rare-gene F1 and bidirected recall.

To compare against **real** TCGA-CESC rows (KS for continuous variables, TVD + χ² for categorical), download the
patient table from cBioPortal, map the columns, and run
`python -m cxsim compare-real --synthetic runs/<tcga_like run>/observed.csv --real tcga.tsv --column-map '{...}'`.
Never compute KS/TVD against published summary numbers.

## Ground-truth PAG correctness (independently checked)

cxsim builds both PAGs exactly: MAG from the DAG, then FCI rules R0–R4 and R8–R10 with the MAG as oracle, with tier
knowledge added as arrowheads for `gt_pag_tiered`. Evidence is in `tools/crosscheck/` and can be re-run:

| check | tool | result |
|---|---|---|
| untiered PAG, 32 model configurations | Tetrad 7.6.8 `DagToPag`, complete rules | Skeleton and all arrowheads identical. 155 endpoints: cxsim circle, Tetrad tail. |
| tiered PAG, 32 configurations | causal-learn oracle FCI + tier knowledge | Skeleton, all arrowheads and all cxsim tails identical. 672 endpoints: cxsim circle, causal-learn tail. |
| tiered PAG | Tetrad with `Knowledge` | Not usable: Tetrad 7.6.8's `DagToPag` output is identical with and without knowledge (it ignores it). |

**Every** disputed endpoint (155 + 672) was settled the same way. The true MAG has a tail there. A witness MAG with an
**arrowhead** there exists. The witness is ancestral, respects the tiers (for the tiered PAG), and is Markov equivalent
to the true MAG under the **exact** criterion of Spirtes & Richardson (1996) / Ali, Richardson & Spirtes (2009):
same skeleton, same unshielded colliders, same colliders on common discriminating paths
(`cxsim.graph.markov_equivalent`, no d-separation code). A tail claims the mark is the same in every
equivalent MAG, so each witness proves the circle is correct and the other tool over-orients (consistent with
over-permissive R9/R10 path checks). The exact criterion was itself validated against brute-force m-separation on about
17,900 random MAG pairs with 0 disagreements, including 47 pairs that differ only on discriminating paths. Witnesses were
spot-checked by exhaustive m-separation (every pair, every conditioning set) with networkx's independent d-separation
(about 4.5 million tests each, 0 mismatches).

```bash
python tools/crosscheck/crosscheck_pag.py                    # Tetrad vs gt_pag (downloads the jar, SHA-1 checked; needs JDK 11+)
python tools/crosscheck/crosscheck_causallearn_tiered.py     # causal-learn + tiers vs gt_pag_tiered
python tools/crosscheck/verify_disputes.py                   # exact proofs for the Tetrad disputes
python tools/crosscheck/verify_disputes.py --tiered --results crosscheck_results_cl_tiered.json
```

## Benchmark versioning

This is **benchmark v1** (`cxsim.config.BENCHMARK_VERSION`). Every `metadata.json` records `benchmark_version` and
`config_hash` (`SimConfig.structural_key()`). `BENCHMARK_V1.json` records the frozen default-config hash, the
SHA-256 of every source file, the suite grid and the PAG-verification summary, and the code is git-tagged `benchmark-v1`.
Compare results only across runs with the same version and config hash. A test fails if the default config drifts
from the frozen hash. Any change to the model is v2.

## Benchmark v2 (clinical work-up and treatment delivery)

v2 adds the routine work-up of locally advanced cervical cancer and treatment-delivery quality on top of every
v1 mechanism. v1 is untouched. `SimConfig()` keeps hash `d7feaefda1efd552`, and v1 cohorts are byte-identical to
`benchmark-v1` (a test checks the checksums). v2 is `cxsim.config.SimConfigV2` (hash `22b5f79b11711df6`, frozen in
`FROZEN_CONFIG_HASH_V2` and `BENCHMARK_V2.json`).

```bash
python -m cxsim generate --version v2 --n 4000 --seed 1 --out runs/            # -> runs/v2_fudan_n4000_MNAR_r0.40_es1_seed1/
python -m cxsim generate --version v2 --n 4000 --seed 1 --external --out runs/ # + tcga_like and mechanism cohorts
python -m cxsim suite --version v2 --out runs/suite_v2
```

Python: `cxsim.generate(cxsim.v2_config(n=4000, seed=1))`. Shifts, survival, missingness modes, `effect_scale`,
`parpi_benefit_rule`, `include_hemoglobin` and the small HRD/BRCA cohort (`small_cohort_config(n, version="v2")`)
all work as in v1.

**Tiers (time order).** L `U_access` → 0 `Age`, `Diagnosis_Year` → 1 HPV → 2 tumour biology (v1 genes, HRD,
`p16_IHC`, `PD_L1_CPS`) → 3 baseline work-up and test-ordered indicators → 4 `Treatment` → 5 treatment delivery →
6 `Response` (+ survival). v1 put everything clinical in tier 3. v2 splits it so learners receive the real time order.

**New nodes** (coefficients in `SimConfigV2`, each marked `# TODO verify`):

| node | tier | type | parents | children | notes |
|---|---|---|---|---|---|
| `p16_IHC` | 2 | binary | HPV_Genotype | none | near-deterministic HPV surrogate: P(p16+ \| HPV+) 0.97, P(p16+ \| HPV−) 0.25 |
| `PD_L1_CPS` | 2 | ordinal 0/1/2 = CPS <1 / 1–9 / ≥10 | HPV_Genotype, Histology | Treatment, Response (modifier) | lower in adeno and HPV-negative tumours; **masked unless `PDL1_Ordered`** |
| `Tumor_Size_cm` | 3 | log-normal, median 5 cm | Histology, U_access | Node_Status, FIGO, SCC_Ag, CA125, Response | MRI maximal diameter |
| `Node_Status` | 3 | ordinal 0/1/2 = none / pelvic / para-aortic (52/36/12%) | Tumor_Size_cm, Histology | FIGO, SCC_Ag, CA125, Response | MRI/PET-CT |
| `FIGO_Stage` | 3 | **FIGO 2018**, 1–8 = IB3, IIA2, IIB, IIIA, IIIB, IIIC1, IIIC2, IVA | Tumor_Size_cm, Node_Status, HPV_Genotype, Histology, U_access | SCC_Ag, Panel/PD-L1 ordering (MAR), Treatment, Response | replaces the v1 4-level stage (below) |
| `SCC_Ag` | 3 | log-normal ng/mL, median 3.5 (cut-off 1.5) | Histology, Tumor_Size_cm, Node_Status, FIGO_Stage | Response | much lower in adeno; about 80% of SCC above 1.5 |
| `CA125` | 3 | log-normal U/mL, median 14 (cut-off 35) | Histology, Tumor_Size_cm, Node_Status | none | raised mainly in adeno |
| `PDL1_Ordered` | 3 | binary test indicator | MCAR: none · MAR: Year, FIGO · MNAR: Year, U_access | Treatment | 65% tested in the ICI era, about 9% before |
| `Brachytherapy` | 5 | binary, 85% | Diagnosis_Year, U_access | Response | +0.9 log-odds |
| `Cisplatin_Cycles` | 5 | Binomial(6), mean 4.6 | Age, U_access, Hemoglobin | Response | +0.12 per cycle |
| `OTT_over_56d` | 5 | binary, 30% | Age, U_access, Hemoglobin | Response | −0.45 log-odds |

**FIGO 2018.** A local-extent T category (T1b3/T2a2, T2b, T3a, T3b, T4a: `T_local_extent` in `full_oracle.csv`)
is drawn from a proportional-odds model on size, HPV, histology and `U_access`. Then: IVA if T4a; else IIIC2 if
para-aortic nodes; else IIIC1 if pelvic nodes; else IB3/IIA2 (size-dependent split), IIB, IIIA, IIIB. A
T1b3/T2a2 tumour ≤ 4 cm without nodes is not locally advanced (IB2/IIA1), so it moves to T2b. This scope rule is
structural, not selection. Realised shares at N=4000: IB3 5%, IIA2 3%, IIB 31%, IIIA 2%, IIIB 8%, IIIC1 33%,
IIIC2 11%, IVA 6%. Linear predictors use a severity score of the stage (`cxsim.scm_v2.FIGO_SEVERITY`).

**Changed mechanisms vs v1.**
* The ICI effect is modified mainly by PD-L1: +0.05 log-odds if CPS < 1, +0.50 if CPS 1–9, +0.65 if ≥ 10, plus
  +0.10 if HPV integrated. In v1 integration was the only modifier (+0.3).
* Treatment also uses the *observed* PD-L1 (tested and CPS ≥ 1 → more ICI), as HRD is used for PARPi.
* Response gains FIGO severity, para-aortic nodes, tumour size, log SCC-Ag, brachytherapy, OTT and cisplatin cycles.
* ICI uptake is trial-era low: P(ICI | year ≥ 2021) = 0.08 (v1: 0.30). That is about 90 ICI patients per 4,000.
* PARPi + CCRT is kept as a **hypothetical, trial-only** arm with a known heterogeneous effect. It is not a standard
  of care in cervical cancer.
* Delivery nodes do not depend on `Treatment`, so `potential_outcomes.csv` (do(Treatment), delivery held fixed)
  is exact. Treatment-induced changes in delivery (e.g. add-on toxicity → fewer cisplatin cycles) are not modelled.

**Masking.** Genomic columns are NaN where `Panel_Ordered = 0` (as v1). `PD_L1_CPS` is NaN where `PDL1_Ordered = 0`.
`metadata.json` has a `v2` block with the level codes and testing rates by era.

**Validation.** The checks in sections 1–8 run unchanged, with v2 rows added to the marginal table: T-extent, nodes,
PD-L1, size, SCC-Ag, CA-125 and p16 targets, testing rate, delivery rates, and two must-be-0 FIGO rule checks.
Faithfulness tests use multinomial for FIGO 2018, log scale for the log-normal labs, and one-hot coding for
FIGO/nodes/PD-L1 as conditioning variables. The MNAR check also conditions on the v2 baseline work-up.

### v2 trade-offs (read before comparing with v1)

* **Finite-sample ICI reversal.** With realistic ICI uptake, the naive ICI difference rests on about 90 patients.
  To compensate, ICI confounding by indication is stronger than in v1 (`b_u_ici` −1.75, `b_figo_ici` 1.40).
  Over 20 seeds at N=4000 the sample reversal holds in 100% of seeds at effect_scale 1.0 and about 75% at 0.5
  (v1: 95%). With the v1 slopes it was 60% at 0.5. The SCM-level reversal, which is asserted, holds in every
  configuration.
* **Positivity.** About 370 of the ~1,090 ICI-era patients have 0 < P(ICI) < 0.01 (`metadata.positivity`).
  This is expected with an 8% trial arm. ICI-effect estimators should report overlap.
* **Edge detectability.** At N=4000 (seed 1) the edges not detected at α = 0.01 are `PD_L1_CPS→Response` (a modifier
  that matters only in the ~2% of patients given ICI), `HPV_Genotype→FIGO_Stage` (nodal IIIC hides the T signal in
  about 48% of patients), `Histology→Response` (largely carried by SCC-Ag, which is much lower in adeno) and the v1
  weak edge `Age→Response`. `Treatment→Response` is borderline (p ≈ 0.01) because ICI is rare and the PARPi benefit
  applies only to HRD-high tumours. All of these are listed in `validation.json → undetected_edges`.
* **Benchmark difficulty.** v2 has 28 observed nodes against 18 in v1, and 45 bidirected ADMG edges against 10 (29 ↔ in the v2 MAG), because
  `U_access` also drives size, delivery and PD-L1 testing. Baseline scores are therefore not comparable across
  versions. See the table below.

Baselines from the built-in validation (complete oracle data, discretised, G² test, α = 0.01, tier knowledge).
Mean ± SD over seeds 1–5, N = 4000, MNAR 0.4, effect_scale 1:

| metric | v1 | v2 |
|---|---|---|
| observed nodes / directed ADMG edges / bidirected ADMG edges | 18 / 29 / 10 | 28 / 59 / 45 |
| ICI-treated patients / ICI-era patients with ps < 0.01 | 328 / 28 | 85 / 383 |
| PC SHD vs CPDAG | 23.4 ± 2.3 | 44.6 ± 3.1 |
| PC skeleton F1 | 0.63 ± 0.07 | 0.64 ± 0.03 |
| PC orientation F1 | 0.50 ± 0.11 | 0.53 ± 0.04 |
| PC rare-gene F1 | 0.62 ± 0.21 | 0.59 ± 0.20 |
| FCI SHD vs tiered PAG | 34.4 ± 1.7 | 90.0 ± 1.9 |
| FCI skeleton F1 | 0.59 ± 0.05 | 0.48 ± 0.02 |
| FCI arrowhead F1 | 0.81 ± 0.05 | 0.85 ± 0.01 |
| FCI tail F1 | 0.48 ± 0.08 | 0.36 ± 0.04 |
| FCI bidirected recall (PAG-identified ↔) | 0.80 ± 0.45 | 0.02 ± 0.03 |
| FCI rare-gene F1 | 0.40 ± 0.15 | 0.46 ± 0.17 |

v2 latent structure is much harder: FCI recovers almost none of the 20 PAG-identified ↔ edges, because most of them
join `U_access` children that are also linked by directed edges or sit next to near-deterministic nodes (FIGO).
Treat bidirected recall in v2 as headroom, not as a value comparable to v1.

## Layout

`config.py` (all numbers; `SimConfigV2` for v2) · `scm.py` (node specs, sampling, calibration, potential outcomes) ·
`scm_v2.py` (v2 node specs) · `missingness.py`
· `graph.py` (projection, MAG, PAG, CPDAG, witnesses) · `groundtruth.py` · `cohort.py` (generators, shifts) ·
`io.py` · `validate.py` · `stats.py` · `score.py` · `realdata.py` · `suite.py` · `cli.py`.
