# S2 pre-registration: causal graph learning on benchmark v2

Status: **written before any S2 learner was fit on a primary-grid run, and before any S2 metric was computed on one.**
Frozen at the commit that adds this file. Its SHA-256 is in `prereg/PREREG_HASHES.txt`. Results are judged against
this file. Any later change is reported in `results/s2_structure/REPORT.md` under "Deviations".

Style and decision machinery follow `prereg/stage1_targets.md` and `prereg/stage1_amendment1.md`. The plan entry is
`plan/EXECUTION_PLAN.md` §2 "S2". AGFN and cross-hospital transfer are out of scope (decided earlier), so the brief's
"TabCausal + AGFN + d-separation pruning" pipeline is tested in the form below: Tetrad latent-aware search with tiers
and a bootstrap (the main method), and TabCausal zero-shot with and without tier + CI pruning.

---

## 1. Claim under test

Brief, §3 "Causal Graph Accuracy": compared with a **scratch-trained GNN that assumes no hidden confounders**, the
upgraded discovery step gives

- **E1: 25–45% fewer false edges**, and
- **E2: +10–20% F1 on rare DNA-repair genes** (`BRCA1_2`, `ATM`, `RAD51C`, `PALB2`).

## 2. Data

- **Primary grid (60 runs):** `runs/suite_v2/`, N = 4,000, `effect_scale = 1.0`, mode ∈ {MCAR, MAR, MNAR} ×
  rate ∈ {0.3, 0.5}, seeds 1–10. Each mode × rate is a **cell** (6 cells × 10 seeds).
- **Optional, only if time allows (exploratory, no confirmatory weight):** seeds 11–30 of the same cells
  (`runs/suite_v2_ext/`), and N = 2,000 seeds 1–10. If run, they are reported as replicates under the same rule.
- Every run is checked for `benchmark_version == "v2"` and `default_config_hash == "22b5f79b11711df6"` before use
  (`pipeline/s2_structure/data.py::check_meta`). All 60 primary runs pass.
- **Primary input:** complete oracle values of the 28 observed nodes (`full_oracle.csv`, observed columns only, `U_access`
  dropped), as `cxsim.validate.run_baselines` does. **Secondary input (missing-data arm):** the masked
  `observed.csv` (NaN in unmeasured genomic / PD-L1 cells), used by MVPC only.
- Encodings (`pipeline/s2_structure/data.py`):
  - `discretised`: exactly `cxsim.validate.discretise_for_ci` (v2 branch), re-implemented from the CSV files. The unit
    test `test_discretisation_reproduces_cxsim_pc_baseline` checks that PC on it reproduces `validation.json` on the
    smoke run (it does, exactly).
  - `numeric`: categorical columns (`HPV_Genotype`, `Histology`, `Treatment`) as their cxsim integer codes, all other
    columns as raw values; standardised (z-scores) before any continuous-optimisation learner.
  - `tetrad_mixed`: integer codes for discrete columns, floats for continuous ones. causal-cmd types a column as
    discrete iff it has ≤ 8 distinct values (`--numCategories 8`). Continuous: `Age`, `Diagnosis_Year`, `HRD_Score`,
    `Hemoglobin`, `Tumor_Size_cm`, `SCC_Ag`, `CA125`. Discrete: the other 21, including `Cisplatin_Cycles`
    (7 values) and `FIGO_Stage` (8). The types are asserted per run.
- **Tier knowledge:** `tiers.json` (8 tiers: L, 0–6). Tiers forbid edges from a higher tier to a lower one;
  within-tier edges are allowed.

### 2.1 What was looked at before writing this file

- Tool availability and smoke tests on **one run outside the primary grid**: `v2_fudan_n2000_MNAR_r0.30_es1_seed1`
  (N = 2,000). The values below come from that run only. They were used to check that each tool runs and to set wall-time
  caps, not to tune anything.

  | learner (smoke run, N = 2,000) | edges | false edges | MAG-skeleton F1 | rare-gene F1 | seconds |
  |---|---|---|---|---|---|
  | PC (G², tiers) | 25 | 0 | 0.41 | 0.25 | 2 |
  | FCI (G², tiers) | 25 | 0 | 0.41 | 0.25 | 1 |
  | MVPC (masked data) | 37 | 3 | 0.50 | 0.44 | 3 |
  | BOSS-FCI, full data | 43 | 4 | 0.55 | 0.60 | 5 |
  | BOSS-FCI, 3 bootstrap resamples | 44–49 | 7–10 | 0.52–0.54 | 0.18–0.60 | 5 each |
  | GRaSP-FCI, full data | 43 | 4 | 0.55 | 0.60 | 5 |
  | TabCausal V3 zero-shot | 17 | 4 | 0.23 | 0.00 | 3 (GPU) |
  | TabCausal V3 + tiers + CI pruning | 9 | 0 | 0.17 | 0.00 | 3 |
  | TabCausal base zero-shot | 1 | 0 | 0.02 | 0.00 | 2 |
  | NOTEARS-MLP | 27 | 3 | 0.38 | 0.00 | 40 (GPU, 2 threads) |
  | DAG-GNN (defaults) | still running after 12 min when this file was frozen; see §3.4 | | | | |

- Ground-truth **structure** of the 60 primary runs (no learner was fit): the MAG skeleton has 79 (MCAR), 84 (MAR)
  and 98 (MNAR) edges, against 55–60 in the DAG among observed nodes. Rare-gene pairs in the MAG skeleton: 4
  (MCAR/MAR: the four genes → `HRD_Score`) and 7 under MNAR (adding `BRCA1_2` – `Panel_Ordered`, – `Treatment`,
  – `Response`). Under MNAR the rare-gene pairs of `gt_directed` and of the MAG skeleton differ, which is why §4 scores
  rare-gene F1 against the MAG skeleton for every learner.
- The PC / GES / FCI baseline numbers that cxsim writes into every run's `validation.json` (and the summary in the
  task brief: PC skeleton F1 0.64, rare-gene F1 0.59; FCI arrowhead F1 0.85, tail F1 0.36, bidirected recall 0.02)
  were known before writing. They are re-computed by this pipeline, not copied.

## 3. Learners

All CI tests use α = 0.01. Seeds are fixed per run (the run seed) so every fit is reproducible.

### 3.1 Main method (primary contender): `boss_fci_boot`

- **Algorithm:** Tetrad **BOSS-FCI**, causal-cmd **7.6.8** (`--algorithm boss-fci`), confirmed available.
- **Score / test:** degenerate-Gaussian BIC score (`dg-bic-score`, `penaltyDiscount 1`) and degenerate-Gaussian LRT
  (`dg-lr-test`, α = 0.01), on `tetrad_mixed` data (`--data-type mixed --numCategories 8`). The conditional-Gaussian
  pair (`cg-bic-score`, `cg-lr-test`) also exists in this version; it is **not** used (one score is fixed in advance).
- **Knowledge:** `tiers.json` as a Tetrad `addtemporal` knowledge file (tier k → line k + 1).
- **Other settings:** causal-cmd defaults, plus the complete FCI rule set (`--completeRuleSetUsed`) and
  `--seed <run seed>`.
- **Bootstrap:** B = 100 resamples of the rows with replacement (`numpy.random.default_rng(seed·1000 + b)`), each run
  through causal-cmd separately. causal-cmd's built-in bootstrap does not save the individual graphs, which the top-k
  ensemble needs.
- **Graph scored (primary): the majority ensemble.** A pair is adjacent iff it is adjacent in ≥ 50% of the 100
  resamples. Its marks are the modal edge type among the resamples where it is adjacent. The 28 × 28 edge-probability
  matrix is saved for S3.
- **Secondary graphs from the same fits:**
  - `boss_fci`: the point estimate on the full data;
  - `boss_fci_top10`: the 10 resample graphs with the highest consensus score Σ_pairs log f(edge type), where f is the
    edge type's frequency over resamples. Metrics are averaged over the 10. The graphs are saved for S3 BMA.

### 3.2 Secondary Tetrad contender: `grasp_fci`

GRaSP-FCI (`--algorithm grasp-fci`), confirmed available, with the same score, test, knowledge and flags. Point estimate
on the full data only, no bootstrap.

### 3.3 TabCausal, zero-shot (inference only, no fine-tuning)

- Code: `github.com/LAMDA-Tabular/TabCausal`, cloned into a scratch directory. It has **no licence file**, so nothing is
  copied into this repo. It runs as an external tool in its own venv through `pipeline/s2_structure/ext_tabcausal.py`,
  which only calls `TabCausalPredictor.predict_proba`.
- **Checkpoint (primary): V3** (`checkpoints/tabcausal-v3.pt` from Hugging Face `LAMDA-Tabular/TabCausal`).
  **Secondary:** the bundled `checkpoints/tabcausal-base.pt`.
- Input: the `numeric` encoding, standardised; intervention channel all zero; all 4,000 rows; GPU (A100).
- Variants:
  - `tabcausal_<ckpt>_zs`: i → j iff P(i→j) > 0.5 (the README default threshold) and P(i→j) ≥ P(j→i).
  - `tabcausal_<ckpt>_tier_ci` (the brief's pruning step, pre-registered as a **separate** variant): first set to 0 every
    P(i→j) that tiers forbid, then threshold as above. Then apply **CI pruning**: in PC-stable fashion over depths
    0, 1, 2, remove i – j if i ⫫ j | S (G² on the `discretised` data, α = 0.01) for some S ⊆ adj(i)\{j} or
    adj(j)\{i}, with |S| = depth. Orientations of kept edges are unchanged.
- Output: a DAG, scored as a CPDAG learner.

### 3.4 Scratch-trained "GNN" baselines (no tiers, no latents): `dag_gnn`, `notears_mlp`

- gCastle 1.0.4, in its own venv (`pipeline/s2_structure/ext_gcastle.py`), with library defaults:
  - **DAG-GNN**: `DAG_GNN(device_type="gpu", seed=0, epochs=100)`, graph threshold 0.3. All other settings are
    defaults. **One departure from the defaults, fixed here:** 100 epochs per augmented-Lagrangian step instead of 300.
    On the smoke run one epoch took about 0.4 s (N = 2,000), and the default run had not finished after 12 minutes.
    Default settings on 60 N = 4,000 runs would not fit in the day. The reduced-budget smoke fit was started at the same
    time as this file was frozen. Its result does not change anything here, and is reported in REPORT.md.
  - **NOTEARS-MLP**: `NotearsNonlinear(model_type="mlp", device_type="gpu")`, λ1 = λ2 = 0.01, hidden (10, 1),
    `w_threshold` 0.3.
- Input: the `numeric` encoding, standardised. No background knowledge: this is the brief's "GNN trained from scratch
  that assumes zero hidden confounders".
- **The primary comparator is DAG-GNN** (a graph neural network). NOTEARS-MLP is the second reading of "scratch-trained
  neural learner". As in Stage 1 ("impute **or** drop"), the claim has to hold against both readings (§6.4).

### 3.5 Missing-data arm: `mvpc`

causal-learn 0.1.4.8 `pc(..., mvpc=True)` on the masked `observed.csv` (`numeric`, standardised, NaN kept), tiers
as background knowledge. This version supports only `indep_test="mv_fisherz"` with the permutation-based correction
`MV_Crtn_Fisher_Z` (the G² variants are marked "under development" in the source), so that is what is used.
Nominal categoricals enter the Fisher-Z test as integer codes, a known limitation. The output is a CPDAG.

### 3.6 Reference baselines: `pc`, `fci`, `ges`

As in `cxsim.validate.run_baselines`, on the `discretised` data:
- PC (G², α = 0.01, tiers);
- FCI (G², α = 0.01, tiers);
- GES (BDeu; causal-learn GES has no background-knowledge option, so it runs unconstrained).

### 3.7 Wall-time caps

- 600 s per causal-cmd call.
- 3,600 s per DAG-GNN call; 1,800 s per NOTEARS-MLP or TabCausal call.
- A fit that hits its cap, or errors, is cached as failed and scored as missing (§6.3).
- CPU: ≤ 8 worker processes while the S1b job runs, up to 26 after it ends. External tools are limited to 2 BLAS/OMP
  threads each.

## 4. Metrics (per run, `pipeline/s2_structure/scoring.py`)

The reference for the common metrics is the **true MAG skeleton** over the 28 observed nodes. That is the skeleton of
`gt_pag_tiered`, and the attainable adjacency target for any learner that sees only observed variables.

- **False edges (E1):** learned adjacencies absent from the MAG skeleton. A DAG/CPDAG learner's adjacency between two
  nodes that are only ↔-connected in the MAG is **not** false.
- **Rare-gene F1 (E2):** skeleton F1 over node pairs touching `BRCA1_2`, `ATM`, `RAD51C` or `PALB2`, vs the MAG
  skeleton. This equals `cxsim.score.score_pag`'s `rare_gene_f1`. For CPDAG learners `cxsim.score.score_cpdag` uses
  `gt_directed` instead, which differs under MNAR (§2.1). That native value is also reported, as `cx_rare_gene_f1`.
  F1 = 0 when nothing true is found, so it is defined on every run.
- Also: number of edges, MAG-skeleton precision / recall / F1, and rare-gene false edges.
- **Native `cxsim.score` output:**
  - DAG/CPDAG learners vs `gt_cpdag` (SHD, skeleton and orientation F1);
  - PAG learners (`fci`, `boss_fci*`, `grasp_fci`) vs the tier-aware PAG `gt_pag_tiered` (SHD, **arrowhead F1, tail F1,
    bidirected recall**, also against the untiered PAG).
  - Command-line equivalent: `python -m cxsim score --kind cpdag|pag`.
- Wall time per fit.

Aggregation: mean ± SD over the 10 seeds of a cell.

## 5. Procedure

1. Unit tests (`python -m pytest pipeline/s2_structure/tests`) must pass before the grid runs. They cover: Tetrad output
   parsing, the knowledge file, the bootstrap ensemble, TabCausal post-processing (threshold, 2-cycles, tiers),
   CI pruning on a known chain, the false-edge / rare-F1 scorer on a toy MAG, reproduction of cxsim's PC baseline,
   Tetrad typing, and the decision-rule functions.
2. `python -m pipeline.s2_structure.runner fit --grid primary`, then `... runner score`, then
   `python -m pipeline.s2_structure.analyze`.
3. Missing fits: see §6.3.

## 6. Decision rule

For each **family** = (contender C, baseline B, endpoint) and each of the 6 cells, using the per-seed values of seeds
1–10:

### 6.1 E1, false edges

1. **Not testable** if mean_s FE_B < 2.0. A 25% reduction would then be under half an edge per graph.
2. **R** = (mean_s FE_B − mean_s FE_C) / mean_s FE_B, a ratio of seed means. The mean of per-seed ratios is reported but
   not used.
3. **p** = two-sided Wilcoxon signed-rank test on the paired per-seed differences FE_B − FE_C (`scipy.stats.wilcoxon`,
   defaults; p = 1 if all differences are 0). It is Holm-corrected across the 6 cells within the family.
4. Cell verdict:
   - **supported**: R ≥ 0.25 and p_Holm < 0.05;
   - **partially supported**: either 0.10 ≤ R < 0.25 and p_Holm < 0.05, or R ≥ 0.25 and p_Holm ≥ 0.05;
   - **not supported**: otherwise, including when C has more false edges.
5. **Recall guard:** a "supported" cell is downgraded to "partially supported" if C's mean MAG-skeleton recall is more
   than 0.10 below B's. Fewer false edges bought by an emptier graph is not the claimed improvement.
6. R > 0.45 (beyond the claimed range) still counts as supported, and is flagged in the report.

### 6.2 E2, rare-gene F1

1. **Not testable** if mean_s F1_B > 0.90 (no room for +0.10).
2. **Δ** = mean_s F1_C − mean_s F1_B, in **absolute F1 points**. This is the conservative reading of "+10–20% F1",
   because absolute +0.10 is a stricter bar than relative +10% whenever F1_B < 1. The relative gain Δ / F1_B is
   reported as a sensitivity reading, but carries no verdict.
3. p as in §6.1, on F1_C − F1_B, Holm across the 6 cells.
4. Cell verdict:
   - **supported**: Δ ≥ 0.10 and p_Holm < 0.05;
   - **partially supported**: either 0.03 ≤ Δ < 0.10 and p_Holm < 0.05, or Δ ≥ 0.10 and p_Holm ≥ 0.05;
   - **not supported**: otherwise.

### 6.3 Missing fits

A seed enters a cell's comparison only if both C and B have a valid fit. A cell with fewer than 8 valid pairs is
**not testable**. Failures are reported per method and cell.

### 6.4 Family, headline and claim verdicts

- **Family verdict:**
  - **not testable** if ≥ 4 of the 6 cells are not testable;
  - otherwise **supported** if every testable cell is supported, **not supported** if every testable cell is not
    supported, and **mixed** otherwise.
- **Primary families:** C = `boss_fci_boot` vs B ∈ {`dag_gnn`, `notears_mlp`}, for E1 and E2 (4 families).
- **Headline verdict per endpoint:** the weaker of the two primary families. The order is
  supported > mixed > not supported. A not-testable family is skipped if the other one is testable.
- **Claim verdict:**
  - **supported** if both the E1 and E2 headlines are supported;
  - **not supported** if neither is supported or mixed;
  - **not testable** if both are not testable;
  - **partially supported** otherwise.

### 6.5 Secondary families (same rule, no headline weight, reported as secondary)

- `boss_fci_boot` vs `pc`, `fci`, `ges`. The task asks for vs PC/FCI explicitly.
- Every other contender (`boss_fci`, `boss_fci_top10`, `grasp_fci`, `tabcausal_*`, `mvpc`) vs every baseline.
- Holm is applied within each family only. There is no correction across families.

## 7. Exploratory (descriptive only)

- PAG-specific quality of `fci`, `boss_fci*` and `grasp_fci`: arrowhead F1, tail F1, bidirected recall (vs the tiered
  and untiered PAG).
- MVPC (masked data) vs PC (complete data): the cost of missingness.
- Edge-probability calibration of the bootstrap: the share of true MAG edges per probability bin.
- TabCausal V3 vs base; the effect of tier + CI pruning.
- Wall time.

## 8. Honest prior (stated in advance)

- **Scratch baselines.**
  - They get standardised integer codes of mixed binary, categorical and continuous data, and no tiers. Many
    variables are rare binaries (RAD51C, PALB2 ≈ 1%).
  - I expect NOTEARS-MLP to return a moderately dense graph with many false edges (≥ 10 per run).
  - I expect DAG-GNN to be either sparse (few edges, possibly < 2 false edges → E1 not testable) or dense. I don't
    know which, and that is the biggest uncertainty here.
  - I expect both to have low rare-gene F1 (≤ 0.3), because the rare genes' only true neighbours are `HRD_Score`
    (plus `Panel_Ordered` / `Treatment` / `Response` under MNAR), and a 1%-prevalence binary carries little signal for
    a least-squares fit.
- **BOSS-FCI bootstrap majority.**
  - At N = 4,000 I expect about 45–55 edges, about 4–8 false edges and MAG-skeleton recall around 0.5, with rare-gene
    F1 around 0.5–0.7. The four gene → HRD edges are strong. `RAD51C` / `PALB2` → HRD may be missed in some seeds.
  - Bidirected recall should stay low (≤ 0.10). Arrowhead F1 should be about 0.8, tail F1 0.2–0.4.
- **E1 vs NOTEARS-MLP:** supported in most cells, P(family supported) ≈ 0.5, P(mixed) ≈ 0.35.
  **E1 vs DAG-GNN:** P(not testable) ≈ 0.3, P(supported) ≈ 0.35.
- **E2:** I expect Δ ≥ 0.10 vs both scratch baselines in most cells (P(headline supported) ≈ 0.55). Under MNAR the
  three extra `BRCA1_2` pairs come from the latent-access pathway and are harder.
- **Claim verdict:** supported ≈ 0.35, partially supported ≈ 0.45, not supported ≈ 0.15, not testable ≈ 0.05.
- **vs PC / FCI (secondary):** PC and FCI on discretised data are conservative. On the smoke run they had 0 false
  edges. I expect `boss_fci_boot` to have **more** false edges than PC/FCI (E1 not testable or not supported) but
  higher recall and similar or higher rare-gene F1. The brief's comparator is the scratch GNN, not PC.
- **TabCausal zero-shot:** 28 mixed-type variables are far from its synthetic pretraining. At threshold 0.5 I expect a
  very sparse graph (recall < 0.2) and rare-gene F1 near 0. Tier + CI pruning should remove most of its few false edges.
  Neither variant should be competitive with BOSS-FCI.
- **MVPC:** Fisher-Z on coded categoricals, with deterministic masking indicators. I expect more edges and more false
  edges than PC, with rare-gene F1 similar to PC (the genes are observed only when the panel is ordered).

## 9. Deliverables

- `pipeline/s2_structure/`: data, methods, external-tool wrappers, runner, analysis and tests.
- `results/s2_structure/`:
  - `runs_primary.csv` (one row per run × learner);
  - `summary_primary.csv` (mean ± SD per learner × cell);
  - `decisions_cells_primary.csv`, `decisions_families_primary.csv`, `headline_primary.json`;
  - `graphs/` (every learned graph; the bootstrap graphs, edge probabilities and top-10 for S3);
  - `REPORT.md` (verdict tables, PAG metrics, deviations).
