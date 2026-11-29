# Stage 1 pre-registration: Bayesian-network inference on the true graph

Status: **written before any Stage 1 metric was computed.** Frozen at the commit that adds this file. Its SHA-256 is
recorded in `prereg/PREREG_HASHES.txt`. Results are judged against this file. Any later change is reported in
`results/stage1/REPORT.md` under "Deviations".

Data: cxsim benchmark v1 suite in `runs/suite_v1/`. All 360 runs were checked before writing this file and have
`benchmark_version == "v1"` and `default_config_hash == "d7feaefda1efd552"`. Their `suite_index.csv` matches
`benchmark_v1/suite_index.csv` exactly (ceilings and realised missing rates, max |Δ| = 0). The only things looked at
before writing were the oracle ceilings already published in `benchmark_v1/`, variable levels and graph structure.
No Stage 1 model was fit.

---

## 1. Claim, methods and endpoints

### 1.1 Claim under test (brief, §3 "Missing-Lab Calibration")

> Compared with a baseline that *"imputes blanks with averages or drops incomplete rows"*, *"explicit test-ordering
> nodes + exact Bayesian marginalization"* give **30% to 50% lower calibration error when 30% to 50% of genomic tests
> are missing.**

Scope: structure learning is excluded. Every BN is given the **true** graph. Stages 2–4 are out of scope.

### 1.2 Data handling (applies to every method)

- **Fit data:** `observed.csv` rows in the training split only. `full_oracle.csv` and `potential_outcomes.csv` are used
  for scoring only. Two exceptions, both pre-specified: the "no missingness" reference (§1.4) and the MNAR
  identifiability truth (§5.2). Nothing is ever fit on `U_access`, `p_Response`, `p_Panel_Ordered`, `ps_*` or
  unmasked genomic values.
- **Primary split:** cxsim's ceiling split, reproduced exactly:
  `test = np.random.default_rng(seed + 7919).random(n) < 0.5`, rows in `observed.csv` order, `seed` = run seed.
- **Secondary split (exploratory):** temporal, test = `Diagnosis_Year ≥ 2021`.
- **Discretisation (BN methods; fixed here):**
  - `Diagnosis_Year` → {≤2017, 2018–2020, ≥2021}
  - `HRD_Score` → {0–14, 15–24, 25–41, ≥42}. The top bin is exactly HRD ≥ 42.
  - `Age`, `Hemoglobin` → quartiles of the **training rows** (`np.quantile` at 0.25/0.5/0.75; `np.digitize`)
  - `FIGO_Stage` → 4 levels (1–4)
  - `HPV_Genotype` (4), `Histology` (3), `Treatment` (3), and the binary columns stay as they are.
  - Under the temporal split, the `≥2021` year bin and the `CCRT+ICI` arm never occur in training. They keep their
    states. CPTs fall back to the Dirichlet prior, and logistic CPDs get a zero coefficient (via L2) for an unseen
    one-hot column. This is a known, expected weakness of the temporal analysis. It is not something to fix.

### 1.3 Bayesian networks

**Graphs.**
- **G1 `true_directed`** (primary BN): the DAG `gt_directed.csv` over the 18 observed nodes, including `Panel_Ordered`.
  It is misspecified because it ignores the ↔ edges induced by `U_access`.
- **G2 `oracle_imap`** (secondary): the minimal I-map of the observed marginal in generation order. Nodes follow the
  column order of `gt_full_dag.csv` restricted to observed nodes. Parents of X are {Y earlier than X : X ⊥̸ Y |
  (earlier observed \ {Y}) in the full DAG}, computed with `cxsim.graph.DAG.d_separated`. A pre-run structural check
  on seed 1 at N = 4,000 found these additions relative to G1:
  - all modes: `Hemoglobin→FIGO_Stage`, `{HPV_Genotype, Histology, Hemoglobin}→Treatment`,
    `{Diagnosis_Year, HPV_Genotype, Panel_Ordered}→Response`;
  - MNAR also adds `{FIGO_Stage, HPV_Genotype, Hemoglobin, Histology}→Panel_Ordered` and `BRCA1_2→{Treatment, Response}`.

  The report gives the per-run list. G2 depends only on the mode, not the seed.
- **G3 `latent_U`** (stretch, exploratory): the full DAG with `U_access` as a hidden 3-state node, fit by EM. Random
  initialisation is broken by 5 restarts, and the restart with the highest observed-data log-likelihood is kept.
  G3 may be omitted if time runs out. Omission is reported.

**CPDs.**
- Tabular CPT with Dirichlet smoothing, **α = 1 pseudo-count per cell** (posterior-mean estimate), wherever the CPT has
  ≤ 5,000 cells.
- Above 5,000 cells, a **logistic CPD** is used (binary: logistic; 3-class `Treatment`: multinomial logistic):
  - features: one-hot main effects of the discretised parents (reference level dropped), plus `Treatment` ×
    (each other parent's one-hot) interactions when `Treatment` is a parent;
  - L2 penalty, sklearn `C = 1.0`, lbfgs, and the CPD is fit on expected (fractional) rows.
  - The pre-run CPT sizes put these nodes on logistic CPDs: `Response` (G1: 18,432 cells; G2: >400k), `Treatment` (G2),
    and `Panel_Ordered` (G2, MNAR: 9,216).
  - The report lists every logistic CPD per graph.
- **EM over masked genomic cells:**
  - Initialisation: tabular CPDs from complete-case counts (with α), and logistic CPDs from a complete-case fit.
  - E-step: exact posterior over the masked configurations of each row.
  - M-step: expected counts plus α for CPTs, and weighted refits for logistic CPDs.
  - Stopping rule: change in observed-data log-likelihood per row below 1e-6, or 200 iterations at most.
  - The report gives iterations and the final log-likelihood.

**Inference.**
- Exact: P(target | all observed evidence) with masked variables summed out by **enumeration**. There are ≤ 7 binary
  genes and 1 four-level HRD, so ≤ 512 configurations per row.
- Evidence = every observed column of that row except the target. Masked genomics are hidden. `Panel_Ordered` is
  evidence wherever it is a node.
- Predictions are clipped to [1e-6, 1 − 1e-6] before scoring.
- Unit tests, which must pass before the grid runs:
  - (i) enumeration equals brute-force summation of the full joint on a tiny BN, to 1e-12;
  - (ii) EM recovers known CPTs from simulated data with 40% MCAR holes, with max |Δθ| < 0.03 at n = 20,000.

**BN methods.**
- **BN-G1**: G1 with the `Panel_Ordered` node. This is the **primary method**.
- **BN-G2**: G2 with the `Panel_Ordered` node.
- **BN-G3**: G3 with latent U (stretch).
- **B3 `bn_no_indicator`**: G1 with the `Panel_Ordered` node and its edges removed. `Treatment` loses that parent.
  Missingness is then treated as ignorable (MAR). B3 isolates the value of the indicator node.

### 1.4 Baselines (as the brief defines them)

The B1 and B2 features follow the brief's baselines. They are matched in capacity to the BN's logistic `Response`
CPD, so the comparison isolates how missing values are handled rather than functional form:
- numeric `Age`, `Diagnosis_Year`, `Hemoglobin`, `HRD_Score` (standardised on training rows);
- binary columns as 0/1;
- one-hot `HPV_Genotype`, `Histology`, `FIGO_Stage` and `Treatment`;
- `Treatment` × every other feature;
- `Panel_Ordered` is **not** a feature;
- logistic regression with L2, sklearn `C = 1.0`, lbfgs.

- **B1 `mean_impute`**: all training rows. Masked genomic cells are filled with training-row means of the observed
  values, both in training and at test time. No missingness indicator.
- **B2 `complete_case`**: the same model trained only on training rows with `Panel_Ordered == 1`. At test time,
  masked cells are filled with the training means (from the complete cases), so every patient gets a prediction.
- **E2 baseline `routine_logit_cc`**: a logistic model of the genomic target on all non-genomic observed columns
  except `Panel_Ordered`, with main effects only. That is `Age`, `Diagnosis_Year`, `HPV_Genotype`,
  `HPV_Integration`, `Histology`, `Hemoglobin`, `FIGO_Stage`, `Treatment` and `Response`. It is fit on training rows
  with `Panel_Ordered == 1`, with L2, `C = 1.0`. It assumes MAR.

**References:**
- (not a contender) **`bn_g1_complete`**: BN-G1 fit on the training rows of `full_oracle.csv`, observed columns only,
  with no masking. Its test predictions use complete evidence. It measures the cost of discretisation and of G1
  misspecification.
- The cxsim oracle ceilings (a), (b), (c) from `validation.json`.

### 1.5 Endpoints and metrics

- **E1 (primary endpoint): P(Response = 1).** Scored on the test rows against observed `Response`.
- **E2 (key secondary endpoint): masked genomic status.** Scored on test rows with `Panel_Ordered == 0`. Targets:
  - E2a: P(HRD_Score ≥ 42);
  - E2b: P(BRCA1_2 = 1).

  Both are scored against `full_oracle.csv`. E2a is the E2 decision endpoint; E2b is reported with the same rule as
  exploratory. BN methods predict these by exact marginalisation with the rest of the row as evidence, including
  `Treatment` and `Response`.
- **Metrics:**
  - ECE via `cxsim.stats.ece` (10 equal-width bins), AUROC via `cxsim.stats.auroc`, Brier score;
  - calibration slope b from `logit P(y) = a + b·logit(p)`, and calibration intercept a′ from
    `logit P(y) = a′ + offset(logit(p))`;
  - for E2, also mean(p) − prevalence;
  - **excess ECE** = ECE(model) − ECE(reference) on the same rows. For E1 the reference is the Bayes-optimal
    `p_Response`. For E2 there is no Bayes-optimal probability, so the reference is the calibrated-null floor: the
    mean ECE of the model's own p against y* ~ Bernoulli(p), over 200 draws with a fixed RNG.
- **Subgroups:** all test rows, `Panel_Ordered == 0` (where the claim lives), `Panel_Ordered == 1`.
- **Aggregation:** every number is the mean ± SD over the 10 seeds of a grid cell, never a single draw.

---

## 2. Primary comparison

- **Methods:** BN-G1 (with indicator) vs B1 and vs B2, as two separate comparisons.
- **Endpoint:** E1, ECE on `Panel_Ordered == 0` test rows.
- **Cells:** N = 4,000, `effect_scale = 1.0`, mode ∈ {MCAR, MAR, MNAR} × rate ∈ {0.3, 0.5}. That makes 6 cells,
  each with 10 seeds.

E2 decision test: BN-G1 vs `routine_logit_cc`, E2a ECE, on the same 6 cells.

## 3. Decision rule

For each cell, per baseline B ∈ {B1, B2} (E1) or B = `routine_logit_cc` (E2a). ECE is the raw 10-bin ECE on the
primary subgroup, and seeds s = 1..10.

1. **Not testable** (checked first): the mean over seeds of B's excess ECE is < 1 SD (across seeds) of B's excess ECE.
   In that case the baseline's miscalibration is indistinguishable from the finite-sample noise floor, and no method
   can show a 30% reduction.
2. **R** = (mean_s ECE_B − mean_s ECE_BN) / mean_s ECE_B, a ratio of seed means. The mean of the per-seed ratios is
   also reported, but not used for the decision.
3. **p** comes from a two-sided Wilcoxon signed-rank test on the 10 paired per-seed differences ECE_B − ECE_BN
   (`scipy.stats.wilcoxon`, defaults). It is Holm-corrected across the 6 cells, separately for each baseline and
   endpoint (families: E1-vs-B1, E1-vs-B2, E2a).
4. Verdict per cell:
   - **supported**: R ≥ 0.30 and p_Holm < 0.05;
   - **partially supported**: either 0.10 ≤ R < 0.30 and p_Holm < 0.05, or R ≥ 0.30 and p_Holm ≥ 0.05;
   - **not supported**: otherwise, including the case where BN-G1 is worse.
5. Overall verdict per family:
   - **not testable** if ≥ 4 of the 6 cells are not testable;
   - otherwise **supported** if every testable cell is supported, **not supported** if every testable cell is not
     supported, and **mixed** otherwise. Mixed is reported with the per-cell list.
6. **Headline claim verdict on E1** = the weaker of the two family verdicts (vs B1, vs B2). The brief's baseline is
   "impute **or** drop", and the claim has to hold against both readings to be supported.
   Order: supported > mixed > not supported; not testable is reported as such.

**Primary endpoint = E1.** E2a is the key secondary endpoint, with its own verdict under the same rule. If E1 is not
testable, the E2a verdict is the most informative result, but it is **not** promoted to primary.

The same R and Wilcoxon statistics on excess ECE (instead of raw ECE) are reported as a sensitivity analysis.

## 4. Secondary / exploratory analyses (no confirmatory claims)

- BN-G2 vs BN-G1 (cost of ignoring the latent confounder), and BN-G2 vs B1/B2 under the same rule.
- BN-G3 (latent U, stretch).
- B3 vs BN-G1: value of the indicator node itself.
- `bn_g1_complete`: discretisation and misspecification cost against ceiling (b).
- Subgroups `Panel_Ordered == 1` and all test rows.
- Temporal split.
- `effect_scale = 0.5`.
- N ∈ {500, 2,000}.
- E2b (BRCA1_2) and all E2 metrics other than ECE.
- MNAR identifiability (§5.2).

These analyses carry no multiplicity correction and are labelled exploratory in the report.

## 5. Expected outcome (honest prior, stated in advance)

### 5.1 E1

- I expect E1 to be **not testable or not supported** in most cells.
  - In v1, ceilings (b) and (c) differ by about 0.002 AUROC and about 0.000 ECE. The panel carries little signal for
    `Response`, so a reasonable mean-impute model should already sit near the ECE noise floor on the
    `Panel_Ordered == 0` subgroup. With roughly 600–1,000 rows in that subgroup, the noise floor is about 0.02–0.03.
- Under MCAR and MAR I expect R within ±10% (not supported or not testable). The ignorable mechanism is either
  irrelevant (MCAR) or fully explained by covariates in the model (MAR).
- Under MNAR I expect the best chance of a non-trivial R, more likely against B2 than B1. Even there, my prior is
  R < 30%. Probability that the E1 headline is "supported": ≤ 10%.
- Discretisation will probably cost BN-G1 about 0.01–0.02 AUROC against ceiling (c). It may also cost a little ECE,
  which could make BN-G1 *worse* than B1 in some cells.

### 5.2 E2

- MCAR/MAR: both BN-G1 and `routine_logit_cc` should be roughly calibrated. I expect "not supported" or "not testable",
  with a small possible BN gain from using `Treatment` and `Response` evidence more coherently.
- MNAR: `P(Panel_Ordered | BRCA1_2, …)` is **not nonparametrically identifiable**, because `BRCA1_2` is always masked
  when the panel was not ordered. Any EM estimate rests on parametric form and on the BN's assumptions. I expect:
  - every method to under-predict BRCA1_2 and HRD ≥ 42 prevalence in the `Panel_Ordered == 0` group (nonzero
    mean(p) − prevalence), BN-G1 and G2 included;
  - the EM estimate of the BRCA1_2 → Panel_Ordered effect, reported next to the truth computed from `full_oracle.csv`,
    to differ from the truth, most likely shrunk toward the MAR value.

  This is the expected finding, not a bug, and oracle values will not be used to correct it.
- Prior for the E2a verdict: not supported (about 60%), mixed (about 30%), supported (≤ 10%).

### 5.3 G1 vs G2

- I expect G2 to be at least as well calibrated as G1 on E1 and E2, with the largest gap under MNAR, where G1 also
  omits `Panel_Ordered`'s dependence on the U-proxies.
- I expect the gap to be small, less than 0.01 ECE. G1's logistic `Response` CPD already conditions on most of the
  confounded variables.

## 6. Deliverables

- `pipeline/stage1_bn/`: engine, graph builders, baselines, a runner with a process pool, and unit tests.
- `results/stage1/runs.csv`: one row per run × method × endpoint × subgroup × split.
- `results/stage1/summary.csv`: mean ± SD.
- `results/stage1/REPORT.md`: per-endpoint tables (method × mode × rate at N = 4,000 vs the ceilings), the MNAR
  identifiability finding, G1 vs G2, a verdict per §3, and deviations from this file.
