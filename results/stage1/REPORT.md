# Stage 1 report: Bayesian-network inference on the true graph

**Scope.** Every BN is given the *true* graph from cxsim v1. There is no structure learning, so these results are an
upper bound for the BN approach. A pipeline that learns its graph can only do worse.

**Pre-registration.**
- `prereg/stage1_targets.md` (SHA-256 `ae2e17b3…`, commit `9923be7`);
- Amendment 1 (pre-results), `prereg/stage1_amendment1.md` (SHA-256 `14c4bb61…`, commit `d25cc66`).

Both were committed before any model was fit.

**Code and data.**
- Pipeline at commit `b67c3cc`.
- Data: cxsim benchmark v1, config hash `d7feaefda1efd552`, in `runs/suite_v1` (seeds 1–10) and `runs/suite_v1_ext`
  (seeds 11–30 for the 6 primary cells, generated with the frozen code). All 480 runs passed the version and hash
  checks. `cxsim/` was not modified.

**Run.** 480 runs × {random, temporal} splits × 10 methods, with 0 failures and 1 h 42 min on 26 workers.

**Files.** `runs.csv` (35,520 rows), `summary.csv` (mean ± SD), `decisions.csv` (every rule input and output),
`identifiability.csv`, `fit_diagnostics.csv`, and `tables.md` (every table, including the seeds 1–10 replicate and
all secondary cells).

All numbers are mean ± SD over seeds. The primary cells (N = 4,000, effect scale 1×) use n = 30 seeds; every other
cell uses n = 10.

---

## 1. Verdicts (pre-registered rule, Amendment 1)

| family | verdict | per-cell (MCAR .3, MCAR .5, MAR .3, MAR .5, MNAR .3, MNAR .5) |
|---|---|---|
| **E1 vs B1 (mean-impute)** | **not testable** | NT, NT, NT, NT, not supported, not supported |
| **E1 vs B2 (complete-case)** | **not testable** | NT, NT, NT, NT, partially supported, supported |
| **E1 headline** | **not testable** | both E1 families must be testable; neither is |
| **E2a (HRD ≥ 42) vs routine logit** | **mixed** | supported ×5, not supported (MNAR .5) |

The seeds 1–10 replicate gives the same family verdicts: not testable, not testable and mixed.

### What the rule is saying

**E1 (Response), MCAR and MAR.**
- The baselines' ECE on `Panel_Ordered = 0` rows is almost entirely finite-sample noise. R_max, the share of their
  ECE above the Bayes-optimal `p_Response`, is 0.04–0.23, below the 0.30 needed even to *allow* a 30% reduction.
- No method can show the claimed gain here, and BN-G1 doesn't. Its ECE is within ±0.002 of B1 in every cell.
- This matches the v1 ceilings: (b) and (c) differ by ≤ 0.002 AUROC.

**E1, MNAR.** These are the only testable E1 cells.
- **Against mean-imputation (B1), BN-G1 gains nothing:** R = −0.03 and +0.01.
- **Against complete-case (B2), BN-G1 gains a lot:** R = +0.28 and +0.48, both with p_Holm < 1e-6.
- The gain over B2 is real, but it reflects B2's poor handling of MNAR, not something specific to the indicator node.
  B1 matches BN-G1 without any indicator.

**E2a (P(HRD ≥ 42) without a panel).**
- BN-G1's ECE is 40–55% lower than the MAR routine logistic baseline in 5 of 6 cells (all p_Holm < 1e-4).
- It fails at MNAR 0.5: R = +0.18, p = 0.09.
- §3 explains where the gain comes from. It is narrower than "the indicator node plus marginalisation".

**My prior:**
- E1: "not testable" ≈ 60%; outcome: not testable.
- E2a: "not supported" ≈ 60%, "mixed" ≈ 30%; outcome: mixed.

The E2a result came out better than I expected.

## 2. E1: Response, N = 4,000, effect scale 1×, random split, 30 seeds

### ECE on `Panel_Ordered = 0` test rows (where the claim applies)

| method | MCAR .3 | MCAR .5 | MAR .3 | MAR .5 | MNAR .3 | MNAR .5 |
|---|---|---|---|---|---|---|
| **BN-G1** (true directed + indicator) | 0.038 ± 0.012 | 0.031 ± 0.009 | 0.037 ± 0.013 | 0.028 ± 0.008 | 0.064 ± 0.016 | 0.045 ± 0.015 |
| BN-G2 (oracle I-map) | 0.042 ± 0.014 | 0.034 ± 0.011 | 0.037 ± 0.012 | 0.031 ± 0.008 | **0.046 ± 0.013** | **0.037 ± 0.012** |
| BN-G3 (latent U, EM) | 0.040 ± 0.011 | 0.032 ± 0.009 | 0.036 ± 0.012 | 0.029 ± 0.007 | 0.049 ± 0.014 | **0.036 ± 0.013** |
| B3 (G1 without indicator) | 0.037 ± 0.011 | 0.031 ± 0.009 | 0.037 ± 0.013 | 0.029 ± 0.008 | 0.066 ± 0.017 | 0.048 ± 0.017 |
| B1 mean-impute | 0.038 ± 0.013 | 0.033 ± 0.010 | 0.035 ± 0.011 | 0.028 ± 0.008 | 0.062 ± 0.018 | 0.046 ± 0.015 |
| B2 complete-case | 0.040 ± 0.012 | 0.034 ± 0.009 | 0.039 ± 0.012 | 0.032 ± 0.010 | 0.088 ± 0.028 | 0.088 ± 0.024 |
| B1d (discretised) | 0.042 ± 0.013 | 0.033 ± 0.009 | 0.036 ± 0.013 | 0.031 ± 0.008 | 0.064 ± 0.019 | 0.049 ± 0.016 |
| B2d (discretised) | 0.045 ± 0.011 | 0.036 ± 0.010 | 0.041 ± 0.015 | 0.032 ± 0.011 | 0.096 ± 0.027 | 0.096 ± 0.025 |
| bn_g1_complete (no masking) | 0.040 ± 0.011 | 0.032 ± 0.010 | 0.037 ± 0.012 | 0.031 ± 0.009 | 0.068 ± 0.019 | 0.048 ± 0.015 |
| *Bayes-optimal `p_Response` on these rows* | *0.036 ± 0.008* | *0.027 ± 0.006* | *0.034 ± 0.007* | *0.025 ± 0.006* | *0.041 ± 0.012* | *0.030 ± 0.007* |

The Bayes-optimal row is the excess-ECE reference: ECE of the true `p_Response` on the same rows. It is the ECE noise
floor at these subgroup sizes, about 600–1,000 rows.

### All test rows, against the cxsim oracle ceilings

| | MCAR .3 | MCAR .5 | MAR .3 | MAR .5 | MNAR .3 | MNAR .5 |
|---|---|---|---|---|---|---|
| ceiling (a) Bayes with U: AUROC / ECE | 0.826 / 0.019 | 0.826 / 0.018 | 0.826 / 0.019 | 0.826 / 0.019 | 0.827 / 0.018 | 0.827 / 0.018 |
| ceiling (b) true parents, complete | 0.792 / 0.023 | 0.792 / 0.023 | 0.791 / 0.023 | 0.792 / 0.023 | 0.792 / 0.023 | 0.792 / 0.023 |
| ceiling (c) true parents, with missingness | 0.790 / 0.022 | 0.788 / 0.022 | 0.790 / 0.022 | 0.788 / 0.022 | 0.793 / 0.024 | 0.793 / 0.022 |
| **BN-G1** | 0.778 / 0.023 | 0.777 / 0.024 | 0.779 / 0.025 | 0.777 / 0.023 | 0.779 / 0.025 | 0.778 / 0.024 |
| BN-G2 | 0.776 / 0.026 | 0.775 / 0.027 | 0.776 / 0.026 | 0.774 / 0.027 | 0.779 / 0.026 | 0.779 / 0.025 |
| B1 | 0.783 / 0.024 | 0.782 / 0.025 | 0.783 / 0.024 | 0.781 / 0.024 | 0.783 / 0.024 | 0.782 / 0.024 |
| B2 | 0.781 / 0.027 | 0.776 / 0.029 | 0.781 / 0.025 | 0.777 / 0.029 | 0.779 / 0.035 | 0.774 / 0.050 |
| bn_g1_complete | 0.780 / 0.023 | 0.780 / 0.023 | 0.779 / 0.023 | 0.780 / 0.023 | 0.780 / 0.023 | 0.780 / 0.023 |

AUROC SDs ≈ 0.012–0.014 and ECE SDs ≈ 0.006–0.008. Ceiling SDs: AUROC ≈ 0.010–0.013, ECE ≈ 0.005–0.006.

**Discretisation cost.**
- `bn_g1_complete` is 0.012 AUROC below ceiling (b), and BN-G1 is 0.010–0.015 below ceiling (c).
- The same cost shows up in the logistic baselines: B1d is 0.009 AUROC below B1.
- On all rows, every BN except BN-G2 is calibrated at ceiling level (ECE 0.023–0.025 vs 0.022–0.024). B2 is not.

## 3. E2: masked genomic status, `Panel_Ordered = 0` test rows, N = 4,000, 30 seeds

### E2a: P(HRD ≥ 42) (decision endpoint). True prevalence ≈ 0.17–0.18.

| method | MCAR .3 | MCAR .5 | MAR .3 | MAR .5 | MNAR .3 | MNAR .5 |
|---|---|---|---|---|---|---|
| **BN-G1** ECE | **0.023 ± 0.013** | **0.023 ± 0.011** | **0.019 ± 0.013** | **0.021 ± 0.013** | 0.032 ± 0.016 | 0.046 ± 0.025 |
| BN-G2 ECE | 0.038 ± 0.015 | 0.035 ± 0.010 | 0.030 ± 0.013 | 0.029 ± 0.012 | 0.043 ± 0.013 | 0.041 ± 0.013 |
| BN-G3 ECE | 0.022 ± 0.013 | 0.022 ± 0.011 | 0.019 ± 0.013 | 0.019 ± 0.012 | **0.024 ± 0.012** | **0.026 ± 0.012** |
| B3 (no indicator) ECE | 0.040 ± 0.015 | 0.037 ± 0.012 | 0.031 ± 0.013 | 0.032 ± 0.014 | 0.041 ± 0.013 | 0.040 ± 0.011 |
| routine_logit_cc ECE | 0.049 ± 0.015 | 0.049 ± 0.012 | 0.041 ± 0.011 | 0.044 ± 0.012 | 0.053 ± 0.013 | 0.057 ± 0.015 |
| BN-G1 AUROC | 0.561 | 0.554 | 0.563 | 0.549 | 0.564 | 0.557 |
| routine_logit_cc AUROC | 0.533 | 0.523 | 0.529 | 0.524 | 0.528 | 0.522 |
| BN-G1 calibration slope | 0.64 | 0.53 | 0.82 | 0.57 | 0.60 | 0.51 |
| routine_logit_cc calibration slope | 0.18 | 0.13 | 0.19 | 0.14 | 0.11 | 0.08 |
| BN-G1 mean(p) − prevalence | −0.007 | −0.005 | −0.003 | −0.004 | +0.017 | +0.034 |

### Where the E2a gain comes from (exploratory interpretation)

**HRD is barely predictable without the panel.** The best AUROC is about 0.56. In that setting ECE rewards whichever
model spreads its predictions least.
- The routine logistic baseline spreads them about 5–10× too widely (calibration slope 0.08–0.19).
- BN-G1 spreads them far less (slope 0.5–0.8). It is still too spread, but its ECE is close to the
  calibrated-null floor.

**The gain needs BN-G1's tabular `Treatment` CPT** (parents Age, Year, HRD, FIGO, `Panel_Ordered`). That CPT can
represent the fact that PARPi needs both a panel and HRD ≥ 42, so for a patient without a panel, `Treatment` says
nothing about HRD. Two variants with the same graph information lose most of the gain:
- **B3** has no indicator, so it reads "received CCRT" as evidence of low HRD.
- **BN-G2** has the indicator, but its `Treatment` CPD is a main-effects logistic (pre-registered for CPTs over 5,000
  cells). That form can't represent the AND rule. Its calibration slope is 0.14–0.28.

So the E2a gain is real and pre-registered. Its mechanism is narrower than the brief's framing: it depends on the
indicator node **and** on a CPD that can represent the panel × HRD interaction in treatment assignment.

### E2b: P(BRCA1_2 = 1) (exploratory). True prevalence 0.06 (MCAR/MAR), 0.026–0.031 (MNAR).

| method | MCAR .3 | MCAR .5 | MAR .3 | MAR .5 | MNAR .3 | MNAR .5 |
|---|---|---|---|---|---|---|
| BN-G1 ECE | 0.009 ± 0.008 | 0.008 ± 0.007 | 0.009 ± 0.007 | 0.009 ± 0.007 | **0.147 ± 0.086** | **0.265 ± 0.102** |
| BN-G2 ECE | 0.009 ± 0.008 | 0.008 ± 0.007 | 0.010 ± 0.007 | 0.009 ± 0.007 | 0.025 ± 0.017 | 0.022 ± 0.016 |
| BN-G3 ECE | 0.009 ± 0.008 | 0.008 ± 0.007 | 0.009 ± 0.007 | 0.009 ± 0.007 | 0.065 ± 0.012 | 0.073 ± 0.012 |
| B3 ECE | 0.010 ± 0.008 | 0.009 ± 0.007 | 0.010 ± 0.007 | 0.009 ± 0.007 | 0.052 ± 0.009 | 0.061 ± 0.008 |
| routine_logit_cc ECE | 0.014 ± 0.008 | 0.014 ± 0.007 | 0.013 ± 0.008 | 0.013 ± 0.006 | 0.061 ± 0.012 | 0.076 ± 0.011 |

## 4. MNAR identifiability (self-masking BRCA1_2 → Panel_Ordered)

EM estimates on training rows, against the truth computed from `full_oracle.csv`. N = 4,000, 30 seeds.

| quantity | truth | BN-G1 | BN-G2 | BN-G3 | B3 (MAR) |
|---|---|---|---|---|---|
| **MNAR 0.3**: P(BRCA = 1 \| no panel) | 0.023 ± 0.007 | **0.169 ± 0.084** | 0.050 ± 0.017 | 0.087 ± 0.010 | 0.078 ± 0.006 |
| P(panel \| BRCA = 1) | 0.887 ± 0.029 | **0.546 ± 0.109** | 0.783 ± 0.060 | – | – |
| P(panel \| BRCA = 0) | 0.685 ± 0.008 | 0.720 ± 0.021 | 0.691 ± 0.007 | – | – |
| **MNAR 0.5**: P(BRCA = 1 \| no panel) | 0.030 ± 0.007 | **0.294 ± 0.099** | 0.051 ± 0.016 | 0.101 ± 0.011 | 0.092 ± 0.007 |
| P(panel \| BRCA = 1) | 0.751 ± 0.037 | **0.268 ± 0.085** | 0.647 ± 0.071 | – | – |
| P(panel \| BRCA = 0) | 0.482 ± 0.010 | 0.563 ± 0.033 | 0.487 ± 0.010 | – | – |

The P(panel | BRCA = b) rows are model-implied, averaged over training rows' other parents. Under MCAR/MAR every
method recovers P(BRCA | no panel) and P(panel | BRCA) to within 0.004. P(HRD ≥ 42 | no panel) is underestimated by
about 0.01 by BN-G1, G3 and B3, and by ≤ 0.004 by G2 (see `identifiability.csv`).

**Finding.** In BN-G1, P(Panel_Ordered | BRCA1_2, Age, Year) and P(BRCA1_2) are not identified.
- **Why the data can't pin them down.** In G1, `BRCA1_2` has no observed child that is seen when the panel wasn't
  ordered, so the observed-data likelihood is flat along a ridge.
- **What decides the estimate.** EM settles wherever the CPT prior pushes it along that ridge, which here is in the
  **wrong direction**. The Amendment 1 prior pulls each P(panel | BRCA = 1, ·) cell, which holds only a few rows,
  toward the panel's overall rate. The likelihood then makes up for it by inflating P(BRCA = 1 | no panel)
  7–10-fold.
- **Consequence.** The answer is set by the prior, not the data, and it varies a lot across seeds (SD ≈ 0.1). On
  E2b, the indicator BN is **worse than ignoring missingness altogether** (ECE 0.147/0.265 vs B3 0.052/0.061).
- **G2 is less affected.** Its MNAR graph adds `BRCA1_2 → {Treatment, Response}` and extra `Panel_Ordered` parents,
  so part of the ridge is pinned by always-observed variables. P(BRCA | no panel) is 0.05 against a truth of 0.023–0.030,
  biased but not wildly.
- **No method recovers the truth**, and none can without outside information such as a validation subsample with
  forced panels.

As pre-registered, oracle values were not used to correct this.

## 5. G1 vs G2: cost of ignoring the latent confounder

**E1 on no-panel rows under MNAR.** G1 is clearly worse than G2:
- ECE 0.064/0.045 vs 0.046/0.037; exploratory BN-G2 vs B1: R = +0.26/+0.20, p < 0.001.
- G1 is just as miscalibrated **without any missingness**: `bn_g1_complete` has ECE 0.068/0.048. So this is the
  misspecification itself, not missing-data handling.
- Under MNAR, `U_access` makes `Panel_Ordered` a proxy for access/frailty that affects Response (G2 adds
  `Panel_Ordered → Response`). G1 ignores the ↔ edges and so misses that signal.
- BN-G3 (latent U) gets most of G2's benefit (0.049/0.036).

**MCAR/MAR.** G2 is slightly *worse* than G1 on E1 ECE (+0.001–0.004) and AUROC (−0.002 to −0.003). G2's logistic CPDs for
`Treatment` and `Response` pay an estimation cost and gain nothing, because the ↔ edges there don't involve
`Panel_Ordered`.

**E2a.** G2 is worse than G1 in every mode, for the `Treatment` CPD-form reason in §3.

**Overall.** "The correct graph" helps only when the CPD family can use it. Under MNAR G2's extra edges matter. Elsewhere
the logistic CPDs they force cost more than they return.

## 6. Other exploratory results

- **B3 vs BN-G1 (value of the indicator node), E1:**
  - nil under MCAR/MAR (|R| ≤ 0.03);
  - small under MNAR (R = +0.04/+0.05, p = 0.002 and 7e-5), on no-panel rows where all BNs are miscalibrated;
  - on E2a the indicator matters (§3); on E2b under MNAR it hurts (§4).
- **B1d/B2d (discretised baselines):** BN-G1 vs B1d gives R = −0.04 to +0.09, so at equal feature resolution the BN
  and mean-imputation are equivalent on E1. B2d, like B2, fails under MNAR (BN-G1 R = +0.34/+0.52).
- **Sensitivity (R on excess ECE):** same testability (the gate is unchanged). In the testable cells the direction
  matches the primary analysis, and the BN-G1 vs B2 MNAR cells reach R = +0.52/+0.73.
- **Temporal split (Diagnosis_Year ≥ 2021 is test):**
  - every method's E1 ECE on no-panel rows rises to about 0.04–0.07;
  - under MNAR BN-G1 beats B1 (0.071/0.049 vs 0.081/0.059) and B2 (0.096/0.084);
  - under MCAR/MAR there are no differences;
  - on E2a, BN-G1, G3 and B3 (0.021–0.043) beat the routine logit (0.059–0.063); BN-G2 does too, except at
    MNAR 0.3 (0.063 vs 0.059).

  The `≥2021` year bin and the ICI arm are unseen in training, as pre-registered. This analysis is exploratory, with
  n = 10.
- **Effect scale 0.5 and N = 500/2,000** (n = 10 each):
  - same pattern: E1 differences within noise except B2/B2d under MNAR;
  - BN-G1 and BN-G3 beat the routine logit on E2a;
  - at N = 500 every E1 ECE on no-panel rows is about 0.09–0.20, dominated by noise.

## 7. Deviations, disclosures and implementation notes

1. **Bookkeeping bug, repaired with an exact, verified reconstruction. No metric changed.** In the first analysis pass,
   each metrics dict's `n` (rows scored) overwrote the cohort's `n` in `runs.csv`, so every N filter returned nothing.
   That briefly produced "not testable" from empty data. I caught it before interpreting anything.
   - **Repair.** The runner writes each run's 74 rows contiguously. For each 480-row block, cohort N was recovered as
     the unique N ∈ {500, 2,000, 4,000} for which `sum(default_rng(seed+7919).random(N) < 0.5)` equals that block's
     random-split test size. Every block matched exactly one N, and the grid counts came out right.
   - **Files.** The original file is kept as `runs_raw.csv`. The scoring code now emits `n_eval`.
2. **BN-G3 (stretch) convergence.** G3 was run on every cell, with 5 random restarts and the best log-likelihood kept.
   **25% (random split) and 57% (temporal) of G3 fits hit the pre-registered 200-iteration cap** without meeting the
   1e-6 per-row tolerance. G3 numbers are therefore from EM that hasn't fully converged. They're exploratory and
   should be read that way.
3. **Logistic CPDs used (rule: CPT > 5,000 cells):**
   - G1, B3 and G3: `Response`;
   - G2: `Treatment` and `Response`, plus `Panel_Ordered` under MNAR.

   No other changes from the pre-registration.
4. **CPT prior (Amendment 1, A1.4).** Dirichlet α_k = 2·m̂_k per parent configuration, where m̂ is the child's
   observed training marginal with +0.5 per state. This prior is what decides the non-identified MNAR direction (§4).
   A different prior would move that estimate, which is the point of the finding, not a fix for it.
5. **EM diagnostics.** BN-G1 averages 28 iterations, G2 12 and B3 13, with none at the cap. Unit tests:
   - enumeration = brute force to 1e-12, with and without a logistic CPD;
   - observed-data log-likelihood = brute force;
   - EM recovers CPTs and a logistic CPD under 40% MCAR holes, max error < 0.03;
   - the decision rule, Holm (checked against statsmodels) and the cut-points are also tested.

   `pipeline/stage1_bn/tests`, 15 passing.
6. **G2 parent sets** are identical across seeds and N within a mode, as the pre-registration expected. Extra edges
   relative to G1:
   - all modes: `Hemoglobin→FIGO_Stage`, `{HPV_Genotype, Histology, Hemoglobin}→Treatment`,
     `{Diagnosis_Year, HPV_Genotype, Panel_Ordered}→Response`;
   - MNAR also: `{FIGO_Stage, HPV_Genotype, Hemoglobin, Histology}→Panel_Ordered`, `BRCA1_2→{Treatment, Response}`.

## 8. Bottom line for the brief's claim

> "30–50% lower calibration error when 30–50% of genomic tests are missing"

- **On the risk prediction itself (E1, primary): not testable, and no sign of the effect.**
  - With the true graph, an indicator BN is calibrated about as well as mean-imputation in every cell.
  - Under MCAR/MAR there is no miscalibration left to remove.
  - Under MNAR the remaining miscalibration comes from the latent confounder and is just as present without any
    missingness.
  - The 30–50% figure is reproduced only against **complete-case** analysis under MNAR (R = 0.28/0.48). That
    reflects complete-case analysis being a poor baseline rather than anything special about the BN.
- **On estimating unmeasured genomic status (E2a): mixed, mostly supported.**
  - ECE is 40–55% lower than a MAR routine-variable model in 5/6 cells.
  - The gain depends on a CPD that can represent the panel × biomarker rule behind treatment assignment, and it
    disappears under MNAR at 50% missingness.
- **Caveat for any MNAR deployment:** self-masking is not identifiable. With the indicator node, EM produced
  confident, *badly* wrong BRCA1_2 risk estimates (7–10× too high), worse than ignoring missingness. Any MNAR
  deployment needs outside information about the panel-ordering mechanism.
