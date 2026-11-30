# S1b report: Stage 1 replication on benchmark v2 (BN inference on the true graph)

**Scope.** Same question as Stage 1, on cxsim **benchmark v2**:
- v2 has 28 observed nodes: FIGO 2018, SCC-Ag, nodes, size, PD-L1 with its own test-ordered indicator, p16,
  CA-125 and treatment delivery.
- Every BN is given the **true** graph, so these results are an upper bound for the BN approach.

**Pre-registration.** `prereg/s1b_v2_targets.md` (SHA-256 `238608ab…`, commit `7988d7a`), committed before any
fit. It inherits `prereg/stage1_targets.md` and Amendment 1 unchanged.

**Code and data.**
- Pipeline `pipeline/s1b_v2/` at commit `62b9a9e`. It reuses the Stage 1 engine and decision-rule functions
  verbatim.
- Data: `runs/suite_v2` (seeds 1–10) and `runs/suite_v2_ext` (seeds 11–30, the 6 primary cells). Every run passed
  the version check (`v2`) and the hash check (`22b5f79b11711df6`).

**Run.**
- 480 runs × {random, temporal} × 11 methods on 26 workers, 1 h 49 min.
- **1 failure** (deviation D1).
- BN-G3 (latent U) ran on the primary cells, seeds 1–10, as pre-registered.

**Files** in `results/s1b_v2/`: `runs.csv`, `summary.csv`, `decisions.csv`, `identifiability.csv`,
`fit_diagnostics.csv`, `tables.md` (every table), `runner.log`.

Primary endpoint: 3-month complete response (`Response`). Numbers are mean ± SD over seeds: n = 30 in the primary
cells (N = 4,000, effect scale 1×), n = 10 elsewhere.

---

## 1. Verdicts (pre-registered rule)

| family | v2 verdict (30 seeds) | per cell (MCAR .3, MCAR .5, MAR .3, MAR .5, MNAR .3, MNAR .5) | v1 (Stage 1) |
|---|---|---|---|
| **E1 vs B1 (mean-impute)** | **not testable** | NT, NT, NT, NT, not supported, not supported | not testable |
| **E1 vs B2 (complete-case)** | **not testable** | NT, NT, NT, NT, partially supported, supported | not testable |
| **E1 headline** | **not testable** | — | not testable |
| **E2a HRD ≥ 42 vs routine logit** | **mixed** | partial, supported, supported, supported, partial, partial | mixed (5 supported, 1 not) |

**Replicate (seeds 1–10, no confirmatory weight).** E1 headline **not supported** (vs B1 not supported, vs B2
mixed); E2a mixed. With 10 seeds, two more E1 cells clear the testability gate by chance. The 30-seed primary
analysis governs.

**Against my stated prior.** E1 came out not testable, the outcome I had put at about 65%. E2a came out mixed, at
about 45%.

### What this says

**E1, response calibration: the brief's 30–50% claim can't be shown, again.**
- In MCAR and MAR, the baselines already sit within noise of the Bayes-optimal calibration on untested patients.
  R_max is 0.07–0.30, so there is no room for a 30% gain.
- **MNAR vs mean-impute (B1):** BN-G1 gains nothing (R = −0.03, +0.06).
- **MNAR vs complete-case (B2):** large gains, R = +0.24 and +0.45, p_Holm < 1e-7.
  - As in v1, this reflects how badly complete-case analysis does under MNAR rather than the BN.
  - Against the strict complete case (both tests done, B2s, exploratory) the BN gains 24–65% in **every** cell,
    because B2s throws most patients away.

**E2a, estimating HRD ≥ 42 without a panel: real gains, but smaller than v1, and not from the indicator nodes.**
- BN-G1's ECE is 23–40% lower than the MAR routine-variable model, p_Holm ≤ 0.001 in all 6 cells.
- Only 3 cells reach the 30% bar (MCAR .5, MAR .3, MAR .5). The MNAR cells reach 23–24%.
- Unlike v1, no cell fails outright.
- **The indicator nodes are not the source of the gain.**
  - B3, the same BN with both indicators removed, is the best-calibrated E2a method in every cell (ECE 0.026–0.032
    vs BN-G1 0.030–0.042).
  - The gain over the routine logit therefore comes from exact marginalisation over the joint model, using
    `Treatment`, `Response` and the HRD-dependent PARPi rule as evidence.
  - It does **not** come from the "was this test ordered?" nodes that the brief credits.

**E2c (new, exploratory), PD-L1 CPS ≥ 1 without a test:** BN-G1's ECE is 34–37% lower than the routine logit in
all 6 cells (all p < 1e-4).

## 2. E1, N = 4,000, effect scale 1×, random split, 30 seeds

ECE on `Panel_Ordered = 0` test rows:

| method | MCAR .3 | MCAR .5 | MAR .3 | MAR .5 | MNAR .3 | MNAR .5 |
|---|---|---|---|---|---|---|
| **BN-G1** (true directed + both indicators) | 0.041 ± 0.014 | 0.034 ± 0.010 | 0.041 ± 0.013 | 0.032 ± 0.009 | 0.063 ± 0.016 | 0.047 ± 0.014 |
| BN-G2 (oracle I-map) | 0.044 ± 0.015 | 0.036 ± 0.009 | 0.040 ± 0.012 | 0.033 ± 0.010 | **0.047 ± 0.013** | **0.038 ± 0.013** |
| BN-G3 (latent U, seeds 1–10) | 0.047 ± 0.017 | 0.041 ± 0.009 | 0.044 ± 0.015 | 0.038 ± 0.009 | 0.049 ± 0.012 | 0.045 ± 0.013 |
| B3 (G1 without indicators) | 0.041 ± 0.015 | 0.035 ± 0.011 | 0.040 ± 0.013 | 0.031 ± 0.009 | 0.064 ± 0.017 | 0.048 ± 0.014 |
| B1 mean-impute | 0.041 ± 0.012 | 0.034 ± 0.010 | 0.038 ± 0.012 | 0.031 ± 0.009 | 0.061 ± 0.019 | 0.050 ± 0.015 |
| B2 complete case (panel) | 0.043 ± 0.014 | 0.037 ± 0.013 | 0.037 ± 0.009 | 0.034 ± 0.011 | 0.083 ± 0.017 | 0.086 ± 0.019 |
| B2s complete case (both tests) | 0.054 ± 0.017 | 0.055 ± 0.016 | 0.056 ± 0.016 | 0.064 ± 0.025 | 0.123 ± 0.038 | 0.136 ± 0.034 |
| B1d / B2d (discretised) | 0.042 / 0.044 | 0.035 / 0.041 | 0.040 / 0.044 | 0.036 / 0.036 | 0.067 / 0.089 | 0.052 / 0.092 |
| bn_g1_complete (no masking) | 0.041 ± 0.013 | 0.034 ± 0.009 | 0.041 ± 0.013 | 0.032 ± 0.009 | 0.062 ± 0.015 | 0.049 ± 0.014 |
| *Bayes-optimal `p_Response` on these rows* | *0.036* | *0.026* | *0.034* | *0.026* | *0.039* | *0.029* |

**AUROC (all test rows)** is 0.81–0.82 for every method: BN-G1 0.813–0.814, B1 0.817–0.819, BN-G1 on complete
data 0.814–0.817. The panel and PD-L1 add essentially nothing to response discrimination, which is why E1 is not
testable.

**G1 vs G2.** Under MNAR, the oracle I-map is better calibrated than the true directed graph (0.047/0.038 vs
0.063/0.047), as in v1. G1 omits the dependence induced by the latent confounder.

**Value of the indicators** (BN-G1 vs B3, exploratory): |R| ≤ 0.03, p ≥ 0.06 in every cell. On E1 the indicators
change nothing.

## 3. E2 endpoints, `Panel_Ordered = 0` (E2a/b) or `PDL1_Ordered = 0` (E2c) test rows

| ECE | MCAR .3 | MCAR .5 | MAR .3 | MAR .5 | MNAR .3 | MNAR .5 |
|---|---|---|---|---|---|---|
| **E2a HRD ≥ 42**: BN-G1 | 0.039 ± 0.015 | 0.037 ± 0.014 | 0.030 ± 0.013 | 0.031 ± 0.013 | 0.042 ± 0.013 | 0.042 ± 0.012 |
| E2a: B3 (no indicators) | **0.032** | **0.027** | **0.026** | **0.027** | **0.029** | **0.027** |
| E2a: routine logit | 0.052 ± 0.016 | 0.055 ± 0.017 | 0.048 ± 0.014 | 0.052 ± 0.018 | 0.055 ± 0.017 | 0.056 ± 0.017 |
| **E2b BRCA1_2**: BN-G1 | 0.010 | 0.010 | 0.009 | 0.008 | **0.149 ± 0.043** | **0.181 ± 0.043** |
| E2b: BN-G2 | 0.011 | 0.010 | 0.010 | 0.008 | 0.025 | 0.023 |
| E2b: B3 | 0.011 | 0.010 | 0.009 | 0.008 | 0.055 | 0.064 |
| E2b: routine logit | 0.019 | 0.019 | 0.018 | 0.020 | 0.068 | 0.082 |
| **E2c PD-L1 CPS ≥ 1**: BN-G1 vs routine logit | 0.029 vs 0.043 | 0.029 vs 0.044 | 0.030 vs 0.046 | 0.030 vs 0.047 | 0.029 vs 0.046 | 0.029 vs 0.046 |

## 4. MNAR self-masking (BRCA1_2 → Panel_Ordered): the v1 failure replicates

EM estimates on training rows, against the truth from `full_oracle.csv` (N = 4,000, 30 seeds):

| quantity | truth | BN-G1 | BN-G2 | BN-G3 | B3 (MAR) |
|---|---|---|---|---|---|
| **MNAR 0.3**: P(BRCA = 1 \| no panel) | 0.023 ± 0.007 | **0.173 ± 0.044** | 0.048 ± 0.020 | 0.091 ± 0.012 | 0.080 ± 0.006 |
| P(panel \| BRCA = 1) | 0.891 ± 0.033 | **0.533 ± 0.060** | 0.799 ± 0.060 | – | – |
| **MNAR 0.5**: P(BRCA = 1 \| no panel) | 0.032 ± 0.006 | **0.211 ± 0.042** | 0.049 ± 0.021 | 0.110 ± 0.011 | 0.093 ± 0.008 |
| P(panel \| BRCA = 1) | 0.747 ± 0.047 | **0.321 ± 0.043** | 0.665 ± 0.082 | – | – |

- As in v1, P(Panel_Ordered | BRCA1_2, ·) is not identified in G1. EM is pulled the wrong way along the flat
  likelihood ridge: it concludes that carriers are *less* likely to be tested, when they are more likely.
- It then over-predicts BRCA carriage among untested patients 6–8-fold (E2b ECE 0.15–0.18), which is worse than
  ignoring missingness (B3 0.06).
- G2 is much less affected, because always-observed variables pin part of the ridge.
- v2's extra clinical columns do not fix this. The **v1 caveat stands for Fudan**: an indicator-node BN under
  self-masking MNAR can give confident, badly wrong genomic risk estimates unless outside information on the
  ordering mechanism is supplied, such as a forced-panel validation subsample.

## 5. Deviations and clarifications

- **D1, one failed run (secondary cell).** `suite_v2/v2_fudan_n500_MNAR_r0.50_es1_seed7` failed.
  - In that run's temporal split, the strict complete-case baseline B2s had training rows with a single `Response`
    class, and the logistic fit raised an error. That aborted the whole run.
  - The cell N = 500 / MNAR 0.5 therefore has 9 seeds instead of 10. Primary cells are unaffected.
  - It was not re-run: guarding B2s would change pre-registered code after results were seen.
- **C1, a wrong statement in the prereg.** §1 says the extension suite "also generates seeds 11–30 for the other
  cells at N = 4,000". It doesn't: the command builds exactly the 6 primary cells (120 runs). No data were
  excluded because of this.
- No other deviations. Discretisation, methods, baselines, endpoints and the decision rule are as pre-registered.

## 6. Bottom line for the brief

- **"30–50% lower calibration error when genomic tests are missing": not shown on v1 or v2.**
  - For the response prediction a tumour board would use, the simple mean-impute model is already calibrated as
    well as the data allow.
  - The claimed gain appears only against complete-case analysis under MNAR, which is a weak baseline.
- **Where the BN does help:** estimating the *missing biomarker itself* (HRD ≥ 42, PD-L1 CPS ≥ 1) for untested
  patients, with 23–40% lower calibration error than a routine-variable model.
- **That gain comes from exact marginalisation in the joint model, not from the "was this test ordered?" nodes.**
  The brief's mechanism should be re-worded accordingly.
- **Risk to flag before Fudan:** self-masking MNAR on BRCA1/2 (§4).
