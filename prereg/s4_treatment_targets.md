# S4 pre-registration: treatment effects and confounding reversals on benchmark v2

Status: **written before any S4 estimator was fitted or any S4 metric was computed.** Frozen at the commit that adds
this file. Its SHA-256 is in `prereg/PREREG_HASHES.txt`. Results are judged against this file. Later changes are
reported under "Deviations" in `results/s4_treatment/REPORT.md`.

Primary clinical endpoint of the programme (decided 2026-11-30): 3-month complete response after CCRT (`Response`).
S4 is the **key secondary** endpoint: the effect of adding PARPi or ICI to CCRT on that response.

---

## 1. Claim under test

Brief §3, "Treatment-effect validity": target-trial emulation plus explicit hidden-confounder (↔) edges "eliminates
confounding reversals". A **confounding reversal** is an estimate whose sign is opposite to the true effect.

In cxsim v2 the naive add-on-versus-CCRT difference is reversed by construction: sicker patients, and patients with
poorer access, are steered to add-ons.

## 2. Identification (settled before any fit)

Checked on `gt_directed.csv`, `gt_bidirected.csv` and `gt_full_dag.csv` of the v2 runs:

- In **every** missingness mode (MCAR, MAR, MNAR) the ADMG has both `Treatment → Response` and
  `Treatment ↔ Response`, through the latent `U_access`. This is a **bow arc**.
- So P(Response | do(Treatment)) is **not identifiable** from the observed distribution (Tian & Pearl 2002; Shpitser
  & Pearl 2006), not even within the era-eligible population (`U_access` ⊥ `Diagnosis_Year`).
- No adjustment set, BN on observed nodes or nonparametric method can guarantee the correct sign. Estimators can only
  reduce the bias by:
  - **proxy adjustment**: `U_access` has observed children (`Hemoglobin`, `Tumor_Size_cm`, `FIGO_Stage`, the three
    delivery nodes, and under MNAR the two test indicators);
  - **parametric latent modelling**: a BN with a latent `U`, identified only through its parametric form.
- **Proximal causal inference** needs a treatment-side proxy Z (a child of U that affects Response only through
  Treatment) and an outcome-side proxy W (a child of U not affected by Treatment).
  - W = `Hemoglobin` qualifies in every mode.
  - A valid Z exists **only under MNAR**: `PDL1_Ordered`, whose parents are `U_access` and `Diagnosis_Year` and whose
    only child is `Treatment`.
  - `Panel_Ordered` fails, because its parent `BRCA1_2` reaches `Response` through `HRD_Score`, which is masked.
  - Under MCAR and MAR the test indicators do not depend on U, so there is no Z.
  - Even under MNAR, Z is binary while U is continuous, so the completeness condition fails and any proximal estimate
    rests on a parametric (linear) bridge. Proximal inference is therefore **exploratory** (§4.4).

The report states this plainly: in cxsim the claim cannot hold *by guarantee*. S4 measures whether the pipeline gets
the sign right in practice, and at what cost.

## 3. Data

- **Benchmark:** v2 (`SimConfigV2`). Every run is checked for `benchmark_version == "v2"` and
  `default_config_hash == "22b5f79b11711df6"`. `cxsim/` is not modified by S4.
- **Primary grid:** N = 4,000; MCAR/MAR/MNAR × missing rate 0.3/0.5; `effect_scale` ∈ {1.0, 0.5}; seeds 1–30.
  That is 12 cells × 30 seeds = **360 runs**.
  - es 1.0, seeds 1–10: `runs/suite_v2/`. Seeds 11–30: `runs/suite_v2_ext/`. Both already exist.
  - es 0.5, seeds 1–10: `runs/suite_v2/`. Seeds 11–30 are generated before any fit with
    `python -m cxsim suite --version v2 --out runs/suite_v2_ext_es05 --seeds 20 --seed-start 11 --ns 4000 --effect-scales 0.5 --no-faithfulness`.
- **Large-sample arm (secondary):** N = 20,000; MAR and MNAR at rate 0.3; es ∈ {1.0, 0.5}; seeds 1–10 (40 runs).
  Generated with
  `python -m cxsim suite --version v2 --out runs/suite_v2_n20k --seeds 10 --ns 20000 --modes MAR MNAR --rates 0.3 --effect-scales 1.0 0.5 --no-faithfulness`.
  At N = 4,000 sampling noise is comparable to the true effects (§3.1). At N = 20,000 it is about 2.2× smaller, so
  this arm separates **bias** (the reversal) from **noise**.

### 3.1 What was looked at before writing this file

Only ground truth and the naive contrast, both of which the benchmark itself publishes (README v2 trade-offs). No
adjusted estimator was fitted. The figures are from N = 4,000, era-eligible patients, mean (SD) over seeds; es 1.0
uses 180 runs and es 0.5 uses 60 runs:

| | PARPi es 1.0 | PARPi es 0.5 | ICI es 1.0 | ICI es 0.5 |
|---|---|---|---|---|
| eligible patients (diagnosis year ≥ 2018 / ≥ 2021) | 2,148 | 2,141 | 1,117 | 1,112 |
| treated with the add-on | 253 | 256 | 89 | 91 |
| true ATE (risk difference) | +0.019 (0.001) | +0.013 (0.000) | +0.064 (0.002) | +0.045 (0.001) |
| true ATT | +0.056 | +0.025 | +0.102 | +0.056 |
| true CATE, modifier positive (HRD ≥ 42 / CPS ≥ 1) | +0.109 | +0.075 | +0.072 | +0.051 |
| true CATE, modifier negative | 0.000 | 0.000 | +0.014 | +0.010 |
| naive difference | −0.265 (0.033) | −0.086 (0.037) | −0.273 (0.046) | −0.049 (0.042) |
| seeds with a reversed naive sign | 100% | 100% | 100% | 95% |
| SE of a difference in means (noise yardstick) | 0.029 | 0.029 | 0.047 | 0.047 |
| share of treated patients whose modifier test was done | 69% | 66% | 62% | 57% |

**Consequence for the decision rule.** Even an *unbiased* estimator with difference-in-means precision gets the sign
right in only about 75% (PARPi, es 1.0) to 83–91% (ICI) of seeds. The execution plan's draft rule, "correct sign in
≥ 95% of seeds", is therefore mostly a test of noise, not of confounding. The primary rule (§6) instead tests the
**systematic** sign, the mean over seeds, which is what a confounding reversal is. It also gates each cell on an
oracle estimator that knows `U_access`. The ≥ 95% rule is still reported (E1b), with no verdict weight.

## 4. Target-trial emulation and estimands

### 4.1 Target trial (emulated identically for every method)

- **Eligibility:** FIGO 2018 IB3–IVA (all cxsim rows), CCRT intent, diagnosed in the add-on's era: year ≥ 2018 for
  the PARPi comparison and year ≥ 2021 for the ICI comparison. Patients diagnosed before the era are excluded, because
  the add-on had probability exactly 0 for them (a structural positivity violation, not a modelling choice).
- **Time zero:** Day 1 of chemoradiation, which is when cxsim assigns treatment. There is no immortal-time window.
- **Arms:** CCRT+PARPi vs CCRT, and CCRT+ICI vs CCRT. Treatment is modelled as 3-level. Patients on the third arm stay
  in the target population and are standardised over, not dropped.
- **Outcome:** `Response` (3-month complete response).
- **Baseline covariates X** (available at time zero):
  - `Age`, `Diagnosis_Year`, `HPV_Genotype`, `HPV_Integration`, `Histology`, `p16_IHC`, `Hemoglobin`,
    `Tumor_Size_cm`, `Node_Status`, `FIGO_Stage`, log `SCC_Ag`, log `CA125`;
  - the test indicators `Panel_Ordered` and `PDL1_Ordered`;
  - the **masked** genomic columns (`PIK3CA`, `TP53`, `BRCA1_2`, `ATM`, `RAD51C`, `PALB2`, `KMT2D_decoy`,
    `HRD_Score`) and `PD_L1_CPS`.
- **Not adjusted for** in the regression and weighting estimators: the delivery nodes (`Brachytherapy`,
  `Cisplatin_Cycles`, `OTT_over_56d`). They happen after time zero. In cxsim they do not depend on Treatment, but in
  real data they can (add-on toxicity), so a target-trial analysis must not condition on them. The BNs contain them as
  graph nodes, and §4.3 explains why that does not change the BN estimand.

### 4.2 Estimands, scored against `potential_outcomes.csv`

For arm a ∈ {PARPi, ICI} and the era-eligible rows E_a:

- **θ_a (primary):** the sample ATE, mean over E_a of (`p_Y_do_a` − `p_Y_do_CCRT`). This is the conditional-on-sample
  truth. Its SD over seeds is ≤ 0.002 (§3.1).
- **ATT_a:** the same mean, over E_a rows that received arm a.
- **CATE_a+ and CATE_a−:** the mean over E_a within the **true** modifier strata, scored with `full_oracle.csv`.
  - PARPi: `HRD_Score` ≥ 42 vs < 42. Under `parpi_benefit_rule = "hrd"` (the v2 default) these are exactly the
    benefit strata.
  - ICI: `PD_L1_CPS` ≥ 1 (CPS bands 1 and 2) vs CPS < 1.
- **θ_a^trim:** the ATE in the overlap population {i ∈ E_a : 0.1 ≤ ê_a(x_i) ≤ 0.9}, a Crump-type trimming. Here ê is
  the method's own fitted propensity, and the truth is computed on the same rows. This is a secondary estimand.

### 4.3 Methods

All BN methods use the S1b engine (`pipeline/s1b_v2`) unchanged: the discretisation of S1b §2, EM with exact
enumeration of masked cells, both test-ordered indicator nodes, and 5 restarts. They are fitted on **all** rows of the
run, because `Diagnosis_Year` is a node. The do-quantity is P(Response = 1 | do(Treatment = a), v_nd,i) for each
eligible row i, computed by truncated factorisation:

- remove the Treatment CPD;
- condition on row i's observed non-descendants of Treatment (every observed node except Treatment and Response);
- average over E_a.

Delivery nodes are non-descendants of Treatment, so conditioning on them leaves the population average unchanged (law
of total expectation). The row-level contrast is a diagnostic only.

| id | method | role |
|---|---|---|
| `naive` | difference in era-eligible arm means | reference (shows the reversal) |
| **`bn_g3`** | TTE + discrete BN on the true graph **with the latent `U` node** (3 states; S1b BN-G3). The brief's "↔ edges" made operational. | **primary contender** |
| `bn_g1` | TTE + discrete BN on `gt_directed` (ignores ↔: assumes no hidden confounding) | secondary contender |
| `aipw_mi` | TTE + cross-fitted AIPW (§4.5), with multiple imputation of masked cells (§5) | secondary contender (standard epidemiology) |
| `gcomp_mi` | TTE + outcome-model g-computation, the outcome half of `aipw_mi` | secondary contender |
| `pci_mnar` | proximal 2SLS with linear bridge, Z = `PDL1_Ordered`, W = `Hemoglobin`, X as above | exploratory, MNAR cells only |
| `aipw_oracle_u` | `aipw` with **true** `U_access` added to X and no masking (`full_oracle.csv`) | ceiling; testability gate (§6.1) |
| `aipw_complete` | `aipw` with no masking (true genomic and PD-L1 values) and no U | isolates the cost of missingness (§5.4) |
| `bn_g1_complete` | `bn_g1` fitted on unmasked data | isolates the cost of missingness |

Missing-data variants of the AIPW estimator (`aipw_mind`, `aipw_cc`, `aipw_mi_delta`) are defined in §5.

**Deferred (not part of S4):**
- S2 learned graphs, which miss Treatment–Response in about 90% of runs and never contain Treatment ↔ Response; this
  is deferred to S4b after S2b;
- DeCaFlow;
- BN-G2 (an I-map is not causal).

### 4.4 Proximal estimator (`pci_mnar`, exploratory)

- Linear two-stage regression (Tchetgen Tchetgen et al. 2020).
- Stage 1: regress W on (Z, A, X).
- Stage 2: regress Y on (Ŵ, A, X), with A one-hot.
- The contrast is the A coefficient.
- SE by nonparametric bootstrap (200 resamples).
- Masked cells are handled by the same multiple imputation as `aipw_mi`.
- Run on MNAR cells only, because Z does not exist otherwise (§2). It is reported but carries no verdict.

### 4.5 AIPW / g-computation specification

- **Propensity model:** multinomial logistic regression of the 3-level Treatment on X.
  - `Diagnosis_Year` as year indicators; continuous covariates standardised; L2 penalty C = 1.0.
  - Fitted on era-eligible rows of the comparison era: ≥ 2018 for the PARPi contrast and ≥ 2021 for the ICI contrast.
  - ê is clipped to [0.01, 1] per arm for the ATE estimand.
- **Outcome model:** logistic regression of Response on X, Treatment (3-level) and the Treatment × {`HRD_Score` ≥ 42,
  `PD_L1_CPS` ≥ 1, `HPV_Integration`} interactions. These are the pre-specified modifiers.
- 5-fold cross-fitting; fold assignment seeded by the run seed.
- **SE:** influence-function SE within each imputation, combined across imputations by Rubin's rules.
- 95% Wald CI.
- `gcomp_mi` uses the same outcome model, standardised over E_a. Its SE comes from a nonparametric bootstrap
  (100 resamples, imputations nested).
- `bn_g1` CIs come from a nonparametric bootstrap (50 resamples).
- `bn_g3` has no CI: it takes about 14 minutes per fit, which makes a bootstrap infeasible. Its coverage is therefore
  not evaluated, and this is reported.

## 5. Missing data (required for the defence)

### 5.1 Missingness map (from the v2 SCM; stated, not estimated)

| column(s) | masked when | mechanism by mode | role in treatment decision | role in outcome |
|---|---|---|---|---|
| 8 genomic columns, incl. `HRD_Score`, `BRCA1_2` | `Panel_Ordered = 0` | MCAR: constant. MAR: Age, Year, FIGO. MNAR: Age, Year, **U_access**, and the **true `BRCA1_2`** (self-masking). | PARPi uses the **observed** HRD ≥ 42 | true HRD affects Response; true HR deficiency modifies the PARPi effect |
| `PD_L1_CPS` | `PDL1_Ordered = 0` | MCAR: constant. MAR: Year, FIGO. MNAR: Year, **U_access**. | ICI uses the **observed** CPS ≥ 1 | true CPS modifies the ICI effect |
| `Response`, every baseline covariate | never in cxsim | not applicable | not applicable | see §5.5 for the injected outcome-missingness arm |

Two facts the analysis relies on, and that the report will state:

1. **Treatment depends on the test result only through what clinicians saw.** It is a function of the pair
   (indicator, observed value). Adjusting for that pair blocks the treatment-side path through the true value, because
   among untested patients the true value cannot affect treatment. So the missing-indicator coding is a valid
   *propensity* specification, even under MNAR.
2. **The outcome depends on the true values.** Among untested patients, the outcome model and the CATE strata need
   the unobserved true HRD, BRCA and CPS. That is where missing-data assumptions bite:
   - under MCAR and MAR, multiple imputation conditional on X, Treatment and Response is valid;
   - under MNAR it is not, because of BRCA self-masking and U-dependent testing (§5.3).

### 5.2 Primary handling, by method

- **BNs (`bn_g1`, `bn_g3`):**
  - native EM over masked cells, with the indicator nodes in the graph;
  - this is the pipeline's own missing-data model;
  - under MNAR, G1 contains the self-masking edge `BRCA1_2 → Panel_Ordered`.

  S1b showed that this edge's CPD is **not identified**: EM converged to P(BRCA = 1 | no panel) ≈ 0.17 against a truth
  of 0.02 (`results/s1b_v2/REPORT.md`). The report checks whether this distorts the PARPi CATE, comparing `bn_g1`
  against `bn_g1_complete`.

- **AIPW / g-computation (`aipw_mi`, `gcomp_mi`, primary):** multiple imputation by chained equations.
  - m = 20 imputations, 10 cycles.
  - Logistic models for binary columns, multinomial for `PD_L1_CPS`, predictive mean matching (k = 5) for
    `HRD_Score`.
  - Imputation model predictors: all of X, Treatment, **Response**, both indicators and the delivery nodes. Delivery
    nodes are auxiliary variables only, never adjustment covariates.
  - Imputed in the full cohort, then restricted to E_a.
  - Only masked cells are imputed. Imputation seeds come from the run seed.
  - Estimates are pooled with Rubin's rules. The fraction of missing information is reported.

### 5.3 Missing-data sensitivity variants (`aipw_*`; secondary families, §6.4)

| id | handling | expected validity |
|---|---|---|
| `aipw_mind` | missing-indicator: masked cells set to 0 / reference level, plus the indicator, in both nuisance models | propensity valid in every mode (§5.1 fact 1); outcome model biased whenever the true value matters |
| `aipw_cc` | complete case: patients tested for the relevant marker only (`Panel_Ordered = 1` for PARPi, `PDL1_Ordered = 1` for ICI) | changes the population: scored against θ_a on all of E_a, so any gap counts as error, plus against θ_a on the tested subset as a diagnostic |
| `aipw_mi_delta` | **MNAR tipping point:** delta-adjusted MI. Among untested patients, the imputation logit for `BRCA1_2` is shifted by δ ∈ {0, −0.5, −1.0, −1.5, −2.0}, and the shift propagates to `HRD_Score` through the chained equations. | reports δ\*, the smallest shift at which the PARPi estimate or its CATE ordering changes. Because cxsim knows the truth, the report checks whether the plausible-δ range brackets the true shift, computed from `full_oracle.csv` as logit P(BRCA \| untested, X) − logit of the MAR-imputed P. |

### 5.4 Cost of missingness

Paired per-seed differences in absolute error are reported in every cell:

- |`aipw_mi` − θ| − |`aipw_complete` − θ|;
- |`bn_g1` − θ| − |`bn_g1_complete` − θ|.

### 5.5 Outcome-missingness arm (secondary)

Real cohorts lose patients before the 3-month assessment, but cxsim never masks `Response`. S4 adds the masking
**inside the pipeline**, leaving cxsim untouched, on the 6 es 1.0 cells with seeds 1–30.

- **MAR-outcome:** logit P(Response missing) = α + 0.6·`OTT_over_56d` − 0.3·z(`Hemoglobin`)
  + 0.4·1[FIGO ≥ IIIC1] + 0.3·1[`Age` ≥ 65].
- **MNAR-outcome:** the same, + 0.8·(1 − Response).
- α is solved per run so that 10% of outcomes are missing. The RNG seed is 10,000 + run seed.
- Handling:
  - `aipw_mi_ipcw`: the AIPW estimator on observed outcomes, weighted by inverse probability of being observed. The
    observation model is logistic on X, Treatment and the delivery nodes, which is valid for MAR-outcome.
  - `aipw_mi_y`: Response added to the MICE targets.
  - `bn_g1`: native EM treats Response as a hidden cell.
- Scored on the same θ_a and with the same E1 rule, as secondary families. MNAR-outcome is reported as a stress test
  that is *expected* to fail.

### 5.6 Diagnostics reported for every run

- Masked-cell rates by arm and era.
- Standardised mean differences after weighting, including the indicators.
- Propensity overlap: the share of E_a with ê < 0.01 and ê > 0.99.
- Number of near-positivity violations.
- Fraction of missing information.
- EM convergence.

## 6. Endpoints and decision rule

For each **family** = (method, arm a, effect scale) and each of the **6 missingness cells** at that scale, using the
per-seed estimates θ̂_s, s = 1..30:

### 6.1 E1 (primary): is the systematic reversal eliminated?

1. **Not testable** (checked first, not Holm-corrected). A cell is not testable if either:
   - the naive contrast is not reversed: one-sided Wilcoxon signed-rank test of the naive estimates < 0 gives
     p ≥ 0.05, or the mean naive estimate is ≥ 0. There is then nothing to eliminate.
   - the oracle fails: `aipw_oracle_u` does not itself pass, i.e. a one-sided Wilcoxon test of its estimates > 0 gives
     p ≥ 0.05. Even knowing U, the data cannot then show the sign.
2. **p** = one-sided Wilcoxon signed-rank test that the method's estimates are > 0
   (`scipy.stats.wilcoxon(x, alternative="greater")`). The truth is > 0 in every cell (§3.1). p is Holm-corrected
   across the 6 cells within the family.
3. **S** = share of seeds with θ̂_s > 0. **S_oracle** is the same share for `aipw_oracle_u`.
4. **Cell verdict:**
   - **supported**: mean_s θ̂ > 0, p_Holm < 0.05, and S ≥ S_oracle − 0.10;
   - **partially supported**: mean_s θ̂ > 0, but p_Holm ≥ 0.05 or S < S_oracle − 0.10;
   - **not supported**: mean_s θ̂ ≤ 0, i.e. the reversal or a null persists on average.
5. **Missing fits:** a seed counts only if both the method and `aipw_oracle_u` returned a finite estimate. A cell with
   fewer than 24 valid seeds is **not testable**. Failures are reported.

### 6.2 Family, headline and claim verdicts

- **Family verdict** (same rule as S1, S1b and S2):
  - **not testable** if ≥ 4 of the 6 cells are not testable;
  - otherwise **supported** if every testable cell is supported;
  - **not supported** if every testable cell is not supported;
  - **mixed** otherwise. Partially supported cells make a family mixed.
- **Primary families:** `bn_g3` × {PARPi, ICI} × {es 1.0, es 0.5}, i.e. 4 families.
- **Claim verdict:** the weakest of the 4 primary families, in the order supported > mixed > not supported.
  "Eliminates reversals" must hold for both add-ons and both effect sizes. Not-testable families are skipped. The
  claim is **not testable** only if all 4 are not testable.

### 6.3 E1b (reported, no verdict weight)

The execution plan's draft rule, S ≥ 0.95, reported per method and cell next to S_oracle, so that the noise ceiling
in §3.1 is visible.

### 6.4 Secondary families (same rule, no headline weight)

- `bn_g1`, `aipw_mi`, `gcomp_mi`, `aipw_mind`, `aipw_cc` (each × arm × scale).
- The §5.5 outcome-missingness variants (es 1.0 only).
- `pci_mnar` (MNAR cells only; descriptive).

Holm is applied within each family only.

### 6.5 E2: estimation quality (secondary, descriptive)

Per method, arm and cell:

- bias, mean_s(θ̂ − θ);
- RMSE;
- **bias reduction** vs naive, 1 − |bias| / |bias_naive|;
- 95% CI coverage of θ, for methods with CIs;
- the same for ATT and for θ^trim.

### 6.6 E3: effect heterogeneity (secondary)

- **PARPi:** CATE+ (HRD ≥ 42) vs CATE− (HRD < 42).
- **ICI:** CPS ≥ 1 vs CPS < 1.
- Stratum membership:
  - tested patients use their observed values;
  - untested patients use the method's posterior, i.e. MI draws or the BN posterior;
  - scoring uses the **true** strata.
- **Endpoint:** the share of seeds in which the method orders the strata correctly (CATE+ > CATE−), plus bias per
  stratum.
- **Comparator:** `aipw_cc` restricted to tested patients.
- The same not-testable gate (oracle ordering, one-sided Wilcoxon on CATE+ − CATE− > 0) and the same cell and family
  rule as §6.1–6.2. These are secondary families for `bn_g3`, `bn_g1` and `aipw_mi`.

### 6.7 Large-sample arm (secondary, descriptive)

On N = 20,000, report bias, S and mean_s θ̂ for every method. **No Holm and no verdict.**

- If `bn_g3` takes more than 3 hours per fit at this N, it is dropped from this arm and the drop is reported.
- Interpretation rule, fixed now:
  - a method whose mean estimate is ≤ 0 at N = 20,000 has a **persistent (bias-driven) reversal**;
  - a method whose mean estimate is > 0 at N = 20,000 but fails at N = 4,000 is **noise-limited**.

## 7. Software and compute

- New code goes in `pipeline/s4_treatment/`: TTE cohort builder, MICE, AIPW/g-computation, proximal 2SLS,
  outcome-missingness injector, BN do-query wrapper around `pipeline/s1b_v2`, runner, analysis and tests.
- `cxsim/` and `pipeline/s1b_v2/` are imported, not modified.
- Tests must pass before the grid runs:
  - AIPW recovers θ within 2 SE on a cxsim run with `effect_scale = 1` when given `U_access`;
  - BN do-query equals the hand-computed truncated factorisation on a 4-node toy;
  - MICE leaves observed cells untouched;
  - the outcome-masking rate hits 10% ± 0.5 pp.
- Up to 26 workers.
- Estimated cost: `bn_g3` about 14 min × 360 runs ≈ 3.3 h on 26 workers. Everything else is under 1 h.

## 8. Prior (stated before results)

- `bn_g1`, `aipw_mi`, `gcomp_mi`: adjusting for the U-proxies (FIGO, Hb, tumour size) shrinks the bias, but residual
  U-confounding is strong (`b_u_parpi` = −1.55 and `b_u_ici` = −1.75 log-odds per SD of U, against `b_u_hb` = 0.85 g/dL
  per SD for the best single proxy).
  - **PARPi** (small θ ≈ +0.01 to +0.02): not supported about 55%, mixed about 30%, supported about 15%.
  - **ICI** (θ ≈ +0.05 to +0.06): not supported about 40%, mixed about 35%, supported about 25%.
- `bn_g3` (primary): a 3-state latent U with 7–9 observed children may recover enough of U to fix the sign.
  - Claim verdict: supported about 20%, mixed about 40%, not supported about 35%, not testable about 5%.
  - The PARPi es 0.5 family is the most likely failure.
- **Missing data:**
  - `aipw_mi` ≈ `aipw_complete` under MCAR and MAR: absolute-error difference < 0.01 (about 70%).
  - Under MNAR the PARPi CATE ordering degrades for `bn_g1` (because of the unidentified self-masking CPD) more than
    for `aipw_mi` (about 60%).
  - `aipw_cc` is the worst missing-data variant for θ under MNAR (about 70%).
- **Large-sample arm:** at least one of `bn_g1` and `aipw_mi` shows a persistent reversal for ICI (about 55%).

## 9. Deliverables

`results/s4_treatment/`:
- `runs.csv` (one row per run × method × arm × estimand);
- `summary.csv`;
- `decisions_cells.csv`, `decisions_families.csv`, `headline.json`;
- `diagnostics.csv` (§5.6);
- `tipping_point.csv`;
- `REPORT.md`, with verdicts, deviations and an identification section restating §2.

The study is pushed as a branch with a PR into `main`, not merged, and pauses for review before S3 or S2b.
