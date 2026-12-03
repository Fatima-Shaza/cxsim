# S4 report: treatment effects and confounding reversals on benchmark v2

Pre-registration: `prereg/s4_treatment_targets.md`, frozen at commit b28140a. SHA-256
`08cfd001b12c9dda4b65c30f3073b56f74ab6cc1ab7afab64c11c100e06cd9fc`, checked before any fit. Every departure from it is
listed under [Deviations](#deviations).

Code: `pipeline/s4_treatment/` (cxsim/ and pipeline/s1b_v2/ are imported unchanged). Tests: 5/5 passed before the grid.
Outputs: `runs.csv`, `summary.csv`, `decisions_cells.csv`, `decisions_families.csv`, `headline.json`,
`diagnostics.csv`, `tipping_point.csv`, plus `cost_of_missingness.csv` and `large_sample.csv`. Numbers in this report are
from those files; `python -m pipeline.s4_treatment.digest` prints every table quoted here.

---

## 1. Verdicts

**Claim (brief §3):** target-trial emulation + explicit hidden-confounder edges "eliminates confounding reversals".

**Claim verdict: MIXED.** The rule (§6.2) is the weakest of the 4 primary `bn_g3` families, skipping not-testable
families. Both PARPi families are not testable, so the verdict rests on the two ICI families, both mixed.

| primary family (`bn_g3`, E1 on θ) | verdict | testable cells | cell verdicts (MCAR .3, MCAR .5, MAR .3, MAR .5, MNAR .3, MNAR .5) |
|---|---|---|---|
| PARPi, es 1.0 | **not testable** | 2 / 6 | NT, not supp., NT, not supp., NT, NT |
| PARPi, es 0.5 | **not testable** | 2 / 6 | NT, NT, not supp., not supp., NT, NT |
| ICI, es 1.0 | **mixed** | 6 / 6 | supp., supp., supp., partial, supp., supp. |
| ICI, es 0.5 | **mixed** | 6 / 6 | not supp., not supp., partial, not supp., partial, partial |

NT = not testable; partial = partially supported (mean > 0 but p_Holm ≥ 0.05 or S < S_oracle − 0.10).

What this means in one paragraph. `bn_g3` (the BN on the true graph with a latent U node) is the only method in S4 that
turns the reversed naive contrast into a **positive** mean estimate in most cells, and at ICI es 1.0 it does so with
strong evidence in 5 of 6 cells. It never does so with strong evidence at ICI es 0.5, and the PARPi comparison could
not be judged at all: there the effect (θ ≈ +0.013 to +0.019) is so small that even the oracle estimator that knows
U gets the sign right in only 57–63% of seeds, which fails the pre-registered testability gate in 8 of 12 cells. In
the 4 PARPi cells that were testable, `bn_g3`'s mean estimate was still ≤ 0 (not supported).

### 1.1 Secondary families (same rule, no headline weight)

| method | PARPi es 1.0 | PARPi es 0.5 | ICI es 1.0 | ICI es 0.5 |
|---|---|---|---|---|
| `bn_g1` (true DAG, no ↔) | not testable | not testable | not supported | mixed |
| `aipw_mi` | not testable | not testable | not supported | not supported |
| `gcomp_mi` | not testable | not testable | not supported | not supported |
| `aipw_mind` | not testable | not testable | not supported | not supported |
| `aipw_cc` | not testable | not testable | not supported | mixed |
| `aipw_complete` (reference: no masking) | not testable | not testable | not supported | not supported |
| `bn_g1_complete` (reference: no masking) | not testable | not testable | not supported | not supported |
| `aipw_mi_ipcw`, outcome MAR / MNAR | not testable | – | not supported / not supported | – |
| `aipw_mi_y`, outcome MAR / MNAR | not testable | – | not supported / not supported | – |
| `bn_g1`, outcome MAR / MNAR | not testable | – | not supported / not supported | – |
| `pci_mnar` (exploratory) | descriptive | descriptive | descriptive | descriptive |

The PARPi gate is shared by every method (the gate depends only on the naive and oracle estimators), so every PARPi
family is not testable. The ICI `bn_g1` and `aipw_cc` "mixed" verdicts at es 0.5 come from 2 partially supported cells
each (mean > 0, not significant); all their other cells are not supported.

### 1.2 E3: effect heterogeneity (secondary families; CATE+ − CATE− > 0)

| method | PARPi es 1.0 | PARPi es 0.5 | ICI es 1.0 | ICI es 0.5 |
|---|---|---|---|---|
| `bn_g3` | **supported** | **supported** | mixed | mixed |
| `bn_g1` | **supported** | **supported** | mixed | mixed |
| `aipw_mi` | mixed | mixed | mixed | mixed |
| `aipw_cc` (comparator, tested patients) | **supported** | mixed | mixed | mixed |

The BNs order the PARPi strata correctly (HRD ≥ 42 benefits more) in 83–100% of seeds in every cell. For ICI the
oracle itself orders CPS strata correctly in only 57–70% of seeds, so 1–3 of 6 cells per family are not testable and
the rest are partially supported.

---

## 2. Identification (restating prereg §2; settled before any fit)

- In **every** missingness mode the v2 ADMG has both `Treatment → Response` and `Treatment ↔ Response` (through the
  latent `U_access`): a **bow arc**. P(Response | do(Treatment)) is therefore **not identifiable** from the observed
  distribution (Tian & Pearl 2002; Shpitser & Pearl 2006), not even within the era-eligible population.
- No adjustment set, BN on observed nodes or nonparametric method can guarantee the correct sign. Estimators can only
  shrink the bias:
  - by **proxy adjustment**: U has observed children (`Hemoglobin`, `Tumor_Size_cm`, `FIGO_Stage`, the three delivery
    nodes, and under MNAR the two test indicators);
  - by **parametric latent modelling**: `bn_g3` puts a 3-state latent U in the graph; it is identified only through its
    parametric (discrete, finite-state) form.
- **Proximal inference** needs a treatment-side proxy Z and an outcome-side proxy W. W = `Hemoglobin` qualifies in
  every mode; a valid Z (`PDL1_Ordered`) exists **only under MNAR**, and because Z is binary while U is continuous the
  completeness condition fails. `pci_mnar` therefore rests on a linear bridge and is exploratory.

**Consequence, stated plainly:** in cxsim the claim cannot hold *by guarantee*. S4 measures whether the pipeline gets
the sign right in practice, and at what cost. The results above are consistent with that: the methods that adjust only
for observed proxies (`bn_g1`, `aipw_*`, `gcomp_mi`) remove 59–78% of the naive bias at es 1.0 but stay reversed on
average; only the method that models U explicitly (`bn_g3`) crosses zero, and only where the effect is large enough.

---

## 3. What ran

| arm | runs | methods | failures |
|---|---|---|---|
| primary, N = 4,000 | 360 (12 cells × 30 seeds) | `naive`, `bn_g3`, `bn_g1`, `aipw_mi`, `gcomp_mi`, `aipw_mind`, `aipw_cc`, `aipw_mi_delta` (5 δ), `aipw_complete`, `bn_g1_complete`, `aipw_oracle_u`, `pci_mnar` (MNAR only) | 0 / 1,260 tasks |
| outcome missingness (es 1.0, 6 cells × 30 seeds) | 180 × {MAR, MNAR outcome} | `aipw_mi_ipcw`, `aipw_mi_y`, `bn_g1` | 0 |
| large sample, N = 20,000 | 40 (MAR, MNAR × rate 0.3 × es 1.0, 0.5 × 10 seeds) | as primary, incl. `bn_g3` | 0 / 118 tasks |

- All 640 runs passed `benchmark_version == "v2"` and `default_config_hash == "22b5f79b11711df6"`.
- `suite_v2_ext_es05` (es 0.5, seeds 11–30) and `suite_v2_n20k` were generated with the prereg commands before any fit.
- Every method produced an estimate on every run (n_valid = 30 in all 368 decision cells).
- Compute: primary grid 33,926 s wall on 25 workers (+1 worker for the N=20k probe). `bn_g3` took 1,457 s per fit on
  average (max 2,729 s) under full load, against the prereg's ~14 min; the N=20k `bn_g3` probe fit took 7,449 s
  (2.07 h) < 3 h, so `bn_g3` was **kept** in the large-sample arm.

---

## 4. E1 and E1b in detail

### 4.1 Why PARPi is not testable

| | PARPi es 1.0 | PARPi es 0.5 | ICI es 1.0 | ICI es 0.5 |
|---|---|---|---|---|
| true θ | +0.019 | +0.013 | +0.064 | +0.045 |
| naive mean (reversed in every cell, p < 1e-6) | −0.264 | −0.077 | −0.273 | −0.048 |
| `aipw_oracle_u` S (share of seeds > 0) | 0.57–0.63 | 0.57–0.63 | 0.80–0.90 | 0.67–0.80 |
| `aipw_oracle_u` one-sided Wilcoxon p | 0.040–0.131 | 0.040–0.118 | < 0.001 | 0.006–0.020 |
| cells not testable (oracle fails) | 4 / 6 | 4 / 6 | 0 / 6 | 0 / 6 |

The oracle is unbiased on average (mean bias −0.005 to −0.006 for PARPi) but noisy: once U is in the propensity model,
about 23% of eligible patients have a PARPi propensity below 0.01 (checked on 10 MCAR es 1.0 seeds while debugging;
the observed-data ê is < 0.01 for only 3%, §9), so the clipped weights make its per-seed estimate swing by about
±0.05 around a truth of +0.02. This is the noise problem the prereg anticipated (§3.1); the gate did what it was designed to do.

### 4.2 `bn_g3` cell detail

| arm | es | mode | rate | θ | `bn_g3` mean | S | S_oracle | p_Holm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| ICI | 1.0 | MCAR | .3 | .064 | +.023 | .80 | .87 | .005 | supported |
| ICI | 1.0 | MCAR | .5 | .063 | +.027 | .73 | .80 | .005 | supported |
| ICI | 1.0 | MAR | .3 | .064 | +.029 | .77 | .87 | .003 | supported |
| ICI | 1.0 | MAR | .5 | .064 | +.023 | .70 | .87 | .005 | partial (S < S_or − .10) |
| ICI | 1.0 | MNAR | .3 | .064 | +.036 | .83 | .83 | .0001 | supported |
| ICI | 1.0 | MNAR | .5 | .063 | +.038 | .80 | .90 | .00002 | supported |
| ICI | 0.5 | MCAR | .3 | .045 | −.005 | .57 | .77 | 1.0 | not supported |
| ICI | 0.5 | MCAR | .5 | .045 | −.002 | .57 | .73 | 1.0 | not supported |
| ICI | 0.5 | MAR | .3 | .045 | +.002 | .67 | .70 | 1.0 | partial |
| ICI | 0.5 | MAR | .5 | .045 | −.006 | .53 | .67 | 1.0 | not supported |
| ICI | 0.5 | MNAR | .3 | .045 | +.003 | .63 | .73 | 1.0 | partial |
| ICI | 0.5 | MNAR | .5 | .045 | +.014 | .67 | .80 | .29 | partial |
| PARPi | 1.0 | MCAR | .5 | .019 | −.005 | .53 | .60 | .92 | not supported |
| PARPi | 1.0 | MAR | .5 | .019 | −.017 | .40 | .63 | .92 | not supported |
| PARPi | 0.5 | MAR | .3 | .013 | −.031 | .23 | .60 | 1.0 | not supported |
| PARPi | 0.5 | MAR | .5 | .013 | −.044 | .17 | .60 | 1.0 | not supported |

(The 8 not-testable PARPi cells are in `decisions_cells.csv`; `bn_g3`'s mean there ranges −0.031 to +0.006.)

### 4.3 E1b: the draft "S ≥ 0.95" rule (no verdict weight)

**No method reaches S ≥ 0.95 in any cell**, and neither does the oracle (max S_oracle = 0.90). Mean S over the 6 cells:

| method | PARPi 1.0 | PARPi 0.5 | ICI 1.0 | ICI 0.5 |
|---|---|---|---|---|
| `aipw_oracle_u` (ceiling) | .60 | .61 | .86 | .73 |
| `bn_g3` | **.44** | **.27** | **.77** | .61 |
| `bn_g1` | .03 | .11 | .46 | **.64** |
| `aipw_mi` | .03 | .22 | .28 | .48 |
| `gcomp_mi` | .00 | .11 | .22 | .52 |
| `aipw_cc` | .08 | .27 | .45 | .52 |
| `naive` | .00 | .00 | .00 | .11 |

---

## 5. E2: estimation quality (ATE; mean over the 6 cells)

| method | PARPi 1.0 bias / RMSE / cov | PARPi 0.5 bias / RMSE / cov | ICI 1.0 bias / RMSE / cov | ICI 0.5 bias / RMSE / cov | bias reduction vs naive (PARPi 1.0, ICI 1.0) |
|---|---|---|---|---|---|
| `naive` | −.285 / .287 / .00 | −.090 / .096 / .19 | −.337 / .340 / .00 | −.094 / .103 / .62 | – |
| `bn_g3` | **−.027** / **.056** / – | −.042 / .061 / – | **−.034** / **.056** / – | −.044 / .064 / – | **91%, 90%** |
| `bn_g1` | −.079 / .086 / .22 | −.051 / .060 / .54 | −.073 / .082 / .43 | −.048 / .063 / .78 | 72%, 78% |
| `aipw_mi` | −.116 / .129 / .37 | −.052 / .068 / .73 | −.104 / .124 / .89 | −.052 / .096 / .97 | 59%, 69% |
| `gcomp_mi` | −.095 / .100 / .13 | −.051 / .059 / .65 | −.094 / .101 / .39 | −.050 / .065 / .86 | 67%, 72% |
| `aipw_mind` | −.113 / .126 / .37 | −.051 / .067 / .73 | −.102 / .122 / .90 | −.052 / .094 / .97 | 60%, 70% |
| `aipw_cc` | −.114 / .135 / .63 | −.053 / .078 / .88 | −.101 / .172 / .96 | −.047 / .141 / .99 | 60%, 70% |
| `aipw_complete` | −.111 / .125 / .37 | −.050 / .067 / .73 | −.103 / .124 / .89 | −.053 / .096 / .96 | 61%, 69% |
| `aipw_oracle_u` | −.006 / .049 / .90 | −.005 / .044 / .96 | −.004 / .061 / .95 | −.009 / .097 / .88 | 98%, 98% |
| `pci_mnar` (MNAR only) | −.012 / .075 / 1.0 | +.388 / 1.956 / 1.0 | −.008 / .090 / 1.0 | +.056 / .411 / 1.0 | 96%, 98% |

- `bn_g3` has the lowest RMSE of every non-oracle method in every arm × es. It has no CI (prereg §4.5), so coverage is
  not evaluated.
- The proxy-adjusted estimators share a residual bias of about −0.10 at es 1.0, close to the mean effect of U
  confounding that the proxies cannot reach. Their Wald / bootstrap CIs cover θ only where the effect is small relative
  to the SE (coverage 0.13–0.97): the CIs are honest about noise but not about the confounding bias.
- **ATT** and **θ^trim** (`summary.csv`) show the same ordering. `bn_g3` ATT: S = 0.74 (PARPi 1.0), 0.92 (ICI 1.0);
  θ^trim: S = 0.60 and 0.89. Trimming to 0.1 ≤ ê ≤ 0.9 drops 40% (PARPi) and 25% (ICI) of E_a and does not remove the
  reversal for the proxy-adjusted methods (AIPW / g-computation bias ≈ −0.13 at es 1.0).

---

## 6. Missing data (plain language, for the defence)

### 6.1 What is missing, and why it matters here

In cxsim, as in the clinic, not every patient is tested. If the genomic panel was not ordered, all 8 genomic columns
(including HRD score and BRCA) are blank; if PD-L1 was not ordered, the CPS is blank. Response and every baseline
variable are always recorded (we add outcome missingness ourselves in §6.6).

The masking was generated three ways: **MCAR** (testing at random), **MAR** (testing depends on age, year and stage,
all recorded) and **MNAR** (testing also depends on the hidden access factor U and, for the panel, on the patient's
**true** BRCA status — "self-masking": BRCA carriers are more likely to be tested).

Two facts organise the whole analysis (prereg §5.1):

1. **The treatment decision can only depend on what the clinician saw.** An untested patient's true HRD cannot have
   influenced whether they got PARPi. So, for the *treatment* side of the model (the propensity score), it is enough to
   record "tested? and if so, what result?" — this is valid even under MNAR. We coded the propensity model exactly that
   way.
2. **The outcome depends on the true values, seen or not.** An untested patient's real HRD still affects whether they
   respond. So the *outcome* model and the "who benefits more" analysis need a guess at the unseen values. That guess is
   where missing-data assumptions enter.

### 6.2 How each method handles it

- **Multiple imputation (`aipw_mi`, `gcomp_mi`):** we fill each blank 20 times with plausible values drawn from models
  fitted to the tested patients (using all baseline data, the treatment, the response and the testing indicators), run
  the analysis on each of the 20 completed datasets, and combine the answers with Rubin's rules so that the uncertainty
  about the blanks is included in the standard error. This is valid under MCAR and MAR, not under MNAR.
- **The BNs (`bn_g1`, `bn_g3`):** the network treats a blank as an unobserved node and averages over its possible
  values (EM). The "tested?" indicators are nodes in the graph.
- **Sensitivity variants:** `aipw_mind` (set blanks to a reference value + a "not tested" flag), `aipw_cc` (analyse
  tested patients only), and `aipw_mi_delta` (deliberately tilt the imputations to ask "what if untested patients are
  less often BRCA carriers than MAR assumes?").

### 6.3 Finding 1: missingness costs almost nothing here; confounding costs a lot

The cleanest way to see the price of missing data is to run the same estimator twice, once on the masked data and once
on the complete (unmasked) data of the same patients, and compare their errors (prereg §5.4).

| paired difference in absolute error (masked − complete) | PARPi MCAR / MAR / MNAR | ICI MCAR / MAR / MNAR |
|---|---|---|
| `aipw_mi` − `aipw_complete` | +0.002 / +0.004 / +0.002 | +0.000 / −0.001 / −0.000 |
| `bn_g1` − `bn_g1_complete` | +0.004 / +0.004 / +0.002 | +0.002 / +0.001 / −0.001 |

In **all 48 cells** the mean extra error from masking is below 0.01 (largest +0.0075), against a residual confounding
bias of about −0.10 and a naive bias of about −0.28. Missing genomic data is a second-order problem for the average
effect in this benchmark; the hidden access factor U is the first-order problem.

### 6.4 Finding 2: the choice of missing-data method barely moves the average effect

At es 1.0 the ATE bias of `aipw_mi`, `aipw_mind`, `aipw_cc` and `aipw_complete` is within 0.01 of each other in both
arms (§5). Under MNAR, complete-case analysis is *not* the worst for bias (|bias| 0.052 ICI / 0.076 PARPi, the smallest
of the AIPW variants) but it is the noisiest (RMSE 0.114 / 0.102, the largest). Its worst cell is ICI under MCAR (RMSE
0.239), because MCAR at these rates leaves only ~25% of ICI-era patients with a PD-L1 result.

### 6.5 Finding 3: imputation does hurt the "who benefits" question

Multiple imputation weakens effect modification. For PARPi at es 1.0, the true benefit is +0.109 if HRD ≥ 42 and 0 if
HRD < 42:

| method | CATE+, es 1.0 (truth +0.109) | share of seeds ordering the strata correctly (both es, by mode) |
|---|---|---|
| `aipw_complete` (no masking) | +0.011 | – |
| `aipw_mi` | −0.065 | 60% (MCAR), 69% (MAR), 76% (MNAR) |
| `aipw_cc` (tested only) | +0.011 | 82–87% |
| `bn_g1` | +0.039 | 93% |
| `bn_g3` | **+0.077** | **92–94%** |

`aipw_mi` gets the ordering wrong far more often than the same estimator on tested patients only. The likely reason is
a standard one: our imputation models include treatment and response but not their interaction with HRD, so imputed
HRD values for untested patients carry no information about who benefited, and the strata are blurred towards each
other (an "uncongenial" imputation model). The BNs do not have this problem because the effect modification is part of
the network they impute from. This was not anticipated in the prereg; it is reported, not corrected.

### 6.6 Finding 4: the MNAR tipping point does not tip

Under MNAR, the truth is that untested patients carry BRCA mutations **less** often than MAR imputation assumes (3.3%
vs 8.8% on average). Expressed as a shift on the imputation logit, the true shift δ_true is −1.06 on average (range
−2.00 to −0.42); **in 119 of 120 MNAR runs it lies inside the pre-registered grid δ ∈ [−2, 0]**. Under MCAR and MAR,
δ_true is ≈ 0, as it should be.

Shifting the imputations across that whole grid moves the mean PARPi ATE estimate by less than 0.001 and the mean
CATE difference by less than 0.003, in every mode. A "tipping point" δ\* exists in 19–26% of runs, but at the same
rate under MCAR (where there is nothing to tip) as under MNAR: these are runs whose CATE difference sits near zero and
flips with Monte-Carlo noise between imputation sets, not a sensitivity to the MNAR assumption. **Conclusion:** across
the plausible range of departures from MAR, including the true one, the PARPi conclusions do not change.

This also answers the S1b question (prereg §5.2). S1b found that the BN's self-masking CPD under MNAR is not
identified (EM put P(BRCA | no panel) at 0.17 against a truth of 0.02). In S4 this does **not** distort the PARPi CATE:
`bn_g1` orders the HRD strata correctly in 93% of MNAR seeds, the same as under MAR (93%) and MCAR (93%), and its error
relative to `bn_g1_complete` is no larger under MNAR (+0.002) than under MAR (+0.004).

### 6.7 Finding 5: losing 10% of outcomes adds little (§5.5)

We hid the 3-month response in exactly 10% of patients, more often in those with delayed radiotherapy, anaemia,
advanced stage and age ≥ 65 (MAR-outcome), and — in the stress test — also in non-responders (MNAR-outcome: 20% of
non-responders vs 7% of responders lost).

| method | ICI bias / S, MAR-outcome | ICI bias / S, MNAR-outcome | PARPi bias / S, MAR-outcome | PARPi bias / S, MNAR-outcome |
|---|---|---|---|---|
| `aipw_mi_ipcw` (weight observed outcomes) | −0.109 / .29 | −0.108 / .31 | −0.119 / .02 | −0.115 / .02 |
| `aipw_mi_y` (impute the outcome) | −0.107 / .29 | −0.104 / .32 | −0.115 / .03 | −0.111 / .02 |
| `bn_g1` (EM over the outcome) | −0.075 / .49 | −0.071 / .48 | −0.079 / .03 | −0.077 / .01 |
| reference, no outcome missing: `aipw_mi` / `bn_g1` | −0.104 / .28 ; −0.073 / .46 | | −0.116 / .03 ; −0.079 / .03 | |

All three handlings land within 0.005 of the no-missing-outcome reference, under MAR and under the MNAR stress test.
The MNAR-outcome arm was expected to fail, and it does fail E1, but for the same reason everything else fails (U
confounding), not because of the outcome missingness. Weighting and imputing the outcome give the same answer.

### 6.8 Pre-registered missing-data priors vs outcome

| prior (prereg §8) | outcome |
|---|---|
| `aipw_mi` ≈ `aipw_complete` under MCAR and MAR, abs-error diff < 0.01 (~70%) | **held**: < 0.01 in all 24 `aipw_mi` cells, all modes |
| under MNAR the PARPi CATE ordering degrades for `bn_g1` more than for `aipw_mi` (~60%) | **did not hold**: `bn_g1` does not degrade (93% in every mode); `aipw_mi` is worse in every mode |
| `aipw_cc` is the worst missing-data variant for θ under MNAR (~70%) | **partly**: worst RMSE, but smallest bias, of the AIPW variants |

---

## 7. Exploratory: proximal 2SLS (`pci_mnar`, MNAR cells only, no verdict)

| | PARPi 1.0 | PARPi 0.5 | ICI 1.0 | ICI 0.5 |
|---|---|---|---|---|
| mean estimate (rate .3 / .5) | +.004 / +.011 | +.128 / +.676 | +.054 / +.057 | +.049 / +.153 |
| SD over seeds (rate .3 / .5) | .073 / .076 | .57 / 3.33 | .093 / .089 | .19 / .64 |
| θ | +.019 | +.013 | +.064 | +.045 |

At es 1.0 the linear bridge removes nearly all of the bias (|bias| ≤ 0.015) but with about twice the SD of `bn_g3`.
At es 0.5 the first stage is weak (Z = `PDL1_Ordered` is a binary proxy of a continuous U) and the estimator blows up
in a few seeds. Coverage is 1.0 everywhere because the bootstrap SEs are very wide. Consistent with §2, this is a
proof of concept, not a usable estimator.

---

## 8. Large-sample arm (N = 20,000; secondary, descriptive)

40 runs (MAR and MNAR at rate 0.3, es 1.0 and 0.5, seeds 1–10), every method including `bn_g3` (mean 2.1 h per fit),
0 failures. No Holm, no verdict (§6.7). Mean estimate (share of seeds > 0), averaged over MAR and MNAR; per-mode rows
and the interpretation label for every method are in `large_sample.csv`.

| method | PARPi 1.0 (θ +.019) | PARPi 0.5 (θ +.013) | ICI 1.0 (θ +.063) | ICI 0.5 (θ +.045) |
|---|---|---|---|---|
| `naive` | −.260 (0.00) | −.071 (0.00) | −.264 (0.00) | −.059 (0.00) |
| `aipw_oracle_u` | +.022 (1.00) | +.018 (0.95) | +.071 (1.00) | +.049 (1.00) |
| `bn_g3` | −.004 (0.40) | −.010 (0.30) | **+.042 (0.95)** | **+.034 (0.95)** |
| `bn_g1` | −.055 (0.00) | −.027 (0.00) | −.003 (0.45) | +.014 (0.75) |
| `aipw_mi` | −.086 (0.00) | −.034 (0.00) | −.036 (0.10) | −.001 (0.45) |
| `gcomp_mi` | −.073 (0.00) | −.035 (0.00) | −.024 (0.15) | −.003 (0.50) |
| `aipw_cc` | −.082 (0.00) | −.031 (0.00) | −.016 (0.35) | −.002 (0.50) |
| `aipw_complete` | −.083 (0.00) | −.033 (0.00) | −.036 (0.05) | −.001 (0.45) |
| `pci_mnar` (MNAR only) | +.016 (0.90) | +.017 (0.70) | +.081 (1.00) | +.056 (0.90) |

Interpretation, by the rule fixed in §6.7 (mean ≤ 0 at N = 20,000 → persistent, bias-driven reversal; mean > 0 at
N = 20,000 but failing at N = 4,000 → noise-limited):

- **`bn_g3`, ICI: the reversal is removed, and what failed at N = 4,000 was noise.** Mean > 0 in all 4 ICI cells; at
  es 1.0 it was already supported at N = 4,000 (correct sign at both N), at es 0.5 it is noise-limited. It still
  underestimates θ by 0.01–0.03 (MAR more than MNAR).
- **`bn_g3`, PARPi: a small persistent reversal.** At N = 20,000 the oracle now gets the PARPi sign right in 90–100%
  of seeds, so the cells that were not testable at N = 4,000 become informative here. `bn_g3`'s mean is −0.020 to
  −0.001 in 3 of 4 cells (+0.001 in the fourth, MNAR es 0.5): it removes about 95% of the naive bias but not the
  last 0.02, which is the same size as θ. **The PARPi failure is bias, not just noise.**
- **`bn_g1`:** persistent reversal for PARPi and for ICI es 1.0 (mean −0.006 / −0.001); noise-limited for ICI es 0.5.
- **`aipw_mi`, `gcomp_mi`, `aipw_mind`, `aipw_cc`, `aipw_complete`:** persistent reversal in 39 of 40 cells. The
  exception is `aipw_cc`, ICI es 0.5, MNAR (+0.001, S = 0.50: labelled noise-limited by the rule, but indistinguishable
  from 0). The other ICI es 0.5 means are −0.006 to −0.001, against θ = +0.045. Proxy adjustment alone does not fix the
  sign at either N.
- **Missing data at large N:** `aipw_mi` ≈ `aipw_complete` and `bn_g1` ≈ `bn_g1_complete` (differences ≤ 0.004 in the
  mean), confirming §6.3.
- **`pci_mnar`** gets the sign right on average in all 4 MNAR cells, with the weak-instrument variance much reduced;
  still exploratory.
- **Prior (§8):** "at least one of `bn_g1` and `aipw_mi` shows a persistent ICI reversal" (55%) — **held**, both do
  (at es 1.0).

---

## 9. Diagnostics (§5.6; per run in `diagnostics.csv`)

| | PARPi MCAR / MAR / MNAR | ICI MCAR / MAR / MNAR |
|---|---|---|
| eligible patients n(E_a) / treated | 2,148 / 255 | 1,117 / 90 |
| share masked, panel (PARPi) or PD-L1 (ICI), within E_a | .40 / .33 / .34 | .75 / .35 / .35 |
| share of E_a with ê < 0.01 | .027 / .031 / .038 | .103 / .110 / .102 |
| share with ê > 0.99 | 0 | 0 |
| near-positivity rows (ê < 0.01 or > 0.99) | 57 / 66 / 82 | 115 / 122 / 114 |
| rows outside the trimming window | 882 / 865 / 905 | 272 / 272 / 277 |
| max SMD unweighted → weighted (incl. indicators) | .53 → .21 / .56 → .20 / .49 → .21 | .65 → .35 / .65 → .33 / .64 → .34 |
| fraction of missing information, ATE | .022 / .014 / .018 | .023 / .012 / .013 |

- Masked rates by arm and era are in `diagnostics.csv` (kind = masking). Under MAR and MNAR, testing rises with
  diagnosis year (panel masked 48% before 2018, 31% from 2021 under MAR); under MCAR it is flat at the configured rate.
- **EM:** `bn_g1` converged in all 720 fits (360 primary + 360 outcome-missingness) (17 iterations on average, 10 s). `bn_g3` reached the S1b engine's
  200-iteration cap in 58 of 360 fits (16%; similar across modes). Those fits are not worse: their mean ATE bias is
  −0.029 (ICI) / −0.026 (PARPi), against −0.041 / −0.036 for the converged fits. They are kept.
- The fraction of missing information for the ATE is small (1–2%), consistent with §6.3.
- Weighted SMDs stay above 0.1 for ICI because a tenth of E_ICI has ê < 0.01 (clipped).

---

## 10. Priors vs outcome (prereg §8)

| prior | outcome |
|---|---|
| `bn_g3` claim: supported 20%, **mixed 40%**, not supported 35%, not testable 5% | **mixed** |
| the PARPi es 0.5 family is the most likely failure | it is **not testable** (as is PARPi es 1.0) |
| `bn_g1` / `aipw_mi` / `gcomp_mi`, PARPi: not supported 55%, mixed 30%, supported 15% | not testable (no prior mass was put here) |
| same, ICI: **not supported 40%**, mixed 35%, supported 25% | not supported, except `bn_g1` ICI es 0.5: mixed |
| missing-data priors | see §6.8 |
| large sample: ≥ 1 of `bn_g1`, `aipw_mi` shows a persistent ICI reversal (55%) | **held**: both do at ICI es 1.0 (§8) |

---

## Deviations

1. **Large-sample arm briefly dropped, then reinstated** (`logs/deviations.log`). On the user's instruction the N=20k
   arm was dropped at 06:50 UTC and reinstated shortly after, also on the user's instruction. Net effect: the arm ran as
   pre-registered. The prereg 3-hour rule was applied to a single `bn_g3` probe fit (MNAR, rate 0.3, es 1.0, seed 1),
   which took 2.07 h, so `bn_g3` was kept.
2. **`gcomp_mi` SE.** "Bootstrap (100 resamples, imputations nested)" was implemented as 100 bootstrap resamples within
   each of the 20 imputations, with the bootstrap variance used as the within-imputation variance in Rubin's rules.
3. **Propensity coding of masked columns.** The propensity model uses the pair (test indicator, indicator × observed
   value) for masked columns (the specification §5.1 fact 1 justifies), not imputed values. The outcome model uses
   imputed (MI) or true (`aipw_complete`, `aipw_oracle_u`) values. Both models use the same X otherwise.
4. **Outcome model penalty.** The prereg gives L2 C = 1.0 for the propensity model only; the outcome model uses the
   same L2 C = 1.0.
5. **Trimmed estimand for `gcomp_mi`.** g-computation has no propensity; its θ^trim is computed on the rows trimmed by
   `aipw_mi`'s ê in the same imputation.
6. **Tipping point computed in all 360 runs**, not only MNAR, so that the MNAR result can be compared to MCAR/MAR
   (§6.6). The MNAR runs are the pre-registered analysis.
7. **δ_true definition.** Computed as logit(mean over untested rows of the true P(BRCA | untested, X) from
   `full_oracle.csv`) − logit(mean MAR-imputed P(BRCA) over the same rows), i.e. on the marginal over untested rows
   rather than row by row.
8. **`bn_g1` in the outcome-missingness arm** was run without the 50-resample bootstrap (time), so it has no coverage
   there.
9. **Outcome-missingness gates.** The arm re-uses the same runs as the primary es 1.0 cells; its not-testable gate uses
   the primary-arm `naive` and `aipw_oracle_u` series of the same runs (neither is affected by our outcome masking
   design choices).
10. **Holm** is applied over the testable cells of a family (not-testable cells have no p-value to correct).
11. **`aipw_cc`, other marker.** In the tested subset for one arm, the other arm's marker can still be masked; it is
    coded with the missing-indicator coding.
12. **MICE implementation.** Each conditional model is fitted on a bootstrap resample of the observed rows before
    drawing (a standard way to make the imputations "proper"; the prereg did not specify).
13. **`bn_g3` EM cap.** 16% of fits hit the S1b engine's 200-iteration cap. The engine is not modified (prereg §7);
    the estimates are kept and the effect is reported (§9).
14. **Large-sample interpretation label.** The §6.7 rule names two classes; a third label, "positive mean at N=20k
    (N=4000 cell: not testable / supported)", is used for cells the rule does not classify.
15. **Report helper.** `pipeline/s4_treatment/digest.py` (prints the tables in this report) was added after the grid.

---

## Honest notes

- **The claim verdict rests on ICI only, and the large-sample arm says PARPi would not have rescued it.** PARPi could not be judged because the effect is tiny relative to sampling
  noise at N = 4,000 and positivity is poor (observed-data ê < 0.01 for 3% of PARPi-eligible and 10% of ICI-eligible patients; with U in
  the model, ~23% for PARPi). The PARPi
  oracle is unbiased on average but gets the sign right in only ~60% of seeds. This is a limitation of the benchmark
  design at this N, not evidence for or against the claim.
- **"Eliminates" is too strong even where `bn_g3` succeeds.** At ICI es 1.0 `bn_g3`'s mean estimate is positive in every
  cell but still about half of θ (+0.023 to +0.038 vs +0.064): the reversal is removed on average, the bias is not.
  The S ≥ 0.95 rule fails everywhere, including for the oracle.
- **`bn_g3`'s success depends on a parametric assumption** (a discrete, 3-state U) that happens to be close enough
  here. §2 says this cannot be guaranteed. Real data would need a sensitivity analysis over the number of latent
  states, which S4 did not run.
- **`bn_g3` has no confidence intervals** (prereg §4.5), so a clinician reading its estimate would not know how
  uncertain it is.
- **The proxy-adjusted methods report confidence intervals that look reasonable but miss the truth** at es 1.0
  (coverage 0.13–0.63 for PARPi es 1.0); this is the U confounding the identification section predicts.
- **The imputation model is uncongenial with the CATE analysis** (§6.5). Adding treatment × response × modifier
  interactions to the MICE models would probably fix `aipw_mi`'s E3 result; this was not pre-registered and not done.
- **The tipping-point analysis is reassuring partly because BRCA matters little for the ATE.** Only ~6% of untested
  patients are BRCA carriers, so even large shifts on that logit move the ATE very little.
- `bn_g3` took ~24 min per fit under full machine load, not ~14 min; the grid still finished within the budget.
