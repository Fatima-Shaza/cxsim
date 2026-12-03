# Stage 1 pre-registration: Amendment 1 (pre-results)

Status: **pre-results amendment**, approved by the PI and written before any Stage 1 model was fit or any Stage 1
metric was computed. It amends `prereg/stage1_targets.md` (SHA-256 `ae2e17b3de8c20e3bb1a442b241d268b781522079725c13cd27013dde6893c18`,
commit `9923be7`), which remains in force except where changed below. The SHA-256 of this file is recorded in
`prereg/PREREG_HASHES.txt`. This is an amendment, not a deviation. Deviations are departures from the pre-registration
(original + this amendment) that are made after results are seen.

Approved unchanged from the original: the capacity-matched baseline features (§1.4), the Holm families and ratio-of-means
R (§3, items 2–3), the E2a/E2b split and the calibrated-null floor for E2 (§1.5), and the temporal split handling (§1.2).

---

## A1.1 Not-testable rule (replaces §3 item 1)

For a cell and baseline B, using B's per-seed values on the primary subgroup (`Panel_Ordered == 0` test rows):

- **R_max** = mean_s(excess ECE_B) / mean_s(ECE_B). This is the largest relative ECE reduction any method could reach
  by driving its own ECE down to the reference floor. For E1, excess ECE is measured against the Bayes-optimal
  `p_Response`. For E2a, it is measured against the calibrated-null floor (§1.5).
- A cell is **not testable** if **R_max < 0.30**, **or** if B's excess ECE is not significantly > 0. The significance
  test is a one-sided Wilcoxon signed-rank test of the per-seed excess ECE_B against 0
  (`scipy.stats.wilcoxon(x, alternative="greater")`), and the cell fails it when p ≥ 0.05. This gating test is
  **not** Holm-corrected.
- R_max and the gating p are reported for every cell, whether the cell is testable or not.

The 1-SD rule in the original §3 item 1 is withdrawn.

## A1.2 Power: 30 seeds for the 6 primary cells (amends §2 and §1.5 aggregation)

- **New data:** seeds 11–30 are added for the 6 primary cells: N = 4,000, `effect_scale = 1.0`,
  mode ∈ {MCAR, MAR, MNAR} × rate ∈ {0.3, 0.5}. That is 120 new runs.
  - They are generated with the frozen v1 cxsim, using unmodified code:
    `python -m cxsim suite --out runs/suite_v1_ext --seeds 20 --seed-start 11 --ns 4000 --rates 0.3 0.5 --modes MCAR MAR MNAR --effect-scales 1.0`.
  - Every run is checked for `benchmark_version == "v1"` and `default_config_hash == "d7feaefda1efd552"` before use.
- **Primary analysis:** n = 30 seeds (1–30) per primary cell. The decision rule (§3 as amended) is applied to these
  30 seeds, with a two-sided Wilcoxon signed-rank test on the 30 paired differences and Holm correction across the
  6 cells within each family.
- **Replicate:** the same rule applied to seeds 1–10 only (the frozen suite) is reported as a replicate. It has no
  confirmatory weight.
- All other grid cells (secondary/exploratory) still use seeds 1–10.
- Reporting stays mean ± SD over seeds, now with n = 30 in the primary cells.

## A1.3 Exploratory baselines B1d / B2d (adds to §1.4 and §4)

- **B1d `mean_impute_disc`**: the same as B1, but on the BN's discretised one-hot features. It uses the §1.2
  discretisation, with every column one-hot and the reference level dropped, plus the same `Treatment` × (every other
  feature) interactions. L2 is the same (`C = 1.0`).
  - Masked genomic one-hot cells are filled with the training-row means of those one-hot columns (observed values only).
  - There is no indicator.
- **B2d `complete_case_disc`**: the same as B2 (trained on `Panel_Ordered == 1` training rows, test-time mean fill), on
  the same discretised features.
- Purpose: B1 vs B1d and B2 vs B2d measure the cost of discretisation. B1d/B2d vs BN-G1 measure missing-data handling
  at equal feature resolution.
- Both are exploratory. They do not enter the confirmatory families, and they are reported with the same R / Wilcoxon
  statistics, without Holm correction.

## A1.4 CPT prior (replaces "α = 1 pseudo-count per cell" in §1.3)

Tabular CPTs use a Dirichlet prior centred on the child's training marginal, with a total strength of **2 pseudo-rows
per parent configuration** (BDeu-like):

  α_{k | pa} = 2 · m̂_k   for every parent configuration pa,   where   m̂_k = (c_k + 0.5) / (Σ_j c_j + 0.5 · K).

Here:
- c_k is the count of child state k among the **observed** (non-masked) training values of the child;
- K is the number of child states;
- the +0.5 per state (a clarification added in this amendment) keeps every α_{k|pa} > 0 when a state is absent from
  training, for example `CCRT+ICI` under the temporal split;
- m̂ is computed once from the training data and held fixed during EM.

The CPT estimate is the posterior mean, (expected count_{k,pa} + α_{k|pa}) / (expected count_{pa} + 2). The complete-case
initialisation for EM uses the same prior.

The report states the prior and its strength. The logistic CPDs keep L2 with `C = 1.0`, as before.

## A1.5 Headline and family verdicts (replaces §3 items 5–6)

- **Family verdict** (E1-vs-B1, E1-vs-B2, E2a), from the 6 per-cell verdicts:
  - **not testable** if ≥ 4 of the 6 cells are not testable;
  - otherwise **supported** if every testable cell is *supported*;
  - **not supported** if every testable cell is *not supported*;
  - **mixed** otherwise. *Partially supported* cells count toward **mixed**: any family that contains a partially
    supported testable cell, or a mix of supported and not-supported cells, is mixed.
- **E1 headline:**
  - **not testable** unless **both** E1 families (vs B1 and vs B2) are testable at the family level;
  - otherwise it is the weaker of the two family verdicts, in the order supported > mixed > not supported.
- Both E1 family verdicts are reported regardless of the headline.
- The E2a verdict is reported separately and is not promoted to primary (unchanged).

## A1.6 Effect on the stated prior (§5)

The amended rules don't change the prior. With A1.1, "not testable" on E1 becomes more likely, because the baseline's
excess ECE has to account for at least 30% of its ECE. I now put the probability of an E1 headline of **not testable**
at about 60%, **not supported** at about 25%, **mixed** at about 10%, and **supported** at ≤ 5%.
