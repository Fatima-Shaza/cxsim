# Execution plan: GNN-guided causal BN pipeline (brief → evidence)

Status: draft, 2026-11-30. Source: *Cervical Cancer Causal GNN-BN Pipeline Brief* (4 pages) and the work done so far
in this repo (cxsim v1 and v2, Stage 1 results).

## 0. Principle

Each quantitative claim in the brief (§3 table and §4) becomes one **study**. Each study follows the same steps as
Stage 1:

1. **Testability check.** Before any fit, check that cxsim can show the claimed effect at all. Stage 1 found E1
   "not testable", so this check is not a formality.
2. **Pre-registration** in `prereg/` (hash in `PREREG_HASHES.txt`): methods, baselines, metrics, decision rule.
3. **Run** on the frozen benchmark suite. Report as mean ± SD over seeds, with a verdict from the pre-registered rule.
4. **Report** in `results/<study>/REPORT.md`, including deviations.

A real-data track runs in parallel (§3). It needs Fudan access, not synthetic results. The locked pipeline only
touches real data after the synthetic studies are done.

Naming: in this repo, "Stage 1" means study S1 below (missing-lab calibration), **not** the brief's Stage 1
(de-identification). From here on: **S** = synthetic study, **R** = real-data work.

## 1. Where things stand

| brief claim (§3) | study | status |
|---|---|---|
| Missing-lab calibration: 30–50% lower ECE | S1 | **Done on v1.** E1 not testable; E2a (HRD ≥ 42) mixed, 5/6 cells supported |
| Causal graph accuracy: 25–45% fewer false edges, +10–20% rare-gene F1 | S2 | not started |
| Treatment-effect validity: no confounding reversals | S4 | not started; cxsim has the ground truth |
| Cross-hospital transfer: recovers 50–70% of the AUROC drop | S6 | not started; `tcga_like` cohort exists |
| Testing efficiency (VoI): > 95% accuracy, 30–50% fewer panels | S5 | not started |
| Safety guardrails (conformal, OOD abstention) | S5 | not started; `mechanism` cohort has `is_ood` |
| BMA over top 10–20 graphs; DeCaFlow for continuous variables | S3 | not started |
| Comparators: CatBoost, TabPFN v2, standalone GNN, standalone BN; AUROC/ECE/DCA | S3 | not started |

Benchmarks: **v1** is frozen (18 observed nodes; PAG cross-checked with Tetrad and causal-learn). **v2** is frozen
(28 nodes; FIGO 2018, SCC-Ag, PD-L1, delivery; much harder latent structure; not externally cross-checked).

## 2. Synthetic studies (in order of dependency)

### S1b — replicate S1 on v2 (small; do first)
- Same prereg and code as S1, pointed at a v2 suite. v2 has a second masked test (PD-L1) and a stronger Response
  model (oracle AUROC 0.86 vs 0.83), so E1 may become testable.
- Code change: `pipeline/stage1_bn/data.py` discretisation for the new v2 columns. Freeze it in an amendment
  before running.
- Generate `runs/suite_v2` with `python -m cxsim suite --version v2` (360 runs) plus seeds 11–30 for the primary cells.
- Done when: verdict table for E1/E2a on v2 sits next to the v1 one.

### S2 — structure learning (the brief's central claim)
- **Claim:** compared with a "GNN trained from scratch, assumes zero hidden confounders", TabCausal + AGFN +
  d-separation pruning gives 25–45% fewer false edges and +10–20% F1 on rare DNA-repair genes.
- **Methods**
  - **Baselines:** PC, FCI, GES (already in `cxsim.validate`); NOTEARS-MLP and DAG-GNN as the "GNN from scratch".
  - **Contenders:**
    - **TabCausal** (Nanjing/LAMDA, arXiv 2605.31156, code reportedly at `LAMDA-Tabular/TabCausal`), zero-shot,
      then fine-tuned;
    - **AGFN** (da Silva et al., arXiv 2309.12032) with a BIC score over ancestral graphs, plus tier knowledge;
    - the full pipeline: TabCausal edge probabilities as the AGFN prior, then d-separation pruning.
- **Scoring**
  - CPDAG for DAG learners; **tier-aware PAG** for latent-aware learners (`cxsim score --kind pag`);
  - "false edges" = learned skeleton edges absent from the true MAG skeleton;
  - rare-gene F1 = edges touching BRCA1_2, ATM, RAD51C and PALB2.
- **Grid:** v1 N ∈ {500, 2000, 4000} × MNAR/MAR × 10 seeds (primary); v2 as secondary.
- **Risks to settle in week 1**
  - (a) Is TabCausal's code and checkpoint actually downloadable, and does it run on 18–28 mixed-type variables with
    missing values?
  - (b) No public AGFN code was found. Either get it from the authors or re-implement it, which is a significant
    piece of work.
  - (c) TabCausal is a transformer, not a GNN. The brief's "GNN-guided" wording should change, or a GNN component
    should be named explicitly.
- **Testability:** PC already reaches rare-gene F1 ≈ 0.6 on v1 (tuned to leave room for +10–20%). On v2, FCI
  bidirected recall is about 0.02, which leaves plenty of headroom.

### S3 — learned-graph BN, BMA and predictive comparison
- Rerun the S1 endpoints with the **learned** graphs from S2 (top-k by posterior), and with BMA over the top 10–20.
  This quantifies the price of not knowing the graph; S1 was the upper bound.
- **Predictive comparison** on the Response endpoint:
  - CatBoost, TabPFN v2, standalone GNN, standalone BN (true and learned graph);
  - metrics: AUROC, ECE, Decision Curve Analysis net benefit;
  - splits: random and temporal (train < 2021).
- **DeCaFlow** (Almodóvar et al., NeurIPS 2025, `aalmodovares/DeCaFlow`) for HRD, Age, Hb, SCC-Ag and
  time-to-relapse against the discretised BN. Exploratory only, because DeCaFlow needs a given graph.

### S4 — treatment effects and do-calculus
- **Claim:** target trial emulation plus ↔ edges "eliminates confounding reversals".
- **Key fact to state in the prereg:** in cxsim, `U_access` confounds Treatment and Response and is not observed.
  The add-on ATE is therefore **not identifiable** by backdoor adjustment on observed variables.
- **Step 1, identification.** Run the ID algorithm (Shpitser–Pearl) on the true ADMG and document the result.
- **Step 2, estimators**
  - BN do-calculus on G1/G2/G3; IPW/AIPW;
  - proximal causal inference that uses U's observed children (Hemoglobin, delivery nodes in v2) as proxies;
  - DeCaFlow, which claims proxy-based identification under hidden confounding.
- **Scoring** against `potential_outcomes.csv`:
  - sign recovery (reversal eliminated?) over seeds;
  - ATE/ATT bias, CATE PEHE;
  - PARPi heterogeneity by HRD, ICI by PD-L1 (v2).
- **Verdict:** "supported" only if the sign is correct in ≥ 95% of seeds at effect_scale 1 **and** 0.5. Report
  partial identification (bounds) where point identification fails.

### S5 — clinical tools: VoI, conformal, OOD
- **VoI**
  - for each test patient without a panel, rank unmeasured tests by expected reduction in decision loss or entropy
    of Response (or of the PARPi/ICI decision);
  - "measure" the top test using `full_oracle.csv` values;
  - claim check: ≥ 95% of full-panel accuracy while skipping panels in 30–50% of patients.
- **Conformal**
  - split-conformal / Venn–Abers intervals on P(Response);
  - coverage and width, in-distribution and on `tcga_like`;
  - Mondrian coverage by Panel_Ordered.
- **OOD brake**
  - abstention score: BN log-likelihood, or Mahalanobis on embeddings;
  - scored by AUROC against `is_ood` on the `mechanism` cohort, plus risk–coverage curves.

### S6 — zero-shot transfer
- Train on Fudan-like data, evaluate locked on `tcga_like`. Claim: recovers 50–70% of the AUROC drop that a
  "single-centre" model suffers.
- **Testability check first:** measure the baseline's external AUROC drop. If cxsim's shift produces less than the
  brief's 0.10–0.15 drop, the claim is not testable here. In that case add a pre-registered stronger shift (v2.1),
  not a post-hoc one.

### S7 — HRD/BRCA small cohort (optional parallel track)
- N = 100–200, `small_cohort_config(version=…)`. Literature- or LLM-derived gene–pathway weights act as a soft
  structural prior for the BN.
- Score structure recovery and HRD prediction against no-prior and uniform-prior BNs. LLM outputs are frozen to a
  file before any fit.

## 3. Real-data track (Fudan; can start now)

- **R1 Data audit.** Build a column catalogue template that maps every Fudan field to a cxsim variable and an OMOP
  concept, with per-column missingness and the test-ordered flag. Send it to Fudan, and use the answers to set the
  v2 `# TODO verify` coefficients.
- **R2 Endpoint lock.** Pre-register the primary decision: CCRT resistance (3-month CR) vs PARPi/ICI
  stratification. The answer decides which of S4/S5 is primary.
- **R3 De-identification pipeline.** Runs offline inside Fudan's firewall:
  - Presidio + `zh_core_web_trf`;
  - regexes for 18-digit resident IDs (with check digit), mobile numbers and hospital accession codes;
  - a whitelist of biomedical entities;
  - **keyed HMAC-SHA256** (not a plain salted hash) for MRNs, with the key held only by Fudan IT;
  - date → day offsets from Day 0.

  Tested on synthetic, clearly fake records. Done when recall on a labelled fake corpus is ≥ 99% for IDs and phones
  and the whitelist has 0 false redactions.
- **R4 OMOP mapping.** CDM v5.4 plus the Oncology extension. The cxsim column set is the target schema, so
  everything validated on synthetic data runs unchanged on real data.
- **R5 Target-trial protocol.** Eligibility (FIGO 2018 IB3–IVA, CCRT intent), time zero = Day 1 of CCRT, arms,
  follow-up, and handling of the immortal-time window. This is a written protocol before any real-data analysis.
- **R6 Apply the locked pipeline.** Fudan temporal split, then zero-shot TCGA-CESC (cBioPortal) and MSK-IMPACT, via
  `cxsim compare-real` for distribution checks.

## 4. Order and rough effort

| step | depends on | effort (focused weeks) |
|---|---|---|
| S1b (v2 replication) | — | 0.5 |
| S2 week-1 risk check (TabCausal / AGFN availability) | — | 0.5 |
| R1 audit template, R2 endpoint memo | — | 0.5 (then waiting on Fudan) |
| S2 structure learning | risk check | 3–5 (5+ if AGFN must be re-implemented) |
| S4 treatment effects | S2 graphs (can start with the true graph) | 2–3 |
| S3 learned-graph BN, BMA, comparators | S2 | 2 |
| S5 VoI / conformal / OOD | S3 | 2 |
| S6 transfer | S3 | 1 |
| R3–R5 de-ID, OMOP, TTE protocol | R1 | 2–3 |
| S7 small cohort | — | 1–2 (optional) |
| R6 real data | all of the above, plus access | — |

## 5. Decisions needed

1. **Primary benchmark for S2–S6:**
   - v1 (smaller, PAG externally cross-checked, comparable with S1);
   - or v2 (clinically richer, harder);
   - recommendation: v1 primary, v2 secondary.
2. **AGFN:** contact the authors for code, or budget a re-implementation.
3. **Primary clinical endpoint (R2):** CCRT resistance, or PARPi/ICI stratification.
4. **Honest framing:** the brief's percentages are claims to be tested, and Stage 1 already shows some may not hold.
   Agree with co-authors now that unsupported claims are reported as such.
