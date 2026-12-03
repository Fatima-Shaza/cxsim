# S1b pre-registration: Stage 1 replication on benchmark v2

Status: **written before any S1b model was fit or any S1b metric was computed.** Frozen at the commit that adds this
file. Its SHA-256 is in `prereg/PREREG_HASHES.txt`. Results are judged against this file. Later changes are reported
under "Deviations" in `results/s1b_v2/REPORT.md`.

Inherits, **unchanged unless stated below**:
- `prereg/stage1_targets.md` (SHA-256 `ae2e17b3…`);
- `prereg/stage1_amendment1.md` (SHA-256 `14c4bb61…`).

That covers the claim, methods, CPD rules, EM, exact enumeration, metrics, the not-testable rule (A1.1), the decision
rule (§3, A1.5), Holm families, the 30-seed primary cells (A1.2) and the CPT prior (A1.4). This file only records
what changes because the data are cxsim **benchmark v2**.

Primary clinical endpoint (decided 2026-11-30): **3-month complete response after CCRT** (`Response`), as in Stage 1.

---

## 1. Data

- `runs/suite_v2/`: 360 runs, seeds 1–10, the default grid.
- `runs/suite_v2_ext/`: seeds 11–30 for the 6 primary cells (N = 4,000, `effect_scale = 1.0`,
  MCAR/MAR/MNAR × rate 0.3/0.5). Generated with
  `python -m cxsim suite --version v2 --out runs/suite_v2_ext --seeds 20 --seed-start 11 --ns 4000 --effect-scales 1.0 --no-faithfulness`.
  It also generates seeds 11–30 for the other cells at N = 4,000. Those are not used.
- Both suites come from the frozen v2 code (commit `d1d0fc3` or later, with `cxsim/` unchanged). The
  `--no-faithfulness` flag skips only validation section 2. Data and ceilings are unaffected.
- Every run is checked for `benchmark_version == "v2"` and `default_config_hash == "22b5f79b11711df6"` before use.
- Before this file was written, the only things looked at were generation progress and graph/level structure. No S1b
  model was fit.

## 2. Observed nodes and discretisation (replaces Stage 1 §1.2 discretisation)

There are 28 observed nodes, in `gt_directed.csv` column order. Discretisation:

| variable | states |
|---|---|
| `Age`, `Hemoglobin` | training-row quartiles (as Stage 1) |
| `Diagnosis_Year` | ≤2017, 2018–2020, ≥2021 |
| `HRD_Score` | 0–14, 15–24, 25–41, ≥42 |
| `Tumor_Size_cm` | ≤4.0, 4.1–5.0, 5.1–6.0, ≥6.1 (cuts 4.05/5.05/6.05) |
| `SCC_Ag` (ng/mL) | ≤1.5, 1.6–4.0, 4.1–10.0, >10.0 (cuts 1.55/4.05/10.05) |
| `CA125` (U/mL) | ≤15, 16–35, >35 (cuts 15.5/35.5) |
| `Cisplatin_Cycles` | 0–3, 4, 5, 6 |
| `FIGO_Stage` | 8 FIGO 2018 levels |
| `Node_Status`, `PD_L1_CPS`, `Histology`, `Treatment` | 3 levels |
| `HPV_Genotype` | 4 levels |
| binaries | 0/1 |

These cuts are clinical (SCC-Ag 1.5 and CA-125 35 are the reference limits) and fixed here. Except for the quartiles,
none of them is chosen from data.

**Hidden cells.**
- Genomic columns are masked where `Panel_Ordered = 0`. `PD_L1_CPS` is masked where `PDL1_Ordered = 0`.
- Exact enumeration covers at most 2⁷ × 4 × 3 = 1,536 configurations per row, plus the target.
- Both indicator nodes are evidence wherever they are nodes of the BN.

## 3. Methods (changes to Stage 1 §1.3–1.4)

**BNs.**
- **BN-G1**: `gt_directed.csv` over the 28 nodes, with both indicator nodes. This is the primary method.
- **BN-G2**: the oracle I-map over the 28 observed nodes, built as in Stage 1.
- **B3**: G1 with **both** indicator nodes and their edges removed.
- **BN-G3**: latent U, 3 states. Exploratory, run only on the 6 primary cells with seeds 1–10. It may be dropped
  for runtime; any omission is reported.
- **`bn_g1_complete`**: as in Stage 1.

**Baselines.**
- **B1 / B2 features**: as Stage 1, extended to v2.
  - Numerics, standardised on training rows: `Age`, `Diagnosis_Year`, `Hemoglobin`, `HRD_Score`, `Tumor_Size_cm`,
    log `SCC_Ag`, log `CA125`, `Cisplatin_Cycles`.
  - Binaries as 0/1.
  - One-hot (reference dropped): `HPV_Genotype`, `Histology`, `FIGO_Stage` (8), `Node_Status`, `PD_L1_CPS`,
    `Treatment`.
  - `Treatment` × every other feature.
  - Neither indicator is a feature.
  - Masked genomic cells and masked `PD_L1_CPS` one-hot cells are filled with the fitting rows' observed means.
- **B2**: complete case on the **genomic panel** (`Panel_Ordered == 1` training rows). `PD_L1_CPS` is mean-filled.
  Requiring both tests would leave almost no pre-2021 rows. That stricter variant, **B2s** (`Panel_Ordered == 1` and
  `PDL1_Ordered == 1`), is exploratory.
- **B1d / B2d**: as in Amendment 1, on the v2 discretised features.
- **`routine_logit_cc`** (E2 baseline): main effects of every observed column except the 8 genomic columns,
  `PD_L1_CPS` and both indicators. Fit on `Panel_Ordered == 1` training rows.
  - For E2c it is fit instead on `PDL1_Ordered == 1` training rows.

## 4. Endpoints (additions to Stage 1 §1.5)

- **E1** (primary): `Response`, scored on `Panel_Ordered == 0` test rows. Unchanged.
- **E2a** (key secondary, decision family): HRD ≥ 42 on `Panel_Ordered == 0` test rows. Unchanged.
- **E2b** (exploratory): BRCA1_2.
- **E2c** (exploratory, new): P(`PD_L1_CPS` ≥ 1) on `PDL1_Ordered == 0` test rows, against `full_oracle.csv`.
- **New exploratory subgroup** `ANY0`: test rows missing either test.

## 5. Decision rule

Stage 1 §3 as amended by A1.1 and A1.5, applied verbatim:
- families E1-vs-B1, E1-vs-B2, E2a;
- 6 primary cells, 30 seeds, Holm within each family;
- the seeds 1–10 replicate is reported.

The comparison with v1 (Stage 1) is descriptive only.

## 6. Prior (stated before results)

v2's validation ceilings (b) and (c) are both about AUROC 0.836. The panel again carries little information about
`Response`, and PD-L1 acts only through the rare ICI arm (about 2% of patients).

- **E1:** not testable about 65%, not supported about 20%, mixed about 10%, supported ≤ 5%.
- **E2a:** v1 was mixed (5 of 6 cells supported). v2 adds no routine predictor of HRD.
  - Supported about 30%, mixed about 45%, not supported about 20%, not testable about 5%.
  - The MNAR 0.5 cell is again the most likely failure.
- **G3:** I expect it to be too slow to run on all 10 seeds (about 50%).
