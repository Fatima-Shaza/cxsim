# S2 report: causal graph learning on benchmark v2

Pre-registration: `prereg/s2_structure_targets.md` (sha256 `16f62d3d…5c57a`, committed in `2bf366a` before any
primary-grid fit). Code: `pipeline/s2_structure/`. Grid: N = 4000, es = 1, MCAR/MAR/MNAR × rate 0.3/0.5, seeds 1–10
(60 runs). All 60 runs passed `benchmark_version == "v2"` and `default_config_hash == "22b5f79b11711df6"`.

**Claim (brief §3).** Compared with a scratch-trained GNN that assumes no hidden confounders, the upgraded discovery
step gives 25–45% fewer false edges (E1) and +10–20% F1 on the rare DNA-repair genes BRCA1_2, ATM, RAD51C and PALB2
(E2).

## Verdict

| Endpoint | vs DAG-GNN | vs NOTEARS-MLP | Headline (weaker of the two) |
|---|---|---|---|
| E1, false edges | not testable (6/6 cells) | **not supported** (6/6 cells) | **not supported** |
| E2, rare-gene F1 | supported (6/6 cells) | supported (6/6 cells) | **supported** |
| **Claim** | | | **partially supported** |

The contender is `boss_fci_boot`: BOSS-FCI with tiers, a mixed score and a bootstrap of 100, combined as a majority
ensemble. These verdicts follow the pre-registered rule in §6. The results are in `headline_primary.json`,
`decisions_families_primary.csv` and `decisions_cells_primary.csv`.

What the verdict means in plain terms:

- **The rare-gene F1 claim holds, by a wide margin.** BOSS-FCI reaches a rare-gene skeleton F1 of 0.88
  (MCAR/MAR) and 0.76–0.77 (MNAR). Both scratch baselines score about 0.
- **The false-edge claim fails, in the opposite direction.** BOSS-FCI makes *more* false edges, about 4.9 per graph,
  than NOTEARS-MLP (2.1–2.2). It also recovers about twice as much of the true skeleton: MAG recall is 0.51 against
  0.26. DAG-GNN cannot be tested on E1 because it barely learns anything (2.2 edges, 0 false). That leaves fewer than 2
  false edges to reduce, which is under the pre-registered testability gate.
- **The baselines do not work at this budget.** Neither scratch "GNN" learns a usable graph. DAG-GNN was run at
  epochs = 100 (pre-registered, §3.4) and has MAG recall 0.025. NOTEARS-MLP finds 25 edges but none involving the rare
  genes. The E2 "support" is therefore largely a statement that the baselines fail. It is not a measured +10–20%
  gain over a competent baseline. The claim's quoted range (+10–20%) is far exceeded, but only because the baseline is
  near zero.

### Per-cell table, primary contender `boss_fci_boot` (means over 10 seeds; Wilcoxon signed-rank, Holm-adjusted within family)

E1 is the mean number of false edges per graph (vs the true MAG skeleton). R is the per-seed relative reduction;
negative R means more false edges. E2 is rare-gene skeleton F1 and Δ is the absolute difference.

| Cell | E1 DAG-GNN | E1 NOTEARS | E1 BOSS-boot | R vs NOTEARS | E1 verdict (DAG-GNN / NOTEARS) | E2 DAG-GNN | E2 NOTEARS | E2 BOSS-boot | E2 verdict |
|---|---|---|---|---|---|---|---|---|---|
| MCAR 0.3 | 0.0 | 2.2 | 4.9 | −1.30 | NT / not sup. | 0.00 | 0.00 | 0.883 | sup. / sup. |
| MCAR 0.5 | 0.0 | 2.2 | 5.0 | −1.33 | NT / not sup. | 0.00 | 0.00 | 0.883 | sup. / sup. |
| MAR 0.3 | 0.0 | 2.1 | 4.9 | −1.38 | NT / not sup. | 0.00 | 0.00 | 0.883 | sup. / sup. |
| MAR 0.5 | 0.0 | 2.1 | 4.8 | −1.32 | NT / not sup. | 0.00 | 0.00 | 0.883 | sup. / sup. |
| MNAR 0.3 | 0.0 | 2.2 | 4.9 | −1.30 | NT / not sup. | 0.00 | 0.00 | 0.756 | sup. / sup. |
| MNAR 0.5 | 0.0 | 2.1 | 4.6 | −1.23 | NT / not sup. | 0.00 | 0.05 | 0.768 | sup. / sup. |

Holm-adjusted p = 0.012 in every testable cell, the smallest attainable with n = 10 and 6 tests.

### Secondary families (no headline weight): `boss_fci_boot` vs PC / FCI / GES

| Baseline | E1 (false edges) | E2 (rare-gene F1) |
|---|---|---|
| PC | not testable: PC makes 0.1–0.2 false edges | supported: 0.41–0.46 → 0.76–0.88, Δ +0.30 to +0.48 |
| FCI | not testable: 0.1–0.2 false edges | supported: 0.41–0.46 → 0.76–0.88, Δ +0.31 to +0.48 |
| GES | not testable: 0 false edges | supported: 0.28–0.39 → 0.76–0.88, Δ +0.38 to +0.60 |

This matches the stated prior in §8. At α = 0.01, PC and FCI are very conservative: they find about 0 false edges
but only 33–35% of the MAG skeleton. BOSS-FCI trades about 5 false edges for about 50% recall, and that recall is
concentrated on the rare-gene neighbourhood. The same E2 verdicts hold for `boss_fci` (single fit) and `grasp_fci`.
`decisions_families_primary.csv` has every contender × baseline pair.

## All learners (means over the 60 runs)

| Method | Input | False edges | Edges | MAG precision | MAG recall | MAG F1 | Rare F1 | Rare FE |
|---|---|---|---|---|---|---|---|---|
| `boss_fci_boot` (primary) | oracle | 4.85 | 49.5 | 0.902 | 0.514 | 0.655 | **0.843** | 0.30 |
| `boss_fci` (b = 0) | oracle | 5.20 | 50.8 | 0.897 | 0.525 | 0.662 | 0.819 | 0.57 |
| `boss_fci_top10` | oracle | 10.19 | 54.8 | 0.814 | 0.514 | 0.629 | 0.634 | 2.51 |
| `grasp_fci` | oracle | 5.12 | 50.7 | 0.898 | 0.524 | 0.662 | 0.814 | 0.47 |
| `pc` | oracle | 0.12 | 29.7 | 0.996 | 0.341 | 0.508 | 0.422 | 0.02 |
| `fci` | oracle | 0.12 | 28.3 | 0.996 | 0.325 | 0.489 | 0.419 | 0.02 |
| `ges` | oracle | 0.00 | 25.9 | 1.000 | 0.298 | 0.459 | 0.302 | 0.00 |
| `mvpc` | **masked** | 7.75 | 47.9 | 0.842 | 0.462 | 0.596 | 0.585 | 2.28 |
| `notears_mlp` | oracle | 2.15 | 25.0 | 0.914 | 0.264 | 0.409 | 0.008 | 0.00 |
| `dag_gnn` (epochs = 100) | oracle | 0.00 | 2.2 | 1.000 | 0.025 | 0.049 | 0.000 | 0.00 |
| `tabcausal_v3_zs` | oracle | 7.45 | 29.3 | 0.744 | 0.252 | 0.375 | 0.023 | 5.82 |
| `tabcausal_v3_tier_ci` | oracle | 0.12 | 18.5 | 0.994 | 0.213 | 0.348 | 0.039 | 0.00 |
| `tabcausal_base_zs` | oracle | 0.00 | 2.0 | 1.000 | 0.023 | 0.045 | 0.000 | 0.00 |
| `tabcausal_base_tier_ci` | oracle | 0.00 | 2.0 | 1.000 | 0.023 | 0.045 | 0.000 | 0.00 |

Per-cell means and SDs are in `summary_primary.csv`. Per-run rows, including all native `cxsim.score` metrics with a
`cx_` prefix, are in `runs_primary.csv`. That file has 840 rows (14 methods × 60 runs) and no missing fits.

### PAG metrics (vs `gt_pag_tiered`)

| Method | Arrowhead F1 | Tail F1 | Bidirected recall (PAG) | Bidirected recall (vs MAG ↔) |
|---|---|---|---|---|
| `boss_fci_boot` | 0.843 | 0.455 | 0.032 non-MNAR / 0.062 MNAR | 0.055 / 0.114 |
| `grasp_fci` | 0.828 | 0.424 | 0.043 / 0.073 | 0.053 / 0.095 |
| `boss_fci` | 0.831 | 0.425 | 0.061 overall | – |
| `fci` | 0.842 | 0.420 | 0.000 / 0.002 | 0.000 / 0.002 |

The true PAG has 11 bidirected edges (20 under MNAR). Arrowhead F1 is similar across the PAG learners. BOSS-FCI's
bootstrap gives the best tail F1. No learner recovers the latent-confounder (↔) structure in a useful way: the best
bidirected recall is about 0.06–0.11. The "accounts for hidden confounders" advantage therefore shows up as better
adjacency recall, not as identified confounding.

### Other arms

- **MVPC** runs on the masked data, the only learner that does; all others get the complete oracle values. It
  recovers 0.46 of the MAG with rare-gene F1 0.585 (0.62 non-MNAR, 0.52 MNAR). That is better than PC or FCI on the
  oracle data, but it makes about 8 false edges. It beats PC/FCI on E2 at rate 0.3 but not at rate 0.5.
- **TabCausal, zero-shot** (inference only; no code vendored). The base checkpoint is almost empty: 2 edges. The v3
  checkpoint finds 29 edges, 7.5 of them false. It misses nearly every rare-gene edge (rare F1 about 0.02). The
  tier + CI-pruning variant removes about 7 edges per graph and brings false edges down to 0.1, but rare F1 stays at
  0.04. This replicates the S1b finding: TabCausal zero-shot is not competitive on this benchmark.
- **Top-k consensus** (`boss_fci_top10`, the union of the 10 highest-consensus resamples) roughly doubles the false
  edges compared with the majority ensemble and costs 0.2 of rare-gene F1. The majority ensemble is the better summary.

## Deviations from the pre-registration

1. **Tetrad interface (implementation note, not a departure).** Before the pre-registration was written, I tried a
   faster in-JVM Java driver. It did not reproduce causal-cmd's output on the same input: 36–37 edges vs 43. I dropped
   it, and the pre-registration specifies the causal-cmd 7.6.8 CLI, called once per bootstrap resample (6,060 CLI
   calls), which is what ran.
2. **DAG-GNN budget.** In the smoke test, gcastle defaults did not finish one fit within 16 minutes, so the
   pre-registration fixes epochs = 100 with a 3,600 s cap (§3.4, committed before the grid). On the grid, fits took
   a median of 1,945 s (max 2,914 s) while 16 shared the GPU and CPU. **No fit hit the cap.** At this budget DAG-GNN is
   close to empty. The E1-vs-DAG-GNN "not testable" result is therefore partly a consequence of the budget, which the
   prior in §8 anticipated.
3. **Worker counts.** The first ~38 minutes ran with ≤ 8 CPU workers while S1b was running. After S1b finished I
   used 16 CPU + 10 GPU workers, plus a second pool of 6 DAG-GNN workers that walked the grid in reverse. Both stayed
   within the 26-worker cap. The two pools overlapped on a few DAG-GNN targets, and the later finisher overwrote the
   earlier JSON. Each fit is seeded the same way, so this does not change the design. Run-level DAG-GNN results all
   come from a complete fit.
4. **MVPC has no wall-time cap.** It runs in-process, and §3.7 gives it no cap. Three MNAR-0.5 fits took
   4,500–6,100 s. All 60 completed.
5. **Rare-gene F1 reference.** Every learner is scored against the MAG skeleton, as the pre-registration (§4)
   specifies. For CPDAG learners the native `cx_rare_gene_f1` uses `gt_directed`, which differs under MNAR: 5 vs 7
   rare pairs. It is kept in the CSV but not used for decisions.
6. **Stored graphs.** The per-resample bootstrap JSONs were packed into `graphs/<run>/boss_fci_boot.npz` and then
   deleted. Re-scoring from the npz files reproduces `runs_primary.csv` exactly (checked, timing column aside).
   `graphs/v2_fudan_n2000_MNAR_r0.30_es1_seed1/` and `runs_smoke.csv` are the off-grid **smoke test** (N = 2000). They
   are not part of any decision.

No method failed to run. No method was substituted.

## Honest notes

- The two halves of the claim come apart. BOSS-FCI is the *denser* and *more accurate* learner: about 0.9 precision
  at about 0.5 recall. Every baseline here is sparser. "Fewer false edges" is the wrong way to measure that kind of
  advantage. At matched recall the comparison might come out differently, but this was not pre-registered and was
  not done.
- The E2 margin is large mainly because the scratch-trained baselines fail at the rare genes. A better-tuned DAG-GNN,
  run longer, would be a fairer test. It would cost about 30–60 min per fit.
- All six cells give the same verdicts. Missingness mode and rate only matter for MVPC, because the primary input is
  complete oracle values. The MNAR cells are harder because the true MAG differs there (more bidirected edges), not
  because of the masking.
- The prior (§8) gave the claim verdict "partially supported" ≈ 0.45. That is what came out.
