# Changelog

## v0.7.0 (2026-12-17)

- **Intrinsic state-shift testing:** Added single-pass Mundlak within-donor GCV-ridge residualization (preserving unaligned intrinsic shifts in independent embeddings), an exact Box–Satterthwaite / Srivastava (2005) F-tail pivot across heterogeneous donor counts and effective gene ranks, NaN masking for degenerate null draws, and smooth Smyth empirical-Bayes gene-table variance moderation (removing the discontinuity at d0 = 1e4). On Hagai 2018 (4-species LPS6), state calls rise from 0.0% (0 leaves, 0 genes) to 20.8% (54 leaves, 10 genes at FDR ≤ 0.05) with 0/10 state and 0/10 gene nulls. On Kang 2018, state calls rise from 89.8% to 94.9% (33 genes at FDR ≤ 0.05, up from 13).
- **Compositional gauge and WFR alignment:** Anchored Stage-1 donor offsets to each donor's nuisance-stratum baseline using scaled NB2 deviance (cutting two-tissue closure offset error to 0.0044); initialized Stage-2 Cauchy IRWLS at the weighted median (eliminating the -7.96 mean-init trap on asymmetric mixtures); added a multivariate Cauchy Stage-2 gauge for multi-DoF omnibus contrasts (q ≥ 2); and replaced the O(D M²) pairwise distance list in WFR with an O(D M) co-occurrence-weighted local Voronoi radius.
- **Calibration and GLMM accuracy:** Fixed the non-commuting SURE covariance trace tr(D_se⁻² H_λ Σ) and hoisted the smoothed sandwich projection out of the λ grid loop; switched null-draw gauge estimation directly to `_cauchy_mode_batch` (35.0× faster per 250 null draws); replaced single-donor squared-residual Satterthwaite df with design-based Kish df; added exact Mammen log-MGF mean centering in wild-bootstrap draws; replaced max-inside-mean dispersion averaging with Fisher-scoring inverse-variance W₀² weighting (fixing structural-zero dispersion collapse); preserved exact stratified permutation for strictly pairwise same-term categorical linear contrasts; and upgraded v0.6.1's blocked contrast-leverage helpers to pairwise `tensordot`/`matmul`.
- **Soft assignment:** Moderated leaf isotropic variances with Smyth EB, used a scale-invariant effective-rank log-determinant log(var / med_var), and selected top-q candidate leaves by exact log-posterior rather than raw squared Euclidean distance.
- **Scale:** 10M cells (D = 200) runs in 22.37 s (was 26.45 s) at 2.16 GB VRAM; 1M cells in 5.74 s (was 6.15 s); 100k cells in 3.69 s CPU (was 5.60 s) and 2.73 s GPU (was 2.86 s).
- **Trade-offs vs v0.6.0:** Rare 0.5% TPR is 0.358 (was 0.485) while FDP improves from 0.277 to 0.191 (AUPRC 0.535 vs 0.544); real-patient shuffles are 3/40 (vs 1/40); unequal-variance DA nulls are 9/100 (9v3), 8/100 (20v10), 7/100 (6v6), and 3/100 (9v3 equal); Kang DA is 17.8% (vs 9.7%); Smillie state is 72.6% (vs 86.0%) and DA 61.1 s (vs 19.0 s); Zhang DA is 47.4% (vs 59.7%).

## v0.6.1 (2026-12-17)

- Fixed within-block cluster leverage overcounting (`G_mat @ h_full`) and within-block orthogonal rotation collapse when `block_key` fixed effects are included in `X0` (#2, @birnayt). Unblocked runs remain bit-exact vs. v0.6.0.

## v0.6.0

All numbers come from the locked v0.6.0 benchmark suite (27/27 CPU and CUDA tests passing). Comparisons are against v0.5.1.

**Multiple testing**

- Cell-level and leaf-level FDR now use plain unweighted Benjamini–Hochberg q-values instead of mass-weighted BH, eliminating giant-leaf false calls on heterogeneous mega-atlases.
- 4M cells, 60 Zipf curved types, 200 donors: wrong-cell-type share falls from 38.0% to 0.11% (71.0s, 5.53 GB RAM, 100.0% TPR).
- Rare 0.5% subpopulation: TPR 0.485 and FDP 0.277 (from 0.433 / 0.318).

**Unequal-variance calibration**

- DA now uses a MacKinnon–White HC2 + Smyth empirical-Bayes + Welch–Satterthwaite t/F pivot, applied identically to observed and null draws.
- 9v3 permutation DA FWER falls from 43/100 to 8/100, and 20v10 from 17/100 to 2/100 (6v6: 6/100; 9v3 equal variance: 8/100).
- Small-arm heteroscedastic and small paired designs now sit at ~8–12% FWER, down from 31–43% for unequal variance.

**Memory and speed**

- Draw-blocked calibration caps working memory below 64 MB per block: 5M cells × 5,000 donors (~ condition + age) runs in 6.48 GB peak RAM, 8.5× below 55.3 GB, with 0.000% null calls.
- Sparse CSR soft assignment: 1M cells, 60 Zipf curved types, 100 donors in 69.7s on CPU, 1.8× faster than 126s.
- Streamed sparse intrinsic engine: 200k cells × 20,000 genes (100 donors, CPU) in 29.5s and 2.50 GB peak RAM, 4.0× faster and 4.5× lower RAM than 116s / 11.32 GB, with no dense per-leaf cell × gene matrix and native `backed="r"` AnnData support.
