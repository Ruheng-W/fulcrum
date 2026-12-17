# Changelog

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
