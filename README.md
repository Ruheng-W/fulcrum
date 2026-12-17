# Fulcrum (v0.7.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

Fulcrum asks two questions of every region of a single-cell manifold: did these cells become more or less common (differential abundance, DA), and did their gene expression change (intrinsic state shift)? It is cluster-free, has zero dataset-specific tuning knobs, and scales to 10+ million cells and 5,000+ donors on CPU or GPU.

It handles real clinical designs: multiple covariates, splines, 3+ level omnibus tests, arbitrary linear contrasts, and repeated biopsies or timepoints via `block_key`.

## Why Fulcrum?

- **Clusters hide biology.** Cluster-based pseudobulk (DESeq2/edgeR, scCODA) misses sub-cluster rare states, continuous gradients and transitional cells.
- **Neighborhood DA breaks under closure.** When one population expands 5×, Milo and CNA call 98.6–99.5% of unchanged cells falsely depleted. Fulcrum: 1.06%.
- **Abundance and expression get conflated.** Fulcrum reports both separately, with gene-level attribution for state shifts.

## How it works

1. **Quantize the manifold.** Cells are split recursively along donor-balanced principal axes with one Schwarz-BIC split rule, then softly assigned to the resulting leaves.
2. **Anchor the composition.** Label-blind spectral weights favor leaves that are distinct and replicated across donors, so an expanding population cannot shift the baseline of unchanged ones:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-\tau_{\text{comp}} L}\right)_{mm}
$$

3. **Robust gauge and shrinkage.** A Cauchy-weighted gauge fixes donor offsets, and a symmetric empirical-Bayes mixture shrinks log fold changes without bias toward expansion or depletion.
4. **Align before testing.** With `align="auto"`, each sample is matched to a leave-one-out barycenter by unbalanced optimal transport, so a pure state shift is not miscalled as abundance change.
5. **Donor-level testing.** A Poisson-lognormal GLMM with heteroscedasticity-robust variance and permutation or bootstrap nulls gives p-values and plain Benjamini–Hochberg q-values.
6. **State shifts and genes.** Streamed sparse statistics test within-leaf expression shifts and rank the genes driving them, with no dense cell × gene matrix.

## What's new in v0.7.0

- **Pivotal state-shift testing & Mundlak residualization:** Exact Box–Satterthwaite F-tail pivot and single-pass within-donor GCV-ridge unlock Hagai 2018 cross-species state shifts (0.0% → 20.8%, 54 leaves, 10 genes at FDR ≤ 0.05; 0/10 state and gene nulls) and lift Kang 2018 state detection from 89.8% to 94.9% (33 genes at FDR ≤ 0.05, up from 13).
- **Stratum-anchored & global-safe gauge:** Stage-1 offsets anchor to each donor's nuisance stratum with scaled NB2 deviance; Stage-2 Cauchy IRWLS initializes at the weighted median; multi-DoF omnibus tests now include a multivariate Cauchy Stage-2 gauge; and WFR uses an O(D M) local Voronoi radius.
- **Exact SURE & GLMM fixes:** Fixed the non-commuting SURE trace and hoisted its sandwich projection; skipped discarded ash EM on null draws (35× faster); added Fisher-scoring W₀² dispersion weighting, exact Mammen log-MGF centering, and design-based Kish df; and preserved exact permutation for pairwise categorical contrasts.
- **Block-design scaling:** Preserved v0.6.1's `block_key` contrast-space leverage and within-block rotation with faster pairwise matrix contractions.
- **Faster scaling:** 10M cells (D = 200) runs in 22.37 s GPU (was 26.45 s) at 2.16 GB VRAM; 100k cells runs in 3.69 s CPU (was 5.60 s).
- **Trade-offs vs v0.6.0 (power):** Rare 0.5% TPR is 0.358 (was 0.485) while FDP drops to 0.191 (was 0.277; AUPRC 0.535 vs 0.544); Kang DA is 17.8% (was 9.7%); Smillie state is 72.6% (was 86.0%, DA 61.1 s vs 19.0 s); Zhang DA is 47.4% (was 59.7%).
- **Trade-offs vs v0.6.0 (nulls):** Real-patient shuffles are 3/40 (was 1/40; Hagai DA 2/10, Smillie 1/10); unequal-variance DA nulls are 9/100 (9v3), 8/100 (20v10), 7/100 (6v6), and 3/100 (9v3 equal).
- Full notes in [CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install fulcrum-sc
```

Or from source:

```bash
git clone https://github.com/openevidence/fulcrum.git
cd fulcrum
pip install -e .
```

Optional CUDA acceleration, used automatically for N ≥ 50,000 or with `device="cuda"`:

```bash
pip install "fulcrum-sc[gpu]"
```

## Quickstart

```python
import anndata as ad
import fulcrum as fl

adata = ad.read_h5ad("cohort.h5ad")  # also supports backed="r" out-of-core AnnData

res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor_id",
    contrast="condition",       # or omnibus "severity", spline "bs(age, df=3)", or "severity[T.Severe] - severity[T.Mild]"
    block_key=None,             # pass "patient_id" when multiple biopsies/timepoints share a patient!
    use_rep="X_pca",            # or "X_scVI", etc.
    test_intrinsic=True,        # streamed sparse intrinsic state shifts + gene attribution
    align="auto",               # stratum/block-coupled LOO macro-WFR pullback ("none" to disable)
    device="auto",              # auto-uses CUDA GPU on large cohorts, CPU otherwise
)

print(f"DA sig: {res.da_sig.mean():.1%}, State sig: {res.state_sig.mean():.1%}")
print(res.leaf_table.head())     # Leaf-level DA & state-shift statistics
print(res.gene_table(top_n=20))  # Top genes driving intrinsic state shifts
```

For raw arrays without `AnnData`:

```python
res = fl.fit_arrays(
    Z=embedding_float32,         # (N, K)
    sample_ids=donor_array,      # (N,)
    sample_meta=donor_df,        # DataFrame indexed by donor_id
    design="~ condition + batch",
    contrast="condition",
)
```

## Benchmarks

All numbers come from the v0.7.0 benchmark suite (38/38 CPU and CUDA tests passing), using every cell in every dataset.

### Calibration and compositional closure

![Fulcrum Calibration and Closure](figures/fig1_calibration_and_closure.png)

| Null design (α = 0.05) | False-positive runs |
|---|---:|
| Imbalanced + batch, D = 24, 100 seeds | **2/100** (0.020) |
| Small D and continuous covariates, 400 seeds | **9/400** (0.0225) |
| Unequal-variance state nulls, 6 designs, 300 seeds | **24/300** (0.080) |
| Kang 2018, 8 control donors shuffled | **1/15** (0.067) |
| 40 real-patient label shuffles across 4 cohorts | **3/40** (0.075) |

**Extreme closure trap** (one population expands from 50% to 83.3%; 10 seeds Fulcrum, 3 seeds others):

| Method | Unchanged false calls | TPR | AUPRC |
|---|---:|---:|---:|
| **Fulcrum** (2.57s) | **1.06%** | 1.000 | 1.000 |
| Milo (k=30) | 98.6% | 0.008 | 0.431 |
| Milo (k=100) | 99.4% | 0.001 | 0.430 |
| CNA | 99.5% | 0.971 | 0.656 |
| Pseudobulk DESeq2 (Leiden clusters) | 3.2% | 1.000 | 1.000 |
| scCODA (56.6s MCMC) | 0.0% | — | — |

Pseudobulk DESeq2 and scCODA need discrete pre-clustering and miss embedded rare states.

### Power and abundance vs state decomposition

![Fulcrum Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark (10 seeds Fulcrum, 3 others) | Metric | **Fulcrum** | Milo (k=30) | Milo (k=100) | CNA | PB-DESeq2 |
|---|---|---:|---:|---:|---:|---:|
| Rare 0.5% subpopulation (oracle AUPRC 0.825) | AUPRC / TPR (FDP) | **0.535 / 0.358** (0.191) | 0.244 / 0.010 (0.033) | 0.153 / 0.004 (0.000) | 0.232 / 0.000 (0.000) | 0.022 / 0.000 (0.000) |
| Continuous gradient | AUPRC / TPR (null-branch FP) | **0.985 / 0.997** (0.014) | 0.966 / 0.526 (0.000) | 0.989 / 0.908 (0.000) | 0.959 / 0.914 (0.024) | 0.962 / 0.985 (0.083) |
| Extreme closure (50% → 83%) | AUPRC / TPR (unchanged FP) | **1.000 / 1.000** (0.011) | 0.431 / 0.008 (0.986) | 0.430 / 0.001 (0.994) | 0.656 / 0.971 (0.995) | 1.000 / 1.000 (0.032) |
| Multi-covariate confounded | AUPRC / TPR (FDP) | **1.000 / 0.997** (0.038) | 0.958 / 0.276 (0.003) | 0.999 / 0.972 (0.011) | 0.954 / 0.874 (0.117) | 1.000 / 1.000 (0.116) |

- **Pure abundance change:** DA TPR 0.999 with 0 false genes. **Pure state change:** 0.0000 DA FP, state TPR 0.998, gene AUPRC 1.000.
- **Shift that also moves cells in the embedding (60 seeds):** false DA falls from 97.9% with `align="none"` to 0.10% mean (0.00% median) with `align="auto"`, keeping 100.0% state TPR.
- **Kang 2018 PBMC IFN-β** (24,673 cells, 8 paired donors): 94.9% intrinsic state shift (33 genes at FDR ≤ 0.05) and 17.8% DA calls, recovering LY6E, TMSB10, IFIT3, ISG20, CXCL10, TNFSF10, ISG15, IFI6, IL1RN and GBP4.

### Held-out clinical atlases and scale

![Fulcrum Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Cohort | Cells, samples | DA time (GPU) | Main findings | Shuffled null |
|---|---|---:|---|---:|
| Stephenson 2021 COVID-19 PBMC | 59,873 (public subset), 113 patients | 13.3s | Plasmablasts up (+1.53); myeloid DCs down (-1.48); 96.8% state sig | **0/10** |
| Hagai 2018 4-species LPS | 77,642, 25 samples | 61.6s | 18.2% DA sig; 20.8% state sig (54 leaves, 10 genes at FDR ≤ 0.05) | **2/10** DA, **0/10** state, **0/10** gene |
| Smillie 2019 ulcerative colitis | 235,229, 56 samples | 61.1s | 37.0% DA sig, 72.6% state sig; mast cells up (+1.31), absorptive cells down (-0.77) | **1/10** |
| Zhang 2021 breast cancer (TNBC) | 489,490, 78 samples | 21.6s | Tumor vs blood: 47.4% DA sig; B cells (+2.43) and T cells (+1.02) enriched | **0/10** |

- **10M cells** (D = 200) in 22.37s with 2.16 GB VRAM on one GPU; 1M cells in 5.74s; 100k cells in 3.69s CPU / 2.73s GPU.
- **4M cells, 200 donors (v0.6.0):** 71.0s, 5.53 GB RAM, 100.0% TPR, 0.11% wrong-cell-type share.
- **5M cells, 5,000 donors (v0.6.0):** 6.48 GB peak RAM, 0.000% null calls.

## Limitations

- **Cell-level FDP at fuzzy boundaries.** Rare-state and gradient boundaries exceed nominal FDP (0.191 and 0.200); even a Bayes oracle is capped at AUPRC 0.825. Global-null FWER stays calibrated.
- **Very small designs.** A leaf seen only in one 3-vs-3 stratum has just 10 permutations (minimum p 0.10), so it has no state power at α = 0.05; extreme small-arm heteroscedasticity gives ~8–12% FWER.
- **Gene table is exploratory.** It is conservative on small cohorts; for formal pseudobulk DE, pair Fulcrum's leaves with a count-based DE model.
- **Alignment envelope.** Displacements of ≥ 5 SD read as new states, and global staining-intensity changes need per-slide normalization first.
- **Identical majority shifts.** If more than 50% of replicated populations shift by the same fold change, this cannot be told apart from a library-size offset without spike-ins.

<details><summary>Fixed internal constants</summary>

Fulcrum exposes zero dataset-specific tuning knobs. The main fixed conventions in `src/fulcrum/` are below, plus routine floating-point floors such as 1e-12 / 1e-30 for safe division and logs.

| Module | Fixed constants | Role |
|---|---|---|
| `quantize.py` | Top min(3, k_act) axes; 256 histogram bins; 3 deterministic EM starts (Ward, q05, q95; 35 iterations); variance floor max(0.05 v₁, 4 dx²); GPU dispatch at N ≥ 50,000 / n ≥ 16,384 | Bonferroni-corrected axis search; GPU thresholds are runtime switches computing identical math |
| `gauge.py` | Cauchy weight w / (1 + z²) with scaled NB2 deviance; 30 / 25 / 20 IRWLS max steps; 11-component (1 + 10) symmetric ash EM, 25 iterations; support weight 1 − exp(−N_eff ω_m); Kish donor fraction | Stratum-anchored Stage-1, weighted-median Stage-2 (plus q-D multivariate Cauchy), and sign-preserving shrinkage |
| `wfr.py` | r_cut(j) = 0.5 d_NN,j (co-occurrence-weighted); ε = max(global_iso, 0.05 τ_KL); 120 log-Sinkhorn iterations (tol 1e-5) | Local Voronoi midpoint scale (O(D M) memory); 5% entropic floor guarantees convergence |
| `glmm.py` | 16 damped IRLS (0.7/0.3) and 8 Laplace Newton steps; σ²₀ in [0.0, 4.0]; φ_raw ≥ 1e-4; φ_min in [1e-3, 1.0]; leverage ≤ 0.90; d₀ ≤ 1e6 | Numerical stability for the Laplace GLMM and Smyth EB |
| `calibration.py`, `intrinsic.py` | b_exact ≥ 32; tie tolerance 1e-12; leverage guards 1 − 1e-4 (HC2) and 1 − 1e-6 (LOO gene); 250 draws by default; 64 MB draw blocks; 8,192-row chunks | Exact-permutation support and memory tiling |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  version = {0.7.0},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
