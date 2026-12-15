# Fulcrum

**Parameter-free continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

`Fulcrum` is a cluster-free statistical framework that simultaneously estimates **(1) closure-invariant continuous differential abundance (DA)** and **(2) intrinsic transcriptional state shifts (with gene-level attribution)** across arbitrary multi-covariate experimental designs (`~ condition + batch + age + ...`), scaling from thousands to **10+ million cells** on CPU and CUDA GPUs with calibrated finite-sample FDR control.

---

## Motivation

1. **Cluster-based pseudobulk (`DESeq2`/`edgeR`, `scCODA`):** Partition cells into pre-computed discrete clusters before testing—missing sub-cluster rare states, continuous activation gradients, and transitional populations straddling cluster boundaries.
2. **Graph-neighborhood DA tools (`Milo`, `CNA`, `DA-seq`):** Rely on neighborhood subsampling, spatial FDR heuristics, or unanchored relative proportions. Under strong compositional closure (e.g., one large population expanding $5\times$), relative proportions of every unchanged population drop, causing **98.6–99.5% false depletion calls** across unchanged cell types. They also require tuning neighborhood size $k$ (e.g., $k=30$ vs. $k=100$ trades off rare-state sensitivity against continuous-gradient power) and scale poorly beyond 200k–500k cells.
3. **Abundance vs. expression conflation:** Standard DA methods do not decompose whether a perturbation changes cell-type abundance, alters intrinsic gene expression within cell states, or both.

---

## Mathematical Overview

`Fulcrum` derives its manifold resolution, compositional reference pivot, dispersion priors, smoothing bandwidth, and significance thresholds directly from the geometry, spectrum, and statistical null of the data:

1. **Deterministic $O(N K \log M)$ Schwarz-BIC Ward-PCA Quantization:** Recursively partitions the donor-balanced cell-state manifold ($w_i = 1/(D N_{d(i)})$) along donor-balanced principal axes, stopping via exact 1D Schwarz BIC (2-component Gaussian mixture vs. 1-component Gaussian), the Johnstone Tracy–Widom isotropic bulk edge, and the Poisson 1-cell/donor identifiability floor ($N_{\text{eff}} \omega_m \ge 1$). Continuous soft responsibilities $P_{im}$ use each leaf's measured isotropic variance and self-truncating support $1 - N_{\text{eff}}^{-1}$.
2. **Spectral-Plateau Heat-Trace Compositional Gauge:** Constructs the symmetric bipartite leaf Markov operator $S = D_M^{-1/2} (P^\top W P) D_M^{-1/2}$ ($L = I - S$) and computes dimension-free, repartition-invariant state weights at the first mesoscale local minimum $\tau_{\text{comp}}$ of $|d\log\operatorname{tr}(e^{-\tau L})/d\log\tau|$ after the intra-cluster decay peak:
   $$\tilde{v}_m(\tau_{\text{comp}}) = \frac{(e^{-\tau_{\text{comp}} L})_{mm}}{\operatorname{tr}(e^{-\tau_{\text{comp}} L})}.$$
   When a 50% population expands $5\times$ to 83.3% of all cells (64.4% balanced cell mass, causing every cell-mass-weighted gauge to flip), $\tilde{v}_m$ assigns each distinct biological state equal effective degrees of freedom ($\approx 1/11 = 9.1\%$ to the expanding state vs. $\approx 90.9\%$ to the 10 unchanged states).
3. **Two-Stage Compositional Reference Alignment:** Stage 1 fits strictly label-blind $\tilde{v}_m$-weighted zero-pseudocount Poisson–Cauchy donor offsets ($\log N_d^{\text{eff}}$) with data-driven MAD dispersion scaling; Stage 2 fits a contrast-space $\tilde{v}_m$-weighted Asymmetric Empirical Bayes Spike-and-Slab gauge ($\pi_0 \ge 1/2$, separate convex half-normal slabs on a canonical $\sqrt{2}$ grid starting at $2 \cdot \operatorname{median}(\text{se})$), **re-executed identically inside every null draw**.
4. **Exchangeable Poisson–Lognormal Laplace Score & Correlated-Noise SURE Witness:** Fits a strictly contrast-blind nuisance-only ($X_0$) QuasiPoisson–Lognormal GLMM with soft-count variance contraction $\kappa_{dm} \in (0,1]$ and exact Laplace posterior mode scores $\hat{u}_{dm}/\sigma_{0,m}^2$ (matching the Rao score near $C \approx \mu_0$ while remaining bounded on the log scale for zero-inflated tissue-exclusive states). Combines per-leaf scores with a Correlated-Noise SURE RKHS witness $H_\lambda = (I + \lambda L)^{-1}$ capped at $\lambda \le \tau_{\text{comp}}$ using exact donor-level correlated influence variance—evaluated jointly across observed and null draws in a single $(B+1, M)$ batch. Reported effect sizes use Jeffreys $1/2$ prior-stabilized Firth logFC (never used in score tests).
5. **Dual-Regime Calibration:** Uses unique within-stratum Freedman–Lane donor permutations when $B_{\text{exact}} \ge \lceil 1/\alpha \rceil + 1$ (with unsigned deduplication on balanced two-group designs), and an $X_0$-projected donor-coupled Latent-Wild Mammen golden-ratio $H_0$-PLN semi-parametric bootstrap whenever fewer than $\lceil 1/\alpha \rceil + 1$ distinct permutations exist (e.g., $D \le 6$ balanced donors at $\alpha=0.05$) or continuous covariates are present. Leave-one-draw-out octave-stratum empirical-null $p$-values and a self-calibrating cutoff $q^*$ calibrate global-null FWER/FDR at nominal $\alpha$.
6. **Gated Normal-Bundle Macro-WFR Pullback (`align="auto"`):** On unintegrated embeddings with rigid cross-donor support displacements exceeding 1 directional within-donor standard deviation $\sqrt{u_\perp^\top \Sigma_{d,c} u_\perp}$ in the normal bundle, aligns macro-lineages strictly along the normal bundle via label-blind within-donor Voronoi-midpoint unbalanced optimal transport—preserving tangential continuous DA gradients and within-cluster rare subpopulations while recording a continuous unmatched birth index $\nu_d \in [0, 1]$ (`fulcrum_birth_index`, intended for within-cohort relative ranking; background null cells can carry small non-zero values).
7. **Streaming Intrinsic State-Shift & Gene Attribution:** Removes within-leaf Simpson's paradox via local tangent-linear GCV-ridge residualization, accumulates exact $O(D^2 M)$ donor residual-expression Gram matrices over all $G$ genes (zero gene-PC truncation), and computes calibrated omnibus cell-state shift scores plus Smyth-EB moderated gene-level differential expression.

### Transparent Constant & Guard Audit

`Fulcrum` requires no user-tuned neighborhood size $k$, clustering resolution, diffusion scale, or dispersion scalar. For full transparency, all internal mathematical invariants and numerical/algorithmic guards are documented below:

| Category | Quantities |
|---|---|
| **User contract** | Target FDR `alpha` (default `0.05`), null draw budget `n_draws` (default `250`), deterministic PRNG `seed` |
| **Data-driven (estimated per dataset)** | Leaf count $M$, soft support $q_i$ (mass cut $1 - N_{\text{eff}}^{-1}$), $\tau_{\text{comp}}$, $\tilde{v}_m$, Stage-1 $\hat{s}_d^{(0)}$ & MAD scale, Stage-2 $(\hat{c}_p, \hat{\pi}_0, g_\pm)$, Smyth EB priors $(d_0, s_0^2)$, $\lambda_{\text{SURE}} \le \tau_{\text{comp}}$, GCV ridge $\lambda_{\text{GCV}}$, within-donor Voronoi midpoint $\frac{1}{2} d_{\text{inter}}$, directional normal SD $\sigma_\perp$, self-calibrated $q^*$ |
| **Dimensionless mathematical invariants** | Donor weight $1/(D N_d)$, Poisson floor $N_{\text{eff}}\omega_m \ge 1$, majority identifiability $\pi_0 \ge 1/2$, Jeffreys $1/2$ logFC prior, octave base $2$, slab grid ratio $\sqrt{2}$, Cauchy $\nu=1$, Mammen golden ratio $\varphi=(1+\sqrt{5})/2$, Schwarz BIC penalty $3\log n_{\text{eff}}$, Johnstone $TW_1$ 99.9% quantile (`3.27`) |
| **Implementation / numerical guards** | Top-3 principal axes tested per node; histogram binning (`256` bins for $n > 4096$, `128` for exact-sort EM); 1D EM variance floor (`0.0625 * v1`) and skew init (`|skew| > 0.2`); isotropic spike relative gap (`1 + 1/sqrt(K)`, `PR/K > 0.5`); candidate shortlist `max(16, ceil(2*log2(M+2)))`; discrete stratum detector (`<= 6` nuisance / `<= 4` target levels); minimum octave stratum size `8`; macro-lineage WFR cap `64` and `0.5%` donor cell floor; SURE SE ratio clip `[1e-3, 1.5]`; dispersion clip `[0, 4.0]`; Stage-2 search grids (`11` coarse / `9` golden-section / `16` EM steps); `15`-pt SURE grid, `120`-pt $\tau$ grid (from `0.25`), `36`-pt GCV grid; `95%` tail-splice quantile; hat clip `0.95`; latent residual / bootstrap clips (`±3` / `±4`); variance-match clip `[0.25, 4.0]`; `50,000`-cell GPU streaming switch; `100,000` permutation cap |

---

## Quickstart

```bash
pip install -e .
# Optional CUDA acceleration for large atlases (100k - 10M+ cells):
pip install -e ".[gpu]"
```

```python
import fulcrum as fl

# Simultaneous cluster-free differential abundance AND intrinsic transcriptional state-shift testing
res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor",
    contrast="condition",     # defaults to first non-intercept term; exact column or factor match
    use_rep="X_pca",          # auto-detects X_pca / X_scVI / X_scvi / X_harmony / X_emb
    test_intrinsic=True,      # decompose pure abundance vs intrinsic state shift
    device="auto",            # automatic CUDA GPU / CPU execution
)

# Per-cell continuous outputs written directly to adata.obs:
#   adata.obs["fulcrum_da_lfc"]        # closure-invariant log2 fold change
#   adata.obs["fulcrum_da_fdr"]        # calibrated FDR
#   adata.obs["fulcrum_da_sig"]        # significant differential abundance calls
#   adata.obs["fulcrum_birth_index"]   # continuous unmatched de novo birth index in [0, 1]
#   adata.obs["fulcrum_state_score"]   # intrinsic transcriptional state-shift score (-log10 p)
#   adata.obs["fulcrum_state_fdr"]     # calibrated intrinsic state-shift FDR
#   adata.obs["fulcrum_state_sig"]     # significant intrinsic state-shift calls

# Top intrinsic state-shift genes (Smyth-EB moderated across donors):
top_genes = res.gene_table(top_n=20)
```

---

## Benchmark Summary (`Fulcrum v0.2.0`)

All numbers below are produced directly by the locked `v0.2.0` code and persisted in verified result files. Incumbent baselines use `pertpy.tl.Milo` (`pydeseq2` solver at both `k=30` and `k=100`), `cna.tl.association` (`k=30`), `PyDESeq2` on unsupervised Leiden clusters (`resolution=0.8`), and `pertpy.tl.Sccoda`.

### 1. Null Calibration Across 555 Synthetic & Real-Patient Cohorts ($\alpha = 0.05$)

| Null Benchmark | Regime | **Fulcrum** | Milo ($k=30$) | CNA | PB-DESeq2 (Leiden) |
|---|---|---:|---:|---:|---:|
| Imbalanced + batch-confounded synthetic (24 donors, $\alpha=0.05$) | Permutation | **6 / 100 (0.060)** | 1 / 10 (0.100) | 1 / 10 (0.100) | 1 / 5 (0.200) |
| Imbalanced + batch-confounded synthetic (24 donors, $\alpha=0.10$) | Permutation | **9 / 100 (0.090)** | — | — | — |
| Small-$D$ synthetic (`D=4`, `~ condition`) | Mammen bootstrap | **4 / 100 (0.040)** | — | — | — |
| Small-$D$ synthetic (`D=6`, `~ condition`) | Mammen bootstrap | **4 / 100 (0.040)** | — | — | — |
| Small-$D$ continuous covariate (`D=10`, `~ condition + age`) | Mammen bootstrap | **6 / 100 (0.060)** | — | — | — |
| Small-$D$ multi-covariate (`D=10`, `~ condition + batch + age`) | Mammen bootstrap | **6 / 100 (0.060)** | — | — | — |
| **Combined small-$D$ bootstrap nulls** | **400 cohorts** | **20 / 400 (0.050)** | — | — | — |
| Real PBMC control-only 8-donor splits (Kang 2018) | Permutation | **0 / 15 (0.000)** | — | — | — |
| **Combined real-patient label-shuffled nulls (4 held-out cohorts)** | **40 splits** | **2 / 40 (0.050)** | 0 / 3 (Stephenson) | 0 / 3 (Stephenson) | — |

### 2. Multi-Seed Power, Compositional Closure & Decomposition (Mean Across Seeds)

| Scenario | Metric | **Fulcrum** (10 seeds) | Milo $k=30$ (3 seeds) | Milo $k=100$ (3 seeds) | CNA (3 seeds) | PB-DESeq2 (3 seeds) |
|---|---|---:|---:|---:|---:|---:|
| **Rare embedded subpopulation** (0.5%, $5\times$) | AUPRC / TPR (range; mean FDP) | **0.711 / 0.256 (0.00–0.96; FDP 0.121)** | 0.244 / 0.010 | 0.153 / 0.004 | 0.232 / 0.000 | 0.022 / 0.000 |
| **Continuous trajectory gradient** (no clusters) | AUPRC / TPR / Null-branch FP (Boundary FDP*) | **0.984 / 0.967 / 0.002 (0.141)** | 0.966 / 0.526 / 0.000 (0.007) | 0.989 / 0.908 / 0.000 (0.050) | 0.959 / 0.914 / 0.024 (0.131) | 0.962 / 0.985 / 0.083 (0.186) |
| **Extreme closure trap** ($50\% \to 83.3\%$, $5\times$; 10 unchanged) | Unchanged False Depletion / Expanded TPR | **0.000 / 0.998** | 0.986 / 0.008 | 0.994 / 0.001 | 0.995 / 0.971 | 0.032 / 1.000† |
| **Multi-covariate confounded** (`~ condition + batch + age`) | AUPRC / TPR / FDP | **1.000 / 0.996 / 0.038** | 0.958 / 0.276 / 0.003 | 0.999 / 0.972 / 0.011 | 0.954 / 0.874 / 0.117 | 1.000 / 1.000 / 0.116 |
| **Mean CPU runtime** (range across 4 scenarios, 30k cells) | Wall-clock time | **0.60–0.83 s** | 2.66–3.42 s | 5.61–7.62 s | 7.35–9.02 s | 14.2–49.7 s |

*On the continuous gradient, cells on Branch A with $0 < |\log_2\text{FC}| \le 0.5$ are genuinely tilted but labeled negative by the $|\log_2\text{FC}| > 0.5$ threshold; false calls on the truly null Branch B (`true_lfc == 0`) are **0.2%**.  
†Unsupervised Leiden clustering separates the 11 well-separated synthetic Gaussian clusters in the closure trap (as does `scCODA`: `56.6s`, `0.000` FDP, `1.000` TPR on seed 0), but fails on embedded sub-cluster shifts (AUPRC `0.022`) and continuous gradients (Null-branch FP `8.3%`).

**Abundance vs. Intrinsic Transcriptional State-Shift Decomposition:**
- **Pure abundance shift:** DA TPR `0.997` (FDP `0.000`); State-shift calls `0` (FDP `0.000`, Gene FDP `0.000`).
- **Pure intrinsic shift (aligned embedding):** DA calls `0` (FDP `0.000`); State-shift TPR `0.998` (FDP `0.000`, Gene AUPRC `1.000`, Gene FDP `0.020`).
- **Simultaneous mixed shift:** DA TPR `0.997` (FDP `0.0001`); State-shift TPR `0.998` (FDP `0.0001`, Gene AUPRC `1.000`, Gene FDP `0.057`).
- **Coupled 2.5-SD embedding-displaced pure intrinsic shift:** With `align="none"`, 100.0% of shifted cells are falsely called DA; with `align="auto"`, Normal-Bundle Macro-WFR alignment engages (`did_align=True`), dropping false DA to **0.0%** while recovering **100.0%** of state-shifted cells (Gene AUPRC `1.000`).
- **Kang 2018 paired PBMC IFN-$\beta$ (24,673 cells, 8 donors; Seurat-integrated `X_pca`):** DA significant `11.5%`, intrinsic state shift `70.2%`, top 10 genes (`gene_table(10)`, sorted by FDR then $|t|$): `IFITM2, IFIT3, LY6E, CREM, CXCL10, MT2A, OAS1, CCL8, TMSB10, SAMD9`.

![Calibration and Compositional Closure](https://raw.githubusercontent.com/openevidence/fulcrum/main/figures/fig1_calibration_and_closure.png)

![Power, Localization, and Abundance-vs-State Decomposition](https://raw.githubusercontent.com/openevidence/fulcrum/main/figures/fig2_power_and_decomposition.png)

---

### 3. Clinical & Biological Cohorts (992,497 Real Cells Evaluated Across 4 Public Datasets: 862,234 Primary Contrasts + 130,263 Smillie Null Controls)

| Public Cohort | Analyzed Cells (Samples) | Design | Real-Patient Null FWER | Runtime (DA only / DA+State) | Key Findings & Honest Caveats |
|---|---:|---|---:|---:|---|
| **Stephenson 2021** (COVID-19 PBMC, public curated 62.5k cohort) | 59,873 (113 patients) | `~ Status + Site + sex` | **0 / 10** (Milo 0/3, CNA 0/3) | **4.55s GPU / 6.25s CPU** (28.75s DA+16k-gene state) | Depletion of myeloid DCs (-1.94 log2FC), MAIT (-1.24), DCs (-1.10), gamma-delta T (-1.00) (types >= 50 cells); expansion of plasmablasts (+1.36), IgA (+1.12) & IgG (+1.05) plasma cells; 42.6% DA sig, 17.9% state sig |
| **Smillie 2019** (Ulcerative Colitis colon; Inflamed vs. Healthy) | 235,229 (56 samples; 365k total) | `~ Health + Location` | **2 / 10** (130k Non-inflamed) | **11.16s GPU** (DA) | Bounded fold changes (`[-6.51, +8.11]`): Mast (+1.96), Endothelial (+1.85), M cells (+1.70), B cells (+1.34) vs. Fibroblasts (-1.40, 13.3% sig) & Glia (-1.27, 41.3% sig); conservative overall DA sig (2.74%) due to Epi vs. LP compartment sparsity |
| **Zhang 2021** (TNBC Immunotherapy; Tumor vs. Blood) | 489,490 (78 samples) | `~ Origin + Treatment` | **0 / 10** (322k Blood) | **7.54s GPU** (ALL 489k cells) | Tumor enrichment of B (+3.57, 5.1% sig) and T (+3.06, 10.6% sig) vs. myeloid (-0.45); 7.05% DA sig overall (31.7% of cells have $|\log_2\text{FC}| > 5$, up to $+15.2$, on tissue-exclusive leaves) |
| **Hagai 2018** (4-species phagocyte LPS6; unintegrated PCA) | 77,642 (25 samples) | `~ condition + species + batch` | **0 / 10** (Unstimulated) | **13.37s GPU** (DA) / 13.99s (Full) | **Boundary case:** unintegrated cross-species LPS6 shift separates stimulated vs. unstimulated cells across leaves beyond the Voronoi midpoint (`DA_sig=28.5%`, `STATE_sig=0.0%`, 0 DE genes at FDR 5%); cross-species expression decomposition requires condition-integrated coordinates |

---

### 4. Scaling, Memory & Repeatability (Warmed, Zero OOM)

| Scale | Donors | Hardware | Runtime | Peak GPU VRAM | Repeatability (`max |diff|`) |
|---|---:|---|---:|---:|---:|
| 30,000 cells | 20–24 | CPU | **0.60–0.83 s** | — | Bit-exact (`0.00e+00`) |
| 100,000 cells | 50 | CPU | **1.57 s** | — | Bit-exact (`0.00e+00`) |
| 100,000 cells | 50 | H100 GPU | **1.03 s** | **0.21 GB** | `2.28e-14` |
| 1,000,000 cells | 100 | H100 GPU | **3.09 s** | **0.57 GB** | `4.24e-14` |
| **10,000,000 cells** | **200** | **H100 GPU** | **18.98 s** | **4.65 GB** | `5.67e-14` |

*(Compare on 30k–60k cells: Milo `k=30` 2.7–10s, Milo `k=100` 5.6–7.6s, CNA 7.4–14s, PB-DESeq2 14–50s, scCODA 56.6s. GPU-vs-GPU repeat runs agree within `~1e-14` (`2.28e-14`–`5.67e-14`); CPU-vs-GPU LFC agrees within `~1.5e-6` at 100k cells, with minor float32 tree-split boundary sensitivity at 1M+ cells and on heterogeneous real atlases.)*

![Clinical Generalization and 10M-Cell Scaling](https://raw.githubusercontent.com/openevidence/fulcrum/main/figures/fig3_clinical_and_scale.png)

---

## Honest Limitations & Tradeoffs

1. **Majority-invariance identifiability assumption ($\pi_0 \ge 1/2$ across distinct biological states):** Like every compositional method without external spike-in controls, `Fulcrum` assumes at least half of distinct biological states (weighted by Spectral-Plateau Heat-Trace $\tilde{v}_m$, not raw cell count) remain unchanged. Near the breakdown boundary (e.g., 5 of 11 states shifting identically in one direction), gauge flips can occur in a minority of cohorts; if >50% of distinct states truly shift in the same direction, absolute scale is unidentifiable without spike-in cell counts.
2. **Extreme unintegrated embedding shifts (e.g., Hagai 2018 cross-species LPS6):** When a strong perturbation shifts cells in raw unintegrated PCA past the within-donor Voronoi midpoint $\frac{1}{2} d_{\text{inter}}^{\text{within-donor}}$ (separating conditions into disjoint leaves), normal-bundle macro-WFR pullback cannot fully bridge the gap without risking cross-lineage merging—causing residual fake DA and preventing donor-rank-complete intrinsic state testing. Supplying batch/condition-integrated coordinates (as in Kang 2018 Seurat PCA or Stephenson 2021 `X_scVI`) resolves this cleanly.
3. **Conservatism on compartment-sparse cohorts:** Because `Fulcrum` enforces global-null calibration (`q*`) across all leaves simultaneously, cohorts with structurally disjoint tissue compartments (e.g., epithelial vs. lamina propria biopsies in Smillie 2019) yield biologically accurate effect-size rankings with conservative cell-level significance shares (2.7–7.1%) while holding combined real-patient null FWER at `2/40 = 0.050`.
4. **Alignment flag (`did_align`) and `birth_index` interpretation:** Because `align="auto"` evaluates every donor macro-cluster independently, `did_align` can be `True` when a small high-variance donor subset triggers minor pullback (~0.5% of cells) even on already-aligned embeddings; inspect `normal_disp` to gauge alignment magnitude. Similarly, `fulcrum_birth_index` provides strong within-cohort ranking (AUROC 1.00 on de novo tests) rather than a fixed universal cutoff.
5. **High-dimensional dense gene matrices in `test_intrinsic=True`:** For massive atlases ($N > 200\text{k}, G > 15\text{k}$), running `test_intrinsic=True` on highly variable genes (2,000–5,000 HVGs) keeps leaf-wise local GCV-ridge residualization fast and memory-bounded.

---

## Citation & License

Released under the **MIT License** (see `LICENSE` and `CITATION.cff`).
