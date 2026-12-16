# Fulcrum (`v0.4.0`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*


`Fulcrum` is a cluster-free statistical framework with **zero dataset-specific tuning knobs** (no neighborhood size $k$, clustering resolution, diffusion scale, or dispersion hyperparameter to tune) that simultaneously estimates **(1) closure-invariant continuous differential abundance (DA)** and **(2) intrinsic transcriptional state shifts (with gene-level attribution)** across arbitrary multi-covariate experimental designs (`~ condition + batch + age + ...`), scaling from thousands to **10+ million cells** on CPU and CUDA GPUs.

---

## Motivation

1. **Cluster-based pseudobulk (`DESeq2`/`edgeR`, `scCODA`):** Partition cells into pre-computed discrete clusters before testing—missing sub-cluster rare states, continuous activation gradients, and transitional populations straddling cluster boundaries.
2. **Graph-neighborhood DA tools (`Milo`, `CNA`, `DA-seq`):** Rely on neighborhood subsampling, spatial FDR heuristics, or unanchored relative proportions. Under strong compositional closure (e.g., one large population expanding $5\times$), relative proportions of every unchanged population drop, causing **98.6–99.5% false depletion calls** across unchanged cell types. They also require tuning neighborhood size $k$ (e.g., $k=30$ vs. $k=100$ trades off rare-state sensitivity against continuous-gradient power) and scale poorly beyond 200k–500k cells.
3. **Abundance vs. expression conflation:** Standard DA methods do not decompose whether a perturbation changes cell-type abundance, alters intrinsic gene expression within cell states, or both.

---

## Mathematical Overview

`Fulcrum` uses one continuous, unified mathematical pipeline across every regime—with zero regime-switching rescue ladders, zero majority-null clamps, and zero dataset-specific switches:

1. **Deterministic $O(N K \log M)$ Schwarz-BIC Ward-PCA Quantization & Bayes MAP Assignment:** Recursively partitions the donor-balanced cell-state manifold ($w_i = 1/(D N_{d(i)})$) along donor-balanced principal axes using **one unified split criterion**: exact 1D Schwarz BIC (2-component Gaussian mixture initialized deterministically from the exact weighted Ward split vs. 1-component Gaussian) with exact closed-form quadratic Bayes cut boundaries and donor-support floor $N_{\text{eff}} \omega_{\text{child}} \ge 1$. Continuous soft responsibilities $P_{im}$ use each leaf's measured isotropic variance, and hard leaf membership uses exact maximum-posterior assignment ($\arg\max_m \log P_{im}$), eliminating ancestral hyperplane spillover.
2. **Closed-Form Spectral Heat-Trace Compositional Weights:** Constructs the symmetric bipartite leaf Markov operator $S = D_M^{-1/2} (P^\top W P) D_M^{-1/2}$ ($L = I - S$) and computes dimension-free, repartition-invariant state weights at the closed-form spectral relaxation time $\tau_{\text{comp}} = \frac{\operatorname{tr}(L)}{\operatorname{tr}(L^2)} \log M$:
   $$\tilde{v}_m(\tau_{\text{comp}}) \propto \bigl(1 - e^{-N_{\text{eff}}\omega_m}\bigr)\, (e^{-\tau_{\text{comp}} L})_{mm}.$$
   When a 50% population expands $5\times$ to 83.3% of all cells (64.5% balanced cell mass), $\tilde{v}_m$ assigns each distinct biological state equal effective degrees of freedom (9.4% to the expanding state vs. 90.6% across the 10 unchanged states; theoretical $1/11 = 9.1\%$).
3. **Two-Stage Unconstrained Compositional Reference Gauge & Empirical-Bayes LogFC:** Stage 1 fits strictly label-blind $\tilde{v}_m$-weighted Poisson–Cauchy donor offsets ($\log N_d^{\text{eff}}$); Stage 2 centers each contrast via the exact row-independent $\tilde{v}_m$-weighted Cauchy/Lorentzian mode $\hat{c}_p$ (strictly identifiable with **no** hard $\pi_0 \ge 0.5$ majority clamp, so manifolds with $>50\%$ shifted states remain properly modeled) followed by one unconstrained convex asymmetric spike-and-slab Empirical Bayes pass yielding exact posterior mean log-fold changes $\mathbb{E}[\theta_m \mid \tilde{\beta}_m + \hat{c}_p, \text{se}_m]$.
4. **Exchangeable Poisson–Lognormal Laplace Score, EB-Preserving Correlated-Noise SURE Witness & Linear Expected Cell FDR:** Fits a strictly contrast-blind nuisance-only ($X_0$) QuasiPoisson–Lognormal GLMM with soft-count variance contraction $\kappa_{dm} \in (0,1]$ and exact damped-Newton Laplace posterior mode scores $\hat{u}_{dm}/\sigma_{0,m}^2$ (evaluated via the identical solver on observed and bootstrap draws). Applies textbook per-draw Smyth (2004) Empirical Bayes moderation to full-model residual dispersion, pairs leaf scores with a Correlated-Noise SURE RKHS witness $H_\lambda = (I + \lambda L)^{-1}$ using exact EB-preserving donor variance contraction $\text{SE}_{\text{SURE}} = \text{SE}_{\text{EB}} \sqrt{\text{Var}(H_\lambda \Psi) / \text{Var}(\Psi)}$, computes exact Phipson–Smyth pooled empirical $p$-values (with $10^{-12}$ IEEE-754 tie tolerance) and standard weighted Benjamini–Hochberg $q$-values, and projects linearly onto cells ($\text{FDR}_i = \sum_m P_{im} q_m$, `da_sig = da_fdr <= alpha`).
5. **Alpha-Independent Patsy-Driven Dual-Regime Calibration:** Inspects Patsy's factor metadata directly (zero unique-value magic cutoffs and zero dependence on `alpha`, so `da_fdr` and `state_fdr` are strictly invariant to `alpha`): uses exact within-stratum Freedman–Lane donor permutations whenever all nuisance and target factors are categorical with at least 32 distinct permutations (identical rule across DA and intrinsic testing, preserving exact paired permutations), and an $X_0$-projected, HC2-corrected donor-coupled Latent-Wild Mammen golden-ratio $H_0$-PLN semi-parametric bootstrap (for DA) or Langsrud (2005) donor-coupled orthogonal-subspace rotation (`U_b` Haar-uniform in the nuisance-orthogonal complement of `Q_0`, designed for paired, blocked, and continuous small-$D$ intrinsic expression designs under homoscedastic donor variance; `32` distinct permutations ensures $\ge 16$ unsigned permutations without depending on `alpha`).
6. **Smooth Continuous Normal-Bundle Macro-WFR Pullback (`align="auto"`):** Runs pure smooth KL-Unbalanced Optimal Transport (WFR Sinkhorn with marginal penalty $\tau_{\text{kl}} = (\frac{1}{2} d_{\text{inter}})^2$, zero hard cost cliff) between each donor's macro-cluster centroids and the pooled reference barycenter, projects the smooth barycentric displacement onto the normal bundle via a continuous spectral ridge filter $w_\perp(\lambda_k) = (1 + \max(\lambda_k / \lambda_{\text{med}} - 1, 0))^{-1}$, and applies the continuous positive-part James–Stein $\times$ Gaussian non-overlap shrinkage weight:
   $$w_{\text{WFR}}(d, c) = (1 - \nu_{d,c})\,\max\!\left(0,\, 1 - \frac{K_{\text{eff}}\sigma_\perp^2 / n_{dc}}{\|v_\perp\|^2}\right)\left(1 - \exp\!\left(-\frac{\|v_\perp\|^2}{2\sigma_\perp^2}\right)\right).$$
   Also outputs the continuous unmatched birth index $\nu_d \in [0, 1]$ (`fulcrum_birth_index`).
7. **Leaf-Isolated Gauss–Markov WLS Streaming Intrinsic State-Shift & Exact Simes Gene Attribution:** Removes within-leaf linear embedding trends uniformly via SVD-based GCV-ridge residualization (zero leaf-size skip cutoff), tests each leaf strictly on its own MAP-assigned cells (zero sibling-leaf borrowing) whenever algebraically estimable ($\text{df}_m \ge 1$) using contrast-blind Gauss–Markov precision weights $w_d = (\text{bio\_ratio} + n_d^{-1})^{-1}$ (maintaining homoscedasticity even under $100\times$ abundance imbalance), forms exact $O(D^2 M)$ donor residual-expression Gram matrices over all $G$ genes, calibrates via the unified global permutation / Langsrud orthogonal-rotation null with exact pooled empirical $p$-values and weighted BH $q$-values, and combines scale-invariant Sherman–Morrison leave-one-donor-out + MacKinnon–White HC3 composite Student-$t$ $p$-values (for leaves with every donor leverage $h_d < 1$, preventing 1-cell arms and single-donor outliers from collapsing residual SE) via per-gene Simes combination (reporting representative effect sizes from the smallest-$p$ leaf).

### Transparent Constant & Guard Audit

`Fulcrum` requires zero user-tuned neighborhood size $k$, clustering resolution, diffusion scale, or dispersion scalar. Key fixed constants and numerical safeguards in `src/fulcrum/` are listed below:

| Category | Quantities |
|---|---|
| **User contract** | Target FDR `alpha` (default `0.05`), null draw budget `n_draws` (default `250`), deterministic PRNG `seed`, alignment toggle `align` (`"auto"` / `"none"`) |
| **Data-driven (estimated per dataset)** | Leaf count $M$, soft support $q_i$ (mass cut $1 - N_{\text{eff}}^{-1}$), closed-form $\tau_{\text{comp}} = (\operatorname{tr} L / \operatorname{tr} L^2)\log M$, $\tilde{v}_m$, Stage-1 $\hat{s}_d^{(0)}$ & MAD scale, Stage-2 Cauchy mode $\hat{c}_p$ & unconstrained EB posterior mean, Smyth EB priors (DA), $\lambda_{\text{SURE}} \le \tau_{\text{comp}}$, GCV ridge $\lambda_{\text{GCV}}$, within-donor Voronoi scale $\frac{1}{2} d_{\text{inter}}$, spectral normal projector $P_\perp$ & $K_{\text{eff}}$, leaf Gauss–Markov `bio_ratio` |
| **Dimensionless mathematical invariants** | Donor weight $1/(D N_d)$, Poisson floor $N_{\text{eff}}\omega_m \ge 1$, Cauchy $\nu=1$, Mammen golden ratio $\varphi=(1+\sqrt{5})/2$, Haar orthogonal rotation, Schwarz BIC penalty $3\log n_{\text{eff}}$, $\chi^2_1$ median (`0.4549`), Gaussian non-overlap factor `1/2`, tie tolerance `1e-12` |
| **Fixed numerical / scaling constants** | Top-3 principal axes tested per node; 256-bin 1D histogram for $n > 256$ (exact points for $n \le 256$); 1D EM variance floor `0.01 * v1`, mixing bounds `[1e-3, 1-1e-3]`, max 30 steps; candidate shortlist `max(16, ceil(2*log2(M+2)))`; 10-point per-row slab grid `[2*se_med, max(4*se_med, max_abs)]` with 25 EM steps; 15-pt SURE grid, 36-pt GCV grid; 16 damped IRLS steps (`0.7/0.3`), 8 damped Newton Laplace steps; 80 Sinkhorn steps; exact-permutation combinatorial threshold `32` distinct permutations ($\ge 16$ unsigned permutations, alpha-independent), permutation counter cap `100,000`; dispersion cap `4.0`, variance floor `1e-4` / Laplace `1e-3`, leverage clips (`0.90` IRLS, `0.85` HC2), log-residual / bootstrap exponent clip `±4`, variance-match clip `[0.25, 4.0]`; `50,000`-cell GPU streaming threshold (speed/VRAM only, same math; explicit `device="cuda"` runs GPU at any $N$) |

---

## Quickstart

```bash
pip install fulcrum-sc
# Or from source with optional CUDA acceleration (100k - 10M+ cells):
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
#   adata.obs["fulcrum_da_lfc"]        # closure-invariant, EB-regularized log2 fold change
#   adata.obs["fulcrum_da_fdr"]        # calibrated posterior expected BH q-value
#   adata.obs["fulcrum_da_sig"]        # significant differential abundance calls (da_fdr <= alpha)
#   adata.obs["fulcrum_birth_index"]   # continuous unmatched de novo birth index in [0, 1]
#   adata.obs["fulcrum_state_score"]   # intrinsic transcriptional state-shift score (-log10 p)
#   adata.obs["fulcrum_state_fdr"]     # calibrated intrinsic state-shift FDR
#   adata.obs["fulcrum_state_sig"]     # significant intrinsic state-shift calls

# Top intrinsic state-shift genes (exact Simes combination of Smyth-EB leaf tests):
top_genes = res.gene_table(top_n=20)
```

---

## Benchmark Summary (`Fulcrum v0.4.0`)

All numbers below are produced directly by the locked `v0.4.0` code and persisted in verified JSON files. Incumbent baselines use `pertpy.tl.Milo` (`pydeseq2` solver at both `k=30` and `k=100`), `cna.tl.association` (`k=30`), `PyDESeq2` on unsupervised Leiden clusters (`resolution=0.8`), and `pertpy.tl.Sccoda`.

### 1. Null Calibration Across 555 Synthetic & Real-Patient Cohorts ($\alpha = 0.05$)

| Null Benchmark | Regime | **Fulcrum v0.4.0** | Milo ($k=30$) | CNA | PB-DESeq2 (Leiden) |
|---|---|---:|---:|---:|---:|
| Imbalanced + batch-confounded synthetic (24 donors, $\alpha=0.05$) | Permutation | **5 / 100 (0.050)** | 1 / 10 (0.100) | 1 / 10 (0.100) | 1 / 5 (0.200) |
| Imbalanced + batch-confounded synthetic (24 donors, `da_fdr <= 0.10`) | Permutation | **12 / 100 (0.120)** | — | — | — |
| Small-$D$ synthetic (`D=4`, `~ condition`) | HC2 Mammen bootstrap | **1 / 100 (0.010)** | — | — | — |
| Small-$D$ synthetic (`D=6`, `~ condition`) | HC2 Mammen bootstrap | **2 / 100 (0.020)** | — | — | — |
| Small-$D$ continuous covariate (`D=10`, `~ condition + age`) | HC2 Mammen bootstrap | **2 / 100 (0.020)** | — | — | — |
| Small-$D$ multi-covariate (`D=10`, `~ condition + batch + age`) | HC2 Mammen bootstrap | **2 / 100 (0.020)** | — | — | — |
| **Combined small-$D$ bootstrap nulls** | **400 cohorts** | **7 / 400 (0.0175)** | — | — | — |
| Real PBMC control-only 8-donor splits (Kang 2018) | Permutation | **0 / 15 (0.000)** | — | — | — |
| **Combined real-patient label-shuffled nulls (4 public cohorts)** | **40 splits** | **3 / 40 (0.075)** | 0 / 3 (Stephenson) | 0 / 3 (Stephenson) | — |

### 2. Multi-Seed Power, Compositional Closure & Decomposition (Mean Across Seeds)

| Scenario | Metric | **Fulcrum v0.4.0** (10 seeds) | Milo $k=30$ (3 seeds) | Milo $k=100$ (3 seeds) | CNA (3 seeds) | PB-DESeq2 (3 seeds) |
|---|---|---:|---:|---:|---:|---:|
| **Rare embedded subpopulation** (0.5%, $5\times$) | AUPRC / TPR (range; mean FDP) | **0.651 / 0.214 (0.00–0.98; FDP 0.206)** | 0.244 / 0.010 | 0.153 / 0.004 | 0.232 / 0.000 | 0.022 / 0.000 |
| **Continuous trajectory gradient** (no clusters) | AUPRC / TPR / Null-branch FP (Boundary FDP*) | **0.967 / 0.994 / 0.021 (0.201)** | 0.966 / 0.526 / 0.000 (0.007) | 0.989 / 0.908 / 0.000 (0.050) | 0.959 / 0.914 / 0.024 (0.131) | 0.962 / 0.985 / 0.083 (0.186) |
| **Extreme closure trap** ($50\% \to 83.3\%$, $5\times$; 10 unchanged) | Unchanged False Depletion / Expanded TPR | **0.0083 / 0.998** | 0.986 / 0.008 | 0.994 / 0.001 | 0.995 / 0.971 | 0.032 / 1.000† |
| **Multi-covariate confounded** (`~ condition + batch + age`) | AUPRC / TPR / FDP | **1.000 / 0.986 / 0.038** | 0.958 / 0.276 / 0.003 | 0.999 / 0.972 / 0.011 | 0.954 / 0.874 / 0.117 | 1.000 / 1.000 / 0.116 |
| **Mean CPU runtime** (range across 4 scenarios, 30k cells) | Wall-clock time | **0.73–1.27 s** | 2.66–3.42 s | 5.61–7.62 s | 7.35–9.02 s | 14.2–49.7 s |

*On the continuous gradient, cells on Branch A with $0 < |\log_2\text{FC}| \le 0.5$ are genuinely tilted but labeled negative by the $|\log_2\text{FC}| > 0.5$ threshold; false calls on the truly null Branch B (`true_lfc == 0`) are **2.1%**.  
†Unsupervised Leiden clustering separates the 11 well-separated synthetic Gaussian clusters in the closure trap (as does `scCODA`: `56.6s`, `0.000` FDP, `1.000` TPR on seed 0), but fails on embedded sub-cluster shifts (AUPRC `0.022`) and continuous gradients (Null-branch FP `8.3%`).

**Abundance vs. Intrinsic Transcriptional State-Shift Decomposition:**
- **Pure abundance shift:** DA TPR `0.997` (FDP `0.0000`); State-shift calls `0` (FDP `0.0000`, Gene FDP `0.000`); stays `0/20` false state calls up to $100\times$ extreme abundance expansion.
- **Pure intrinsic shift (aligned embedding):** DA calls `0` (FDP `0.0000`); State-shift TPR `0.932` (FDP `0.0000`, Gene AUPRC `1.000`, Gene FDP `0.000`).
- **Simultaneous mixed shift:** DA TPR `0.994` (FDP `0.0001`); State-shift TPR `0.989` (FDP `0.0001`, Gene AUPRC `1.000`, Gene FDP `0.000`).
- **Coupled 2.5-SD embedding-displaced pure intrinsic shift (60 seeds):** With `align="none"`, **98.0%** of shifted cells are falsely called DA; with `align="auto"`, smooth James–Stein Normal-Bundle Macro-WFR alignment drops false DA to **`1.7%` mean / `0.0%` median (`59/60` cohorts $\le 5\%$, `1/60` outlier at `100%`)** while recovering **`99.7%`** of state-shifted cells (`0.0%` other-cluster FP, Gene AUPRC `1.000`).
- **Kang 2018 paired PBMC IFN-$\beta$ (24,673 cells, 8 donors; Seurat-integrated `X_pca`):** DA significant **20.4%** (`12.0%` with `align="none"`; continuous WFR slightly shifts integrated CD14 monocytes — see Limitation 3), intrinsic state shift **82.0%**, top 10 genes (`gene_table(10)`, sorted by Simes FDR then $|t|$): `ISG20, ISG15, CCR7, IFIT3, IFI6, CXCL10, RABGAP1L, IFITM3, LY6E, TMSB10` (`0` false genes on within-cell-type expression-shuffle nulls).

![Calibration and Compositional Closure](figures/fig1_calibration_and_closure.png)

![Power, Localization, and Abundance-vs-State Decomposition](figures/fig2_power_and_decomposition.png)

---

### 3. Clinical & Biological Cohorts (992,497 Real Cells Evaluated Across 4 Public Datasets: 862,234 Primary Contrasts + 130,263 Smillie Null Controls)

| Public Cohort | Cells Evaluated (Samples) | Design | Real-Patient Null FWER | Runtime (DA only / DA+State) | Key Findings & Honest Caveats |
|---|---:|---|---:|---:|---|
| **Stephenson 2021** (COVID-19 PBMC, public curated 62.5k cohort) | 59,873 (113 patients) | `~ Status + Site + sex` | **0 / 10** (Milo 0/3, CNA 0/3) | **3.44s GPU / 4.27s CPU** (31.9s DA+state) | Significant expansion of plasmablasts (+2.10 log2FC, **76% sig**), activated CD4/CD8 T (+1.56/+1.56, 86%/65% sig), IgA plasma (+1.16) and depletion of myeloid DCs (-1.45, **53% sig**), DCs (-1.22, 43% sig), and MAIT (-0.97, **56% sig**); **6.4% DA sig**, **67.2% state sig**, **0.0% `|log2FC| > 5`** |
| **Hagai 2018** (4-species phagocyte LPS6; unintegrated PCA) | 77,642 (25 samples) | `~ condition + species + batch` | **1 / 10 DA, 0 / 10 state, 0 / 10 gene** | **11.71s GPU** (DA) / 23.6s (Full) | Fake DA held to **15.1%** (`|log2FC| > 5` is **3.8%**); leaf-isolated Gauss–Markov WLS intrinsic test detects **8.6% omnibus `STATE_sig` (23 leaves)** (`0.03%` on exact-null pig); LOO+HC3 per-gene Simes is conservative at `df = 3` (`0` genes at FDR 5%, `0/10` null splits) while ranking top candidates (`Slamf7, Olr1, Nfkbia, Rnft1, Adora2a, Ccl4, Retn, Bicc1, S100a9, Brd8`; see Limitation 2) |
| **Smillie 2019** (Ulcerative Colitis colon; Inflamed vs. Healthy) | 235,229 (56 samples; +130k null) | `~ Health + Location` | **2 / 10** (130k Non-inflamed; 4.11s) | **11.61s GPU** (DA) / 23.6s (2k HVG state) | Strong mucosal remodeling: M cells (+1.41 log2FC, **51% sig**) & Mast (+0.14) vs. depletion of Glia (-2.31, **89% sig**), Fibroblasts (-1.84, 45% sig), Stem (-1.45, **70% sig**), Cycling TA (**62% sig**), and Absorptive (-1.29, 42% sig); **25.7% DA sig**, **32.5% state sig**, **0.41% `|log2FC| > 5`** |
| **Zhang 2021** (TNBC Immunotherapy; Tumor vs. Blood) | 489,490 (78 samples) | `~ Origin + Treatment` | **0 / 10** (322k Blood) | **9.66s GPU** (ALL 489k cells) | Broad tumor-microenvironment remodeling: tumor B-cell (+0.99, **68% sig**) & T-cell (+0.27, **56.5% sig**) enrichment vs. ILC depletion (-0.77, **55% sig**); **54.5% DA sig** overall (30.6% of cells beyond `|log2FC| > 5` on tissue-exclusive populations) |

---

### 4. Scaling, Memory & Repeatability (Warmed, Zero OOM)

| Scale | Donors | Hardware | Runtime | Peak GPU VRAM | Repeatability (`max |diff|`) |
|---|---:|---|---:|---:|---:|
| 30,000 cells | 20–24 | CPU | **0.73–1.27 s** | — | Bit-exact (`0.00e+00`) |
| 100,000 cells | 50 | CPU | **2.39 s** | — | Bit-exact (`0.00e+00`) |
| 100,000 cells | 50 | H100 GPU | **1.72 s** | **0.17 GB** | `5.40e-25` |
| 1,000,000 cells | 100 | H100 GPU | **6.98 s** | **0.35 GB** | `7.44e-23` |
| **10,000,000 cells** | **200** | **H100 GPU** | **56.71 s** | **3.50 GB** | `7.43e-26` |

*(Compare on 30k–60k cells: Milo `k=30` 2.7–9.7s, Milo `k=100` 5.6–7.6s, CNA 7.4–14.1s, PB-DESeq2 14–50s, scCODA 56.6s. With `align="auto"`, `Fulcrum` runs two full quantization passes to avoid any discontinuous binary pipeline switch; passing `align="none"` on already-integrated embeddings halves runtime. GPU-vs-GPU repeat runs agree within `~1e-24`; CPU-vs-GPU LFC agrees within float32 quantization tolerance.)*

![Clinical Generalization and 10M-Cell Scaling](figures/fig3_clinical_and_scale.png)

---

## Honest Limitations & Tradeoffs

1. **Compositional mode identifiability:** Although `Fulcrum` removes any hard $\pi_0 \ge 1/2$ majority-null clamp (so manifolds where $>50\%$ of states shift in different directions remain cleanly modeled via the $\tilde{v}_m$-weighted Cauchy mode), if $>50\%$ of distinct states shift identically in the same direction with no spike-in controls, absolute scale remains fundamentally unidentifiable.
2. **Parametric gene-level Simes & stratified 3-vs-3 combinatorial floor:** Leaf-level omnibus DA and intrinsic state-shift tests are calibrated via donor-level resampling (`3/40` combined real-patient DA null splits; `0/10` Hagai state & gene nulls; `0` false genes on both Kang and Stephenson expression-shuffle nulls). Because exact permutation inference is used uniformly whenever a categorical design has $\ge 32$ global permutations (preserving exact paired permutations), any leaf restricted entirely to a single 3-vs-3 stratum has only $\binom{6}{3}/2 = 10$ distinct within-stratum permutations (exact combinatorial floor $p_{\min} = 0.10 > 0.05$; power reaches $1.00$ at 4-vs-4 or unstratified 3-vs-3). On low-df multi-species cohorts such as Hagai (`df = 3`), LOO+HC3 gene-level Simes calls `0` genes on real data and `0/10` unstimulated null splits, though within-species expression shuffles can still call ~50–85 false genes even while leaf-level `fulcrum_state_sig` stays `0.0%`; always gate hypothesis testing on `fulcrum_state_sig` and use `gene_table()` for candidate ranking. In addition, both the permutation and Langsrud orthogonal-rotation leaf state tests (as well as the per-gene table) assume equal donor-to-donor variance across conditions (homoscedasticity): balanced designs remain calibrated (`0–5%` FWER), whereas strongly unbalanced designs in which the *smaller* group has higher donor-to-donor variance (e.g., `8v4`, `9v3`, or `20v10` with $1.5\times$ larger SD in the smaller arm) exhibit inflated false state calls (`29–80%` on rotation / `82–99.5%` on permutation; conservative when the larger group is more variable).
3. **Coupled-shift alignment operating envelope:** Smooth James–Stein + Gaussian-non-overlap WFR alignment eliminates fake DA on 59/60 2.5-SD coupled shifts (`1.7%` mean, `0.0%` median). On already-integrated embeddings (e.g., Seurat-integrated Kang PBMC), passing `align="none"` avoids unnecessary pullback (Kang DA drops from `20.4%` to `12.0%`). At extreme displacements ($\ge 5\text{ SD}$), WFR pullback decays smoothly toward zero (leaving fake DA uncorrected, with `birth_index` rising to `~0.1–0.2`) so genuine de novo populations are not erroneously merged.
4. **Rare-subpopulation sensitivity vs. pure Schwarz BIC:** Using one unified Schwarz-BIC quantization criterion without extra spike-override branches gives honest, calibrated rare-subpopulation detection (0.5% embedded subpopulation: AUPRC `0.651`, TPR `0.214`, FDP `0.206`—still >20× higher TPR than Milo/CNA/PB-DESeq2, with occasional 0-TPR seeds when a tiny 0.5% subcluster sits within 2.4 SD of its parent).
5. **Within-cohort ranking for `fulcrum_birth_index` & high-dimensional dense expression:** `fulcrum_birth_index` is intended for within-cohort relative ranking rather than a universal cutoff. For massive atlases ($N > 200\text{k}, G > 15\text{k}$), running `test_intrinsic=True` on 2,000–5,000 HVGs keeps local SVD GCV-ridge residualization fast and memory-bounded.

---

## Citation & License

Released under the **MIT License** (see `LICENSE` and `CITATION.cff`).
