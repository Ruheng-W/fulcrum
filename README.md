# Fulcrum (`v0.3.0`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Parameter-free continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*4:45 scientific explainer ([full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.3.0/FULCRUM_explainer_1080p60.mp4)).*


`Fulcrum` is a cluster-free statistical framework that simultaneously estimates **(1) closure-invariant continuous differential abundance (DA)** and **(2) intrinsic transcriptional state shifts (with gene-level attribution)** across arbitrary multi-covariate experimental designs (`~ condition + batch + age + ...`), scaling from thousands to **10+ million cells** on CPU and CUDA GPUs with calibrated finite-sample FDR control.

---

## Motivation

1. **Cluster-based pseudobulk (`DESeq2`/`edgeR`, `scCODA`):** Partition cells into pre-computed discrete clusters before testing—missing sub-cluster rare states, continuous activation gradients, and transitional populations straddling cluster boundaries.
2. **Graph-neighborhood DA tools (`Milo`, `CNA`, `DA-seq`):** Rely on neighborhood subsampling, spatial FDR heuristics, or unanchored relative proportions. Under strong compositional closure (e.g., one large population expanding $5\times$), relative proportions of every unchanged population drop, causing **98.6–99.5% false depletion calls** across unchanged cell types. They also require tuning neighborhood size $k$ (e.g., $k=30$ vs. $k=100$ trades off rare-state sensitivity against continuous-gradient power) and scale poorly beyond 200k–500k cells.
3. **Abundance vs. expression conflation:** Standard DA methods do not decompose whether a perturbation changes cell-type abundance, alters intrinsic gene expression within cell states, or both.

---

## Mathematical Overview

`Fulcrum` derives its manifold resolution, compositional reference pivot, dispersion priors, smoothing bandwidth, alignment gate, and significance thresholds directly from the geometry, spectrum, and statistical null of the data:

1. **Deterministic $O(N K \log M)$ Schwarz-BIC Ward-PCA Quantization:** Recursively partitions the donor-balanced cell-state manifold ($w_i = 1/(D N_{d(i)})$) along donor-balanced principal axes, stopping via exact 1D Schwarz BIC (2-component Gaussian mixture vs. 1-component Gaussian), the Johnstone Tracy–Widom isotropic bulk edge, and the Poisson 1-cell/donor identifiability floor ($N_{\text{eff}} \omega_m \ge 1$). Continuous soft responsibilities $P_{im}$ use each leaf's measured isotropic variance and self-truncating support $1 - N_{\text{eff}}^{-1}$.
2. **Spectral-Plateau Heat-Trace Compositional Gauge:** Constructs the symmetric bipartite leaf Markov operator $S = D_M^{-1/2} (P^\top W P) D_M^{-1/2}$ ($L = I - S$) and computes dimension-free, repartition-invariant state weights at the first mesoscale local minimum $\tau_{\text{comp}}$ of $|d\log\operatorname{tr}(e^{-\tau L})/d\log\tau|$ after the intra-cluster decay peak:
   $$\tilde{v}_m(\tau_{\text{comp}}) = \frac{(e^{-\tau_{\text{comp}} L})_{mm}}{\operatorname{tr}(e^{-\tau_{\text{comp}} L})}.$$
   When a 50% population expands $5\times$ to 83.3% of all cells (64.4% balanced cell mass, causing every cell-mass-weighted gauge to flip), $\tilde{v}_m$ assigns each distinct biological state equal effective degrees of freedom ($9.2\%$ to the expanding state vs. $90.8\%$ to the 10 unchanged states; theoretical $1/11 = 9.1\%$).
3. **Two-Stage Compositional Reference Alignment & Continuous Empirical-Bayes LogFC Shrinkage:** Stage 1 fits strictly label-blind $\tilde{v}_m$-weighted zero-pseudocount Poisson–Cauchy donor offsets ($\log N_d^{\text{eff}}$) with data-driven MAD dispersion scaling; Stage 2 fits a contrast-space $\tilde{v}_m$-weighted Asymmetric Empirical Bayes Spike-and-Slab gauge ($\pi_0 \ge 1/2$, separate convex half-normal slabs on a canonical $\sqrt{2}$ grid starting at $2 \cdot \operatorname{median}(\text{se})$), **re-executed identically inside every null draw**. Reported effect sizes apply Jeffreys $1/2$ prior-stabilized Firth logFC followed by robust $\tilde{v}_m$-weighted James–Stein Empirical Bayes shrinkage (preserving well-supported fold changes while smoothly taming noisy zero-count tissue-exclusive tails; never used in score tests).
4. **Exchangeable Poisson–Lognormal Laplace Score, Correlated-Noise SURE Witness & Geometric Bayes Cell Projection:** Fits a strictly contrast-blind nuisance-only ($X_0$) QuasiPoisson–Lognormal GLMM with soft-count variance contraction $\kappa_{dm} \in (0,1]$, Fisher-$W_0$-weighted Poisson variance floor $\phi_{\min}$, and exact Laplace posterior mode scores $\hat{u}_{dm}/\sigma_{0,m}^2$. Combines per-leaf scores with a Correlated-Noise SURE RKHS witness $H_\lambda = (I + \lambda L)^{-1}$ capped at $\lambda \le \tau_{\text{comp}}$ using exact donor-level correlated influence variance—evaluated jointly across observed and null draws in one $(B+1, M)$ batch. Per-cell calibrated FDR uses geometric log-space soft projection $\text{FDR}_i = \exp(\sum_m P_{im} \log q_m)$ with self-consistent significance $\text{FDR}_i \le \alpha$, preventing a 10% soft boundary overlap with a null leaf from extinguishing rare-subpopulation discoveries.
5. **Dual-Regime Calibration:** Uses unique within-stratum Freedman–Lane donor permutations whenever $B_{\text{exact}} \ge \lceil 1/\alpha \rceil + 1$ (with unsigned deduplication on balanced two-group designs), and an $X_0$-projected, MacKinnon–White HC2 leverage-corrected donor-coupled Latent-Wild Mammen golden-ratio $H_0$-PLN semi-parametric bootstrap whenever fewer than $\lceil 1/\alpha \rceil + 1$ distinct permutations exist (e.g., $D \le 6$ balanced donors at $\alpha=0.05$) or continuous covariates are present. Leave-one-draw-out octave-stratum empirical-null $p$-values and a self-calibrating cutoff $q^*$ calibrate global-null FWER/FDR at nominal $\alpha$.
6. **Laurent–Massart $\chi^2_{K_\perp}$-Gated Normal-Bundle Macro-WFR Pullback (`align="auto"`):** On unintegrated embeddings, extracts the pooled within-donor tangent space via the Marchenko–Pastur bulk edge and aligns macro-lineages strictly along the normal bundle using sharp dominant-partner Voronoi-midpoint unbalanced optimal transport—engaging **only** when a donor's normal displacement exceeds both 1 pooled directional SD ($\|v_\perp\| > \sigma_\perp$) and the exact multivariate Laurent–Massart $\chi^2_{K_\perp}$ tail bound ($n_{dc}\|v_\perp\|^2/\sigma_\perp^2 > K_\perp + 2\sqrt{K_\perp x} + 2x$, $x = \log(D M_{\text{macro}}/0.05)$). This eliminates spurious alignment on clean aligned manifolds (`0/500` false triggers on clean nulls) while sharply reducing fake DA on 2.5-SD embedding-displaced pure intrinsic shifts (`13.0%` mean / `0.0%` median vs. `99.9%` without alignment across 60 seeds), and records a continuous unmatched birth index $\nu_d \in [0, 1]$ (`fulcrum_birth_index`, intended for within-cohort relative ranking).
7. **Rank-Revealing Streaming Intrinsic State-Shift & Simes Gene Attribution:** Removes within-leaf Simpson's paradox via local tangent-linear GCV-ridge residualization, uses rank-revealing SVD null-space projection (automatically handling leaves restricted to one species or tissue compartment), applies a strictly contrast-blind natural-scale Wiener biological-signal filter before forming exact $O(D^2 M)$ donor residual-expression Gram matrices, calibrates heterogeneous-df leaves on a unified pivotal $-\log_{10} p_F$ scale with per-leaf Mammen fallback when a localized leaf has few present donors, and combines per-leaf Smyth-EB gene $p$-values via exact per-gene Simes combination.

### Transparent Constant & Guard Audit

`Fulcrum` requires no user-tuned neighborhood size $k$, clustering resolution, diffusion scale, or dispersion scalar. All internal mathematical invariants and implementation guards are documented below:

| Category | Quantities |
|---|---|
| **User contract** | Target FDR `alpha` (default `0.05`), null draw budget `n_draws` (default `250`), deterministic PRNG `seed` |
| **Data-driven (estimated per dataset)** | Leaf count $M$, soft support $q_i$ (mass cut $1 - N_{\text{eff}}^{-1}$), $\tau_{\text{comp}}$, $\tilde{v}_m$, Stage-1 $\hat{s}_d^{(0)}$ & MAD scale, Stage-2 $(\hat{c}_p, \hat{\pi}_0, g_\pm)$, James–Stein $\hat{\tau}_{\text{EB}}^2$, Smyth EB priors $(d_0, s_0^2)$, $\lambda_{\text{SURE}} \le \tau_{\text{comp}}$, GCV ridge $\lambda_{\text{GCV}}$, within-donor Voronoi midpoint $\frac{1}{2} d_{\text{inter}}$, pooled normal SD $\sigma_\perp$ & $K_\perp$, natural-scale Wiener gene weights, self-calibrated $q^*$ |
| **Dimensionless mathematical invariants** | Donor weight $1/(D N_d)$, Poisson floor $N_{\text{eff}}\omega_m \ge 1$, majority identifiability $\pi_0 \ge 1/2$, Jeffreys $1/2$ logFC prior, octave base $2$, slab grid ratio $\sqrt{2}$, Cauchy $\nu=1$, Mammen golden ratio $\varphi=(1+\sqrt{5})/2$, Schwarz BIC penalty $3\log n_{\text{eff}}$, Johnstone $TW_1$ 99.9% quantile (`3.27`), Laurent–Massart $\chi^2_{K_\perp}$ bound (`0.05` familywise), $\chi^2_1$ 75th-percentile factor (`1.3233`) |
| **Implementation / numerical guards** | Top-3 principal axes tested per node; histogram binning (`256` bins for $n > 4096$, `128` for exact-sort EM); 1D EM variance floor (`0.0625 * v1`) and skew init (`|skew| > 0.2`); isotropic spike relative gap (`1 + 1/sqrt(K)`, `PR/K > 0.5`); candidate shortlist `max(16, ceil(2*log2(M+2)))`; discrete stratum detector (`<= 6` nuisance / `<= 4` target levels); minimum octave stratum size `8`; macro-lineage WFR cap `64` and `0.5%` donor cell floor; SURE SE ratio clip `[1e-3, 1.5]`; dispersion clip `[0, 4.0]`; Stage-2 search grids (`11` coarse / `9` golden-section / `16` EM steps); `15`-pt SURE grid, `120`-pt $\tau$ grid (from `0.25`), `36`-pt GCV grid; `95%` tail-splice quantile; HC2 hat clip `0.85` / GLMM hat clip `0.95`; latent residual / bootstrap clips (`±3` / `±4`); variance-match clip `[0.25, 4.0]`; `50,000`-cell GPU streaming switch; `100,000` permutation cap |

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
#   adata.obs["fulcrum_da_fdr"]        # calibrated geometric-posterior FDR
#   adata.obs["fulcrum_da_sig"]        # significant differential abundance calls (da_fdr <= alpha)
#   adata.obs["fulcrum_birth_index"]   # continuous unmatched de novo birth index in [0, 1]
#   adata.obs["fulcrum_state_score"]   # intrinsic transcriptional state-shift score (-log10 p)
#   adata.obs["fulcrum_state_fdr"]     # calibrated intrinsic state-shift FDR
#   adata.obs["fulcrum_state_sig"]     # significant intrinsic state-shift calls

# Top intrinsic state-shift genes (exact Simes combination of Smyth-EB leaf tests):
top_genes = res.gene_table(top_n=20)
```

---

## Benchmark Summary (`Fulcrum v0.3.0`)

All numbers below are produced directly by the locked `v0.3.0` code and persisted in verified JSON files. Incumbent baselines use `pertpy.tl.Milo` (`pydeseq2` solver at both `k=30` and `k=100`), `cna.tl.association` (`k=30`), `PyDESeq2` on unsupervised Leiden clusters (`resolution=0.8`), and `pertpy.tl.Sccoda`.

### 1. Null Calibration & Alignment Selectivity Across 555 Synthetic & Real-Patient Cohorts ($\alpha = 0.05$)

| Null Benchmark | Regime | **Fulcrum v0.3.0** | `did_align` false triggers | Milo ($k=30$) | CNA | PB-DESeq2 (Leiden) |
|---|---|---:|---:|---:|---:|---:|
| Imbalanced + batch-confounded synthetic (24 donors, $\alpha=0.05$) | Permutation | **5 / 100 (0.050)** | **0 / 100** | 1 / 10 (0.100) | 1 / 10 (0.100) | 1 / 5 (0.200) |
| Imbalanced + batch-confounded synthetic (24 donors, $\alpha=0.10$) | Permutation | **9 / 100 (0.090)** | **0 / 100** | — | — | — |
| Small-$D$ synthetic (`D=4`, `~ condition`) | HC2 Mammen bootstrap | **5 / 100 (0.050)** | **0 / 100** | — | — | — |
| Small-$D$ synthetic (`D=6`, `~ condition`) | HC2 Mammen bootstrap | **4 / 100 (0.040)** | **0 / 100** | — | — | — |
| Small-$D$ continuous covariate (`D=10`, `~ condition + age`) | HC2 Mammen bootstrap | **7 / 100 (0.070)** | **0 / 100** | — | — | — |
| Small-$D$ multi-covariate (`D=10`, `~ condition + batch + age`) | HC2 Mammen bootstrap | **8 / 100 (0.080)** | **0 / 100** | — | — | — |
| **Combined small-$D$ bootstrap nulls** | **400 cohorts** | **24 / 400 (0.060)** | **0 / 400** | — | — | — |
| Real PBMC control-only 8-donor splits (Kang 2018) | Permutation | **0 / 15 (0.000)** | — | — | — | — |
| **Combined real-patient label-shuffled nulls (4 public cohorts)** | **40 splits** | **0 / 40 (0.000)** | — | 0 / 3 (Stephenson) | 0 / 3 (Stephenson) | — |

### 2. Multi-Seed Power, Compositional Closure & Decomposition (Mean Across Seeds)

| Scenario | Metric | **Fulcrum v0.3.0** (10 seeds) | Milo $k=30$ (3 seeds) | Milo $k=100$ (3 seeds) | CNA (3 seeds) | PB-DESeq2 (3 seeds) |
|---|---|---:|---:|---:|---:|---:|
| **Rare embedded subpopulation** (0.5%, $5\times$) | AUPRC / TPR (range; mean FDP) | **0.712 / 0.541 (0.02–0.99; FDP 0.231)** | 0.244 / 0.010 | 0.153 / 0.004 | 0.232 / 0.000 | 0.022 / 0.000 |
| **Continuous trajectory gradient** (no clusters) | AUPRC / TPR / Null-branch FP (Boundary FDP*) | **0.984 / 0.972 / 0.006 (0.164)** | 0.966 / 0.526 / 0.000 (0.007) | 0.989 / 0.908 / 0.000 (0.050) | 0.959 / 0.914 / 0.024 (0.131) | 0.962 / 0.985 / 0.083 (0.186) |
| **Extreme closure trap** ($50\% \to 83.3\%$, $5\times$; 10 unchanged) | Unchanged False Depletion / Expanded TPR | **0.002 / 1.000** | 0.986 / 0.008 | 0.994 / 0.001 | 0.995 / 0.971 | 0.032 / 1.000† |
| **Multi-covariate confounded** (`~ condition + batch + age`) | AUPRC / TPR / FDP | **1.000 / 0.999 / 0.038** | 0.958 / 0.276 / 0.003 | 0.999 / 0.972 / 0.011 | 0.954 / 0.874 / 0.117 | 1.000 / 1.000 / 0.116 |
| **Mean CPU runtime** (range across 4 scenarios, 30k cells) | Wall-clock time | **0.50–0.64 s** | 2.66–3.42 s | 5.61–7.62 s | 7.35–9.02 s | 14.2–49.7 s |

*On the continuous gradient, cells on Branch A with $0 < |\log_2\text{FC}| \le 0.5$ are genuinely tilted but labeled negative by the $|\log_2\text{FC}| > 0.5$ threshold; false calls on the truly null Branch B (`true_lfc == 0`) are **0.6%**.  
†Unsupervised Leiden clustering separates the 11 well-separated synthetic Gaussian clusters in the closure trap (as does `scCODA`: `56.6s`, `0.000` FDP, `1.000` TPR on seed 0), but fails on embedded sub-cluster shifts (AUPRC `0.022`) and continuous gradients (Null-branch FP `8.3%`).

**Abundance vs. Intrinsic Transcriptional State-Shift Decomposition:**
- **Pure abundance shift:** DA TPR `1.000` (FDP `0.0017`); State-shift calls `0` (FDP `0.0000`, Gene FDP `0.000`).
- **Pure intrinsic shift (aligned embedding):** DA calls `0` (FDP `0.0000`); State-shift TPR `1.000` (FDP `0.0006`, Gene AUPRC `1.000`, Gene FDP `0.020`).
- **Simultaneous mixed shift:** DA TPR `1.000` (FDP `0.0009`); State-shift TPR `1.000` (FDP `0.0007`, Gene AUPRC `1.000`, Gene FDP `0.057`).
- **Coupled 2.5-SD embedding-displaced pure intrinsic shift (60 seeds):** With `align="none"`, **99.9%** of shifted cells are falsely called DA; with `align="auto"`, Normal-Bundle Macro-WFR alignment engages on `59/60` cohorts, dropping false DA to **13.0% mean / 0.0% median** (`49/60` cohorts $\le 5\%$) while recovering **100.0%** of state-shifted cells (`0.0%` other-cluster FP, Gene AUPRC `1.000`).
- **Kang 2018 paired PBMC IFN-$\beta$ (24,673 cells, 8 donors; Seurat-integrated `X_pca`):** DA significant **2.4%** (down $4.8\times$ from `11.5%` in `v0.2.0`), intrinsic state shift **80.2%** (up from `70.2%`), top 10 genes (`gene_table(10)`, sorted by FDR then $|t|$): `B2M, IFIT3, ISG20, TNFSF10, IFI6, ISG15, IFI35, IFITM3, SAMD9L, MX2`.

![Calibration and Compositional Closure](figures/fig1_calibration_and_closure.png)

![Power, Localization, and Abundance-vs-State Decomposition](figures/fig2_power_and_decomposition.png)

---

### 3. Clinical & Biological Cohorts (992,497 Real Cells Evaluated Across 4 Public Datasets: 862,234 Primary Contrasts + 130,263 Smillie Null Controls)

| Public Cohort | Cells Evaluated (Samples) | Design | Real-Patient Null FWER | Runtime (DA only / DA+State) | Key Findings & Honest Caveats |
|---|---:|---|---:|---:|---|
| **Stephenson 2021** (COVID-19 PBMC, public curated 62.5k cohort) | 59,873 (113 patients) | `~ Status + Site + sex` | **0 / 10** (Milo 0/3, CNA 0/3) | **4.50s GPU / 5.93s CPU** (30.9s DA+state) | Depletion of myeloid DCs (-1.49 log2FC, 91% sig), DCs (-1.45 / -1.38, 90% sig), MAIT (-1.13, 97% sig), Treg (-0.93, 100% sig); positive LFC in plasmablasts (+0.45), IgG (+0.30) & IgA (+0.30) plasma cells; **66.6% DA sig**, **22.7% state sig**, **0.0% `|log2FC| > 5`** |
| **Hagai 2018** (4-species phagocyte LPS6; unintegrated PCA) | 77,642 (25 samples) | `~ condition + species + batch` | **0 / 10** (Unstimulated) | **13.23s GPU** (DA) / 32.5s (Full) | Fake DA reduced $3.6\times$ (`28.5% -> 7.9%`); rank-revealing SVD + Simes recovers **428 conserved LPS6 genes at FDR 5%** (`Il18bp, Serpinb2, Cxcl16, Ccl2, Ccl3, Tnfsf8, Adgre4, Mmp12`; vs. 0 in `v0.2.0`), while leaf-level omnibus `STATE_sig` remains conservative (`0.0%`) due to `df = 3` inside single-species 6-sample leaves (32.0% of cells have `|log2FC| > 5` on species-exclusive leaves) |
| **Smillie 2019** (Ulcerative Colitis colon; Inflamed vs. Healthy) | 235,229 (56 samples; +130k null) | `~ Health + Location` | **0 / 10** (130k Non-inflamed; 3.39s) | **10.89s GPU** (DA) / 23.8s (2k HVG state) | #1 expanded: M cells (+2.88 log2FC); **9.8% state sig** (null FWER tightened from `2/10` in `v0.2.0` to `0/10`); DA sig remains conservative (1.1%) due to mutually exclusive Epi vs. LP biopsies (10.1% of cells beyond `|log2FC| > 5`) |
| **Zhang 2021** (TNBC Immunotherapy; Tumor vs. Blood) | 489,490 (78 samples) | `~ Origin + Treatment` | **0 / 10** (322k Blood) | **7.39s GPU** (ALL 489k cells) | **0.19% of cells beyond `|log2FC| > 5`** (down $166\times$ from `31.7%` in `v0.2.0`!); 6.4% DA sig overall |

---

### 4. Scaling, Memory & Repeatability (Warmed, Zero OOM)

| Scale | Donors | Hardware | Runtime | Peak GPU VRAM | Repeatability (`max |diff|`) |
|---|---:|---|---:|---:|---:|
| 30,000 cells | 20–24 | CPU | **0.50–0.64 s** | — | Bit-exact (`0.00e+00`) |
| 100,000 cells | 50 | CPU | **1.73 s** | — | Bit-exact (`0.00e+00`) |
| 100,000 cells | 50 | H100 GPU | **1.04 s** | **0.21 GB** | `1.15e-14` |
| 1,000,000 cells | 100 | H100 GPU | **3.11 s** | **0.57 GB** | `2.86e-14` |
| **10,000,000 cells** | **200** | **H100 GPU** | **20.04 s** | **4.65 GB** | `4.19e-14` |

*(Compare on 30k–60k cells: Milo `k=30` 2.7–9.7s, Milo `k=100` 5.6–7.6s, CNA 7.4–14.1s, PB-DESeq2 14–50s, scCODA 56.6s. GPU-vs-GPU repeat runs agree within `~1e-14`; CPU-vs-GPU LFC agrees within `~1.5e-6` at 100k cells, with minor float32 tree-split boundary sensitivity at 1M+ cells and on heterogeneous real atlases.)*

![Clinical Generalization and 10M-Cell Scaling](figures/fig3_clinical_and_scale.png)

---

## Honest Limitations & Tradeoffs

1. **Majority-invariance identifiability assumption ($\pi_0 \ge 1/2$ across distinct biological states):** Like every compositional method without external spike-in controls, `Fulcrum` assumes at least half of distinct biological states (weighted by Spectral-Plateau Heat-Trace $\tilde{v}_m$, not raw cell count) remain unchanged. Near the breakdown boundary (e.g., 5 of 11 states shifting identically in one direction), gauge flips can occur in a minority of cohorts; if >50% of distinct states truly shift in the same direction, absolute scale is unidentifiable without spike-in cell counts.
2. **Low-df single-species / extreme unintegrated perturbations (e.g., Hagai 2018 LPS6):** On unintegrated 4-species PCA, `v0.3.0` cuts fake DA $3.6\times$ (`28.5% -> 7.9%`) and recovers 428 conserved LPS6 genes at FDR 5% (`Il18bp, Serpinb2, Cxcl16, Ccl2, Ccl3, Tnfsf8`), but leaf-level omnibus `STATE_sig` remains conservative (`0.0%`) because individual single-species leaves have only `df = 3` (6 samples per species). Supplying condition/species-integrated coordinates increases effective leaf degrees of freedom and omnibus cell-level power.
3. **Conservatism on compartment-sparse cohorts:** Because `Fulcrum` enforces global-null calibration (`q*`) across all leaves simultaneously, cohorts with structurally disjoint tissue compartments (e.g., epithelial vs. lamina propria biopsies in Smillie 2019) yield conservative cell-level DA significance shares (1.1–6.4%) while holding combined real-patient null FWER at `0/40 = 0.000`.
4. **Within-cohort ranking for `fulcrum_birth_index`:** `fulcrum_birth_index` provides strong within-cohort de novo ranking (AUROC 1.00) rather than a fixed universal cutoff, since background null cells can carry small non-zero values.
5. **High-dimensional dense gene matrices in `test_intrinsic=True`:** For massive atlases ($N > 200\text{k}, G > 15\text{k}$), running `test_intrinsic=True` on highly variable genes (2,000–5,000 HVGs) keeps leaf-wise local GCV-ridge residualization fast and memory-bounded.

---

## Citation & License

Released under the **MIT License** (see `LICENSE` and `CITATION.cff`).
