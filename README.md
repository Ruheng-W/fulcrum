# Fulcrum (`v0.5.1`)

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

1. **Deterministic $O(N K \log M)$ Exact-LL 3-Start Schwarz-BIC Quantization & Bayes MAP Assignment:** Recursively partitions the donor-balanced cell-state manifold ($w_i = 1/(D N_{d(i)})$) along donor-balanced principal axes using **one unified split criterion**: exact continuous-data 1D Schwarz BIC (2-component Gaussian mixture maximized deterministically from three starts—weighted Ward, 5th-percentile, and 95th-percentile cuts—vs. 1-component Gaussian, with exact Bonferroni axis-search correction $2\log n_{\text{axes}}$ and a single exact continuous-data log-likelihood pass avoiding histogram discretization artifacts at large $N$) with closed-form quadratic Bayes cut boundaries and donor-support floor $N_{\text{eff}} \omega_{\text{child}} \ge 1$. Continuous soft responsibilities $P_{im}$ use each leaf's measured isotropic variance; hard leaf membership uses exact Bayes MAP assignment ($\arg\max_m \log P_{im}$), and cell-level FDR inherits each cell's exact MAP-leaf BH $q$-value while continuous LFCs and scores project smoothly via $P$.
2. **Donor-Replicated Spectral Heat-Trace Compositional Weights:** Constructs the symmetric bipartite leaf Markov operator $S = D_M^{-1/2} (P^\top W P) D_M^{-1/2}$ ($L = I - S$) and computes strictly label-blind, repartition-invariant gauge weights combining spectral uniqueness at $\tau_{\text{comp}} = \frac{\operatorname{tr}(L)}{\operatorname{tr}(L^2)} \log M$, within-donor Poisson support, and the Kish effective fraction of supporting donors $D_{\text{eff}}(m)/D = (\sum_d p_{dm})^2 / (D \sum_d p_{dm}^2)$:
   $$\tilde{v}_m(\tau_{\text{comp}}) \propto \bigl(1 - e^{-N_{\text{eff}}\omega_m}\bigr)\, \frac{D_{\text{eff}}(m)}{D}\, (e^{-\tau_{\text{comp}} L})_{mm}.$$
   Anchoring the compositional gauge on broadly replicated shared populations prevents donor-specific or condition-emergent islands from capturing the gauge baseline under severe asymmetric expansion/depletion while preserving exact finite-sample exchangeability under $H_0$.
3. **Unconstrained Two-Stage Compositional Gauge & Sign-Preserving Symmetric EB LogFC Shrinkage:**
   - **Stage 1 (Donor-Level Compositional Offsets):** Minimizes a $\tilde{v}_m$-weighted unit-scale Cauchy loss ($w_m / (1 + z^2)$ IRWLS, up to 30 iterations) over donor log-size factors so a single $5\times$ expanding population comprising 83% of cells (or $>50\%$ shifted manifolds) never shifts the baseline of unchanged states.
   - **Stage 2 (Unconstrained Symmetric Spike-and-Slab EB Gauge):** Finds the row-independent $\tilde{v}_m$-weighted Cauchy mode (up to 25 IRWLS steps) and fits an unconstrained 11-component symmetric zero-centered normal scale-mixture EM ($1$ point mass + $10$ zero-centered Gaussian slabs, Stephens 2017 `ash`, with **no** $\pi_0 \ge 0.5$ majority-null clamp), guaranteeing exact sign preservation ($\operatorname{sign}(\hat{\theta}_m^{\text{EB}}) = \operatorname{sign}(\hat{\beta}_m + \hat{c})$) and exact expansion-vs-depletion shrinkage symmetry.
4. **Stratum-Coupled Leave-One-Sample-Out Macro-WFR Pullback with Exact Trace James–Stein Shrinkage:** When `align="auto"` (default), `Fulcrum` aligns each sample $d$ against its **leave-one-sample-out nuisance-stratum barycenter** $\text{ref}_C^{(-d)}[s]$ (derived from Patsy's exact categorical nuisance strata—directly coupling paired treated and control samples from the same donor without any special-case paired branch, and falling back to the global leave-one-sample-out barycenter when no multi-donor stratum exists) via converged log-domain unbalanced KL-OT Sinkhorn ($\tau_{\text{KL}} = (0.5\, d_{\text{inter}})^2$, $\varepsilon = \max(\sigma_{\text{iso}}^2,\, 0.05\,\tau_{\text{KL}})$), with GPU-accelerated $O(NK)$ `scatter_add` statistics and exact multivariate positive-part James–Stein shrinkage:
   $$w_{\text{JS}} = (1 - \nu_{d,c}) \cdot \max\!\left(0,\; 1 - \frac{\frac{N_s - 1}{N_s}\,\operatorname{tr}(\Sigma_c) / n_{dc}}{\|v_{\text{disp}}\|^2}\right).$$
   Cells belonging to de novo / unmatched populations smoothly receive high `birth_index` ($\nu_{d,c} \to 1$) and zero pullback.
5. **Donor-Level Poisson-Lognormal (PLN) Laplace GLMM & Unified Calibration:** Fits a donor-level overdispersed Poisson-Lognormal Laplace GLMM (`~ condition + batch + age + ...`, identifying categorical nuisance factors strictly from Patsy's `design_info.factor_infos` metadata) with textbook per-draw Smyth Empirical-Bayes dispersion moderation and SURE-contracted donor-correlation variance scaling (`SE_EB * sqrt(var_s / var_raw)`). Calibration selects exact stratified permutations whenever all nuisance and target factors are categorical with at least 32 distinct permutations ($\ge 16$ unsigned permutations, independent of `alpha`), and otherwise uses donor-coupled HC2-scaled Mammen wild-residual bootstrap (for DA) or Langsrud (2005) donor-coupled orthogonal-subspace rotation (for small-$D$/paired/continuous intrinsic expression). Leaf $p$-values use exact Phipson–Smyth pooled empirical exceedance (with `1e-12` tie tolerance) and standard leaf-mass-weighted ($\omega_m$) Benjamini–Hochberg $q$-values.
6. **Heteroscedastic (Chung–Romano HC2) Gauss–Markov WLS Intrinsic State-Shift Test & LOO+HC3 Gene Attribution:** Conditioned strictly on each leaf's own cells (`df_m >= 1` algebraic estimability only, zero sibling-leaf borrowing), removes local embedding variation via SVD GCV-ridge regression, estimates each leaf's contrast-blind donor-to-sampling variance ratio via exact Method of Moments to form Gauss–Markov WLS precision weights $w_d = 1 / (\hat{r}_{\text{bio}} + 1 / n_d)$, and tests the full-spectrum donor residual Gram matrix using the **exact Chung–Romano (2013) MacKinnon–White HC2 studentized statistic** $T_{\text{HC2}}^2 = (u^\top G u) / \sum_d \frac{u_d^2 e_d^2}{1 - h_d}$ identically across observed and null draws—calibrating unbalanced unequal-variance (Behrens–Fisher) designs where pooled-$F$ tests fail. Gene-level attribution combines scale-invariant Sherman–Morrison leave-one-donor-out + MacKinnon–White HC3 composite Student-$t$ $p$-values via exact per-gene Simes combination.

---

## Key Fixed Constants & Numerical Conventions

`Fulcrum` exposes **zero dataset-specific tuning knobs**. The main fixed numerical conventions in `src/fulcrum/` are summarized below (plus routine floating-point floors such as `1e-12` / `1e-30` for safe division and log guards):

| Module | Key Fixed Constant(s) | Role & Justification |
|---|---|---|
| `quantize.py` | `n_axes = min(3, k_act)`, `256` histogram bins, `3` deterministic EM starts (`Ward, q05, q95`, `35` EM iters), `v_floor = max(0.05*v1, 4*dx^2)`, `N >= 50,000` / `n >= 16,384` GPU dispatch | Top-3 principal axes with exact Bonferroni $2\log n_{\text{axes}}$; 256-bin EM + single exact continuous-data LL pass (exact CPU/CUDA match on synthetic 100k; small borderline leaf rounding on complex real embeddings, e.g. ~2–3% leaf-count delta on Stephenson); GPU thresholds are pure runtime switches computing identical math. |
| `gauge.py` | Unit-scale Cauchy weight $w / (1 + z^2)$, `30` Stage-1 / `25` Stage-2 IRWLS max steps, `11`-component (`1 + 10`) symmetric ash EM (`25` max iters), `1 - exp(-N_eff * omega_m)`, Kish $D_{\text{eff}}(m)/D$ | Smooth bounded-influence Cauchy gauge, smooth Poisson & donor-replication support weights, and sign-preserving unconstrained symmetric EB shrinkage (zero `pi_0 >= 0.5` floor). |
| `wfr.py` | `r_cut = 0.5 * d_inter`, `eps = max(global_iso, 0.05 * tau_kl)`, `120` log-Sinkhorn max iters (`tol = 1e-5`) | Canonical Voronoi midpoint scale; 5% entropic floor ensures $\rho \le 0.952$ Sinkhorn convergence; pure smooth positive-part James–Stein pullback (zero hard cost cliffs or binary vetoes). |
| `glmm.py` | `16` damped IRLS (`0.7/0.3`) / `8` Laplace Newton steps, `sigma2_0 in [0.0, 4.0]`, `phi_raw >= 1e-4`, `phi_min in [1e-3, 1.0]`, `d0 <= 1e6` | Standard numerical stability & convergence bounds for Laplace GLMM and Smyth EB trigamma inversion. |
| `calibration.py` & `intrinsic.py` | `b_exact >= 32`, `tie_tol = 1e-12`, `max(h_full) < 1 - 1e-4` (HC2) / `1 - 1e-6` (LOO gene), `n_draws = 250` default | Alpha-independent exact-permutation support ($\ge 16$ unsigned permutations); float rounding tie guard; exact full-model leverage estimability guard. |

---

## Benchmarks & Empirical Proof (`v0.5.1`)

All numbers below were produced strictly from the locked `Fulcrum v0.5.1` benchmark suite (`22/22` CPU+CUDA `pytest` tests passing; all cells in each benchmark dataset evaluated and plotted without subsampling).

### 1. Calibration, Compositional Closure & Behrens–Fisher Robustness

![Fulcrum v0.5.1 Calibration and Closure](figures/fig1_calibration_and_closure.png)

- **100-Seed Synthetic Imbalanced + Batch Null ($D = 24$, $\alpha = 0.05$):** **`5/100 (0.050)`** at $\alpha = 0.05$, **`11/100 (0.110)`** at $\alpha = 0.10$; `Milo` (`1/10`), `CNA` (`1/10`), `PB-DESeq2` (`1/5`).
- **400-Seed Small-$D$ & Continuous-Covariate Bootstrap Nulls ($\alpha = 0.05$):** Combined **`6/400 (0.0150)`** (`D = 4`: `2/100`, `D = 6`: `1/100`, `D = 10 + age`: `2/100`, `D = 10 + batch + age`: `1/100`).
- **300-Seed Unbalanced Unequal-Variance (Behrens–Fisher) State Nulls ($1.5\times$ donor SD in smaller arm):** Combined **`21/300 (0.070)`** across all 6 stress designs (`9v3` perm `5/50` / rot+age `5/50`, `8v4` perm `2/50` / rot+age `1/50`, `20v10` perm `4/50` / rot+age `4/50`)—slashed from `111/300` (`20–62%` by design on these same 300 cohorts in `v0.4.0`).
- **Kang 2018 8-Donor Control-Only Shuffled Null:** **`0/15 (0.000)`**.
- **40 Real-Patient Label-Shuffled Splits Across 4 Clinical Cohorts:** **`1/40 (0.025)`** (Stephenson `0/10`, Hagai `1/10` DA [`0/10` gene, `2/10` state], Smillie `0/10`, Zhang `0/10`).
- **Extreme Compositional Closure Trap ($50\% \to 83.3\%$ expansion; 10 seeds for Fulcrum, 3 seeds for incumbents):**
  - **Fulcrum (`v0.5.1`):** **`0.98%`** unchanged false calls (`1.000` TPR, `1.000` AUPRC, `0.005` FDP) in **`1.25s`**.
  - **Milo ($k=30$):** **`98.6%`** unchanged false calls (`0.008` TPR, `0.431` AUPRC).
  - **Milo ($k=100$):** **`99.4%`** unchanged false calls (`0.001` TPR, `0.430` AUPRC).
  - **CNA:** **`99.5%`** unchanged false calls (`0.971` TPR, `0.656` AUPRC).
  - **Pseudobulk DESeq2 (Leiden clusters):** **`3.2%`** unchanged false calls (`1.000` TPR, `1.000` AUPRC; requires discrete pre-clustering and misses embedded rare states).
  - **scCODA:** **`0.0%`** false calls (`56.6s` MCMC, requires discrete pre-clustering).
- **Spectral Heat-Trace Invariance (Fig. 1D):** Under $5\times$ expansion, raw cell count puts `64.5%` of total weight on the single expanded population, whereas Fulcrum's closed-form donor-replicated spectral heat trace holds it to **`10.8%`** (`89.2%` weight across the 10 unchanged populations).

---

### 2. Multi-Seed Power & Abundance vs. Intrinsic State-Shift Decomposition

![Fulcrum v0.5.1 Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark *(10 seeds Fulcrum, 3 seeds incumbents)* | Metric | **Fulcrum `v0.5.1`** | Milo ($k=30$) | Milo ($k=100$) | CNA | PB-DESeq2 |
|---|---|---:|---:|---:|---:|---:|
| **Rare 0.5% Subpopulation** *(Bayes Oracle ceiling: AUPRC `0.825`, MAP TPR `0.669`)* | **AUPRC / TPR** *(FDP)* | **`0.549 / 0.433` *(0.318)*** | `0.244 / 0.010` *(0.033)* | `0.153 / 0.004` *(0.000)* | `0.232 / 0.000` *(0.000)* | `0.022 / 0.000` *(0.000)* |
| **Continuous Gradient** | **AUPRC / TPR** *(Null-Branch FP)* | **`0.978 / 0.999` *(0.026)*** | `0.966 / 0.526` *(0.000)* | `0.989 / 0.908` *(0.000)* | `0.959 / 0.914` *(0.024)* | `0.962 / 0.985` *(0.083)* |
| **Extreme Closure ($50\% \to 83\%$)** | **AUPRC / TPR** *(Unch. FP)* | **`1.000 / 1.000` *(0.010)*** | `0.431 / 0.008` *(0.986)* | `0.430 / 0.001` *(0.994)* | `0.656 / 0.971` *(0.995)* | `1.000 / 1.000` *(0.032)* |
| **Multi-Covariate Confounded** | **AUPRC / TPR** *(FDP)* | **`1.000 / 0.998` *(0.038)*** | `0.958 / 0.276` *(0.003)* | `0.999 / 0.972` *(0.011)* | `0.954 / 0.874` *(0.117)* | `1.000 / 1.000` *(0.116)* |

- **Rare `0.5%` Subpopulation:** `Fulcrum v0.5.1` achieves **`TPR = 0.433`** (seed range `0.00–1.00`, **`45x` higher than Milo `k=30`** and `65%` of the theoretical Bayes Oracle MAP ceiling `0.669`) using one unified 3-start Schwarz-BIC criterion with zero Tracy–Widom overrides or log-FDR hacks.
- **Abundance vs. Intrinsic Expression Decomposition (Uncoupled + 60-Seed Coupled 2.5-SD Displaced Shift):**
  - *Pure abundance:* DA `TPR = 0.999`, `FDP = 0.0003`; Intrinsic `0.0000` FP (`0` false genes).
  - *Pure intrinsic:* DA `0.0000` FP; Intrinsic `TPR = 0.994`, `FDP = 0.0003`; Gene **`AUPRC = 1.000`**, `FDP = 0.000`.
  - *Mixed:* DA `TPR = 0.999`, Intrinsic `TPR = 0.9996`; Gene **`AUPRC = 1.000`**, `FDP = 0.020`.
  - *Coupled 2.5-SD embedding-displaced pure intrinsic shift (60 seeds):* `align="none"` suffers **`98.0%`** false DA -> **`align="auto"` slashes false DA to `0.000%` mean / `0.000%` median / `0.000%` max (`60/60` seeds $\le 5\%$, `0/60 > 50%`!)** while preserving **`99.9%` state TPR**, `0.0%` other-cluster FP, and **`1.000` Gene AUPRC**.
- **Real Paired PBMC IFN-$\beta$ (`Kang 2018`, 24,673 cells, 8 paired donors, `~ label + replicate`):** Stratum-coupled leave-one-sample-out WFR slashes fake DA from **`19.8%` (`align="none"`) to `3.2%` (`align="auto"`)** with zero binary `did_align` veto while detecting **`85.5%`** intrinsic state shift and cleanly recovering canonical interferon genes (**`ISG20, B2M, LY6E, TNFSF10, IFI6, ISG15, SNX2, IFIT3, PLSCR1, OASL`**; `0` false genes under within-cell-type expression shuffle).

---

### 3. Held-Out Real Clinical Atlases & 10-Million-Cell Scaling

![Fulcrum v0.5.1 Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Held-Out Clinical Cohort | Size & Design | Runtime (GPU) | Real Biological Findings | Label-Shuffled Null |
|---|---|---:|---|---:|
| **Stephenson 2021 COVID-19 PBMC** | 59,873 cells (public subset), 113 patients (`~ Status + Site + sex`) | **`6.3s`** DA (`6.8s` CPU) · `38.8s` full | Expansion of **plasmablasts (`+1.25`, `86%` sig)** & IgG/IgA plasma (`+1.03`, `33%` sig); depletion of **myeloid DCs (`-1.20`, `74%` sig)**, DCs (`-1.16`, `65%`), MAIT (`-0.45`, `56%`); **`88.7%` state sig** (`0.0%` `\|log2FC\| > 5`) | **`0/10`** *(Milo `0/3` 9.7s; CNA `0/3` 14.1s)* |
| **Hagai 2018 4-Species Phagocyte LPS6** | 77,642 cells, 25 samples (`~ condition + species + batch`) | **`21.1s`** DA · `33.4s` full | Unintegrated 4-species (`mouse/rat/rabbit/pig`): **`21.3%` state sig (`36` leaves)**, `25.4%` DA sig (`7.3%` `\|log2FC\| > 5`); `Sod2, Parp14, 4921524J17Rik, Prpf19, Adora2a` at top | **`1/10` DA**, **`0/10` gene** (`2/10` state) |
| **Smillie 2019 Ulcerative Colitis** | 235,229 cells, 56 samples (`~ Health + Location`) | **`18.9s`** DA · `31.0s` full (2k HVGs) | **`28.8%` DA sig**, **`83.5%` state sig** (`0.0%` `\|log2FC\| > 5`); **M cells (`+0.47`, `34%` sig)** & Mast (`+1.12`) up; **Absorptive (`-1.06`, `41%` sig)**, Fibroblasts (`-0.07`, `43%`), Glia (`-1.20`, `1%`) down | **`0/10`** |
| **Zhang 2021 Breast Cancer (TNBC)** | 489,490 cells, 78 samples (`~ Origin + Treatment`) | **`13.7s`** DA | Tumor vs. Blood: **`63.9%` DA sig**; B cells (`+1.67`, `78%` sig) & T cells (`+1.62`, `71%` sig) enriched; ILC (`60%`) & Myeloid (`27%`) shifted (`30.1%` `\|log2FC\| > 5` on blood-absent tumor cells) | **`0/10`** |

- **10-Million-Cell Scaling (Warmed, single NVIDIA GPU, $K = 30$):**
  - `100,000` cells ($D = 50$): **`2.78s`** GPU (`0.17 GB` VRAM, repeat diff `2.9e-27`) / **`3.73s`** CPU (`0.00` determinism diff).
  - `1,000,000` cells ($D = 100$): **`5.47s`** GPU (`0.33 GB` VRAM, repeat diff `1.7e-24`).
  - `10,000,000` cells ($D = 200$): **`22.37s`** GPU (**`2.16 GB`** peak VRAM, zero OOM, repeat diff `1.7e-25`).

---

## Honest Limitations

1. **Cell-Level Boundary FDP on Rare Subpopulations & Gradients:** In `rare_0.5pct` (`FDP = 0.318`) and `gradient` (`FDP = 0.223`), cell-level FDP exceeds nominal `0.05` due to unavoidable Gaussian overlap at the Bayes boundary of an embedded 2.35-SD rare subpopulation (even an omniscient Bayes Oracle knowing all 11 true Gaussian centers and priors is bounded at `AUPRC = 0.825`, `MAP TPR = 0.669`, and `TPR = 0.356` at `FDP <= 0.05`). Global-null FWER remains calibrated (`5/100`, `6/400`, `1/40` real-patient DA nulls).
2. **Combinatorial Floor on Stratified 3-vs-3 Designs, Small-Arm Heteroscedasticity & Low-df Gene Conservatism:** Exact stratified permutation testing (`b_exact >= 32` across strata) preserves paired/multi-stratum FWER, but a leaf supported solely within one 3-vs-3 stratum has $\binom{6}{3}/2 = 10$ unsigned permutations ($p_{\min} = 0.10 > 0.05$), yielding zero omnibus state power at $\alpha = 0.05$ (`1.00` at 4-vs-4 or unstratified 3-vs-3). Under extreme unbalanced unequal variance (`9v3 + age`, $1.5\times$ SD in the 3-donor arm), rotation FWER sits mildly above nominal (`~6.6–10%` vs `5%`). At `df = 3` (Hagai 2018), the LOO+HC3 composite Student-$t$ gene table is conservative (`1` gene at FDR 5%, `0/10` shuffled gene null splits) while omnibus state testing detects `21.3%` (`36` leaves; `2/10` unstimulated state null splits).
3. **WFR Alignment Envelope Beyond Inter-Cluster Midpoint (`>= 5 SD`):** Because the smooth KL-UOT unbalanced transport scale is anchored at the canonical Voronoi midpoint $r_{\text{cut}} = 0.5\, d_{\text{inter}}$ (`~5 SD` when clusters sit `10 SD` apart), pure intrinsic shifts of `1–4 SD` are pulled back cleanly (`0.0%` mean / `0.0%` max fake DA at `2.5 SD`), whereas displacements exceeding $r_{\text{cut}}$ (`>= 5 SD`) progressively separate from the transport kernel and revert to unmatched DA calls (as intended to distinguish genuinely novel/de novo cell states).
4. **Tissue-Exclusive LogFC Magnitudes & Identical Unidirectional Majority Shifts:** On extreme tissue-exclusive contrasts (e.g., Zhang 2021 tumor vs. blood, where tumor-resident states have near-zero blood counts), `30.1%` of cells carry `|log2FC| > 5`. While removing the $\pi_0 \ge 0.5$ clamp and adding Kish donor-replication weighting resolve asymmetric expansion/depletion gauge drift in heterogeneous disease tissues, a manifold in which $>50\%$ of broadly replicated populations shift by the exact same unidirectional fold change remains mathematically unidentifiable from a global library-size offset without external spike-in controls.

---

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

Optional CUDA GPU acceleration (automatically detected for $N \ge 50{,}000$ or `device="cuda"`):

```bash
pip install "fulcrum-sc[gpu]"
```

---

## Quickstart

```python
import anndata as ad
import fulcrum as fl

adata = ad.read_h5ad("cohort.h5ad")

res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor_id",
    contrast="condition",
    use_rep="X_pca",       # or "X_scVI", etc.
    test_intrinsic=True,   # also test intrinsic transcriptional state shifts + gene attribution
    align="auto",          # stratum-coupled LOO macro-WFR pullback ("none" to disable)
    device="auto",         # auto-uses CUDA GPU on large cohorts, CPU otherwise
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

---

## License & Citation

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `CITATION.cff` for citation details.
