# Fulcrum (`v0.6.0`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

`Fulcrum` is a cluster-free statistical framework with **zero dataset-specific tuning knobs** (no neighborhood size $k$, clustering resolution, diffusion scale, or dispersion hyperparameter to tune) that simultaneously estimates **(1) closure-invariant continuous differential abundance (DA)** and **(2) intrinsic transcriptional state shifts (with gene-level attribution)** across arbitrary clinical designs (multi-covariate, continuous splines, 3+ level omnibus tests, arbitrary linear contrast vectors, and nested repeated biopsies/timepoints via `block_key`), scaling from thousands to **10+ million cells and 5,000+ donors** on CPU and CUDA GPUs (including `backed="r"` out-of-core `AnnData`).

---

## Motivation

1. **Cluster-based pseudobulk (`DESeq2`/`edgeR`, `scCODA`):** Partition cells into pre-computed discrete clusters before testing—missing sub-cluster rare states, continuous activation gradients, and transitional populations straddling cluster boundaries.
2. **Graph-neighborhood DA tools (`Milo`, `CNA`, `DA-seq`):** Rely on neighborhood subsampling, spatial FDR heuristics, or unanchored relative proportions. Under strong compositional closure (e.g., one large population expanding $5\times$), relative proportions of every unchanged population drop, causing **98.6–99.5% false depletion calls** across unchanged cell types. They also require tuning neighborhood size $k$ and scale poorly beyond 200k–500k cells or thousands of donors.
3. **Abundance vs. expression conflation:** Standard DA methods do not decompose whether a perturbation changes cell-type abundance, alters intrinsic gene expression within cell states, or both.

---

## Mathematical Overview

`Fulcrum` uses one continuous, unified mathematical pipeline across every regime—with zero regime-switching rescue ladders, zero majority-null clamps, and zero dataset-specific switches:

1. **Deterministic $O(N K \log M)$ Exact-LL 3-Start Schwarz-BIC Quantization & Sparse Soft Assignment:** Recursively partitions the donor-balanced cell-state manifold ($w_i = 1/(D N_{d(i)})$) along donor-balanced principal axes using **one unified split criterion**: exact continuous-data 1D Schwarz BIC (2-component Gaussian mixture maximized deterministically from three starts—weighted Ward, 5th-percentile, and 95th-percentile cuts—vs. 1-component Gaussian, with exact Bonferroni axis-search correction $2\log n_{\text{axes}}$ and a single exact continuous-data log-likelihood pass) with closed-form quadratic Bayes cut boundaries and donor-support floor $N_{\text{eff}} \omega_{\text{child}} \ge 1$. Continuous soft responsibilities $P_{im}$ use sparse top-$q_{\text{cand}}$ CSR accumulation on CPU and CUDA; hard leaf membership uses exact Bayes MAP assignment ($\arg\max_m \log P_{im}$), and cell-level FDR inherits each cell's exact MAP-leaf plain BH $q$-value while continuous LFCs and scores project smoothly via $P$.
2. **Donor-Replicated Spectral Heat-Trace Compositional Weights:** Constructs the symmetric bipartite leaf Markov operator $S = D_M^{-1/2} (P^\top W P) D_M^{-1/2}$ ($L = I - S$) and computes strictly label-blind, repartition-invariant gauge weights combining spectral uniqueness at $\tau_{\text{comp}} = \frac{\operatorname{tr}(L)}{\operatorname{tr}(L^2)} \log M$, within-donor Poisson support, and the Kish effective fraction of supporting donors $D_{\text{eff}}(m)/D = (\sum_d p_{dm})^2 / (D \sum_d p_{dm}^2)$:
   $$\tilde{v}_m(\tau_{\text{comp}}) \propto \bigl(1 - e^{-N_{\text{eff}}\omega_m}\bigr)\, \frac{D_{\text{eff}}(m)}{D}\, (e^{-\tau_{\text{comp}} L})_{mm}.$$
3. **Unconstrained Two-Stage Compositional Gauge & Sign-Preserving Symmetric EB LogFC Shrinkage:**
   - **Stage 1 (Donor-Level Compositional Offsets):** Minimizes a $\tilde{v}_m$-weighted unit-scale Cauchy loss ($w_m / (1 + z^2)$ IRWLS, up to 30 iterations) over donor log-size factors so a single $5\times$ expanding population comprising 83% of cells (or $>50\%$ shifted manifolds) never shifts the baseline of unchanged states.
   - **Stage 2 (Unconstrained Symmetric Spike-and-Slab EB Gauge):** Finds the row-independent $\tilde{v}_m$-weighted Cauchy mode (up to 25 IRWLS steps) and fits an unconstrained 11-component symmetric zero-centered normal scale-mixture EM ($1$ point mass + $10$ zero-centered Gaussian slabs, Stephens 2017 `ash`, with **no** $\pi_0 \ge 0.5$ majority-null clamp), guaranteeing exact sign preservation and exact expansion-vs-depletion shrinkage symmetry.
4. **$O(D)$ Stratum- & Block-Coupled Leave-One-Out Macro-WFR Pullback with Exact Trace James–Stein Shrinkage:** When `align="auto"` (default), `Fulcrum` aligns each sample $d$ against its $O(D)$-precomputed **leave-one-sample-out (or leave-one-block-out when `block_key` is set) nuisance-stratum barycenter** via converged log-domain unbalanced KL-OT Sinkhorn ($\tau_{\text{KL}} = (0.5\, d_{\text{inter}})^2$, $\varepsilon = \max(\sigma_{\text{iso}}^2,\, 0.05\,\tau_{\text{KL}})$), with GPU-accelerated $O(NK)$ `scatter_add` statistics and exact multivariate positive-part James–Stein shrinkage. Cells belonging to de novo / unmatched populations smoothly receive high `birth_index` ($\nu_{d,c} \to 1$) and zero pullback.
5. **Donor/Block-Level Poisson-Lognormal (PLN) Laplace GLMM, Heteroscedasticity-Robust Calibration & Multi-DoF Omnibus/Linear Contrasts:**
   - Validates target identifiability (`rank([X_0, X_p]) == rank(X_0) + q`, pruning redundant nuisance-only columns via pivoted QR while raising a clear `ValueError` on collinear targets such as nested `~ condition + patient`) and requires an intercept unless an explicit zero-sum difference contrast is provided.
   - Supports 1-DoF contrasts, **arbitrary linear contrast expressions/vectors** (e.g., `contrast="severity[T.Severe] - severity[T.Mild]"` or numeric vector), **multi-DoF omnibus tests** (e.g., `contrast="severity"` or `contrast="bs(age, df=3)"`), and **nested/longitudinal repeated measures** (`block_key="patient_id"` -> block-level permutations, cluster-coupled Mammen wild bootstrap, and cluster-summed HC2 sandwich variance).
   - Evaluates an exact **MacKinnon–White HC2 + Smyth EB + Welch–Satterthwaite Student-$t$/$F$ tail pivot** identically across observed and **block-streamed** null draws (capping working calibration memory at `< 64 MB/block` so `5,000` donors × `3,000` leaves runs in `< 7 GB` RAM instead of `> 300 GB` OOM), with exact Phipson–Smyth pooled empirical $p$-values and **plain unweighted Benjamini–Hochberg $q$-values** (eliminating giant-leaf false calls on heterogeneous mega-atlases).
6. **Streamed Sparse Sufficient-Statistic Intrinsic State-Shift Engine & Smyth-Moderated Gene Attribution:** Computes exact within-leaf SVD GCV-ridge residualization and donor means strictly via $O(\text{nnz} \cdot K)$ sparse sufficient statistics without ever materializing a dense `(n_m, G)` matrix (supporting `backed="r"` out-of-core `AnnData`), evaluates block/donor-coupled Chung–Romano HC2 null draws inside the leaf loop (zero stored `(M, D, D)` Gram matrices), and applies Smyth EB variance moderation (`df_m >= 2`, floored at raw `s2_eff` so large true signals are never shrunk upward) to LOO+HC3 per-gene Student-$t$ statistics combined via per-gene Simes + BH.

---

## Key Fixed Constants & Numerical Conventions

`Fulcrum` exposes **zero dataset-specific tuning knobs**. The main fixed numerical conventions in `src/fulcrum/` are summarized below (plus routine floating-point floors such as `1e-12` / `1e-30` for safe division and log guards):

| Module | Key Fixed Constant(s) | Role & Justification |
|---|---|---|
| `quantize.py` | `n_axes = min(3, k_act)`, `256` histogram bins, `3` deterministic EM starts (`Ward, q05, q95`, `35` EM iters), `v_floor = max(0.05*v1, 4*dx^2)`, `N >= 50,000` / `n >= 16,384` GPU dispatch | Top-3 principal axes with exact Bonferroni $2\log n_{\text{axes}}$ (empirically verified superior to all-axes); 256-bin EM + single exact continuous-data LL pass; sparse top-$q_{\text{cand}}$ CPU CSR accumulation; GPU thresholds are pure runtime switches computing identical math. |
| `gauge.py` | Unit-scale Cauchy weight $w / (1 + z^2)$, `30` Stage-1 / `25` Stage-2 IRWLS max steps, `11`-component (`1 + 10`) symmetric ash EM (`25` max iters), `1 - exp(-N_eff * omega_m)`, Kish $D_{\text{eff}}(m)/D$ | Smooth bounded-influence Cauchy gauge, smooth Poisson & donor-replication support weights, and sign-preserving unconstrained symmetric EB shrinkage (zero `pi_0 >= 0.5` floor). |
| `wfr.py` | `r_cut = 0.5 * d_inter`, `eps = max(global_iso, 0.05 * tau_kl)`, `120` log-Sinkhorn max iters (`tol = 1e-5`) | Canonical Voronoi midpoint scale; 5% entropic floor ensures $\rho \le 0.952$ Sinkhorn convergence; $O(D)$ stratum/block LOO barycenters with pure smooth positive-part James–Stein pullback. |
| `glmm.py` | `16` damped IRLS (`0.7/0.3`) / `8` Laplace Newton steps, `sigma2_0 in [0.0, 4.0]`, `phi_raw >= 1e-4`, `phi_min in [1e-3, 1.0]`, `h <= 0.90`, `d0 <= 1e6` | Standard numerical stability & convergence bounds for Laplace GLMM and Smyth EB trigamma inversion. |
| `calibration.py` & `intrinsic.py` | `b_exact >= 32`, `tie_tol = 1e-12`, `max(h_full) < 1 - 1e-4` (HC2) / `1 - 1e-6` (LOO gene), `n_draws = 250` default, `64 MB` draw block budget, `8,192`-row expression stream chunks | Alpha-independent exact-permutation support ($\ge 16$ unsigned permutations); exact leverage estimability guards; pure memory-tiling controls preserving deterministic repeatability. |

---

## Benchmarks & Empirical Proof (`v0.6.0`)

All numbers below were produced strictly from the locked `Fulcrum v0.6.0` benchmark suite (`27/27` CPU+CUDA `pytest` tests passing; all cells in each benchmark dataset evaluated and plotted without subsampling).

### 1. Calibration, Compositional Closure & Unequal-Variance Robustness

![Fulcrum v0.6.0 Calibration and Closure](figures/fig1_calibration_and_closure.png)

- **100-Seed Synthetic Imbalanced + Batch Null ($D = 24$, $\alpha = 0.05$):** **`4/100 (0.040)`** at $\alpha = 0.05$, **`7/100 (0.070)`** at $\alpha = 0.10$; `Milo` (`1/10`), `CNA` (`1/10`), `PB-DESeq2` (`1/5`).
- **400-Seed Small-$D$ & Continuous-Covariate Bootstrap Nulls ($\alpha = 0.05$):** Combined **`7/400 (0.0175)`** (`D = 4`: `2/100`, `D = 6`: `1/100`, `D = 10 + age`: `3/100`, `D = 10 + batch + age`: `1/100`).
- **300-Seed Unbalanced Unequal-Variance (Behrens–Fisher) State Nulls ($1.5\times$ donor SD in smaller arm):** Combined **`23/300 (0.077)`** across all 6 stress designs (`9v3` perm `5/50` / rot+age `6/50`, `8v4` perm `2/50` / rot+age `2/50`, `20v10` perm `4/50` / rot+age `4/50`).
- **Unequal-Variance DA Nulls (Smyth-HC2 + Welch–Satterthwaite pivot, $2\times$ composition SD in smaller arm):** Slashed `9v3` permutation DA FWER from `43/100` (`v0.5.1`) to **`8/100`** and `20v10` from `17/100` to **`2/100`** (`6v6`: `6/100`, `9v3 equal`: `8/100`).
- **Nested Repeated-Biopsy Nulls (`12` patients $\times$ `3` biopsies, strong patient effect $\sigma_{\text{pat}} = 0.7$):** Without `block_key`: `7/20 (35%)` false-positive runs; with `block_key="patient"`: **`0/20 (0.00)`**.
- **Kang 2018 8-Donor Control-Only Shuffled Null:** **`1/15 (0.067)`**.
- **40 Real-Patient Label-Shuffled Splits Across 4 Clinical Cohorts:** **`1/40 (0.025)`** (Stephenson `0/10`, Hagai `1/10` DA [`0/10` gene, `0/10` state], Smillie `0/10`, Zhang `0/10`).
- **Extreme Compositional Closure Trap ($50\% \to 83.3\%$ expansion; 10 seeds for Fulcrum, 3 seeds for incumbents):**
  - **Fulcrum (`v0.6.0`):** **`1.01%`** unchanged false calls (`1.000` TPR, `1.000` AUPRC, `0.005` FDP) in **`2.11s`**.
  - **Milo ($k=30$):** **`98.6%`** unchanged false calls (`0.008` TPR, `0.431` AUPRC).
  - **Milo ($k=100$):** **`99.4%`** unchanged false calls (`0.001` TPR, `0.430` AUPRC).
  - **CNA:** **`99.5%`** unchanged false calls (`0.971` TPR, `0.656` AUPRC).
  - **Pseudobulk DESeq2 (Leiden clusters):** **`3.2%`** unchanged false calls (`1.000` TPR, `1.000` AUPRC; requires discrete pre-clustering and misses embedded rare states).
  - **scCODA:** **`0.0%`** false calls (`56.6s` MCMC, requires discrete pre-clustering).
- **Spectral Heat-Trace Invariance (Fig. 1D):** Under $5\times$ expansion, raw cell count puts `64.5%` of total weight on the single expanded population, whereas Fulcrum's closed-form donor-replicated spectral heat trace holds it to **`10.8%`** (`89.2%` weight across the 10 unchanged populations).

---

### 2. Multi-Seed Power & Abundance vs. Intrinsic State-Shift Decomposition

![Fulcrum v0.6.0 Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark *(10 seeds Fulcrum, 3 seeds incumbents)* | Metric | **Fulcrum `v0.6.0`** | Milo ($k=30$) | Milo ($k=100$) | CNA | PB-DESeq2 |
|---|---|---:|---:|---:|---:|---:|
| **Rare 0.5% Subpopulation** *(Bayes Oracle ceiling: AUPRC `0.825`, MAP TPR `0.669`)* | **AUPRC / TPR** *(FDP)* | **`0.544 / 0.485` *(0.277)*** | `0.244 / 0.010` *(0.033)* | `0.153 / 0.004` *(0.000)* | `0.232 / 0.000` *(0.000)* | `0.022 / 0.000` *(0.000)* |
| **Continuous Gradient** | **AUPRC / TPR** *(Null-Branch FP)* | **`0.982 / 0.994` *(0.012)*** | `0.966 / 0.526` *(0.000)* | `0.989 / 0.908` *(0.000)* | `0.959 / 0.914` *(0.024)* | `0.962 / 0.985` *(0.083)* |
| **Extreme Closure ($50\% \to 83\%$)** | **AUPRC / TPR** *(Unch. FP)* | **`1.000 / 1.000` *(0.010)*** | `0.431 / 0.008` *(0.986)* | `0.430 / 0.001` *(0.994)* | `0.656 / 0.971` *(0.995)* | `1.000 / 1.000` *(0.032)* |
| **Multi-Covariate Confounded** | **AUPRC / TPR** *(FDP)* | **`1.000 / 0.999` *(0.038)*** | `0.958 / 0.276` *(0.003)* | `0.999 / 0.972` *(0.011)* | `0.954 / 0.874` *(0.117)* | `1.000 / 1.000` *(0.116)* |

- **Rare `0.5%` Subpopulation:** `Fulcrum v0.6.0` achieves **`TPR = 0.485`**, **`FDP = 0.277`** (improved from `0.433 / 0.318` in `v0.5.1` via plain unweighted BH; seed range `0.00–1.00`, spanning clean rare-leaf detections at low FDP, parent-cluster boundary calls, and misses where the 2.35-SD rare tail merges with its parent).
- **Abundance vs. Intrinsic Expression Decomposition (Uncoupled + 60-Seed Coupled 2.5-SD Displaced Shift):**
  - *Pure abundance:* DA `TPR = 0.999`, `FDP = 0.0003`; Intrinsic `0.0000` FP (`0` false genes).
  - *Pure intrinsic:* DA `0.0000` FP; Intrinsic `TPR = 0.998`, `FDP = 0.0003`; Gene **`AUPRC = 1.000`**, `FDP = 0.000`.
  - *Mixed:* DA `TPR = 0.999`, Intrinsic `TPR = 0.9996`; Gene **`AUPRC = 1.000`**, `FDP = 0.000`.
  - *Coupled 2.5-SD embedding-displaced pure intrinsic shift (60 seeds):* `align="none"` suffers **`97.9%`** false DA -> **`align="auto"` slashes false DA to `0.000%` mean / `0.000%` median / `0.000%` max (`60/60` seeds $\le 5\%$, `0/60 > 50%`!)** while preserving **`100.0%` state TPR**, `0.0%` other-cluster FP, and **`1.000` Gene AUPRC**.
- **Real Paired PBMC IFN-$\beta$ (`Kang 2018`, 24,673 cells, 8 paired donors, `~ label + replicate`):** Maintains low abundance calls (**`9.7%`** with `align="auto"`, **`9.3%`** with `align="none"`) while detecting **`89.8%`** intrinsic state shift and cleanly recovering canonical interferon genes (**`ISG20, B2M, LY6E, TNFSF10, IFI6, ISG15, SNX2, IFIT3, PLSCR1, OASL`**; `0` false genes under within-cell-type expression shuffle).

---

### 3. Held-Out Real Clinical Atlases & Production-Scale Throughput

![Fulcrum v0.6.0 Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Held-Out Clinical Cohort | Size & Design | Runtime (GPU) | Real Biological Findings | Label-Shuffled Null |
|---|---|---:|---|---:|
| **Stephenson 2021 COVID-19 PBMC** | 59,873 cells (public subset), 113 patients (`~ Status + Site + sex`) | **`12.8s`** DA (`12.5s` CPU) · `30.3s` full | Expansion of **plasmablasts (`+1.42`, `88%` sig)** & IgG/IgA plasma (`+1.11`, `56%` sig); depletion of **myeloid DCs (`-1.42`, `75%` sig)**, DCs (`-1.37`, `73%`), MAIT (`-0.55`, `35%`); **`95.3%` state sig** (`0.0%` `\|log2FC\| > 5`) | **`0/10`** *(Milo `0/3` 9.7s; CNA `0/3` 14.1s)* |
| **Hagai 2018 4-Species Phagocyte LPS6** | 77,642 cells, 25 samples (`~ condition + species + batch`) | **`57.5s`** DA · `67.0s` full | Unintegrated 4-species (`mouse/rat/rabbit/pig`, collinear `batch` pruned automatically): `3.3%` DA sig (`4.3%` `\|log2FC\| > 5`); plain BH conservative on `df = 3` species strata (`min state FDR = 0.063`, `0` leaves at `0.05`; `0/10` state & gene nulls) | **`1/10` DA**, **`0/10` state**, **`0/10` gene** |
| **Smillie 2019 Ulcerative Colitis** | 235,229 cells, 56 samples (`~ Health + Location`) | **`19.0s`** DA · `21.8s` full (2k HVGs) | **`35.3%` DA sig**, **`86.0%` state sig** (`0.0%` `\|log2FC\| > 5`); **Mast (`+1.12`, `92%` sig)** & M cells (`+0.63`, `55%` sig) up; **Absorptive (`-1.15`, `60%` sig)** & Fibroblasts (`-0.08`, `47%`) down | **`0/10`** |
| **Zhang 2021 Breast Cancer (TNBC)** | 489,490 cells, 78 samples (`~ Origin + Treatment`) | **`22.0s`** DA | Tumor vs. Blood: **`59.7%` DA sig**; **B cells (`+2.08`, `74%` sig)** & **T cells (`+1.60`, `68%` sig)** enriched (`31.1%` `\|log2FC\| > 5` on blood-absent tumor cells) | **`0/10`** |

- **Production-Scale Throughput & Memory (Single NVIDIA GPU & CPU-Only):**
  - *12-Gaussian Reference Scaling ($K = 30$, warmed GPU):* `100k` ($D=50$): **`2.86s`** GPU (`0.17 GB` VRAM) / **`5.60s`** CPU; `1M` ($D=100$): **`6.15s`** (`0.33 GB`); `10M` ($D=200$): **`26.45s`** (**`2.16 GB`** VRAM, repeat diff `1.5e-25`).
  - *Heterogeneous Mega-Atlas & Biobank Production Benchmarks (`v0.6.0`):*
    - **`4M` cells, 60 Zipf curved types, 200 donors (`M = 735` leaves, GPU):** **`71.0s`**, `5.53 GB` RAM, `100.0%` TPR, **`0.11%` wrong-cell-type share** (slashed from `38.0%` under mass-weighted BH in `v0.5.1`).
    - **`5M` cells, `5,000` donors (`~ condition + age`, GPU):** **`6.48 GB` peak RAM** (slashed `8.5×` from `55.3 GB` in `v0.5.1` via draw-blocked calibration), `0.000%` null calls.
    - **`1M` cells, 60 Zipf curved types, 100 donors (CPU-only):** **`69.7s`** (`1.8×` faster than `126s` in `v0.5.1` via sparse CSR soft assignment).
    - **`200k × 20,000` sparse genes (`test_intrinsic=True`, 100 donors, CPU):** **`29.5s`**, **`2.50 GB` peak RAM** (`4.0×` faster and `4.5×` lower RAM than `116s / 11.32 GB` in `v0.5.1`; zero dense `(n_m, G)` allocation; `backed="r"` `AnnData` supported natively).

---

## Honest Limitations

1. **Cell-Level Boundary FDP on Rare Subpopulations & Gradients:** In `rare_0.5pct` (`FDP = 0.277`) and `gradient` (`FDP = 0.195`), cell-level FDP exceeds nominal `0.05` due to unavoidable Gaussian overlap at the Bayes boundary of an embedded 2.35-SD rare subpopulation (even an omniscient Bayes Oracle knowing all 11 true Gaussian centers and priors is bounded at `AUPRC = 0.825`, `MAP TPR = 0.669`, and `TPR = 0.356` at `FDP <= 0.05`). Global-null FWER remains calibrated (`4/100`, `7/400`, `1/40` real-patient DA nulls).
2. **Combinatorial Floor on Stratified 3-vs-3 Designs, Extreme Small-Arm Heteroscedasticity & Low-df Gene Table Conservatism:** Exact stratified permutation testing (`b_exact >= 32` across strata) preserves paired/multi-stratum FWER, but a leaf supported solely within one 3-vs-3 stratum has $\binom{6}{3}/2 = 10$ unsigned permutations ($p_{\min} = 0.10 > 0.05$), yielding zero omnibus state power at $\alpha = 0.05$ (`1.00` at 4-vs-4 or unstratified 3-vs-3). Under extreme small-arm heteroscedasticity (`9v3`, $1.5\text{--}2\times$ SD in the 3-donor arm), and small paired designs (`6–8` pairs), FWER sits mildly above `5%` (`~8–12%` vs `31–43%` for unequal variance in `v0.5.1`). The exploratory per-gene table (`gene_table()`) uses Smyth-moderated LOO+HC3 Simes across leaves (`0/3` false genes on balanced 4v4 lung nulls and 10/10 canonical ISGs on Kang), which is conservative on small-$D$ cohorts (`df = 3` Hagai: `0` genes at FDR 5%); for formal pseudobulk differential expression on specific populations, pair Fulcrum's leaf/region assignments with a dedicated count-based DE model.
3. **WFR Alignment Envelope (`>= 5 SD` & Multiplicative Staining Scaling):** Smooth KL-UOT pullback operates on translational centroid shifts within the canonical Voronoi midpoint $r_{\text{cut}} = 0.5\, d_{\text{inter}}$ (`0.0%` mean / `0.0%` max fake DA at `2.5 SD`); displacements exceeding $r_{\text{cut}}$ (`>= 5 SD`) progressively separate as genuinely novel/de novo cell states. Global multiplicative marker-intensity scaling confounded with condition (e.g., `0.7×` staining attenuation across all markers in multiplexed imaging) contracts within-cluster covariance as well as centroids; apply per-slide marker normalization / batch integration before running Fulcrum on raw protein intensities.
4. **Tissue-Exclusive LogFC Magnitudes & Identical Unidirectional Majority Shifts:** On extreme tissue-exclusive contrasts (e.g., Zhang 2021 tumor vs. blood), `31.1%` of cells carry `|log2FC| > 5`. While removing the $\pi_0 \ge 0.5$ clamp and adding Kish donor-replication weighting resolve asymmetric expansion/depletion gauge drift in heterogeneous disease tissues, a manifold in which $>50\%$ of broadly replicated populations shift by the exact same unidirectional fold change remains mathematically unidentifiable from a global library-size offset without external spike-in controls.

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

---

## License & Citation

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `CITATION.cff` for citation details.
