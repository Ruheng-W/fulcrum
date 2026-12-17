"""Public AnnData and NumPy API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .quantize import QuantizedManifold, build_quantized_manifold, project_leaf_values_streaming
from .gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
from .glmm import build_design_matrix, fit_null_only_batch
from .wfr import normal_bundle_macro_wfr_pullback
from .calibration import run_exchangeable_da_inference
from .intrinsic import IntrinsicShiftResult, test_intrinsic_state_shift


@dataclass
class FulcrumResult:
    """Result container returned by fulcrum.fit() and fulcrum.fit_arrays()."""
    da_lfc: np.ndarray              # (N,) closure-invariant, EB-regularized log2 fold change (0 for multi-DoF omnibus)
    da_fdr: np.ndarray              # (N,) calibrated MAP-leaf BH FDR
    da_score: np.ndarray            # (N,) -log10(p) abundance shift score
    da_sig: np.ndarray              # (N,) bool significant DA calls (da_fdr <= alpha)
    birth_index: np.ndarray         # (N,) de novo state birth index in [0, 1]
    normal_disp: np.ndarray         # (N,) normal-bundle displacement magnitude
    did_align: bool                 # True if Macro-WFR pullback was applied (align='auto')
    contrast_name: str              # Tested contrast column, omnibus term, or linear contrast
    calibration_regime: str         # exact_stratified_permutation or latent_wild_mammen_pln_bootstrap
    n_leaves: int                   # Number of data-driven manifold leaves M
    q_star: float                   # Significance level alpha
    pi0_hat: float                  # Stage-2 unconstrained EB null proportion
    c_hat_log2: float               # Stage-2 compositional gauge shift (log2 scale)
    lam_sure: float                 # SURE-selected spectral witness smoothing parameter
    tau_comp: float                 # Closed-form spectral heat-trace relaxation scale
    elapsed_s: float                # Wall-clock runtime in seconds
    leaf_table: pd.DataFrame        # Per-leaf summary table (M rows)
    manifold: QuantizedManifold     # Fitted quantized manifold
    state_score: np.ndarray | None = None
    state_fdr: np.ndarray | None = None
    state_sig: np.ndarray | None = None
    state_mag: np.ndarray | None = None
    intrinsic: IntrinsicShiftResult | None = None
    gene_names: np.ndarray | None = None

    def gene_table(self, top_n: int = 30) -> pd.DataFrame:
        """Return top genes driving intrinsic transcriptional state shifts."""
        if self.intrinsic is None:
            raise ValueError("Intrinsic state-shift testing was not enabled (pass test_intrinsic=True).")
        gnames = (
            self.gene_names
            if self.gene_names is not None
            else np.array([f"gene_{i}" for i in range(len(self.intrinsic.gene_tstat))])
        )
        df = pd.DataFrame({
            "gene": gnames,
            "tstat": self.intrinsic.gene_tstat,
            "lfc": self.intrinsic.gene_lfc,
            "pval": self.intrinsic.gene_pval,
            "fdr": self.intrinsic.gene_fdr,
        })
        df["abs_t"] = np.abs(df["tstat"])
        df = df.sort_values(["fdr", "pval", "abs_t"], ascending=[True, True, False]).drop(columns=["abs_t"])
        return df.head(top_n).reset_index(drop=True)


def fit_arrays(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    sample_meta: pd.DataFrame,
    design: str = "~ condition",
    contrast: str | np.ndarray | list[float] | None = None,
    X_expr=None,
    gene_names: np.ndarray | list[str] | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int = 250,
    seed: int = 0,
    device: str = "auto",
    sample_blocks: np.ndarray | list | None = None,
) -> FulcrumResult:
    """
    Core NumPy/SciPy API for Fulcrum. Works directly on an embedding matrix Z (N, K),
    per-cell sample IDs (N,), and a sample-level metadata DataFrame indexed by sample ID.
    Pass sample_blocks (length D, aligned with sample_meta or unique sample IDs) for nested/repeated-measures designs.
    """
    t0 = time.perf_counter()
    if align not in ("auto", "none"):
        raise ValueError(f"align must be 'auto' or 'none', got {align!r}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    if not (isinstance(alpha, (int, float)) and np.isfinite(alpha) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    if isinstance(n_draws, bool) or not (isinstance(n_draws, (int, np.integer)) and int(n_draws) >= 1):
        raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
    Z_chk = np.asarray(Z)
    if Z_chk.ndim != 2:
        raise ValueError(f"Embedding Z must be 2D (N, K), got shape {Z_chk.shape}")
    if not np.all(np.isfinite(Z_chk)):
        raise ValueError("Embedding Z contains NaN or infinite values. Clean or impute before calling fulcrum.")

    # Safe finiteness check supporting sparse, dense, AND backed ('r') AnnData / h5py datasets!
    if test_intrinsic and X_expr is not None:
        if sp.issparse(X_expr):
            if not np.all(np.isfinite(X_expr.data)):
                raise ValueError("X_expr contains NaN or infinite values.")
        elif isinstance(X_expr, np.ndarray):
            if not np.all(np.isfinite(X_expr)):
                raise ValueError("X_expr contains NaN or infinite values.")
        # For backed AnnData / h5py datasets, per-chunk finiteness is verified during streaming in intrinsic.py

    donor_labels = np.asarray(sample_ids, dtype=str)
    donor_names = np.unique(donor_labels)
    meta_str = sample_meta.copy()
    meta_str.index = meta_str.index.astype(str)
    missing = [d for d in donor_names if d not in meta_str.index]
    if missing:
        raise ValueError(f"Sample IDs missing from sample_meta: {missing[:5]}")
    meta_aligned = meta_str.loc[donor_names]

    # Resolve optional sample_blocks aligned to donor_names (D,)
    blocks_aligned: np.ndarray | None = None
    if sample_blocks is not None:
        if isinstance(sample_blocks, pd.Series):
            sb_s = sample_blocks.copy()
            sb_s.index = sb_s.index.astype(str)
            blocks_aligned = sb_s.loc[donor_names].to_numpy()
        else:
            sb_arr = np.asarray(sample_blocks)
            if len(sb_arr) == len(meta_str):
                sb_s = pd.Series(sb_arr, index=meta_str.index)
                blocks_aligned = sb_s.loc[donor_names].to_numpy()
            elif len(sb_arr) == len(donor_names):
                blocks_aligned = sb_arr
            else:
                raise ValueError(f"sample_blocks length ({len(sb_arr)}) must match sample_meta ({len(meta_str)}) or unique samples ({len(donor_names)}).")
        if pd.isna(blocks_aligned).any():
            raise ValueError("sample_blocks contains missing/NaN values.")

    X, col_names, target_cols, batch_strata, target_is_cat, contrast_label = build_design_matrix(
        meta_aligned, design, contrast
    )
    tset = set(target_cols)
    nuis_cols = [j for j in range(X.shape[1]) if j not in tset]
    X0 = X[:, nuis_cols]

    # 1. Initial quantization & donor-replicated spectral heat-trace weights
    qm = build_quantized_manifold(Z, donor_labels, device=device)
    v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
        qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
    )

    # 2. Smooth Stratum-Coupled Leave-One-Sample/Block-Out Macro-WFR Pullback
    Z_work = Z
    birth_idx = np.zeros(len(donor_labels), dtype=np.float64)
    normal_disp = np.zeros(len(donor_labels), dtype=np.float64)
    did_align = False
    if align == "auto":
        Z_aligned, birth_idx, normal_disp = normal_bundle_macro_wfr_pullback(
            Z, qm, eigvals_L, eigvecs_L, tau_comp, batch_strata=batch_strata, sample_blocks=blocks_aligned, device=device
        )
        did_align = True
        Z_work = Z_aligned
        qm = build_quantized_manifold(Z_work, donor_labels, device=device)
        v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
            qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
        )

    # 3. Stage-1 Cauchy compositional donor offsets & contrast-blind null GLMM
    log_off = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, v_tilde, batch_strata=batch_strata)
    null_leaf = fit_null_only_batch(qm.C_leaf, log_off, X0, X.shape[1], kappa=qm.kappa_leaf)
    da_res = run_exchangeable_da_inference(
        null_leaf,
        qm.C_leaf,
        log_off,
        qm.kappa_leaf,
        X,
        target_cols,
        batch_strata,
        target_is_cat,
        qm.leaf_masses,
        v_tilde,
        eigvals_L,
        eigvecs_L,
        tau_comp,
        n_draws=n_draws,
        alpha=alpha,
        seed=seed,
        sample_blocks=blocks_aligned,
    )

    # 4. Project leaf DA quantities to single cells
    inv_ln2 = 1.0 / np.log(2.0)
    leaf_lfc2 = da_res["leaf_beta_eb"] * inv_ln2
    leaf_score = -np.log10(np.clip(da_res["leaf_pval"], 1e-16, 1.0))

    proj_mat = np.column_stack([leaf_lfc2, leaf_score])
    cell_proj = project_leaf_values_streaming(Z_work, qm, proj_mat, device=device)
    da_lfc = cell_proj[:, 0]
    da_score = cell_proj[:, 1]
    da_fdr = np.clip(da_res["leaf_fdr"][qm.cell_leaf_hard], 0.0, 1.0)
    da_sig = da_fdr <= alpha

    # 5. Optional streamed sparse intrinsic transcriptional state-shift testing
    intr_res: IntrinsicShiftResult | None = None
    if test_intrinsic and X_expr is not None:
        intr_res = test_intrinsic_state_shift(
            Z_work, X_expr, qm, X, target_cols, batch_strata, target_is_cat,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device, sample_blocks=blocks_aligned,
        )

    leaf_df = pd.DataFrame({
        "leaf_id": np.arange(len(qm.leaf_masses), dtype=int),
        "mass": qm.leaf_masses,
        "heat_trace_weight": v_tilde,
        "lfc_log2": leaf_lfc2,
        "lfc_raw_log2": da_res["leaf_beta_raw"] * inv_ln2,
        "se_log2": da_res["leaf_se"] * inv_ln2,
        "pval": da_res["leaf_pval"],
        "fdr": da_res["leaf_fdr"],
        "sig": da_res["leaf_sig"],
    })
    if intr_res is not None:
        leaf_df["state_f_stat"] = intr_res.leaf_f_stat
        leaf_df["state_pval"] = intr_res.leaf_pval
        leaf_df["state_fdr"] = intr_res.leaf_fdr
        leaf_df["state_sig"] = intr_res.leaf_sig
        leaf_df["state_mag"] = intr_res.leaf_shift_mag

    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=birth_idx,
        normal_disp=normal_disp,
        did_align=did_align,
        contrast_name=contrast_label,
        calibration_regime=da_res["calibration_regime"],
        n_leaves=len(qm.leaf_masses),
        q_star=da_res["q_star"],
        pi0_hat=da_res["pi0_hat"],
        c_hat_log2=da_res["c_hat"] * inv_ln2,
        lam_sure=da_res["lam_sure"],
        tau_comp=tau_comp,
        elapsed_s=time.perf_counter() - t0,
        leaf_table=leaf_df,
        manifold=qm,
        state_score=intr_res.cell_score if intr_res is not None else None,
        state_fdr=intr_res.cell_fdr if intr_res is not None else None,
        state_sig=intr_res.cell_sig if intr_res is not None else None,
        state_mag=intr_res.cell_shift_mag if intr_res is not None else None,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
    )


def fit(
    adata,
    design: str = "~ condition",
    sample_key: str = "donor",
    contrast: str | np.ndarray | list[float] | None = None,
    use_rep: str | None = None,
    layer: str | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int = 250,
    seed: int = 0,
    device: str = "auto",
    block_key: str | None = None,
    copy: bool = False,
) -> FulcrumResult:
    """
    Drop-in AnnData API for zero-tuning continuous manifold DA and transcriptional state-shift testing.
    Supports nested/repeated-measures cohorts via block_key (e.g. block_key='patient_id' when sample_key='biopsy_id'),
    multi-DoF omnibus tests, linear contrast expressions, and backed ('r') AnnData objects.
    """
    if copy:
        adata = adata.copy()

    if use_rep is None:
        for cand in ("X_pca", "X_scVI", "X_scvi", "X_harmony", "X_emb"):
            if cand in adata.obsm:
                use_rep = cand
                break
        if use_rep is None:
            raise KeyError(
                "No embedding found in adata.obsm (checked X_pca, X_scVI, X_harmony, X_emb). "
                "Specify use_rep explicitly."
            )
    if use_rep not in adata.obsm:
        raise KeyError(f"use_rep={use_rep!r} not found in adata.obsm ({list(adata.obsm.keys())})")
    if sample_key not in adata.obs:
        raise KeyError(f"sample_key={sample_key!r} not found in adata.obs")
    if block_key is not None and block_key not in adata.obs:
        raise KeyError(f"block_key={block_key!r} not found in adata.obs")

    Z = np.asarray(adata.obsm[use_rep], dtype=np.float32)
    sample_ids = adata.obs[sample_key].astype(str).to_numpy()

    # Validate sample-level invariance of all covariates referenced in design and block_key
    import re
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", design))
    if block_key is not None:
        tokens.add(block_key)
    design_obs_cols = [c for c in adata.obs.columns if c in tokens and c != sample_key]
    grouped = adata.obs.groupby(sample_key, observed=True)
    for col in design_obs_cols:
        nunq = grouped[col].nunique(dropna=False)
        if int(nunq.max()) > 1:
            bad = nunq[nunq > 1].index.tolist()[:3]
            raise ValueError(
                f"Covariate {col!r} is not constant within sample_key={sample_key!r} (varying in {bad}). "
                f"All covariates in design and block_key must be constant within each biological sample."
            )
    sample_meta = grouped.first()
    sample_blocks = sample_meta[block_key] if block_key is not None else None
    X_expr = (adata.layers[layer] if layer is not None else adata.X) if test_intrinsic else None
    gnames = adata.var_names.to_numpy(dtype=str) if test_intrinsic else None

    res = fit_arrays(
        Z=Z,
        sample_ids=sample_ids,
        sample_meta=sample_meta,
        design=design,
        contrast=contrast,
        X_expr=X_expr,
        gene_names=gnames,
        test_intrinsic=test_intrinsic,
        align=align,
        alpha=alpha,
        n_draws=n_draws,
        seed=seed,
        device=device,
        sample_blocks=sample_blocks,
    )

    # Write results cleanly into adata.obs and adata.uns when not backed read-only
    if not getattr(adata, "isbacked", False):
        adata.obs["fulcrum_da_lfc"] = res.da_lfc
        adata.obs["fulcrum_da_fdr"] = res.da_fdr
        adata.obs["fulcrum_da_score"] = res.da_score
        adata.obs["fulcrum_da_sig"] = res.da_sig
        adata.obs["fulcrum_birth_index"] = res.birth_index
        adata.obs["fulcrum_normal_disp"] = res.normal_disp
        if res.state_score is not None:
            adata.obs["fulcrum_state_score"] = res.state_score
            adata.obs["fulcrum_state_fdr"] = res.state_fdr
            adata.obs["fulcrum_state_sig"] = res.state_sig
            adata.obs["fulcrum_state_mag"] = res.state_mag
        adata.uns["fulcrum"] = {
            "contrast_name": res.contrast_name,
            "calibration_regime": res.calibration_regime,
            "did_align": res.did_align,
            "n_leaves": res.n_leaves,
            "q_star": res.q_star,
            "pi0_hat": res.pi0_hat,
            "c_hat_log2": res.c_hat_log2,
            "lam_sure": res.lam_sure,
            "tau_comp": res.tau_comp,
            "elapsed_s": res.elapsed_s,
            "leaf_table": res.leaf_table,
        }
    return res
