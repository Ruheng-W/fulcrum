"""Public AnnData and NumPy API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass
import re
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
    da_lfc: np.ndarray              # (N,) closure-invariant, EB-regularized log2 fold change
    da_fdr: np.ndarray              # (N,) calibrated posterior expected FDR
    da_score: np.ndarray            # (N,) -log10(p) abundance shift score
    da_sig: np.ndarray              # (N,) bool significant DA calls (da_fdr <= alpha)
    birth_index: np.ndarray         # (N,) continuous unmatched de novo birth index in [0, 1]
    normal_disp: np.ndarray         # (N,) normal-bundle displacement magnitude
    did_align: bool                 # True if Normal-Bundle Macro-WFR pullback was applied (align='auto')
    state_score: np.ndarray | None  # (N,) intrinsic transcriptional state-shift score (-log10 p)
    state_fdr: np.ndarray | None    # (N,) calibrated intrinsic state-shift FDR
    state_sig: np.ndarray | None    # (N,) bool significant intrinsic state-shift calls
    state_mag: np.ndarray | None    # (N,) intrinsic transcriptional shift magnitude
    intrinsic: IntrinsicShiftResult | None
    gene_names: np.ndarray | None
    c_hat_log2: float               # Estimated Stage-2 compositional reference gauge shift (log2)
    pi0_hat: float                  # Estimated null-component fraction in Stage-2 EB gauge
    lam_sure: float                 # Selected Correlated-Noise SURE RKHS smoothing bandwidth
    tau_comp: float                 # Closed-form spectral heat-trace relaxation scale
    q_star: float                   # Nominal FDR threshold alpha
    calibration_regime: str         # Exact permutation vs Mammen H0-PLN wild bootstrap
    n_leaves: int                   # Number of Schwarz-BIC Ward-PCA leaves M
    elapsed_s: float
    contrast_name: str
    design_columns: list[str]
    manifold: QuantizedManifold
    leaf_table: pd.DataFrame

    def gene_table(self, top_n: int = 30) -> pd.DataFrame:
        """Return top intrinsic transcriptional state-shift genes ranked by exact Simes FDR and |t|."""
        if self.intrinsic is None:
            raise ValueError("Intrinsic state-shift testing was not enabled; re-run with test_intrinsic=True.")
        names = (
            self.gene_names
            if self.gene_names is not None
            else np.array([f"gene_{i}" for i in range(len(self.intrinsic.gene_tstat))])
        )
        df = pd.DataFrame({
            "gene": names,
            "tstat": self.intrinsic.gene_tstat,
            "lfc": self.intrinsic.gene_lfc,
            "pval": self.intrinsic.gene_pval,
            "fdr": self.intrinsic.gene_fdr,
            "abs_t": np.abs(self.intrinsic.gene_tstat),
        })
        df = df.sort_values(["fdr", "abs_t"], ascending=[True, False]).drop(columns=["abs_t"])
        return df.head(top_n).reset_index(drop=True)


def fit_arrays(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    sample_meta: pd.DataFrame,
    design: str,
    contrast: str | None = None,
    X_expr: np.ndarray | sp.spmatrix | None = None,
    gene_names: np.ndarray | list[str] | None = None,
    alpha: float = 0.05,
    test_intrinsic: bool = False,
    align: str = "auto",
    n_draws: int = 250,
    seed: int = 0,
    device: str = "auto",
) -> FulcrumResult:
    """
    Fit Fulcrum directly on NumPy/SciPy arrays (no AnnData required).
    """
    t0 = time.perf_counter()
    if align not in ("auto", "none"):
        raise ValueError(f"align must be 'auto' or 'none', got {align!r}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    if not (isinstance(alpha, (int, float)) and np.isfinite(alpha) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a finite float strictly in (0, 1), got {alpha!r}")
    if isinstance(n_draws, bool) or not (isinstance(n_draws, (int, np.integer)) and int(n_draws) >= 1):
        raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
    Z_chk = np.asarray(Z)
    if Z_chk.ndim != 2:
        raise ValueError(f"Embedding Z must be 2D (N x K), got shape {Z_chk.shape}")
    if not np.all(np.isfinite(Z_chk)):
        raise ValueError("Embedding Z contains NaN or infinite values; clean or impute coordinates before calling fit().")
    if test_intrinsic and X_expr is not None:
        if sp.issparse(X_expr):
            if not np.all(np.isfinite(X_expr.data)):
                raise ValueError("Expression matrix X_expr contains NaN or infinite values.")
        else:
            if not np.all(np.isfinite(np.asarray(X_expr))):
                raise ValueError("Expression matrix X_expr contains NaN or infinite values.")

    donor_labels = np.asarray(sample_ids, dtype=str)
    donor_names = np.unique(donor_labels)
    meta_str = sample_meta.copy()
    meta_str.index = meta_str.index.astype(str)
    missing = [d for d in donor_names if d not in meta_str.index]
    if missing:
        raise KeyError(f"Sample IDs missing from sample_meta index: {missing[:5]}")
    meta_aligned = meta_str.loc[donor_names]
    X, col_names, target_col, batch_strata, target_is_cat = build_design_matrix(meta_aligned, design, contrast)
    nuis_cols = [j for j in range(X.shape[1]) if j != target_col]
    X0 = X[:, nuis_cols]

    # 1. Deterministic O(N K log M) Schwarz-BIC Ward-PCA quantization & streaming soft-count accumulation
    qm = build_quantized_manifold(Z, donor_labels, device=device)
    v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)

    # 2. Smooth Continuous Normal-Bundle Macro-WFR Pullback when align='auto' (zero binary pipeline flip!)
    Z_use = Z
    birth_idx = np.zeros(len(donor_labels), dtype=np.float64)
    normal_disp = np.zeros(len(donor_labels), dtype=np.float64)
    did_align = False
    if align == "auto":
        Z_aligned, birth_idx, normal_disp = normal_bundle_macro_wfr_pullback(Z, qm, eigvals_L, eigvecs_L, tau_comp, batch_strata=batch_strata, device=device)
        Z_use = Z_aligned
        did_align = bool(np.any(normal_disp > 0.0))
        qm = build_quantized_manifold(Z_use, donor_labels, device=device)
        v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)

    # 3. Stage-1 strictly label-blind Poisson-Cauchy donor offsets
    log_off = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, v_tilde)

    # 4. Strictly contrast-blind nuisance-only PLN-GLMM null fit + exchangeable DA inference
    null_leaf = fit_null_only_batch(qm.C_leaf, log_off, X0, X.shape[1], kappa=qm.kappa_leaf)
    da_res = run_exchangeable_da_inference(
        null_leaf,
        qm.C_leaf,
        log_off,
        qm.kappa_leaf,
        X,
        target_col,
        batch_strata,
        target_is_cat,
        qm.leaf_masses,
        v_tilde,
        eigvals_L,
        eigvecs_L,
        tau_comp,
        alpha=alpha,
        n_draws=n_draws,
        seed=seed,
    )

    # 5. Smooth Stage-2 EB posterior LFC & exact linear posterior expected FDR (zero winner-picking or log-FDR hack!)
    inv_ln2 = 1.0 / np.log(2.0)
    leaf_lfc2 = da_res["leaf_beta_eb"] * inv_ln2
    leaf_score = -np.log10(np.clip(da_res["leaf_pval"], 1e-16, 1.0))

    proj_da = project_leaf_values_streaming(
        Z_use, qm, np.column_stack([leaf_lfc2, leaf_score]), device=device
    )
    da_lfc = proj_da[:, 0]
    da_score = proj_da[:, 1]
    # Exact Bayes MAP leaf BH q-value (preserves rare-leaf FDR without soft-averaging dilution!)
    da_fdr = np.clip(da_res["leaf_fdr"][qm.cell_leaf_hard], 0.0, 1.0)
    da_sig = da_fdr <= alpha

    # 6. Simultaneous streaming intrinsic transcriptional state-shift & gene attribution
    intr_res = None
    if test_intrinsic and X_expr is not None:
        intr_res = test_intrinsic_state_shift(
            X_expr, Z_use, qm, X, target_col, batch_strata, target_is_cat,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device,
        )

    leaf_df = pd.DataFrame({
        "leaf_id": np.arange(len(qm.leaf_masses)),
        "mass": qm.leaf_masses,
        "heat_trace_weight": v_tilde,
        "lfc_log2": leaf_lfc2,
        "se_log2": da_res["leaf_se"] * inv_ln2,
        "pval": da_res["leaf_pval"],
        "fdr": da_res["leaf_fdr"],
        "sig": da_res["leaf_sig"],
    })
    if intr_res is not None:
        leaf_df["state_f_stat"] = intr_res.leaf_f_stat
        leaf_df["state_fdr"] = intr_res.leaf_fdr
        leaf_df["state_sig"] = intr_res.leaf_sig

    elapsed_s = time.perf_counter() - t0
    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=birth_idx,
        normal_disp=normal_disp,
        did_align=did_align,
        state_score=intr_res.cell_score if intr_res is not None else None,
        state_fdr=intr_res.cell_fdr if intr_res is not None else None,
        state_sig=intr_res.cell_sig if intr_res is not None else None,
        state_mag=intr_res.cell_shift_mag if intr_res is not None else None,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
        c_hat_log2=da_res["c_hat"] * inv_ln2,
        pi0_hat=da_res["pi0_hat"],
        lam_sure=da_res["lam_sure"],
        tau_comp=tau_comp,
        q_star=da_res["q_star"],
        calibration_regime=da_res["calibration_regime"],
        n_leaves=len(qm.leaf_masses),
        elapsed_s=elapsed_s,
        contrast_name=col_names[target_col],
        design_columns=col_names,
        manifold=qm,
        leaf_table=leaf_df,
    )


def fit(
    adata,
    design: str,
    sample_key: str,
    contrast: str | None = None,
    use_rep: str | None = None,
    layer: str | None = None,
    alpha: float = 0.05,
    test_intrinsic: bool = False,
    align: str = "auto",
    n_draws: int = 250,
    seed: int = 0,
    device: str = "auto",
    copy: bool = False,
) -> FulcrumResult:
    """
    Drop-in AnnData API for zero-tuning continuous manifold DA and transcriptional state-shift testing.
    """
    if copy:
        adata = adata.copy()

    if use_rep is None:
        for cand in ("X_pca", "X_scVI", "X_scvi", "X_harmony", "X_emb"):
            if cand in adata.obsm:
                use_rep = cand
                break
        if use_rep is None:
            raise ValueError(
                "No embedding found in adata.obsm (checked X_pca, X_scVI, X_scvi, X_harmony, X_emb). "
                "Specify use_rep=... explicitly."
            )
    if use_rep not in adata.obsm:
        raise KeyError(f"Embedding '{use_rep}' not found in adata.obsm keys {list(adata.obsm.keys())}")

    if sample_key not in adata.obs:
        raise KeyError(f"sample_key '{sample_key}' not found in adata.obs")

    Z = np.asarray(adata.obsm[use_rep])
    sample_ids = adata.obs[sample_key].astype(str).values
    donor_names = np.unique(sample_ids)

    obs_tmp = adata.obs.copy()
    obs_tmp["_fulcrum_sample_key"] = sample_ids
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", design))
    design_obs_cols = [c for c in adata.obs.columns if c in tokens and c != sample_key]
    grp = obs_tmp.groupby("_fulcrum_sample_key", observed=True)
    for col in design_obs_cols:
        nunq = grp[col].nunique(dropna=False)
        if int(nunq.max()) > 1:
            bad = nunq[nunq > 1].index.tolist()[:3]
            raise ValueError(
                f"Covariate '{col}' in design '{design}' is not constant within sample_key='{sample_key}' "
                f"(multiple values in samples {bad}). Design covariates must be sample-level."
            )
    sample_meta = grp.first().loc[donor_names]
    X_expr = (adata.layers[layer] if layer is not None else adata.X) if test_intrinsic else None

    res = fit_arrays(
        Z=Z,
        sample_ids=sample_ids,
        sample_meta=sample_meta,
        design=design,
        contrast=contrast,
        X_expr=X_expr,
        gene_names=adata.var_names.values,
        alpha=alpha,
        test_intrinsic=test_intrinsic,
        align=align,
        n_draws=n_draws,
        seed=seed,
        device=device,
    )

    adata.obs["fulcrum_da_lfc"] = res.da_lfc.astype(np.float32)
    adata.obs["fulcrum_da_fdr"] = res.da_fdr.astype(np.float32)
    adata.obs["fulcrum_da_score"] = res.da_score.astype(np.float32)
    adata.obs["fulcrum_da_sig"] = res.da_sig
    adata.obs["fulcrum_birth_index"] = res.birth_index.astype(np.float32)
    adata.obs["fulcrum_normal_disp"] = res.normal_disp.astype(np.float32)
    if res.state_score is not None:
        adata.obs["fulcrum_state_score"] = res.state_score.astype(np.float32)
        adata.obs["fulcrum_state_fdr"] = res.state_fdr.astype(np.float32)
        adata.obs["fulcrum_state_sig"] = res.state_sig
        adata.obs["fulcrum_state_mag"] = res.state_mag.astype(np.float32)

    adata.uns["fulcrum"] = {
        "design": design,
        "sample_key": sample_key,
        "contrast": res.contrast_name,
        "use_rep": use_rep,
        "alpha": alpha,
        "c_hat_log2": res.c_hat_log2,
        "pi0_hat": res.pi0_hat,
        "lam_sure": res.lam_sure,
        "tau_comp": res.tau_comp,
        "q_star": res.q_star,
        "calibration_regime": res.calibration_regime,
        "did_align": res.did_align,
        "n_leaves": res.n_leaves,
        "elapsed_s": res.elapsed_s,
    }
    return res
