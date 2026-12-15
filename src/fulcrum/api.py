"""Public AnnData and array API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
from typing import Literal
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .quantize import build_quantized_manifold, project_leaf_values_streaming
from .gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets, eb_posterior_mean_lfc
from .glmm import build_design_matrix, fit_null_only_batch, fit_pln_glmm_batch
from .wfr import normal_bundle_macro_wfr_pullback
from .calibration import run_exchangeable_da_inference
from .intrinsic import test_intrinsic_state_shift, IntrinsicShiftResult


@dataclass
class FulcrumResult:
    """Structured result returned by fulcrum.fit() and fulcrum.fit_arrays()."""
    # Per-cell differential abundance outputs (closure-invariant!)
    da_lfc: np.ndarray              # (N,) continuous log2 fold-change
    da_fdr: np.ndarray              # (N,) exact calibrated FDR
    da_score: np.ndarray            # (N,) -log10(p) evidence score
    da_sig: np.ndarray              # (N,) boolean significant DA mask
    # Per-cell macro-WFR alignment diagnostics
    birth_index: np.ndarray         # (N,) continuous unmatched birth index in [0, 1]
    normal_disp: np.ndarray         # (N,) normal-bundle alignment displacement magnitude
    did_align: bool
    # Per-cell intrinsic transcriptional state-shift outputs (optional)
    state_score: np.ndarray | None
    state_fdr: np.ndarray | None
    state_sig: np.ndarray | None
    state_shift_mag: np.ndarray | None
    intrinsic: IntrinsicShiftResult | None
    gene_names: np.ndarray | None
    # Leaf-level & compositional gauge diagnostics
    n_leaves: int
    tau_comp: float
    c_hat_log2: float
    pi0_hat: float
    lam_sure: float
    q_star: float
    calibration_regime: str
    contrast_name: str
    design_columns: list[str]
    elapsed_s: float

    def gene_table(self, top_n: int | None = None) -> pd.DataFrame:
        """Return a sorted DataFrame of intrinsic transcriptional state-shift gene attributions."""
        if self.intrinsic is None:
            raise ValueError("Intrinsic transcriptional state-shift testing was not run (set test_intrinsic=True).")
        names = self.gene_names if self.gene_names is not None else np.array([f"gene_{i}" for i in range(len(self.intrinsic.gene_lfc))])
        df = pd.DataFrame({
            "gene": names,
            "lfc": self.intrinsic.gene_lfc,
            "tstat": self.intrinsic.gene_tstat,
            "pval": self.intrinsic.gene_pval,
            "fdr": self.intrinsic.gene_fdr,
        })
        df["abs_t"] = np.abs(df["tstat"])
        df = df.sort_values(["fdr", "abs_t"], ascending=[True, False]).drop(columns=["abs_t"]).reset_index(drop=True)
        return df.head(top_n) if top_n is not None else df


def fit_arrays(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    sample_meta: pd.DataFrame,
    design: str = "~ condition",
    contrast: str | None = None,
    X_expr: np.ndarray | sp.spmatrix | None = None,
    gene_names: np.ndarray | None = None,
    alpha: float = 0.05,
    test_intrinsic: bool = False,
    align: Literal["auto", "none"] = "auto",
    n_draws: int = 250,
    seed: int = 0,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> FulcrumResult:
    """
    Core array-level parameter-free Fulcrum solver.

    Parameters
    ----------
    Z : (N, K) array
        Continuous cell-state manifold embedding (e.g. PCA / latent representation).
    sample_ids : (N,) array
        Biological replicate / donor identifier for each cell.
    sample_meta : DataFrame
        Replicate-level metadata indexed by unique sample_ids containing all variables in `design`.
    design : str
        Wilkinson design formula (e.g. '~ condition + batch + age').
    contrast : str, optional
        Target covariate or design column to test (defaults to first non-intercept term).
    X_expr : (N, G) sparse or dense array, optional
        Normalized log-expression matrix for simultaneous intrinsic transcriptional state-shift testing.
    alpha : float
        Target nominal FDR level (default 0.05).
    test_intrinsic : bool
        If True and X_expr is provided, decompose pure abundance shift vs intrinsic state shift.
    align : {'auto', 'none'}
        If 'auto', applies support-disjointness gated Normal-Bundle Macro-WFR Pullback for unintegrated cohorts.
    n_draws : int
        Number of finite-sample null draws (exact within-stratum permutations or Mammen wild H0-PLN bootstrap).
    seed : int
        Deterministic PRNG seed.
    device : {'auto', 'cpu', 'cuda'}
        Compute device ('auto' uses CUDA GPU automatically for large datasets when available).
    """
    t0 = time.perf_counter()
    donor_labels = np.asarray(sample_ids, dtype=str)
    donor_names = np.unique(donor_labels)
    meta_str = sample_meta.copy()
    meta_str.index = meta_str.index.astype(str)
    missing = [d for d in donor_names if d not in meta_str.index]
    if missing:
        raise KeyError(f"Sample IDs missing from sample_meta index: {missing[:5]}")
    meta_aligned = meta_str.loc[donor_names]
    X, col_names, target_col, batch_strata = build_design_matrix(meta_aligned, design, contrast)
    nuis_cols = [j for j in range(X.shape[1]) if j != target_col]
    X0 = X[:, nuis_cols]

    # 1. Deterministic O(N K log M) Schwarz-BIC Ward-PCA quantization & streaming soft-count accumulation
    qm_raw = build_quantized_manifold(Z, donor_labels, device=device)
    v_raw, eigL_raw, U_raw, tau_raw = compute_heat_trace_weights(
        qm_raw.gram_leaves, qm_raw.leaf_masses, qm_raw.n_eff_donor
    )

    # 2. Optional support-disjointness gated Normal-Bundle Macro-WFR Pullback
    if align == "auto":
        Z_use, cell_birth, cell_ndisp, did_align = normal_bundle_macro_wfr_pullback(
            Z, qm_raw, eigL_raw, U_raw, tau_raw
        )
        if did_align:
            qm = build_quantized_manifold(Z_use, donor_labels, device=device)
            v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
                qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor
            )
        else:
            qm = qm_raw
            v_tilde, eigvals_L, eigvecs_L, tau_comp = v_raw, eigL_raw, U_raw, tau_raw
    else:
        Z_use = Z
        cell_birth = np.zeros(len(Z), dtype=np.float64)
        cell_ndisp = np.zeros(len(Z), dtype=np.float64)
        did_align = False
        qm = qm_raw
        v_tilde, eigvals_L, eigvecs_L, tau_comp = v_raw, eigL_raw, U_raw, tau_raw

    # 3. Stage-1 strictly label-blind Cauchy donor offsets + strictly x_p-blind NullOnlyFit
    log_off = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, v_tilde)
    null_leaf = fit_null_only_batch(
        qm.C_leaf, log_off, X0, P_full=X.shape[1], kappa=qm.kappa_leaf, X_full_for_wild=X
    )

    # 4. 100% Exchangeable DA inference (in-loop Stage-2 EB-Gauge + tau_comp-capped Correlated-SURE + q*)
    eff_counts = qm.n_eff_donor * qm.leaf_masses
    da_res = run_exchangeable_da_inference(
        qm.C_leaf, X, target_col, batch_strata, null_leaf, qm.kappa_leaf,
        v_tilde, eigvals_L, eigvecs_L, tau_comp, eff_counts,
        alpha=alpha, n_draws=n_draws, seed=seed,
    )

    # 5. Exact Firth-Jeffreys non-linear logFC + closed-form Asymmetric EB posterior-mean shrinkage
    #    (preserves well-supported fold changes while smoothly shrinking noisy zero-count leaves!)
    fit_firth = fit_pln_glmm_batch(
        qm.C_leaf, log_off, X, target_col, kappa=qm.kappa_leaf, shift_c=da_res["c_hat"]
    )
    leaf_beta_raw = fit_firth.beta + da_res["c_hat"]
    leaf_beta_eb = eb_posterior_mean_lfc(leaf_beta_raw, fit_firth.se, fit_firth.df_total, v_tilde)
    if da_res["lam_sure"] > 0.0:
        filt_f = 1.0 / (1.0 + da_res["lam_sure"] * eigvals_L)
        leaf_beta_eb_sm = eigvecs_L @ (filt_f * (eigvecs_L.T @ leaf_beta_eb))
        leaf_beta_final = np.where(da_res["use_sure_obs"], leaf_beta_eb_sm, leaf_beta_eb)
    else:
        leaf_beta_final = leaf_beta_eb
    leaf_lfc2 = leaf_beta_final / math.log(2.0)
    leaf_score = -np.log10(np.clip(da_res["leaf_pval"], 1e-300, 1.0))
    leaf_log_fdr = np.log(np.clip(da_res["leaf_fdr"], 1e-300, 1.0))
    leaf_sig_f = da_res["leaf_sig"].astype(np.float64)

    # 6. Exact Bayes-posterior streaming continuous per-cell projection (scales to 10M+ cells!)
    proj_da = project_leaf_values_streaming(
        Z_use, qm, np.column_stack([leaf_lfc2, leaf_log_fdr, leaf_score, leaf_sig_f]), device=device
    )
    da_lfc = proj_da[:, 0]
    da_fdr = np.clip(np.exp(proj_da[:, 1]), 0.0, 1.0)
    da_score = proj_da[:, 2]
    da_sig = da_fdr <= alpha

    # 7. Optional simultaneous streaming CSR intrinsic transcriptional state-shift testing
    intr_res = None
    if test_intrinsic and X_expr is not None:
        r_eff_states = float(np.sum(np.exp(-tau_comp * eigvals_L)))
        intr_res = test_intrinsic_state_shift(
            X_expr, Z_use, qm, X, target_col, batch_strata,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device,
            eff_n_states=r_eff_states,
        )

    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=cell_birth,
        normal_disp=cell_ndisp,
        did_align=did_align,
        state_score=intr_res.cell_score if intr_res is not None else None,
        state_fdr=intr_res.cell_fdr if intr_res is not None else None,
        state_sig=intr_res.cell_sig if intr_res is not None else None,
        state_shift_mag=intr_res.cell_shift_mag if intr_res is not None else None,
        intrinsic=intr_res,
        gene_names=gene_names,
        n_leaves=len(qm.leaf_masses),
        tau_comp=tau_comp,
        c_hat_log2=da_res["c_hat"] / math.log(2.0),
        pi0_hat=da_res["pi0_hat"],
        lam_sure=da_res["lam_sure"],
        q_star=da_res["q_star"],
        calibration_regime=da_res["regime"],
        contrast_name=col_names[target_col],
        design_columns=col_names,
        elapsed_s=time.perf_counter() - t0,
    )


def fit(
    adata,
    design: str = "~ condition",
    sample_key: str = "donor",
    contrast: str | None = None,
    use_rep: str | None = None,
    layer: str | None = None,
    alpha: float = 0.05,
    test_intrinsic: bool = False,
    align: Literal["auto", "none"] = "auto",
    n_draws: int = 250,
    seed: int = 0,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    key_added: str = "fulcrum",
    copy: bool = False,
) -> FulcrumResult:
    """
    Drop-in AnnData API for Fulcrum: continuous manifold differential abundance
    and intrinsic transcriptional state-shift testing.

    Writes per-cell results into `adata.obs[f"{key_added}_*"]` and summary metadata
    into `adata.uns[key_added]`, and returns a `FulcrumResult`.
    """
    target = adata.copy() if copy else adata

    if use_rep is None:
        for cand in ("X_pca", "X_scVI", "X_scvi", "X_harmony", "X_emb"):
            if cand in target.obsm:
                use_rep = cand
                break
        if use_rep is None:
            raise ValueError("Could not infer embedding in adata.obsm; pass `use_rep=` explicitly.")
    Z = np.asarray(target.obsm[use_rep])
    sample_ids = target.obs[sample_key].astype(str).values
    donor_names = np.unique(sample_ids)
    obs_tmp = target.obs.copy()
    obs_tmp["_fulcrum_sample_"] = sample_ids
    # Verify every obs column referenced in design is constant within each sample_key
    import re
    patsy_reserved = {"C", "I", "Q", "bs", "cr", "cc", "te", "np", "log", "log1p", "sqrt", "standardize", "center", "Treatment", "Sum", "Helmert", "Diff", "Poly"}
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", design)) - patsy_reserved
    design_obs_cols = [c for c in target.obs.columns if c in tokens]
    grp = obs_tmp.groupby("_fulcrum_sample_", observed=True)
    for col in design_obs_cols:
        n_per_sample = grp[col].nunique(dropna=False)
        if int(n_per_sample.max()) > 1:
            bad = n_per_sample[n_per_sample > 1].index.tolist()[:3]
            raise ValueError(
                f"Design covariate '{col}' is not constant within sample_key '{sample_key}' "
                f"(e.g. samples {bad}). Supply sample-level covariates or include the varying factor in sample_key."
            )
    sample_meta = grp.first().loc[donor_names]

    X_expr = None
    gene_names = None
    if test_intrinsic:
        X_expr = target.layers[layer] if layer is not None else target.X
        gene_names = np.asarray(target.var_names, dtype=str)

    res = fit_arrays(
        Z=Z,
        sample_ids=sample_ids,
        sample_meta=sample_meta,
        design=design,
        contrast=contrast,
        X_expr=X_expr,
        gene_names=gene_names,
        alpha=alpha,
        test_intrinsic=test_intrinsic,
        align=align,
        n_draws=n_draws,
        seed=seed,
        device=device,
    )

    target.obs[f"{key_added}_da_lfc"] = res.da_lfc.astype(np.float32)
    target.obs[f"{key_added}_da_fdr"] = res.da_fdr.astype(np.float32)
    target.obs[f"{key_added}_da_score"] = res.da_score.astype(np.float32)
    target.obs[f"{key_added}_da_sig"] = res.da_sig.astype(bool)
    target.obs[f"{key_added}_birth_index"] = res.birth_index.astype(np.float32)
    if res.intrinsic is not None:
        target.obs[f"{key_added}_state_score"] = res.state_score.astype(np.float32)
        target.obs[f"{key_added}_state_fdr"] = res.state_fdr.astype(np.float32)
        target.obs[f"{key_added}_state_sig"] = res.state_sig.astype(bool)
        target.obs[f"{key_added}_state_shift_mag"] = res.state_shift_mag.astype(np.float32)

    target.uns[key_added] = {
        "design": design,
        "sample_key": sample_key,
        "contrast": res.contrast_name,
        "alpha": alpha,
        "n_leaves": res.n_leaves,
        "tau_comp": res.tau_comp,
        "c_hat_log2": res.c_hat_log2,
        "pi0_hat": res.pi0_hat,
        "lam_sure": res.lam_sure,
        "q_star": res.q_star,
        "calibration_regime": res.calibration_regime,
        "did_align": res.did_align,
        "elapsed_s": res.elapsed_s,
    }
    return res
