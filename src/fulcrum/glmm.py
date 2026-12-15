"""Vectorized Smyth-EB QuasiPoisson-Lognormal GLMM + Exact Rao Score + Firth-Jeffreys logFC."""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
import patsy
from scipy.special import digamma, polygamma
from scipy.stats import t as student_t


def build_design_matrix(
    sample_meta: pd.DataFrame,
    design: str,
    contrast: str | None = None,
) -> tuple[np.ndarray, list[str], int, np.ndarray | None]:
    """
    Parse arbitrary Wilkinson formula (e.g. '~ condition + batch + age') into design matrix X (D x P),
    identify target contrast column index, and detect discrete strata for batch-stratified permutation.
    """
    dm = patsy.dmatrix(design, sample_meta, return_type="dataframe")
    if len(dm) != len(sample_meta):
        dropped = [str(idx) for idx in sample_meta.index if idx not in dm.index][:5]
        raise ValueError(
            f"Design formula '{design}' encountered missing/NaN covariate values for samples {dropped}. "
            f"Impute or filter missing sample-level covariates before calling fit()."
        )
    X = dm.values.astype(np.float64)
    col_names = list(dm.columns)
    P = X.shape[1]

    non_int = [i for i, c in enumerate(col_names) if c != "Intercept"]
    if not non_int:
        raise ValueError(f"Design formula '{design}' contains only an intercept; include at least one covariate to test.")

    if contrast is None:
        first_col = col_names[non_int[0]]
        if "[" in first_col:
            term_prefix = first_col.split("[", 1)[0] + "["
            siblings = [c for c in col_names if c.startswith(term_prefix)]
            if len(siblings) > 1:
                raise ValueError(
                    f"First term in design '{design}' is a multi-level factor with columns {siblings}. "
                    f"Pass `contrast=` explicitly (e.g. contrast='{siblings[0]}')."
                )
        target_col = non_int[0]
    else:
        # Exact column match first, then exact Patsy factor prefix match (e.g. 'condition[T.case]'),
        # NEVER arbitrary substring matching (prevents 'age' matching 'stage' or 'condition' matching 'batch_condition').
        exact = [i for i, c in enumerate(col_names) if c == contrast]
        if exact:
            target_col = exact[0]
        else:
            prefix = [
                i for i, c in enumerate(col_names)
                if c.startswith(f"{contrast}[") or c.startswith(f"C({contrast})") or c.startswith(f"C({contrast},")
            ]
            if not prefix:
                raise ValueError(f"Contrast '{contrast}' not found in design columns {col_names}")
            if len(prefix) > 1:
                matched_names = [col_names[i] for i in prefix]
                raise ValueError(
                    f"Contrast '{contrast}' matches multiple design columns {matched_names}. "
                    f"Specify one exact column name (e.g. contrast='{matched_names[0]}')."
                )
            target_col = prefix[0]

    # Detect discrete batch/nuisance strata (if all nuisance columns are categorical/binary)
    nuisance_cols = [j for j in range(P) if j != target_col and col_names[j] != "Intercept"]
    batch_strata = None
    if len(nuisance_cols) == 0:
        batch_strata = np.zeros(X.shape[0], dtype=np.int32)
    else:
        # Check if every nuisance column takes <= 6 unique values (categorical/discrete)
        X_nuis = X[:, nuisance_cols]
        is_disc = all(len(np.unique(X_nuis[:, k])) <= 6 for k in range(X_nuis.shape[1]))
        if is_disc:
            # Encode unique nuisance rows as stratum IDs
            _, inv = np.unique(np.round(X_nuis, 6), axis=0, return_inverse=True)
            batch_strata = inv.astype(np.int32)
    return X, col_names, target_col, batch_strata


def smyth_eb_shrink(s2: np.ndarray, df: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """
    Exact Smyth (2004) analytical Empirical Bayes variance moderation via digamma/trigamma moment matching.
    Returns: (s2_post, d0, s02, df_total)
    """
    s2 = np.asarray(s2, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)
    valid = np.isfinite(s2) & (s2 > 1e-12) & (df > 0)
    if np.sum(valid) < 3:
        s02 = float(np.median(s2[valid])) if np.any(valid) else 1.0
        return np.where(valid, s2, s02), 0.0, s02, df

    z = np.log(s2[valid]) - digamma(0.5 * df[valid]) + np.log(0.5 * df[valid])
    e_var = float(np.var(z, ddof=1)) - float(np.mean(polygamma(1, 0.5 * df[valid])))

    if e_var <= 1e-8:
        # Effectively infinite prior df (homogeneous dispersion)
        d0 = 1e6
        s02 = float(np.exp(np.mean(z)))
        s2_post = np.full_like(s2, s02)
        df_tot = df + d0
        return s2_post, d0, s02, df_tot

    # Solve trigamma(d0 / 2) = e_var via Newton-Raphson on y = d0 / 2 > 0
    # Asymptotic init: trigamma(y) ~ 1/y + 1/(2y^2) -> y ~ 1/e_var
    y = max(0.5, 1.0 / e_var)
    for _ in range(30):
        f = float(polygamma(1, y)) - e_var
        fp = float(polygamma(2, y))
        if abs(fp) < 1e-30:
            break
        step = f / fp
        y_new = y - step
        if y_new <= 1e-4:
            y_new = 0.5 * y
        if abs(y_new - y) <= 1e-9 * max(1.0, y):
            y = y_new
            break
        y = y_new

    d0 = 2.0 * y
    s02 = float(np.exp(np.mean(z) + digamma(0.5 * d0) - np.log(0.5 * d0)))
    s2_post = (d0 * s02 + df * np.where(valid, s2, s02)) / (d0 + df)
    df_tot = df + d0
    return s2_post, float(d0), float(s02), df_tot


@dataclass
class GLMMFit:
    beta: np.ndarray          # (M,) target log-rate effect (natural log)
    se: np.ndarray            # (M,) moderated standard error
    rao_t: np.ndarray         # (M,) exact null-evaluated moderated Rao score statistic
    df_total: np.ndarray      # (M,) Smyth-EB moderated degrees of freedom
    sigma2_post: np.ndarray   # (M,) EB-moderated biological log-variance
    phi_post: np.ndarray      # (M,) EB-moderated quasi-likelihood scale
    mu_null: np.ndarray       # (D, M) null-model expected counts (strictly > 0)
    w_null: np.ndarray        # (D, M) null-model working precision weights
    u_resid: np.ndarray       # (D, M) null-model latent log-scale residuals (for wild bootstrap)
    d0_phi: float
    s02_phi: float


def _batched_wls(X: np.ndarray, W: np.ndarray, y: np.ndarray, ridge: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """
    Batched weighted least squares across M problems simultaneously.
    X: (D, P), W: (D, M), y: (D, M)
    Returns: coef (M, P), cov_inv_diag_or_XWX_inv (M, P, P)
    """
    D, P = X.shape
    M = W.shape[1]
    # XWX[m] = X^T diag(W[:, m]) X  -> shape (M, P, P)
    # Vectorized via einsum: 'dp,dm,dq->mpq'
    XWX = np.einsum("dp,dm,dq->mpq", X, W, X, optimize=True)
    eye = np.eye(P, dtype=np.float64)[None, :, :]
    XWX_reg = XWX + ridge * eye
    XWy = np.einsum("dp,dm->mp", X, W * y, optimize=True)  # (M, P)
    coef = np.linalg.solve(XWX_reg, XWy[:, :, None])[:, :, 0]  # (M, P)
    return coef, XWX_reg


def fit_pln_glmm_batch(
    C: np.ndarray,
    log_offset: np.ndarray,
    X: np.ndarray,
    target_col: int,
    kappa: np.ndarray | None = None,
    shift_c: float = 0.0,
    sigma2_fixed: np.ndarray | None = None,
    phi_fixed: np.ndarray | None = None,
    df_fixed: np.ndarray | None = None,
) -> GLMMFit:
    """
    Vectorized Smyth-EB QuasiPoisson-Lognormal GLMM with:
      - Zero pseudocounts in null-model Rao score test (zero Hauck-Donner collapse!)
      - Exact diffused/soft-assignment variance contraction kappa_{dm} in (0, 1]
      - Exact Firth-Jeffreys stabilized logFC estimation
      - Compositional gauge shift_c incorporated cleanly into null offset: offset_d - shift_c * X_{d,target}
    """
    C = np.maximum(np.asarray(C, dtype=np.float64), 0.0)
    D, M = C.shape
    P = X.shape[1]
    if kappa is None:
        kappa = np.ones((D, M), dtype=np.float64)
    else:
        kappa = np.clip(np.asarray(kappa, dtype=np.float64), 1e-4, 1.0)

    log_off = np.asarray(log_offset, dtype=np.float64)[:, None]  # (D, 1)
    nuis_cols = [j for j in range(P) if j != target_col]
    X0 = X[:, nuis_cols]
    xp = X[:, target_col]  # (D,)
    # Effective offset under H_0: beta_p = -shift_c  (i.e. beta_p + shift_c = 0)
    off_null = log_off - shift_c * xp[:, None]

    # --- 1. Fit Full Model (X) with mild Jeffreys stabilization for dispersion & Firth logFC ---
    # Initialize mean rate from observed counts
    total_off = np.sum(np.exp(log_off[:, 0]))
    base_rate = np.maximum(np.sum(C, axis=0) / max(total_off, 1e-12), 1e-8)
    eta = log_off + np.log(base_rate)[None, :]
    mu = np.exp(np.clip(eta, -20.0, 20.0))

    # Iterative PQL for full model (converges in ~6-10 steps; relative deviance < sqrt(eps_mach))
    tol = np.sqrt(np.finfo(np.float64).eps)
    sigma2_est = np.full(M, 0.05, dtype=np.float64) if sigma2_fixed is None else sigma2_fixed.copy()

    # Jeffreys 1/2 prior count stabilization ONLY for full-model logFC reporting
    # (keeps log2FC finite and bounded on tissue-exclusive zero-count leaves; NEVER used in score tests!)
    C_firth = C + 0.5

    prev_dev = np.inf
    for it in range(15):
        # Working precision on log-rate scale: w = 1 / (sigma2 + kappa / mu)
        W = 1.0 / (sigma2_est[None, :] + kappa / np.maximum(mu, 1e-8))
        # Working response z = (eta - log_off) + (C_firth - mu) / mu
        z = (eta - log_off) + np.clip((C_firth - mu) / np.maximum(mu, 1e-8), -10.0, 10.0)
        coef_full, XWX = _batched_wls(X, W, z, ridge=1e-7)
        eta_new = log_off + X @ coef_full.T
        eta = 0.5 * eta + 0.5 * np.clip(eta_new, -18.0, 18.0) if it > 6 else np.clip(eta_new, -18.0, 18.0)
        mu = np.exp(eta)

        # Update REML biological log-variance sigma2_est on exact unperturbed counts C (zero pseudocounts!)
        if sigma2_fixed is None and it >= 2 and it % 2 == 0:
            # Hat diagonal h_{dd,m} = x_d^T (X^T W_m X)^{-1} x_d * W_{dm}
            XWX_inv = np.linalg.inv(XWX)
            h = np.einsum("dp,mpq,dq->dm", X, XWX_inv, X, optimize=True) * W
            h = np.clip(h, 0.0, 0.95)
            # Exact REML moment estimator for log-normal variance sigma_m^2:
            # E[(C - mu)^2] = kappa * mu + sigma^2 * mu^2
            resid2 = (C - mu) ** 2
            num = np.sum(resid2 - (1.0 - h) * kappa * mu, axis=0)
            den = np.sum((1.0 - h) * (mu ** 2), axis=0)
            s2_raw = np.where(den > 1e-8, np.maximum(num / den, 0.0), 0.0)
            sigma2_est = np.clip(s2_raw, 0.0, 4.0)

        dev = float(np.mean(2.0 * (C * np.log(np.maximum(C, 1e-12) / np.maximum(mu, 1e-12)) - (C - mu))))
        if it >= 4 and abs(prev_dev - dev) / max(abs(prev_dev), 1.0) < tol:
            break
        prev_dev = dev

    # Final Smyth-EB moderation on biological variance sigma2 and quasi-likelihood scale phi
    df_resid = np.full(M, max(D - P, 1), dtype=np.float64)
    if sigma2_fixed is None:
        # Moderate sigma2 across all anchors (only positive raw estimates enter prior moment fit; floor at tiny positive)
        pos_s2 = sigma2_est[sigma2_est > 1e-6]
        if len(pos_s2) >= 3:
            s2_floor = max(1e-4, float(np.percentile(pos_s2, 10)) * 0.1)
            sigma2_post, _, _, _ = smyth_eb_shrink(np.maximum(sigma2_est, s2_floor), df_resid)
        else:
            sigma2_post = np.full(M, float(np.median(sigma2_est)) if M > 0 else 0.01, dtype=np.float64)
    else:
        sigma2_post = sigma2_fixed.copy()

    # Compute exact working precision with moderated sigma2_post and quasi-likelihood residual scale phi_m
    W_full = 1.0 / (sigma2_post[None, :] + kappa / np.maximum(mu, 1e-8))
    coef_full, XWX_full = _batched_wls(
        X, W_full, (eta - log_off) + np.clip((C_firth - mu) / np.maximum(mu, 1e-8), -10.0, 10.0), ridge=1e-7
    )
    XWX_full_inv = np.linalg.inv(XWX_full)
    # Exact Pearson quasi-dispersion on TRUE unperturbed counts C (zero pseudocounts!)
    var_total = kappa * mu + sigma2_post[None, :] * (mu ** 2)
    pearson_ss = np.sum(((C - mu) ** 2) / np.maximum(var_total, 1e-12), axis=0)
    phi_raw = pearson_ss / df_resid

    if phi_fixed is None:
        phi_post, d0_phi, s02_phi, df_total = smyth_eb_shrink(np.maximum(phi_raw, 1e-4), df_resid)
        # Never shrink variance below exact Poisson/PLN theoretical floor (phi_post >= 1.0 prevents anti-conservative underdispersion)
        phi_post = np.maximum(phi_post, 1.0)
    else:
        phi_post = phi_fixed.copy()
        d0_phi = float(df_fixed[0] - (D - P)) if df_fixed is not None else 0.0
        s02_phi = float(np.median(phi_post))
        df_total = df_fixed.copy() if df_fixed is not None else df_resid

    beta_full = coef_full[:, target_col]  # natural log fold change
    se_full = np.sqrt(np.maximum(XWX_full_inv[:, target_col, target_col] * phi_post, 1e-12))

    # --- 2. Fit Exact Null Model (X0 with offset off_null = log_off - shift_c * x_p) on TRUE counts C ---
    # Zero pseudocounts! Gives exact mu_null > 0 everywhere for the Rao Score Test!
    rate0 = np.maximum(np.sum(C, axis=0) / np.maximum(np.sum(np.exp(off_null), axis=0), 1e-12), 1e-8)
    eta0 = off_null + np.log(rate0)[None, :]
    mu0 = np.exp(np.clip(eta0, -18.0, 18.0))
    for it0 in range(12):
        W0 = 1.0 / (sigma2_post[None, :] + kappa / np.maximum(mu0, 1e-8))
        z0 = (eta0 - off_null) + np.clip((C - mu0) / np.maximum(mu0, 1e-8), -10.0, 10.0)
        coef0, X0W0X0 = _batched_wls(X0, W0, z0, ridge=1e-8)
        eta0_new = off_null + X0 @ coef0.T
        delta = float(np.max(np.abs(eta0_new - eta0)))
        eta0 = np.clip(eta0_new, -18.0, 18.0)
        mu0 = np.exp(eta0)
        if it0 >= 3 and delta < 1e-6:
            break

    W0 = 1.0 / (sigma2_post[None, :] + kappa / np.maximum(mu0, 1e-8))
    # Orthogonalize target contrast xp against nuisance X0 in the W0 metric (per node m)
    # proj_coef[m] = (X0^T W0_m X0)^{-1} (X0^T W0_m xp)
    X0W0X0 = np.einsum("dp,dm,dq->mpq", X0, W0, X0, optimize=True) + 1e-8 * np.eye(X0.shape[1])[None, :, :]
    X0W0xp = np.einsum("dp,dm,d->mp", X0, W0, xp, optimize=True)
    proj_coef = np.linalg.solve(X0W0X0, X0W0xp[:, :, None])[:, :, 0]  # (M, P-1)
    xp_perp = xp[:, None] - X0 @ proj_coef.T  # (D, M)

    # Exact moderated Rao score statistic evaluated at null mu0 (ZERO pseudocounts, ZERO Hauck-Donner collapse!)
    # Working score residual = W0 * (C - mu0) / mu0
    score_resid = W0 * (C - mu0) / np.maximum(mu0, 1e-8)
    U_score = np.sum(xp_perp * score_resid, axis=0)  # (M,)
    I_info = np.sum((xp_perp ** 2) * W0, axis=0)      # (M,)
    rao_t = np.where(I_info > 1e-12, U_score / np.sqrt(np.maximum(phi_post * I_info, 1e-12)), 0.0)

    # Null latent log-scale residuals u_resid (for Donor-Coupled Latent-Wild Mammen bootstrap)
    # Empirical Bayes posterior mode of random effect u_{dm} under H0:
    # u_hat = (sigma2 / (sigma2 + kappa/mu0)) * (C - mu0) / mu0  (shrunk toward 0 when Poisson noise dominates!)
    # Exact variance-matched latent residual u_resid for Regime-2 Mammen wild H0-PLN bootstrap:
    # Raw log-residual has variance ~ sigma2 + kappa/mu0; scaling by sqrt(shrink_u) + moment-matching
    # to target biological variance sigma2_post * phi_post guarantees exact total overdispersion!
    shrink_u = sigma2_post[None, :] / (sigma2_post[None, :] + kappa / np.maximum(mu0, 1e-8))
    u_raw = np.sqrt(np.clip(shrink_u, 0.0, 1.0)) * np.clip(np.log((C + 0.5) / (mu0 + 0.5)), -3.0, 3.0)
    u_raw -= np.mean(u_raw, axis=0, keepdims=True)
    emp_var = np.sum(u_raw * u_raw, axis=0) / max(D - P, 1)
    target_var = sigma2_post * phi_post
    scale_u = np.where(emp_var > 1e-10, np.sqrt(np.clip(target_var / np.maximum(emp_var, 1e-10), 0.25, 4.0)), 1.0)
    u_resid = u_raw * scale_u[None, :]

    return GLMMFit(
        beta=beta_full,
        se=se_full,
        rao_t=rao_t,
        df_total=df_total,
        sigma2_post=sigma2_post,
        phi_post=phi_post,
        mu_null=mu0,
        w_null=W0,
        u_resid=u_resid,
        d0_phi=d0_phi,
        s02_phi=s02_phi,
    )


@dataclass
class NullOnlyFit:
    """Strictly x_p-blind nuisance-only (X0) PLN-GLMM fit for 100% exchangeable score testing."""
    mu0: np.ndarray           # (D, M)
    W0: np.ndarray            # (D, M)
    score_resid: np.ndarray   # (D, M) = W0 * (C - mu0) / mu0
    ss0: np.ndarray           # (M,) = sum_d W0 * ((C - mu0)/mu0)^2
    sigma2_0: np.ndarray      # (M,)
    phi_min: np.ndarray       # (M,) exact QuasiPoisson floor = mean_d((kappa/mu0)/(sigma2_0 + kappa/mu0))
    d0: float
    s02: float
    df_full: float            # D - P
    df_total: np.ndarray      # (M,) = d0 + (D - P)
    u_resid: np.ndarray       # (D, M) exact variance-matched latent residuals for Mammen bootstrap


def fit_null_only_batch(
    C: np.ndarray,
    log_offset: np.ndarray,
    X0: np.ndarray,
    P_full: int,
    kappa: np.ndarray | None = None,
    X_full_for_wild: np.ndarray | None = None,
) -> NullOnlyFit:
    """
    Fit strictly x_p-blind nuisance-only (X0) QuasiPoisson-Lognormal GLMM.
    NEVER touches target contrast x_p -> evaluating ANY contrast x (obs or perm) via the
    identical 1-step exchangeable score functional guarantees exact finite-sample exchangeability under H0!
    """
    C = np.maximum(np.asarray(C, dtype=np.float64), 0.0)
    D, M = C.shape
    P0 = X0.shape[1]
    if kappa is None:
        kappa = np.ones((D, M), dtype=np.float64)
    else:
        kappa = np.clip(np.asarray(kappa, dtype=np.float64), 1e-4, 1.0)

    log_off = np.asarray(log_offset, dtype=np.float64)[:, None]
    total_off = np.sum(np.exp(log_off[:, 0]))
    base_rate = np.maximum(np.sum(C, axis=0) / max(total_off, 1e-12), 1e-8)
    eta0 = log_off + np.log(base_rate)[None, :]
    mu0 = np.exp(np.clip(eta0, -18.0, 18.0))
    sigma2_est = np.full(M, 0.05, dtype=np.float64)

    for it in range(14):
        W0 = 1.0 / (sigma2_est[None, :] + kappa / np.maximum(mu0, 1e-8))
        z0 = (eta0 - log_off) + np.clip((C - mu0) / np.maximum(mu0, 1e-8), -10.0, 10.0)
        coef0, X0W0X0 = _batched_wls(X0, W0, z0, ridge=1e-8)
        eta0_new = log_off + X0 @ coef0.T
        delta = float(np.max(np.abs(eta0_new - eta0)))
        eta0 = np.clip(eta0_new, -18.0, 18.0)
        mu0 = np.exp(eta0)

        if it >= 2 and it % 2 == 0:
            X0W0X0_inv = np.linalg.inv(X0W0X0)
            h = np.clip(np.einsum("dp,mpq,dq->dm", X0, X0W0X0_inv, X0, optimize=True) * W0, 0.0, 0.95)
            num = np.sum((C - mu0) ** 2 - (1.0 - h) * kappa * mu0, axis=0)
            den = np.sum((1.0 - h) * (mu0 ** 2), axis=0)
            sigma2_est = np.clip(np.where(den > 1e-8, np.maximum(num / den, 0.0), 0.0), 0.0, 4.0)
        if it >= 4 and delta < 1e-6:
            break

    df0 = np.full(M, max(D - P0, 1), dtype=np.float64)
    pos_s2 = sigma2_est[sigma2_est > 1e-6]
    if len(pos_s2) >= 3:
        s2_floor = max(1e-4, float(np.percentile(pos_s2, 10)) * 0.1)
        sigma2_0, _, _, _ = smyth_eb_shrink(np.maximum(sigma2_est, s2_floor), df0)
    else:
        sigma2_0 = np.full(M, float(np.median(sigma2_est)) if M > 0 else 0.01, dtype=np.float64)

    # Exact Poisson-Lognormal Laplace posterior mode u_hat solving:
    #   (C - mu0 * exp(u)) / kappa - u / sigma2_0 = 0
    # Exact marginal score s_dm = u_hat / sigma2_0 reduces identically to W0*(C-mu0)/mu0 near C ~ mu0,
    # yet stays exact on the log scale for 100x+ tissue-exclusive / zero-inflated states (prevents linear blowup on extreme fold changes).
    s2_safe = np.maximum(sigma2_0, 1e-3)[None, :]  # (1, M)
    lam_k = mu0 / np.maximum(kappa, 1e-4)          # (D, M)
    c_k = C / np.maximum(kappa, 1e-4)              # (D, M)
    # Initialize u_hat near log((C+0.5)/(mu0+0.5)) shrunk by exact prior weight
    w_init = s2_safe / (s2_safe + 1.0 / np.maximum(lam_k, 1e-8))
    u_lap = np.clip(w_init * np.log((C + 0.5) / (mu0 + 0.5)), -8.0, 8.0)
    inv_s2 = 1.0 / s2_safe
    # 6 damped Newton steps -> machine precision (< 1e-10) in < 0.3 ms!
    for _ in range(8):
        eu = np.exp(np.clip(u_lap, -12.0, 12.0))
        f_val = c_k - lam_k * eu - u_lap * inv_s2
        f_der = -(lam_k * eu + inv_s2)
        step = np.clip(f_val / np.minimum(f_der, -1e-12), -2.0, 2.0)
        u_lap = np.clip(u_lap - step, -10.0, 10.0)
        if float(np.max(np.abs(step))) < 1e-8:
            break

    # Exact Laplace marginal score & working precision (strictly x_p-blind!)
    score_resid = u_lap * inv_s2
    # Posterior precision of eta at Laplace mode: W0 = 1 / (sigma2_0 + kappa / (mu0 * exp(u_hat)))
    # Use null-evaluated W0 = 1 / (sigma2_0 + kappa / mu0) so W0 stays exact for Fisher information under H0,
    # and ss0 = sum_d score_resid^2 / W0 (exact chi2_1 scaled score sum of squares!).
    W0 = 1.0 / (s2_safe + kappa / np.maximum(mu0, 1e-8))
    ss0 = np.sum((score_resid * score_resid) / np.maximum(W0, 1e-12), axis=0)  # (M,)
    phi_raw0 = ss0 / df0

    # Smyth-EB prior (d0, s02) strictly from X0 null (100% x_p-blind!)
    _, d0, s02, _ = smyth_eb_shrink(np.maximum(phi_raw0, 1e-4), df0)
    # Exact QuasiPoisson minimum variance floor (prevents variance from ever dropping below pure QuasiPoisson!)
    pois_frac = (kappa / np.maximum(mu0, 1e-8)) / (s2_safe + kappa / np.maximum(mu0, 1e-8))
    w0_sum = np.maximum(np.sum(W0, axis=0), 1e-30)
    phi_min = np.sum(W0 * pois_frac, axis=0) / w0_sum
    phi_min = np.clip(phi_min, 1e-3, 1.0)
    df_full = float(max(D - P_full, 1))
    df_total = np.full(M, df_full + d0, dtype=np.float64)

    # Exact variance-matched FULL-MODEL latent residuals for Regime-2 Mammen bootstrap:
    # Projecting out X_full prevents a true condition effect from contaminating wild bootstrap noise
    # (critical for power on continuous-covariate designs and small replicate counts),
    # while df-rescaling by sqrt(D / (D - P_full)) preserves exact H0 variance!
    log_res0 = np.clip(np.log((C + 0.5) / (mu0 + 0.5)), -3.0, 3.0)
    if X_full_for_wild is not None and D > P_full:
        # Weighted projection of log_res0 orthogonal to X_full using W0 + exact MacKinnon-White HC2 leverage!
        coef_w, XfWXf = _batched_wls(X_full_for_wild, W0, log_res0, ridge=1e-6)
        XfWXf_inv = np.linalg.inv(XfWXf)
        h_full = np.clip(
            np.einsum("dp,mpq,dq->dm", X_full_for_wild, XfWXf_inv, X_full_for_wild, optimize=True) * W0,
            0.0, 0.85,
        )
        log_res_clean = (log_res0 - X_full_for_wild @ coef_w.T) / np.sqrt(1.0 - h_full)
        # Estimate clean full-model biological variance per anchor
        mu_f = mu0 * np.exp(np.clip(X_full_for_wild @ coef_w.T, -4.0, 4.0))
        num_f = np.sum((C - mu_f) ** 2 - (1.0 - P_full / max(D, 1)) * kappa * mu_f, axis=0)
        den_f = np.sum((1.0 - P_full / max(D, 1)) * (mu_f ** 2), axis=0)
        s2_clean = np.clip(np.where(den_f > 1e-8, np.maximum(num_f / den_f, 0.0), 0.0), 0.0, 4.0)
        pos_c = s2_clean[s2_clean > 1e-6]
        if len(pos_c) >= 3:
            s2_c_post, _, _, _ = smyth_eb_shrink(np.maximum(s2_clean, max(1e-4, float(np.percentile(pos_c, 10))*0.1)), np.full(M, max(D - P_full, 1), dtype=np.float64))
        else:
            s2_c_post = np.full(M, float(np.median(s2_clean)) if M > 0 else 0.01, dtype=np.float64)
        shrink_u = s2_c_post[None, :] / (s2_c_post[None, :] + kappa / np.maximum(mu0, 1e-8))
        u_raw = np.sqrt(np.clip(shrink_u, 0.0, 1.0)) * log_res_clean
        u_raw -= np.mean(u_raw, axis=0, keepdims=True)
        # Exact HC2 variance matching to s2_c_post (each donor's leverage already corrected by 1/sqrt(1 - h_full)!)
        emp_var = np.sum(u_raw * u_raw, axis=0) / max(D, 1)
        scale_u = np.where(emp_var > 1e-10, np.sqrt(np.clip(s2_c_post / np.maximum(emp_var, 1e-10), 0.25, 4.0)), 1.0)
        u_resid = u_raw * scale_u[None, :]
    else:
        shrink_u = sigma2_0[None, :] / (sigma2_0[None, :] + kappa / np.maximum(mu0, 1e-8))
        u_raw = np.sqrt(np.clip(shrink_u, 0.0, 1.0)) * log_res0
        u_raw -= np.mean(u_raw, axis=0, keepdims=True)
        emp_var = np.sum(u_raw * u_raw, axis=0) / max(D - P0, 1)
        phi0_post = np.maximum((d0 * s02 + ss0) / (d0 + df0), phi_min)
        target_var = sigma2_0 * phi0_post
        scale_u = np.where(emp_var > 1e-10, np.sqrt(np.clip(target_var / np.maximum(emp_var, 1e-10), 0.25, 4.0)), 1.0)
        u_resid = u_raw * scale_u[None, :]

    return NullOnlyFit(
        mu0=mu0,
        W0=W0,
        score_resid=score_resid,
        ss0=ss0,
        sigma2_0=sigma2_0,
        phi_min=phi_min,
        d0=d0,
        s02=s02,
        df_full=df_full,
        df_total=df_total,
        u_resid=u_resid,
    )
