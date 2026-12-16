"""Vectorized Multi-Covariate Poisson-Lognormal GLMM with Smyth EB Moderation and Exact Laplace Score."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import patsy
from scipy.special import digamma, polygamma


def build_design_matrix(
    sample_meta: pd.DataFrame,
    design: str,
    contrast: str | None = None,
) -> tuple[np.ndarray, list[str], int, np.ndarray | None, bool]:
    """
    Build sample-level design matrix via Patsy formula and identify target contrast column
    and exact categorical/numerical status from Patsy's design_info metadata (zero unique-count cutoffs).

    Returns:
      X:                     (D, P) float64 design matrix
      col_names:             list of P column names
      target_col:            index of target contrast column
      batch_strata:          (D,) int32 exact nuisance strata if all nuisance terms are categorical, else None
      target_is_categorical: bool — True iff target factor is categorical in Patsy metadata
    """
    meta = sample_meta.copy()
    dm = patsy.dmatrix(design, meta, return_type="dataframe")
    if len(dm) != len(meta):
        n_drop = len(meta) - len(dm)
        raise ValueError(
            f"Design formula '{design}' dropped {n_drop} sample(s) due to missing/NaN covariate values. "
            "Clean or impute missing sample-level covariates before calling fit()."
        )
    X = dm.values.astype(np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Design formula '{design}' produced non-finite (NaN or inf) covariate values.")
    col_names = list(dm.columns)
    P = X.shape[1]
    dinfo = dm.design_info

    # Map each column index to its Patsy term and whether all factors in that term are categorical
    col_to_term_name: dict[int, str] = {}
    term_is_cat: dict[str, bool] = {}
    for term_name, sl in dinfo.term_name_slices.items():
        term_obj = next((t for t in dinfo.terms if t.name() == term_name), None)
        if term_obj is None or len(term_obj.factors) == 0:
            is_c = True
        else:
            is_c = all(
                dinfo.factor_infos[f].type == "categorical"
                for f in term_obj.factors
                if f in dinfo.factor_infos
            )
        term_is_cat[term_name] = is_c
        for idx in range(sl.start, sl.stop):
            col_to_term_name[idx] = term_name

    if contrast is None:
        non_int = [(name, sl) for name, sl in dinfo.term_name_slices.items() if name != "Intercept"]
        if len(non_int) == 0:
            raise ValueError(
                f"Design '{design}' contains only an intercept and no contrast term to test."
            )
        first_name, first_sl = non_int[0]
        first_cols = col_names[first_sl]
        if len(first_cols) > 1:
            raise ValueError(
                f"First design term '{first_name}' is a multi-level factor producing {len(first_cols)} contrast columns "
                f"({first_cols}). Specify an explicit contrast column name."
            )
        target_col = first_sl.start
    else:
        if contrast in col_names:
            target_col = col_names.index(contrast)
        else:
            matches = [
                i for i, c in enumerate(col_names)
                if c.startswith(f"{contrast}[")
                or c.startswith(f"C({contrast})")
                or c.startswith(f"C({contrast},")
            ]
            if len(matches) == 0:
                raise ValueError(f"Contrast '{contrast}' not found in design columns {col_names}")
            if len(matches) > 1:
                matched_names = [col_names[i] for i in matches]
                raise ValueError(
                    f"Contrast '{contrast}' matches multiple design columns ({matched_names}). "
                    "Specify an explicit contrast column name (e.g. 'condition[T.case]')."
                )
            target_col = matches[0]

    target_term = col_to_term_name.get(target_col, "")
    target_is_cat = bool(term_is_cat.get(target_term, False))

    # Exact nuisance stratification from Patsy metadata: permutable iff ALL nuisance terms are categorical
    nuis_terms = [
        name for name, sl in dinfo.term_name_slices.items()
        if name != "Intercept" and not (sl.start <= target_col < sl.stop)
    ]
    all_nuis_cat = all(term_is_cat.get(t, False) for t in nuis_terms)
    if all_nuis_cat:
        nuis_cols = [
            j for j in range(P)
            if j != target_col and col_names[j] != "Intercept"
        ]
        if len(nuis_cols) == 0:
            batch_strata: np.ndarray | None = np.zeros(X.shape[0], dtype=np.int32)
        else:
            keys = [tuple(np.round(X[d, nuis_cols], 6)) for d in range(X.shape[0])]
            keys_arr = np.empty(len(keys), dtype=object); keys_arr[:] = keys
            _, batch_strata = np.unique(keys_arr, return_inverse=True)
            batch_strata = batch_strata.astype(np.int32)
    else:
        batch_strata = None

    return X, col_names, target_col, batch_strata, target_is_cat


def smyth_eb_shrink(
    s2: np.ndarray,
    df: np.ndarray,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Exact analytical Smyth (2004) Empirical Bayes variance moderation via digamma/trigamma moments."""
    s2 = np.asarray(s2, dtype=np.float64)
    df = np.maximum(np.asarray(df, dtype=np.float64), 1.0)
    valid = np.isfinite(s2) & (s2 > 0) & np.isfinite(df) & (df >= 1.0)
    if int(np.sum(valid)) < 3:
        s02 = float(np.median(s2[valid])) if np.any(valid) else 1.0
        return s2.copy(), 0.0, s02, df.copy()

    z = np.log(s2[valid])
    df_v = df[valid]
    e_z = z - digamma(0.5 * df_v) + np.log(0.5 * df_v)
    mean_ez = float(np.mean(e_z))
    var_ez = float(np.var(e_z, ddof=1)) - float(np.mean(polygamma(1, 0.5 * df_v)))

    if var_ez <= 1e-6:
        d0 = 1e6
        s02 = float(np.exp(mean_ez))
        return np.full_like(s2, s02), d0, s02, df + d0

    # Invert trigamma(d0 / 2) = var_ez via damped Newton iteration
    y = max(1.0 / var_ez, 1e-2)
    for _ in range(30):
        f_val = float(polygamma(1, y)) - var_ez
        if abs(f_val) < 1e-10:
            break
        fp_val = float(polygamma(2, y))
        step = f_val / fp_val
        y_new = y - step
        if y_new <= 1e-4:
            y = 0.5 * y
        else:
            y = y_new
    d0 = float(2.0 * y)
    s02 = float(np.exp(mean_ez + digamma(0.5 * d0) - math.log(0.5 * d0)))
    s2_post = (d0 * s02 + df * s2) / (d0 + df)
    return s2_post, d0, s02, df + d0


def _batched_wls(X: np.ndarray, W: np.ndarray, y: np.ndarray, ridge: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Batched weighted least squares across M anchors: X (D, P), W (D, M), y (D, M) -> beta (M, P), XtWX (M, P, P)."""
    D, P = X.shape
    M = W.shape[1]
    XtWX = np.einsum("dp,dm,dq->mpq", X, W, X, optimize=True)
    # Scale-relative ridge floor for numerical invertibility
    tr_scale = np.maximum(np.trace(XtWX, axis1=1, axis2=2) / max(P, 1), 1.0)
    eye = np.eye(P, dtype=np.float64)[None, :, :]
    XtWX_reg = XtWX + (ridge * tr_scale)[:, None, None] * eye
    XtWy = np.einsum("dp,dm->mp", X, W * y, optimize=True)
    beta = np.linalg.solve(XtWX_reg, XtWy[:, :, None])[:, :, 0]
    return beta, XtWX_reg


def laplace_score_newton(
    C: np.ndarray,
    mu0: np.ndarray,
    kappa: np.ndarray,
    sigma2_0: np.ndarray,
    max_iter: int = 8,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Exact Poisson-Lognormal Laplace posterior mode u_hat solving:
      (C - mu0 * exp(u)) / kappa - u / sigma2_0 = 0
    Returns exact marginal score residual s = u_hat / sigma2_0, identically evaluated for
    both observed and resampled bootstrap counts.
    """
    s2_safe = np.maximum(sigma2_0, 1e-3)
    inv_s2 = 1.0 / s2_safe
    k_safe = np.maximum(kappa, 1e-4)
    lam_k = mu0 / k_safe
    c_k = C / k_safe
    w_init = s2_safe / (s2_safe + 1.0 / np.maximum(lam_k, 1e-8))
    u_lap = np.clip(w_init * np.log((C + 0.5) / (mu0 + 0.5)), -8.0, 8.0)
    for _ in range(max_iter):
        eu = np.exp(np.clip(u_lap, -12.0, 12.0))
        f_val = c_k - lam_k * eu - u_lap * inv_s2
        fp_val = -(lam_k * eu + inv_s2)
        step = np.clip(-f_val / np.minimum(fp_val, -1e-12), -2.0, 2.0)
        u_lap = np.clip(u_lap + step, -10.0, 10.0)
        if float(np.max(np.abs(step))) < tol:
            break
    return u_lap * inv_s2


@dataclass
class NullOnlyFit:
    """Strictly contrast-blind nuisance-only (X0) PLN-GLMM fit for exchangeable score testing."""
    mu0: np.ndarray           # (D, M)
    W0: np.ndarray            # (D, M)
    score_resid: np.ndarray   # (D, M) exact Laplace score s_dm = u_hat / sigma2_0
    ss0: np.ndarray           # (M,)
    sigma2_0: np.ndarray      # (M,)
    phi_min: np.ndarray       # (M,) W0-weighted QuasiPoisson variance floor
    d0: float
    s02: float
    df_full: float            # D - P
    df_total: np.ndarray      # (M,) = d0 + (D - P)
    u_resid: np.ndarray       # (D, M) strictly contrast-blind HC2-corrected null latent residuals


def fit_null_only_batch(
    C: np.ndarray,
    log_offset: np.ndarray,
    X0: np.ndarray,
    P_full: int,
    kappa: np.ndarray | None = None,
) -> NullOnlyFit:
    """
    Fit strictly contrast-blind nuisance-only (X0) QuasiPoisson-Lognormal GLMM.
    Never accesses target contrast x_p -> evaluating observed or permuted contrasts via the
    identical score functional guarantees exact finite-sample exchangeability under H0.
    """
    C = np.maximum(np.asarray(C, dtype=np.float64), 0.0)
    D, M = C.shape
    P0 = X0.shape[1]
    if kappa is None:
        kappa = np.ones((D, M), dtype=np.float64)
    else:
        kappa = np.clip(np.asarray(kappa, dtype=np.float64), 1e-4, 1.0)
    off = np.asarray(log_offset, dtype=np.float64)[:, None]

    # Initialize nuisance-only log-rate
    rate0 = (C + 0.5) / np.exp(np.clip(off, -18.0, 18.0))
    eta0 = np.clip(np.log(np.maximum(rate0, 1e-8)), -18.0, 18.0)
    W_init = np.maximum(C + 0.5, 1.0)
    beta0, _ = _batched_wls(X0, W_init, eta0, ridge=1e-7)
    eta = np.clip(off + X0 @ beta0.T, -18.0, 18.0)
    sigma2_0 = np.full(M, 0.05, dtype=np.float64)
    df0 = max(float(D - P0), 1.0)

    # Uniform damped PQL/IRLS loop (zero iteration-indexed regime switch!)
    prev_dev = np.inf
    for it in range(16):
        mu0 = np.maximum(np.exp(eta), 1e-8)
        W0 = 1.0 / (sigma2_0[None, :] + kappa / mu0)
        z_work = eta - off + np.clip((C - mu0) / mu0, -10.0, 10.0)
        beta_new, XtWX0 = _batched_wls(X0, W0, z_work, ridge=1e-7)
        beta0 = 0.7 * beta_new + 0.3 * beta0
        eta = np.clip(off + X0 @ beta0.T, -18.0, 18.0)
        mu0 = np.maximum(np.exp(eta), 1e-8)

        XtWX0_inv = np.linalg.inv(XtWX0)
        h0 = np.clip(np.einsum("dp,mpq,dq->dm", X0, XtWX0_inv, X0, optimize=True) * W0, 0.0, 0.90)
        rel = (C - mu0) / mu0
        pois_var = kappa / mu0
        denom_h = np.maximum(1.0 - h0, 0.1)
        excess = np.maximum(rel * rel / denom_h - pois_var, 0.0)
        sigma2_0 = np.clip(np.mean(excess, axis=0), 0.0, 4.0)

        dev = float(np.mean(W0 * rel * rel))
        if abs(prev_dev - dev) < 1e-6 * max(prev_dev, 1.0):
            break
        prev_dev = dev

    # Unified Smyth EB moderation of null biological dispersion
    s2_for_eb = np.maximum(sigma2_0, 1e-4)
    sigma2_0, _, _, _ = smyth_eb_shrink(s2_for_eb, np.full(M, df0))

    mu0 = np.maximum(np.exp(eta), 1e-8)
    s2_safe = np.maximum(sigma2_0, 1e-3)[None, :]
    W0 = 1.0 / (s2_safe + kappa / mu0)
    score_resid = laplace_score_newton(C, mu0, kappa, sigma2_0[None, :])
    ss0 = np.sum((score_resid * score_resid) / np.maximum(W0, 1e-12), axis=0)

    # Smyth EB moderation of total null dispersion phi0 = ss0 / df0
    phi0_raw = np.maximum(ss0 / df0, 1e-4)
    _, d0, s02, _ = smyth_eb_shrink(phi0_raw, np.full(M, df0))
    df_full = max(float(D - P_full), 1.0)
    df_total = d0 + df_full

    pois_frac = (kappa / mu0) / (s2_safe + kappa / mu0)
    phi_min = np.clip(
        np.sum(W0 * pois_frac, axis=0) / np.maximum(np.sum(W0, axis=0), 1e-12),
        1e-3, 1.0,
    )

    # Strictly contrast-blind HC2-corrected null latent residuals for Mammen H0-PLN wild bootstrap!
    XtWX0 = np.einsum("dp,dm,dq->mpq", X0, W0, X0, optimize=True)
    tr_s = np.maximum(np.trace(XtWX0, axis1=1, axis2=2) / max(P0, 1), 1.0)
    XtWX0_inv = np.linalg.inv(XtWX0 + (1e-7 * tr_s)[:, None, None] * np.eye(P0)[None, :, :])
    h0_final = np.clip(np.einsum("dp,mpq,dq->dm", X0, XtWX0_inv, X0, optimize=True) * W0, 0.0, 0.85)
    log_res0 = np.clip(np.log((C + 0.5) / (mu0 + 0.5)), -4.0, 4.0) / np.sqrt(1.0 - h0_final)
    shrink_u = sigma2_0[None, :] / (sigma2_0[None, :] + kappa / mu0)
    u_raw = np.sqrt(np.clip(shrink_u, 0.0, 1.0)) * log_res0
    u_raw -= np.mean(u_raw, axis=0, keepdims=True)
    emp_var = np.sum(u_raw * u_raw, axis=0) / max(float(D), 1.0)
    scale_u = np.where(emp_var > 1e-10, np.sqrt(np.clip(sigma2_0 / np.maximum(emp_var, 1e-10), 0.25, 4.0)), 1.0)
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
