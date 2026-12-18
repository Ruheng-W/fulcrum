"""Donor-Level Multi-Covariate QuasiPoisson-Lognormal Laplace GLMM & Smyth EB Dispersion."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import patsy
from scipy.special import digamma, polygamma


def _parse_linear_contrast_expr(expr: str, col_names: list[str]) -> np.ndarray | None:
    """Parse simple linear contrast expressions like 'group[T.C] - group[T.B]' or '0.5*a + 0.5*b - c'."""
    s = expr.strip()
    if not any(op in s for op in (" - ", " + ", "*")):
        return None
    terms: list[tuple[float, str]] = []
    buf = []
    sign = 1.0
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(depth - 1, 0)
            buf.append(ch)
        elif depth == 0 and ch in "+-" and len("".join(buf).strip()) > 0:
            terms.append((sign, "".join(buf).strip()))
            buf = []
            sign = 1.0 if ch == "+" else -1.0
        elif depth == 0 and ch in "+-" and len("".join(buf).strip()) == 0:
            sign = 1.0 if ch == "+" else -1.0
        else:
            buf.append(ch)
    if "".join(buf).strip():
        terms.append((sign, "".join(buf).strip()))
    if len(terms) < 2:
        return None
    vec = np.zeros(len(col_names), dtype=np.float64)
    for sgn, tok in terms:
        coef = sgn
        name = tok
        if "*" in tok:
            parts = tok.split("*", 1)
            try:
                coef *= float(parts[0].strip())
                name = parts[1].strip()
            except ValueError:
                return None
        if name not in col_names:
            return None
        vec[col_names.index(name)] += coef
    if float(np.linalg.norm(vec)) <= 1e-12:
        return None
    return vec


def build_design_matrix(
    sample_meta: pd.DataFrame,
    design: str,
    contrast: str | np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, list[str], list[int], np.ndarray | None, bool, str]:
    """
    Parse Patsy formula into full-rank numeric design matrix X (D, P) and target contrast column(s).

    Supports:
      - 1-DoF scalar contrasts (single column name or binary factor term),
      - Multi-DoF omnibus tests (3+ level factor term like 'severity' or spline 'bs(age, df=3)'),
      - Arbitrary linear contrast vectors (numeric array of length P or expression like 'group[T.C] - group[T.B]').

    Validates finite values, full column rank, and intercept presence (unless a zero-sum contrast is given).
    """
    meta = sample_meta.copy()
    dm = patsy.dmatrix(design, data=meta, return_type="dataframe")
    if len(dm) != len(meta):
        n_dropped = len(meta) - len(dm)
        raise ValueError(
            f"Design formula {design!r} dropped {n_dropped} sample(s) due to missing/NaN values in sample metadata. "
            f"Impute or filter missing covariates before calling fulcrum.fit()."
        )
    X = dm.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Design matrix for {design!r} contains non-finite (NaN or infinite) values.")
    col_names = list(dm.columns)
    dinfo = dm.design_info
    D, P = X.shape



    term_is_cat: dict[str, bool] = {}
    col_is_cat: list[bool] = [False] * P
    for term_name, sl in dinfo.term_name_slices.items():
        term_obj = next((t for t in dinfo.terms if t.name() == term_name), None)
        if term_obj is None or len(term_obj.factors) == 0:
            is_cat = True
        else:
            is_cat = all(
                dinfo.factor_infos[f].type == "categorical"
                for f in term_obj.factors
                if f in dinfo.factor_infos
            )
        term_is_cat[term_name] = is_cat
        for idx in range(sl.start, sl.stop):
            col_is_cat[idx] = is_cat

    has_intercept = "Intercept" in col_names

    c_vec: np.ndarray | None = None
    contrast_label: str = ""
    if isinstance(contrast, (np.ndarray, list, tuple)):
        c_arr = np.asarray(contrast, dtype=np.float64).ravel()
        if c_arr.shape != (P,) or not np.all(np.isfinite(c_arr)) or float(np.linalg.norm(c_arr)) <= 1e-12:
            raise ValueError(f"Numeric contrast vector must be finite, non-zero, and have length {P}, got shape {c_arr.shape}.")
        c_vec = c_arr
        contrast_label = "linear_contrast"
    elif isinstance(contrast, str):
        c_parsed = _parse_linear_contrast_expr(contrast, col_names)
        if c_parsed is not None:
            c_vec = c_parsed
            contrast_label = contrast.strip()

    if c_vec is not None:
        if not has_intercept and abs(float(np.sum(c_vec))) > 1e-6:
            raise ValueError(
                f"No-intercept design {design!r} with non-zero-sum contrast {contrast!r} tests a group mean against zero. "
                f"Include an intercept (e.g. '~ group') or supply a difference contrast (e.g. 'group[B] - group[A]')."
            )
        # Check full rank before linear-contrast reparameterization
        s_v = np.linalg.svd(X, compute_uv=False)
        tol_r = max(D, P) * np.finfo(np.float64).eps * (float(s_v[0]) if len(s_v) > 0 else 1.0)
        if int(np.sum(s_v > tol_r)) < P:
            raise ValueError(f"Design matrix for {design!r} is rank-deficient; cannot evaluate linear contrast {contrast!r}.")
        _, _, Vt = np.linalg.svd(c_vec[None, :], full_matrices=True)
        N_c = Vt[1:, :]
        A = np.vstack([c_vec[None, :], N_c])
        X = X @ np.linalg.inv(A)
        col_names = [contrast_label] + [f"_nuis_{k}" for k in range(P - 1)]
        target_cols = [0]
        nz_c = np.where(np.abs(c_vec) > 1e-12)[0]
        target_is_cat = all(col_is_cat[j] for j in nz_c)
        # Keep nuisance-row strata iff every stratum either carries zero residual contrast weight
        # or contains at least two distinct target values (guarantees no target level is ever isolated
        # into its own stratum in WFR pullback or Stage-1 offsets, across 3+-level, cross-term, and
        # interaction-term contrasts alike).
        batch_strata = None
        if all(col_is_cat) and P >= 2:
            keys = [tuple(np.round(X[d, 1:], 6)) for d in range(D)]
            keys_arr = np.empty(len(keys), dtype=object)
            keys_arr[:] = keys
            _, cand_strata = np.unique(keys_arr, return_inverse=True)
            cand_strata = cand_strata.astype(np.int32)
            x_t = X[:, 0]
            Q0, _, _ = np.linalg.svd(X[:, 1:], full_matrices=False)
            x_res = x_t - Q0 @ (Q0.T @ x_t)
            safe_strata = True
            for s_val in np.unique(cand_strata):
                grp = np.where(cand_strata == s_val)[0]
                if float(np.max(np.abs(x_res[grp]))) > 1e-9 and len(np.unique(np.round(x_t[grp], 6))) < 2:
                    safe_strata = False
                    break
            if safe_strata:
                batch_strata = cand_strata
        return X, col_names, target_cols, batch_strata, target_is_cat, contrast_label

    if not has_intercept:
        raise ValueError(
            f"Design formula {design!r} has no intercept; testing a single column without an intercept tests a group mean "
            f"against zero. Include an intercept (e.g. '~ group') or pass an explicit difference contrast (e.g. 'group[B] - group[A]')."
        )

    if contrast is None:
        non_int = [(name, sl) for name, sl in dinfo.term_name_slices.items() if name != "Intercept"]
        if len(non_int) == 0:
            raise ValueError(f"Design formula {design!r} contains only an intercept and no non-intercept predictors.")
        first_term, first_sl = non_int[0]
        first_cols = list(range(first_sl.start, first_sl.stop))
        if len(first_cols) > 1:
            raise ValueError(
                f"Default contrast term {first_term!r} is a multi-level factor with {len(first_cols)} design columns "
                f"({[col_names[i] for i in first_cols]}). Specify contrast={first_term!r} for a multi-DoF omnibus test "
                f"or an explicit column name (e.g. {col_names[first_cols[0]]!r})."
            )
        target_cols = first_cols
        contrast_label = col_names[target_cols[0]]
    else:
        assert isinstance(contrast, str)
        if contrast in col_names:
            target_cols = [col_names.index(contrast)]
            contrast_label = contrast
        elif contrast in dinfo.term_name_slices:
            sl = dinfo.term_name_slices[contrast]
            target_cols = list(range(sl.start, sl.stop))
            contrast_label = contrast if len(target_cols) > 1 else col_names[target_cols[0]]
        else:
            matches = []
            for term in dinfo.terms:
                if len(term.factors) != 1:
                    continue
                tname = term.name()
                if tname == f"C({contrast})" or tname.startswith(f"C({contrast},"):
                    sl = dinfo.term_name_slices[tname]
                    matches.extend(range(sl.start, sl.stop))
            if len(matches) == 0:
                raise ValueError(f"Contrast {contrast!r} not found in design columns {col_names}.")
            target_cols = matches
            contrast_label = contrast if len(target_cols) > 1 else col_names[target_cols[0]]

    target_set = set(target_cols)
    target_is_cat = all(col_is_cat[j] for j in target_cols)

    nuis_terms = [
        name for name, sl in dinfo.term_name_slices.items()
        if name != "Intercept" and not any(j in target_set for j in range(sl.start, sl.stop))
    ]
    same_term_other_cols = [
        j for name, sl in dinfo.term_name_slices.items()
        if any(k in target_set for k in range(sl.start, sl.stop))
        for j in range(sl.start, sl.stop)
        if j not in target_set
    ]
    all_nuis_cat = all(term_is_cat.get(t, False) for t in nuis_terms) and (len(same_term_other_cols) == 0)
    if all_nuis_cat:
        nuis_cols = [
            j for j in range(P)
            if (j not in target_set) and (col_names[j] != "Intercept")
        ]
        if len(nuis_cols) == 0:
            batch_strata = np.zeros(D, dtype=np.int32)
        else:
            keys = [tuple(np.round(X[d, nuis_cols], 6)) for d in range(D)]
            keys_arr = np.empty(len(keys), dtype=object); keys_arr[:] = keys
            _, batch_strata = np.unique(keys_arr, return_inverse=True)
            batch_strata = batch_strata.astype(np.int32)
    else:
        batch_strata = None

    # Exact target-identifiability rank check (catches nested collinear designs like ~ condition + patient)
    # while cleanly pruning redundant nuisance-only columns (e.g. collinear batch/species indicators) via pivoted QR!
    nuis_all = [j for j in range(P) if j not in target_set]
    X0_raw = X[:, nuis_all]
    Xp_raw = X[:, target_cols]
    s_x0 = np.linalg.svd(X0_raw, compute_uv=False) if X0_raw.shape[1] > 0 else np.array([])
    tol_x0 = max(D, P) * np.finfo(np.float64).eps * (float(s_x0[0]) if len(s_x0) > 0 else 1.0)
    r_x0 = int(np.sum(s_x0 > tol_x0))
    s_full = np.linalg.svd(np.hstack([X0_raw, Xp_raw]), compute_uv=False)
    tol_full = max(D, P) * np.finfo(np.float64).eps * (float(s_full[0]) if len(s_full) > 0 else 1.0)
    r_full = int(np.sum(s_full > tol_full))
    if r_full < r_x0 + len(target_cols):
        raise ValueError(
            f"Design matrix for {design!r} is rank-deficient: target contrast {contrast_label!r} is collinear with nuisance covariates "
            f"(rank {r_full} < {r_x0 + len(target_cols)}). Remove collinear covariates or pass block_key=... for nested factors."
        )
    if r_x0 < X0_raw.shape[1]:
        # Reduce collinear nuisance columns cleanly via QR with column pivoting
        from scipy.linalg import qr as scipy_qr
        _, _, piv = scipy_qr(X0_raw, pivoting=True)
        keep_nuis = sorted(nuis_all[int(k)] for k in piv[:r_x0])
        keep_all = sorted(keep_nuis + list(target_cols))
        X = X[:, keep_all]
        col_names = [col_names[j] for j in keep_all]
        target_cols = [keep_all.index(j) for j in target_cols]

    return X, col_names, target_cols, batch_strata, target_is_cat, contrast_label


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
        # Exact Fisher-scoring inverse-variance weight W0^2 (prevents structural-zero mu0<<1 donors from crushing sigma2_0)
        excess = rel * rel / denom_h - pois_var
        w_mom = W0 * W0
        sigma2_0 = np.clip(np.sum(w_mom * excess, axis=0) / np.maximum(np.sum(w_mom, axis=0), 1e-30), 0.0, 4.0)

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
    h0_final = np.clip(np.einsum("dp,mpq,dq->dm", X0, XtWX0_inv, X0, optimize=True) * W0, 0.0, 0.90)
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
