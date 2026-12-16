"""Closed-Form Spectral Heat-Trace Weights and Two-Stage Unconstrained Asymmetric EB Compositional Gauge."""
from __future__ import annotations
import math
import numpy as np
from scipy.special import ndtr, gammaln


def compute_heat_trace_weights(
    gram_leaves: np.ndarray,
    leaf_masses: np.ndarray,
    n_eff_donor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Dimension-free, repartition-invariant Spectral Heat-Trace weights:
      v_tilde_m(tau_comp) propto (1 - exp(-N_eff * w_m)) * (exp(-tau_comp * L))_{mm},
    where tau_comp = (tr(L) / tr(L^2)) * log(M) is the closed-form spectral relaxation time
    of the symmetric bipartite leaf Laplacian L = I - S (zero grid search or peak-picking cascade).
    """
    M = len(leaf_masses)
    if M <= 1:
        return np.ones(M, dtype=np.float64), np.zeros(M, dtype=np.float64), np.ones((M, M), dtype=np.float64), 1.0

    dm = np.maximum(np.sum(gram_leaves, axis=1), 1e-30)
    inv_sqrt = 1.0 / np.sqrt(dm)
    S = (inv_sqrt[:, None] * gram_leaves) * inv_sqrt[None, :]
    S = 0.5 * (S + S.T)
    eigvals_S, eigvecs = np.linalg.eigh(S)
    eigvals_L = np.clip(1.0 - eigvals_S, 0.0, 2.0)

    tr_L = float(np.sum(eigvals_L))
    tr_L2 = float(np.sum(eigvals_L * eigvals_L))
    tau_comp = (tr_L / tr_L2) * math.log(float(M)) if tr_L2 > 1e-12 else 1.0

    exp_ev = np.exp(-tau_comp * eigvals_L)
    diag_ht = (eigvecs * eigvecs) @ exp_ev
    # Smooth continuous Poisson support weight (1 - exp(-N_eff * w_m)): smoothly vanishes for dust leaves
    pois_w = 1.0 - np.exp(-np.maximum(n_eff_donor * leaf_masses, 0.0))
    v_tilde = np.maximum(diag_ht * pois_w, 0.0)
    s_v = float(np.sum(v_tilde))
    if s_v > 0.0:
        v_tilde /= s_v
    else:
        v_tilde = np.full(M, 1.0 / M, dtype=np.float64)
    return v_tilde, eigvals_L, eigvecs, float(tau_comp)


def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cw = np.cumsum(w_s)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])


def stage1_cauchy_donor_offsets(
    C_leaf: np.ndarray,
    donor_counts: np.ndarray,
    leaf_masses: np.ndarray,
    v_tilde: np.ndarray,
) -> np.ndarray:
    """Strictly label-blind Stage-1 v_tilde-weighted Poisson-Cauchy donor offsets log(N_d^eff)."""
    D, M = C_leaf.shape
    N_d = donor_counts.astype(np.float64)
    if M <= 1:
        return np.log(np.maximum(N_d, 1.0))

    w = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
    s_hat = np.zeros(D, dtype=np.float64)
    for d in range(D):
        c_d = C_leaf[d]
        pos = (c_d > 0.5) & (leaf_masses > 1e-12) & (w > 0)
        if np.any(pos):
            lr_init = np.log(c_d[pos] / (N_d[d] * leaf_masses[pos]))
            s = _weighted_median(lr_init, w[pos])
        else:
            s = 0.0
        for _ in range(30):
            mu = np.maximum(N_d[d] * leaf_masses * np.exp(np.clip(s, -6.0, 6.0)), 1e-8)
            r = c_d - mu
            r2_std = (r * r) / mu
            phi_d = max(_weighted_median(r2_std, w) / 0.4549364, 1.0)
            log_ratio_d = np.log((c_d + 0.5) / (mu + 0.5))
            mad_d = _weighted_median(np.abs(log_ratio_d), w) * 1.4826
            bio_cv2 = mad_d * mad_d
            var_d = phi_d * mu + bio_cv2 * (mu * mu)
            z2 = (r * r) / np.maximum(var_d, 1e-8)
            wt = w / (1.0 + z2)
            grad = float(np.sum(wt * (r * mu / np.maximum(var_d, 1e-8))))
            hess = float(np.sum(wt * (mu * mu / np.maximum(var_d, 1e-8))))
            step = float(np.clip(grad / max(hess, 1e-12), -1.0, 1.0))
            s = float(np.clip(s + step, -6.0, 6.0))
            if abs(step) < 1e-7:
                break
        s_hat[d] = s
    s_hat -= float(np.median(s_hat))
    return np.log(np.maximum(N_d, 1.0)) + s_hat


def _cauchy_mode_batch(beta: np.ndarray, se: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorized v_tilde-weighted Cauchy MLE for initial Stage-2 shift across (B, M)."""
    se2 = se * se
    se_med = np.median(se, axis=1, keepdims=True)
    scale2 = np.maximum(se2, 0.25 * se_med * se_med)
    c = -np.sum(beta * w[None, :], axis=1)
    for _ in range(25):
        x = beta + c[:, None]
        wt = w[None, :] / (scale2 + x * x)
        c_new = -np.sum(wt * beta, axis=1) / np.maximum(np.sum(wt, axis=1), 1e-30)
        if float(np.max(np.abs(c_new - c))) < 1e-7:
            c = c_new
            break
        c = c_new
    return c


def stage2_asymmetric_eb_gauge_batch(
    beta: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    v_tilde: np.ndarray,
    n_em: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Row-independent Stage-2 Compositional Gauge & Empirical Bayes Posterior Mean:
      1. Exact v_tilde-weighted Cauchy/Lorentzian mode MLE c_hat (strictly identifiable without any
         hard pi_0 >= 0.5 majority clamp, and immune to slab-absorption location drift).
      2. Single unconstrained convex Empirical Bayes spike-and-slab EM at beta + c_hat over a
         per-row canonical scale grid -> returns exact posterior mean E[theta | beta + c_hat, se].
    """
    beta = np.asarray(beta, dtype=np.float64)
    se = np.maximum(np.asarray(se, dtype=np.float64), 1e-8)
    squeeze = beta.ndim == 1
    if squeeze:
        beta = beta[None, :]
        se = se[None, :]
    B, M = beta.shape
    df = np.broadcast_to(np.maximum(np.asarray(df, dtype=np.float64), 2.0), (M,))
    if M <= 1:
        z = np.zeros(B, dtype=np.float64)
        o = np.ones(B, dtype=np.float64)
        pm = beta.copy()
        return (float(z[0]), float(o[0]), pm[0]) if squeeze else (z, o, pm)

    w = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
    c_opt = _cauchy_mode_batch(beta, se, w)  # (B,)

    # Strictly per-row canonical scale grid (zero cross-row coupling!)
    x = beta + c_opt[:, None]  # (B, M)
    se_med = np.maximum(np.median(se, axis=1), 1e-4)
    max_abs = np.max(np.abs(x), axis=1)
    n_grid = 10
    exps = np.arange(n_grid, dtype=np.float64)
    s_lo = 2.0 * se_med
    s_hi = np.maximum(4.0 * se_med, max_abs)
    sigmas = s_lo[:, None] * ((s_hi / s_lo)[:, None] ** (exps[None, :] / max(n_grid - 1, 1)))

    t_log_const = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi)
    t_exp = -0.5 * (df + 1.0)
    inv_se2 = 1.0 / (se * se)
    inv_df_se2 = inv_se2 / df[None, :]
    log_se = np.log(se)

    se2_3 = (se * se)[:, :, None]
    sig2_3 = (sigmas * sigmas)[:, None, :]
    tot_var_g = se2_3 + sig2_3
    tot_sd_g = np.sqrt(tot_var_g)
    inv_tot_sd_g = 1.0 / tot_sd_g
    norm_c_g = 2.0 / (math.sqrt(2.0 * math.pi) * tot_sd_g)
    skew_fac_g = sigmas[:, None, :] / (se[:, :, None] * tot_sd_g)
    n_comp = 1 + 2 * n_grid

    f0 = np.exp(t_log_const[None, :] - log_se + t_exp[None, :] * np.log1p((x * x) * inv_df_se2))
    x3 = x[:, :, None]
    z_g = x3 * inv_tot_sd_g
    base_g = norm_c_g * np.exp(-0.5 * np.minimum(z_g * z_g, 700.0))
    arg_g = x3 * skew_fac_g
    fp = base_g * ndtr(arg_g)
    fm = base_g * ndtr(-arg_g)

    F = np.empty((B, M, n_comp), dtype=np.float64)
    F[:, :, 0] = np.maximum(f0, 1e-300)
    F[:, :, 1 : 1 + n_grid] = np.maximum(fp, 1e-300)
    F[:, :, 1 + n_grid :] = np.maximum(fm, 1e-300)

    pi = np.full((B, n_comp), 0.5 / (2 * n_grid), dtype=np.float64)
    pi[:, 0] = 0.5
    for _ in range(n_em):
        mix = np.einsum("bmk,bk->bm", F, pi)
        inv_mix = 1.0 / np.maximum(mix, 1e-300)
        resp_w = (F * pi[:, None, :]) * (inv_mix * w[None, :])[:, :, None]
        pi = np.maximum(np.sum(resp_w, axis=1), 1e-12)
        pi /= np.sum(pi, axis=1, keepdims=True)

    mix = np.einsum("bmk,bk->bm", F, pi)
    resp = (F * pi[:, None, :]) / np.maximum(mix[:, :, None], 1e-300)
    shrink_g = sig2_3 / tot_var_g
    mu_p = x3 * shrink_g
    sd_p = (se[:, :, None] * sigmas[:, None, :]) * inv_tot_sd_g
    phi_a = np.exp(-0.5 * np.minimum(arg_g * arg_g, 700.0)) / math.sqrt(2.0 * math.pi)
    mills_pos = np.where(arg_g > -8.0, phi_a / np.maximum(ndtr(arg_g), 1e-300), -arg_g)
    mills_neg = np.where(-arg_g > -8.0, phi_a / np.maximum(ndtr(-arg_g), 1e-300), arg_g)
    post_p = mu_p + sd_p * mills_pos
    post_m = mu_p - sd_p * mills_neg
    eb_post = (
        np.sum(resp[:, :, 1 : 1 + n_grid] * post_p, axis=2)
        + np.sum(resp[:, :, 1 + n_grid :] * post_m, axis=2)
    )
    pi0_opt = pi[:, 0]
    if squeeze:
        return float(c_opt[0]), float(pi0_opt[0]), eb_post[0]
    return c_opt, pi0_opt, eb_post
