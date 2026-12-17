"""Closed-Form Spectral Heat-Trace Weights and Two-Stage Unconstrained Symmetric EB Compositional Gauge."""
from __future__ import annotations
import math
import numpy as np
from scipy.special import gammaln


def compute_heat_trace_weights(
    gram_leaves: np.ndarray,
    leaf_masses: np.ndarray,
    n_eff_donor: float,
    C_leaf: np.ndarray | None = None,
    donor_counts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Dimension-free, repartition-invariant, strictly label-blind Spectral Heat-Trace weights:
      v_tilde_m(tau_comp) propto (1 - exp(-N_eff * w_m)) * (D_eff(m) / D) * (exp(-tau_comp * L))_{mm},
    where tau_comp = (tr(L) / tr(L^2)) * log(M) is the closed-form spectral relaxation time
    of the symmetric bipartite leaf Laplacian L = I - S, and D_eff(m) / D = (sum_d p_dm)^2 / (D sum_d p_dm^2)
    is the strictly label-blind Kish effective fraction of supporting donors (downweighting
    donor-specific or condition-exclusive islands in the compositional gauge while preserving exact
    finite-sample exchangeability under H0).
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

    # Strictly label-blind Kish donor-replication fraction D_eff(m) / D in [1/D, 1]
    if C_leaf is not None and donor_counts is not None and C_leaf.shape[0] >= 2:
        D = float(C_leaf.shape[0])
        P_dm = np.maximum(C_leaf, 0.0) / np.maximum(donor_counts.astype(np.float64)[:, None], 1.0)
        s1 = np.sum(P_dm, axis=0)
        s2 = np.sum(P_dm * P_dm, axis=0)
        donor_rep_w = np.where(s2 > 1e-30, (s1 * s1) / (D * s2), 0.0)
    else:
        donor_rep_w = np.ones(M, dtype=np.float64)

    v_tilde = np.maximum(diag_ht * pois_w * donor_rep_w, 0.0)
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


def _nb2_deviance(c: np.ndarray, mu: np.ndarray, bio_cv2: float, phi_d: float) -> np.ndarray:
    """Scaled NB2 deviance (reduces smoothly to quasi-Poisson deviance as bio_cv2 -> 0; diverges at c=0, mu>>0)."""
    mu_s = np.maximum(mu, 1e-12)
    c_s = np.maximum(c, 0.0)
    term1 = np.where(c_s > 0.0, c_s * np.log(np.maximum(c_s, 1e-30) / mu_s), 0.0)
    if bio_cv2 <= 1e-8:
        dev = 2.0 * (term1 - (c_s - mu_s))
    else:
        k = 1.0 / bio_cv2
        dev = 2.0 * (term1 - (c_s + k) * np.log((c_s + k) / (mu_s + k)))
    return np.maximum(dev, 0.0) / max(phi_d, 1.0)


def stage1_cauchy_donor_offsets(
    C_leaf: np.ndarray,
    donor_counts: np.ndarray,
    leaf_masses: np.ndarray,
    v_tilde: np.ndarray,
    batch_strata: np.ndarray | None = None,
) -> np.ndarray:
    """
    Strictly label-blind, stratum-anchored Stage-1 v_tilde-weighted Cauchy donor offsets log(N_d^eff).
    When batch_strata is provided, each donor is anchored against its own nuisance-stratum donor-balanced
    leaf baseline restricted to stratum-active leaves, eliminating structural-zero inflation across tissues/species.
    """
    D, M = C_leaf.shape
    N_d = donor_counts.astype(np.float64)
    if M <= 1:
        return np.log(np.maximum(N_d, 1.0))

    w_base = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
    P_dm = np.maximum(C_leaf, 0.0) / np.maximum(N_d[:, None], 1.0)

    stratum_omega: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if batch_strata is not None:
        for s_val in np.unique(batch_strata):
            si = int(s_val)
            d_in = np.where(batch_strata == s_val)[0]
            if len(d_in) >= 2:
                om_s = np.mean(P_dm[d_in], axis=0)
                om_sum = float(np.sum(om_s))
                if om_sum > 1e-12:
                    om_s /= om_sum
                    act_s = (om_s > 1e-12) & (w_base > 0.0)
                    if np.any(act_s):
                        w_s = w_base[act_s]
                        w_s = w_s / max(float(np.sum(w_s)), 1e-12)
                        stratum_omega[si] = (act_s, om_s[act_s], w_s)

    act_glob = (leaf_masses > 1e-12) & (w_base > 0.0)
    w_glob = w_base[act_glob] / max(float(np.sum(w_base[act_glob])), 1e-12) if np.any(act_glob) else w_base
    om_glob = leaf_masses[act_glob] if np.any(act_glob) else leaf_masses

    s_hat = np.zeros(D, dtype=np.float64)
    for d in range(D):
        if batch_strata is not None and int(batch_strata[d]) in stratum_omega:
            act_d, om_d, w_d = stratum_omega[int(batch_strata[d])]
            c_d = C_leaf[d, act_d]
        elif np.any(act_glob):
            om_d, w_d = om_glob, w_glob
            c_d = C_leaf[d, act_glob]
        else:
            om_d, w_d = leaf_masses, w_base
            c_d = C_leaf[d]

        pos = (c_d > 0.5) & (om_d > 1e-12) & (w_d > 0.0)
        if np.any(pos):
            lr_init = np.log(c_d[pos] / (N_d[d] * om_d[pos]))
            s = _weighted_median(lr_init, w_d[pos])
        else:
            s = 0.0
        for _ in range(30):
            mu = np.maximum(N_d[d] * om_d * np.exp(np.clip(s, -6.0, 6.0)), 1e-8)
            r = c_d - mu
            r2_std = (r * r) / mu
            phi_d = max(_weighted_median(r2_std, w_d) / 0.4549364, 1.0)
            log_ratio_d = np.log((c_d + 0.5) / (mu + 0.5))
            mad_d = _weighted_median(np.abs(log_ratio_d), w_d) * 1.4826
            bio_cv2 = mad_d * mad_d
            var_d = phi_d * mu + bio_cv2 * (mu * mu)
            z2 = _nb2_deviance(c_d, mu, bio_cv2, phi_d)
            wt = w_d / (1.0 + z2)
            grad = float(np.sum(wt * (r * mu / np.maximum(var_d, 1e-8))))
            hess = float(np.sum(wt * (mu * mu / np.maximum(var_d, 1e-8))))
            step = float(np.clip(grad / max(hess, 1e-12), -1.0, 1.0))
            s = float(np.clip(s + step, -6.0, 6.0))
            if abs(step) < 1e-7:
                break
        s_hat[d] = s

    if batch_strata is not None and len(stratum_omega) > 0:
        for s_val in np.unique(batch_strata):
            d_in = np.where(batch_strata == s_val)[0]
            if len(d_in) >= 2:
                s_hat[d_in] -= float(np.median(s_hat[d_in]))
    else:
        s_hat -= float(np.median(s_hat))
    return np.log(np.maximum(N_d, 1.0)) + s_hat


def _cauchy_mode_batch(beta: np.ndarray, se: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorized v_tilde-weighted Cauchy MLE for Stage-2 compositional shift across (B, M) with weighted-median init."""
    B, M = beta.shape
    se2 = se * se
    se_med = np.median(se, axis=1, keepdims=True)
    scale2 = np.maximum(se2, 0.25 * se_med * se_med)

    # Vectorized weighted median initialization per row (immune to non-convex mean-init local minima!)
    order = np.argsort(beta, axis=1)
    b_s = np.take_along_axis(beta, order, axis=1)
    w_s = w[order]
    cw = np.cumsum(w_s, axis=1)
    half = 0.5 * cw[:, -1:]
    med_idx = np.clip(np.sum(cw < half, axis=1), 0, M - 1)
    c = -b_s[np.arange(B), med_idx]  # (B,)

    for _ in range(25):
        x = beta + c[:, None]
        wt = w[None, :] / (scale2 + x * x)
        c_new = -np.sum(wt * beta, axis=1) / np.maximum(np.sum(wt, axis=1), 1e-30)
        if float(np.max(np.abs(c_new - c))) < 1e-7:
            c = c_new
            break
        c = c_new
    return c


def _multivariate_cauchy_mode_batch(
    beta_vec: np.ndarray,   # (B, M, q)
    Info_mat: np.ndarray,   # (B, M, q, q)
    phi_post: np.ndarray,   # (B, M)
    w: np.ndarray,          # (M,)
) -> np.ndarray:
    """Vectorized q-dimensional multivariate Cauchy MLE for omnibus Stage-2 compositional gauge (B, q)."""
    B, M, q = beta_vec.shape
    if M <= 1:
        return np.zeros((B, q), dtype=np.float64)
    w_n = w / max(float(np.sum(w)), 1e-12)
    Sigma_inv = Info_mat / np.maximum(phi_post, 1e-8)[:, :, None, None]  # (B, M, q, q)

    # Coordinatewise weighted median initialization
    c = np.empty((B, q), dtype=np.float64)
    for j in range(q):
        bj = beta_vec[:, :, j]
        order = np.argsort(bj, axis=1)
        b_s = np.take_along_axis(bj, order, axis=1)
        cw = np.cumsum(w_n[order], axis=1)
        med_idx = np.clip(np.sum(cw < 0.5 * cw[:, -1:], axis=1), 0, M - 1)
        c[:, j] = -b_s[np.arange(B), med_idx]

    eye_q = np.eye(q, dtype=np.float64)[None, :, :]
    for _ in range(20):
        x = beta_vec + c[:, None, :]
        d2 = np.maximum(np.einsum("bmj,bmjk,bmk->bm", x, Sigma_inv, x, optimize=True), 0.0)
        eta = (float(q) + 1.0) / (1.0 + d2)
        wt = w_n[None, :] * eta
        H = np.einsum("bm,bmjk->bjk", wt, Sigma_inv, optimize=True)
        tr_h = np.maximum(np.trace(H, axis1=1, axis2=2) / float(q), 1e-12)
        rhs = -np.einsum("bm,bmjk,bmk->bj", wt, Sigma_inv, beta_vec, optimize=True)
        c_new = np.linalg.solve(H + (1e-8 * tr_h)[:, None, None] * eye_q, rhs[:, :, None])[:, :, 0]
        if float(np.max(np.abs(c_new - c))) < 1e-6:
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
    Row-independent Stage-2 Compositional Gauge & Sign-Preserving Symmetric EB Posterior Mean:
      1. Exact v_tilde-weighted Cauchy/Lorentzian mode MLE c_hat (strictly identifiable without any
         hard pi_0 >= 0.5 majority clamp, and immune to slab-absorption location drift).
      2. Unconstrained convex Empirical Bayes symmetric normal scale-mixture EM (Stephens 2017 ash,
         1 point mass + 10 zero-centered normal slabs) at x = beta + c_hat:
         guarantees exact sign preservation (sign(EB) == sign(x) for every leaf) and exact
         expansion-vs-depletion shrinkage symmetry.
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
    n_comp = 1 + n_grid

    f0 = np.exp(t_log_const[None, :] - log_se + t_exp[None, :] * np.log1p((x * x) * inv_df_se2))
    z2_g = (x[:, :, None] ** 2) / tot_var_g
    fk = np.exp(-0.5 * np.minimum(z2_g, 700.0)) / np.sqrt(2.0 * math.pi * tot_var_g)

    F = np.empty((B, M, n_comp), dtype=np.float64)
    F[:, :, 0] = np.maximum(f0, 1e-300)
    F[:, :, 1:] = np.maximum(fk, 1e-300)

    pi = np.full((B, n_comp), 0.5 / n_grid, dtype=np.float64)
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
    eb_post = x * np.sum(resp[:, :, 1:] * shrink_g, axis=2)
    pi0_opt = pi[:, 0]
    if squeeze:
        return float(c_opt[0]), float(pi0_opt[0]), eb_post[0]
    return c_opt, pi0_opt, eb_post
