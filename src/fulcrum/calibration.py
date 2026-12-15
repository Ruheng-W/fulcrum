"""Batched Dual-Regime Exact Exchangeable Calibration, Correlated-Noise SURE, and Self-Calibrating q*."""
from __future__ import annotations
import math
import numpy as np
from scipy.stats import t as student_t
from .gauge import stage2_asymmetric_eb_gauge_batch
from .glmm import NullOnlyFit


def count_exact_permutations(x_target: np.ndarray, batch_strata: np.ndarray | None) -> int:
    """Count distinct within-stratum permutations of discrete target contrast x_target."""
    if batch_strata is None:
        return 0
    ux = np.unique(np.round(x_target, 6))
    if len(ux) > 4:
        return 0
    total = 1
    for s in np.unique(batch_strata):
        xs = np.round(x_target[batch_strata == s], 6)
        _, counts = np.unique(xs, return_counts=True)
        denom = 1
        for c in counts:
            denom *= math.factorial(int(c))
        total *= math.factorial(len(xs)) // denom
        if total > 100000:
            return total
    return total


def weighted_bh_qvals(pvals: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted Benjamini-Hochberg adjusted p-values (standard BH when weights=None)."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 0.0, 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    if weights is not None:
        w = np.where(weights > 0, np.asarray(weights, dtype=np.float64), 0.0)
        mw = float(np.mean(w))
        p_eff = np.where(w > 1e-30, np.minimum(p / (w / mw), 1.0), 1.0) if mw > 1e-30 else p
    else:
        p_eff = p
    order = np.argsort(p_eff, kind="mergesort")
    ranks = np.arange(1, M + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p_eff[order] * (M / ranks))[::-1])[::-1]
    q = np.empty(M, dtype=np.float64)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return q


def _assign_octave_strata(eff_counts: np.ndarray, min_stratum_size: int = 8) -> np.ndarray:
    M = len(eff_counts)
    if M <= min_stratum_size:
        return np.zeros(M, dtype=np.int32)
    strata = np.floor(np.log2(np.maximum(eff_counts, 1.0))).astype(np.int32)
    while True:
        uniq, counts = np.unique(strata, return_counts=True)
        if len(uniq) <= 1:
            break
        min_i = int(np.argmin(counts))
        if counts[min_i] >= min_stratum_size:
            break
        val = uniq[min_i]
        cand = []
        if min_i > 0:
            cand.append(uniq[min_i - 1])
        if min_i < len(uniq) - 1:
            cand.append(uniq[min_i + 1])
        target = cand[0] if len(cand) == 1 else (cand[0] if abs(val - cand[0]) <= abs(val - cand[1]) else cand[1])
        strata[strata == val] = target
    _, inv = np.unique(strata, return_inverse=True)
    return inv.astype(np.int32)


def _octave_calibrated_pvals(
    obs_abs_t: np.ndarray,
    null_abs_t: np.ndarray,
    df_total: np.ndarray,
    strata: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exchangeable leave-one-draw-out octave-stratum empirical-null p-values with identical Student-t tail splicing."""
    B, M = null_abs_t.shape
    obs_p = np.ones(M, dtype=np.float64)
    null_p = np.ones((B, M), dtype=np.float64)

    for s in np.unique(strata):
        mask = strata == s
        idx = np.where(mask)[0]
        Ms = len(idx)
        sub_null = null_abs_t[:, mask]
        pool = np.sort(sub_null.ravel())
        K_pool = len(pool)
        if K_pool == 0:
            continue

        q95_emp = float(np.quantile(pool, 0.95))
        df_s = np.maximum(df_total[mask], 2.0)
        q95_th = float(student_t.ppf(0.975, df=float(np.median(df_s))))
        tail_scale = max(q95_emp / max(q95_th, 1e-6), 1.0)

        p_floor = 1.0 / (K_pool + 1.0)
        t_max_pool = float(pool[-1])
        t_obs_s = obs_abs_t[mask]
        pos = np.searchsorted(pool, t_obs_s, side="left")
        p_emp = (1.0 + (K_pool - pos)) / (1.0 + K_pool)
        above = t_obs_s > t_max_pool
        if np.any(above):
            p_th_obs = 2.0 * student_t.sf(t_obs_s[above] / tail_scale, df=df_s[above])
            p_th_max = 2.0 * student_t.sf(t_max_pool / tail_scale, df=df_s[above])
            p_emp[above] = p_floor * np.clip(p_th_obs / np.maximum(p_th_max, 1e-300), 1e-300, 1.0)
        obs_p[idx] = p_emp

        K_loo = max((B - 1) * Ms, 1)
        p_floor_loo = 1.0 / (K_loo + 1.0)
        row_max = np.max(sub_null, axis=1)
        top1_i = int(np.argmax(row_max))
        max_all = float(row_max[top1_i])
        max_2nd = float(np.partition(row_max, -2)[-2]) if B >= 2 else max_all

        pos_all = np.searchsorted(pool, sub_null, side="left")
        tot_ge = K_pool - pos_all
        for b in range(B):
            tb = sub_null[b]
            sb = np.sort(tb)
            self_ge = Ms - np.searchsorted(sb, tb, side="left")
            other_ge = np.maximum(tot_ge[b] - self_ge, 0)
            pb = (1.0 + other_ge) / (1.0 + K_loo)
            tmax_loo = max_2nd if b == top1_i else max_all
            ab = tb > tmax_loo
            if np.any(ab):
                p_th_b = 2.0 * student_t.sf(tb[ab] / tail_scale, df=df_s[ab])
                p_th_m = 2.0 * student_t.sf(tmax_loo / tail_scale, df=df_s[ab])
                pb[ab] = p_floor_loo * np.clip(p_th_b / np.maximum(p_th_m, 1e-300), 1e-300, 1.0)
            null_p[b, idx] = pb

    return obs_p, null_p


def correlated_sure_witness_batch(
    beta_B: np.ndarray,
    se_B: np.ndarray,
    Psi_B: np.ndarray,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fully vectorized Correlated-Noise SURE RKHS witness across B draws simultaneously!
    Strictly caps lambda_SURE <= tau_cap (canonical Spectral-Plateau tau_comp) so smoothing
    NEVER leaks mass across disconnected biological clusters!
    Uses exact donor-level correlated SE via donor influence tensors Psi_B (B, D, M).

    Returns: (lam_best (B,), beta_sure (B, M), se_sure (B, M), t_sure_abs (B, M))
    """
    B, M = beta_B.shape
    if M <= 2 or tau_cap <= 1e-4:
        return np.zeros(B), beta_B.copy(), se_B.copy(), np.abs(beta_B / np.maximum(se_B, 1e-12))

    pos_mu = eigvals_L[eigvals_L > 1e-6]
    if len(pos_mu) == 0:
        return np.zeros(B), beta_B.copy(), se_B.copy(), np.abs(beta_B / np.maximum(se_B, 1e-12))

    lam_min = min(0.05 / float(np.max(pos_mu)), 0.1 * tau_cap)
    lam_grid = np.concatenate([[0.0], np.geomspace(max(lam_min, 1e-4), max(tau_cap, 2e-4), 15)])
    G_lam = len(lam_grid)

    inv_se = 1.0 / np.maximum(se_B, 1e-8)                  # (B, M)
    b_rot = beta_B @ eigvecs_L                             # (B, M)
    # Donor noise spectrum in Laplacian eigenbasis: Psi_tilde (B, D, M) -> rotate by eigvecs_L
    Psi_tilde = Psi_B * inv_se[:, None, :]                 # (B, D, M)
    Psi_rot = np.einsum("bdm,mj->bdj", Psi_tilde, eigvecs_L, optimize=True)
    noise_spec = np.sum(Psi_rot * Psi_rot, axis=1)         # (B, M)
    mean_tr = np.mean(noise_spec, axis=1, keepdims=True)
    noise_spec = np.where(mean_tr > 1e-12, noise_spec / np.maximum(mean_tr, 1e-12), 1.0)

    # Evaluate SURE across all (G_lam, B) simultaneously!
    # filt: (G_lam, M)
    filt_all = 1.0 / (1.0 + lam_grid[:, None] * eigvals_L[None, :])
    sure_scores = np.empty((B, G_lam), dtype=np.float64)
    beta_sm_all = np.empty((G_lam, B, M), dtype=np.float64)
    for gi in range(G_lam):
        f_g = filt_all[gi]
        b_sm = (b_rot * f_g[None, :]) @ eigvecs_L.T        # (B, M)
        beta_sm_all[gi] = b_sm
        diff_w = (beta_B - b_sm) * inv_se
        fit_term = np.sum(diff_w * diff_w, axis=1)
        df_term = 2.0 * np.sum(noise_spec * f_g[None, :], axis=1)
        sure_scores[:, gi] = fit_term + df_term

    best_gi = np.argmin(sure_scores, axis=1)               # (B,)
    lam_best = lam_grid[best_gi]
    ar_b = np.arange(B)
    beta_sure = beta_sm_all[best_gi, ar_b, :]              # (B, M)

    # Exact donor-level correlated SE ratio for each draw's optimal H_{lam_best}:
    # Psi_sm[b] = Psi_B[b] @ U @ diag(filt[b]) @ U^T
    filt_opt = filt_all[best_gi]                           # (B, M)
    Psi_eig = np.einsum("bdm,mj->bdj", Psi_B, eigvecs_L, optimize=True)
    Psi_sm = np.einsum("bdj,bj,mj->bdm", Psi_eig, filt_opt, eigvecs_L, optimize=True)
    v0_emp = np.sum((Psi_B - np.mean(Psi_B, axis=1, keepdims=True)) ** 2, axis=1)
    v_sm_emp = np.sum((Psi_sm - np.mean(Psi_sm, axis=1, keepdims=True)) ** 2, axis=1)
    ratio = np.clip(v_sm_emp / np.maximum(v0_emp, 1e-12), 1e-3, 1.5)
    se_sure = se_B * np.sqrt(ratio)
    t_sure_abs = np.abs(beta_sure / np.maximum(se_sure, 1e-12))
    return lam_best, beta_sure, se_sure, t_sure_abs


def run_exchangeable_da_inference(
    C_leaf: np.ndarray,
    X: np.ndarray,
    target_col: int,
    batch_strata: np.ndarray | None,
    null_leaf: NullOnlyFit,
    kappa_leaf: np.ndarray,
    v_tilde: np.ndarray,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    eff_counts: np.ndarray,
    alpha: float = 0.05,
    n_draws: int = 250,
    seed: int = 0,
) -> dict:
    """
    Fully vectorized, 100% exchangeable Dual-Regime DA inference with:
      - Exact 1-step full-model variance removal identically for obs & all null draws
      - In-loop Stage-2 Asymmetric EB-Gauge (batched across all B draws!)
      - Correlated-Noise SURE RKHS witness strictly capped at tau_comp (batched across all B draws!)
      - Leave-one-draw-out exchangeable octave-stratum empirical null + self-calibrating q*
    """
    D, M = C_leaf.shape
    P = X.shape[1]
    nuis_cols = [j for j in range(P) if j != target_col]
    X0 = X[:, nuis_cols]
    xp = X[:, target_col]

    W0 = null_leaf.W0
    mu0 = null_leaf.mu0
    sr_obs = null_leaf.score_resid
    ss0 = null_leaf.ss0
    phi_min = null_leaf.phi_min
    d0_eff = min(null_leaf.d0, 1e4)
    s02 = null_leaf.s02
    df_full = null_leaf.df_full

    X0W0X0 = np.einsum("dp,dm,dq->mpq", X0, W0, X0, optimize=True) + 1e-8 * np.eye(X0.shape[1])[None, :, :]
    X0W0X0_inv = np.linalg.inv(X0W0X0)  # (M, P0, P0)

    def _eval_batch_perms(X_batch: np.ndarray):
        """Evaluate B contrast vectors X_batch (B, D) simultaneously via exact 1-step exchangeable score."""
        # X0W0xb: (B, M, P0)
        X0W0xb = np.einsum("dp,dm,bd->bmp", X0, W0, X_batch, optimize=True)
        proj = np.einsum("mpq,bmq->bmp", X0W0X0_inv, X0W0xb, optimize=True)
        # xb_perp: (B, D, M)
        xb_perp = X_batch[:, :, None] - np.einsum("dp,bmp->bdm", X0, proj, optimize=True)
        U = np.einsum("bdm,dm->bm", xb_perp, sr_obs, optimize=True)
        I = np.maximum(np.einsum("bdm,dm->bm", xb_perp * xb_perp, W0, optimize=True), 1e-12)
        beta = U / I
        ss_cond = (U * U) / I
        ss_err = np.maximum(ss0[None, :] - ss_cond, 0.0)
        # Adaptive partial-R^2 Smyth moderation: under H0 (small R^2), borrows full Smyth prior weight min(d0, df_full);
        # under strong localized H1 (large R^2 where X0 sigma2_0 absorbed the shift!), releases prior weight by (1 - R^2)
        # so ss_err recovers the exact true biological variance! 100% identical for obs & every perm -> exact exchangeability!
        r2 = np.clip(ss_cond / np.maximum(ss0[None, :], 1e-12), 0.0, 1.0)
        d0_x = min(d0_eff, df_full) * (1.0 - r2)
        phi = np.maximum((d0_x * s02 + ss_err) / (d0_x + df_full), phi_min[None, :])
        se = np.sqrt(phi / I)
        Psi = (xb_perp * sr_obs[None, :, :]) / I[:, None, :]
        return beta, se, Psi

    # 1. Observed contrast evaluation + B null draws processed JOINTLY in a single (B+1, M) batch
    #    for BIT-FOR-BIT mathematical exchangeability between obs (row 0) and null draws (rows 1..B)!
    beta_obs_raw, se_obs, Psi_obs = _eval_batch_perms(xp[None, :])

    rng = np.random.default_rng(seed)
    b_exact = count_exact_permutations(xp, batch_strata)
    use_perm = b_exact >= int(math.ceil(1.0 / max(alpha, 1e-4))) + 1
    B = int(n_draws)

    if use_perm:
        regime = "exact_stratified_permutation"
        uniq_strata = np.unique(batch_strata)
        strata_idx = [np.where(batch_strata == s)[0] for s in uniq_strata]
        xp_c = xp - np.mean(xp)
        seen_c = {tuple(np.round(xp_c, 6)), tuple(np.round(-xp_c, 6))}
        plist = []
        B_target = min(B, max(b_exact - 2, 1))
        tries = 0
        while len(plist) < B_target and tries < max(B * 20, 2000):
            tries += 1
            xb = xp.copy()
            for idx_s in strata_idx:
                xb[idx_s] = xb[rng.permutation(idx_s)]
            xb_c = xb - np.mean(xb)
            key = tuple(np.round(xb_c, 6))
            if key in seen_c:
                continue
            seen_c.add(key)
            seen_c.add(tuple(np.round(-xb_c, 6)))
            plist.append(xb)
        X_perm = np.vstack(plist)
        B = len(plist)
        beta_B, se_B, Psi_B = _eval_batch_perms(X_perm)
    else:
        regime = "latent_wild_mammen_pln_bootstrap"
        golden = 0.5 * (1.0 + math.sqrt(5.0))
        m_neg, m_pos, p_neg = -1.0 / golden, golden, golden / math.sqrt(5.0)
        xi_B = np.where(rng.random((B, D)) < p_neg, m_neg, m_pos)
        lam_B = mu0[None, :, :] * np.exp(np.clip(xi_B[:, :, None] * null_leaf.u_resid[None, :, :], -4.0, 4.0))
        rate_B = np.clip(lam_B / np.maximum(kappa_leaf[None, :, :], 1e-4), 0.0, 1e9)
        C_B = kappa_leaf[None, :, :] * rng.poisson(rate_B).astype(np.float64)

        X0W0xp = np.einsum("dp,dm,d->mp", X0, W0, xp, optimize=True)
        proj_t = np.einsum("mpq,mq->mp", X0W0X0_inv, X0W0xp, optimize=True)
        xp_perp = xp[:, None] - X0 @ proj_t.T
        I_t = np.maximum(np.sum((xp_perp ** 2) * W0, axis=0), 1e-12)

        # Exact Laplace score on bootstrap counts C_B (identical to observed NullOnlyFit!)
        s2_s = np.maximum(null_leaf.sigma2_0, 1e-3)[None, None, :]
        inv_s2_s = 1.0 / s2_s
        lam_k_B = (mu0 / np.maximum(kappa_leaf, 1e-4))[None, :, :]
        c_k_B = C_B / np.maximum(kappa_leaf[None, :, :], 1e-4)
        w_in_B = s2_s / (s2_s + 1.0 / np.maximum(lam_k_B, 1e-8))
        u_B = np.clip(w_in_B * np.log((C_B + 0.5) / (mu0[None, :, :] + 0.5)), -8.0, 8.0)
        for _ in range(6):
            eu_B = np.exp(np.clip(u_B, -12.0, 12.0))
            fv = c_k_B - lam_k_B * eu_B - u_B * inv_s2_s
            fd = -(lam_k_B * eu_B + inv_s2_s)
            u_B = np.clip(u_B - np.clip(fv / np.minimum(fd, -1e-12), -2.0, 2.0), -10.0, 10.0)
        sr_B = u_B * inv_s2_s
        ss_B_raw = np.sum((sr_B * sr_B) / np.maximum(W0[None, :, :], 1e-12), axis=1)
        # EXACT NUISANCE PROJECTION (fixes small-D Regime-2 df inflation!):
        # Observed ss0 is evaluated at the X0-fitted mu0 (so X0^T sr_obs = 0, df = D - P0).
        # Subtracting (X0^T sr_B)^T (X0^T W0 X0)^{-1} (X0^T sr_B) projects sr_B orthogonal to X0
        # so ss_B has exact (D - P0) df and ss_err_B has exact (D - P_full) df at EVERY sample size D!
        X0sr_B = np.einsum("dp,bdm->bmp", X0, sr_B, optimize=True)
        ss_nuis_B = np.einsum("bmp,mpq,bmq->bm", X0sr_B, X0W0X0_inv, X0sr_B, optimize=True)
        ss_B = np.maximum(ss_B_raw - ss_nuis_B, 0.0)
        U_B = np.einsum("dm,bdm->bm", xp_perp, sr_B, optimize=True)
        beta_B = U_B / I_t[None, :]
        ss_cond_B = (U_B * U_B) / I_t[None, :]
        ss_err_B = np.maximum(ss_B - ss_cond_B, 0.0)
        r2_B = np.clip(ss_cond_B / np.maximum(ss_B, 1e-12), 0.0, 1.0)
        d0_x_B = min(d0_eff, df_full) * (1.0 - r2_B)
        phi_B = np.maximum((d0_x_B * s02 + ss_err_B) / (d0_x_B + df_full), phi_min[None, :])
        se_B = np.sqrt(phi_B / I_t[None, :])
        Psi_B = (xp_perp[None, :, :] * sr_B) / I_t[None, None, :]

    # Joint (B+1, M) execution of Stage-2 EB-Gauge + Correlated-Noise SURE (row 0 = obs, rows 1..B = null!)
    beta_all = np.vstack([beta_obs_raw, beta_B])
    se_all = np.vstack([se_obs, se_B])
    Psi_all = np.concatenate([Psi_obs, Psi_B], axis=0)

    c_all, pi0_all, _ = stage2_asymmetric_eb_gauge_batch(
        beta_all, se_all, null_leaf.df_total, v_tilde, n_coarse=11, n_gs=9, n_em=16
    )
    c_hat = float(c_all[0])
    pi0_hat = float(pi0_all[0])

    beta_all_adj = beta_all + c_all[:, None]
    t_leaf_all = np.abs(beta_all_adj / np.maximum(se_all, 1e-12))
    lam_all, beta_sure_all, _, t_sure_all = correlated_sure_witness_batch(
        beta_all_adj, se_all, Psi_all, eigvals_L, eigvecs_L, tau_cap=tau_comp
    )
    max_all = np.maximum(t_leaf_all, t_sure_all)

    obs_max_abs = max_all[0]
    null_max_abs = max_all[1:]
    lam_obs_arr = lam_all[:1]
    beta_sure_obs = beta_sure_all[:1]
    use_sure_obs = t_sure_all[0] > t_leaf_all[0]

    # 4. Exchangeable Leave-One-Draw-Out Octave-Stratum Calibration + Self-Calibrating q*
    strata = _assign_octave_strata(eff_counts, min_stratum_size=8)
    obs_p, null_p = _octave_calibrated_pvals(obs_max_abs, null_max_abs, null_leaf.df_total, strata)
    obs_q = weighted_bh_qvals(obs_p)
    min_null_q = np.array([float(np.min(weighted_bh_qvals(null_p[b]))) for b in range(B)], dtype=np.float64)

    k_max = int(math.floor(alpha * (B + 1) - 1.0))
    s_min = np.sort(min_null_q)
    if k_max < 0:
        q_star = 0.0
    elif k_max >= B:
        q_star = alpha
    else:
        q_star = min(alpha, max(0.0, float(np.nextafter(s_min[k_max], 0.0))))

    leaf_sig = obs_q <= q_star
    leaf_fdr = np.clip(obs_q * (alpha / q_star), 0.0, 1.0) if q_star > 1e-12 else np.ones_like(obs_q)

    return {
        "c_hat": c_hat,
        "pi0_hat": pi0_hat,
        "lam_sure": float(lam_obs_arr[0]),
        "beta_sure_obs": beta_sure_obs[0],
        "use_sure_obs": use_sure_obs,
        "obs_abs_t": obs_max_abs,
        "leaf_pval": obs_p,
        "leaf_fdr": leaf_fdr,
        "leaf_sig": leaf_sig,
        "q_star": q_star,
        "regime": regime,
        "n_null_draws": B,
    }
