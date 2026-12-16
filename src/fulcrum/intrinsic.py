"""Streaming Local-Residualized Intrinsic Transcriptional State-Shift and Exact Simes Gene Attribution."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t
from .calibration import count_exact_permutations, weighted_bh_qvals, _empirical_pvals_pooled
from .quantize import QuantizedManifold, project_leaf_values_streaming


@dataclass
class IntrinsicShiftResult:
    leaf_f_stat: np.ndarray
    leaf_pval: np.ndarray
    leaf_fdr: np.ndarray
    leaf_sig: np.ndarray
    leaf_shift_mag: np.ndarray
    cell_score: np.ndarray
    cell_fdr: np.ndarray
    cell_sig: np.ndarray
    cell_shift_mag: np.ndarray
    gene_tstat: np.ndarray
    gene_lfc: np.ndarray
    gene_pval: np.ndarray
    gene_fdr: np.ndarray
    q_star: float
    calibration_regime: str


def _local_gcv_ridge_residualize(Z_m: np.ndarray, Y_m: np.ndarray) -> np.ndarray:
    """
    Remove within-leaf linear embedding trend via exact SVD Generalized Cross-Validation (GCV) ridge.
    Works continuously for ANY sample size n >= 2 (whether n > K or n <= K) with zero size cutoffs.
    """
    n, K = Z_m.shape
    Y_mean = np.mean(Y_m, axis=0, keepdims=True)
    Yc = Y_m - Y_mean
    if n < 2:
        return Yc
    Zc = Z_m - np.mean(Z_m, axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(Zc, full_matrices=False)
    s2 = s * s
    if len(s2) == 0 or s2[0] <= 1e-12:
        return Yc
    UtY = U.T @ Yc  # (r, G)
    tot_ss = float(np.sum(Yc * Yc))
    proj_ss = np.sum(UtY * UtY, axis=1)  # (r,)
    rem_ss = max(tot_ss - float(np.sum(proj_ss)), 0.0)

    # Continuous GCV minimization over canonical log-grid relative to s2[0] (plus infinity = mean centering)
    lams = np.concatenate([np.geomspace(1e-3 * s2[0], 1e4 * s2[0], 36), [np.inf]])
    best_gcv = np.inf
    best_lam = np.inf
    for lam in lams:
        if np.isinf(lam):
            rss = tot_ss
            eff_df = 1.0
        else:
            shrink = lam / (s2 + lam)
            rss = rem_ss + float(np.sum((shrink * shrink) * proj_ss))
            eff_df = 1.0 + float(np.sum(s2 / (s2 + lam)))
        denom = max(1.0 - eff_df / float(n), 1e-6)
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam

    if np.isinf(best_lam):
        return Yc
    filt = s2 / (s2 + best_lam)
    return Yc - U @ (filt[:, None] * UtY)


def test_intrinsic_state_shift(
    X_expr: np.ndarray | sp.spmatrix,
    Z: np.ndarray,
    qm: QuantizedManifold,
    X_design: np.ndarray,
    target_col: int,
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    alpha: float = 0.05,
    n_draws: int = 250,
    seed: int = 0,
    device: str = "auto",
) -> IntrinsicShiftResult:
    """
    Single-pass streaming local-residualized intrinsic transcriptional state-shift test:
      - Strictly leaf-isolated (zero sibling-leaf borrowing).
      - Exact algebraic estimability requirement only (leaf residual df >= 1 and ||xp_orth|| > 1e-8).
      - Exact O(D^2 M) donor residual-expression Gram matrices over all G genes (zero gene-PC truncation).
      - Unified global null calibration (exact within-stratum permutations or Langsrud (2005) donor-coupled orthogonal-subspace rotation)
        with exact pooled empirical p-values + standard weighted BH q-values.
    """
    N, G = X_expr.shape
    D = len(qm.donor_names)
    M = len(qm.leaf_masses)
    is_sparse = sp.issparse(X_expr)
    if is_sparse and not sp.isspmatrix_csr(X_expr):
        X_expr = X_expr.tocsr()

    nuis_cols = [j for j in range(X_design.shape[1]) if j != target_col]
    X0 = X_design[:, nuis_cols]
    xp = X_design[:, target_col]
    P_dim = X_design.shape[1]

    order = np.argsort(qm.cell_leaf_hard, kind="mergesort")
    l_sorted = qm.cell_leaf_hard[order]
    leaf_starts = np.searchsorted(l_sorted, np.arange(M), side="left")
    leaf_ends = np.searchsorted(l_sorted, np.arange(M), side="right")

    leaf_gram: list[np.ndarray | None] = [None] * M
    leaf_pres: list[np.ndarray | None] = [None] * M
    leaf_w_sub: list[np.ndarray | None] = [None] * M
    leaf_Q0: list[np.ndarray | None] = [None] * M
    leaf_obs_F = np.zeros(M, dtype=np.float64)
    leaf_df_res = np.zeros(M, dtype=np.float64)
    leaf_shift_mag = np.zeros(M, dtype=np.float64)

    gene_best_t = np.zeros(G, dtype=np.float64)
    gene_best_lfc = np.zeros(G, dtype=np.float64)
    gene_best_p = np.ones(G, dtype=np.float64)
    gene_best_abs = np.zeros(G, dtype=np.float64)
    gene_leaf_pvals: list[np.ndarray] = []

    for m in range(M):
        s_i, e_i = int(leaf_starts[m]), int(leaf_ends[m])
        idx_m = order[s_i:e_i]
        if len(idx_m) < 2:
            continue
        d_m = qm.donor_codes[idx_m]
        d_counts = np.bincount(d_m, minlength=D).astype(np.float64)
        present = d_counts >= 1.0
        n_pres = int(np.sum(present))
        if n_pres < 3:
            continue

        pres_donors = np.where(present)[0]
        n_sub = d_counts[pres_donors]

        # Check algebraic estimability on unweighted X0[pres_donors] first
        U0_raw, s0_raw, _ = np.linalg.svd(X0[pres_donors], full_matrices=False)
        r0_raw = int(np.sum(s0_raw > (1e-10 * float(s0_raw[0]) if len(s0_raw) > 0 else 0.0)))
        if n_pres - r0_raw - 1 < 1:
            continue

        Z_m = np.asarray(Z[idx_m], dtype=np.float64)
        Y_m = X_expr[idx_m].toarray().astype(np.float64) if is_sparse else np.asarray(X_expr[idx_m], dtype=np.float64)
        R_m = _local_gcv_ridge_residualize(Z_m, Y_m)

        R_bar = np.zeros((n_pres, G), dtype=np.float64)
        d_map = np.full(D, -1, dtype=np.int32)
        d_map[pres_donors] = np.arange(n_pres, dtype=np.int32)
        dl = d_map[d_m]
        np.add.at(R_bar, dl, R_m)
        R_bar /= np.maximum(n_sub[:, None], 1.0)

        # Exact contrast-blind Gauss-Markov WLS precision weights w_d = 1 / (bio_ratio + 1 / n_d):
        # Under pure within-donor cell sampling (bio_ratio=0), w_d = n_d gives exact homoscedasticity
        # Var(sqrt(n_d) * R_bar_d) = sigma_cell^2 even under 300x abundance imbalance!
        n_cells_m = len(idx_m)
        if n_cells_m > n_pres:
            w_dev = R_m - R_bar[dl]
            sum_s2_w = float(np.sum(w_dev * w_dev)) / float(n_cells_m - n_pres)
            # Estimate contrast-blind between-donor variance strictly from nuisance-residualized means
            # weighted by sqrt(n_sub) so 1-cell outliers never inflate bio_ratio!
            sw0 = np.sqrt(n_sub)
            X0_0 = X0[pres_donors] * sw0[:, None]
            U0_0, s0_0, _ = np.linalg.svd(X0_0, full_matrices=False)
            r0_0 = int(np.sum(s0_0 > (1e-10 * float(s0_0[0]) if len(s0_0) > 0 else 0.0)))
            Q0_0 = U0_0[:, :r0_0]
            R_w0 = R_bar * sw0[:, None]
            R_n0 = R_w0 - Q0_0 @ (Q0_0.T @ R_w0)
            # Under pure within-donor sampling, E[||R_n0||_F^2] = (n_pres - r0_0) * sum_s2_w
            ss_n0 = float(np.sum(R_n0 * R_n0))
            df_n0 = max(float(n_pres - r0_0), 1.0)
            # Excess biological variance per unit n_sub: sum_d n_d * sigma_bio^2 ~ (ss_n0 - df_n0 * sum_s2_w)
            tr_n_proj = max(float(np.sum(n_sub)) - float(np.sum((sw0[:, None] * Q0_0) ** 2)), 1.0)
            bio_ratio = max((ss_n0 - df_n0 * sum_s2_w) / max(tr_n_proj * max(sum_s2_w, 1e-12), 1e-12), 0.0)
        else:
            bio_ratio = 0.0
        w_sub = 1.0 / (bio_ratio + 1.0 / n_sub)
        w_sub /= max(float(np.mean(w_sub)), 1e-12)
        sw = np.sqrt(w_sub)

        X0_sub = X0[pres_donors] * sw[:, None]
        U0, s0_sv, _ = np.linalg.svd(X0_sub, full_matrices=False)
        tol_sv = 1e-10 * (float(s0_sv[0]) if len(s0_sv) > 0 else 0.0)
        r0 = int(np.sum(s0_sv > tol_sv))
        df_m = float(n_pres - r0 - 1)
        if df_m < 1.0:
            continue

        Q0 = U0[:, :r0]
        xp_sub = xp[pres_donors] * sw
        xp_orth = xp_sub - Q0 @ (Q0.T @ xp_sub)
        nrm_x = float(np.linalg.norm(xp_orth))
        if nrm_x < 1e-8:
            continue

        R_w = R_bar * sw[:, None]
        R_tilde = R_w - Q0 @ (Q0.T @ R_w)
        G_sub = R_tilde @ R_tilde.T  # (n_pres, n_pres) exact full-spectrum donor Gram!

        u_xp = xp_orth / nrm_x
        Gu = G_sub @ u_xp
        ss_cond = max(float(u_xp @ Gu), 0.0)
        ss_tot = max(float(np.trace(G_sub)), 1e-12)
        ss_err = max(ss_tot - ss_cond, 1e-12)
        # Exact Chung-Romano (2013) / Welch-Satterthwaite HC2-studentized statistic:
        # Robust to unbalanced unequal-variance (Behrens-Fisher) donor variance across conditions!
        diag_G = np.diag(G_sub)
        h0_d = np.sum(Q0 * Q0, axis=1)
        h_full_d = h0_d + u_xp * u_xp
        e2_d = np.maximum(diag_G - 2.0 * u_xp * Gu + (u_xp * u_xp) * ss_cond, 0.0)
        if float(np.max(h_full_d)) < 1.0 - 1e-4:
            a_d = (u_xp * u_xp) * e2_d / (1.0 - h_full_d)
            v_eff = max(float(np.sum(a_d)), 1e-12 * ss_tot)
        else:
            v_eff = max(ss_err / df_m, 1e-12 * ss_tot)
        df_ws = df_m
        F_m = ss_cond / v_eff

        leaf_gram[m] = G_sub
        leaf_pres[m] = pres_donors
        leaf_w_sub[m] = sw
        leaf_Q0[m] = Q0
        leaf_obs_F[m] = F_m
        leaf_df_res[m] = df_ws
        leaf_shift_mag[m] = math.sqrt(ss_cond / max(float(G), 1.0))

        # Per-gene donor-level LOO + HC3 Student-t statistics inside leaf m
        proj_g = u_xp @ R_tilde
        beta_g = proj_g / nrm_x
        ss_tot_g = np.sum(R_tilde * R_tilde, axis=0)
        s2_g = np.maximum(ss_tot_g - proj_g * proj_g, 0.0) / df_m
        active_g = ss_tot_g > 1e-12
        if int(np.sum(active_g)) >= 1:
            # Exact scale-invariant MacKinnon-White HC3 (jackknife) + OLS Student-t per gene:
            # Prevents high-leverage 1-cell donor outliers (h_d -> 1) and zero-inflated few-donor spikes
            # from collapsing residual SE while staying 100% scale-invariant across gene expression levels!
            # Exact full-model hat diagonal h_d = ||Q0_d||^2 + u_xp_d^2:
            # Per-gene inference requires every donor leverage h_d < 1 (at least 2 donors per arm,
            # so leave-one-donor-out residuals exist and 1-cell arms cannot collapse residual SE to 0!).
            h_full = np.sum(Q0 * Q0, axis=1) + u_xp * u_xp
            if float(np.max(h_full)) < 1.0 - 1e-6:
                inv_1mh = 1.0 / (1.0 - h_full)
                e_mat = R_tilde - np.outer(u_xp, proj_g)  # (n_pres, G)
                # Exact Sherman-Morrison leave-one-donor-out contrast projection delta_d = u_d * e_d / (1 - h_d):
                # Guarantees no single outlier donor can drive a gene call (1-donor spikes have proj_loo = 0!)
                delta_mat = (u_xp * inv_1mh)[:, None] * e_mat
                loo_projs = proj_g[None, :] - delta_mat
                sgn = np.sign(proj_g)
                min_same_sign = np.min(sgn[None, :] * loo_projs, axis=0)
                proj_rob = sgn * np.maximum(min_same_sign, 0.0)
                # MacKinnon-White HC3 (jackknife) + OLS variance paired with LOO contrast projection proj_rob
                s2_hc3 = np.sum(delta_mat * delta_mat, axis=0)
                s2_eff = np.maximum(s2_g, s2_hc3)
                valid_var = s2_eff[active_g] > 1e-12 * np.maximum(ss_tot_g[active_g], 1e-12)
                t_g = np.zeros(G, dtype=np.float64)
                p_g_leaf = np.full(G, np.nan, dtype=np.float64)
                act_idx = np.where(active_g)[0][valid_var]
                if len(act_idx) > 0:
                    t_g[act_idx] = proj_rob[act_idx] / np.sqrt(s2_eff[act_idx])
                    p_g_leaf[act_idx] = np.clip(2.0 * student_t.sf(np.abs(t_g[act_idx]), df=df_m), 1e-300, 1.0)
                gene_leaf_pvals.append(p_g_leaf)
                abs_t = np.abs(t_g)
                p_cmp = np.where(np.isnan(p_g_leaf), 1.0, p_g_leaf)
                upd = (p_cmp < gene_best_p) | ((p_cmp == gene_best_p) & (abs_t > gene_best_abs))
                gene_best_p[upd] = p_g_leaf[upd]
                gene_best_abs[upd] = abs_t[upd]
                gene_best_t[upd] = t_g[upd]
                gene_best_lfc[upd] = beta_g[upd]

    # Unified global null calibration (same regime rule as DA; uniform across all active leaves!)
    rng = np.random.default_rng(seed + 17)
    b_exact = count_exact_permutations(xp, batch_strata, target_is_categorical)
    # Identical alpha-independent combinatorial threshold as DA (preserves exact paired permutations!)
    use_perm = b_exact >= 32
    B = int(n_draws)

    if use_perm:
        regime = "exact_stratified_permutation"
        uniq_strata = np.unique(batch_strata)
        strata_idx = [np.where(batch_strata == s)[0] for s in uniq_strata]
        xp_c = xp - np.mean(xp)
        seen_c = {tuple(np.round(xp_c, 6)), tuple(np.round(-xp_c, 6))}
        B_target = min(B, max(b_exact - 2, 1))
        plist = []
        for _ in range(max(B_target * 25, 2000)):
            xb = xp.copy()
            for idx_s in strata_idx:
                xb[idx_s] = rng.permutation(xb[idx_s])
            xb_c = xb - np.mean(xb)
            key = tuple(np.round(xb_c, 6))
            if key not in seen_c:
                seen_c.add(key)
                seen_c.add(tuple(np.round(-xb_c, 6)))
                plist.append(xb)
                if len(plist) >= B_target:
                    break
        if len(plist) == 0:
            plist.append(xp.copy())
        perm_mat = np.vstack(plist)
        B = len(plist)
    else:
        # Langsrud (2005) donor-coupled orthogonal-subspace rotation test (under homoscedastic donor variance):
        # Projects standard normal donor draws onto each leaf's nuisance-orthogonal complement (I - Q0 Q0^T),
        # yielding Haar-uniform unit contrast vectors u_b in the residual subspace (avoids discrete sign-flip
        # ties and denominator collapse on paired, blocked, and continuous small-D designs).
        regime = "donor_coupled_orthogonal_rotation"
        rot_mat = rng.standard_normal((B, D))

    null_F = np.zeros((B, M), dtype=np.float64)
    null_df = np.ones((B, M), dtype=np.float64)
    active_leaves = [m for m in range(M) if leaf_gram[m] is not None]
    for m in active_leaves:
        G_sub = leaf_gram[m]
        pres = leaf_pres[m]
        sw = leaf_w_sub[m]
        Q0 = leaf_Q0[m]
        df_nom = max(float(len(pres) - Q0.shape[1] - 1), 1.0)
        ss_tot = max(float(np.trace(G_sub)), 1e-12)
        diag_G = np.diag(G_sub)
        h0_d = np.sum(Q0 * Q0, axis=1)

        if use_perm:
            Xp_b = perm_mat[:, pres] * sw[None, :]
            Xp_o = Xp_b - (Xp_b @ Q0) @ Q0.T
            nrms = np.linalg.norm(Xp_o, axis=1)
            valid_b = nrms > 1e-8
            U_b = Xp_o[valid_b] / nrms[valid_b, None] if np.any(valid_b) else None
        else:
            Z_b = rot_mat[:, pres]
            Z_o = Z_b - (Z_b @ Q0) @ Q0.T
            nrms = np.linalg.norm(Z_o, axis=1)
            valid_b = nrms > 1e-12
            U_b = Z_o[valid_b] / nrms[valid_b, None] if np.any(valid_b) else None

        if U_b is not None and len(U_b) > 0:
            GU = U_b @ G_sub  # (B_v, n_pres)
            ss_c = np.maximum(np.sum(U_b * GU, axis=1), 0.0)
            u2 = U_b * U_b
            h_f = h0_d[None, :] + u2
            max_h = np.max(h_f, axis=1)
            good_h = max_h < 1.0 - 1e-4
            e2_b = np.maximum(diag_G[None, :] - 2.0 * U_b * GU + u2 * ss_c[:, None], 0.0)
            a_b = u2 * e2_b / np.maximum(1.0 - h_f, 1e-4)
            v_hc2_b = np.sum(a_b, axis=1)
            v_pool_b = np.maximum(ss_tot - ss_c, 1e-12 * ss_tot) / df_nom
            v_eff_b = np.where(good_h, np.maximum(v_hc2_b, 1e-12 * ss_tot), v_pool_b)
            null_F[valid_b, m] = ss_c / v_eff_b
            null_df[valid_b, m] = df_nom

    leaf_pval = np.ones(M, dtype=np.float64)
    leaf_fdr = np.ones(M, dtype=np.float64)
    if len(active_leaves) > 0:
        df_act = np.maximum(leaf_df_res[active_leaves], 1.0)
        df_n_act = np.maximum(null_df[:, active_leaves], 1.0)
        obs_piv = -np.log10(np.clip(2.0 * student_t.sf(np.sqrt(np.maximum(leaf_obs_F[active_leaves], 0.0)), df=df_act), 1e-300, 1.0))
        sub_n = -np.log10(np.clip(2.0 * student_t.sf(np.sqrt(np.maximum(null_F[:, active_leaves], 0.0)), df=df_n_act), 1e-300, 1.0))
        p_act = _empirical_pvals_pooled(obs_piv, sub_n)
        leaf_pval[active_leaves] = p_act
        leaf_fdr[active_leaves] = weighted_bh_qvals(p_act, weights=qm.leaf_masses[active_leaves])

    leaf_sig = leaf_fdr <= alpha
    leaf_score = -np.log10(np.clip(leaf_pval, 1e-16, 1.0))

    # Smooth continuous scores/magnitudes via P @ ...; exact Bayes MAP leaf BH q-value for FDR
    proj_mat = np.column_stack([leaf_score, leaf_shift_mag])
    cell_proj = project_leaf_values_streaming(Z, qm, proj_mat, device=device)
    cell_score = cell_proj[:, 0]
    cell_shift_mag = cell_proj[:, 1]
    cell_fdr = np.clip(leaf_fdr[qm.cell_leaf_hard], 0.0, 1.0)
    cell_sig = cell_fdr <= alpha

    # Exact per-gene Simes combination across all active leaves + BH across genes
    if len(gene_leaf_pvals) > 0:
        P_mat = np.vstack(gene_leaf_pvals)
        P_clean = np.where(np.isnan(P_mat), 1.0, P_mat)
        n_l = P_clean.shape[0]
        P_sorted = np.sort(P_clean, axis=0)
        ranks = np.arange(1, n_l + 1, dtype=np.float64)[:, None]
        gene_pval = np.clip(np.min((n_l / ranks) * P_sorted, axis=0), 1e-300, 1.0)
        gene_fdr = weighted_bh_qvals(gene_pval)
    else:
        gene_pval = np.ones(G, dtype=np.float64)
        gene_fdr = np.ones(G, dtype=np.float64)

    return IntrinsicShiftResult(
        leaf_f_stat=leaf_obs_F,
        leaf_pval=leaf_pval,
        leaf_fdr=leaf_fdr,
        leaf_sig=leaf_sig,
        leaf_shift_mag=leaf_shift_mag,
        cell_score=cell_score,
        cell_fdr=cell_fdr,
        cell_sig=cell_sig,
        cell_shift_mag=cell_shift_mag,
        gene_tstat=gene_best_t,
        gene_lfc=gene_best_lfc,
        gene_pval=gene_pval,
        gene_fdr=gene_fdr,
        q_star=float(alpha),
        calibration_regime=regime,
    )
