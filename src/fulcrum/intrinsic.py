"""Single-pass streaming CSR intrinsic transcriptional state-shift testing and Smyth-EB gene attribution."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t
from .quantize import QuantizedManifold, project_leaf_values_streaming
from .glmm import smyth_eb_shrink
from .calibration import weighted_bh_qvals, count_exact_permutations


@dataclass
class IntrinsicShiftResult:
    leaf_f_stat: np.ndarray
    leaf_pval: np.ndarray
    leaf_fdr: np.ndarray
    leaf_sig: np.ndarray
    cell_score: np.ndarray
    cell_fdr: np.ndarray
    cell_sig: np.ndarray
    cell_shift_mag: np.ndarray
    gene_lfc: np.ndarray
    gene_tstat: np.ndarray
    gene_pval: np.ndarray
    gene_fdr: np.ndarray
    q_star: float


def _gcv_ridge_residualize_leaf(Z_leaf: np.ndarray, Y_leaf: np.ndarray) -> np.ndarray:
    """Parameter-free local tangent-linear GCV-ridge residualization eliminating within-leaf Simpson's paradox."""
    n, K = Z_leaf.shape
    mu_Y = np.mean(Y_leaf, axis=0, keepdims=True)
    Yc = Y_leaf - mu_Y
    if n <= K + 2 or K == 0:
        return Yc

    Zc = Z_leaf - np.mean(Z_leaf, axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(Zc, full_matrices=False)
    s2 = s * s
    s2_max = float(np.max(s2)) if len(s2) > 0 else 0.0
    if s2_max <= 1e-12:
        return Yc

    A = U.T @ Yc
    row_energy = np.sum(A * A, axis=1)
    orth_energy = max(float(np.sum(Yc * Yc)) - float(np.sum(row_energy)), 0.0)

    lams = np.concatenate([np.geomspace(1e-4 * s2_max, 1e3 * s2_max, 36), [np.inf]])
    best_gcv = np.inf
    best_lam = np.inf
    for lam in lams:
        shrink = np.zeros_like(s2) if np.isinf(lam) else (s2 / (s2 + lam))
        rss = orth_energy + float(np.sum(((1.0 - shrink) ** 2) * row_energy))
        denom = max(1.0 - (1.0 + float(np.sum(shrink))) / max(n, 1), 1e-6)
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam

    if np.isinf(best_lam):
        return Yc
    shrink_opt = s2 / (s2 + best_lam)
    return Yc - U @ (shrink_opt[:, None] * A)


def test_intrinsic_state_shift(
    Y: np.ndarray | sp.spmatrix,
    Z: np.ndarray,
    qm: QuantizedManifold,
    X: np.ndarray,
    target_col: int,
    batch_strata: np.ndarray | None,
    alpha: float = 0.05,
    n_draws: int = 250,
    seed: int = 0,
    device: str = "auto",
    eff_n_states: float | None = None,
) -> IntrinsicShiftResult:
    """
    Single-pass streaming CSR intrinsic transcriptional state-shift test:
      - Local tangent-linear GCV-ridge residualization eliminates Simpson's paradox.
      - Accumulates exact O(D^2 M) donor residual-expression Gram matrices across ALL G genes.
      - Exact unique within-stratum Freedman-Lane donor permutation or Mammen wild calibration.
      - Exact donor-level Smyth-EB moderated gene attribution.
    """
    N, G = Y.shape
    D, P_dim = X.shape
    M = len(qm.leaf_masses)
    is_sparse = sp.issparse(Y)
    if is_sparse and not sp.isspmatrix_csr(Y):
        Y = Y.tocsr()

    nuis_cols = [j for j in range(P_dim) if j != target_col]
    X0 = X[:, nuis_cols]
    xp = X[:, target_col]

    # Single O(N) radix grouping by hard leaf
    order = np.argsort(qm.cell_leaf_hard, kind="mergesort")
    sorted_leaves = qm.cell_leaf_hard[order]
    leaf_starts = np.searchsorted(sorted_leaves, np.arange(M), side="left")
    leaf_ends = np.searchsorted(sorted_leaves, np.arange(M), side="right")

    # Precompute leaf-to-parent fallback map for any sparse leaf missing donors in high-P designs
    leaf_parent = np.array([qm.nodes[int(nid)].parent for nid in qm.leaf_node_ids], dtype=np.int32)
    # Build sibling map from parent
    parent_to_leaves: dict[int, list[int]] = {}
    for lid, pid in enumerate(leaf_parent):
        parent_to_leaves.setdefault(int(pid), []).append(lid)

    grams = np.zeros((M, D, D), dtype=np.float64)
    leaf_valid_donors = np.zeros((M, D), dtype=bool)
    leaf_donor_w = np.zeros((M, D), dtype=np.float64)
    leaf_obs_F = np.zeros(M, dtype=np.float64)
    leaf_shift_mag = np.zeros(M, dtype=np.float64)
    leaf_df_res = np.zeros(M, dtype=np.float64)

    gene_max_t2 = np.zeros(G, dtype=np.float64)
    gene_best_t = np.zeros(G, dtype=np.float64)
    gene_best_lfc = np.zeros(G, dtype=np.float64)
    gene_best_df = np.full(G, max(D - P_dim, 1), dtype=np.float64)
    gene_leaf_pvals: list[np.ndarray] = []

    for m in range(M):
        s_i, e_i = int(leaf_starts[m]), int(leaf_ends[m])
        idx_m = order[s_i:e_i]
        d_m = qm.donor_codes[idx_m]
        # If hard leaf has <= P_dim + 1 donors (e.g. paired 16-sample design), borrow sibling leaf in tree
        if len(np.unique(d_m)) <= P_dim + 1 and leaf_parent[m] >= 0:
            sibs = parent_to_leaves.get(int(leaf_parent[m]), [m])
            if len(sibs) > 1:
                idx_m = np.concatenate([order[int(leaf_starts[l]) : int(leaf_ends[l])] for l in sibs])
                d_m = qm.donor_codes[idx_m]
        if len(idx_m) < max(P_dim + 2, 4):
            continue

        d_counts = np.bincount(d_m, minlength=D).astype(np.float64)
        present = d_counts >= 1.0
        n_pres = int(np.sum(present))
        if n_pres < 4:
            continue

        pres_donors = np.where(present)[0]
        n_sub = d_counts[pres_donors]
        n_med = max(float(np.median(n_sub)), 1.0)
        w_sub = n_sub / (n_sub + n_med)
        w_sub /= np.mean(w_sub)
        sw = np.sqrt(w_sub)

        # Rank-revealing SVD basis Q0 for X0_w: automatically drops zero/collinear nuisance
        # columns (e.g. absent species or tissue compartments in localized leaves) without skipping testable leaves!
        X0_w = X0[pres_donors] * sw[:, None]
        xp_w = xp[pres_donors] * sw
        U0, s0, _ = np.linalg.svd(X0_w, full_matrices=False)
        r0 = int(np.sum(s0 > 1e-8 * max(float(s0[0]), 1e-12))) if len(s0) > 0 else 0
        Q0 = U0[:, :r0]
        df_m = float(n_pres - r0 - 1)
        if df_m < 2.0:
            continue

        xp_perp = xp_w - Q0 @ (Q0.T @ xp_w)
        xp_norm2 = float(np.dot(xp_perp, xp_perp))
        xp_w_norm2 = float(np.dot(xp_w, xp_w))
        if xp_norm2 <= 1e-6 * max(xp_w_norm2, 1e-12):
            continue
        xp_unit = xp_perp / math.sqrt(xp_norm2)

        Z_m = np.asarray(Z[idx_m], dtype=np.float64)
        Y_m = Y[idx_m].toarray().astype(np.float64) if is_sparse else np.asarray(Y[idx_m], dtype=np.float64)
        R_m = _gcv_ridge_residualize_leaf(Z_m, Y_m)

        d_map = np.full(D, -1, dtype=np.int32)
        d_map[pres_donors] = np.arange(n_pres, dtype=np.int32)
        R_bar = np.zeros((n_pres, G), dtype=np.float64)
        np.add.at(R_bar, d_map[d_m], R_m)
        R_bar /= n_sub[:, None]

        R_w = R_bar * sw[:, None]
        R_tilde = R_w - Q0 @ (Q0.T @ R_w)

        # Natural-scale strictly x_p-blind Wiener biological-signal filter:
        # Never divides by tiny within-donor variance (so sparse single-UMI genes stay silent!),
        # while downweighting flat technical-noise genes where donor variance <= within-donor sampling noise!
        d_local = d_map[d_m]
        within_dev = R_m - R_bar[d_local]
        df_within = max(float(len(idx_m) - n_pres), 1.0)
        s2_within = np.sum(within_dev * within_dev, axis=0) / df_within
        df_null_m = max(float(n_pres - r0), 1.0)
        v_tot = np.sum(R_tilde * R_tilde, axis=0) / df_null_m
        v_tech = s2_within * float(np.mean(w_sub / np.maximum(n_sub, 1.0)))
        w_wiener = np.clip(1.0 - v_tech / np.maximum(v_tot, 1e-12), 0.0, 1.0)
        R_filt = R_tilde * w_wiener[None, :] if float(np.sum(w_wiener)) > 1e-6 else R_tilde
        G_sub = R_filt @ R_filt.T
        G_sub = 0.5 * (G_sub + G_sub.T)
        grams[m][np.ix_(pres_donors, pres_donors)] = G_sub
        leaf_valid_donors[m, pres_donors] = True
        leaf_donor_w[m, pres_donors] = w_sub
        leaf_df_res[m] = df_m

        ss_cond = max(float(xp_unit @ G_sub @ xp_unit), 0.0)
        ss_err = max(float(np.trace(G_sub)) - ss_cond, 1e-12)
        leaf_obs_F[m] = (ss_cond / ss_err) * df_m
        beta_g = (xp_perp @ R_tilde) / xp_norm2
        leaf_shift_mag[m] = float(np.sqrt(np.mean(beta_g * beta_g)))

        proj_g = xp_unit @ R_tilde
        s2_g = np.maximum((np.sum(R_tilde * R_tilde, axis=0) - proj_g * proj_g) / max(df_m, 1.0), 1e-12)
        s2_post_g, _, _, df_tot_g = smyth_eb_shrink(s2_g, np.full(G, df_m, dtype=np.float64))
        t_g = proj_g / np.sqrt(np.maximum(s2_post_g, 1e-12))
        t2_g = t_g * t_g
        p_g_leaf = 2.0 * student_t.sf(np.abs(t_g), df=np.maximum(df_tot_g, 2.0))
        gene_leaf_pvals.append(p_g_leaf)
        better = t2_g > gene_max_t2
        gene_max_t2[better] = t2_g[better]
        gene_best_t[better] = t_g[better]
        gene_best_lfc[better] = beta_g[better]
        gene_best_df[better] = df_tot_g[better]

    # Exact fast calibration on O(D^2 M) donor Gram matrices
    rng = np.random.default_rng(seed + 10007)
    b_exact = count_exact_permutations(xp, batch_strata)
    use_perm = b_exact >= int(math.ceil(1.0 / max(alpha, 1e-4))) + 1
    B = int(n_draws)

    golden = 0.5 * (1.0 + math.sqrt(5.0))
    m_neg, m_pos, p_neg = -1.0 / golden, golden, golden / math.sqrt(5.0)

    perm_thresh = int(math.ceil(1.0 / max(alpha, 1e-4))) + 1
    if use_perm:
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
        B = len(plist)
        perm_mat = np.vstack(plist)
    # Always pre-generate Mammen multipliers for any localized leaf whose own present-donor permutation count < perm_thresh!
    xi_mat = np.where(rng.random((B, D)) < p_neg, m_neg, m_pos)

    null_F = np.zeros((B, M), dtype=np.float64)
    active_leaves = np.where(leaf_df_res >= 1.0)[0]
    for m in active_leaves:
        pres = leaf_valid_donors[m]
        sw = np.sqrt(leaf_donor_w[m, pres])
        X0_w = X0[pres] * sw[:, None]
        U0, s0, _ = np.linalg.svd(X0_w, full_matrices=False)
        r0 = int(np.sum(s0 > 1e-8 * max(float(s0[0]), 1e-12))) if len(s0) > 0 else 0
        Q0 = U0[:, :r0]
        G_sub = grams[m][np.ix_(pres, pres)]
        ss_tot = max(float(np.trace(G_sub)), 1e-12)
        df_m = leaf_df_res[m]

        # Check distinct permutations ON THE DONORS ACTUALLY PRESENT IN LEAF m!
        # Prevents localized small-donor leaves (e.g. single-species 6-sample leaves) from getting 10% identity clones!
        b_exact_m = count_exact_permutations(xp[pres], batch_strata[pres] if batch_strata is not None else None)
        use_perm_m = use_perm and (b_exact_m >= perm_thresh)

        if use_perm_m:
            Xp_b = perm_mat[:, pres] * sw[None, :]
            Xp_perp = Xp_b - (Xp_b @ Q0) @ Q0.T
            Xp_unit = Xp_perp / np.maximum(np.linalg.norm(Xp_perp, axis=1, keepdims=True), 1e-12)
            ss_cond_b = np.maximum(np.sum((Xp_unit @ G_sub) * Xp_unit, axis=1), 0.0)
            ss_err_b = np.maximum(ss_tot - ss_cond_b, 1e-12)
            null_F[:, m] = (ss_cond_b / ss_err_b) * df_m
        else:
            xp_w = xp[pres] * sw
            xp_perp = xp_w - Q0 @ (Q0.T @ xp_w)
            xp_unit = xp_perp / max(float(np.linalg.norm(xp_perp)), 1e-12)
            P_null = np.eye(len(sw)) - np.outer(xp_unit, xp_unit)
            G_null = 0.5 * (P_null @ G_sub @ P_null + (P_null @ G_sub @ P_null).T)
            Xi = xi_mat[:, pres]
            V = Xi * xp_unit[None, :]
            V = V - (V @ Q0) @ Q0.T
            tot_b = np.maximum(np.sum((Xi ** 2) * np.diag(G_null)[None, :], axis=1), 1e-12)
            V_unit = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
            ss_cond_b = np.maximum(np.sum((V_unit @ G_null) * V_unit, axis=1), 0.0)
            ss_err_b = np.maximum(tot_b - ss_cond_b, 1e-12)
            null_F[:, m] = (ss_cond_b / ss_err_b) * df_m

    leaf_pval = np.ones(M, dtype=np.float64)
    leaf_fdr = np.ones(M, dtype=np.float64)
    leaf_sig = np.zeros(M, dtype=bool)
    q_star = alpha

    if len(active_leaves) > 0:
        # Exact pivotal transformation across heterogeneous leaf df_m (e.g. single-species df=3 vs shared df=18):
        # Convert F(1, df_m) -> pivotal z-score = -log10(2 * t_{df_m}.sf(sqrt(F))) so all leaves share one exact null scale!
        df_act = np.maximum(leaf_df_res[active_leaves], 1.0)
        obs_piv = -np.log10(np.clip(2.0 * student_t.sf(np.sqrt(np.maximum(leaf_obs_F[active_leaves], 0.0)), df=df_act), 1e-300, 1.0))
        sub_n = -np.log10(np.clip(2.0 * student_t.sf(np.sqrt(np.maximum(null_F[:, active_leaves], 0.0)), df=df_act[None, :]), 1e-300, 1.0))

        Ms_act = len(active_leaves)
        pool = np.sort(sub_n.ravel())
        K_pool = len(pool)
        pos = np.searchsorted(pool, obs_piv, side="left")
        p_act = (1.0 + (K_pool - pos)) / (1.0 + K_pool)

        # Exponential tail splice on pivotal -log10(p) scale above empirical pool max (identical for obs & LOO null!)
        t_max_p = float(pool[-1])
        q95_emp = float(np.quantile(pool, 0.95))
        scale_z = max(q95_emp / (-math.log10(0.05)), 1.0)
        above = obs_piv > t_max_p
        if np.any(above):
            p_act[above] = (1.0 / (K_pool + 1.0)) * np.power(10.0, -(obs_piv[above] - t_max_p) / scale_z)
        leaf_pval[active_leaves] = p_act

        K_loo = max((B - 1) * Ms_act, 1)
        p_floor_loo = 1.0 / (K_loo + 1.0)
        row_max = np.max(sub_n, axis=1)
        top1_i = int(np.argmax(row_max))
        max_all = float(row_max[top1_i])
        max_2nd = float(np.partition(row_max, -2)[-2]) if B >= 2 else max_all

        pos_n = np.searchsorted(pool, sub_n, side="left")
        tot_ge = K_pool - pos_n
        null_p_act = np.ones((B, Ms_act), dtype=np.float64)
        for b in range(B):
            tb = sub_n[b]
            sb = np.sort(tb)
            self_ge = Ms_act - np.searchsorted(sb, tb, side="left")
            pb = (1.0 + np.maximum(tot_ge[b] - self_ge, 0)) / (1.0 + K_loo)
            tmax_loo = max_2nd if b == top1_i else max_all
            ab = tb > tmax_loo
            if np.any(ab):
                pb[ab] = p_floor_loo * np.power(10.0, -(tb[ab] - tmax_loo) / scale_z)
            null_p_act[b] = pb

        obs_q = weighted_bh_qvals(p_act)
        min_null_q = np.array([float(np.min(weighted_bh_qvals(null_p_act[b]))) for b in range(B)])
        k_max = int(math.floor(alpha * (B + 1) - 1.0))
        s_min = np.sort(min_null_q)
        if k_max < 0:
            q_star = 0.0
        elif k_max >= B:
            q_star = alpha
        else:
            q_star = min(alpha, max(0.0, float(np.nextafter(s_min[k_max], 0.0))))

        leaf_sig[active_leaves] = obs_q <= q_star
        leaf_fdr[active_leaves] = np.clip(obs_q * (alpha / q_star), 0.0, 1.0) if q_star > 1e-12 else np.ones_like(obs_q)

    leaf_score = -np.log10(np.clip(leaf_pval, 1e-300, 1.0))
    leaf_log_fdr = np.log(np.clip(leaf_fdr, 1e-300, 1.0))
    proj_mat = np.column_stack([leaf_score, leaf_log_fdr, leaf_shift_mag, leaf_sig.astype(np.float64)])
    cell_proj = project_leaf_values_streaming(Z, qm, proj_mat, device=device)
    cell_score = cell_proj[:, 0]
    cell_fdr = np.clip(np.exp(cell_proj[:, 1]), 0.0, 1.0)
    cell_shift_mag = cell_proj[:, 2]
    cell_sig = cell_fdr <= alpha

    if len(gene_leaf_pvals) > 0:
        P_mat = np.sort(np.vstack(gene_leaf_pvals), axis=0)
        L_act = P_mat.shape[0]
        ranks_l = np.arange(1, L_act + 1, dtype=np.float64)[:, None]
        gene_pval = np.clip(np.min(P_mat * (L_act / ranks_l), axis=0), 0.0, 1.0)
    else:
        gene_pval = np.ones(G, dtype=np.float64)
    gene_fdr = weighted_bh_qvals(gene_pval)

    return IntrinsicShiftResult(
        leaf_f_stat=leaf_obs_F,
        leaf_pval=leaf_pval,
        leaf_fdr=leaf_fdr,
        leaf_sig=leaf_sig,
        cell_score=cell_score,
        cell_fdr=cell_fdr,
        cell_sig=cell_sig,
        cell_shift_mag=cell_shift_mag,
        gene_lfc=gene_best_lfc,
        gene_tstat=gene_best_t,
        gene_pval=gene_pval,
        gene_fdr=gene_fdr,
        q_star=q_star,
    )
