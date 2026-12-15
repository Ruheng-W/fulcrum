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
        if n_pres <= P_dim + 1 or np.linalg.matrix_rank(X[present]) < P_dim:
            continue

        Z_m = np.asarray(Z[idx_m], dtype=np.float64)
        Y_m = Y[idx_m].toarray().astype(np.float64) if is_sparse else np.asarray(Y[idx_m], dtype=np.float64)
        R_m = _gcv_ridge_residualize_leaf(Z_m, Y_m)

        pres_donors = np.where(present)[0]
        d_map = np.full(D, -1, dtype=np.int32)
        d_map[pres_donors] = np.arange(n_pres, dtype=np.int32)
        R_bar = np.zeros((n_pres, G), dtype=np.float64)
        np.add.at(R_bar, d_map[d_m], R_m)
        n_sub = d_counts[pres_donors]
        R_bar /= n_sub[:, None]

        n_med = max(float(np.median(n_sub)), 1.0)
        w_sub = n_sub / (n_sub + n_med)
        w_sub /= np.mean(w_sub)
        sw = np.sqrt(w_sub)

        X0_w = X0[pres_donors] * sw[:, None]
        xp_w = xp[pres_donors] * sw
        R_w = R_bar * sw[:, None]
        Q0, _ = np.linalg.qr(X0_w, mode="reduced")
        R_tilde = R_w - Q0 @ (Q0.T @ R_w)
        xp_perp = xp_w - Q0 @ (Q0.T @ xp_w)
        xp_norm2 = float(np.dot(xp_perp, xp_perp))
        if xp_norm2 <= 1e-10:
            continue
        xp_unit = xp_perp / math.sqrt(xp_norm2)

        G_sub = R_tilde @ R_tilde.T
        G_sub = 0.5 * (G_sub + G_sub.T)
        grams[m][np.ix_(pres_donors, pres_donors)] = G_sub
        leaf_valid_donors[m, pres_donors] = True
        leaf_donor_w[m, pres_donors] = w_sub

        df_m = float(n_pres - P_dim)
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
            key = tuple(np.round(xb - np.mean(xb), 6))
            if key in seen_c:
                continue
            seen_c.add(key)
            plist.append(xb)
        B = len(plist)
        perm_mat = np.vstack(plist)
    else:
        xi_mat = np.where(rng.random((B, D)) < p_neg, m_neg, m_pos)

    null_F = np.zeros((B, M), dtype=np.float64)
    active_leaves = np.where(leaf_df_res >= 1.0)[0]
    for m in active_leaves:
        pres = leaf_valid_donors[m]
        sw = np.sqrt(leaf_donor_w[m, pres])
        X0_w = X0[pres] * sw[:, None]
        Q0, _ = np.linalg.qr(X0_w, mode="reduced")
        G_sub = grams[m][np.ix_(pres, pres)]
        ss_tot = max(float(np.trace(G_sub)), 1e-12)
        df_m = leaf_df_res[m]

        if use_perm:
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
        sub_n = null_F[:, active_leaves]
        Ms_act = len(active_leaves)
        pool = np.sort(sub_n.ravel())
        K_pool = len(pool)
        obs_act = leaf_obs_F[active_leaves]
        pos = np.searchsorted(pool, obs_act, side="left")
        p_act = (1.0 + (K_pool - pos)) / (1.0 + K_pool)
        t_max_p = float(pool[-1])
        q95_emp = float(np.quantile(pool, 0.95))
        df_med = max(float(np.median(leaf_df_res[active_leaves])), 2.0)
        q95_th = float(student_t.ppf(0.975, df=df_med) ** 2)
        scale_f = max(q95_emp / max(q95_th, 1e-6), 1.0)
        above = obs_act > t_max_p
        if np.any(above):
            p_th_obs = 2.0 * student_t.sf(np.sqrt(obs_act[above] / scale_f), df=df_med)
            p_th_max = 2.0 * student_t.sf(np.sqrt(t_max_p / scale_f), df=df_med)
            p_act[above] = (1.0 / (K_pool + 1.0)) * np.clip(p_th_obs / max(p_th_max, 1e-300), 1e-300, 1.0)
        leaf_pval[active_leaves] = p_act

        K_loo = max((B - 1) * Ms_act, 1)
        pos_n = np.searchsorted(pool, sub_n, side="left")
        tot_ge = K_pool - pos_n
        null_p_act = np.ones((B, Ms_act), dtype=np.float64)
        for b in range(B):
            tb = sub_n[b]
            sb = np.sort(tb)
            self_ge = Ms_act - np.searchsorted(sb, tb, side="left")
            null_p_act[b] = (1.0 + np.maximum(tot_ge[b] - self_ge, 0)) / (1.0 + K_loo)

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
    proj_mat = np.column_stack([leaf_score, leaf_fdr, leaf_shift_mag])
    cell_proj = project_leaf_values_streaming(Z, qm, proj_mat, device=device)
    cell_score = cell_proj[:, 0]
    cell_fdr = cell_proj[:, 1]
    cell_shift_mag = cell_proj[:, 2]
    cell_sig = cell_fdr <= alpha

    n_act = max(len(active_leaves), 1)
    gene_p_raw = 2.0 * student_t.sf(np.abs(gene_best_t), df=np.maximum(gene_best_df, 2.0))
    gene_pval = np.minimum(gene_p_raw * n_act, 1.0)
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
