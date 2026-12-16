"""Smooth Continuous Normal-Bundle Macro-WFR Pullback with James-Stein Empirical-Bayes Shrinkage."""
from __future__ import annotations
import math
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from .quantize import QuantizedManifold


def normal_bundle_macro_wfr_pullback(
    Z: np.ndarray,
    qm: QuantizedManifold,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth, continuous Lagrangian Normal-Bundle Macro-WFR Pullback:
      1. Macro-lineage partition at effective spectral rank M_macro = round(tr(exp(-tau_comp * L))).
      2. Pure smooth KL-Unbalanced Optimal Transport (WFR Sinkhorn) with marginal penalty
         tau_kl = (0.5 * d_inter)^2 and entropic scale eps = median(leaf_iso_vars) — zero hard cost cliffs.
      3. Exact smooth barycentric displacement v_disp = A_{d,c} - (Pi_j @ ref_C) / sum(Pi_j),
         softly projected onto the normal bundle via continuous spectral ridge filter
         w_norm(lam_k) = 1 / (1 + max(lam_k / lam_med - 1, 0)) (zero hard eigenvalue cutoffs!).
      4. Smooth positive-part James-Stein Empirical-Bayes shrinkage weight:
           w_WFR = (1 - nu_{d,c}) * max(0, 1 - (K_eff * dir_var / n_{d,c}) / ||v_perp||^2) * (1 - exp(-||v_perp||^2 / (2 * dir_var)))
         applied continuously to all donors (zero binary threshold or double-veto cliff).

    Returns: (Z_aligned, cell_birth_index, cell_normal_disp)
    """
    N, K = Z.shape
    D = len(qm.donor_names)
    M = len(qm.leaf_masses)
    if M < 2 or D < 2:
        return Z, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    R_comp = float(np.sum(np.exp(-tau_comp * eigvals_L)))
    M_macro = int(np.clip(round(R_comp), 2, M))

    if M_macro < M:
        Z_spec = eigvecs_L * np.exp(-0.5 * tau_comp * eigvals_L)[None, :]
        Z_spec = Z_spec / np.maximum(np.linalg.norm(Z_spec, axis=1, keepdims=True), 1e-12)
        Z_link = linkage(pdist(Z_spec), method="ward")
        leaf_macro = fcluster(Z_link, t=M_macro, criterion="maxclust") - 1
    else:
        leaf_macro = np.arange(M, dtype=np.int32)
        M_macro = M

    cell_macro = leaf_macro[qm.cell_leaf_hard]
    d_order = np.argsort(qm.donor_codes, kind="mergesort")
    d_sorted = qm.donor_codes[d_order]
    d_starts = np.searchsorted(d_sorted, np.arange(D), side="left")
    d_ends = np.searchsorted(d_sorted, np.arange(D), side="right")

    donor_cents: dict[int, np.ndarray] = {}
    donor_masses: dict[int, np.ndarray] = {}
    donor_ids: dict[int, np.ndarray] = {}
    donor_counts_mc: dict[int, np.ndarray] = {}
    within_inter_dists: list[float] = []
    ref_c_sum = np.zeros((M_macro, K), dtype=np.float64)
    ref_m_sum = np.zeros(M_macro, dtype=np.float64)
    c_sums = [np.zeros((K, K), dtype=np.float64) for _ in range(M_macro)]
    w_sums = np.zeros(M_macro, dtype=np.float64)

    for d in range(D):
        s_i, e_i = int(d_starts[d]), int(d_ends[d])
        nd = e_i - s_i
        if nd == 0:
            continue
        idx_d = d_order[s_i:e_i]
        cm_d = cell_macro[idx_d]
        counts_c = np.bincount(cm_d, minlength=M_macro)
        nz_c = np.where(counts_c > 0)[0]
        if len(nz_c) == 0:
            continue

        ord_c = np.argsort(cm_d, kind="mergesort")
        cm_s = cm_d[ord_c]
        idx_s = idx_d[ord_c]
        c_starts = np.searchsorted(cm_s, nz_c, side="left")
        c_ends = np.searchsorted(cm_s, nz_c, side="right")

        w_cell = 1.0 / (float(D) * float(nd))
        present_c, cents, masses, ncs = [], [], [], []
        for k_idx, c in enumerate(nz_c):
            cs, ce = int(c_starts[k_idx]), int(c_ends[k_idx])
            nc = ce - cs
            Zc = np.asarray(Z[idx_s[cs:ce]], dtype=np.float64)
            s_z = np.sum(Zc, axis=0)
            ci = int(c)
            ref_c_sum[ci] += w_cell * s_z
            ref_m_sum[ci] += w_cell * float(nc)
            mu_c = s_z / float(nc)
            w_dc = float(nc) / float(nd)
            if nc >= 2:
                Xc = Zc - mu_c
                c_sums[ci] += w_dc * ((Xc.T @ Xc) / float(nc - 1))
                w_sums[ci] += w_dc
            present_c.append(ci)
            cents.append(mu_c)
            masses.append(w_dc)
            ncs.append(nc)

        if len(cents) >= 2:
            dists = pdist(np.vstack(cents))
            within_inter_dists.extend(dists[dists > 1e-8].tolist())
        donor_cents[d] = np.vstack(cents)
        donor_masses[d] = np.array(masses, dtype=np.float64)
        donor_ids[d] = np.array(present_c, dtype=np.int32)
        donor_counts_mc[d] = np.array(ncs, dtype=np.int64)

    if len(within_inter_dists) == 0:
        return Z, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    # Pooled within-donor covariance & continuous spectral normal-bundle filter P_perp[c]
    pooled_cov: dict[int, np.ndarray] = {}
    normal_proj: dict[int, tuple[np.ndarray, float]] = {}
    global_iso = max(float(np.median(qm.leaf_iso_vars)), 1e-12)
    for c in range(M_macro):
        if float(w_sums[c]) > 1e-12:
            pc = 0.5 * (c_sums[c] + c_sums[c].T) / float(w_sums[c])
        else:
            pc = global_iso * np.eye(K, dtype=np.float64)
        pooled_cov[c] = pc
        ev, evec = np.linalg.eigh(pc)
        ev = np.maximum(ev, 0.0)
        lam_med = max(float(np.median(ev)), global_iso * 1e-6)
        # Smooth continuous normal-bundle weight: 1 on bulk directions (lam <= lam_med), smoothly decaying as lam_med / lam on tangent axes
        w_n = 1.0 / (1.0 + np.maximum(ev / lam_med - 1.0, 0.0))
        P_n = (evec * w_n[None, :]) @ evec.T
        k_eff = max(float(np.sum(w_n * w_n)), 1.0)
        normal_proj[c] = (P_n, k_eff)

    d_inter = float(np.median(within_inter_dists))
    r_cut = 0.5 * d_inter
    eps_wfr = max(global_iso, 1e-12)

    active_ref = ref_m_sum > 1e-12
    ref_C = ref_c_sum[active_ref] / ref_m_sum[active_ref][:, None]
    ref_w = ref_m_sum[active_ref]
    ref_w = ref_w / np.sum(ref_w)
    M_ref = len(ref_w)

    tau_kl = r_cut * r_cut
    rho = tau_kl / (tau_kl + eps_wfr)

    Z_aligned = np.array(Z, dtype=np.float64, copy=True)
    cell_birth = np.zeros(N, dtype=np.float64)
    cell_ndisp = np.zeros(N, dtype=np.float64)

    for d in range(D):
        if d not in donor_cents or len(donor_cents[d]) == 0:
            continue
        A_C = donor_cents[d]
        a_w = donor_masses[d]
        a_w = a_w / max(float(np.sum(a_w)), 1e-12)
        J = len(a_w)

        # Pure smooth KL-UOT (WFR) Gibbs kernel: zero hard 1e6 cost cliff!
        D2 = np.sum((A_C[:, None, :] - ref_C[None, :, :]) ** 2, axis=2)
        K_mat = np.exp(-np.minimum(D2 / eps_wfr, 500.0))

        u = np.ones(J, dtype=np.float64)
        v = np.ones(M_ref, dtype=np.float64)
        for _ in range(80):
            Kv = np.maximum(K_mat @ v, 1e-300)
            u_new = (a_w / Kv) ** rho
            Ktu = np.maximum(K_mat.T @ u_new, 1e-300)
            v_new = (ref_w / Ktu) ** rho
            if np.max(np.abs(u_new - u)) / max(float(np.max(u)), 1e-12) < 1e-7:
                u, v = u_new, v_new
                break
            u, v = u_new, v_new

        Pi = (u[:, None] * K_mat) * v[None, :]
        pi_row = np.sum(Pi, axis=1)
        nu_j = np.clip(1.0 - pi_row / np.maximum(a_w, 1e-12), 0.0, 1.0)

        idx_d = d_order[int(d_starts[d]) : int(d_ends[d])]
        cm_d = cell_macro[idx_d]
        pres_ids = donor_ids[d]
        ncs_d = donor_counts_mc[d]

        ord_c = np.argsort(cm_d, kind="mergesort")
        cm_s = cm_d[ord_c]
        idx_s = idx_d[ord_c]
        c_starts = np.searchsorted(cm_s, pres_ids, side="left")
        c_ends = np.searchsorted(cm_s, pres_ids, side="right")

        for j_local, c_id in enumerate(pres_ids):
            sel = idx_s[int(c_starts[j_local]) : int(c_ends[j_local])]
            if len(sel) == 0:
                continue
            cell_birth[sel] = nu_j[j_local]
            if pi_row[j_local] <= 1e-30:
                continue
            # Exact smooth continuous WFR barycentric target (zero hard argmax discontinuity!)
            target_j = (Pi[j_local] @ ref_C) / pi_row[j_local]
            v_disp = A_C[j_local] - target_j
            P_n, k_eff = normal_proj[int(c_id)]
            v_perp = P_n @ v_disp
            norm2_perp = float(np.dot(v_perp, v_perp))
            if norm2_perp <= 1e-18:
                continue
            u_perp = v_perp / math.sqrt(norm2_perp)
            dir_var = max(float(u_perp @ pooled_cov[int(c_id)] @ u_perp), global_iso * 1e-6)
            # Smooth positive-part James-Stein Empirical-Bayes shrinkage weight (zero binary gate!)
            noise_var = (k_eff * dir_var) / max(float(ncs_d[j_local]), 1.0)
            # Smooth product of James-Stein statistical shrinkage and Gaussian support non-overlap (1 - exp(-d^2 / (2*sigma^2))):
            # Preserves overlapping within-lineage subtype composition shifts while smoothly pulling back disjoint rigid shifts!
            non_overlap = 1.0 - math.exp(-0.5 * norm2_perp / max(dir_var, 1e-12))
            w_js = (1.0 - float(nu_j[j_local])) * max(0.0, 1.0 - noise_var / norm2_perp) * non_overlap
            if w_js > 0.0:
                pull = w_js * v_perp
                Z_aligned[sel] -= pull[None, :]
                cell_ndisp[sel] = float(np.linalg.norm(pull))

    return Z_aligned, cell_birth, cell_ndisp
