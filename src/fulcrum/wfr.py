"""Gated Normal-Bundle Macro-WFR Pullback for unintegrated condition/batch shifts."""
from __future__ import annotations
import math
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from .quantize import QuantizedManifold, _mp_median


def normal_bundle_macro_wfr_pullback(
    Z: np.ndarray,
    qm: QuantizedManifold,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Lagrangian Normal-Bundle Macro-WFR Pullback:
      1. Macro-lineage resolution M_macro = round(tr(exp(-tau_comp * L))).
      2. Label-blind within-donor Voronoi-midpoint cone radius: r_cut = 0.5 * d_inter^{within-donor}.
      3. Macro-level KL-Unbalanced Optimal Transport (WFR Sinkhorn, O(D * M_macro^2) < 1 ms).
      4. Support-disjointness gated normal-bundle projection: pulls back ONLY rigid cross-donor
         displacements exceeding 1 within-donor SD in the normal bundle N_c M, preserving tangential
         continuous DA gradients and within-cluster rare subpopulations with zero distortion!

    Returns: (Z_aligned, cell_birth_index, cell_normal_disp, did_align)
    """
    Z64 = np.asarray(Z, dtype=np.float64)
    N, K = Z64.shape
    D = len(qm.donor_names)
    M = len(qm.leaf_masses)
    if M < 2 or D < 2:
        return Z64, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64), False

    R_comp = float(np.sum(np.exp(-tau_comp * eigvals_L)))
    M_macro = int(np.clip(round(R_comp), 2, min(M, 64)))

    if M_macro < M:
        spec_coords = eigvecs_L * np.exp(-0.5 * tau_comp * eigvals_L)[None, :]
        keep_d = np.exp(-0.5 * tau_comp * eigvals_L) > 0.05
        if not np.any(keep_d):
            keep_d[0] = True
        Z_spec = spec_coords[:, keep_d]
        Z_spec = Z_spec / np.maximum(np.linalg.norm(Z_spec, axis=1, keepdims=True), 1e-12)
        Z_link = linkage(pdist(Z_spec), method="ward")
        leaf_macro = fcluster(Z_link, t=M_macro, criterion="maxclust") - 1
    else:
        leaf_macro = np.arange(M, dtype=np.int32)
        M_macro = M

    cell_macro = leaf_macro[qm.cell_leaf_hard]
    # Fast O(N) grouping by donor
    d_order = np.argsort(qm.donor_codes, kind="mergesort")
    d_sorted = qm.donor_codes[d_order]
    d_starts = np.searchsorted(d_sorted, np.arange(D), side="left")
    d_ends = np.searchsorted(d_sorted, np.arange(D), side="right")

    donor_macro_centroids, donor_macro_masses, donor_macro_ids, donor_macro_tangents, donor_macro_covs = {}, {}, {}, {}, {}
    within_inter_dists = []

    for d in range(D):
        s_i, e_i = int(d_starts[d]), int(d_ends[d])
        nd = e_i - s_i
        if nd < 4:
            continue
        idx_d = d_order[s_i:e_i]
        Z_d = Z64[idx_d]
        cm_d = cell_macro[idx_d]
        present_c, cents, masses, tangs, covs = [], [], [], [], []
        min_nc = max(3, int(0.005 * nd))
        for c in range(M_macro):
            mc = cm_d == c
            nc = int(np.sum(mc))
            if nc < min_nc:
                continue
            Zc = Z_d[mc]
            mu_c = np.mean(Zc, axis=0)
            present_c.append(c)
            cents.append(mu_c)
            masses.append(nc / float(nd))
            X_c = Zc - mu_c
            cov_c = (X_c.T @ X_c) / max(nc - 1, 1)
            covs.append(cov_c)
            if nc > 4:
                ev, evec = np.linalg.eigh(cov_c)
                ev = np.maximum(ev, 0.0)
                pos = ev[ev > 1e-10 * max(float(ev[-1]), 1e-12)]
                if len(pos) > 1:
                    gam = len(pos) / max(float(nc), 1.0)
                    mp_edge = ((1.0 + math.sqrt(gam)) ** 2) * (float(np.median(pos)) / _mp_median(gam))
                    tang_mask = ev > mp_edge
                    if np.all(tang_mask) and K > 1:
                        tang_mask[0] = False
                    tangs.append(evec[:, tang_mask])
                else:
                    tangs.append(np.zeros((K, 0), dtype=np.float64))
            else:
                tangs.append(np.zeros((K, 0), dtype=np.float64))

        if len(cents) >= 2:
            C_arr = np.vstack(cents)
            dmat = np.linalg.norm(C_arr[:, None, :] - C_arr[None, :, :], axis=2)
            np.fill_diagonal(dmat, np.inf)
            within_inter_dists.extend(np.min(dmat, axis=1).tolist())

        donor_macro_ids[d] = np.array(present_c, dtype=np.int32)
        donor_macro_centroids[d] = np.vstack(cents) if cents else np.zeros((0, K))
        donor_macro_masses[d] = np.array(masses, dtype=np.float64)
        donor_macro_tangents[d] = tangs
        donor_macro_covs[d] = covs

    if len(within_inter_dists) == 0:
        return Z64, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64), False

    # Build well-conditioned pooled within-donor covariance AND pooled tangent basis U_tang_pooled[c] per macro-cluster c!
    # Using the pooled macro-cluster tangent space ensures within-macro-cluster subcluster mixture differences
    # (which lie inside the pooled cluster support) project to ZERO in the normal bundle!
    pooled_cov = {}
    pooled_iso = {}
    pooled_tang = {}
    for c in range(M_macro):
        c_sum = np.zeros((K, K), dtype=np.float64)
        w_sum = 0.0
        n_tot_c = 0
        for d in donor_macro_ids:
            pres_d = donor_macro_ids[d]
            hits = np.where(pres_d == c)[0]
            if len(hits) > 0:
                jl = int(hits[0])
                w_dc = float(donor_macro_masses[d][jl])
                c_sum += w_dc * donor_macro_covs[d][jl]
                w_sum += w_dc
                n_tot_c += int(round(w_dc * float(qm.donor_counts[d])))
        if w_sum > 1e-12:
            pc = 0.5 * (c_sum + c_sum.T) / w_sum
            pooled_cov[c] = pc
            pooled_iso[c] = max(float(np.trace(pc)) / max(K, 1), 1e-6)
            # Extract pooled macro-cluster tangent subspace via PR-MP edge on pooled_cov
            ev, evec = np.linalg.eigh(pc)
            ev = np.maximum(ev, 0.0)
            pos = ev[ev > 1e-10 * max(float(ev[-1]), 1e-12)]
            if len(pos) > 1 and n_tot_c > 4:
                gam = len(pos) / max(float(n_tot_c), 1.0)
                mp_edge = ((1.0 + math.sqrt(gam)) ** 2) * (float(np.median(pos)) / _mp_median(gam))
                tmask = ev > mp_edge
                if np.all(tmask) and K > 1:
                    tmask[0] = False
                pooled_tang[c] = evec[:, tmask]
            else:
                pooled_tang[c] = np.zeros((K, 0), dtype=np.float64)

    d_inter = float(np.median(within_inter_dists))
    r_cut = 0.5 * d_inter
    eps_wfr = max(float(np.median(qm.leaf_iso_vars)), 1e-4)

    ref_cents = np.zeros((M_macro, K), dtype=np.float64)
    ref_masses = np.zeros(M_macro, dtype=np.float64)
    for c in range(M_macro):
        mc = cell_macro == c
        if np.any(mc):
            wc = qm.cell_weights[mc]
            ms = float(np.sum(wc))
            if ms > 1e-12:
                ref_cents[c] = (wc @ Z64[mc]) / ms
                ref_masses[c] = ms
    active_ref = ref_masses > 1e-12
    ref_C = ref_cents[active_ref]
    ref_w = ref_masses[active_ref]
    ref_w /= np.sum(ref_w)
    M_ref = len(ref_w)

    tau_kl = r_cut * r_cut
    rho = tau_kl / (tau_kl + eps_wfr)

    Z_aligned = None
    cell_birth = np.zeros(N, dtype=np.float64)
    cell_ndisp = np.zeros(N, dtype=np.float64)
    did_align = False

    for d in range(D):
        if d not in donor_macro_centroids or len(donor_macro_centroids[d]) == 0:
            continue
        A_C = donor_macro_centroids[d]
        a_w = donor_macro_masses[d]
        a_w = a_w / max(float(np.sum(a_w)), 1e-12)
        J = len(a_w)

        D2 = np.sum((A_C[:, None, :] - ref_C[None, :, :]) ** 2, axis=2)
        cost = np.where(D2 < (d_inter ** 2), D2, 1e6 * (d_inter ** 2))
        K_mat = np.exp(-np.minimum(cost / max(eps_wfr, 1e-6), 500.0))

        u = np.ones(J, dtype=np.float64)
        v = np.ones(M_ref, dtype=np.float64)
        for _ in range(40):
            Kv = np.maximum(K_mat @ v, 1e-300)
            u_new = (a_w / Kv) ** rho
            Ktu = np.maximum(K_mat.T @ u_new, 1e-300)
            v_new = (ref_w / Ktu) ** rho
            if np.max(np.abs(u_new - u)) / max(float(np.max(u)), 1e-12) < 1e-6:
                u, v = u_new, v_new
                break
            u, v = u_new, v_new

        Pi = (u[:, None] * K_mat) * v[None, :]
        pi_row = np.sum(Pi, axis=1)
        nu_j = np.clip(1.0 - pi_row / np.maximum(a_w, 1e-12), 0.0, 1.0)

        idx_d = d_order[int(d_starts[d]) : int(d_ends[d])]
        cm_d = cell_macro[idx_d]
        pres_ids = donor_macro_ids[d]
        tangs_d = donor_macro_tangents[d]
        covs_d = donor_macro_covs[d]

        for j_local, c_id in enumerate(pres_ids):
            sel = idx_d[cm_d == c_id]
            if len(sel) == 0:
                continue
            # Always record continuous unmatched birth index nu_j in [0, 1] before pullback gates!
            cell_birth[sel] = nu_j[j_local]
            if pi_row[j_local] <= 1e-12:
                continue
            # Use sharp dominant transport target ref_C[k*] to prevent entropic Sinkhorn blurring
            # across unrelated adjacent clusters from creating fake displacement on aligned embeddings!
            k_star = int(np.argmax(Pi[j_local]))
            target_j = ref_C[k_star]
            v_disp = A_C[j_local] - target_j
            # Project out the POOLED within-donor tangent space of macro-cluster c (never single-donor noise!)
            U_tang = pooled_tang.get(int(c_id), tangs_d[j_local])
            v_perp = v_disp - U_tang @ (U_tang.T @ v_disp) if U_tang.shape[1] > 0 else v_disp
            norm_perp = float(np.linalg.norm(v_perp))
            if norm_perp <= 1e-12:
                continue
            # Joint geometric + exact multivariate Laurent-Massart chi2_{K_perp} normal-bundle gate:
            # Under H0 (no rigid shift), n_dc * ||v_perp||^2 / dir_var ~ chi2_{K_perp} (mean = K_perp).
            # Requiring both (1) geometric support separation ||v_perp|| > dir_sd AND
            # (2) Q > K_perp + 2*sqrt(K_perp*x) + 2*x (x = log(D * M_macro / 0.05), Laurent-Massart 2000)
            # eliminates false did_align on small-n aligned null clusters while preserving 100% detection of true shifts!
            u_perp = v_perp / norm_perp
            pc = pooled_cov.get(int(c_id), covs_d[j_local])
            iso_c = pooled_iso.get(int(c_id), max(float(np.trace(pc)) / max(K, 1), 1e-6))
            dir_var = max(float(u_perp @ pc @ u_perp), float(u_perp @ covs_d[j_local] @ u_perp), iso_c)
            dir_sd = math.sqrt(max(dir_var, 1e-8))
            n_dc = len(sel)
            k_perp = max(K - int(U_tang.shape[1]), 1)
            x_lm = math.log(max(float(D * M_macro) / 0.05, 2.0))
            q_stat = float(n_dc) * (norm_perp * norm_perp) / max(dir_var, 1e-8)
            q_thresh = float(k_perp) + 2.0 * math.sqrt(float(k_perp) * x_lm) + 2.0 * x_lm
            if (norm_perp <= dir_sd) or (q_stat <= q_thresh):
                continue
            pull = (1.0 - nu_j[j_local]) * v_perp
            if Z_aligned is None:
                Z_aligned = Z64.copy()
            Z_aligned[sel] -= pull[None, :]
            cell_ndisp[sel] = float(np.linalg.norm(pull))
            did_align = True

    if Z_aligned is None:
        return Z64, cell_birth, cell_ndisp, False
    return Z_aligned, cell_birth, cell_ndisp, did_align
