"""Smooth Global Leave-One-Sample-Out Macro-WFR Pullback with Exact Trace James-Stein Shrinkage (CPU/CUDA)."""
from __future__ import annotations
import math
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from .quantize import QuantizedManifold, _resolve_torch_device


def _collect_stats_cuda(Z32: np.ndarray, donor_codes: np.ndarray, cell_macro: np.ndarray, D: int, M_macro: int, torch_dev):
    """Exact GPU scatter_add for (D, M_macro) counts, sums, and within-donor macro trace variances."""
    import torch
    N, K = Z32.shape
    DM = D * M_macro
    counts = torch.zeros(DM, dtype=torch.int64, device=torch_dev)
    sums = torch.zeros((DM, K), dtype=torch.float64, device=torch_dev)
    chunk = 262144
    with torch.no_grad():
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            Zc = torch.as_tensor(Z32[s:e], dtype=torch.float64, device=torch_dev)
            dc = torch.as_tensor(donor_codes[s:e], dtype=torch.long, device=torch_dev)
            mc = torch.as_tensor(cell_macro[s:e], dtype=torch.long, device=torch_dev)
            gid = dc * M_macro + mc
            counts.scatter_add_(0, gid, torch.ones_like(gid, dtype=torch.int64))
            sums.index_add_(0, gid, Zc)

        means = sums / torch.clamp(counts.unsqueeze(1).to(torch.float64), min=1.0)
        donor_tot = counts.view(D, M_macro).sum(dim=1, keepdim=True).clamp(min=1).to(torch.float64)
        w_dm = (counts.view(D, M_macro).to(torch.float64) / donor_tot) / torch.clamp(counts.view(D, M_macro).to(torch.float64) - 1.0, min=1.0)
        w_dm = torch.where(counts.view(D, M_macro) >= 2, w_dm, torch.zeros_like(w_dm)).view(DM)

        # We only need tr(Sigma_c) = sum_i w_i ||z_i - mu||^2 (O(N K), ZERO K x K matrix!)
        tr_sums = torch.zeros(M_macro, dtype=torch.float64, device=torch_dev)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            Zc = torch.as_tensor(Z32[s:e], dtype=torch.float64, device=torch_dev)
            dc = torch.as_tensor(donor_codes[s:e], dtype=torch.long, device=torch_dev)
            mc = torch.as_tensor(cell_macro[s:e], dtype=torch.long, device=torch_dev)
            gid = dc * M_macro + mc
            Xc = Zc - means[gid]
            r2 = torch.sum(Xc * Xc, dim=1) * w_dm[gid]
            tr_sums.scatter_add_(0, mc, r2)

    return counts.view(D, M_macro).cpu().numpy(), sums.view(D, M_macro, K).cpu().numpy(), tr_sums.cpu().numpy()


def normal_bundle_macro_wfr_pullback(
    Z: np.ndarray,
    qm: QuantizedManifold,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    batch_strata: np.ndarray | None = None,
    sample_blocks: np.ndarray | None = None,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth Global Leave-One-Sample-Out Macro-WFR Pullback:
      - Aligns each sample d against the leave-one-sample-out barycenter ref_C^{(-d)} across all
        other samples via converged log-domain KL-UOT Sinkhorn (aligning both nuisance batch effects
        and condition-induced embedding shifts while leaving distant species / de novo births unmatched).
      - Applies exact multivariate positive-part James-Stein shrinkage:
          w_JS = (1 - nu_j) * max(0, 1 - (loo_scale * tr(Sigma_c) / n_dc) / ||v_disp||^2)
      - Pure GPU scatter_add for O(N K) 10M-cell throughput (exact same math!).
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
    Z32 = np.asarray(Z, dtype=np.float32)
    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None

    if torch_dev is not None:
        dm_counts, dm_sums, tr_sums = _collect_stats_cuda(Z32, qm.donor_codes, cell_macro, D, M_macro, torch_dev)
    else:
        dm_counts = np.zeros((D, M_macro), dtype=np.int64)
        dm_sums = np.zeros((D, M_macro, K), dtype=np.float64)
        tr_sums = np.zeros(M_macro, dtype=np.float64)
        d_order = np.argsort(qm.donor_codes, kind="mergesort")
        d_sorted = qm.donor_codes[d_order]
        d_starts = np.searchsorted(d_sorted, np.arange(D), side="left")
        d_ends = np.searchsorted(d_sorted, np.arange(D), side="right")
        for d in range(D):
            s_i, e_i = int(d_starts[d]), int(d_ends[d])
            nd = e_i - s_i
            if nd == 0:
                continue
            idx_d = d_order[s_i:e_i]
            cm_d = cell_macro[idx_d]
            counts_c = np.bincount(cm_d, minlength=M_macro)
            nz_c = np.where(counts_c > 0)[0]
            ord_c = np.argsort(cm_d, kind="mergesort")
            cm_s = cm_d[ord_c]
            idx_s = idx_d[ord_c]
            c_starts = np.searchsorted(cm_s, nz_c, side="left")
            c_ends = np.searchsorted(cm_s, nz_c, side="right")
            for k_idx, c in enumerate(nz_c):
                cs, ce = int(c_starts[k_idx]), int(c_ends[k_idx])
                nc = ce - cs
                Zc = Z[idx_s[cs:ce]].astype(np.float64, copy=False)
                s_z = np.sum(Zc, axis=0)
                ci = int(c)
                dm_counts[d, ci] = nc
                dm_sums[d, ci] = s_z
                if nc >= 2:
                    mu_c = s_z / float(nc)
                    Xc = Zc - mu_c
                    tr_sums[ci] += (float(nc) / float(nd)) * (float(np.sum(Xc * Xc)) / float(nc - 1))

    donor_totals = np.maximum(np.sum(dm_counts, axis=1), 1).astype(np.float64)
    w_sums = np.sum(np.where(dm_counts >= 2, dm_counts / donor_totals[:, None], 0.0), axis=0)

    donor_cents: dict[int, np.ndarray] = {}
    donor_masses: dict[int, np.ndarray] = {}
    donor_ids: dict[int, np.ndarray] = {}
    donor_counts_mc: dict[int, np.ndarray] = {}
    within_inter_dists: list[float] = []

    for d in range(D):
        nz_c = np.where(dm_counts[d] > 0)[0]
        if len(nz_c) == 0:
            continue
        ncs = dm_counts[d, nz_c]
        cents = dm_sums[d, nz_c] / ncs[:, None].astype(np.float64)
        masses = ncs.astype(np.float64) / donor_totals[d]
        if len(nz_c) >= 2:
            dists = pdist(cents)
            within_inter_dists.extend(dists[dists > 1e-8].tolist())
        donor_cents[d] = cents
        donor_masses[d] = masses
        donor_ids[d] = nz_c.astype(np.int32)
        donor_counts_mc[d] = ncs

    if len(within_inter_dists) == 0:
        return Z, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    global_iso = max(float(np.median(qm.leaf_iso_vars)), 1e-12)
    pooled_tr = np.where(w_sums > 1e-12, tr_sums / np.maximum(w_sums, 1e-12), K * global_iso)

    d_inter = float(np.median(within_inter_dists))
    r_cut = 0.5 * d_inter
    tau_kl = r_cut * r_cut
    eps_wfr = max(global_iso, 0.05 * tau_kl, 1e-12)
    rho = tau_kl / (tau_kl + eps_wfr)

    # O(D) precomputed global, per-stratum, and per-block totals for Leave-One-Sample-Out / Leave-One-Block-Out
    # barycenters ref_C^{(-d)}[s] (eliminates O(D^2) stratum re-summation at D=2,000..5,000!).
    w_d_norm = 1.0 / donor_totals
    dm_sums_w = dm_sums * w_d_norm[:, None, None]
    dm_cnts_w = dm_counts * w_d_norm[:, None]
    tot_c_sum = np.sum(dm_sums_w, axis=0)
    tot_m_sum = np.sum(dm_cnts_w, axis=0)

    blk_ids = np.arange(D, dtype=np.int64) if sample_blocks is None else np.asarray(sample_blocks)
    uniq_blks, blk_inv = np.unique(blk_ids, return_inverse=True)
    n_blks = len(uniq_blks)
    blk_c_sum = np.zeros((n_blks, M_macro, K), dtype=np.float64)
    blk_m_sum = np.zeros((n_blks, M_macro), dtype=np.float64)
    blk_size = np.bincount(blk_inv, minlength=n_blks)
    np.add.at(blk_c_sum, blk_inv, dm_sums_w)
    np.add.at(blk_m_sum, blk_inv, dm_cnts_w)

    stratum_totals: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    stratum_blk_totals: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]] = {}
    if batch_strata is not None:
        for s_val in np.unique(batch_strata):
            si = int(s_val)
            d_in_s = np.where(batch_strata == s_val)[0]
            s_blks = np.unique(blk_inv[d_in_s])
            if len(s_blks) >= 2:
                stratum_totals[si] = (
                    np.sum(dm_sums_w[d_in_s], axis=0),
                    np.sum(dm_cnts_w[d_in_s], axis=0),
                    int(len(d_in_s)),
                )
                if sample_blocks is not None:
                    for bi in s_blks:
                        d_sb = d_in_s[blk_inv[d_in_s] == bi]
                        stratum_blk_totals[(si, int(bi))] = (
                            np.sum(dm_sums_w[d_sb], axis=0),
                            np.sum(dm_cnts_w[d_sb], axis=0),
                            int(len(d_sb)),
                        )

    pulls_dm = np.zeros((D, M_macro, K), dtype=np.float32)
    birth_dm = np.zeros((D, M_macro), dtype=np.float64)
    ndisp_dm = np.zeros((D, M_macro), dtype=np.float64)

    for d in range(D):
        if d not in donor_cents or len(donor_cents[d]) == 0:
            continue
        A_C = donor_cents[d]
        a_w = donor_masses[d]
        a_w = a_w / max(float(np.sum(a_w)), 1e-12)
        J = len(a_w)
        bi = int(blk_inv[d])

        if batch_strata is not None and int(batch_strata[d]) in stratum_totals:
            si = int(batch_strata[d])
            sc_tot, sm_tot, n_s = stratum_totals[si]
            if sample_blocks is not None:
                sb_c, sb_m, n_sb = stratum_blk_totals[(si, bi)]
                oc_sum = sc_tot - sb_c
                om_sum = np.maximum(sm_tot - sb_m, 0.0)
                loo_scale = float(max(n_s - n_sb, 1)) / float(n_s)
            else:
                oc_sum = sc_tot - dm_sums_w[d]
                om_sum = np.maximum(sm_tot - dm_cnts_w[d], 0.0)
                loo_scale = float(n_s - 1) / float(n_s)
        else:
            if sample_blocks is not None and n_blks >= 2:
                oc_sum = tot_c_sum - blk_c_sum[bi]
                om_sum = np.maximum(tot_m_sum - blk_m_sum[bi], 0.0)
                loo_scale = float(max(D - int(blk_size[bi]), 1)) / float(D)
            else:
                oc_sum = tot_c_sum - dm_sums_w[d]
                om_sum = np.maximum(tot_m_sum - dm_cnts_w[d], 0.0)
                loo_scale = float(D - 1) / float(D)
        o_act = om_sum > 1e-12
        if not np.any(o_act):
            continue
        ref_C = oc_sum[o_act] / om_sum[o_act][:, None]
        ref_w = om_sum[o_act] / np.sum(om_sum[o_act])
        M_ref = len(ref_w)

        D2 = np.sum((A_C[:, None, :] - ref_C[None, :, :]) ** 2, axis=2)
        log_K = -D2 / eps_wfr
        log_a = np.log(np.maximum(a_w, 1e-300))
        log_b = np.log(np.maximum(ref_w, 1e-300))
        f_log = np.zeros(J, dtype=np.float64)
        g_log = np.zeros(M_ref, dtype=np.float64)
        for _ in range(120):
            m1 = log_K + g_log[None, :]
            mx1 = np.max(m1, axis=1)
            lse1 = mx1 + np.log(np.maximum(np.sum(np.exp(m1 - mx1[:, None]), axis=1), 1e-300))
            f_new = rho * (log_a - lse1)
            m2 = log_K.T + f_new[None, :]
            mx2 = np.max(m2, axis=1)
            lse2 = mx2 + np.log(np.maximum(np.sum(np.exp(m2 - mx2[:, None]), axis=1), 1e-300))
            g_new = rho * (log_b - lse2)
            if float(np.max(np.abs(f_new - f_log))) < 1e-5:
                f_log, g_log = f_new, g_new
                break
            f_log, g_log = f_new, g_new
        Pi = np.exp(np.clip(log_K + f_log[:, None] + g_log[None, :], -700.0, 50.0))
        pi_row = np.sum(Pi, axis=1)
        nu_j = np.clip(1.0 - pi_row / np.maximum(a_w, 1e-12), 0.0, 1.0)

        pres_ids = donor_ids[d]
        ncs_d = donor_counts_mc[d]
        for j_local, c_id in enumerate(pres_ids):
            ci = int(c_id)
            birth_dm[d, ci] = nu_j[j_local]
            if pi_row[j_local] <= 1e-30:
                continue
            target_j = (Pi[j_local] @ ref_C) / pi_row[j_local]
            v_disp = loo_scale * (A_C[j_local] - target_j)
            norm2 = float(np.dot(v_disp, v_disp))
            if norm2 <= 1e-18:
                continue
            tr_c = max(float(pooled_tr[ci]), K * global_iso * 1e-6)
            noise_var = (loo_scale * tr_c) / max(float(ncs_d[j_local]), 1.0)
            w_js = (1.0 - float(nu_j[j_local])) * max(0.0, 1.0 - noise_var / norm2)
            if w_js > 0.0:
                pull = w_js * v_disp
                pulls_dm[d, ci] = pull.astype(np.float32)
                ndisp_dm[d, ci] = float(np.linalg.norm(pull))

    gid_all = qm.donor_codes * M_macro + cell_macro
    cell_birth = birth_dm.ravel()[gid_all]
    cell_ndisp = ndisp_dm.ravel()[gid_all]
    pulls_flat = pulls_dm.reshape(D * M_macro, K)
    Z_aligned = np.array(Z32, dtype=np.float32, copy=True)
    ch_sub = 262144
    for s in range(0, N, ch_sub):
        e = min(s + ch_sub, N)
        Z_aligned[s:e] -= pulls_flat[gid_all[s:e]]

    return Z_aligned, cell_birth, cell_ndisp
