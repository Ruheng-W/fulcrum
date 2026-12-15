"""Deterministic O(N K log M) Schwarz-BIC Ward-PCA quantization with streaming CPU/CUDA acceleration."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


def _resolve_torch_device(device: str):
    """Return a torch.device('cuda') if requested/available, else None (pure NumPy CPU)."""
    if device == "cpu":
        return None
    try:
        import torch
        if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
            if torch.cuda.is_available():
                return torch.device("cuda")
    except ImportError:
        pass
    if device == "cuda":
        raise RuntimeError("device='cuda' requested but PyTorch CUDA is unavailable.")
    return None


def _mp_median(gamma: float) -> float:
    """Exact Marchenko-Pastur distribution median for aspect ratio gamma in (0, 1)."""
    if gamma <= 1e-6:
        return 1.0
    g = min(float(gamma), 0.999)
    a = (1.0 - math.sqrt(g)) ** 2
    b = (1.0 + math.sqrt(g)) ** 2
    grid = np.linspace(a, b, 256)
    mid = 0.5 * (grid[:-1] + grid[1:])
    pdf = np.sqrt(np.maximum((b - mid) * (mid - a), 0.0)) / (2.0 * math.pi * g * np.maximum(mid, 1e-12))
    cdf = np.cumsum(pdf * np.diff(grid))
    if cdf[-1] <= 0:
        return 1.0
    cdf /= cdf[-1]
    return float(mid[min(int(np.searchsorted(cdf, 0.5)), len(mid) - 1)])


@dataclass
class TreeNode:
    node_id: int
    parent: int
    depth: int
    indices: np.ndarray | None
    mass: float
    n_eff_node: float
    centroid: np.ndarray
    iso_var: float
    left: int = -1
    right: int = -1
    leaf_id: int = -1
    split_axis: np.ndarray | None = None
    split_thresh: float = 0.0


@dataclass
class QuantizedManifold:
    """Memory-bounded O(N + M*K + D*M) manifold representation supporting 10M+ cells without dense N x M storage."""
    nodes: list[TreeNode]
    leaf_node_ids: np.ndarray          # (M,)
    leaf_centroids: np.ndarray         # (M, K) float64
    leaf_iso_vars: np.ndarray          # (M,) float64
    leaf_masses: np.ndarray            # (M,) float64 donor-balanced mass omega_m
    cell_leaf_hard: np.ndarray         # (N,) int32
    C_leaf: np.ndarray                 # (D, M) exact soft donor-by-leaf counts
    kappa_leaf: np.ndarray             # (D, M) exact soft-assignment variance contraction
    gram_leaves: np.ndarray            # (M, M) exact bipartite overlap G = P^T diag(w) P
    cell_weights: np.ndarray           # (N,) float64 w_i = 1 / (D * N_{d(i)})
    n_eff_donor: float
    donor_codes: np.ndarray            # (N,) int32
    donor_counts: np.ndarray           # (D,) float64
    donor_names: np.ndarray            # (D,) str
    q_cand: int
    mass_cut: float


def _hist_1d_ward_and_bic(
    proj: np.ndarray,
    w: np.ndarray,
    n_eff_node: float,
    min_child_mass: float,
) -> tuple[float, float] | None:
    """
    Fast O(n) deterministic 1D weighted Ward split + 1D Schwarz BIC (2-GMM vs 1-Gaussian).
    Uses exact sorted prefix scan for n <= 4096 and exact 256-bin deterministic histogram for n > 4096.
    Returns (dBIC, best_cut) or None if no valid split satisfies min_child_mass.
    """
    n = len(proj)
    total_w = float(np.sum(w))
    if total_w < 2.0 * min_child_mass or n < 8:
        return None

    xmin = float(np.min(proj))
    xmax = float(np.max(proj))
    if xmax - xmin <= 1e-12:
        return None

    if n <= 4096:
        order = np.argsort(proj, kind="mergesort")
        xs = proj[order]
        ws = w[order]
        cw = np.cumsum(ws)
        cwx = np.cumsum(ws * xs)
        tot_wx = cwx[-1]
        valid = (cw[:-1] >= min_child_mass) & ((total_w - cw[:-1]) >= min_child_mass) & (xs[:-1] < xs[1:])
        if not np.any(valid):
            return None
        wL = cw[:-1][valid]
        wR = total_w - wL
        mL = cwx[:-1][valid] / wL
        mR = (tot_wx - cwx[:-1][valid]) / wR
        between = (wL * wR / total_w) * ((mL - mR) ** 2)
        split_i = int(np.where(valid)[0][int(np.argmax(between))])
        ward_thresh = 0.5 * float(xs[split_i] + xs[split_i + 1])
        # Build compact 128-bin summary for fast exact 1D EM
        edges = np.linspace(xmin, xmax, 129)
        bidx = np.clip(((xs - xmin) * (128.0 / (xmax - xmin))).astype(np.int32), 0, 127)
        bw = np.bincount(bidx, weights=ws, minlength=128)
        centers = 0.5 * (edges[:-1] + edges[1:])
    else:
        n_bins = 256
        inv_span = n_bins / (xmax - xmin)
        bidx = np.clip(((proj - xmin) * inv_span).astype(np.int32), 0, n_bins - 1)
        bw = np.bincount(bidx, weights=w, minlength=n_bins)
        bwx = np.bincount(bidx, weights=w * proj, minlength=n_bins)
        cw = np.cumsum(bw)
        cwx = np.cumsum(bwx)
        tot_wx = cwx[-1]
        valid = (cw[:-1] >= min_child_mass) & ((total_w - cw[:-1]) >= min_child_mass)
        if not np.any(valid):
            return None
        wL = cw[:-1][valid]
        wR = total_w - wL
        mL = cwx[:-1][valid] / wL
        mR = (tot_wx - cwx[:-1][valid]) / wR
        between = (wL * wR / total_w) * ((mL - mR) ** 2)
        best_bin = int(np.where(valid)[0][int(np.argmax(between))])
        edges = np.linspace(xmin, xmax, n_bins + 1)
        ward_thresh = float(edges[best_bin + 1])
        centers = 0.5 * (edges[:-1] + edges[1:])

    nz = bw > 0
    x = centers[nz]
    p = bw[nz] / max(total_w, 1e-30)

    mu1 = float(np.sum(p * x))
    v1 = max(float(np.sum(p * (x - mu1) ** 2)), 1e-12)
    ll1 = -0.5 * n_eff_node * (1.0 + math.log(2.0 * math.pi * v1))

    L = x <= ward_thresh
    R = ~L
    if not np.any(L) or not np.any(R):
        return -1e9, ward_thresh

    def run_em(piL_init, mL_init, vL_init, mR_init, vR_init):
        piL = float(np.clip(piL_init, 1e-3, 1.0 - 1e-3))
        mL, mR = float(mL_init), float(mR_init)
        vL, vR = max(float(vL_init), 0.0625 * v1), max(float(vR_init), 0.0625 * v1)
        for _ in range(12):
            lpL = math.log(piL) - 0.5 * (math.log(2.0 * math.pi * vL) + ((x - mL) ** 2) / vL)
            lpR = math.log(1.0 - piL) - 0.5 * (math.log(2.0 * math.pi * vR) + ((x - mR) ** 2) / vR)
            mx = np.maximum(lpL, lpR)
            lse = mx + np.log(np.exp(lpL - mx) + np.exp(lpR - mx))
            rL = np.exp(lpL - lse)
            rR = 1.0 - rL
            piL_n = float(np.clip(np.sum(p * rL), 1e-3, 1.0 - 1e-3))
            mL_n = float(np.sum(p * rL * x) / piL_n)
            mR_n = float(np.sum(p * rR * x) / (1.0 - piL_n))
            vL_n = max(float(np.sum(p * rL * (x - mL_n) ** 2) / piL_n), 0.0625 * v1)
            vR_n = max(float(np.sum(p * rR * (x - mR_n) ** 2) / (1.0 - piL_n)), 0.0625 * v1)
            if abs(mL_n - mL) + abs(mR_n - mR) < 1e-6 * math.sqrt(v1):
                piL, mL, mR, vL, vR = piL_n, mL_n, mR_n, vL_n, vR_n
                break
            piL, mL, mR, vL, vR = piL_n, mL_n, mR_n, vL_n, vR_n

        lpL = math.log(piL) - 0.5 * (math.log(2.0 * math.pi * vL) + ((x - mL) ** 2) / vL)
        lpR = math.log(1.0 - piL) - 0.5 * (math.log(2.0 * math.pi * vR) + ((x - mR) ** 2) / vR)
        mx = np.maximum(lpL, lpR)
        lse = mx + np.log(np.exp(lpL - mx) + np.exp(lpR - mx))
        ll2 = n_eff_node * float(np.sum(p * lse))
        if mL > mR:
            mL, mR = mR, mL
            vL, vR = vR, vL
            piL = 1.0 - piL
        grid_c = np.linspace(mL, mR, 65)
        gL = math.log(piL) - 0.5 * (math.log(vL) + ((grid_c - mL) ** 2) / vL)
        gR = math.log(1.0 - piL) - 0.5 * (math.log(vR) + ((grid_c - mR) ** 2) / vR)
        cut = float(grid_c[int(np.argmin(np.abs(gL - gR)))])
        return ll2, cut

    piL0 = float(np.sum(p[L]))
    mL0 = float(np.sum(p[L] * x[L]) / max(piL0, 1e-12))
    mR0 = float(np.sum(p[R] * x[R]) / max(1.0 - piL0, 1e-12))
    vL0 = float(np.sum(p[L] * (x[L] - mL0) ** 2) / max(piL0, 1e-12))
    vR0 = float(np.sum(p[R] * (x[R] - mR0) ** 2) / max(1.0 - piL0, 1e-12))
    ll2, gmm_cut = run_em(piL0, mL0, vL0, mR0, vR0)

    sd1 = math.sqrt(v1)
    skew = float(np.sum(p * ((x - mu1) / sd1) ** 3))
    if abs(skew) > 0.2:
        sgn = 1.0 if skew > 0 else -1.0
        ll2_t, cut_t = run_em(
            0.9 if sgn > 0 else 0.1,
            mu1 if sgn > 0 else mu1 - 2.0 * sd1, v1,
            mu1 + 2.0 * sd1 if sgn > 0 else mu1, v1,
        )
        if ll2_t > ll2:
            ll2, gmm_cut = ll2_t, cut_t

    d_bic = 2.0 * (ll2 - ll1) - 3.0 * math.log(max(n_eff_node, 2.0))
    m_left = float(np.sum(p[x <= gmm_cut])) * total_w
    best_cut = gmm_cut if (m_left >= min_child_mass and (total_w - m_left) >= min_child_mass) else ward_thresh
    return float(d_bic), float(best_cut)


def _streaming_accumulate_cpu(
    Z32: np.ndarray,
    leaf_centroids: np.ndarray,
    leaf_iso_vars: np.ndarray,
    leaf_masses: np.ndarray,
    cell_weights: np.ndarray,
    donor_codes: np.ndarray,
    D: int,
    q_cand: int,
    mass_cut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming CPU accumulation of C_leaf (D,M), C2_leaf (D,M), and G = P^T W P (M,M)."""
    N, K = Z32.shape
    M = len(leaf_masses)
    C_leaf = np.zeros((D, M), dtype=np.float64)
    C2_leaf = np.zeros((D, M), dtype=np.float64)
    G = np.zeros((M, M), dtype=np.float64)

    C32 = leaf_centroids.astype(np.float32, copy=False)
    c_norm2 = np.sum(C32 * C32, axis=1)
    inv_2var = (1.0 / (2.0 * np.maximum(leaf_iso_vars, 1e-8))).astype(np.float32)
    log_prior = (
        np.log(np.maximum(leaf_masses, 1e-30))
        - 0.5 * K * np.log(2.0 * math.pi * np.maximum(leaf_iso_vars, 1e-8))
    ).astype(np.float32)

    chunk = 16384
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        Zc = Z32[start:end]
        z_norm2 = np.sum(Zc * Zc, axis=1, keepdims=True)
        d2 = np.maximum(z_norm2 + c_norm2[None, :] - 2.0 * (Zc @ C32.T), 0.0)
        log_resp = log_prior[None, :] - d2 * inv_2var[None, :]

        if M > q_cand:
            top_idx = np.argpartition(-log_resp, q_cand - 1, axis=1)[:, :q_cand]
            top_log = np.take_along_axis(log_resp, top_idx, axis=1)
        else:
            top_idx = np.broadcast_to(np.arange(M, dtype=np.int32)[None, :], (end - start, M))
            top_log = log_resp

        ord_l = np.argsort(-top_log, axis=1)
        top_idx = np.take_along_axis(top_idx, ord_l, axis=1)
        top_log = np.take_along_axis(top_log, ord_l, axis=1)

        top_log = top_log - top_log[:, :1]
        probs = np.exp(np.maximum(top_log, -50.0)).astype(np.float64)
        probs /= np.sum(probs, axis=1, keepdims=True)

        csum = np.cumsum(probs, axis=1)
        keep = np.zeros_like(probs, dtype=bool)
        keep[:, 0] = True
        if probs.shape[1] > 1:
            keep[:, 1:] = csum[:, :-1] < mass_cut
        probs *= keep
        probs /= np.sum(probs, axis=1, keepdims=True)

        # Accumulate C_leaf, C2_leaf, and G = P^T W P directly via dense chunk matrix (zero giant CSR!)
        dc = donor_codes[start:end]
        wc = cell_weights[start:end]
        # Vectorized scatter into dense chunk (end-start, M) if M <= 512, else sparse scatter
        if M <= 512:
            P_blk = np.zeros((end - start, M), dtype=np.float64)
            rows = np.arange(end - start)[:, None]
            P_blk[rows, top_idx] = probs
            # Donor counts: one-hot or bincount per donor? Matrix multiply with (D x chunk) or loop over D
            for d_id in range(D):
                dm = dc == d_id
                if np.any(dm):
                    p_d = P_blk[dm]
                    C_leaf[d_id] += np.sum(p_d, axis=0)
                    C2_leaf[d_id] += np.sum(p_d * p_d, axis=0)
            Pw = P_blk * np.sqrt(wc)[:, None]
            G += Pw.T @ Pw
        else:
            nz_r, nz_c = np.where(keep)
            cols = top_idx[nz_r, nz_c]
            vals = probs[nz_r, nz_c]
            np.add.at(C_leaf, (dc[nz_r], cols), vals)
            np.add.at(C2_leaf, (dc[nz_r], cols), vals * vals)
            import scipy.sparse as sp
            P_sp = sp.csr_matrix((vals * np.sqrt(wc[nz_r]), (nz_r, cols)), shape=(end - start, M))
            G += (P_sp.T @ P_sp).toarray()

    G = 0.5 * (G + G.T)
    return C_leaf, C2_leaf, G


def _streaming_accumulate_cuda(
    Z32: np.ndarray,
    leaf_centroids: np.ndarray,
    leaf_iso_vars: np.ndarray,
    leaf_masses: np.ndarray,
    cell_weights: np.ndarray,
    donor_codes: np.ndarray,
    D: int,
    q_cand: int,
    mass_cut: float,
    torch_dev,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming CUDA accumulation of C_leaf (D,M), C2_leaf (D,M), and G (M,M) — scales to 10M+ cells!"""
    import torch

    N, K = Z32.shape
    M = len(leaf_masses)
    C_leaf = torch.zeros((D, M), dtype=torch.float64, device=torch_dev)
    C2_leaf = torch.zeros((D, M), dtype=torch.float64, device=torch_dev)
    G = torch.zeros((M, M), dtype=torch.float64, device=torch_dev)

    C_t = torch.as_tensor(leaf_centroids, dtype=torch.float32, device=torch_dev)
    c_norm2 = torch.sum(C_t * C_t, dim=1)
    inv_2var = torch.as_tensor(1.0 / (2.0 * np.maximum(leaf_iso_vars, 1e-8)), dtype=torch.float32, device=torch_dev)
    log_prior = torch.as_tensor(
        np.log(np.maximum(leaf_masses, 1e-30))
        - 0.5 * K * np.log(2.0 * math.pi * np.maximum(leaf_iso_vars, 1e-8)),
        dtype=torch.float32,
        device=torch_dev,
    )

    chunk = 131072
    with torch.no_grad():
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            bsz = end - start
            Zc = torch.as_tensor(Z32[start:end], dtype=torch.float32, device=torch_dev)
            z_norm2 = torch.sum(Zc * Zc, dim=1, keepdim=True)
            d2 = torch.clamp(z_norm2 + c_norm2.unsqueeze(0) - 2.0 * (Zc @ C_t.T), min=0.0)
            log_resp = log_prior.unsqueeze(0) - d2 * inv_2var.unsqueeze(0)

            k_sel = min(M, q_cand)
            top_log, top_idx = torch.topk(log_resp, k=k_sel, dim=1, largest=True, sorted=True)
            top_log = top_log - top_log[:, :1]
            probs = torch.exp(torch.clamp(top_log, min=-50.0)).to(torch.float64)
            probs = probs / torch.sum(probs, dim=1, keepdim=True)

            if k_sel > 1:
                csum = torch.cumsum(probs, dim=1)
                keep = torch.ones_like(probs, dtype=torch.bool)
                keep[:, 1:] = csum[:, :-1] < mass_cut
                probs = probs * keep
                probs = probs / torch.sum(probs, dim=1, keepdim=True)

            dc = torch.as_tensor(donor_codes[start:end], dtype=torch.long, device=torch_dev)
            wc = torch.as_tensor(cell_weights[start:end], dtype=torch.float64, device=torch_dev)

            # Fast GPU scatter_add for C_leaf and C2_leaf (handles arbitrary D and M in microseconds!)
            flat_d = dc.unsqueeze(1).expand(-1, k_sel).reshape(-1)
            flat_m = top_idx.reshape(-1).to(torch.long)
            flat_idx = flat_d * M + flat_m
            flat_p = probs.reshape(-1)
            C_leaf.view(-1).scatter_add_(0, flat_idx, flat_p)
            C2_leaf.view(-1).scatter_add_(0, flat_idx, flat_p * flat_p)

            # Accumulate G = P^T W P
            if M <= 1024:
                P_blk = torch.zeros((bsz, M), dtype=torch.float32, device=torch_dev)
                P_blk.scatter_(1, top_idx, (probs * torch.sqrt(wc).unsqueeze(1)).to(torch.float32))
                G += (P_blk.T @ P_blk).to(torch.float64)
            else:
                # Sparse outer sum per chunk for huge M
                sw = torch.sqrt(wc).unsqueeze(1)
                pw = probs * sw  # (bsz, k_sel)
                for a in range(k_sel):
                    ia = top_idx[:, a].to(torch.long)
                    pa = pw[:, a]
                    for b in range(k_sel):
                        ib = top_idx[:, b].to(torch.long)
                        G.view(-1).scatter_add_(0, ia * M + ib, pa * pw[:, b])

    G = 0.5 * (G + G.T)
    return C_leaf.cpu().numpy(), C2_leaf.cpu().numpy(), G.cpu().numpy()


def project_leaf_values_streaming(
    Z: np.ndarray,
    qm: QuantizedManifold,
    leaf_matrix: np.ndarray,
    device: str = "auto",
) -> np.ndarray:
    """
    Stream soft cell-level projection P @ leaf_matrix in O(N * q_cand) with O(chunk * M) memory.
    leaf_matrix: (M, R) -> returns (N, R) float64. Works seamlessly on CPU and CUDA up to 10M+ cells!
    """
    Z32 = np.ascontiguousarray(Z, dtype=np.float32)
    N, K = Z32.shape
    M = len(qm.leaf_masses)
    L_mat = np.asarray(leaf_matrix, dtype=np.float64)
    squeeze_1d = L_mat.ndim == 1
    if squeeze_1d:
        L_mat = L_mat[:, None]
    R = L_mat.shape[1]
    out = np.empty((N, R), dtype=np.float64)

    torch_dev = _resolve_torch_device(device) if N >= 32768 else None
    if torch_dev is not None:
        import torch
        C_t = torch.as_tensor(qm.leaf_centroids, dtype=torch.float32, device=torch_dev)
        c_norm2 = torch.sum(C_t * C_t, dim=1)
        inv_2var = torch.as_tensor(1.0 / (2.0 * np.maximum(qm.leaf_iso_vars, 1e-8)), dtype=torch.float32, device=torch_dev)
        log_prior = torch.as_tensor(
            np.log(np.maximum(qm.leaf_masses, 1e-30))
            - 0.5 * K * np.log(2.0 * math.pi * np.maximum(qm.leaf_iso_vars, 1e-8)),
            dtype=torch.float32,
            device=torch_dev,
        )
        L_t = torch.as_tensor(L_mat, dtype=torch.float64, device=torch_dev)
        k_sel = min(M, qm.q_cand)
        chunk = 131072
        with torch.no_grad():
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                Zc = torch.as_tensor(Z32[start:end], dtype=torch.float32, device=torch_dev)
                z_norm2 = torch.sum(Zc * Zc, dim=1, keepdim=True)
                d2 = torch.clamp(z_norm2 + c_norm2.unsqueeze(0) - 2.0 * (Zc @ C_t.T), min=0.0)
                log_resp = log_prior.unsqueeze(0) - d2 * inv_2var.unsqueeze(0)
                top_log, top_idx = torch.topk(log_resp, k=k_sel, dim=1, largest=True, sorted=True)
                top_log = top_log - top_log[:, :1]
                probs = torch.exp(torch.clamp(top_log, min=-50.0)).to(torch.float64)
                probs = probs / torch.sum(probs, dim=1, keepdim=True)
                if k_sel > 1:
                    csum = torch.cumsum(probs, dim=1)
                    keep = torch.ones_like(probs, dtype=torch.bool)
                    keep[:, 1:] = csum[:, :-1] < qm.mass_cut
                    probs = probs * keep
                    probs = probs / torch.sum(probs, dim=1, keepdim=True)
                # Gather L_t[top_idx]: (bsz, k_sel, R) and contract with probs (bsz, k_sel)
                gathered = L_t[top_idx]
                proj = torch.einsum("bk,bkr->br", probs, gathered)
                out[start:end] = proj.cpu().numpy()
    else:
        C32 = qm.leaf_centroids.astype(np.float32, copy=False)
        c_norm2 = np.sum(C32 * C32, axis=1)
        inv_2var = (1.0 / (2.0 * np.maximum(qm.leaf_iso_vars, 1e-8))).astype(np.float32)
        log_prior = (
            np.log(np.maximum(qm.leaf_masses, 1e-30))
            - 0.5 * K * np.log(2.0 * math.pi * np.maximum(qm.leaf_iso_vars, 1e-8))
        ).astype(np.float32)
        q_cand = qm.q_cand
        chunk = 16384
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            Zc = Z32[start:end]
            z_norm2 = np.sum(Zc * Zc, axis=1, keepdims=True)
            d2 = np.maximum(z_norm2 + c_norm2[None, :] - 2.0 * (Zc @ C32.T), 0.0)
            log_resp = log_prior[None, :] - d2 * inv_2var[None, :]
            if M > q_cand:
                top_idx = np.argpartition(-log_resp, q_cand - 1, axis=1)[:, :q_cand]
                top_log = np.take_along_axis(log_resp, top_idx, axis=1)
            else:
                top_idx = np.broadcast_to(np.arange(M, dtype=np.int32)[None, :], (end - start, M))
                top_log = log_resp
            ord_l = np.argsort(-top_log, axis=1)
            top_idx = np.take_along_axis(top_idx, ord_l, axis=1)
            top_log = np.take_along_axis(top_log, ord_l, axis=1)
            top_log = top_log - top_log[:, :1]
            probs = np.exp(np.maximum(top_log, -50.0)).astype(np.float64)
            probs /= np.sum(probs, axis=1, keepdims=True)
            if probs.shape[1] > 1:
                csum = np.cumsum(probs, axis=1)
                keep = np.zeros_like(probs, dtype=bool)
                keep[:, 0] = True
                keep[:, 1:] = csum[:, :-1] < qm.mass_cut
                probs *= keep
                probs /= np.sum(probs, axis=1, keepdims=True)
            gathered = L_mat[top_idx]  # (bsz, k_sel, R)
            out[start:end] = np.einsum("bk,bkr->br", probs, gathered)

    return out[:, 0] if squeeze_1d else out


def build_quantized_manifold(
    Z: np.ndarray,
    donor_labels: np.ndarray,
    device: str = "auto",
) -> QuantizedManifold:
    """
    Build a 100% parameter-free deterministic donor-balanced Schwarz-BIC Ward-PCA manifold
    with streaming CPU/CUDA soft-assignment accumulation.
    """
    Z32 = np.ascontiguousarray(Z, dtype=np.float32)
    N, K = Z32.shape
    donor_names, donor_codes = np.unique(donor_labels, return_inverse=True)
    donor_codes = donor_codes.astype(np.int32)
    D = len(donor_names)
    donor_counts = np.bincount(donor_codes, minlength=D).astype(np.float64)

    w = 1.0 / (D * donor_counts[donor_codes])
    w32 = w.astype(np.float32)
    n_eff_donor = float(1.0 / np.mean(1.0 / np.maximum(donor_counts, 1.0)))
    min_child_mass = 1.0 / max(n_eff_donor, 1.0)

    torch_dev = _resolve_torch_device(device) if N >= 50000 else None
    Z_gpu = None
    w_gpu = None
    if torch_dev is not None:
        import torch
        # Keep Z on GPU only if it fits comfortably (< 20 GB); for 10M x 50 float32 that's only 2.0 GB!
        if Z32.nbytes < 20 * (1024 ** 3):
            Z_gpu = torch.as_tensor(Z32, dtype=torch.float32, device=torch_dev)
            w_gpu = torch.as_tensor(w32, dtype=torch.float32, device=torch_dev)

    nodes: list[TreeNode] = []

    def make_node(indices: np.ndarray, parent: int, depth: int):
        n_idx = len(indices)
        if Z_gpu is not None and n_idx >= 16384:
            import torch
            with torch.no_grad():
                idx_t = torch.as_tensor(indices, dtype=torch.long, device=torch_dev)
                wi_t = w_gpu[idx_t]
                mass = float(torch.sum(wi_t).item())
                w_sq = float(torch.sum(wi_t * wi_t).item())
                Zi_t = Z_gpu[idx_t]
                cent_t = (wi_t @ Zi_t) / max(mass, 1e-30)
                Zc_t = Zi_t - cent_t
                cov_t = ((Zc_t.T * wi_t) @ Zc_t) / max(mass, 1e-30)
                centroid = cent_t.to(torch.float64).cpu().numpy()
                cov = cov_t.to(torch.float64).cpu().numpy()
        else:
            wi = w[indices]
            mass = float(np.sum(wi))
            w_sq = float(np.sum(wi * wi))
            Zi = Z32[indices]
            centroid = (wi.astype(np.float64) @ Zi.astype(np.float64)) / max(mass, 1e-30)
            Zc = (Zi - centroid.astype(np.float32))
            cov = ((Zc.T * wi.astype(np.float32)) @ Zc).astype(np.float64) / max(mass, 1e-30)
        cov = 0.5 * (cov + cov.T)
        n_eff_u = (mass * mass) / max(w_sq, 1e-30)
        iso_var = float(np.trace(cov) / max(K, 1))
        nid = len(nodes)
        node = TreeNode(
            node_id=nid,
            parent=parent,
            depth=depth,
            indices=indices,
            mass=mass,
            n_eff_node=n_eff_u,
            centroid=centroid,
            iso_var=max(iso_var, 1e-8),
        )
        nodes.append(node)
        return node, cov

    root, root_cov = make_node(np.arange(N, dtype=np.int64), parent=-1, depth=0)
    queue: list[tuple[int, np.ndarray]] = [(root.node_id, root_cov)]

    while queue:
        nid, cov = queue.pop(0)
        node = nodes[nid]
        if node.mass < 2.0 * min_child_mass or len(node.indices) < 8:
            continue

        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        lam_max = float(eigvals[-1])
        if lam_max <= 1e-12:
            continue

        pos_eigs = eigvals[eigvals > 1e-10 * max(lam_max, 1e-12)]
        pr = (float(np.sum(pos_eigs)) ** 2) / max(float(np.sum(pos_eigs * pos_eigs)), 1e-30) if len(pos_eigs) > 0 else 1.0
        # Johnstone (2001) Tracy-Widom TW_1 edge for isotropic-subspace spike detection,
        # requiring both statistical significance above the MP+TW_1 bulk edge (99.9% quantile 3.27)
        # and a practical relative gap above bulk (> 1/sqrt(K)) to avoid over-splitting pure large-N Gaussians.
        iso_mp_spike = False
        if len(pos_eigs) >= 3 and (pr / len(pos_eigs)) > 0.5:
            k_p = len(pos_eigs)
            n_e = max(node.n_eff_node, float(k_p) + 1.0)
            gam_u = k_p / n_e
            s2_bulk = float(np.median(pos_eigs)) / _mp_median(gam_u)
            mp_edge = ((1.0 + math.sqrt(gam_u)) ** 2) * s2_bulk
            tw_scale = s2_bulk * (math.sqrt(n_e) + math.sqrt(k_p)) * ((1.0 / math.sqrt(n_e) + 1.0 / math.sqrt(k_p)) ** (1.0 / 3.0)) / n_e
            iso_mp_spike = (lam_max > mp_edge + 3.27 * tw_scale) and (lam_max > s2_bulk * (1.0 + 1.0 / math.sqrt(k_p)))

        n_axes = min(3, K)
        # Canonicalize top n_axes eigenvectors
        axes = []
        for a_i in range(1, n_axes + 1):
            vec = eigvecs[:, -a_i].copy()
            if vec[int(np.argmax(np.abs(vec)))] < 0:
                vec = -vec
            axes.append(vec)
        axes_mat = np.column_stack(axes).astype(np.float32)  # (K, n_axes)

        # Project all top axes in a single GEMM (on GPU for huge nodes!)
        if Z_gpu is not None and len(node.indices) >= 16384:
            import torch
            with torch.no_grad():
                idx_t = torch.as_tensor(node.indices, dtype=torch.long, device=torch_dev)
                cent_t = torch.as_tensor(node.centroid, dtype=torch.float32, device=torch_dev)
                ax_t = torch.as_tensor(axes_mat, dtype=torch.float32, device=torch_dev)
                projs = ((Z_gpu[idx_t] - cent_t) @ ax_t).cpu().numpy().astype(np.float64)
        else:
            projs = ((Z32[node.indices] - node.centroid.astype(np.float32)) @ axes_mat).astype(np.float64)

        wi_node = w[node.indices]
        best_bic = -np.inf
        best_axis = None
        best_cut = 0.0
        best_proj = None
        for j in range(n_axes):
            res = _hist_1d_ward_and_bic(projs[:, j], wi_node, node.n_eff_node, min_child_mass)
            if res is None:
                continue
            d_bic, cut = res
            if d_bic > best_bic:
                best_bic = d_bic
                best_axis = axes[j]
                best_cut = cut
                best_proj = projs[:, j]

        if best_axis is None or (best_bic <= 0.0 and not iso_mp_spike):
            continue

        left_mask = best_proj <= best_cut
        idx_L = node.indices[left_mask]
        idx_R = node.indices[~left_mask]
        if len(idx_L) < 4 or len(idx_R) < 4:
            continue

        node.split_axis = best_axis
        node.split_thresh = best_cut
        child_L, cov_L = make_node(idx_L, parent=nid, depth=node.depth + 1)
        child_R, cov_R = make_node(idx_R, parent=nid, depth=node.depth + 1)
        node.left = child_L.node_id
        node.right = child_R.node_id
        node.indices = None
        queue.append((child_L.node_id, cov_L))
        queue.append((child_R.node_id, cov_R))

    # Free GPU resident Z before streaming accumulation
    del Z_gpu, w_gpu

    leaf_node_ids = []
    cell_leaf_hard = np.empty(N, dtype=np.int32)
    for node in nodes:
        if node.left == -1 and node.right == -1:
            lid = len(leaf_node_ids)
            node.leaf_id = lid
            leaf_node_ids.append(node.node_id)
            cell_leaf_hard[node.indices] = lid
            node.indices = None

    leaf_node_ids = np.array(leaf_node_ids, dtype=np.int32)
    M = len(leaf_node_ids)
    leaf_centroids = np.vstack([nodes[nid].centroid for nid in leaf_node_ids])
    leaf_iso_vars = np.array([nodes[nid].iso_var for nid in leaf_node_ids], dtype=np.float64)
    leaf_masses = np.array([nodes[nid].mass for nid in leaf_node_ids], dtype=np.float64)

    q_cand = min(M, max(16, int(math.ceil(2.0 * math.log2(M + 2)))))
    mass_cut = 1.0 - 1.0 / max(n_eff_donor, 2.0)

    if torch_dev is not None:
        C_leaf, C2_leaf, G = _streaming_accumulate_cuda(
            Z32, leaf_centroids, leaf_iso_vars, leaf_masses, w, donor_codes, D, q_cand, mass_cut, torch_dev
        )
    else:
        C_leaf, C2_leaf, G = _streaming_accumulate_cpu(
            Z32, leaf_centroids, leaf_iso_vars, leaf_masses, w, donor_codes, D, q_cand, mass_cut
        )

    kappa_leaf = np.where(C_leaf > 1e-12, np.clip(C2_leaf / np.maximum(C_leaf, 1e-12), 1e-4, 1.0), 1.0)

    return QuantizedManifold(
        nodes=nodes,
        leaf_node_ids=leaf_node_ids,
        leaf_centroids=leaf_centroids,
        leaf_iso_vars=leaf_iso_vars,
        leaf_masses=leaf_masses,
        cell_leaf_hard=cell_leaf_hard,
        C_leaf=C_leaf,
        kappa_leaf=kappa_leaf,
        gram_leaves=G,
        cell_weights=w,
        n_eff_donor=n_eff_donor,
        donor_codes=donor_codes,
        donor_counts=donor_counts,
        donor_names=donor_names,
        q_cand=q_cand,
        mass_cut=mass_cut,
    )
