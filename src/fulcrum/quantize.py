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
    nodes: list[TreeNode]
    leaf_node_ids: np.ndarray
    leaf_centroids: np.ndarray      # (M, K)
    leaf_iso_vars: np.ndarray       # (M,)
    leaf_masses: np.ndarray         # (M,)
    cell_leaf_hard: np.ndarray      # (N,) int32
    donor_codes: np.ndarray         # (N,) int32
    donor_names: np.ndarray         # (D,) str
    donor_counts: np.ndarray        # (D,) int64
    n_eff_donor: float
    cell_weights: np.ndarray        # (N,) float64
    C_leaf: np.ndarray              # (D, M) float64
    C2_leaf: np.ndarray             # (D, M) float64
    kappa_leaf: np.ndarray          # (D, M) float64
    gram_leaves: np.ndarray         # (M, M) float64 = P^T W P
    q_cand: int
    mass_cut: float


def _exact_gmm_bayes_cut(piL: float, mL: float, vL: float, mR: float, vR: float) -> float:
    """Solve the exact closed-form quadratic Bayes decision boundary between N(mL, vL) and N(mR, vR) in [mL, mR]."""
    if mL > mR:
        mL, mR = mR, mL
        vL, vR = vR, vL
        piL = 1.0 - piL
    piR = 1.0 - piL
    # Solve: log(piL) - 0.5*log(vL) - (x-mL)^2/(2*vL) = log(piR) - 0.5*log(vR) - (x-mR)^2/(2*vR)
    a = 0.5 * (1.0 / vR - 1.0 / vL)
    b = mL / vL - mR / vR
    c = (
        0.5 * (mR * mR / vR - mL * mL / vL)
        + math.log(max(piL, 1e-12) / max(piR, 1e-12))
        - 0.5 * math.log(max(vL, 1e-12) / max(vR, 1e-12))
    )
    if abs(a) < 1e-12:
        root = -c / b if abs(b) > 1e-12 else 0.5 * (mL + mR)
        return float(np.clip(root, mL, mR))
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return 0.5 * (mL + mR)
    sq = math.sqrt(disc)
    r1 = (-b + sq) / (2.0 * a)
    r2 = (-b - sq) / (2.0 * a)
    in1 = mL <= r1 <= mR
    in2 = mL <= r2 <= mR
    if in1 and not in2:
        return float(r1)
    if in2 and not in1:
        return float(r2)
    mid = 0.5 * (mL + mR)
    return float(r1 if abs(r1 - mid) <= abs(r2 - mid) else r2)


def _1d_ward_and_bic(
    proj: np.ndarray,
    weights: np.ndarray,
    n_eff_node: float,
    min_child_mass: float,
) -> tuple[float, float] | None:
    """
    Unified 1D Schwarz BIC (2-component GMM vs 1-component Gaussian) initialized deterministically
    from the exact weighted 1D Ward split. Uses one uniform 256-bin representation for n > 256
    (exact points for n <= 256) and returns the exact Bayes cut only if it satisfies min_child_mass.
    """
    n = len(proj)
    total_w = float(np.sum(weights))
    if n < 4 or total_w < 2.0 * min_child_mass:
        return None

    xmin = float(np.min(proj))
    xmax = float(np.max(proj))
    if xmax - xmin <= 1e-12:
        return None

    if n <= 256:
        order = np.argsort(proj, kind="mergesort")
        x = proj[order].astype(np.float64)
        w = weights[order].astype(np.float64)
    else:
        n_bins = 256
        edges = np.linspace(xmin, xmax, n_bins + 1)
        bw, _ = np.histogram(proj, bins=edges, weights=weights)
        bwx, _ = np.histogram(proj, bins=edges, weights=weights * proj)
        nz = bw > 0.0
        if int(np.sum(nz)) < 2:
            return None
        w = bw[nz]
        x = bwx[nz] / w

    cw = np.cumsum(w)
    cwx = np.cumsum(w * x)
    total_wx = float(cwx[-1])
    wL = cw[:-1]
    wR = total_w - wL
    valid = (wL >= min_child_mass) & (wR >= min_child_mass)
    if not np.any(valid):
        return None
    muL = cwx[:-1] / np.maximum(wL, 1e-30)
    muR = (total_wx - cwx[:-1]) / np.maximum(wR, 1e-30)
    score = np.where(valid, wL * wR * ((muL - muR) ** 2), -1.0)
    bi = int(np.argmax(score))
    if score[bi] <= 0.0:
        return None
    ward_thresh = 0.5 * (float(x[bi]) + float(x[bi + 1]))

    p = w / total_w
    mu1 = float(np.sum(p * x))
    v1 = max(float(np.sum(p * (x - mu1) ** 2)), 1e-12)
    ll1 = -0.5 * n_eff_node * (1.0 + math.log(2.0 * math.pi * v1))

    L = x <= ward_thresh
    R = ~L
    if not np.any(L) or not np.any(R):
        return None

    piL = float(np.clip(np.sum(p[L]), 1e-3, 1.0 - 1e-3))
    mL = float(np.sum(p[L] * x[L]) / max(float(np.sum(p[L])), 1e-12))
    mR = float(np.sum(p[R] * x[R]) / max(float(np.sum(p[R])), 1e-12))
    v_floor = 0.01 * v1
    vL = max(float(np.sum(p[L] * (x[L] - mL) ** 2) / max(float(np.sum(p[L])), 1e-12)), v_floor)
    vR = max(float(np.sum(p[R] * (x[R] - mR) ** 2) / max(float(np.sum(p[R])), 1e-12)), v_floor)

    for _ in range(30):
        lpL = math.log(piL) - 0.5 * (math.log(2.0 * math.pi * vL) + ((x - mL) ** 2) / vL)
        lpR = math.log(1.0 - piL) - 0.5 * (math.log(2.0 * math.pi * vR) + ((x - mR) ** 2) / vR)
        mx = np.maximum(lpL, lpR)
        lse = mx + np.log(np.exp(lpL - mx) + np.exp(lpR - mx))
        rL = np.exp(lpL - lse)
        rR = 1.0 - rL
        piL_n = float(np.clip(np.sum(p * rL), 1e-3, 1.0 - 1e-3))
        mL_n = float(np.sum(p * rL * x) / piL_n)
        mR_n = float(np.sum(p * rR * x) / (1.0 - piL_n))
        vL_n = max(float(np.sum(p * rL * (x - mL_n) ** 2) / piL_n), v_floor)
        vR_n = max(float(np.sum(p * rR * (x - mR_n) ** 2) / (1.0 - piL_n)), v_floor)
        if abs(mL_n - mL) + abs(mR_n - mR) < 1e-6 * math.sqrt(v1):
            piL, mL, mR, vL, vR = piL_n, mL_n, mR_n, vL_n, vR_n
            break
        piL, mL, mR, vL, vR = piL_n, mL_n, mR_n, vL_n, vR_n

    lpL = math.log(piL) - 0.5 * (math.log(2.0 * math.pi * vL) + ((x - mL) ** 2) / vL)
    lpR = math.log(1.0 - piL) - 0.5 * (math.log(2.0 * math.pi * vR) + ((x - mR) ** 2) / vR)
    mx = np.maximum(lpL, lpR)
    lse = mx + np.log(np.exp(lpL - mx) + np.exp(lpR - mx))
    ll2 = n_eff_node * float(np.sum(p * lse))

    gmm_cut = _exact_gmm_bayes_cut(piL, mL, vL, mR, vR)
    m_left = float(np.sum(p[x <= gmm_cut])) * total_w
    if m_left < min_child_mass or (total_w - m_left) < min_child_mass:
        return None
    d_bic = 2.0 * (ll2 - ll1) - 3.0 * math.log(max(n_eff_node, 2.0))
    return float(d_bic), float(gmm_cut)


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming CPU accumulation of C_leaf (D,M), C2_leaf (D,M), and G = P^T W P (M,M)."""
    N, K = Z32.shape
    M = len(leaf_masses)
    C_leaf = np.zeros((D, M), dtype=np.float64)
    C2_leaf = np.zeros((D, M), dtype=np.float64)
    G = np.zeros((M, M), dtype=np.float64)
    cell_map = np.empty(N, dtype=np.int32)

    C32 = leaf_centroids.astype(np.float32, copy=False)
    c_norm2 = np.sum(C32 * C32, axis=1)
    scale_floor = max(float(np.median(leaf_iso_vars)) * 1e-6, 1e-12)
    vars_safe = np.maximum(leaf_iso_vars, scale_floor)
    inv_2var = (1.0 / (2.0 * vars_safe)).astype(np.float32)
    log_prior = (
        np.log(np.maximum(leaf_masses, 1e-30))
        - 0.5 * K * np.log(2.0 * math.pi * vars_safe)
    ).astype(np.float32)

    chunk = 16384
    q_use = min(q_cand, M)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        Zc = Z32[start:end]
        nc = end - start
        z_norm2 = np.sum(Zc * Zc, axis=1, keepdims=True)
        d2 = np.maximum(z_norm2 + c_norm2[None, :] - 2.0 * (Zc @ C32.T), 0.0)
        if q_use < M:
            cand = np.argpartition(d2, q_use - 1, axis=1)[:, :q_use]
            row_idx = np.arange(nc)[:, None]
            d2_c = d2[row_idx, cand]
            lp = log_prior[cand] - d2_c * inv_2var[cand]
            lp -= np.max(lp, axis=1, keepdims=True)
            probs = np.exp(np.maximum(lp, -50.0)).astype(np.float64)
            probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-30)

            ord_p = np.argsort(-probs, axis=1)
            p_sorted = np.take_along_axis(probs, ord_p, axis=1)
            c_sorted = np.take_along_axis(cand, ord_p, axis=1)
            cs = np.cumsum(p_sorted, axis=1)
            keep = np.zeros_like(p_sorted, dtype=bool)
            keep[:, 0] = True
            keep[:, 1:] = cs[:, :-1] < mass_cut
            p_keep = np.where(keep, p_sorted, 0.0)
            p_keep /= np.maximum(np.sum(p_keep, axis=1, keepdims=True), 1e-30)

            cell_map[start:end] = c_sorted[:, 0].astype(np.int32)
            P_dense = np.zeros((nc, M), dtype=np.float64)
            np.put_along_axis(P_dense, c_sorted, p_keep, axis=1)
        else:
            lp = log_prior[None, :] - d2 * inv_2var[None, :]
            cell_map[start:end] = np.argmax(lp, axis=1).astype(np.int32)
            lp -= np.max(lp, axis=1, keepdims=True)
            P_dense = np.exp(np.maximum(lp, -50.0)).astype(np.float64)
            P_dense /= np.maximum(np.sum(P_dense, axis=1, keepdims=True), 1e-30)

        wc = cell_weights[start:end]
        dc = donor_codes[start:end]
        G += (P_dense.T * wc) @ P_dense
        P2 = P_dense * P_dense
        for d in np.unique(dc):
            md = dc == d
            C_leaf[d] += np.sum(P_dense[md], axis=0)
            C2_leaf[d] += np.sum(P2[md], axis=0)

    return C_leaf, C2_leaf, G, cell_map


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming CUDA accumulation of C_leaf, C2_leaf, and G = P^T W P (zero N x M allocation!)."""
    import torch

    N, K = Z32.shape
    M = len(leaf_masses)
    C_t = torch.as_tensor(leaf_centroids, dtype=torch.float32, device=torch_dev)
    c_norm2 = torch.sum(C_t * C_t, dim=1)
    scale_floor = max(float(np.median(leaf_iso_vars)) * 1e-6, 1e-12)
    vars_safe = np.maximum(leaf_iso_vars, scale_floor)
    inv_2var = torch.as_tensor(1.0 / (2.0 * vars_safe), dtype=torch.float32, device=torch_dev)
    log_prior = torch.as_tensor(
        np.log(np.maximum(leaf_masses, 1e-30)) - 0.5 * K * np.log(2.0 * math.pi * vars_safe),
        dtype=torch.float32,
        device=torch_dev,
    )

    C_leaf = torch.zeros((D, M), dtype=torch.float64, device=torch_dev)
    C2_leaf = torch.zeros((D, M), dtype=torch.float64, device=torch_dev)
    G = torch.zeros((M, M), dtype=torch.float64, device=torch_dev)
    cell_map = np.empty(N, dtype=np.int32)

    q_use = min(q_cand, M)
    chunk = 65536
    with torch.no_grad():
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            nc = end - start
            Zc = torch.as_tensor(Z32[start:end], dtype=torch.float32, device=torch_dev)
            wc = torch.as_tensor(cell_weights[start:end], dtype=torch.float64, device=torch_dev)
            dc = torch.as_tensor(donor_codes[start:end], dtype=torch.long, device=torch_dev)

            z_norm2 = torch.sum(Zc * Zc, dim=1, keepdim=True)
            d2 = torch.clamp(z_norm2 + c_norm2.unsqueeze(0) - 2.0 * (Zc @ C_t.T), min=0.0)

            if q_use < M:
                d2_c, cand = torch.topk(d2, k=q_use, dim=1, largest=False, sorted=False)
                lp = log_prior[cand] - d2_c * inv_2var[cand]
                lp = lp - torch.amax(lp, dim=1, keepdim=True)
                probs = torch.exp(torch.clamp(lp, min=-50.0)).to(torch.float64)
                probs = probs / torch.clamp(torch.sum(probs, dim=1, keepdim=True), min=1e-30)

                p_sorted, ord_p = torch.sort(probs, dim=1, descending=True)
                c_sorted = torch.gather(cand, 1, ord_p)
                cs = torch.cumsum(p_sorted, dim=1)
                keep = torch.zeros_like(p_sorted, dtype=torch.bool)
                keep[:, 0] = True
                keep[:, 1:] = cs[:, :-1] < mass_cut
                p_keep = torch.where(keep, p_sorted, torch.zeros_like(p_sorted))
                p_keep = p_keep / torch.clamp(torch.sum(p_keep, dim=1, keepdim=True), min=1e-30)

                cell_map[start:end] = c_sorted[:, 0].to(torch.int32).cpu().numpy()
                P_dense = torch.zeros((nc, M), dtype=torch.float64, device=torch_dev)
                P_dense.scatter_(1, c_sorted, p_keep)
            else:
                lp = log_prior.unsqueeze(0) - d2 * inv_2var.unsqueeze(0)
                cell_map[start:end] = torch.argmax(lp, dim=1).to(torch.int32).cpu().numpy()
                lp = lp - torch.amax(lp, dim=1, keepdim=True)
                P_dense = torch.exp(torch.clamp(lp, min=-50.0)).to(torch.float64)
                P_dense = P_dense / torch.clamp(torch.sum(P_dense, dim=1, keepdim=True), min=1e-30)

            G += (P_dense.T * wc) @ P_dense
            idx_expand = dc.unsqueeze(1).expand(nc, M)
            C_leaf.scatter_add_(0, idx_expand, P_dense)
            C2_leaf.scatter_add_(0, idx_expand, P_dense * P_dense)

    return C_leaf.cpu().numpy(), C2_leaf.cpu().numpy(), G.cpu().numpy(), cell_map


def project_leaf_values_streaming(
    Z: np.ndarray,
    qm: QuantizedManifold,
    leaf_values: np.ndarray,
    device: str = "auto",
) -> np.ndarray:
    """Stream soft posterior projection P @ leaf_values in O(N * q_cand * V) without storing P."""
    Z32 = np.asarray(Z, dtype=np.float32)
    V = np.asarray(leaf_values, dtype=np.float64)
    squeeze = V.ndim == 1
    if squeeze:
        V = V[:, None]
    N, K = Z32.shape
    M, n_cols = V.shape
    if M == 1:
        out = np.repeat(V, N, axis=0)
        return out[:, 0] if squeeze else out

    scale_floor = max(float(np.median(qm.leaf_iso_vars)) * 1e-6, 1e-12)
    vars_safe = np.maximum(qm.leaf_iso_vars, scale_floor)
    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None
    q_use = min(qm.q_cand, M)
    out = np.empty((N, n_cols), dtype=np.float64)

    if torch_dev is not None:
        import torch
        C_t = torch.as_tensor(qm.leaf_centroids, dtype=torch.float32, device=torch_dev)
        c_norm2 = torch.sum(C_t * C_t, dim=1)
        inv_2var = torch.as_tensor(1.0 / (2.0 * vars_safe), dtype=torch.float32, device=torch_dev)
        log_prior = torch.as_tensor(
            np.log(np.maximum(qm.leaf_masses, 1e-30)) - 0.5 * K * np.log(2.0 * math.pi * vars_safe),
            dtype=torch.float32,
            device=torch_dev,
        )
        V_t = torch.as_tensor(V, dtype=torch.float64, device=torch_dev)
        chunk = 65536
        with torch.no_grad():
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                Zc = torch.as_tensor(Z32[start:end], dtype=torch.float32, device=torch_dev)
                z_norm2 = torch.sum(Zc * Zc, dim=1, keepdim=True)
                d2 = torch.clamp(z_norm2 + c_norm2.unsqueeze(0) - 2.0 * (Zc @ C_t.T), min=0.0)
                if q_use < M:
                    d2_c, cand = torch.topk(d2, k=q_use, dim=1, largest=False, sorted=False)
                    lp = log_prior[cand] - d2_c * inv_2var[cand]
                    lp = lp - torch.amax(lp, dim=1, keepdim=True)
                    probs = torch.exp(torch.clamp(lp, min=-50.0)).to(torch.float64)
                    probs = probs / torch.clamp(torch.sum(probs, dim=1, keepdim=True), min=1e-30)
                    p_sorted, ord_p = torch.sort(probs, dim=1, descending=True)
                    c_sorted = torch.gather(cand, 1, ord_p)
                    cs = torch.cumsum(p_sorted, dim=1)
                    keep = torch.zeros_like(p_sorted, dtype=torch.bool)
                    keep[:, 0] = True
                    keep[:, 1:] = cs[:, :-1] < qm.mass_cut
                    p_keep = torch.where(keep, p_sorted, torch.zeros_like(p_sorted))
                    p_keep = p_keep / torch.clamp(torch.sum(p_keep, dim=1, keepdim=True), min=1e-30)
                    V_cand = V_t[c_sorted]
                    res_c = torch.sum(p_keep.unsqueeze(2) * V_cand, dim=1)
                else:
                    lp = log_prior.unsqueeze(0) - d2 * inv_2var.unsqueeze(0)
                    lp = lp - torch.amax(lp, dim=1, keepdim=True)
                    P_d = torch.exp(torch.clamp(lp, min=-50.0)).to(torch.float64)
                    P_d = P_d / torch.clamp(torch.sum(P_d, dim=1, keepdim=True), min=1e-30)
                    res_c = P_d @ V_t
                out[start:end] = res_c.cpu().numpy()
    else:
        C32 = qm.leaf_centroids.astype(np.float32, copy=False)
        c_norm2 = np.sum(C32 * C32, axis=1)
        inv_2var = (1.0 / (2.0 * vars_safe)).astype(np.float32)
        log_prior = (
            np.log(np.maximum(qm.leaf_masses, 1e-30)) - 0.5 * K * np.log(2.0 * math.pi * vars_safe)
        ).astype(np.float32)
        chunk = 16384
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            Zc = Z32[start:end]
            nc = end - start
            z_norm2 = np.sum(Zc * Zc, axis=1, keepdims=True)
            d2 = np.maximum(z_norm2 + c_norm2[None, :] - 2.0 * (Zc @ C32.T), 0.0)
            if q_use < M:
                cand = np.argpartition(d2, q_use - 1, axis=1)[:, :q_use]
                row_idx = np.arange(nc)[:, None]
                d2_c = d2[row_idx, cand]
                lp = log_prior[cand] - d2_c * inv_2var[cand]
                lp -= np.max(lp, axis=1, keepdims=True)
                probs = np.exp(np.maximum(lp, -50.0)).astype(np.float64)
                probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-30)
                ord_p = np.argsort(-probs, axis=1)
                p_sorted = np.take_along_axis(probs, ord_p, axis=1)
                c_sorted = np.take_along_axis(cand, ord_p, axis=1)
                cs = np.cumsum(p_sorted, axis=1)
                keep = np.zeros_like(p_sorted, dtype=bool)
                keep[:, 0] = True
                keep[:, 1:] = cs[:, :-1] < qm.mass_cut
                p_keep = np.where(keep, p_sorted, 0.0)
                p_keep /= np.maximum(np.sum(p_keep, axis=1, keepdims=True), 1e-30)
                V_cand = V[c_sorted]
                out[start:end] = np.einsum("ij,ijk->ik", p_keep, V_cand)
            else:
                lp = log_prior[None, :] - d2 * inv_2var[None, :]
                lp -= np.max(lp, axis=1, keepdims=True)
                P_d = np.exp(np.maximum(lp, -50.0)).astype(np.float64)
                P_d /= np.maximum(np.sum(P_d, axis=1, keepdims=True), 1e-30)
                out[start:end] = P_d @ V

    return out[:, 0] if squeeze else out


def _weighted_moments_chunked(
    Z32: np.ndarray,
    w: np.ndarray,
    indices: np.ndarray,
    Z_gpu=None,
    w_gpu=None,
    torch_dev=None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact weighted mean, covariance, mass, and Kish n_eff in streaming chunks (CPU or GPU)."""
    n_idx = len(indices)
    K = Z32.shape[1]
    if Z_gpu is not None and n_idx >= 16384:
        import torch
        with torch.no_grad():
            idx_t = torch.as_tensor(indices, dtype=torch.long, device=torch_dev)
            w_sub = w_gpu[idx_t]
            mass = float(torch.sum(w_sub).item())
            w_sq = float(torch.sum(w_sub * w_sub).item())
            n_eff = (mass * mass) / max(w_sq, 1e-30)
            wn = w_sub / max(mass, 1e-30)
            s1 = torch.zeros(K, dtype=torch.float64, device=torch_dev)
            s2 = torch.zeros((K, K), dtype=torch.float64, device=torch_dev)
            ch = 131072
            for s in range(0, n_idx, ch):
                e = min(s + ch, n_idx)
                Zb = Z_gpu[idx_t[s:e]].to(torch.float64)
                wb = wn[s:e]
                s1 += wb @ Zb
                s2 += (Zb.T * wb) @ Zb
            mu = s1.cpu().numpy()
            cov = s2.cpu().numpy() - np.outer(mu, mu)
            cov = 0.5 * (cov + cov.T)
            return mu, cov, mass, n_eff

    wi = w[indices]
    mass = float(np.sum(wi))
    w_sq = float(np.sum(wi * wi))
    n_eff = (mass * mass) / max(w_sq, 1e-30)
    wn = wi / max(mass, 1e-30)
    if n_idx <= 65536:
        Zi = Z32[indices].astype(np.float64, copy=False)
        mu = wn @ Zi
        Xc = Zi - mu
        cov = (Xc.T * wn) @ Xc
    else:
        s1 = np.zeros(K, dtype=np.float64)
        s2 = np.zeros((K, K), dtype=np.float64)
        ch = 65536
        for s in range(0, n_idx, ch):
            e = min(s + ch, n_idx)
            Zb = Z32[indices[s:e]].astype(np.float64, copy=False)
            wb = wn[s:e]
            s1 += wb @ Zb
            s2 += (Zb.T * wb) @ Zb
        mu = s1
        cov = s2 - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    return mu, cov, mass, n_eff


def build_quantized_manifold(
    Z: np.ndarray,
    donor_labels: np.ndarray,
    device: str = "auto",
) -> QuantizedManifold:
    """
    Deterministic O(N K log M) donor-balanced Schwarz-BIC Ward-PCA quantization + streaming soft accumulation.
    Uses ONE unified split criterion (exact 1D Schwarz BIC > 0) across all manifold geometries.
    """
    Z32 = np.asarray(Z, dtype=np.float32)
    N, K = Z32.shape
    donor_labels = np.asarray(donor_labels, dtype=str)
    donor_names, donor_codes, donor_counts = np.unique(donor_labels, return_inverse=True, return_counts=True)
    donor_codes = donor_codes.astype(np.int32)
    D = len(donor_names)

    n_eff_donor = float(D / np.sum(1.0 / np.maximum(donor_counts.astype(np.float64), 1.0)))
    w = 1.0 / (float(D) * donor_counts[donor_codes].astype(np.float64))
    min_child_mass = 1.0 / max(n_eff_donor, 2.0)

    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None
    Z_gpu = None
    w_gpu = None
    if torch_dev is not None:
        import torch
        Z_gpu = torch.as_tensor(Z32, dtype=torch.float32, device=torch_dev)
        w_gpu = torch.as_tensor(w, dtype=torch.float64, device=torch_dev)

    root_idx = np.arange(N, dtype=np.int32)
    mu0, cov0, m0, ne0 = _weighted_moments_chunked(Z32, w, root_idx, Z_gpu, w_gpu, torch_dev)
    iso0 = max(float(np.trace(cov0)) / max(K, 1), 1e-12)
    nodes: list[TreeNode] = [
        TreeNode(node_id=0, parent=-1, depth=0, indices=root_idx, mass=m0, n_eff_node=ne0, centroid=mu0, iso_var=iso0)
    ]
    queue: list[tuple[int, np.ndarray]] = [(0, cov0)]

    while queue:
        nid, cov = queue.pop(0)
        node = nodes[nid]
        if node.mass < 2.0 * min_child_mass or len(node.indices) < 4:
            continue

        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        lam_max = float(eigvals[-1])
        if lam_max <= 1e-12:
            continue

        n_axes = min(3, K)
        axes = []
        for a_i in range(1, n_axes + 1):
            vec = eigvecs[:, -a_i].copy()
            if vec[int(np.argmax(np.abs(vec)))] < 0:
                vec = -vec
            axes.append(vec)
        axes_mat = np.column_stack(axes).astype(np.float32)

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
            res = _1d_ward_and_bic(projs[:, j], wi_node, node.n_eff_node, min_child_mass)
            if res is None:
                continue
            d_bic, cut = res
            if d_bic > best_bic:
                best_bic = d_bic
                best_axis = axes[j]
                best_cut = cut
                best_proj = projs[:, j]

        if best_axis is None or best_bic <= 0.0:
            continue

        left_mask = best_proj <= best_cut
        idx_L = node.indices[left_mask]
        idx_R = node.indices[~left_mask]
        if len(idx_L) < 2 or len(idx_R) < 2:
            continue

        muL, covL, mL, neL = _weighted_moments_chunked(Z32, w, idx_L, Z_gpu, w_gpu, torch_dev)
        muR, covR, mR, neR = _weighted_moments_chunked(Z32, w, idx_R, Z_gpu, w_gpu, torch_dev)
        isoL = max(float(np.trace(covL)) / max(K, 1), 1e-12)
        isoR = max(float(np.trace(covR)) / max(K, 1), 1e-12)

        idL = len(nodes)
        idR = idL + 1
        node.left = idL
        node.right = idR
        node.split_axis = best_axis
        node.split_thresh = best_cut
        node.indices = None

        nodes.append(TreeNode(node_id=idL, parent=nid, depth=node.depth + 1, indices=idx_L, mass=mL, n_eff_node=neL, centroid=muL, iso_var=isoL))
        nodes.append(TreeNode(node_id=idR, parent=nid, depth=node.depth + 1, indices=idx_R, mass=mR, n_eff_node=neR, centroid=muR, iso_var=isoR))
        queue.append((idL, covL))
        queue.append((idR, covR))

    del Z_gpu, w_gpu

    leaf_node_ids = []
    leaf_centroids = []
    leaf_iso_vars = []
    leaf_masses = []
    cell_leaf_hard = np.empty(N, dtype=np.int32)
    for node in nodes:
        if node.left == -1 and node.right == -1:
            lid = len(leaf_node_ids)
            node.leaf_id = lid
            leaf_node_ids.append(node.node_id)
            leaf_centroids.append(node.centroid)
            leaf_iso_vars.append(node.iso_var)
            leaf_masses.append(node.mass)
            cell_leaf_hard[node.indices] = lid
            node.indices = None

    M = len(leaf_node_ids)
    leaf_centroids_arr = np.vstack(leaf_centroids)
    leaf_iso_vars_arr = np.array(leaf_iso_vars, dtype=np.float64)
    leaf_masses_arr = np.array(leaf_masses, dtype=np.float64)
    leaf_masses_arr /= np.sum(leaf_masses_arr)

    q_cand = min(M, max(16, int(math.ceil(2.0 * math.log2(M + 2)))))
    mass_cut = 1.0 - 1.0 / max(n_eff_donor, 2.0)

    if M == 1:
        C_leaf = donor_counts.astype(np.float64)[:, None]
        C2_leaf = C_leaf.copy()
        G = np.ones((1, 1), dtype=np.float64)
    elif torch_dev is not None:
        C_leaf, C2_leaf, G, cell_leaf_hard = _streaming_accumulate_cuda(
            Z32, leaf_centroids_arr, leaf_iso_vars_arr, leaf_masses_arr, w, donor_codes, D, q_cand, mass_cut, torch_dev
        )
    else:
        C_leaf, C2_leaf, G, cell_leaf_hard = _streaming_accumulate_cpu(
            Z32, leaf_centroids_arr, leaf_iso_vars_arr, leaf_masses_arr, w, donor_codes, D, q_cand, mass_cut
        )

    kappa_leaf = np.where(C_leaf > 1e-12, np.clip(C2_leaf / np.maximum(C_leaf, 1e-12), 1e-4, 1.0), 1.0)
    return QuantizedManifold(
        nodes=nodes,
        leaf_node_ids=np.array(leaf_node_ids, dtype=np.int32),
        leaf_centroids=leaf_centroids_arr,
        leaf_iso_vars=leaf_iso_vars_arr,
        leaf_masses=leaf_masses_arr,
        cell_leaf_hard=cell_leaf_hard,
        donor_codes=donor_codes,
        donor_names=donor_names,
        donor_counts=donor_counts,
        n_eff_donor=n_eff_donor,
        cell_weights=w,
        C_leaf=C_leaf,
        C2_leaf=C2_leaf,
        kappa_leaf=kappa_leaf,
        gram_leaves=G,
        q_cand=q_cand,
        mass_cut=mass_cut,
    )
