"""Comprehensive unit, statistical, determinism, and CPU/CUDA tests for Fulcrum."""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest
import fulcrum as fl


def _make_toy_cohort(
    seed: int = 0,
    n_donors: int = 16,
    n_clusters: int = 8,
    n_dim: int = 15,
    n_genes: int = 80,
    expand_ct0: float = 1.0,
    base_ct0: float = 0.125,
    intrinsic_ct1: float = 0.0,
    sparse_x: bool = True,
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, size=(n_clusters, n_dim))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    gene_base = rng.normal(0, 0.3, size=(n_clusters, n_genes))
    shift_vec = np.zeros(n_genes)
    shift_vec[:20] = 1.2

    rem = (1.0 - base_ct0) / (n_clusters - 1)
    abs_ctrl = np.array([base_ct0] + [rem] * (n_clusters - 1))
    abs_case = abs_ctrl.copy()
    abs_case[0] *= expand_ct0

    X_emb, X_expr, d_list, c_list, b_list, a_list, ct_list = [], [], [], [], [], [], []
    for d in range(n_donors):
        cond = 1 if d >= n_donors // 2 else 0
        batch = d % 2
        age = float(40.0 + 2.0 * d + rng.normal(0, 5.0))
        nd = int(rng.integers(300, 900))
        base = abs_case if cond == 1 else abs_ctrl
        p = base * np.exp(rng.normal(0, 0.18, size=n_clusters))
        p /= p.sum()
        assign = rng.choice(n_clusters, size=nd, p=p)
        emb = centers[assign] + rng.normal(0, 1.0, size=(nd, n_dim))
        expr = gene_base[assign] + rng.normal(0, 0.12, size=(1, n_genes)) + rng.normal(0, 0.4, size=(nd, n_genes))
        if intrinsic_ct1 > 0 and cond == 1:
            expr[assign == 1] += intrinsic_ct1 * shift_vec
        X_emb.append(emb.astype(np.float32))
        X_expr.append(expr.astype(np.float32))
        d_list.append(np.full(nd, f"D{d:02d}"))
        c_list.append(np.full(nd, "case" if cond == 1 else "ctrl"))
        b_list.append(np.full(nd, f"B{batch}"))
        a_list.append(np.full(nd, age, dtype=np.float32))
        ct_list.append(np.array([f"CT{k}" for k in assign]))

    X_mat = np.vstack(X_expr)
    if sparse_x:
        X_mat = sp.csr_matrix(X_mat)
    obs = pd.DataFrame({
        "donor": np.concatenate(d_list),
        "condition": pd.Categorical(np.concatenate(c_list), categories=["ctrl", "case"]),
        "batch": pd.Categorical(np.concatenate(b_list)),
        "age": np.concatenate(a_list),
        "cell_type": np.concatenate(ct_list),
    })
    adata = ad.AnnData(X=X_mat, obs=obs)
    adata.obsm["X_pca"] = np.vstack(X_emb)
    adata.var_names = [f"G{i}" for i in range(n_genes)]
    return adata


def test_determinism_cpu():
    adata = _make_toy_cohort(seed=1, expand_ct0=3.0)
    r1 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", seed=42, device="cpu", copy=True)
    r2 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", seed=42, device="cpu", copy=True)
    np.testing.assert_array_equal(r1.da_lfc, r2.da_lfc)
    np.testing.assert_array_equal(r1.da_fdr, r2.da_fdr)
    np.testing.assert_array_equal(r1.da_sig, r2.da_sig)


def test_closure_trap_invariance():
    # Extreme 50% -> 83.3% (5x expansion of CT0, 7 unchanged clusters)
    adata = _make_toy_cohort(seed=2, n_donors=18, n_clusters=8, expand_ct0=5.0, base_ct0=0.50)
    r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu")
    ct0 = (adata.obs["cell_type"] == "CT0").values
    unch = ~ct0
    assert r.da_sig[ct0].mean() >= 0.95
    assert r.da_sig[unch].mean() <= 0.05
    assert abs(float(np.median(r.da_lfc[unch]))) < 0.35
    assert float(np.median(r.da_lfc[ct0])) > 1.5


def test_abundance_vs_intrinsic_decomposition():
    # Mixed: CT0 expands 3.5x (pure abundance), CT1 has pure intrinsic shift (20 DE genes), CT2..7 unchanged
    adata = _make_toy_cohort(seed=3, n_donors=18, expand_ct0=3.5, intrinsic_ct1=1.2, sparse_x=True)
    r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, seed=0, device="cpu")
    ct0 = (adata.obs["cell_type"] == "CT0").values
    ct1 = (adata.obs["cell_type"] == "CT1").values
    other = ~(ct0 | ct1)

    assert r.da_sig[ct0].mean() >= 0.90
    assert r.da_sig[ct1].mean() <= 0.05
    assert r.da_sig[other].mean() <= 0.05

    assert r.state_sig[ct1].mean() >= 0.90
    assert r.state_sig[ct0].mean() <= 0.05
    assert r.state_sig[other].mean() <= 0.05

    gt = r.gene_table(20)
    top20_true = sum(1 for g in gt["gene"] if int(g[1:]) < 20)
    assert top20_true >= 18


def test_continuous_covariate_and_small_d_regime():
    # Tests Regime 2 (continuous covariate age -> Mammen wild H0-PLN bootstrap)
    adata = _make_toy_cohort(seed=4, n_donors=14, expand_ct0=3.5)
    r = fl.fit(adata, design="~ condition + batch + age", sample_key="donor", contrast="condition", seed=0, device="cpu")
    assert r.calibration_regime == "latent_wild_mammen_pln_bootstrap"
    ct0 = (adata.obs["cell_type"] == "CT0").values
    assert r.da_sig[ct0].mean() >= 0.90
    assert r.da_sig[~ct0].mean() <= 0.05


def test_anndata_obs_uns_and_dense_x():
    adata = _make_toy_cohort(seed=5, n_donors=12, expand_ct0=3.0, intrinsic_ct1=1.0, sparse_x=False)
    r = fl.fit(adata, design="~ condition", sample_key="donor", test_intrinsic=True, align="none", seed=0, device="cpu")
    for col in ["fulcrum_da_lfc", "fulcrum_da_fdr", "fulcrum_da_score", "fulcrum_da_sig", "fulcrum_state_score", "fulcrum_state_fdr", "fulcrum_state_sig"]:
        assert col in adata.obs
    assert "fulcrum" in adata.uns
    assert not r.did_align


def test_cuda_parity_if_available():
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")

    # Generate genuine >50k-cell multi-donor cohort (exercising CUDA streaming path cleanly, no duplicated clones)
    rng = np.random.default_rng(6)
    D, K, n_cl = 40, 15, 8
    centers = rng.normal(0, 1, size=(n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    abs_ctrl = np.ones(n_cl) / n_cl
    abs_case = abs_ctrl.copy()
    abs_case[0] *= 3.5
    Z_list, s_list = [], []
    meta_rows = []
    for d in range(D):
        cond = 1 if d >= D // 2 else 0
        nd = 1400
        base = abs_case if cond == 1 else abs_ctrl
        p = base * np.exp(rng.normal(0, 0.18, size=n_cl))
        p /= p.sum()
        assign = rng.choice(n_cl, size=nd, p=p)
        Z_list.append((centers[assign] + rng.normal(0, 1.0, size=(nd, K))).astype(np.float32))
        s_list.append(np.full(nd, f"D{d:02d}"))
        meta_rows.append({"donor": f"D{d:02d}", "condition": "case" if cond == 1 else "ctrl", "batch": f"B{d % 2}"})
    Z_big = np.vstack(Z_list)
    s_big = np.concatenate(s_list)
    meta = pd.DataFrame(meta_rows).set_index("donor")
    meta["condition"] = pd.Categorical(meta["condition"], categories=["ctrl", "case"])
    meta["batch"] = pd.Categorical(meta["batch"])

    r_cpu = fl.fit_arrays(Z_big, s_big, meta, design="~ condition + batch", contrast="condition", seed=0, device="cpu")
    r_gpu1 = fl.fit_arrays(Z_big, s_big, meta, design="~ condition + batch", contrast="condition", seed=0, device="cuda")
    r_gpu2 = fl.fit_arrays(Z_big, s_big, meta, design="~ condition + batch", contrast="condition", seed=0, device="cuda")
    corr = float(np.corrcoef(r_cpu.da_lfc, r_gpu1.da_lfc)[0, 1])
    assert corr > 0.999
    assert float(np.mean(r_cpu.da_sig == r_gpu1.da_sig)) > 0.99
    assert float(np.max(np.abs(r_gpu1.da_lfc - r_gpu2.da_lfc))) < 1e-6


def test_coupled_embedding_intrinsic_shift_alignment():
    """Pure intrinsic shift displaced 2.5 per-axis SDs in the normal bundle aligns via WFR."""
    rng = np.random.default_rng(42)
    n_cl, K, D, G = 8, 20, 16, 100
    centers = rng.normal(0, 1, size=(n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 10.0
    disp_vec = rng.normal(0, 1, size=(K,))
    disp_vec = disp_vec / np.linalg.norm(disp_vec) * 2.5
    gene_base = rng.normal(0, 0.3, size=(n_cl, G))
    shift_g = np.zeros(G)
    shift_g[:30] = 1.5

    X_emb, X_ex, d_l, c_l, ct_l = [], [], [], [], []
    for d in range(D):
        cond = 1 if d >= D // 2 else 0
        nd = 500
        assign = rng.choice(n_cl, size=nd)
        emb = centers[assign] + rng.normal(0, 1.0, size=(nd, K))
        expr = gene_base[assign] + rng.normal(0, 0.4, size=(nd, G))
        if cond == 1:
            m1 = assign == 1
            emb[m1] += disp_vec[None, :]
            expr[m1] += shift_g[None, :]
        X_emb.append(emb.astype(np.float32))
        X_ex.append(expr.astype(np.float32))
        d_l.append(np.full(nd, f"D{d:02d}"))
        c_l.append(np.full(nd, "case" if cond == 1 else "ctrl"))
        ct_l.append(np.array([f"CT{k}" for k in assign]))

    ad_c = ad.AnnData(
        X=np.vstack(X_ex),
        obs=pd.DataFrame({
            "donor": np.concatenate(d_l),
            "condition": pd.Categorical(np.concatenate(c_l), categories=["ctrl", "case"]),
            "ct": np.concatenate(ct_l),
        }),
    )
    ad_c.obsm["X_pca"] = np.vstack(X_emb)
    r = fl.fit(ad_c, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, align="auto", seed=0, device="cpu")
    m_ct1 = (ad_c.obs["ct"] == "CT1").values
    assert r.did_align
    assert r.da_sig[m_ct1].mean() <= 0.05
    assert r.state_sig[m_ct1].mean() >= 0.95


def test_denovo_birth_index():
    """Completely unmatched de novo population receives high continuous birth_index."""
    rng = np.random.default_rng(7)
    centers = rng.normal(0, 1, size=(5, 16))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 8.0
    X_emb, d_l, c_l, is_dn = [], [], [], []
    for d in range(6):
        assign = rng.choice(5, size=350)
        emb = centers[assign] + rng.normal(0, 1.0, size=(350, 16))
        dn = np.zeros(350, dtype=bool)
        if d == 5:
            dn_emb = np.zeros((100, 16))
            dn_emb[:, 0] = 35.0
            dn_emb += rng.normal(0, 1.0, size=(100, 16))
            emb = np.vstack([emb, dn_emb])
            dn = np.concatenate([dn, np.ones(100, dtype=bool)])
        X_emb.append(emb.astype(np.float32))
        d_l.append(np.full(len(emb), f"D{d}"))
        c_l.append(np.full(len(emb), "case" if d >= 3 else "ctrl"))
        is_dn.append(dn)
    ad_dn = ad.AnnData(
        X=np.zeros((sum(len(x) for x in X_emb), 2), dtype=np.float32),
        obs=pd.DataFrame({"donor": np.concatenate(d_l), "condition": pd.Categorical(np.concatenate(c_l), categories=["ctrl", "case"])}),
    )
    ad_dn.obsm["X_pca"] = np.vstack(X_emb)
    r = fl.fit(ad_dn, design="~ condition", sample_key="donor", contrast="condition", align="auto", seed=0, device="cpu")
    dn_mask = np.concatenate(is_dn)
    assert float(r.birth_index[dn_mask].mean()) > 0.4
    assert float(r.birth_index[~dn_mask].mean()) < 0.1


def test_api_validation_and_safety():
    """Verify exact contrast matching, multi-level error, intercept-only error, donor-constancy check, integer meta, X_scVI."""
    adata = _make_toy_cohort(seed=9, n_donors=12, expand_ct0=3.0)
    # Integer sample_meta index in fit_arrays
    d_names = np.sort(adata.obs["donor"].unique())
    d_map = {n: i for i, n in enumerate(d_names)}
    int_ids = adata.obs["donor"].map(d_map).values
    meta_int = adata.obs.groupby("donor", observed=True)[["condition", "batch"]].first().loc[d_names]
    meta_int.index = np.arange(len(d_names))
    r_int = fl.fit_arrays(adata.obsm["X_pca"], int_ids, meta_int, design="~ condition + batch", contrast="condition", device="cpu")
    assert len(r_int.da_lfc) == adata.n_obs

    # X_scVI auto-detection
    ad_scvi = ad.AnnData(X=adata.X, obs=adata.obs.copy())
    ad_scvi.obsm["X_scVI"] = adata.obsm["X_pca"]
    r_scvi = fl.fit(ad_scvi, design="~ condition", sample_key="donor", device="cpu")
    assert len(r_scvi.da_lfc) == adata.n_obs

    # Substring contrast safety: batch_condition must not match contrast="condition"
    ad_sub = adata.copy()
    ad_sub.obs["batch_condition"] = ad_sub.obs["batch"]
    r_sub = fl.fit(ad_sub, design="~ batch_condition + condition", sample_key="donor", contrast="condition", device="cpu")
    assert "batch_condition" not in r_sub.contrast_name and "condition" in r_sub.contrast_name

    # Patsy C(...) delimiter safety: C(condition_type) must not collide with contrast="condition"
    ad_sub.obs["condition_type"] = ad_sub.obs["batch"]
    r_csub = fl.fit(ad_sub, design="~ C(condition_type) + C(condition)", sample_key="donor", contrast="condition", device="cpu")
    assert "condition_type" not in r_csub.contrast_name and "C(condition)" in r_csub.contrast_name

    # Multi-level categorical raises ValueError
    ad_3 = adata.copy()
    ad_3.obs["level3"] = pd.Categorical(["A" if int(d[1:]) < 4 else ("B" if int(d[1:]) < 8 else "C") for d in ad_3.obs["donor"]])
    with pytest.raises(ValueError, match="multiple design columns"):
        fl.fit(ad_3, design="~ level3", sample_key="donor", contrast="level3", device="cpu")

    # Intercept-only raises ValueError
    with pytest.raises(ValueError, match="only an intercept"):
        fl.fit(adata, design="~ 1", sample_key="donor", device="cpu")

    # Non-donor-constant covariate raises ValueError
    ad_nc = adata.copy()
    ad_nc.obs["cell_var"] = np.arange(ad_nc.n_obs, dtype=float)
    with pytest.raises(ValueError, match="not constant within sample_key"):
        fl.fit(ad_nc, design="~ condition + cell_var", sample_key="donor", device="cpu")
