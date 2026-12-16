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
    # Mixed (20 consecutive seeds 0..19 for DA calibration; 3 seeds for full intrinsic + gene recovery)
    da_ct0, da_ct1, da_oth, st_ct1, st_ct0, st_oth, g_hits = [], [], [], [], [], [], []
    for s in range(20):
        adata = _make_toy_cohort(seed=s, n_donors=18, expand_ct0=3.5, intrinsic_ct1=1.2, sparse_x=True)
        r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=(s < 3), seed=0, device="cpu")
        ct0 = (adata.obs["cell_type"] == "CT0").values
        ct1 = (adata.obs["cell_type"] == "CT1").values
        other = ~(ct0 | ct1)
        da_ct0.append(float(r.da_sig[ct0].mean()))
        da_ct1.append(float(r.da_sig[ct1].mean()))
        da_oth.append(float(r.da_sig[other].mean()))
        if s < 3:
            st_ct1.append(float(r.state_sig[ct1].mean()))
            st_ct0.append(float(r.state_sig[ct0].mean()))
            st_oth.append(float(r.state_sig[other].mean()))
            gt = r.gene_table(20)
            g_hits.append(sum(1 for g in gt["gene"] if int(g[1:]) < 20))

    assert float(np.mean(da_ct0)) >= 0.95
    assert sum(x > 0.05 for x in da_ct1) <= 2  # <= 2/20 false hits on unchanged CT1 at alpha=0.05
    assert float(np.mean(da_oth)) <= 0.05
    assert float(np.mean(st_ct1)) >= 0.90
    assert float(np.mean(st_ct0)) <= 0.05
    assert float(np.mean(st_oth)) <= 0.05
    assert float(np.mean(g_hits)) >= 14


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
    """Pure intrinsic shift displaced 2.5 per-axis SDs in the normal bundle aligns via WFR across multiple seeds."""
    da_fps_none, da_fps_auto, st_tprs, st_fps_other, aligned_count = [], [], [], [], 0
    for s in range(5):
        rng = np.random.default_rng(10 + s)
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
        m_ct1 = (ad_c.obs["ct"] == "CT1").values
        r_no = fl.fit(ad_c, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=False, align="none", seed=0, device="cpu", copy=True)
        r_al = fl.fit(ad_c, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, align="auto", seed=0, device="cpu", copy=True)
        da_fps_none.append(float(r_no.da_sig[m_ct1].mean()))
        da_fps_auto.append(float(r_al.da_sig[m_ct1].mean()))
        st_tprs.append(float(r_al.state_sig[m_ct1].mean()))
        st_fps_other.append(float(r_al.state_sig[~m_ct1].mean()))
        aligned_count += int(r_al.did_align)

    assert aligned_count == 5
    assert float(np.mean(da_fps_none)) >= 0.95
    assert float(np.mean(da_fps_auto)) <= 0.02
    assert float(np.median(da_fps_auto)) <= 0.05
    assert float(np.mean(st_tprs)) >= 0.99
    assert float(np.mean(st_fps_other)) <= 0.02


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


def test_nan_covariate_and_multilevel_default_errors():
    """Verify clear ValueError on NaN covariates and on multi-level first factor when contrast=None."""
    adata = _make_toy_cohort(seed=11, n_donors=12, expand_ct0=2.5)
    # Multi-level first factor with contrast=None must raise ValueError
    ad_3 = adata.copy()
    ad_3.obs["stage"] = pd.Categorical(["S1" if int(d[1:]) < 4 else ("S2" if int(d[1:]) < 8 else "S3") for d in ad_3.obs["donor"]])
    with pytest.raises(ValueError, match="multi-level factor"):
        fl.fit(ad_3, design="~ stage + batch", sample_key="donor", contrast=None, device="cpu")

    # NaN covariate must raise clear ValueError (not opaque shape mismatch)
    ad_nan = adata.copy()
    d0_mask = (ad_nan.obs["donor"] == "D00").values
    age_vals = ad_nan.obs["age"].astype(float).values.copy()
    age_vals[d0_mask] = np.nan
    ad_nan.obs["age"] = age_vals
    with pytest.raises(ValueError, match="missing/NaN"):
        fl.fit(ad_nan, design="~ condition + age", sample_key="donor", contrast="condition", device="cpu")


def test_smooth_wfr_stability_on_aligned_null():
    """Smooth James-Stein WFR shrinkage must keep displacement tiny and call zero false DA on a clean aligned null."""
    adata = _make_toy_cohort(seed=12, n_donors=18, expand_ct0=1.0)
    r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", align="auto", seed=0, device="cpu")
    assert float(np.mean(r.normal_disp)) <= 0.25
    assert not r.da_sig.any()


def test_rank_revealing_intrinsic_localized_group():
    """Leaves present in only one nuisance group (zero dummy columns for other groups) must still be testable."""
    rng = np.random.default_rng(13)
    # 2 disjoint groups (G0 and G1 in separate embedding regions), 8 donors per group (4 ctrl, 4 case)
    X_emb, X_ex, d_l, c_l, g_l = [], [], [], [], []
    shift_g = np.zeros(60); shift_g[:15] = 2.0
    for grp_i in range(2):
        center = np.zeros(12); center[0] = 15.0 * grp_i
        for rep in range(8):
            cond = 1 if rep >= 4 else 0
            nd = 300
            emb = center[None, :] + rng.normal(0, 1.0, size=(nd, 12))
            expr = rng.normal(0, 0.4, size=(nd, 60))
            if cond == 1:
                expr += shift_g[None, :]
            X_emb.append(emb.astype(np.float32)); X_ex.append(expr.astype(np.float32))
            d_l.append(np.full(nd, f"G{grp_i}_D{rep}"))
            c_l.append(np.full(nd, "case" if cond == 1 else "ctrl"))
            g_l.append(np.full(nd, f"G{grp_i}"))
    ad_loc = ad.AnnData(
        X=np.vstack(X_ex),
        obs=pd.DataFrame({
            "donor": np.concatenate(d_l),
            "condition": pd.Categorical(np.concatenate(c_l), categories=["ctrl", "case"]),
            "group": pd.Categorical(np.concatenate(g_l)),
        }),
    )
    ad_loc.obsm["X_pca"] = np.vstack(X_emb)
    ad_loc.var_names = [f"Gene{i}" for i in range(60)]
    r = fl.fit(ad_loc, design="~ condition + group", sample_key="donor", contrast="condition", test_intrinsic=True, seed=0, device="cpu")
    assert r.state_sig.mean() >= 0.80
    top15 = set(r.gene_table(15)["gene"])
    assert len(top15 & {f"Gene{i}" for i in range(15)}) >= 13

    # Expected combinatorial floor on stratified 3v3 (only C(6,3)/2 = 10 distinct within-group permutations -> p_min >= 0.10):
    # Localized leaves are still evaluated (large F) while exact permutation stays conservative (no false inflation).
    X_e3, X_x3, d3, c3, g3 = [], [], [], [], []
    for grp_i in range(2):
        center = np.zeros(12); center[0] = 15.0 * grp_i
        for rep in range(6):
            cond = 1 if rep >= 3 else 0
            nd = 300
            X_e3.append((center[None, :] + rng.normal(0, 1.0, size=(nd, 12))).astype(np.float32))
            ex3 = rng.normal(0, 0.4, size=(nd, 60))
            if cond == 1:
                ex3 += shift_g[None, :]
            X_x3.append(ex3.astype(np.float32))
            d3.append(np.full(nd, f"G{grp_i}_D{rep}"))
            c3.append(np.full(nd, "case" if cond == 1 else "ctrl"))
            g3.append(np.full(nd, f"G{grp_i}"))
    ad_3v3 = ad.AnnData(
        X=np.vstack(X_x3),
        obs=pd.DataFrame({"donor": np.concatenate(d3), "condition": pd.Categorical(np.concatenate(c3), categories=["ctrl", "case"]), "group": pd.Categorical(np.concatenate(g3))}),
    )
    ad_3v3.obsm["X_pca"] = np.vstack(X_e3)
    r3 = fl.fit(ad_3v3, design="~ condition + group", sample_key="donor", contrast="condition", test_intrinsic=True, seed=0, device="cpu")
    assert float(r3.leaf_table["state_f_stat"].max()) > 50.0
    assert r3.intrinsic.calibration_regime == "exact_stratified_permutation" 


def test_nonfinite_input_errors():
    """Verify clear ValueError on NaN/inf in embedding Z or inf in design covariate."""
    adata = _make_toy_cohort(seed=14, n_donors=10, expand_ct0=2.0)
    ad_z = adata.copy()
    ad_z.obsm["X_pca"] = ad_z.obsm["X_pca"].copy()
    ad_z.obsm["X_pca"][0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        fl.fit(ad_z, design="~ condition", sample_key="donor", device="cpu")

    ad_inf = adata.copy()
    d0 = (ad_inf.obs["donor"] == "D00").values
    vals = ad_inf.obs["age"].astype(float).values.copy()
    vals[d0] = np.inf
    ad_inf.obs["age"] = vals
    with pytest.raises(ValueError, match="non-finite"):
        fl.fit(ad_inf, design="~ condition + age", sample_key="donor", contrast="condition", device="cpu")


def test_partial_null_intrinsic_fdr_and_cross_species_isolation():
    """Verify partial-null intrinsic FDR stays calibrated at D=6 and single-species leaves do not borrow across species."""
    rg = np.random.default_rng(77)
    n_cl, K, D, G = 8, 15, 6, 120
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rg.normal(0, 0.3, (n_cl, G))
    sh = np.zeros(G)
    sh[:25] = 2.0
    Xe, Xx, dl, cl, tl = [], [], [], [], []
    for d in range(D):
        cond = 1 if d >= 3 else 0
        ass = rg.choice(n_cl, size=400)
        emb = cents[ass] + rg.normal(0, 1.0, (400, K))
        ex = gbase[ass] + rg.normal(0, 0.35, (400, G)) + rg.normal(0, 0.1, (1, G))
        if cond == 1:
            ex[ass < 4] += sh[None, :]
        Xe.append(emb.astype(np.float32))
        Xx.append(ex.astype(np.float32))
        dl.append(np.full(400, f"D{d}"))
        cl.append(np.full(400, "case" if cond else "ctrl"))
        tl.append(ass < 4)
    ad_pn = ad.AnnData(
        X=np.vstack(Xx),
        obs=pd.DataFrame({"donor": np.concatenate(dl), "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}),
    )
    ad_pn.obsm["X_pca"] = np.vstack(Xe)
    r_pn = fl.fit(ad_pn, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, seed=0, device="cpu")
    true_sh = np.concatenate(tl)
    assert r_pn.state_sig[true_sh].mean() >= 0.85
    assert r_pn.state_sig[~true_sh].mean() <= 0.05

    # 4-species cohort (8 samples/species, P_dim=5): 1 shifted species + 3 null species -> zero cross-species sibling bleed!
    Xe2, Xx2, dl2, cl2, spl2 = [], [], [], [], []
    for sp_i in range(4):
        c_sp = np.zeros(12)
        c_sp[sp_i] = 12.0
        for rep in range(6):
            cond = 1 if rep >= 3 else 0
            nd = 180
            emb = c_sp[None, :] + rg.normal(0, 1.0, (nd, 12))
            ex = rg.normal(0, 0.4, (nd, 80))
            if sp_i == 0 and cond == 1:
                ex[:, :20] += 2.0
            Xe2.append(emb.astype(np.float32))
            Xx2.append(ex.astype(np.float32))
            dl2.append(np.full(nd, f"S{sp_i}_D{rep}"))
            cl2.append(np.full(nd, "case" if cond else "ctrl"))
            spl2.append(np.full(nd, f"SP{sp_i}"))
    ad_sp = ad.AnnData(
        X=np.vstack(Xx2),
        obs=pd.DataFrame({
            "donor": np.concatenate(dl2),
            "condition": pd.Categorical(np.concatenate(cl2), categories=["ctrl", "case"]),
            "species": pd.Categorical(np.concatenate(spl2)),
        }),
    )
    ad_sp.obsm["X_pca"] = np.vstack(Xe2)
    r_sp = fl.fit(ad_sp, design="~ condition + species", sample_key="donor", contrast="condition", test_intrinsic=True, seed=0, device="cpu")
    null_sp = (ad_sp.obs["species"] != "SP0").values
    assert r_sp.state_sig[null_sp].mean() <= 0.05
    assert not r_sp.da_sig.any()  # Equal-count species-exclusive null must not trigger on float rounding noise


def test_strict_parameter_and_xexpr_validation():
    """Verify clear ValueError on NaN/inf in X_expr (dense and sparse) and invalid align/device/alpha/n_draws."""
    adata = _make_toy_cohort(seed=15, n_donors=10, expand_ct0=2.0)
    with pytest.raises(ValueError, match="align"):
        fl.fit(adata, design="~ condition", sample_key="donor", align="bogus", device="cpu")
    with pytest.raises(ValueError, match="device"):
        fl.fit(adata, design="~ condition", sample_key="donor", device="tpu")
    with pytest.raises(ValueError, match="alpha"):
        fl.fit(adata, design="~ condition", sample_key="donor", alpha=1.5, device="cpu")
    with pytest.raises(ValueError, match="n_draws"):
        fl.fit(adata, design="~ condition", sample_key="donor", n_draws=0, device="cpu")

    ad_bad_sp = adata.copy()
    X_sp = ad_bad_sp.X.tocsr().copy()
    X_sp.data[0] = np.nan
    ad_bad_sp.X = X_sp
    with pytest.raises(ValueError, match="NaN or infinite"):
        fl.fit(ad_bad_sp, design="~ condition", sample_key="donor", test_intrinsic=True, device="cpu")

    ad_bad_dn = adata.copy()
    X_dn = ad_bad_dn.X.toarray()
    X_dn[0, 0] = np.inf
    ad_bad_dn.X = X_dn
    with pytest.raises(ValueError, match="NaN or infinite"):
        fl.fit(ad_bad_dn, design="~ condition", sample_key="donor", test_intrinsic=True, device="cpu")


def test_majority_shifted_manifold_unconstrained_pi0():
    """Removing the pi0 >= 0.5 clamp allows pi0_hat to drop cleanly below 0.5 when >50% of clusters shift."""
    rng = np.random.default_rng(21)
    n_cl, K, D = 8, 15, 16
    centers = rng.normal(0, 1, size=(n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 7.0
    # 6 of 8 clusters shift in opposite directions (3 up 4x, 3 down 4x), 2 unchanged -> pi0 < 0.5!
    abs_ctrl = np.full(n_cl, 1.0 / n_cl)
    abs_case = abs_ctrl.copy()
    abs_case[:3] *= 4.0
    abs_case[3:6] *= 0.25
    abs_case /= abs_case.sum()
    Xe, dl, cl = [], [], []
    for d in range(D):
        cond = 1 if d >= D // 2 else 0
        nd = 500
        p = (abs_case if cond else abs_ctrl) * np.exp(rng.normal(0, 0.12, n_cl))
        p /= p.sum()
        ass = rng.choice(n_cl, size=nd, p=p)
        Xe.append((centers[ass] + rng.normal(0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, "case" if cond else "ctrl"))
    ad_m = ad.AnnData(
        X=np.zeros((D * 500, 4), dtype=np.float32),
        obs=pd.DataFrame({"donor": np.concatenate(dl), "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}),
    )
    ad_m.obsm["X_pca"] = np.vstack(Xe)
    r = fl.fit(ad_m, design="~ condition", sample_key="donor", contrast="condition", seed=0, device="cpu")
    assert r.pi0_hat < 0.5
    assert r.da_sig.mean() >= 0.50


def test_extreme_pure_abundance_does_not_trigger_state_shift():
    """Verify 100x pure abundance expansion with zero expression shift does not cause false state_sig calls."""
    rg = np.random.default_rng(305)
    n_cl, K, D, G = 8, 12, 16, 100
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rg.normal(0, 0.4, (n_cl, G))
    Xe, Xx, dl, cl, c0m = [], [], [], [], []
    for d in range(D):
        cond = 1 if d >= 8 else 0
        p = np.full(n_cl, 1.0 / n_cl)
        if cond == 0:
            p[0] = 1.0 / (n_cl * 100.0)
        p /= p.sum()
        nd = 800
        ass = rg.choice(n_cl, size=nd, p=p)
        Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
        Xx.append((gbase[ass] + rg.normal(0, 0.5, (nd, G))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, "case" if cond else "ctrl"))
        c0m.append(ass == 0)
    a = ad.AnnData(
        X=np.vstack(Xx),
        obs=pd.DataFrame({"donor": np.concatenate(dl), "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}),
    )
    a.obsm["X_pca"] = np.vstack(Xe)
    r = fl.fit(a, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, seed=0, device="cpu")
    assert r.da_sig[np.concatenate(c0m)].mean() >= 0.90
    assert r.state_sig[np.concatenate(c0m)].mean() <= 0.05


def test_qvalues_independent_of_alpha_and_bool_n_draws_rejected():
    """Verify FDR q-values do not depend on alpha (including at D=6) and bool n_draws raises ValueError."""
    adata = _make_toy_cohort(seed=18, n_donors=6, expand_ct0=2.5, intrinsic_ct1=1.5)
    r05 = fl.fit(adata, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, test_intrinsic=True, seed=0, device="cpu", copy=True)
    r10 = fl.fit(adata, design="~ condition", sample_key="donor", contrast="condition", alpha=0.10, test_intrinsic=True, seed=0, device="cpu", copy=True)
    assert np.allclose(r05.da_fdr, r10.da_fdr, atol=1e-12)
    assert np.allclose(r05.state_fdr, r10.state_fdr, atol=1e-12)
    with pytest.raises(ValueError, match="n_draws"):
        fl.fit(adata, design="~ condition", sample_key="donor", n_draws=True, device="cpu")


def test_small_paired_state_null_calibration():
    """Verify Langsrud orthogonal-subspace rotation keeps 2-, 3-, and 4-pair state nulls calibrated."""
    for npairs in (2, 3, 4):
        hits = 0
        n_seeds = 25
        for s in range(n_seeds):
            rg = np.random.default_rng(4000 + 100 * npairs + s)
            n_cl, K, G = 4, 10, 40
            cents = rg.normal(0, 1, (n_cl, K))
            cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
            Xe, Xx, dl, cl, pl = [], [], [], [], []
            for p in range(npairs):
                peff = rg.normal(0, 0.6, (1, G))
                for cond in (0, 1):
                    nd = 120
                    ass = rg.choice(n_cl, nd)
                    seff = rg.normal(0, 0.25, (1, G))
                    Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
                    Xx.append((peff + seff + rg.normal(0, 0.4, (nd, G))).astype(np.float32))
                    dl.append(np.full(nd, f"P{p}_{cond}"))
                    cl.append(np.full(nd, "case" if cond else "ctrl"))
                    pl.append(np.full(nd, f"P{p}"))
            a = ad.AnnData(
                X=np.vstack(Xx),
                obs=pd.DataFrame({
                    "donor": np.concatenate(dl),
                    "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                    "pair": pd.Categorical(np.concatenate(pl)),
                }),
            )
            a.obsm["X_pca"] = np.vstack(Xe)
            r = fl.fit(a, design="~ condition + pair", sample_key="donor", contrast="condition", test_intrinsic=True, seed=s, device="cpu")
            assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
            hits += int(r.state_sig.sum() > 0)
        assert hits <= 4, f"Paired {npairs}-pair null anti-conservative: {hits}/{n_seeds}"


def test_behrens_fisher_unequal_variance_state_calibration():
    """Verify Chung-Romano HC2-Welch studentization calibrates unbalanced unequal-variance state nulls."""
    for nb, ns, with_age in [(9, 3, False), (9, 3, True), (8, 4, False), (8, 4, True)]:
        hits = 0
        n_seeds = 20
        for s in range(n_seeds):
            rg = np.random.default_rng(12000 + 100 * nb + 10 * int(with_age) + s)
            D, n_cl, K, G = nb + ns, 4, 10, 50
            cents = rg.normal(0, 1, (n_cl, K))
            cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
            Xe, Xx, dl, cl, al = [], [], [], [], []
            for d in range(D):
                cond = 1 if d >= nb else 0
                sd = 0.6 if cond == 1 else 0.4  # 1.5x donor SD in smaller group
                nd = 120
                ass = rg.choice(n_cl, nd)
                age_d = float(rg.normal(0, 1))
                deff = rg.normal(0, sd, (1, G))
                Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
                Xx.append((deff + rg.normal(0, 0.3, (nd, G))).astype(np.float32))
                dl.append(np.full(nd, f"D{d:02d}"))
                cl.append(np.full(nd, "case" if cond else "ctrl"))
                al.append(np.full(nd, age_d))
            a = ad.AnnData(
                X=np.vstack(Xx),
                obs=pd.DataFrame({
                    "donor": np.concatenate(dl),
                    "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                    "age": np.concatenate(al),
                }),
            )
            a.obsm["X_pca"] = np.vstack(Xe)
            des = "~ condition + age" if with_age else "~ condition"
            r = fl.fit(a, design=des, sample_key="donor", contrast="condition", test_intrinsic=True, seed=s, device="cpu")
            hits += int(r.state_sig.sum() > 0)
        assert hits <= 4, f"Behrens-Fisher {nb}v{ns} (age={with_age}) anti-conservative: {hits}/{n_seeds}"


def test_stratum_coupled_paired_wfr_alignment():
    """Verify stratum-coupled LOO WFR pulls back paired per-donor embedding shifts while keeping state shift."""
    rg = np.random.default_rng(77)
    n_cl, K, G, n_pairs = 6, 16, 80, 8
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 10.0
    dv = rg.normal(0, 1, K)
    dv = dv / np.linalg.norm(dv) * 2.5
    gbase = rg.normal(0, 0.3, (n_cl, G))
    sh_g = np.zeros(G)
    sh_g[:20] = 1.5
    Xe, Xx, dl, cl, pl, ctl = [], [], [], [], [], []
    for p in range(n_pairs):
        # Donor-specific batch offset + paired condition shift on CT1
        doff = rg.normal(0, 0.5, (1, K))
        for cond in (0, 1):
            nd = 400
            ass = rg.choice(n_cl, nd)
            e = cents[ass] + doff + rg.normal(0, 1.0, (nd, K))
            x = gbase[ass] + rg.normal(0, 0.4, (nd, G))
            if cond == 1:
                e[ass == 1] += dv[None, :]
                x[ass == 1] += sh_g[None, :]
            Xe.append(e.astype(np.float32))
            Xx.append(x.astype(np.float32))
            dl.append(np.full(nd, f"P{p}_{cond}"))
            cl.append(np.full(nd, "stim" if cond else "ctrl"))
            pl.append(np.full(nd, f"P{p}"))
            ctl.append(np.array([f"CT{k}" for k in ass]))
    a = ad.AnnData(
        X=np.vstack(Xx),
        obs=pd.DataFrame({
            "sample": np.concatenate(dl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "stim"]),
            "pair": pd.Categorical(np.concatenate(pl)),
            "ct": np.concatenate(ctl),
        }),
    )
    a.obsm["X_pca"] = np.vstack(Xe)
    m1 = (a.obs["ct"] == "CT1").values
    r_no = fl.fit(a, design="~ condition + pair", sample_key="sample", contrast="condition", align="none", test_intrinsic=False, seed=0, device="cpu", copy=True)
    r_al = fl.fit(a, design="~ condition + pair", sample_key="sample", contrast="condition", align="auto", test_intrinsic=True, seed=0, device="cpu", copy=True)
    assert r_no.da_sig[m1].mean() >= 0.70
    assert r_al.da_sig[m1].mean() <= 0.05
    assert r_al.state_sig[m1].mean() >= 0.90


def test_asymmetric_expansion_depletion_gauge_symmetry():
    """Verify Kish donor-diversity gauge + symmetric ash recover both 30x/6x expansions and 3x depletions without sign flip."""
    rg = np.random.default_rng(5101)
    n_cl, K, D = 7, 16, 16
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 10.0
    # Control absolute rates: 2 large resident (0.45, 0.30), 3 unchanged (0.06, 0.06, 0.05), 2 rare emergent (0.005, 0.015)
    abs_ctrl = np.array([0.45, 0.30, 0.06, 0.06, 0.05, 0.005, 0.015])
    # Disease: resident depleted 3x/2x, unchanged 1x, emergent expanded 30x and 6x
    abs_case = np.array([0.15, 0.15, 0.06, 0.06, 0.05, 0.150, 0.090])
    Xe, dl, cl, ctl = [], [], [], []
    for d in range(D):
        cond = 1 if d >= 8 else 0
        base_p = abs_case if cond == 1 else abs_ctrl
        p = base_p * np.exp(rg.normal(0, 0.20, n_cl))
        p /= p.sum()
        nd = 1200
        ass = rg.choice(n_cl, size=nd, p=p)
        Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, "disease" if cond else "control"))
        ctl.append(np.array([f"CT{k}" for k in ass]))
    a = ad.AnnData(
        X=np.zeros((D * 1200, 4), dtype=np.float32),
        obs=pd.DataFrame({
            "donor": np.concatenate(dl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["control", "disease"]),
            "ct": np.concatenate(ctl),
        }),
    )
    a.obsm["X_pca"] = np.vstack(Xe)
    r = fl.fit(a, design="~ condition", sample_key="donor", contrast="condition", use_rep="X_pca", test_intrinsic=False, seed=0, device="cpu")
    m_dep0 = (a.obs["ct"] == "CT0").values
    m_exp30 = (a.obs["ct"] == "CT5").values
    m_exp6 = (a.obs["ct"] == "CT6").values
    m_unch = a.obs["ct"].isin(["CT2", "CT3", "CT4"]).values
    assert np.median(r.da_lfc[m_dep0]) < -1.0 and r.da_sig[m_dep0].mean() >= 0.80
    assert np.median(r.da_lfc[m_exp30]) > 2.5 and r.da_sig[m_exp30].mean() >= 0.80
    assert np.median(r.da_lfc[m_exp6]) > 1.2 and r.da_sig[m_exp6].mean() >= 0.80
    assert abs(float(np.median(r.da_lfc[m_unch]))) < 0.5
