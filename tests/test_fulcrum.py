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
    # Extreme 50% -> 83.3% (5x expansion of CT0, 7 unchanged clusters; 5 consecutive seeds 0..4)
    tprs, fps, med_u, med_0 = [], [], [], []
    for s in range(5):
        adata = _make_toy_cohort(seed=s, n_donors=18, n_clusters=8, expand_ct0=5.0, base_ct0=0.50)
        r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu")
        ct0 = (adata.obs["cell_type"] == "CT0").values
        unch = ~ct0
        tprs.append(float(r.da_sig[ct0].mean()))
        fps.append(float(r.da_sig[unch].mean()))
        med_u.append(abs(float(np.median(r.da_lfc[unch]))))
        med_0.append(float(np.median(r.da_lfc[ct0])))
    assert float(np.mean(tprs)) >= 0.95
    assert float(np.mean(fps)) <= 0.05
    assert float(np.mean(med_u)) < 0.35
    assert float(np.mean(med_0)) > 1.5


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
    for s in range(20):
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

    assert aligned_count == 20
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

    # Multi-level categorical contrast='level3' runs multi-DoF omnibus cleanly (while contrast=None raises ValueError)
    ad_3 = adata.copy()
    ad_3.obs["level3"] = pd.Categorical(["A" if int(d[1:]) < 4 else ("B" if int(d[1:]) < 8 else "C") for d in ad_3.obs["donor"]])
    r_ml = fl.fit(ad_3, design="~ level3", sample_key="donor", contrast="level3", device="cpu")
    assert r_ml.contrast_name == "level3" and len(r_ml.da_fdr) == ad_3.n_obs

    # Intercept-only raises ValueError
    with pytest.raises(ValueError, match="only an intercept"):
        fl.fit(adata, design="~ 1", sample_key="donor", device="cpu")

    # Non-donor-constant covariate raises ValueError
    ad_nc = adata.copy()
    ad_nc.obs["cell_var"] = np.arange(ad_nc.n_obs, dtype=float)
    with pytest.raises(ValueError, match="not constant within sample_key"):
        fl.fit(ad_nc, design="~ condition + cell_var", sample_key="donor", device="cpu")


@pytest.mark.parametrize(
    "design,expected_cols",
    [
        ("~ C(condition)", ["C(condition)[T.B]", "C(condition)[T.C:late]"]),
        ("~ C(condition) * C(batch)", ["C(condition)[T.B]", "C(condition)[T.C:late]"]),
        (
            "~ C(condition, Treatment(reference='A')) + C(batch)",
            [
                "C(condition, Treatment(reference='A'))[T.B]",
                "C(condition, Treatment(reference='A'))[T.C:late]",
            ],
        ),
    ],
)
def test_shorthand_contrast_keeps_colon_levels_and_excludes_interactions(design, expected_cols):
    """Shorthand contrast matching C(...) must keep levels containing ':' and exclude interaction terms."""
    from fulcrum.glmm import build_design_matrix

    meta = pd.DataFrame(
        {
            "condition": ["A", "B", "C:late"] * 4,
            "batch": ["x", "y"] * 6,
        }
    )
    _, names, cols, *_ = build_design_matrix(meta, design, "condition")
    exact_term = expected_cols[0].split("[", 1)[0]
    exact = build_design_matrix(meta, design, exact_term)[2]
    assert cols == exact
    assert [names[j] for j in cols] == expected_cols
    single = build_design_matrix(meta, design, expected_cols[1])[2]
    assert single == [exact[1]]

    # 2-level factor with ':' in the non-reference level must also resolve via shorthand
    meta2 = pd.DataFrame({"condition": ["A", "B:late"] * 4})
    _, names2, cols2, *_ = build_design_matrix(meta2, "~ C(condition)", "condition")
    assert cols2 == [1]
    assert [names2[j] for j in cols2] == ["C(condition)[T.B:late]"]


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
            nd = 120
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
    no_rates, al_rates, st_rates = [], [], []
    for sd in range(77, 82):
        rg = np.random.default_rng(sd)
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
        no_rates.append(float(r_no.da_sig[m1].mean()))
        al_rates.append(float(r_al.da_sig[m1].mean()))
        st_rates.append(float(r_al.state_sig[m1].mean()))
    assert float(np.mean(no_rates)) >= 0.60
    assert float(np.median(al_rates)) <= 0.05
    assert float(np.mean(st_rates)) >= 0.90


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


def test_plain_bh_no_giant_leaf_free_pass():
    """Verify unweighted BH never calls an unchanged giant leaf with raw p > 0.05 even when many leaves are significant."""
    from fulcrum.calibration import weighted_bh_qvals
    # 200 truly significant tiny leaves + 1 giant unchanged leaf at p = 0.09
    pvals = np.concatenate([np.full(200, 1e-4), [0.09], np.linspace(0.2, 0.99, 1799)])
    q_plain = weighted_bh_qvals(pvals)
    assert q_plain[200] > 0.05, f"Unchanged leaf with raw p=0.09 must not be called significant: q={q_plain[200]}"
    assert np.all(q_plain[:200] <= 0.05)


def test_unequal_variance_da_calibration():
    """Verify Smyth-HC2 + Welch-Satterthwaite DA score calibrates unbalanced unequal-variance DA nulls."""
    from fulcrum.glmm import build_design_matrix, fit_null_only_batch
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.calibration import run_exchangeable_da_inference
    for nb, ns in [(9, 3), (20, 10)]:
        hits = 0
        n_seeds = 30
        D, M = nb + ns, 12
        gram = np.eye(M, dtype=np.float64)
        for s in range(n_seeds):
            rg = np.random.default_rng(17000 + 100 * nb + s)
            C = np.zeros((D, M), dtype=np.float64)
            rows = []
            for d in range(D):
                cond = 1 if d >= nb else 0
                sd = 0.50 if cond == 1 else 0.25
                p = np.exp(rg.normal(0, sd, M))
                p /= p.sum()
                C[d] = rg.multinomial(1200, p)
                rows.append({"donor": f"D{d:02d}", "condition": "case" if cond else "ctrl"})
            meta = pd.DataFrame(rows).set_index("donor")
            meta["condition"] = pd.Categorical(meta["condition"], categories=["ctrl", "case"])
            X, _, tcols, strata, tcat, _ = build_design_matrix(meta, "~ condition", "condition")
            X0 = np.delete(X, tcols, axis=1)
            dc = C.sum(1)
            lm = C.sum(0) / C.sum()
            vt, evL, evecL, tau = compute_heat_trace_weights(gram, lm, float(dc.mean()), C_leaf=C, donor_counts=dc)
            loff = stage1_cauchy_donor_offsets(C, dc, lm, vt)
            nl = fit_null_only_batch(C, loff, X0, X.shape[1])
            da = run_exchangeable_da_inference(nl, C, loff, np.ones_like(C), X, tcols, strata, tcat, lm, vt, evL, evecL, tau, n_draws=250, alpha=0.05, seed=s)
            hits += int(np.any(da["leaf_sig"]))
        assert hits <= 6, f"DA unequal-variance {nb}v{ns} anti-conservative: {hits}/{n_seeds}"


def test_streamed_sparse_intrinsic_parity_and_backed_anndata(tmp_path):
    """Verify exact machine-precision parity of streamed sparse GCV-ridge vs dense and backed='r' AnnData support."""
    import scipy.sparse as sp
    from fulcrum.intrinsic import _stream_leaf_sufficient_stats
    rg = np.random.default_rng(314)
    n_m, K_m, G_m, D_m = 300, 10, 60, 10
    Zm = rg.normal(0, 1, (n_m, K_m))
    Ym_sp = sp.random(n_m, G_m, density=0.2, format="csr", random_state=314, dtype=np.float64)
    dl = rg.integers(0, D_m, n_m)
    _, dl_loc, nsub = np.unique(dl, return_inverse=True, return_counts=True)
    R_bar_st, ss_w_st = _stream_leaf_sufficient_stats(Ym_sp, np.arange(n_m), Zm, dl_loc, len(nsub), nsub.astype(float), chunk_size=64)

    Yd = Ym_sp.toarray()
    n_p = len(nsub)
    Zb = np.zeros((n_p, K_m)); np.add.at(Zb, dl_loc, Zm); Zb /= nsub[:, None]
    Yb = np.zeros((n_p, G_m)); np.add.at(Yb, dl_loc, Yd); Yb /= nsub[:, None]
    Zw = Zm - Zb[dl_loc]
    Yw = Yd - Yb[dl_loc]
    U, s, Vt = np.linalg.svd(Zw, full_matrices=False)
    pos = s > 1e-10 * s[0]
    U, s, Vt = U[:, pos], s[pos], Vt[pos]
    s2 = s * s
    UtY = U.T @ Yw
    ss_y = float(np.sum(Yw * Yw))
    best_l, best_g = np.inf, np.inf
    for lam in np.concatenate([np.geomspace(1e-3 * s2[0], 1e4 * s2[0], 36), [np.inf]]):
        f = np.zeros_like(s2) if np.isinf(lam) else s2 / (s2 + lam)
        edf = float(f.sum())
        g = max(ss_y - float(np.sum((2 * f - f * f) * np.sum(UtY * UtY, 1))), 0.0) / (max(1.0 - edf / (n_m - n_p), 1e-6) ** 2)
        if g < best_g:
            best_g = g
            best_l = lam
    if np.isinf(best_l):
        R_bar_d = Yb - Yd.mean(0, keepdims=True)
        ss_w_d = ss_y
    else:
        Bw = Vt.T @ ((s / (s2 + best_l))[:, None] * UtY)
        R_bar_d = (Yb - Yd.mean(0, keepdims=True)) - (Zb - Zm.mean(0, keepdims=True)) @ Bw
        Rw = Yw - Zw @ Bw
        ss_w_d = float(np.sum(Rw * Rw))
    assert np.max(np.abs(R_bar_st - R_bar_d)) < 1e-12
    assert abs(ss_w_st - ss_w_d) < 1e-10

    # Backed read-only AnnData with test_intrinsic=True
    ad_src = ad.AnnData(
        X=Ym_sp.astype(np.float32),
        obs=pd.DataFrame({
            "donor": [f"D{i}" for i in dl],
            "condition": pd.Categorical(["case" if i >= 5 else "ctrl" for i in dl], categories=["ctrl", "case"]),
        }),
    )
    ad_src.obsm["X_pca"] = Zm.astype(np.float32)
    h5_path = tmp_path / "backed_test.h5ad"
    ad_src.write_h5ad(h5_path)
    ad_bk = ad.read_h5ad(h5_path, backed="r")
    try:
        r_bk = fl.fit(ad_bk, design="~ condition", sample_key="donor", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu")
        assert r_bk.state_fdr is not None and len(r_bk.state_fdr) == n_m
    finally:
        ad_bk.file.close()


def test_nested_blocks_rank_and_intercept_validation():
    """Verify block_key calibrates nested repeated biopsies and rank-deficient / no-intercept designs raise ValueError."""
    rg0 = np.random.default_rng(505)
    cents = rg0.normal(0, 1, (6, 12))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    hits = 0
    n_seeds = 10
    for s in range(n_seeds):
        rg = np.random.default_rng(1900 + s)
        Zl, sl, rows = [], [], []
        for p in range(12):
            cond = "case" if p >= 6 else "ctrl"
            peff = rg.normal(0, 0.7, 6)
            for b in range(3):
                prob = np.exp(peff + rg.normal(0, 0.1, 6))
                prob /= prob.sum()
                ass = rg.choice(6, 250, p=prob)
                Zl.append((cents[ass] + rg.normal(0, 1.0, (250, 12))).astype(np.float32))
                sid = f"P{p:02d}_B{b}"
                sl.append(np.full(250, sid))
                rows.append({"sample": sid, "condition": cond, "patient": f"P{p:02d}"})
        mn = pd.DataFrame(rows).set_index("sample")
        mn["condition"] = pd.Categorical(mn["condition"], categories=["ctrl", "case"])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ condition", contrast="condition", sample_blocks=mn["patient"], align="auto", seed=s, device="cpu")
        hits += int(r.da_sig.sum() > 0)
    assert hits <= 3, f"Nested biopsies with block_key anti-conservative: {hits}/{n_seeds}"

    # Collinear nested factor (~ condition + patient) must raise ValueError
    with pytest.raises(ValueError, match="rank-deficient"):
        fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ condition + patient", contrast="condition", align="none", device="cpu")
    # No-intercept single column (~ 0 + condition) must raise ValueError
    with pytest.raises(ValueError, match="no intercept"):
        fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ 0 + condition", contrast="condition[case]", align="none", device="cpu")
    # No-intercept with explicit zero-sum difference contrast MUST succeed
    r_diff = fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ 0 + condition", contrast="condition[case] - condition[ctrl]", sample_blocks=mn["patient"], align="none", device="cpu")
    assert len(r_diff.da_lfc) == len(np.concatenate(sl))


def test_omnibus_spline_and_linear_contrast_vectors():
    """Verify multi-DoF omnibus tests (3-level factor & spline) and arbitrary linear contrast expressions/vectors."""
    rg = np.random.default_rng(611)
    n_cl, K, D = 6, 12, 24
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    Zl, sl, ctl, rows = [], [], [], []
    for d in range(D):
        sev = ["Healthy", "Mild", "Severe"][d // 8]
        p = np.ones(n_cl) / n_cl
        if sev == "Severe":
            p[0] *= 4.0
        elif sev == "Mild":
            p[0] *= 1.5
        p /= p.sum()
        ass = rg.choice(n_cl, 400, p=p)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (400, K))).astype(np.float32))
        sid = f"S{d:02d}"
        sl.append(np.full(400, sid))
        ctl.append(ass == 0)
        rows.append({"sample": sid, "severity": sev, "age": float(d) + rg.normal(0, 0.5)})
    m3 = pd.DataFrame(rows).set_index("sample")
    m3["severity"] = pd.Categorical(m3["severity"], categories=["Healthy", "Mild", "Severe"])
    Z3, s3, t0 = np.vstack(Zl), np.concatenate(sl), np.concatenate(ctl)

    # 3-level omnibus
    r_omni = fl.fit_arrays(Z3, s3, m3, design="~ severity", contrast="severity", align="none", seed=0, device="cpu")
    assert r_omni.da_sig[t0].mean() >= 0.80 and r_omni.da_sig[~t0].mean() <= 0.10
    # Pairwise linear contrast Severe - Mild
    r_lin = fl.fit_arrays(Z3, s3, m3, design="~ severity", contrast="severity[T.Severe] - severity[T.Mild]", align="none", seed=0, device="cpu")
    assert r_lin.da_sig[t0].mean() >= 0.80 and float(np.median(r_lin.da_lfc[t0])) > 0.8
    # Numeric contrast vector [0, -1, 1] matches string contrast
    r_vec = fl.fit_arrays(Z3, s3, m3, design="~ severity", contrast=[0.0, -1.0, 1.0], align="none", seed=0, device="cpu")
    assert np.allclose(r_lin.da_lfc, r_vec.da_lfc, atol=1e-10)
    # Multi-DoF spline bs(age, df=3)
    r_spl = fl.fit_arrays(Z3, s3, m3, design="~ bs(age, df=3)", contrast="bs(age, df=3)", align="none", seed=0, device="cpu")
    assert r_spl.da_sig[t0].mean() >= 0.80


def test_nested_blocks_string_id_align_auto_and_gene_calibration():
    """Verify string block_key under default align='auto' runs cleanly and keeps per-gene null calls calibrated."""
    rg0 = np.random.default_rng(707)
    n_cl, K, G = 4, 10, 40
    cents = rg0.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rg0.normal(0, 0.3, (n_cl, G))
    da_hits = st_hits = gene_hits = 0
    n_seeds = 10
    for s in range(n_seeds):
        rg = np.random.default_rng(7700 + s)
        Zl, Xl, sl, cl, pl = [], [], [], [], []
        for p in range(12):
            cond = "case" if p >= 6 else "ctrl"
            peff = rg.normal(0, 0.6, n_cl)
            geff = rg.normal(0, 0.6, (1, G))
            for b in range(3):
                prob = np.exp(peff + rg.normal(0, 0.1, n_cl))
                prob /= prob.sum()
                ass = rg.choice(n_cl, 120, p=prob)
                Zl.append((cents[ass] + rg.normal(0, 1.0, (120, K))).astype(np.float32))
                Xl.append((gbase[ass] + geff + rg.normal(0, 0.3, (120, G))).astype(np.float32))
                sid = f"P{p:02d}_B{b}"
                sl.append(np.full(120, sid))
                cl.append(np.full(120, cond))
                pl.append(np.full(120, f"P{p:02d}"))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "patient": np.concatenate(pl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ condition", sample_key="sample", block_key="patient", contrast="condition", align="auto", test_intrinsic=True, seed=s, device="cpu")
        da_hits += int(r.da_sig.sum() > 0)
        st_hits += int(r.state_sig.sum() > 0)
        gene_hits += int((r.intrinsic.gene_fdr <= 0.05).sum() > 0)
    assert da_hits <= 2, f"String block_key align='auto' DA null anti-conservative: {da_hits}/{n_seeds}"
    assert st_hits <= 2, f"String block_key align='auto' state null anti-conservative: {st_hits}/{n_seeds}"
    assert gene_hits <= 2, f"String block_key gene_table() null anti-conservative: {gene_hits}/{n_seeds}"


def test_block_contrast_leverage_algebra_and_unbiasedness():
    """Verify contrast-space Rayleigh-quotient block leverage helpers match dense H_full and are HC2-unbiased."""
    from fulcrum.calibration import _block_contrast_leverage_1dof, _block_contrast_leverage_omnibus
    from fulcrum.intrinsic import _block_contrast_leverage_ortho

    rg = np.random.default_rng(8099)
    for mode in ("between_const", "between_within_nuis", "within_paired", "within_3tp_omni", "mixed_singleton"):
        if mode == "between_const":
            blk_inv = np.repeat(np.arange(10), 3)
            D = len(blk_inv)
            X0 = np.column_stack([np.ones(D), np.repeat(rg.normal(0, 1, 10), 3)])
            Xp = np.repeat((np.arange(10) >= 5).astype(float), 3)[:, None]
        elif mode == "between_within_nuis":
            blk_inv = np.repeat(np.arange(10), 3)
            D = len(blk_inv)
            X0 = np.column_stack([np.ones(D), rg.normal(0, 1, D)])
            Xp = np.repeat((np.arange(10) >= 5).astype(float), 3)[:, None]
        elif mode == "within_paired":
            blk_inv = np.repeat(np.arange(8), 2)
            D = len(blk_inv)
            X0 = np.eye(8)[blk_inv]
            Xp = np.tile([0.0, 1.0], 8)[:, None]
        elif mode == "within_3tp_omni":
            blk_inv = np.repeat(np.arange(8), 3)
            D = len(blk_inv)
            X0 = np.eye(8)[blk_inv]
            Xp = np.column_stack([np.tile([0.0, 1.0, 0.0], 8), np.tile([0.0, 0.0, 1.0], 8)])
        else:
            # 6 paired blocks + 4 singleton blocks
            blk_inv = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9])
            D = len(blk_inv)
            X0 = np.column_stack([np.ones(D), rg.normal(0, 1, D)])
            Xp = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float)[:, None]

        n_blks = int(blk_inv.max()) + 1
        G_mat = np.zeros((n_blks, D), dtype=np.float64)
        G_mat[blk_inv, np.arange(D)] = 1.0
        W = rg.uniform(0.5, 2.5, D)
        sw = np.sqrt(W)
        X0w = X0 * sw[:, None]
        Q0, _ = np.linalg.qr(X0w)
        Xpw = Xp * sw[:, None]
        Xp_orth_w = Xpw - Q0 @ (Q0.T @ Xpw)
        U, _, _ = np.linalg.svd(Xp_orth_w, full_matrices=False)
        q = Xp.shape[1]
        U = U[:, :q]
        H_full = Q0 @ Q0.T + U @ U.T

        # 1. Verify _block_contrast_leverage_ortho against dense H_full Rayleigh quotient
        for j in range(q):
            act, W_a, h_a = _block_contrast_leverage_ortho(G_mat, Q0, U, j_col=j)
            W_full = G_mat * U[:, j][None, :]
            h_exp = np.array([float(W_full[g] @ H_full @ W_full[g]) / float(np.dot(W_full[g], W_full[g])) for g in np.where(act)[0]])
            assert np.allclose(h_a, h_exp, atol=1e-12)
            if mode == "between_const":
                assert np.allclose(h_a, (G_mat @ np.diag(H_full))[act], atol=1e-12)

        # 2. Verify DA 1-DoF and omnibus helpers against dense H_full
        XtWX0_inv = np.linalg.inv((X0.T * W) @ X0)[None, :, :]
        W0_m = W[:, None]
        if q == 1:
            x_orth = (Xp_orth_w[:, 0] / sw)[None, :, None]
            info = np.sum(W0_m[None, :, :] * x_orth * x_orth, axis=1)
            w_blk = np.einsum("gd,bdm->bgm", G_mat, (W0_m[None, :, :] * x_orth * x_orth) / info[:, None, :])
            h_da = _block_contrast_leverage_1dof(G_mat, W0_m, x_orth, X0, XtWX0_inv, info, w_blk)[0, :, 0]
            _, _, h_or = _block_contrast_leverage_ortho(G_mat, Q0, U, j_col=0)
            assert np.allclose(h_da, np.minimum(h_or, 0.90), atol=1e-12)
        else:
            Xp_o = (Xp_orth_w / sw[:, None])[None, :, :, None]
            Info_m = np.einsum("dm,bdjm,bdkm->bmjk", W0_m, Xp_o, Xp_o)
            Info_inv = np.linalg.inv(Info_m)
            Ix = np.einsum("bmjk,bdkm->bdjm", Info_inv, Xp_o)
            h_p = W0_m[None, :, :] * np.einsum("bdjm,bdjm->bdm", Xp_o, Ix)
            w_g = np.einsum("gd,bdm->bgm", G_mat, h_p / float(q))
            h_omni = _block_contrast_leverage_omnibus(G_mat, W0_m, Xp_o, X0, XtWX0_inv, Info_inv, w_g)[0, :, 0]
            # Trace-averaged Rayleigh quotient across orthonormal U columns
            h_tr = np.zeros(n_blks)
            for g in range(n_blks):
                Vg = (G_mat[g][:, None] * U)
                h_tr[g] = float(np.trace(Vg.T @ H_full @ Vg) / np.trace(Vg.T @ Vg))
            assert np.allclose(h_omni, np.minimum(h_tr, 0.90), atol=1e-12)

    # 3. Monte Carlo unbiasedness check on paired design: E[sum_g (u_g^T e)^2 / (1 - h_g)] == 1.0 under eps ~ N(0, I)
    blk_inv = np.repeat(np.arange(8), 2)
    D = 16
    G_mat = np.zeros((8, D)); G_mat[blk_inv, np.arange(D)] = 1.0
    sw = np.sqrt(rg.uniform(0.6, 2.2, D))
    Q0, _ = np.linalg.qr(np.eye(8)[blk_inv] * sw[:, None])
    xp_w = np.tile([0.0, 1.0], 8) * sw
    u = xp_w - Q0 @ (Q0.T @ xp_w)
    u /= np.linalg.norm(u)
    M_proj = np.eye(D) - Q0 @ Q0.T - np.outer(u, u)
    _, W_a, h_a = _block_contrast_leverage_ortho(G_mat, Q0, u[:, None], j_col=0)
    eps = rg.normal(0.0, 1.0, size=(D, 4000))
    e = M_proj @ eps
    s_g = W_a @ e  # (8, 4000)
    hc2_est = np.sum((s_g * s_g) / (1.0 - h_a)[:, None], axis=0)
    assert abs(float(np.mean(hc2_est)) - 1.0) < 0.04


def test_within_block_paired_and_longitudinal_block_key_leverage_and_genes():
    """Verify block_key on paired/longitudinal designs with block fixed effects preserves HC2 leverage, gene attribution, and invariance."""
    rng = np.random.default_rng(8101)
    n_pairs, n_cl, K, G = 8, 5, 12, 80
    cents = rng.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rng.normal(0, 0.3, (n_cl, G))
    shift_g = np.zeros(G)
    shift_g[:20] = 1.8

    # 1. Paired 1-DoF design (~ condition + patient) with block_key="patient" (align="none" and align="auto")
    Zl, Xl, sl, cl, pl, ctl = [], [], [], [], [], []
    for p in range(n_pairs):
        peff = rng.normal(0, 0.3, n_cl)
        for cond in (0, 1):
            prob = np.exp(peff + rng.normal(0, 0.12, n_cl))
            prob[0] *= 3.0 if cond else 1.0
            prob /= prob.sum()
            ass = rng.choice(n_cl, 400, p=prob)
            Zl.append((cents[ass] + rng.normal(0, 1.0, (400, K))).astype(np.float32))
            ex = gbase[ass] + rng.normal(0, 0.25, (1, G)) + rng.normal(0, 0.4, (400, G))
            if cond == 1:
                ex[ass == 1] += shift_g[None, :]
            Xl.append(ex.astype(np.float32))
            sl.append(np.full(400, f"P{p}_{cond}"))
            cl.append(np.full(400, "case" if cond else "ctrl"))
            pl.append(np.full(400, f"P{p}"))
            ctl.append(ass)
    a_pair = ad.AnnData(
        X=np.vstack(Xl),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
            "patient": pd.Categorical(np.concatenate(pl)),
            "ct": np.concatenate(ctl),
        }),
    )
    a_pair.obsm["X_pca"] = np.vstack(Zl)
    a_pair.var_names = [f"G{i}" for i in range(G)]
    ct0 = (a_pair.obs["ct"] == 0).to_numpy()
    ct1 = (a_pair.obs["ct"] == 1).to_numpy()

    r_no = fl.fit(a_pair, design="~ condition + patient", sample_key="sample", contrast="condition", test_intrinsic=True, align="none", seed=0, device="cpu", copy=True)
    r_bk = fl.fit(a_pair, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, align="none", seed=0, device="cpu", copy=True)
    r_bk_auto = fl.fit(a_pair, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, align="auto", seed=0, device="cpu", copy=True)

    for res_check in (r_bk, r_bk_auto):
        assert res_check.da_sig[ct0].mean() >= 0.90
        assert res_check.state_sig[ct1].mean() >= 0.90
        sig_genes = set(a_pair.var_names[res_check.intrinsic.gene_fdr <= 0.05])
        true_genes = {f"G{i}" for i in range(20)}
        assert len(sig_genes & true_genes) >= 15, f"Paired block_key missed true DE genes: {len(sig_genes & true_genes)}/20"
        assert len(sig_genes - true_genes) <= 2

    # DA median SE and state median F-stat must match paired unblocked values closely (no 3x SE / 8.75x F distortion)
    se_ratio = float(r_bk.leaf_table["se_log2"].median() / max(r_no.leaf_table["se_log2"].median(), 1e-12))
    assert 0.75 <= se_ratio <= 1.35, f"Paired block_key DA SE distorted: ratio={se_ratio:.3f}"
    f_ratio = float(r_bk.leaf_table["state_f_stat"].median() / max(r_no.leaf_table["state_f_stat"].median(), 1e-12))
    assert 0.80 <= f_ratio <= 1.25, f"Paired block_key state F distorted: ratio={f_ratio:.3f}"

    # Block relabelling invariance (deterministic observed statistics must match under block ID renaming)
    a_relab = a_pair.copy()
    remap = {f"P{p}": f"BLK_{7 - p:02d}" for p in range(n_pairs)}
    a_relab.obs["patient"] = pd.Categorical(a_relab.obs["patient"].astype(str).map(remap))
    r_relab = fl.fit(a_relab, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, align="none", seed=0, device="cpu", copy=True)
    assert np.allclose(r_bk.leaf_table["se_log2"].values, r_relab.leaf_table["se_log2"].values, rtol=1e-6, atol=1e-8)
    assert np.allclose(r_bk.leaf_table["state_f_stat"].values, r_relab.leaf_table["state_f_stat"].values, rtol=1e-6, atol=1e-8)
    assert np.allclose(r_bk.intrinsic.gene_pval, r_relab.intrinsic.gene_pval, rtol=1e-6, atol=1e-8)

    # 2. Longitudinal 3-timepoint omnibus (~ timepoint + patient) with block_key="patient"
    Zl3, Xl3, sl3, tl3, pl3, ctl3 = [], [], [], [], [], []
    for p in range(8):
        peff = rng.normal(0, 0.3, n_cl)
        for ti, tp in enumerate(["T0", "T1", "T2"]):
            prob = np.exp(peff + rng.normal(0, 0.12, n_cl))
            prob[0] *= 1.0 if ti == 0 else (1.5 if ti == 1 else 3.0)
            prob /= prob.sum()
            ass = rng.choice(n_cl, 300, p=prob)
            Zl3.append((cents[ass] + rng.normal(0, 1.0, (300, K))).astype(np.float32))
            ex = gbase[ass] + rng.normal(0, 0.4, (300, G))
            if ti == 2:
                ex[ass == 1] += shift_g[None, :]
            Xl3.append(ex.astype(np.float32))
            sl3.append(np.full(300, f"P{p}_{tp}"))
            tl3.append(np.full(300, tp))
            pl3.append(np.full(300, f"P{p}"))
            ctl3.append(ass)
    a3 = ad.AnnData(
        X=np.vstack(Xl3),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl3),
            "timepoint": pd.Categorical(np.concatenate(tl3), categories=["T0", "T1", "T2"]),
            "patient": pd.Categorical(np.concatenate(pl3)),
            "ct": np.concatenate(ctl3),
        }),
    )
    a3.obsm["X_pca"] = np.vstack(Zl3)
    ro_no = fl.fit(a3, design="~ timepoint + patient", sample_key="sample", contrast="timepoint", test_intrinsic=True, align="none", seed=0, device="cpu", copy=True)
    ro_bk = fl.fit(a3, design="~ timepoint + patient", sample_key="sample", block_key="patient", contrast="timepoint", test_intrinsic=True, align="none", seed=0, device="cpu", copy=True)
    f_ratio_omni = float(ro_bk.leaf_table["state_f_stat"].median() / max(ro_no.leaf_table["state_f_stat"].median(), 1e-12))
    assert 0.80 <= f_ratio_omni <= 1.25, f"Omnibus block_key state F distorted: ratio={f_ratio_omni:.3f}"


def test_within_and_between_block_rotation_calibration():
    """Verify block-coupled rotation stays calibrated across equal/unequal paired, longitudinal q>=2, within-block covariate, and mixed-block nulls."""
    # 1. Equal-count AND unequal-count 4-pair nulls (~ condition + patient, block_key="patient", rotation regime)
    for tag, nd_pair in [("equal", (120, 120)), ("unequal", (60, 240))]:
        da_hits = st_hits = gene_hits = 0
        n_seeds = 15
        for s in range(n_seeds):
            rg = np.random.default_rng(8200 + (0 if tag == "equal" else 50) + s)
            Zl, Xl, sl, cl, pl = [], [], [], [], []
            for p in range(4):
                peff = rg.normal(0, 0.5, (1, 40))
                for cond in (0, 1):
                    nd = nd_pair[cond]
                    Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                    Xl.append((peff + rg.normal(0, 0.25, (1, 40)) + rg.normal(0, 0.4, (nd, 40))).astype(np.float32))
                    sl.append(np.full(nd, f"P{p}_{cond}"))
                    cl.append(np.full(nd, "case" if cond else "ctrl"))
                    pl.append(np.full(nd, f"P{p}"))
            a = ad.AnnData(
                X=np.vstack(Xl),
                obs=pd.DataFrame({
                    "sample": np.concatenate(sl),
                    "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                    "patient": pd.Categorical(np.concatenate(pl)),
                }),
            )
            a.obsm["X_pca"] = np.vstack(Zl)
            r = fl.fit(a, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, align="none", seed=s, device="cpu")
            assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
            da_hits += int(r.da_sig.any())
            st_hits += int(r.state_sig.any())
            gene_hits += int((r.intrinsic.gene_fdr <= 0.05).any())
        assert st_hits <= 3, f"4-pair {tag}-count block_key rotation state null anti-conservative: {st_hits}/{n_seeds}"
        assert da_hits <= 3, f"4-pair {tag}-count block_key DA null anti-conservative: {da_hits}/{n_seeds}"
        assert gene_hits <= 3, f"4-pair {tag}-count block_key gene null anti-conservative: {gene_hits}/{n_seeds}"

    # 2. Longitudinal 3-timepoint omnibus (q=2) rotation null (~ timepoint + patient + visit_score, block_key="patient")
    omni_hits = 0
    for s in range(10):
        rg = np.random.default_rng(8350 + s)
        Zl, Xl, sl, tl, pl, vl = [], [], [], [], [], []
        for p in range(6):
            peff = rg.normal(0, 0.5, (1, 40))
            for tp in ("T0", "T1", "T2"):
                nd = 100
                Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                Xl.append((peff + rg.normal(0, 0.25, (1, 40)) + rg.normal(0, 0.4, (nd, 40))).astype(np.float32))
                sl.append(np.full(nd, f"P{p}_{tp}"))
                tl.append(np.full(nd, tp))
                pl.append(np.full(nd, f"P{p}"))
                vl.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "timepoint": pd.Categorical(np.concatenate(tl), categories=["T0", "T1", "T2"]),
                "patient": pd.Categorical(np.concatenate(pl)),
                "visit_score": np.concatenate(vl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ timepoint + patient + visit_score", sample_key="sample", block_key="patient", contrast="timepoint", test_intrinsic=True, align="none", seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        omni_hits += int(r.state_sig.any())
    assert omni_hits <= 2, f"Longitudinal q=2 rotation null anti-conservative: {omni_hits}/10"

    # 3. Between-block repeated biopsies with a within-block-varying nuisance covariate (~ condition + visit_score, block_key="patient")
    hits_bet = 0
    for s in range(10):
        rg = np.random.default_rng(8300 + s)
        Zl, Xl, sl, cl, pl, vl = [], [], [], [], [], []
        for p in range(12):
            cond = "case" if p >= 6 else "ctrl"
            geff = rg.normal(0, 0.6, (1, 40))
            for b in range(3):
                nd = int(rg.integers(60, 180))
                Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                Xl.append((geff + rg.normal(0, 0.3, (nd, 40))).astype(np.float32))
                sl.append(np.full(nd, f"P{p:02d}_B{b}"))
                cl.append(np.full(nd, cond))
                pl.append(np.full(nd, f"P{p:02d}"))
                vl.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "patient": np.concatenate(pl),
                "visit_score": np.concatenate(vl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ condition + visit_score", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, align="none", seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        hits_bet += int(r.state_sig.any())
    assert hits_bet <= 2, f"Between-block within-block-covariate rotation null anti-conservative: {hits_bet}/10"

    # 4. Mixed singleton + multi-biopsy null (~ condition + age, block_key="patient")
    hits_mix = 0
    for s in range(10):
        rg = np.random.default_rng(8400 + s)
        Zl, Xl, sl, cl, pl, al = [], [], [], [], [], []
        # 4 paired patients + 6 singleton patients
        for p in range(10):
            geff = rg.normal(0, 0.4, (1, 40))
            conds = (0, 1) if p < 4 else (0 if p < 7 else 1,)
            for ci, cond in enumerate(conds):
                nd = 100
                Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                Xl.append((geff + rg.normal(0, 0.25, (1, 40)) + rg.normal(0, 0.3, (nd, 40))).astype(np.float32))
                sl.append(np.full(nd, f"P{p:02d}_{ci}"))
                cl.append(np.full(nd, "case" if cond else "ctrl"))
                pl.append(np.full(nd, f"P{p:02d}"))
                al.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "patient": np.concatenate(pl),
                "age": np.concatenate(al),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ condition + age", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, align="none", seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        hits_mix += int(r.state_sig.any())
    assert hits_mix <= 2, f"Mixed singleton+multi-biopsy rotation null anti-conservative: {hits_mix}/10"

def test_exact_noncommuting_sure_trace_and_hoisted_projection():
    """Verify exact tr(D_se^{-2} H_lam Sigma) sign/value when se is heterogeneous and H_lam != diag."""
    from fulcrum.calibration import correlated_sure_witness_batch
    # 3-leaf graph (correlated_sure_witness_batch returns early for M <= 2)
    se = np.array([[0.05, 1.50, 0.20]])
    L = np.array([[1.0, -0.5, -0.5], [-0.5, 1.0, -0.5], [-0.5, -0.5, 1.0]])
    ev, V = np.linalg.eigh(L)
    # Build Psi (1, 3, 3) with strong negative correlation between leaf 0 (tiny se) and leaf 1 (huge se)
    Sigma = np.array([
        [0.05**2, -0.8 * 0.05 * 1.50, 0.0],
        [-0.8 * 0.05 * 1.50, 1.50**2, 0.0],
        [0.0, 0.0, 0.20**2],
    ])
    sv, u = np.linalg.eigh(Sigma)
    Psi = (u * np.sqrt(np.maximum(sv, 0.0))).T[None, :, :]  # Psi^T @ Psi == Sigma
    inv_se2 = 1.0 / (se * se)
    Psi_u = np.einsum("bdm,mk->bdk", Psi, V)
    Psi_w2u = np.einsum("bdm,mk->bdk", Psi * inv_se2[:, None, :], V)
    cross_ev = np.sum(Psi_w2u * Psi_u, axis=1)
    lam = 2.0
    h_ev = 1.0 / (1.0 + lam * ev)
    cov_tr_code = float((cross_ev @ h_ev)[0])
    H_lam = np.linalg.inv(np.eye(3) + lam * L)
    cov_tr_exact = float(np.trace(np.diag(inv_se2[0]) @ H_lam @ Sigma))
    assert abs(cov_tr_code - cov_tr_exact) < 1e-10
    assert cov_tr_exact < 0.0  # naive commuting tr(D^{-1} H D^{-1} Sigma) gives the wrong sign (> 0)!
    # Ensure function runs cleanly and returns finite values
    beta = np.array([[0.1, -0.5, 0.02]])
    blam, bb, bse, bt = correlated_sure_witness_batch(beta, se, Psi, ev, V, tau_cap=4.0)
    assert np.all(np.isfinite(blam)) and np.all(np.isfinite(bse)) and np.all(np.isfinite(bt))


def test_stage2_cauchy_median_init_avoids_mean_trap():
    """Verify weighted-median initialization avoids the -7.96 mean-init local minimum on 60% null majority."""
    from fulcrum.gauge import _cauchy_mode_batch
    beta = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 8.0, 8.0, 40.0]])
    se = np.full_like(beta, 0.4)
    w = np.ones(10, dtype=np.float64) / 10.0
    c_hat = float(_cauchy_mode_batch(beta, se, w)[0])
    assert abs(c_hat) < 0.1, f"Trapped in wrong Cauchy basin: c_hat={c_hat}"


def test_stratum_anchored_stage1_two_tissue_closure():
    """Verify stratum-anchored Stage-1 prevents structural-zero MAD blowup in a 2-tissue cohort."""
    from fulcrum.gauge import stage1_cauchy_donor_offsets
    # 5 Epi + 5 LP leaves, 20 donors (10 Epi, 10 LP); 1 Epi leaf expands 5x in case (true delta_s = -log(1.8))
    D, M = 20, 10
    C = np.zeros((D, M), dtype=np.float64)
    strata = np.array([0 if d < 10 else 1 for d in range(D)], dtype=np.int32)
    for d in range(D):
        if d < 10:
            p = np.array([1.0 if d >= 5 else 0.2, 0.2, 0.2, 0.2, 0.2] + [0.0] * 5)
        else:
            p = np.array([0.0] * 5 + [0.2] * 5)
        p /= p.sum()
        C[d] = 1000.0 * p
    dc = C.sum(1)
    lm = C.mean(0) / 1000.0
    vt = np.ones(M) / M
    off_s = stage1_cauchy_donor_offsets(C, dc, lm, vt, batch_strata=strata)
    delta_s_epi = float(np.mean(off_s[5:10]) - np.mean(off_s[0:5]))
    true_delta_s = -float(np.log(1.8))
    assert abs(delta_s_epi - true_delta_s) < 0.05, f"Stage-1 Epi delta_s={delta_s_epi:.4f} vs true {true_delta_s:.4f}"


def test_linear_contrast_preserves_exact_stratified_permutation():
    """Verify pairwise contrast on categorical factor preserves exact stratified permutation under H0: B == C != A."""
    from fulcrum.glmm import build_design_matrix
    rows = [{"donor": f"D{d:02d}", "group": ["A", "B", "C"][d // 10], "batch": f"B{d % 2}"} for d in range(30)]
    meta = pd.DataFrame(rows).set_index("donor")
    meta["group"] = pd.Categorical(meta["group"], categories=["A", "B", "C"])
    meta["batch"] = pd.Categorical(meta["batch"])
    X, _, tcols, strata, tcat, _ = build_design_matrix(meta, "~ group + batch", "group[T.C] - group[T.B]")
    assert tcat and strata is not None
    # Group A donors must be isolated from {B, C} strata
    strata_A = set(strata[:10].tolist())
    strata_BC = set(strata[10:].tolist())
    assert strata_A.isdisjoint(strata_BC)
    # Within each batch, B and C must share a stratum
    assert strata[10] == strata[20] and strata[11] == strata[21]

    # Non-pairwise 3-level contrast must NOT isolate target groups into separate strata (would leak into WFR)
    meta3 = pd.DataFrame({"group": pd.Categorical(["A"] * 6 + ["B"] * 6 + ["C"] * 6, categories=["A", "B", "C"])}, index=[f"D{d:02d}" for d in range(18)])
    _, _, _, strata3, _, _ = build_design_matrix(meta3, "~ 0 + group", "0.5*group[A] + 0.5*group[B] - group[C]")
    assert strata3 is None

    # Interaction-term pairwise contrast (string and numeric vector) must also return batch_strata=None
    rows_int = [{"donor": f"D{d:02d}", "group": ["A", "B", "C"][d // 8], "batch": f"b{(d // 4) % 2}"} for d in range(24)]
    meta_int = pd.DataFrame(rows_int).set_index("donor")
    meta_int["group"] = pd.Categorical(meta_int["group"], categories=["A", "B", "C"])
    meta_int["batch"] = pd.Categorical(meta_int["batch"], categories=["b0", "b1"])
    _, _, _, s_int_str, _, _ = build_design_matrix(meta_int, "~ group * batch", "group[T.B]:batch[T.b1] - group[T.C]:batch[T.b1]")
    _, _, _, s_int_vec, _, _ = build_design_matrix(meta_int, "~ group * batch", [0, 0, 0, 0, 1, -1])
    assert s_int_str is None and s_int_vec is None
    # Cross-term contrast must also return batch_strata=None
    _, _, _, s_cross, _, _ = build_design_matrix(meta_int, "~ group + batch", "group[T.B] - batch[T.b1]")
    assert s_cross is None
    # True-null 3-level contrast with random per-donor per-cluster embedding shift (norm 2.0) must stay calibrated
    hits = 0
    for s in range(15):
        rg = np.random.default_rng(9100 + s)
        cents = rg.normal(0, 1, (6, 12)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 10.0
        Xe, dl = [], []
        for d in range(18):
            ass = rg.choice(6, 240)
            shifts = rg.normal(0, 1, (6, 12)); shifts = shifts / np.linalg.norm(shifts, axis=1, keepdims=True) * 2.0
            Xe.append((cents[ass] + shifts[ass] + rg.normal(0, 1, (240, 12))).astype(np.float32))
            dl.append(np.full(240, f"D{d:02d}"))
        r3 = fl.fit_arrays(np.vstack(Xe), np.concatenate(dl), meta3, design="~ 0 + group", contrast="0.5*group[A] + 0.5*group[B] - group[C]", align="auto", seed=s, device="cpu")
        hits += int(r3.da_sig.any())
    assert hits <= 3, f"3-level contrast null leaked into WFR: {hits}/15"


def test_unbiased_sigma2_0_and_within_block_longitudinal_leverage():
    """Verify max-outside-mean reduces pure-Poisson sigma2_0 bias and within-block lambda_max(H_gg) <= 1."""
    from fulcrum.glmm import fit_null_only_batch
    rg = np.random.default_rng(123)
    D, M = 30, 200
    C = rg.poisson(0.5, size=(D, M)).astype(np.float64)
    off = np.zeros(D, dtype=np.float64)
    X0 = np.ones((D, 1), dtype=np.float64)
    nl = fit_null_only_batch(C, off, X0, 2)
    # Pure Poisson (true sigma2_0 = 0): median sigma2_0 should be well below the old max-inside-mean ~0.91 bias
    assert float(np.median(nl.sigma2_0)) < 0.15

    # Structural-zero multi-tissue cohort (28 zero donors + 28 donors with true sigma2_0 = 2.0):
    # W0^2-weighted MoM must recover ~2.0 instead of crushing sigma2_0 to 0.
    C_sz = np.zeros((56, 100), dtype=np.float64)
    for d in range(28, 56):
        C_sz[d] = rg.poisson(np.clip(50.0 * np.exp(rg.normal(0, np.sqrt(2.0), 100)), 0.0, 1e6))
    X0_sz = np.column_stack([np.ones(56), np.array([0.0] * 28 + [1.0] * 28)])
    nl_sz = fit_null_only_batch(C_sz, np.zeros(56), X0_sz, 3)
    assert 1.2 <= float(np.median(nl_sz.sigma2_0)) <= 2.8

    # Within-block longitudinal design (~ treatment + timepoint, block_key="patient", 4 biopsies/patient)
    n_cl, K, G = 4, 10, 40
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    Zl, Xl, sl, tl, tpl, pl = [], [], [], [], [], []
    for p in range(8):
        for tp in range(4):
            tr = "drug" if tp >= 2 else "base"
            ass = rg.choice(n_cl, 80)
            Zl.append((cents[ass] + rg.normal(0, 1, (80, K))).astype(np.float32))
            Xl.append(rg.normal(0, 0.5, (80, G)).astype(np.float32))
            sl.append(np.full(80, f"P{p}_T{tp}"))
            tl.append(np.full(80, tr))
            tpl.append(np.full(80, f"half{tp % 2}"))
            pl.append(np.full(80, f"P{p}"))
    ad_l = ad.AnnData(
        X=np.vstack(Xl),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl),
            "treatment": pd.Categorical(np.concatenate(tl), categories=["base", "drug"]),
            "half": pd.Categorical(np.concatenate(tpl)),
            "patient": pd.Categorical(np.concatenate(pl)),
        }),
    )
    ad_l.obsm["X_pca"] = np.vstack(Zl)
    r = fl.fit(ad_l, design="~ treatment + half", sample_key="sample", block_key="patient", contrast="treatment", test_intrinsic=True, seed=0, device="cpu")
    assert np.all(np.isfinite(r.da_fdr)) and np.all(np.isfinite(r.state_fdr))


def test_mundlak_preserves_unaligned_intrinsic_shift():
    """Verify single-pass Mundlak within-donor GCV-ridge recovers >90% of unaligned intrinsic shift in independent Z."""
    rg = np.random.default_rng(77)
    D, K, G = 16, 10, 200
    Xe, Xx, dl = [], [], []
    sh_g = np.zeros(G); sh_g[:50] = 0.6
    for d in range(D):
        cond = 1 if d >= 8 else 0
        z = rg.normal(0, 1, (200, K))
        if cond:
            z[:, 1] += 1.2
        x = rg.normal(0, 0.5, (200, G)) + 0.1 * z[:, :1] * sh_g[None, :]
        if cond:
            x += sh_g[None, :]
        Xe.append(z.astype(np.float32)); Xx.append(x.astype(np.float32)); dl.append(np.full(200, f"D{d:02d}"))
    meta = pd.DataFrame({"condition": pd.Categorical(["ctrl"] * 8 + ["case"] * 8, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(np.vstack(Xe), np.concatenate(dl), meta, design="~ condition", contrast="condition", X_expr=np.vstack(Xx), test_intrinsic=True, align="none", seed=0, device="cpu")
    assert float(r.intrinsic.gene_lfc[:50].mean()) > 0.54
    assert float(r.state_sig.mean()) > 0.90


def test_omnibus_stage2_multivariate_cauchy_and_nan_pool_filter():
    """Verify q>=2 omnibus multivariate Cauchy gauge neutralizes closure and NaN null draws are excluded from p-values."""
    from fulcrum.calibration import _empirical_pvals_pooled
    obs = np.array([5.0])
    null_clean = np.full((10, 2), 1.0)
    null_with_nan = np.concatenate([null_clean, np.full((10, 2), np.nan)], axis=0)
    p1 = _empirical_pvals_pooled(obs, null_clean)
    p2 = _empirical_pvals_pooled(obs, null_with_nan)
    assert np.allclose(p1, p2)
    # +inf null draws (from logsf underflow) must be counted as >= obs, not dropped
    null_with_inf = np.concatenate([null_clean, np.full((10, 2), np.inf)], axis=0)
    p3 = _empirical_pvals_pooled(obs, null_with_inf)
    assert float(p3[0]) > 0.45

    from fulcrum.gauge import _multivariate_cauchy_mode_batch
    B, M, q = 2, 10, 2
    beta_v = np.zeros((B, M, q))
    beta_v[:, :, 0] -= 1.2
    beta_v[:, :, 1] += 0.8
    beta_v[:, 0, :] += np.array([3.5, -2.0])  # 1 shifted outlier leaf
    Info = np.broadcast_to(np.eye(q)[None, None, :, :] * 25.0, (B, M, q, q)).copy()
    phi = np.ones((B, M))
    w = np.ones(M) / M
    c_q = _multivariate_cauchy_mode_batch(beta_v, Info, phi, w)
    assert np.allclose(c_q[:, 0], 1.2, atol=0.1)
    assert np.allclose(c_q[:, 1], -0.8, atol=0.1)
