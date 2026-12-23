from __future__ import annotations
import time
import numpy as np
import anndata
import scanpy as sc
import graphtools
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import minimize
from typing import Any, List, Tuple, Dict, Union

# ----------------------------------------------------------------------
# Global constants
# ----------------------------------------------------------------------
TARGET_SUM = 10_000.0
EPS = 1e-12
DEFAULT_SCALE = 0.001

# ----------------------------------------------------------------------
# Helper functions – all top‑level (required by the rules)
# ----------------------------------------------------------------------
def _normalize_total(mat: np.ndarray, target: float = TARGET_SUM) -> np.ndarray:
    """Scale each row to a given total."""
    lib = mat.sum(axis=1, keepdims=True)
    scale = np.divide(target, lib, out=np.ones_like(lib), where=lib != 0)
    return mat * scale


def _scale_per_cell(mat: np.ndarray, target_lib: np.ndarray) -> np.ndarray:
    """Scale each row to a supplied library size."""
    cur = mat.sum(axis=1, keepdims=True)
    scale = np.divide(target_lib[:, None], cur,
                      out=np.ones_like(cur), where=cur != 0)
    return mat * scale


def _apply_vst(arr: np.ndarray, vst: str) -> np.ndarray:
    if vst == "log1p":
        return np.log1p(arr)
    if vst == "sqrt":
        return np.sqrt(arr)
    if vst == "anscombe":
        return np.sqrt(arr + 3.0 / 8.0)
    raise ValueError(f"Unsupported VST: {vst}")


def _inverse_vst(arr: np.ndarray, vst: str) -> np.ndarray:
    if vst == "log1p":
        return np.expm1(arr)
    if vst == "sqrt":
        return np.square(arr)
    if vst == "anscombe":
        inv = np.square(arr) - 3.0 / 8.0
        inv[inv < 0] = 0.0
        return inv
    raise ValueError(f"Unsupported VST: {vst}")


def _transform_counts(counts: np.ndarray, vst: str) -> np.ndarray:
    """VST → total‑normalisation."""
    return _normalize_total(_apply_vst(counts, vst), TARGET_SUM)


def _lowrank_sqrt_multiple(
    counts: np.ndarray,
    libsize: np.ndarray,
    ranks: List[int],
    random_state: Union[int, np.random.Generator],
) -> Dict[str, np.ndarray]:
    """Low‑rank reconstruction on sqrt‑transformed data for many ranks."""
    sqrt_counts = np.sqrt(counts)
    max_k = max(ranks)
    svd = TruncatedSVD(
        n_components=max_k,
        algorithm="randomized",
        random_state=random_state,
    )
    U = svd.fit_transform(sqrt_counts)
    V = svd.components_
    out = {}
    for k in ranks:
        Uk = U[:, :k]
        Vk = V[:k, :]
        rec = np.square(Uk @ Vk)
        rec = _scale_per_cell(rec, libsize)
        out[f"lowrank_sqrt_{k}"] = np.maximum(rec, EPS)
    return out


def _lowrank_vst_multiple(
    counts: np.ndarray,
    libsize: np.ndarray,
    ranks: List[int],
    vst: str,
    random_state: Union[int, np.random.Generator],
) -> Dict[str, np.ndarray]:
    """Low‑rank reconstruction on any VST‑transformed data for many ranks."""
    transformed = _transform_counts(counts, vst)          # VST + total‑norm
    max_k = max(ranks)
    svd = TruncatedSVD(
        n_components=max_k,
        algorithm="randomized",
        random_state=random_state,
    )
    U = svd.fit_transform(transformed)
    V = svd.components_
    out = {}
    for k in ranks:
        Uk = U[:, :k]
        Vk = V[:k, :]
        rec = Uk @ Vk                                        # still in VST space
        rec = _inverse_vst(rec, vst)                        # back to raw scale
        rec = _scale_per_cell(rec, libsize)
        out[f"lowrank_vst_{k}"] = np.maximum(rec, EPS)
    return out


def _build_cell_graph(
    transformed_hvg: np.ndarray,
    n_pca: int,
    knn: int,
    decay: float,
    random_state: Union[int, np.random.Generator],
    n_jobs: int,
) -> np.ndarray:
    """Construct the cell diffusion operator on the highly‑variable genes."""
    n_pca_use = n_pca if transformed_hvg.shape[1] > n_pca else None
    graph = graphtools.Graph(
        transformed_hvg,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn * 2,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        thresh=1e-4,
    )
    return graph.diff_op


def _cell_diff_components(
    diff_op: np.ndarray,
    transformed: np.ndarray,
    libsize: np.ndarray,
    vst: str,
    max_t: int,
) -> List[np.ndarray]:
    """Successive diffusion of the VST‑normalized matrix."""
    comps = []
    cur = transformed.copy()
    for _ in range(max_t):
        cur = diff_op.dot(cur)
        comp = _inverse_vst(cur, vst)
        comp = _scale_per_cell(comp, libsize)
        comps.append(np.maximum(comp, EPS))
    return comps


def _cell_raw_diff(
    diff_op: np.ndarray,
    raw_counts: np.ndarray,
    libsize: np.ndarray,
) -> np.ndarray:
    """Diffusion of the raw (integer) count matrix."""
    raw_smooth = diff_op.dot(raw_counts)
    raw_smooth = _scale_per_cell(raw_smooth, libsize)
    return np.maximum(raw_smooth, EPS)


def _gene_diff_multiple(
    transformed: np.ndarray,
    libsize: np.ndarray,
    knn_gene: int,
    max_t: int,
    n_pca: int,
    decay: float,
    random_state: Union[int, np.random.Generator],
    n_jobs: int,
    vst: str,
) -> List[np.ndarray]:
    """Gene‑wise diffusion for a sequence of timesteps."""
    transposed = transformed.T
    n_pca_use = n_pca if transposed.shape[1] > n_pca else None
    graph = graphtools.Graph(
        transposed,
        n_pca=n_pca_use,
        knn=knn_gene,
        knn_max=knn_gene * 2,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        thresh=1e-4,
    )
    diff_op = graph.diff_op
    cur = transposed.copy()
    out = []
    for _ in range(max_t):
        cur = diff_op.dot(cur)
        comp = _inverse_vst(cur.T, vst)
        comp = _scale_per_cell(comp, libsize)
        out.append(np.maximum(comp, EPS))
    return out


def _gene_knn_smoothing(
    counts: np.ndarray,
    knn: int = 10,
    n_components: int = 30,
    random_state: Union[int, np.random.Generator] = 0,
    n_jobs: int = 2,
) -> np.ndarray:
    """K‑NN smoothing in gene space (the original implementation)."""
    gene_mat = counts.T.astype(np.float64)
    n_comp = min(n_components, gene_mat.shape[0] - 1, gene_mat.shape[1])
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
    gene_emb = svd.fit_transform(gene_mat)
    nn = NearestNeighbors(
        n_neighbors=knn,
        metric="euclidean",
        algorithm="auto",
        n_jobs=n_jobs,
    )
    nn.fit(gene_emb)
    distances, indices = nn.kneighbors(gene_emb, return_distance=True)
    sim = 1.0 / (distances + 1e-12)
    row_sums = sim.sum(axis=1, keepdims=True)
    sim_norm = sim / row_sums
    n_genes = gene_mat.shape[0]
    rows = np.repeat(np.arange(n_genes), knn)
    cols = indices.ravel()
    data = sim_norm.ravel()
    W = csr_matrix((data, (rows, cols)), shape=(n_genes, n_genes))
    return counts @ W.T


def _baseline_component(libsize: np.ndarray, gene_counts: np.ndarray) -> np.ndarray:
    """Library‑size‑scaled global gene frequencies (the “baseline”)."""
    total_counts = gene_counts.sum()
    p_g = gene_counts / total_counts if total_counts > 0 else np.zeros_like(gene_counts)
    return np.maximum(libsize[:, None] * p_g[None, :], EPS)


def _detection_rate_component(libsize: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Library‑size scaled detection probability per gene."""
    detection_rate = (counts > 0).astype(np.float64).mean(axis=0)
    return np.maximum(libsize[:, None] * detection_rate[None, :], EPS)


def _hvg_mask(counts: np.ndarray, n_top_genes: int) -> np.ndarray:
    """Highly‑variable‑gene mask (Seurat flavour)."""
    adata = anndata.AnnData(counts.copy())
    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top_genes,
        flavor="seurat",
        inplace=True,
    )
    return np.asarray(adata.var["highly_variable"])


def _weight_sum_constraint(w: np.ndarray) -> float:
    return np.sum(w) - 1.0


def _objective_weights(
    w: np.ndarray,
    components: List[np.ndarray],
    heldout_lognorm: np.ndarray,
) -> float:
    mixed = np.zeros_like(components[0])
    for wi, comp in zip(w, components):
        mixed += wi * comp
    mixed = np.maximum(mixed, EPS)
    mixed = _normalize_total(mixed, TARGET_SUM)
    mixed_log = np.log1p(mixed)
    return float(np.mean((heldout_lognorm - mixed_log) ** 2))


def _optimise_weights(
    components: List[np.ndarray],
    heldout_lognorm: np.ndarray,
    lower_bounds: List[float] | None = None,
) -> Tuple[np.ndarray, float]:
    n = len(components)
    x0 = np.full(n, 1.0 / n)
    cons = {"type": "eq", "fun": _weight_sum_constraint}
    bounds = [(0.0, 1.0) for _ in range(n)]
    if lower_bounds is not None:
        for i, lb in enumerate(lower_bounds):
            if lb is not None:
                bounds[i] = (lb, 1.0)
    res = minimize(
        _objective_weights,
        x0,
        args=(components, heldout_lognorm),
        method="SLSQP",
        bounds=bounds,
        constraints=[cons],
        options={"maxiter": 250, "ftol": 1e-9},
    )
    if not res.success:
        return x0, _objective_weights(x0, components, heldout_lognorm)
    w_opt = np.clip(res.x, 0.0, 1.0)
    total = w_opt.sum()
    if total > 0:
        w_opt /= total
    else:
        w_opt = np.full_like(w_opt, 1.0 / n)
    return w_opt, float(res.fun)


# ----------------------------------------------------------------------
# Main denoising routine (improved)
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    budget_s: int | None = 200,
    random_state: Union[int, np.random.Generator] = 42,
    knn: int = 15,
    t_cell: int = 5,               # more diffusion steps than before
    knn_gene: int = 30,
    t_gene: int = 2,                # two gene‑wise diffusion steps
    lowrank_n: int = 80,
    lowrank_ranks: List[int] = (30, 80),
    lowrank_vst_ranks: List[int] = (30, 80),
    n_pca: int = 30,
    decay: float = 0.5,
    vst: str | None = "log1p",
    n_top_genes_vals: List[int] | None = None,
    n_jobs: int = 2,
    scale: float = DEFAULT_SCALE,
    verbose: bool = True,
    gene_knn: int = 10,
    gene_knn_pca: int = 30,
    **kwargs: Any,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising.

    The function follows the original pipeline but adds:
      • gene‑wise diffusion for up to `t_gene` steps,
      • cell‑wise diffusion for up to `t_cell` steps,
      • multiple low‑rank bases for both sqrt‑ and VST‑transformed data,
      • a small grid over the number of HVGs (two sensible defaults).

    The final output is scaled to `scale * sum(X)` as required by the
    evaluation harness.
    """
    start_time = time.time()
    rng = np.random.default_rng(random_state)

    X = np.asarray(X, dtype=np.float64)
    n_cells, n_genes = X.shape
    original_total = X.sum()

    # ------------------------------------------------------------------
    # 1️⃣ Sub‑sampling for fast weight optimisation (hold‑out)
    # ------------------------------------------------------------------
    if budget_s is None:
        budget_s = min(n_cells, 300)
    else:
        budget_s = min(int(budget_s), n_cells, 300)

    if budget_s < n_cells:
        idx_sub = rng.choice(n_cells, size=budget_s, replace=False)
    else:
        idx_sub = np.arange(n_cells)

    X_sub = X[idx_sub]

    # hold‑out split (10 % of the molecules)
    holdout_frac = 0.10
    X_int = np.rint(np.maximum(X_sub, 0)).astype(np.int64)
    X_seen_int = rng.binomial(X_int, 1.0 - holdout_frac)
    X_heldout_int = X_int - X_seen_int
    X_seen = X_seen_int.astype(np.float64)          # training part
    X_heldout = X_heldout_int.astype(np.float64)    # validation part

    libsize_sub = X_seen.sum(axis=1)                # per‑cell library sizes (training)

    heldout_norm_sub = _normalize_total(X_heldout, TARGET_SUM)
    heldout_lognorm = np.log1p(heldout_norm_sub)

    # ------------------------------------------------------------------
    # 2️⃣ Pre‑compute heavy components that do NOT depend on the HVG mask
    # ------------------------------------------------------------------
    raw_sub = np.maximum(X_seen, EPS)               # raw counts (sub‑sample)
    baseline_sub = _baseline_component(libsize_sub, X_seen.sum(axis=0))
    detection_sub = _detection_rate_component(libsize_sub, X_seen)

    # low‑rank reconstructions – sqrt and VST, several ranks
    lowrank_sqrt_sub = _lowrank_sqrt_multiple(
        counts=X_seen,
        libsize=libsize_sub,
        ranks=list(lowrank_ranks),
        random_state=random_state,
    )

    lowrank_vst_sub = _lowrank_vst_multiple(
        counts=X_seen,
        libsize=libsize_sub,
        ranks=list(lowrank_vst_ranks),
        vst=vst,
        random_state=random_state,
    )

    # VST‑transform the *training* matrix (needed for cell‑graph & gene‑graph)
    transformed_sub = _transform_counts(X_seen, vst)
    inv_transformed_sub = _inverse_vst(transformed_sub, vst)
    inv_transformed_sub = _scale_per_cell(inv_transformed_sub, libsize_sub)

    # gene‑wise diffusion (independent of the HVG mask)
    gene_diffs_sub = _gene_diff_multiple(
        transformed=transformed_sub,
        libsize=libsize_sub,
        knn_gene=knn_gene,
        max_t=t_gene,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        vst=vst,
    )
    gene_knn_sub = _gene_knn_smoothing(
        X_seen,
        knn=gene_knn,
        n_components=gene_knn_pca,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 3️⃣ HVG‑mask grid (default two sensible values)
    # ------------------------------------------------------------------
    if n_top_genes_vals is None:
        # Two common defaults – 2 k and 3 k (or the maximum possible)
        v1 = min(2000, n_genes)
        v2 = min(3000, n_genes)
        n_top_genes_vals = [v1] if v1 == v2 else [v1, v2]

    # ------------------------------------------------------------------
    # 4️⃣ Scan the small grid, keep the best weight set
    # ------------------------------------------------------------------
    best_mse = np.inf
    best_weights: np.ndarray | None = None
    best_comp_names: List[str] | None = None
    best_params: Dict[str, Any] | None = None

    for cur_n_top in n_top_genes_vals:
        # 4A – highly‑variable‑gene mask
        hvg_mask = _hvg_mask(X_seen, cur_n_top)

        # 4B – cell‑graph (depends on HVG mask)
        try:
            diff_op = _build_cell_graph(
                transformed_hvg=transformed_sub[:, hvg_mask],
                n_pca=n_pca,
                knn=knn,
                decay=decay,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        except Exception as e:
            if verbose:
                print(
                    f"[magic_denoise] graph construction failed "
                    f"n_top={cur_n_top}: {e}"
                )
            continue

        # 4C – cell‑wise diffusion components
        cell_diffs = _cell_diff_components(
            diff_op=diff_op,
            transformed=transformed_sub,
            libsize=libsize_sub,
            vst=vst,
            max_t=t_cell,
        )
        cell_raw = _cell_raw_diff(diff_op, X_seen, libsize_sub)

        # 4D – assemble all components for the optimisation problem
        components: List[np.ndarray] = []
        comp_names: List[str] = []

        # --- basic pieces -------------------------------------------------
        components.append(raw_sub);                comp_names.append("raw")
        components.append(inv_transformed_sub);    comp_names.append("inv_vst")
        for i, cd in enumerate(cell_diffs, start=1):
            components.append(cd);                comp_names.append(f"cell_t{i}")
        components.append(cell_raw);               comp_names.append("cell_raw")
        for i, gd in enumerate(gene_diffs_sub, start=1):
            components.append(gd);                comp_names.append(f"gene_t{i}")
        components.append(gene_knn_sub);           comp_names.append("gene_knn")
        # --- low‑rank families ---------------------------------------------
        for k in lowrank_sqrt_sub:
            components.append(lowrank_sqrt_sub[k]); comp_names.append(k)
        for k in lowrank_vst_sub:
            components.append(lowrank_vst_sub[k]); comp_names.append(k)
        # --- simple baselines -----------------------------------------------
        components.append(baseline_sub);            comp_names.append("baseline")
        components.append(detection_sub);           comp_names.append("detect")

        # Lower‑bound constraints (keep gene‑knn from collapsing to zero)
        lower_bounds = [None] * len(components)
        if "gene_knn" in comp_names:
            lower_bounds[comp_names.index("gene_knn")] = 1e-6

        # Optimise the convex combination on the hold‑out data
        w_opt, mse = _optimise_weights(components, heldout_lognorm,
                                       lower_bounds=lower_bounds)

        if verbose:
            print(
                f"[magic_denoise] n_top={cur_n_top:<5} held‑out MSE={mse:.6f}"
            )
        if mse < best_mse:
            best_mse = mse
            best_weights = w_opt
            best_comp_names = list(comp_names)
            best_params = {
                "vst": vst,
                "n_top_genes": cur_n_top,
                "knn": knn,
                "t_cell": t_cell,
                "t_gene": t_gene,
                "decay": decay,
            }

    # ------------------------------------------------------------------
    # 5️⃣ sanity‑check – we should have found a solution
    # ------------------------------------------------------------------
    if best_weights is None or best_params is None or best_comp_names is None:
        raise RuntimeError("Weight optimisation failed – no valid candidate found.")

    # ------------------------------------------------------------------
    # 6️⃣ Re‑compute every component on the *full* matrix using the
    #     best hyper‑parameters (no sub‑sampling any more)
    # ------------------------------------------------------------------
    best_vst = best_params["vst"]
    best_n_top = best_params["n_top_genes"]
    best_knn = best_params["knn"]
    best_t_cell = best_params["t_cell"]
    best_t_gene = best_params["t_gene"]
    best_decay = best_params["decay"]

    # library sizes for the full data
    libsize_full = X.sum(axis=1)

    # ---- VST‑transform & its inverse (full matrix) ----
    transformed_full = _transform_counts(X, best_vst)
    inv_transformed_full = _inverse_vst(transformed_full, best_vst)
    inv_transformed_full = _scale_per_cell(inv_transformed_full, libsize_full)

    # ---- low‑rank reconstructions (full matrix) ----
    lowrank_sqrt_full = _lowrank_sqrt_multiple(
        counts=X,
        libsize=libsize_full,
        ranks=list(lowrank_ranks),
        random_state=random_state,
    )
    lowrank_vst_full = _lowrank_vst_multiple(
        counts=X,
        libsize=libsize_full,
        ranks=list(lowrank_vst_ranks),
        vst=best_vst,
        random_state=random_state,
    )

    # ---- cell‑graph & cell‑wise diffusion (full) ----
    hvg_mask_full = _hvg_mask(X, best_n_top)
    diff_op_full = _build_cell_graph(
        transformed_hvg=transformed_full[:, hvg_mask_full],
        n_pca=n_pca,
        knn=best_knn,
        decay=best_decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    cell_diffs_full = _cell_diff_components(
        diff_op=diff_op_full,
        transformed=transformed_full,
        libsize=libsize_full,
        vst=best_vst,
        max_t=best_t_cell,
    )
    cell_raw_full = _cell_raw_diff(diff_op_full, X, libsize_full)

    # ---- gene‑graph & gene‑wise diffusion (full) ----
    gene_diffs_full = _gene_diff_multiple(
        transformed=transformed_full,
        libsize=libsize_full,
        knn_gene=knn_gene,
        max_t=best_t_gene,
        n_pca=n_pca,
        decay=best_decay,
        random_state=random_state,
        n_jobs=n_jobs,
        vst=best_vst,
    )
    gene_knn_full = _gene_knn_smoothing(
        X,
        knn=gene_knn,
        n_components=gene_knn_pca,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ---- simple baselines (full) ----
    baseline_full = _baseline_component(libsize_full, X.sum(axis=0))
    detection_full = _detection_rate_component(libsize_full, X)

    # ------------------------------------------------------------------
    # 7️⃣ Build a name → component dictionary for the **full** data
    # ------------------------------------------------------------------
    name_to_component: Dict[str, np.ndarray] = {
        "raw": np.maximum(X, EPS),
        "inv_vst": inv_transformed_full,
        "cell_raw": cell_raw_full,
        "gene_knn": gene_knn_full,
        "baseline": baseline_full,
        "detect": detection_full,
    }
    for i, comp in enumerate(cell_diffs_full, start=1):
        name_to_component[f"cell_t{i}"] = comp
    for i, comp in enumerate(gene_diffs_full, start=1):
        name_to_component[f"gene_t{i}"] = comp
    for k, comp in lowrank_sqrt_full.items():
        name_to_component[k] = comp
    for k, comp in lowrank_vst_full.items():
        name_to_component[k] = comp

    # ------------------------------------------------------------------
    # 8️⃣ Linear blend using the *optimal* weights
    # ------------------------------------------------------------------
    final_denoised = np.zeros_like(X, dtype=np.float64)
    for w, nm in zip(best_weights, best_comp_names):
        if w <= 0.0:
            continue
        final_denoised += w * name_to_component[nm]

    final_denoised = np.maximum(final_denoised, EPS)

    # ------------------------------------------------------------------
    # 9️⃣ Final scaling (required by the evaluation harness)
    # ------------------------------------------------------------------
    final_denoised = final_denoised * (scale * original_total / final_denoised.sum())
    final_denoised = np.maximum(final_denoised, EPS)

    # ------------------------------------------------------------------
    # 10️⃣ Reporting
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        weight_str = ", ".join(
            f"{nm}={wt:.3f}" for nm, wt in zip(best_comp_names, best_weights) if wt > 0
        )
        print("[magic_denoise] selected VST          :", best_vst)
        print("[magic_denoise] selected n_top_genes :", best_n_top)
        print("[magic_denoise] selected knn        :", best_knn)
        print("[magic_denoise] selected t_cell     :", best_t_cell)
        print("[magic_denoise] selected t_gene     :", best_t_gene)
        print("[magic_denoise] selected decay      :", best_decay)
        print("[magic_denoise] blending weights    :", weight_str)
        print("[magic_denoise] best held‑out MSE   :", f"{best_mse:.6f}")
        print("[magic_denoise] total runtime (s)   :", f"{elapsed:.1f}")

    return final_denoised
