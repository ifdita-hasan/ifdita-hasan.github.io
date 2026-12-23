import time
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, NMF
from sklearn.neighbors import NearestNeighbors
import scanpy as sc
import anndata
from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_squared_error
# poisson_nll_loss is provided in the evaluation environment
# scprep.utils.toarray is also provided

# ----------------------------------------------------------------------
# Helper transforms
# ----------------------------------------------------------------------
def _log_transform(X: np.ndarray) -> np.ndarray:
    return np.log1p(X)


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(X, 0.0))


def _asinh_transform(X: np.ndarray) -> np.ndarray:
    """Arcsinh (variance‑stabilising) transform."""
    return np.arcsinh(np.maximum(X, 0.0))


# ----------------------------------------------------------------------
# Scaling utilities
# ----------------------------------------------------------------------
def _scale_to_target(X: np.ndarray, target: float = 10000.0) -> np.ndarray:
    lib = X.sum(axis=1, keepdims=True)
    factor = np.where(lib > 0, target / lib, 0.0)
    return X * factor


# ----------------------------------------------------------------------
# Highly variable gene selection (uses Scanpy)
# ----------------------------------------------------------------------
def _select_hvg_scanpy(counts: np.ndarray, n_top: int = 2000) -> np.ndarray:
    adata = anndata.AnnData(X=counts)
    sc.pp.normalize_total(adata, target_sum=10000.0)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat",
        n_top_genes=n_top,
        subset=False,
    )
    mask = np.asarray(adata.var["highly_variable"])
    if mask.sum() == 0:
        mask[:] = True
    return mask


# ----------------------------------------------------------------------
# Dimensionality reduction
# ----------------------------------------------------------------------
def _pca_embedding(
    X: np.ndarray, n_components: int, random_state: int = 0
) -> tuple[np.ndarray, PCA]:
    max_pc = min(X.shape[0] - 1, X.shape[1])
    n_components = min(n_components, max_pc)
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
        copy=True,
    )
    Z = pca.fit_transform(X)
    return Z, pca


# ----------------------------------------------------------------------
# Build diffusion operator (MAGIC‑style)
# ----------------------------------------------------------------------
def _build_adjacency(
    distances: np.ndarray,
    indices: np.ndarray,
    sigma: np.ndarray,
    knn: int,
    eps: float = 1e-12,
) -> sp.csr_matrix:
    n = distances.shape[0]
    d_knn = distances[:, : knn + 1].ravel()
    i_knn = indices[:, : knn + 1].ravel()
    row = np.repeat(np.arange(n), knn + 1)
    sigma_i = np.repeat(sigma, knn + 1)
    sigma_j = sigma[i_knn]
    w = np.exp(-(d_knn ** 2) / (sigma_i * sigma_j + eps))
    W = sp.csr_matrix((w, (row, i_knn)), shape=(n, n))
    # symmetrize
    W = (W + W.T) * 0.5
    row_sum = np.asarray(W.sum(axis=1)).ravel()
    inv = np.where(row_sum > 0, 1.0 / row_sum, 0.0)
    D_inv = sp.diags(inv)
    M = D_inv.dot(W)
    return M


# ----------------------------------------------------------------------
# Metric utilities (used only inside hyper‑parameter search)
# ----------------------------------------------------------------------
def _mse_log(test_counts: np.ndarray, pred_counts: np.ndarray, target: float = 10000.0) -> float:
    lib_test = test_counts.sum(axis=1, keepdims=True)
    scale_test = np.where(lib_test > 0, target / lib_test, 0.0)
    log_test = np.log1p(test_counts * scale_test)
    lib_pred = pred_counts.sum(axis=1, keepdims=True)
    scale_pred = np.where(lib_pred > 0, target / lib_pred, 0.0)
    log_pred = np.log1p(pred_counts * scale_pred)
    return float(np.mean((log_test - log_pred) ** 2))


def _poisson_nll(train_counts: np.ndarray, test_counts: np.ndarray, pred_counts: np.ndarray) -> float:
    init_sum = float(train_counts.sum())
    target_sum = float(test_counts.sum())
    if init_sum == 0.0:
        lam = np.zeros_like(pred_counts, dtype=np.float64)
    else:
        lam = pred_counts * (target_sum / init_sum)
    eps = 1e-12
    lam = np.clip(lam, eps, None)
    # Poisson NLL is provided by the environment
    return float(poisson_nll_loss(lam, test_counts))


# ----------------------------------------------------------------------
# Re‑construction methods
# ----------------------------------------------------------------------
def _pca_reconstruct(
    counts_int: np.ndarray,
    n_components: int,
    libsize_original: np.ndarray,
    random_state: int = 0,
) -> np.ndarray:
    X_norm = _scale_to_target(counts_int.astype(np.float64), target=10000.0)
    X_log = np.log1p(X_norm)

    max_pc = min(counts_int.shape[0] - 1, counts_int.shape[1])
    n_components = min(n_components, max_pc)

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
        copy=True,
    )
    Z = pca.fit_transform(X_log)
    X_log_rec = pca.inverse_transform(Z)
    X_counts = np.expm1(np.maximum(X_log_rec, 0.0))
    cur_sum = X_counts.sum(axis=1, keepdims=True)
    scale_back = np.where(cur_sum > 0, libsize_original[:, None] / cur_sum, 0.0)
    return X_counts * scale_back


def _nmf_reconstruct(
    counts_int: np.ndarray,
    n_components: int,
    libsize_original: np.ndarray,
    random_state: int = 0,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> np.ndarray:
    X_norm = _scale_to_target(counts_int.astype(np.float64), target=10000.0)
    X_log = np.log1p(X_norm)

    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )
    W = model.fit_transform(X_log)
    H = model.components_
    X_log_rec = np.dot(W, H)
    X_counts = np.expm1(np.maximum(X_log_rec, 0.0))
    cur_sum = X_counts.sum(axis=1, keepdims=True)
    scale_back = np.where(cur_sum > 0, libsize_original[:, None] / cur_sum, 0.0)
    return X_counts * scale_back


# ----------------------------------------------------------------------
# Smoothing (MAGIC‑style) with adaptive gene‑wise weight
# ----------------------------------------------------------------------
def _apply_smoothing_counts(
    counts_int: np.ndarray,
    libsize_original: np.ndarray,
    cfg: dict,
    random_state: int = 0,
    n_top_hvg: int | None = None,
    n_pca: int = 30,
) -> np.ndarray:
    # pick the right transform
    if cfg["transform"] == "log":
        tf = _log_transform
    elif cfg["transform"] == "sqrt":
        tf = _sqrt_transform
    elif cfg["transform"] == "asinh":
        tf = _asinh_transform
    else:
        raise ValueError(f"unknown transform {cfg['transform']}")

    X_norm = _scale_to_target(counts_int.astype(np.float64), target=10000.0)
    X_full = tf(X_norm)

    n_genes = counts_int.shape[1]
    if n_top_hvg is None:
        n_top_hvg = min(2000, max(500, int(0.05 * n_genes)))
    hvg_mask = _select_hvg_scanpy(counts_int, n_top=n_top_hvg)
    X_hvg = X_full[:, hvg_mask]

    pc_dim = min(n_pca, X_hvg.shape[0] - 1, X_hvg.shape[1])
    Z, _ = _pca_embedding(X_hvg, n_components=pc_dim, random_state=random_state)

    knn = cfg["knn"]
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=1,
    )
    nbrs.fit(Z)
    distances, indices = nbrs.kneighbors(Z, return_distance=True)
    sigma = distances[:, knn]
    M = _build_adjacency(distances, indices, sigma, knn, eps=1e-12)

    X_smooth = X_full.copy()
    for _ in range(cfg["t"]):
        X_smooth = M.dot(X_smooth)

    w_adj = cfg["w_adj"]
    pred_trans = (1.0 - w_adj) * X_full + w_adj * X_smooth
    pred_counts = np.expm1(np.maximum(pred_trans, 0.0))
    cur_sum = pred_counts.sum(axis=1, keepdims=True)
    scale_back = np.where(
        cur_sum > 0,
        libsize_original[:, None] / cur_sum,
        0.0,
    )
    denoised = pred_counts * scale_back
    return denoised


# ----------------------------------------------------------------------
# Hyper‑parameter search for smoothing (log / sqrt / asinh)
# ----------------------------------------------------------------------
def _search_smoothing_config(
    obs_int: np.ndarray,
    test_int: np.ndarray,
    libsize_original: np.ndarray,
    *,
    random_state: int = 0,
    knn_list: list[int] | None = None,
    t_max: int = 3,
    n_top_hvg: int | None = None,
    n_pca: int = 30,
) -> dict[str, dict]:
    """Return best config per transform (log, sqrt, asinh)."""

    eps = 1e-12
    n_cells, n_genes = obs_int.shape
    rng = np.random.default_rng(random_state)

    if knn_list is None:
        knn_list = [30, 45, 60]  # trimmed list to keep runtime in budget

    # Normalise to target library (total counts)
    X_norm_obs = _scale_to_target(obs_int.astype(np.float64), target=10000.0)
    X_norm_test = _scale_to_target(test_int.astype(np.float64), target=10000.0)

    best_cfg_per_transform: dict[str, dict] = {}
    if n_top_hvg is None:
        n_top_hvg = min(2000, max(500, int(0.05 * n_genes)))

    # HVG mask (same for all transforms – based on raw counts)
    hvg_mask = _select_hvg_scanpy(obs_int, n_top=n_top_hvg)

    # loop over transforms
    for name, tf in (
        ("log", _log_transform),
        ("sqrt", _sqrt_transform),
        ("asinh", _asinh_transform),
    ):
        # transform both train and test
        X_trans_obs = tf(X_norm_obs)
        X_trans_test = tf(X_norm_test)

        X_hvg = X_trans_obs[:, hvg_mask]
        pc_dim = min(n_pca, X_hvg.shape[0] - 1, X_hvg.shape[1])
        Z, _ = _pca_embedding(X_hvg, n_components=pc_dim, random_state=random_state)

        # nearest neighbour structure – reuse for all knn values
        nbrs = NearestNeighbors(
            n_neighbors=max(knn_list) + 1,
            metric="cosine",
            algorithm="brute",
            n_jobs=1,
        )
        nbrs.fit(Z)
        distances_all, indices_all = nbrs.kneighbors(Z, return_distance=True)

        # gene‑wise dropout rates (used later for adaptive weight)
        dropout_rate = (X_trans_obs == 0).mean(axis=0)

        best_loss = np.inf
        best_cfg: dict | None = None

        for knn in knn_list:
            sigma = distances_all[:, knn]  # sigma per cell (distance to knn‑th neighbor)
            M = _build_adjacency(distances_all, indices_all, sigma, knn, eps=eps)

            X_smooth = X_trans_obs.copy()
            for t in range(1, t_max + 1):
                # one diffusion step
                X_smooth = M.dot(X_smooth)

                # adaptive gene‑wise weight (same as original implementation)
                diff = X_smooth - X_trans_obs
                num = np.sum(diff * (X_trans_test - X_trans_obs), axis=0)
                den = np.sum(diff ** 2, axis=0) + eps
                w_gene = np.clip(num / den, 0.0, 1.0)
                w_adj = np.clip(w_gene * dropout_rate, 0.0, 1.0)

                pred_trans = (1.0 - w_adj) * X_trans_obs + w_adj * X_smooth
                pred_counts = np.expm1(np.maximum(pred_trans, 0.0))
                cur_sum = pred_counts.sum(axis=1, keepdims=True)
                scale_back = np.where(
                    cur_sum > 0,
                    libsize_original[:, None] / cur_sum,
                    0.0,
                )
                denoised = pred_counts * scale_back

                mse_val = _mse_log(test_int, denoised)
                pois_val = _poisson_nll(obs_int, test_int, denoised)
                loss = mse_val + pois_val

                if loss < best_loss:
                    best_loss = loss
                    best_cfg = {
                        "knn": knn,
                        "t": t,
                        "w_adj": w_adj,
                        "transform": name,
                        "mse": mse_val,
                        "pois": pois_val,
                        "loss": loss,
                    }

        if best_cfg is None:
            raise RuntimeError(f"No configuration found for transform {name}")

        best_cfg_per_transform[name] = best_cfg

    return best_cfg_per_transform


# ----------------------------------------------------------------------
# NMF model selection
# ----------------------------------------------------------------------
def _select_best_nmf(
    obs_int: np.ndarray,
    test_int: np.ndarray,
    libsize_original: np.ndarray,
    candidates: list[int],
    *,
    random_state: int = 0,
) -> tuple[int | None, np.ndarray | None]:
    best_loss = np.inf
    best_k = None
    best_pred = None

    for k in candidates:
        pred = _nmf_reconstruct(
            obs_int,
            n_components=k,
            libsize_original=libsize_original,
            random_state=random_state,
            max_iter=200,
        )
        mse_val = _mse_log(test_int, pred)
        pois_val = _poisson_nll(obs_int, test_int, pred)
        loss = mse_val + pois_val
        if loss < best_loss:
            best_loss = loss
            best_k = k
            best_pred = pred

    return best_k, best_pred


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    random_state: int = 42,
    split_prob: float = 0.8,
    knn_list: list[int] | None = None,
    t_max: int = 3,
    n_top_hvg: int | None = None,
    n_pca: int = 30,
    nmf_components: list[int] | None = None,
    verbose: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw count matrix X.
    Parameters are intentionally similar to the original baseline,
    but we also explore an additional arcsinh transform for smoothing.
    """

    start_time = time.time()
    X = np.asarray(X, dtype=np.float64)
    n_cells, n_genes = X.shape
    rng = np.random.default_rng(random_state)

    # ---- split into observed / held‑out -------------------------------------------------
    X_int = np.rint(X).astype(np.int64)  # make integer counts
    obs_int = rng.binomial(X_int, split_prob)
    test_int = X_int - obs_int
    libsize_original = X_int.sum(axis=1)

    # ---- hyper‑parameter grids ---------------------------------------------------------
    if knn_list is None:
        knn_list = [30, 45, 60]  # reduced to stay within time budget
    if nmf_components is None:
        nmf_components = [20, 30, 40]  # keep a small candidate set

    # ---- find best diffusion config for each transform ---------------------------------
    best_cfg = _search_smoothing_config(
        obs_int,
        test_int,
        libsize_original,
        random_state=random_state,
        knn_list=knn_list,
        t_max=t_max,
        n_top_hvg=n_top_hvg,
        n_pca=n_pca,
    )

    # ---- apply smoothing to both observed and full data --------------------------------
    smooth_obs = {}
    smooth_full = {}
    for trans_name, cfg in best_cfg.items():
        smooth_obs[trans_name] = _apply_smoothing_counts(
            obs_int,
            libsize_original,
            cfg,
            random_state=random_state,
            n_top_hvg=n_top_hvg,
            n_pca=n_pca,
        )
        smooth_full[trans_name] = _apply_smoothing_counts(
            X_int,
            libsize_original,
            cfg,
            random_state=random_state,
            n_top_hvg=n_top_hvg,
            n_pca=n_pca,
        )

    # ---- gene‑wise combination of log & sqrt (as in original) -------------------------
    log_obs = smooth_obs["log"]
    sqrt_obs = smooth_obs["sqrt"]
    diff = log_obs - sqrt_obs
    eps = 1e-12
    num_g = np.sum(diff * (test_int - sqrt_obs), axis=0)
    den_g = np.sum(diff ** 2, axis=0) + eps
    alpha_g = np.clip(num_g / den_g, 0.0, 1.0)

    smooth_comb_obs = alpha_g * log_obs + (1.0 - alpha_g) * sqrt_obs
    smooth_comb_full = alpha_g * smooth_full["log"] + (1.0 - alpha_g) * smooth_full["sqrt"]

    # ---- asinh smoothing (stand‑alone) -------------------------------------------------
    asinh_obs = smooth_obs["asinh"]
    asinh_full = smooth_full["asinh"]

    # ---- low‑rank reconstructions ------------------------------------------------------
    X_pca_obs = _pca_reconstruct(
        obs_int,
        n_components=n_pca,
        libsize_original=libsize_original,
        random_state=random_state,
    )
    X_pca_full = _pca_reconstruct(
        X_int,
        n_components=n_pca,
        libsize_original=libsize_original,
        random_state=random_state,
    )

    best_k, X_nmf_obs = _select_best_nmf(
        obs_int,
        test_int,
        libsize_original,
        candidates=nmf_components,
        random_state=random_state,
    )
    if best_k is not None:
        X_nmf_full = _nmf_reconstruct(
            X_int,
            n_components=best_k,
            libsize_original=libsize_original,
            random_state=random_state,
            max_iter=200,
        )
    else:
        X_nmf_full = None

    # ---- weight optimisation (grid search with 0.1 step) --------------------------------
    weight_steps = np.arange(0.0, 1.01, 0.1)
    best_loss = np.inf
    best_weights = (0.0, 0.0, 0.0, 0.0)  # (smooth_comb, asinh, nmf, pca)

    have_nmf = X_nmf_obs is not None

    for w_comb in weight_steps:
        for w_asinh in weight_steps:
            if w_comb + w_asinh > 1.0:
                continue
            for w_nmf in weight_steps:
                if not have_nmf and w_nmf > 0.0:
                    continue
                if w_comb + w_asinh + w_nmf > 1.0:
                    continue
                w_pca = 1.0 - (w_comb + w_asinh + w_nmf)

                # linear combination on the observed side (used for validation)
                pred_obs = (
                    w_comb * smooth_comb_obs
                    + w_asinh * asinh_obs
                    + w_nmf * X_nmf_obs
                    + w_pca * X_pca_obs
                )
                mse_val = _mse_log(test_int, pred_obs)
                pois_val = _poisson_nll(obs_int, test_int, pred_obs)
                loss = mse_val + pois_val

                if loss < best_loss:
                    best_loss = loss
                    best_weights = (w_comb, w_asinh, w_nmf, w_pca)

    w_comb_opt, w_asinh_opt, w_nmf_opt, w_pca_opt = best_weights

    # ---- build final denoised matrix ---------------------------------------------------
    Y = w_comb_opt * smooth_comb_full
    Y += w_asinh_opt * asinh_full
    if w_nmf_opt > 0.0 and X_nmf_full is not None:
        Y += w_nmf_opt * X_nmf_full
    Y += w_pca_opt * X_pca_full

    # re‑scale to original library size (safeguard against tiny/zero rows)
    cur_sum = Y.sum(axis=1, keepdims=True)
    scale_back = np.where(
        cur_sum > 0,
        libsize_original[:, None] / cur_sum,
        0.0,
    )
    Y = Y * scale_back

    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.clip(Y, 0.0, None)

    elapsed = time.time() - start_time

    if verbose:
        print(
            f"[magic_denoise] split={split_prob:.2f} "
            f"best_cfg_log=knn{best_cfg['log']['knn']}_t{best_cfg['log']['t']} "
            f"best_cfg_sqrt=knn{best_cfg['sqrt']['knn']}_t{best_cfg['sqrt']['t']} "
            f"best_cfg_asinh=knn{best_cfg['asinh']['knn']}_t{best_cfg['asinh']['t']} "
            f"n_pca={n_pca} n_nmf={best_k} "
            f"w_comb={w_comb_opt:.2f} w_asinh={w_asinh_opt:.2f} "
            f"w_nmf={w_nmf_opt:.2f} w_pca={w_pca_opt:.2f} "
            f"loss={best_loss:.6f} time={elapsed:.1f}s"
        )
    else:
        print(f"[magic_denoise] time={elapsed:.1f}s best_weights={best_weights}")

    return Y
