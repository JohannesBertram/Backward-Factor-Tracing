"""Matrix factorization for the trace: NMF, normalization of factors, rank selection.

Paper: Sec. 2.2 (Factorization and Rank Selection: unit-norm factors, informativity lambda,
ordering by lambda), App. B.3 (Rank Selection: AutoNMF, Eq. 9), App. B.4 (the sqrt(lambda)
scaling of the stored factors) and App. C.6 (Factorization Settings, Table 2).
"""

import numpy as np
from sklearn.decomposition import MiniBatchNMF
from threadpoolctl import threadpool_limits


# ── NMF building blocks ───────────────────────────────────────────────────────


def _safe_init(n_components, n_samples, n_features):
    """Use nndsvda unless it violates n_components <= min(n_samples, n_features).

    Paper: App. C.6 and Table 2 (initialization nndsvda, falling back to random when the requested
    rank exceeds min(S, n_l n_{l-1})).
    """
    if n_components > min(n_samples, n_features):
        return "random"
    return "nndsvda"


def run_nmf_minibatch(
    X,
    n_components,
    random_state=0,
    max_iter=500,
    batch_size=None,
    init=None,
    l1_ratio=0,
    n_jobs=None,
    **kwargs,
):
    """MiniBatchNMF (online MU) in float32.

    Paper: App. C.6, Table 2: scikit-learn MiniBatchNMF, Frobenius loss, online multiplicative
    updates, float32, tolerance 1e-3 and patience 5 (max_no_improvement), l1_ratio 0 (no
    regularization), max_iter 500 (the default of trace), batch size max(64, min(1024, S // 4)).

    Parameters
    ----------
    X          : (n_samples, n_features) non-negative matrix
    batch_size : rows per mini-batch; defaults to max(64, min(1024, n_samples//4)),
                 which keeps ~4 batches per epoch across all typical input sizes.
    l1_ratio   : float in [0, 1] — regularisation mix (0 = L2, 1 = L1).
                 Passed directly to MiniBatchNMF.
    n_jobs     : BLAS thread count (via threadpoolctl); None = OS default.
                 Mini-batches are processed sequentially — n_jobs does NOT
                 parallelise batches; it only widens the BLAS thread pool
                 for matrix multiplications inside each step.
    """
    X32 = X.astype(np.float32, copy=False)
    n_s, n_f = X32.shape
    if batch_size is None:
        batch_size = max(64, min(1024, n_s // 4))
    resolved_init = init if init is not None else _safe_init(n_components, n_s, n_f)
    nmf = MiniBatchNMF(
        n_components=n_components,
        init=resolved_init,
        random_state=random_state,
        max_iter=max_iter,
        batch_size=batch_size,
        l1_ratio=l1_ratio,
        tol=1e-3,
        max_no_improvement=5,
        **kwargs,
    )
    if n_jobs is not None:
        with threadpool_limits(limits=n_jobs):
            W = nmf.fit_transform(X32)
    else:
        W = nmf.fit_transform(X32)
    H = nmf.components_.T
    return W, H, nmf


def normalize_factors(W, H):
    """Rescale W and H to unit column-norm; return absorbed norms as lambdas.

    Paper: Sec. 2.2 (Factorization and Rank Selection): both factors normalized to unit l2 norm,
    lambda_k the product of their original norms (the informativity), J ~ W_stim Lambda H_conn^T.

    Each column of W and H is divided by its L2 norm.  The product of the
    two norms (lambda_k = ||W[:,k]|| * ||H[:,k]||) captures the overall
    importance of component k.

    Returns (W_norm, H_norm, lambdas).
    """
    W, H = W.copy(), H.copy()
    w_norms = np.linalg.norm(W, axis=0)
    active = ~np.isclose(w_norms, 0)
    W[:, active] /= w_norms[active]

    h_norms = np.linalg.norm(H, axis=0)
    active = ~np.isclose(h_norms, 0)
    H[:, active] /= h_norms[active]

    lambdas = w_norms * h_norms
    return W, H, lambdas


def sort_by_lambda(W, H, lambdas):
    """Sort components by descending lambda. Returns (W, H, lambdas, sort_idx).

    Paper: Sec. 2.2: components are ordered by decreasing lambda_k; this order is the factor index
    the branch selection (Sec. 2.3, Alg. 1 line 6) and the node paths use.
    """
    idx = np.argsort(lambdas)[::-1]
    return W[:, idx], H[:, idx], lambdas[idx], idx


def _partial_recon_errors(X, W, H):
    """Relative Frobenius reconstruction error for K=1..kmax using a k_max NMF fit.

    Paper: App. B.3, the reconstruction criterion ||J+ - J+_K||_F / ||J+||_F, computed from the
    single k_max fit truncated to its top K components rather than from a fit at each rank.
    Expanding ||X - sum_{k<K} w_k h_k^T||_F^2 = ||X||^2 - 2 sum_k w_k^T X h_k
    + sum_{j,l<K} (w_j^T w_l)(h_j^T h_l) gives every K from one pass, without forming X_K.

    W : (N, kmax)        — sqrt(lambda)-scaled img_factors, sorted descending
    H : (features, kmax) — sqrt(lambda)-scaled connection_factors, sorted descending
    Returns recon_errors : (kmax,) where recon_errors[k] = ||X - X_{k+1}||_F / ||X||_F
    """
    X_norm_sq = float(np.dot(X.ravel(), X.ravel()))
    if X_norm_sq == 0:
        return np.zeros(W.shape[1])
    kmax = W.shape[1]
    # a[k] = W[:,k]^T @ X @ H[:,k] — cross term for component k
    WtX = W.T @ X  # (kmax, features)
    a = np.einsum("kf,fk->k", WtX, H)  # (kmax,)
    # Gram matrices for ||X_K||^2 = sum_{j,l<K} GW[j,l] * GH[j,l]
    G = (W.T @ W) * (H.T @ H)  # element-wise Gram product, (kmax, kmax)
    recon_errors = np.empty(kmax)
    for k in range(kmax):
        K = k + 1
        err_sq = X_norm_sq - 2.0 * a[:K].sum() + G[:K, :K].sum()
        recon_errors[k] = np.sqrt(max(0.0, err_sq) / X_norm_sq)
    return recon_errors


def _select_k_from_recon(recon_errors, threshold, min_k=1):
    """Smallest K where relative reconstruction error <= threshold.

    Paper: App. B.3, k_recon: the smallest rank whose truncated reconstruction meets eps_r
    (0.4 in the paper), and k_max if the bound is never met.

    recon_errors : (kmax,) array from _partial_recon_errors (index k → rank K=k+1)
    threshold    : maximum acceptable relative Frobenius error (e.g. 0.2 = 20%)
    """
    passing = np.where(recon_errors <= threshold)[0]
    if len(passing) == 0:
        return len(recon_errors)  # even kmax doesn't meet threshold — use all
    return max(min_k, int(passing[0]) + 1)


def _select_k_single(lambdas, min_k=1):
    """K at the first consecutive-ratio drop larger than 1.5x (fraction method).

    Paper: App. B.3, the spectral criterion k_ratio. With 0-based k, lambdas[k] / lambdas[k + 1]
    is the paper's ratio at position j = k + 1, and k_ratio = j - 1 = k, floored at min_k = 1 (a
    gap right after the leading component keeps that component). No ratio >= 1.5: k_max - 1.
    +1e-12 avoids division by zero when a lambda is exactly 0.
    """
    for k in range(len(lambdas) - 1):
        if lambdas[k] / (lambdas[k + 1] + 1e-12) >= 1.5:
            return max(k, min_k)
    return max(len(lambdas) - 1, min_k)


# ── NMF pipeline ──────────────────────────────────────────────────────────────


def full_nmf_pipeline(
    X, n_components, random_state=0, max_iter=500, init=None, l1_ratio=0, **factorizer_kwargs
):
    """Fit MiniBatchNMF (f32), normalise, sort by importance, and rescale by sqrt(lambda).

    Paper: Sec. 2.2 (normalization, lambda, ordering) and App. B.4 (storage): both factors are
    stored rescaled by sqrt(lambda_k), splitting a component's magnitude evenly between its two
    sides so that W H^T reconstructs X directly. Every downstream loading (the stimulus weights of
    Eq. 4, the fingerprint of Eq. 5) is this sqrt(lambda)-scaled loading.

    Returns (img_factors, connection_factors, lambdas).
      img_factors         : (n_samples, n_components)
      connection_factors  : (n_connections, n_components)
      lambdas             : (n_components,) descending
    """
    W, H, _ = run_nmf_minibatch(
        X,
        n_components,
        random_state=random_state,
        max_iter=max_iter,
        init=init,
        l1_ratio=l1_ratio,
        **factorizer_kwargs,
    )
    # Sec. 2.2: unit-norm factors and lambda_k, sorted by decreasing lambda_k
    W, H, lambdas = normalize_factors(W, H)
    W, H, lambdas, _ = sort_by_lambda(W, H, lambdas)
    # App. B.4: store each factor pair scaled by sqrt(lambda_k)
    scale = np.sqrt(lambdas)
    return W * scale, H * scale, lambdas


# ── Factorization registry ────────────────────────────────────────────────────


def _nmf_factorize(X, n_components, **params):
    """Default NMF factorization — wraps full_nmf_pipeline."""
    return full_nmf_pipeline(X, n_components, **params)


_FACTORIZATIONS: dict = {"nmf": _nmf_factorize}


def _resolve_factorization(factorization):
    if callable(factorization):
        return factorization
    if factorization in _FACTORIZATIONS:
        return _FACTORIZATIONS[factorization]
    raise ValueError(
        f"Unknown factorization {factorization!r}. "
        f"Available built-ins: {list(_FACTORIZATIONS)}. Or pass a callable."
    )


def _auto_k_factorize(X, factorize_fn, k_max, recon_threshold, shape=None, **params):
    """Fit at k_max then prune to the smallest effective rank.

    Paper: App. B.3 (Rank Selection: AutoNMF), Eq. 9; Alg. 1, line 3. One fit at k_max (floored
    at 2), then K* = min(max(k_ratio, k_recon), k_max), floored at 1, and the top K* components
    kept. The fallback k_max = min(min(shape) - 1, 20) when k_max is None is not in the paper,
    which sets k_max per layer (Table 1).

    Applies the same lambda-drop + reconstruction-error heuristic used by
    auto_nmf_pipeline, but accepts any factorize_fn with the standard interface.
    shape : shape of the matrix the default k_max is derived from; None = X.shape.
            The reduced-arbor path passes the shape of the matrix it fits (its kept
            columns, at most the joint arbor's column count).
    The rank never exceeds min(X.shape): the floor of 2 applies only when X has at
    least two rows and columns.
    """
    if k_max is None:
        k_max = min(min(X.shape if shape is None else shape) - 1, 20)
    # App. B.3: k_max floored at 2 (and capped at the matrix size); a single fit at k_max
    k_max = min(max(int(k_max), 2), min(X.shape))
    img_f, con_f, lams = factorize_fn(X, k_max, **params)
    # eps_r = 0.4 unless given (App. B.3, App. C.6)
    rt = recon_threshold if recon_threshold is not None else 0.4
    recon_errs = _partial_recon_errors(X, img_f, con_f)
    # App. B.3: spectral criterion k_ratio and reconstruction criterion k_recon
    k_frac = _select_k_single(lams, min_k=1)
    k_recon = _select_k_from_recon(recon_errs, rt, min_k=1)
    # Eq. 9: K* = min(max(k_ratio, k_recon), k_max), floored at 1
    k_star = max(1, min(max(k_frac, k_recon), len(lams)))
    return img_f[:, :k_star], con_f[:, :k_star], lams[:k_star], k_star


def _run_factorization(joint, factorize_fn, k_fixed, k_max, recon_threshold, shape=None, **params):
    """Run factorization at fixed or auto rank. Returns (W, H, lambdas).

    Paper: AutoNMF (App. B.3) unless k_fixed is set; the paper's trees use AutoNMF (the fixed-rank
    refits of the stability and rank checks, App. C.7, call the NMF directly).

    shape : shape used to clamp k_fixed and derive the default k_max; None = joint.shape.
    """
    shape = joint.shape if shape is None else shape
    if k_fixed is not None:
        k = max(1, min(int(k_fixed), min(shape) - 1))
        return factorize_fn(joint, k, **params)
    W, H, lams, _ = _auto_k_factorize(
        joint, factorize_fn, k_max, recon_threshold, shape=shape, **params
    )
    return W, H, lams
