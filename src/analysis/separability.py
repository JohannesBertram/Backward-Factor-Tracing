"""Fingerprint vs. activation separability, as a library.

Paper: App. C.7 (Validation Suite, "Separability" and "Weight-term control"), App. B.8
("Class-relevant structure", "Weight-term control"), App. D; Fig. 6d, Fig. 6e, Fig. 11.

Answers: is the BFT factor fingerprint a more class-separable stimulus code than
the network's own activations, and *where in the tree* does that separability live?
It runs as the separability stage of every experiment.

Key entry points
----------------
    metrics(X, y)                 -> {'sil', 'knn', 'dim'}   cosine silhouette + 3-fold kNN
    activation_reps(layer_inputs) -> {'penult', 'full'}      the two activation baselines
    fingerprint_slices(tree, ...) -> {name: (N,d) array}     whole tree + upper/lower slices
    paired_matched(A, B, y)       -> dim-matched (PCA & GRP) comparison of two codes
    evaluate(tree, y, layer_inputs) -> full per-tree result dict

All silhouettes are cosine silhouettes on L2-normalized rows; matching reduces the
*larger* code to the smaller's width by PCA and by Gaussian random projection, so a
win cannot be a dimensionality artifact.

The callers pass the top-2 tree (core.tree.truncate_tree(tree, depth=2)), so the 'full'
fingerprint slice here is the fingerprint of Sec. 2.4, Eq. 5.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

from ..core.arbors import activation_matrix


# ── metrics ───────────────────────────────────────────────────────────────────


def knn_cv(X, y, kmax=5, cv_max=3):
    """3-fold CV kNN accuracy, robust to small / non-contiguous classes.

    Paper: App. C.7 ("Separability"): 3-fold cross-validated k-NN accuracy, k <= 5, reduced
    when a class is small (k = min(5, smallest class size)). Not in the paper: the number of
    folds is also reduced below 3 when the smallest class has fewer than 3 members.
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    mn = int(counts.min())
    if len(classes) < 2 or mn < 2:
        return float("nan")
    cv = int(min(cv_max, mn))
    k = int(max(1, min(kmax, mn)))
    return float(cross_val_score(KNeighborsClassifier(k), X, y, cv=cv).mean())


def metrics(X, y):
    """Cosine silhouette + kNN accuracy of code X under labels y.

    Paper: App. C.7 ("Separability"): each code is l2-normalized per stimulus, then the
    cosine silhouette and the 3-fold k-NN accuracy are computed. Not in the paper: the
    silhouette is skipped (NaN) with fewer than 12 rows or a single class.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.shape[1] == 0:
        return {"sil": float("nan"), "knn": float("nan"), "dim": 0}
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or len(y) < 12:
        return {"sil": float("nan"), "knn": knn_cv(Xn, y), "dim": int(X.shape[1])}
    return {
        "sil": float(silhouette_score(Xn, y, metric="cosine")),
        "knn": knn_cv(Xn, y),
        "dim": int(X.shape[1]),
    }


# ── representations ───────────────────────────────────────────────────────────


def pool_activations(a):
    """One layer's input as a (N, features) activation baseline.

    Paper: App. C.7 ("Separability"): convolutional maps average-pooled over space, attention
    inputs (N, T, d) averaged over tokens.
    """
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 4:
        return a.mean((2, 3))
    if a.ndim == 3:
        return a.mean(1)
    return a.reshape(len(a), -1)


def activation_reps(layer_inputs, root=None):
    """Activation baselines: penultimate (root-layer input), last-two-layer and
    full concatenations, and — when the traced root node is passed and is
    fc/attn — the root layer's own output pre-activation ('out', e.g. the
    logits), the same-layer control for an output-only fingerprint.

    Paper: App. C.7 ("Separability"), App. D, Fig. 6d. 'penult' is the penultimate-activation
    baseline; 'full' is the full-concatenation baseline, the inputs of every traced layer
    (layer_inputs, including the network input for the first layer), pooled by
    pool_activations. 'last2' is not reported in the paper; 'out' is the logits, which
    App. C.8 reports for completeness only (computed here without the layer bias).
    """
    layers = [pool_activations(li) for li in layer_inputs]
    reps = {
        "penult": layers[-1],
        "last2": np.concatenate(layers[-2:], axis=1) if len(layers) > 1 else layers[-1],
        "full": np.concatenate(layers, axis=1),
    }
    if root is not None and getattr(root, "layer_type", None) in ("fc", "attn"):
        from ..core.arbors import activation_matrix

        a_in = activation_matrix(root, layer_inputs[-1])
        reps["out"] = a_in @ np.asarray(root.weight).T
    return reps


def _slice_predicates(L_out):
    """Named subsets of tree nodes by (layer index, path).

    'top2' (the output layer and the one below it) is the fingerprint slice of Sec. 2.4,
    Eq. 5; on a top-2 tree it equals 'full'. The other slices are exploratory and not
    reported in the paper.
    """
    half = L_out // 2
    return {
        "full": lambda li, p: True,
        "output_only": lambda li, p: li == L_out,
        "top2": lambda li, p: li >= L_out - 1,
        "top_half": lambda li, p: li >= L_out - half,
        "no_output": lambda li, p: li != L_out,
        "bottom_half": lambda li, p: li <= half,
        "input_only": lambda li, p: li == 0,
        "spine": lambda li, p: all(int(x) == 0 for x in p),
    }


def _fp_by_predicate(tree, indices, keep):
    """Eq. 5 (Sec. 2.4) restricted to the nodes that keep selects: concatenated W_stim, BFS."""
    from ..types import BFTResult

    root = tree.root if isinstance(tree, BFTResult) else tree
    parts, queue = [], [root]
    while queue:
        nd = queue.pop(0)
        if keep(int(nd.layer_idx), tuple(nd.path)):
            parts.append(np.asarray(nd.img_factors)[indices, :])
        queue.extend(nd.children)
    return np.concatenate(parts, axis=1) if parts else np.zeros((len(indices), 0))


def fingerprint_slices(tree, n_rows, with_per_layer=True):
    """{slice_name: (n_rows, d)} — whole tree, upper/lower slices, and per-layer.

    Paper: Sec. 2.4, Eq. 5 for the slice of the tree it is given ('full').
    """
    from ..types import BFTResult

    root = tree.root if isinstance(tree, BFTResult) else tree
    L_out = max(int(nd.layer_idx) for nd in _iter_nodes(root))
    idx = np.arange(n_rows)
    out = {
        name: _fp_by_predicate(tree, idx, pred) for name, pred in _slice_predicates(L_out).items()
    }
    if with_per_layer:
        for li in range(L_out + 1):
            out[f"L{li}"] = _fp_by_predicate(
                tree, idx, (lambda l_: lambda layer, p: layer == l_)(li)
            )
    return {k: v for k, v in out.items() if v.shape[1] > 0}


def _iter_nodes(root):
    queue = [root]
    while queue:
        nd = queue.pop(0)
        yield nd
        queue.extend(nd.children)


# ── dim-matched comparison ────────────────────────────────────────────────────


def _match(X, d, how, seed=0):
    """Reduce code X to d dimensions by PCA or Gaussian random projection.

    Paper: App. C.7 ("Separability"), Fig. 6d: the PCA-matched and random-projection-matched
    baselines. A code already at most d wide is returned unchanged.
    """
    X = np.asarray(X, dtype=np.float32)
    d = int(min(d, X.shape[1], max(1, X.shape[0] - 1)))
    if d >= X.shape[1]:
        return X
    if how == "pca":
        return PCA(n_components=d, random_state=0).fit_transform(X)
    return GaussianRandomProjection(n_components=d, random_state=seed).fit_transform(X)


def paired_matched(A, B, y, grp_seed=0):
    """A vs B at native + PCA-matched + GRP-matched to min(dim). A=fingerprint, B=activation.

    Paper: App. C.7 ("Separability"): native, PCA-matched and random-projection-matched.
    """
    dm = int(min(A.shape[1], B.shape[1]))
    out = {"match_dim": dm, "A_native": metrics(A, y), "B_native": metrics(B, y)}
    for how in ("pca", "grp"):
        out[f"A_{how}"] = metrics(_match(A, dm, how, grp_seed), y)
        out[f"B_{how}"] = metrics(_match(B, dm, how, grp_seed), y)
    return out


# ── top-level ─────────────────────────────────────────────────────────────────


def evaluate(tree, y, layer_inputs, grp_seed=0):
    """Native sep of every activation baseline + fingerprint slice, plus the paired
    dim-matched fingerprint-vs-activation comparisons.

    Paper: App. C.7 ("Separability"), App. D. The separability stage of the pipeline calls it
    on the top-2 tree; the numbers of Fig. 6d come from analysis.validation instead.
    """
    y = np.asarray(y).astype(int)
    n_rows = tree.root.img_factors.shape[0]
    acts = activation_reps(layer_inputs, root=tree.root)
    slices = fingerprint_slices(tree, n_rows)

    native = {}
    for name, X in {
        **{f"act_{k}": v for k, v in acts.items()},
        **{f"fp_{k}": v for k, v in slices.items()},
    }.items():
        native[name] = metrics(X, y)

    pairs = {}
    for aname, A in acts.items():
        pairs[f"fp_full__vs__act_{aname}"] = paired_matched(slices["full"], A, y, grp_seed)
    for sname in ("output_only", "top2", "top_half", "spine", "bottom_half"):
        if sname in slices:
            pairs[f"fp_{sname}__vs__act_penult"] = paired_matched(
                slices[sname], acts["penult"], y, grp_seed
            )
    # depth-matched and same-layer controls for the publication (top-2) fingerprint
    if "top2" in slices:
        pairs["fp_top2__vs__act_last2"] = paired_matched(slices["top2"], acts["last2"], y, grp_seed)
        if "out" in acts:
            pairs["fp_top2__vs__act_out"] = paired_matched(slices["top2"], acts["out"], y, grp_seed)
    if "output_only" in slices and "out" in acts:
        pairs["fp_output_only__vs__act_out"] = paired_matched(
            slices["output_only"], acts["out"], y, grp_seed
        )

    return {
        "n_rows": int(n_rows),
        "fp_full_dim": int(slices["full"].shape[1]),
        "penult_dim": int(acts["penult"].shape[1]),
        "full_dim": int(acts["full"].shape[1]),
        "native": native,
        "paired": pairs,
    }


def weight_term_control(tree, y, layer_inputs, pool_method="avg"):
    """Weight-term control: NMF on the arbor vs on activations alone, matched
    node for node — same rank, same stimulus weighting, same rows; only the
    weight term differs.

    Paper: App. C.7 ("Weight-term control"), App. B.8, App. D, Fig. 6e; the Wilcoxon test
    over the five models is in App. C.8.

    For every node of the tree, an NMF at that node's selected rank is fitted on
    the node's stimulus-weighted activation-only matrix, and the concatenated
    activation-only loadings are compared to the concatenated arbor loadings
    (the fingerprint the tree already carries). Neither side gets extra columns.

    What differs besides the weight term (App. C.7): the activation side is phi(a)
    (core.arbors.activation_matrix) times pi, clipped at 0 rather than split by sign, without
    the l2 normalization of Eq. 6 and without the tau gate of App. B.1; it is fitted from
    random init with max_iter=300, and its loadings are scikit-learn's W, not
    sqrt(lambda)-scaled. The arbor side is the trace's own fit (Table 2: nndsvda init with
    random fallback, max_iter 500; loadings sqrt(lambda)-scaled, App. B.4).
    """
    from ..types import BFTResult
    from ..core.factorize import run_nmf_minibatch

    y = np.asarray(y).astype(int)
    root = tree.root if isinstance(tree, BFTResult) else tree
    arbor_parts, act_parts, queue = [], [], [root]
    while queue:
        nd = queue.pop(0)
        queue.extend(nd.children)
        # App. C.7: same rank K_i as the node, same stimulus weighting pi on the activation side
        k = int(nd.img_factors.shape[1])
        A = activation_matrix(nd, layer_inputs[nd.layer_idx])
        sw = getattr(nd, "stimulus_weights", None)
        if sw is not None and len(np.asarray(sw)) == len(A):
            A = A * np.asarray(sw)[:, None]
        # App. C.7: NMF from random initialization on the clipped activation-only matrix
        Aclip = np.clip(A, 0, None).astype(np.float32)
        Wa, _, _ = run_nmf_minibatch(Aclip, k, init="random", max_iter=300)
        act_parts.append(Wa)
        arbor_parts.append(np.asarray(nd.img_factors))  # arbor loadings, already fit
    # Eq. 5 for both: concatenated loadings in BFS order, scored with metrics (Fig. 6e)
    fp_arbor = np.concatenate(arbor_parts, axis=1)
    fp_act = np.concatenate(act_parts, axis=1)
    return {"arbor_nmf": metrics(fp_arbor, y), "activation_nmf": metrics(fp_act, y)}
