"""Causal pruning of a class circuit: BFT importance ranking, weight zeroing, per-class accuracy.

Paper: App. C.7 (Validation Suite, "Causal pruning"); results in Fig. 2e (even/odd MLP),
Fig. 4f (CIFAR-10 CNN), Fig. 5c and Fig. 16d (ImageNet spine), Fig. 13d (digit MLP); tests
in App. C.8 (computed in src.export.bundles.pruning_bundle). The per-connection score sums
the excitatory and inhibitory connection factors (App. B.1, last sentence).

Protocol, as implemented here:
  1. select_class_circuit: the class selectivity of every root (output-layer) factor, and the
     chain of nodes below the most selective one (path_from_child).
  2. extract_importance_scores: per-connection score from the connection factors H_conn (+ H-_conn):
     at the root their selectivity-weighted sum, below it the dominant factor of each chain node.
  3. normalize_scores_per_layer: min-max within each layer (App. C.7).
  4. run_ablation_sweep: zero the top (bft_top), bottom (bft_bottom) or a random (random) fraction
     rho of the pooled connections and score the pruned network per class on held-out data.
"""

import copy

import numpy as np
import torch


def path_from_child(root_node, child_node):
    """
    Build a node list [root_node, child_node, child_node's child, ...] down to L1.

    Below child_node the list always follows children[0], i.e. the branch of each node's
    dominant factor 0 (components are sorted by decreasing lambda, Sec. 2.2). With the paper's
    branch vectors (Table 1; App. C.5: B_{L-1} >= 2, 3 on CIFAR-10) the node at layer L-1 has
    several children; only the first is on the returned path: the class score of App. C.7
    follows one chain, through each node's dominant factor.

    Returns
    -------
    nodes : list[BFTNode] ordered output-layer first
    """
    nodes = [root_node, child_node]
    cur = child_node
    while cur.children:
        cur = cur.children[0]
        nodes.append(cur)
    return nodes


def extract_importance_scores(path_nodes, selectivity_weights=None, neg_selectivity_weights=None):
    """
    Extract per-weight importance from neural_factors along a traced path.

    Paper: App. C.7 (Validation Suite, "Causal pruning"): per-connection score; App. B.1 (last
    sentence): the pruning scores sum the excitatory and inhibitory connection factors.

    The score of connection (i, j) at a node is read from the connection factors H_conn[(i, j), :]
    (Sec. 2.2), which are stored scaled by sqrt(lambda_k) (App. B.4). No stimulus loadings enter:
    the score is the connection factor itself (App. C.7). select_class_circuit passes selectivity
    weights, so the root uses the selectivity-weighted sum below (App. C.7).

    Parameters
    ----------
    path_nodes : list[dict] — ordered output-layer first (from path_from_child)
    selectivity_weights : array of shape (K,) or None
        When provided, the root node's importance is computed as a weighted sum
        across all K factors (weights clipped to ≥0 and normalised to sum=1).
        Inner nodes always use fi=0 regardless of this parameter.
        If None, falls back to the single-factor (k_star) behaviour.

    Returns
    -------
    scores : dict {(layer_idx, i, j): float}

    Notes
    -----
    factor_idx on a node records which column of the *parent's* NMF spawned this
    branch, not which column to use from this node's own neural_factors.

    For path_nodes[0] (the root / output-side node), the relevant column is
    path_nodes[1]['factor_idx'] — i.e. which root factor this path follows.
    For all deeper nodes, inner BFT always branches on factor 0, so column 0 is used.
    A safety clamp handles any edge case where fi >= node's actual k.

    Inhibitory factors (neg_neural_factors) are added to the excitatory score so
    that weights acting through the inhibitory pathway are not systematically
    under-ranked.
    """
    scores = {}
    for idx, node in enumerate(path_nodes):
        l_idx = node.layer_idx
        ltype = node.layer_type
        W = node.weight
        nf = node.connection_factors  # (n_out*n_in_flat, K_pos)
        K = nf.shape[1]

        # --- excitatory importance -------------------------------------------
        if idx == 0 and selectivity_weights is not None:
            # Weighted sum across all K root factors: score = H_conn @ (s / sum s), s_k the class
            # selectivity of root factor k (select_class_circuit). App. C.7: every root factor
            # with s_k > 0 contributes in proportion to its selectivity.
            w = np.clip(np.asarray(selectivity_weights, dtype=float)[:K], 0, None)
            w = w / (w.sum() + 1e-8)
            flat = nf @ w  # (n_out*n_in_flat,)
        else:
            # one factor per node: at the root the factor the path follows (k*), below it the
            # dominant factor 0, whose branch path_from_child follows
            if idx == 0 and len(path_nodes) > 1:
                fi = path_nodes[1].factor_idx
            else:
                fi = 0
            fi = min(fi, K - 1)
            flat = nf[:, fi]  # (n_out*n_in_flat,)

        # --- inhibitory importance (add, not replace) ------------------------
        # App. B.1: score = H_conn[:, k] + H-_conn[:, k'] (J- is fitted at every node but not
        # traced). At the root, H-_conn is weighted by the inhibitory factors' own class
        # selectivities (uniform when none are given). Otherwise k' is the inhibitory factor
        # with the same index as the excitatory one (clamped), i.e. the dominant inhibitory
        # factor 0 below the root. The two factorizations are independent (Sec. 2.2), so
        # inhibitory factor k' is not matched to excitatory factor k beyond its index.
        neg_nf = node.neg_connection_factors
        if neg_nf is not None and neg_nf.shape[0] == flat.shape[0]:
            if idx == 0 and selectivity_weights is not None:
                K_neg = neg_nf.shape[1]
                if neg_selectivity_weights is not None:
                    w_neg = np.clip(
                        np.asarray(neg_selectivity_weights, dtype=float)[:K_neg], 0, None
                    )
                else:
                    w_neg = np.ones(K_neg, dtype=float)
                w_neg = w_neg / (w_neg.sum() + 1e-8)
                flat = flat + neg_nf @ w_neg
            else:
                fi_neg = min(fi, neg_nf.shape[1] - 1)
                flat = flat + neg_nf[:, fi_neg]

        # App. C.7: conv layers are ranked per weight, the kernel flattened to
        # (C_out, C_in kH kW); the joint-arbor column (i, j) is i * n_in + j (App. B.1, Eq. 8)
        if ltype == "conv":
            C_out, C_in, kH, kW = W.shape
            imp = flat.reshape(C_out, C_in * kH * kW)
            n_out, n_in = C_out, C_in * kH * kW
        else:
            n_out, n_in = W.shape
            imp = flat.reshape(n_out, n_in)
        for i in range(n_out):
            for j in range(n_in):
                scores[(l_idx, i, j)] = float(imp[i, j])
    return scores


def default_prunable_names(model, layer_filter=None):
    """Names of all Conv2d/Linear modules in named_modules() order.

    This is the order collect() captures layers in, so the returned
    list aligns index-for-index with BFT layer_idx when the trace used no
    layer_filter (pass the same layer_filter here otherwise).
    """
    import torch.nn as nn

    return [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Conv2d, nn.Linear))
        and (layer_filter is None or layer_filter(name, mod))
    ]


def _prunable_modules(model, layer_names=None):
    """Resolve (layer_names, modules); defaults to all Conv2d/Linear modules."""
    if layer_names is None:
        layer_names = default_prunable_names(model)
    return layer_names, [model.get_submodule(n) for n in layer_names]


def _flat_weight(mod):
    """Module weight as a 2-D (n_out, n_in_flat) numpy array (conv kernels flattened)."""
    W = mod.weight.detach().cpu().numpy()
    return W.reshape(W.shape[0], -1)


def all_weight_keys(model, layer_names=None):
    """Return a list of all (layer_idx, i, j) weight keys in model order.

    j indexes the flattened non-output weight dims (conv: C_in*kH*kW), matching
    extract_importance_scores.
    """
    _, mods = _prunable_modules(model, layer_names)
    keys = []
    for l_idx, mod in enumerate(mods):
        n_out, n_in = _flat_weight(mod).shape
        for i in range(n_out):
            for j in range(n_in):
                keys.append((l_idx, i, j))
    return keys


def ablate_model(model_orig, weight_keys_to_zero, layer_names=None):
    """
    Return a deep copy of model_orig with the specified weights set to 0.

    Paper: App. C.7 ("Causal pruning": zero the selected connections). Only weights are
    zeroed; biases stay (the paper does not state this).

    Parameters
    ----------
    weight_keys_to_zero : iterable of (layer_idx, i, j) — j indexes the
        flattened non-output weight dims (conv: C_in*kH*kW)
    layer_names : list[str] or None — module names aligned with layer_idx;
        None resolves to all Conv2d/Linear modules in named_modules() order

    Returns
    -------
    model_copy : nn.Module (eval mode)
    """
    model = copy.deepcopy(model_orig)
    _, mods = _prunable_modules(model, layer_names)
    by_layer = {}
    for l_idx, i, j in weight_keys_to_zero:
        ii, jj = by_layer.setdefault(l_idx, ([], []))
        ii.append(i)
        jj.append(j)
    with torch.no_grad():
        for l_idx, (ii, jj) in by_layer.items():
            W = mods[l_idx].weight
            W.view(W.shape[0], -1)[torch.as_tensor(ii), torch.as_tensor(jj)] = 0.0
    model.eval()
    return model


def per_class_accuracy(model, loader, label_transform, device, pred_transform=None):
    """
    Evaluate per-class accuracy on the test set.

    Paper: App. C.7 ("Causal pruning": the pruned network is scored per class on the held-out
    set; on ImageNet the argmax over all 1000 logits is mapped to the category, and a prediction
    outside the eight categories counts as wrong, which pred_transform implements by returning -1).

    Parameters
    ----------
    model            : nn.Module
    loader           : DataLoader
    label_transform  : callable or None — maps raw labels to task classes
    device           : torch device
    pred_transform   : callable or None — maps argmax predictions to task
                       classes (e.g. ImageNet index -> super-category; return
                       -1 for out-of-task predictions so they count as wrong)

    Returns
    -------
    acc : dict {class_d: float} — accuracy in [0, 1]
    """
    correct_counts = {}
    total_counts = {}
    model.eval()
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            target = target.to(device)
            if label_transform is not None:
                target = label_transform(target)
            result = model(data)
            output = result[0] if isinstance(result, (tuple, list)) else result
            preds = output.argmax(1)
            if pred_transform is not None:
                preds = pred_transform(preds.cpu())
            for t, p in zip(target.cpu().numpy(), preds.cpu().numpy()):
                t = int(t)
                total_counts[t] = total_counts.get(t, 0) + 1
                correct_counts[t] = correct_counts.get(t, 0) + int(t == p)
    return {d: correct_counts.get(d, 0) / total_counts[d] for d in sorted(total_counts)}


def normalize_scores_per_layer(scores):
    """
    Min-max normalise importance scores within each layer to [0, 1].

    Paper: App. C.7 ("Causal pruning": per-connection score min-max normalized within each
    layer). A constant layer maps to 0 (numerical guard, not in the paper).

    ablation_sweep applies it to both bft_top and bft_bottom by default (normalize_bft=True).
    Use this before `run_ablation_sweep` with method='algo_bottom' to prevent
    wide early layers (with many near-zero NMF values) from dominating the
    low-importance pool at the expense of narrower output layers.

    Parameters
    ----------
    scores : dict {(layer_idx, i, j): float}

    Returns
    -------
    normalised : dict {(layer_idx, i, j): float}
    """
    by_layer = {}
    for key in scores:
        by_layer.setdefault(key[0], []).append(key)
    result = {}
    for l_idx, keys in by_layer.items():
        vals = np.array([scores[k] for k in keys])
        lo, hi = float(vals.min()), float(vals.max())
        rng = hi - lo
        for k in keys:
            result[k] = float((scores[k] - lo) / rng) if rng > 0 else 0.0
    return result


def select_class_circuit(root_node, targets, class_d):
    """
    Return importance scores for the output factor most selective for class d.

    Paper: App. C.7 ("Causal pruning": the selectivity of each output factor, the
    selectivity-weighted score of the output layer, and the chain below the most selective
    factor).

    Selectivity of factor k for class d is defined as (App. C.7):
        selectivity_k = mean(img_factors[targets==d, k])
                      / (mean(img_factors[targets!=d, k]) + 1e-6)
    i.e. the mean root loading W_stim[s, k] over the traced stimuli of class d divided by that
    over the other traced stimuli.

    The factor k* with the highest selectivity is chosen and its child's path is
    followed toward the input. When that selectivity is not above 1 (no factor
    prefers class d), k* is still the argmax and ``info['is_selective']`` is False
    (the warning text calls k* the factor of "highest raw mean activation"; it is the
    argmax of the selectivity ratio above).
    At the root every factor contributes to the scores, weighted by its selectivity
    (extract_importance_scores); below the root the path nodes' factors do (App. C.7). A factor
    with selectivity 0.3 still gets weight 0.3 / sum(selectivities) at the root.

    Parameters
    ----------
    root_node : BFT root node dict (has img_factors, children)
    targets   : (N,) int array of task-class labels
    class_d   : int — which class to select a circuit for

    Returns
    -------
    importance_scores : dict {(layer_idx, i, j): float}
    info : dict with keys 'k_star', 'selectivity', 'all_selectivities',
           'is_selective', 'warning' (str or None)
    """
    from ..types import BFTResult

    if isinstance(root_node, BFTResult):
        root_node = root_node.root
    img_factors = root_node.img_factors  # (N, K)
    K = img_factors.shape[1]
    tgt = np.asarray(targets)
    mask_d = tgt == class_d
    mask_o = ~mask_d

    # 1. class selectivity of every root factor (definition in the docstring)
    selectivities = []
    for k in range(K):
        mean_d = float(img_factors[mask_d, k].mean()) if mask_d.any() else 0.0
        mean_o = float(img_factors[mask_o, k].mean()) if mask_o.any() else 0.0
        selectivities.append(mean_d / (mean_o + 1e-6))

    k_star = int(np.argmax(selectivities))
    is_selective = selectivities[k_star] > 1.0
    warning = (
        None
        if is_selective
        else (
            f"No factor with selectivity > 1.0 for class {class_d}; "
            f"using factor {k_star} (highest raw mean activation for this class)."
        )
    )

    # 2. the path below k*: the root child spawned by k* (Alg. 1, line 8), then children[0]
    # Find the child of root that followed factor k_star
    children = root_node.children
    child = None
    for c in children:
        if c.factor_idx == k_star:
            child = c
            break
    if child is None and children:
        child = children[0]  # fallback: first child

    if child is not None:
        path_nodes = path_from_child(root_node, child)
    else:
        path_nodes = [root_node]

    # 3. the same selectivity for the root's inhibitory factors (W-_stim), weighting H-_conn
    neg_selectivities = None
    neg_img_f = root_node.neg_img_factors
    if neg_img_f is not None:
        neg_selectivities = [
            (float(neg_img_f[mask_d, k].mean()) if mask_d.any() else 0.0)
            / ((float(neg_img_f[mask_o, k].mean()) if mask_o.any() else 0.0) + 1e-6)
            for k in range(neg_img_f.shape[1])
        ]

    # 4. per-connection scores along the path (App. C.7; App. B.1, last sentence)
    importance_scores = extract_importance_scores(
        path_nodes,
        selectivity_weights=np.array(selectivities),
        neg_selectivity_weights=np.array(neg_selectivities)
        if neg_selectivities is not None
        else None,
    )

    info = {
        "k_star": k_star,
        "selectivity": selectivities[k_star],
        "all_selectivities": selectivities,
        "is_selective": is_selective,
        "warning": warning,
    }
    return importance_scores, info


def filter_scores_by_layer(scores, layer_indices):
    """Return a new scores dict restricted to the given layer indices.

    Parameters
    ----------
    scores        : dict {(layer_idx, i, j): float}
    layer_indices : iterable of int

    Returns
    -------
    filtered : dict {(layer_idx, i, j): float}
    """
    s = set(layer_indices)
    return {k: v for k, v in scores.items() if k[0] in s}


def run_ablation_sweep(
    model_orig,
    importance_scores,
    ablation_fractions,
    test_loader,
    label_transform,
    device,
    method="algo_top",
    n_random_repeats=10,
    layer_indices=None,
    layer_names=None,
    pred_transform=None,
):
    """
    For each fraction f in ablation_fractions, zero the top f fraction of
    weights ranked by `importance_scores` (or randomly), then evaluate per-class
    accuracy.

    Paper: App. C.7 ("Causal pruning": zero the top fraction rho of connections; matched
    controls zero the bottom of the same ranking, or a uniformly random draw of the same number
    of connections averaged over draws). The ranking is global over all layers in the pool.
    The default n_random_repeats=10 is not what the paper ran: the pipeline passes n_random
    from the setup configs (5 on the MLPs and the CIFAR-10 CNN, 3 on ImageNet).

    Parameters
    ----------
    model_orig         : original (unablated) model
    importance_scores  : dict {(l_idx, i, j): float} — higher = more important
    ablation_fractions : list of floats in (0, 1)
    test_loader        : DataLoader
    label_transform    : callable or None
    device             : torch device
    method             : 'algo_top' | 'algo_bottom' | 'random'
    n_random_repeats   : number of random draws to average when method='random'
    layer_indices      : list[int] or None — if set, only weights in these layers
                         are candidates for ablation
    layer_names        : list[str] or None — module names aligned with layer_idx
                         (see ablate_model)
    pred_transform     : callable or None — see per_class_accuracy

    Returns
    -------
    results : dict {fraction: {class_d: accuracy}}
    """
    if layer_indices is not None:
        importance_scores = filter_scores_by_layer(importance_scores, layer_indices)

    keys = list(importance_scores.keys())
    vals = np.array([importance_scores[k] for k in keys])

    # rank every connection of the pool once: descending (bft_top) or ascending (bft_bottom)
    if method == "algo_top":
        ranked = [keys[i] for i in np.argsort(vals)[::-1]]
    elif method == "algo_bottom":
        ranked = [keys[i] for i in np.argsort(vals)]
    elif method == "random":
        ranked = None  # handled below
    else:
        raise ValueError(f"unknown method {method!r}")

    n_total = len(keys)
    results = {}
    for f in ablation_fractions:
        # rho * (pool size) connections are zeroed; the count matches across methods when the
        # BFT and random pools coincide (the trace's path covers every module in layer_names)
        n_ablate = max(1, int(round(f * n_total)))
        if method == "random":
            # random control: per-class accuracy averaged over n_random_repeats draws (global
            # numpy RNG, not seeded here)
            accs_list = []
            for _ in range(n_random_repeats):
                chosen = list(np.random.choice(n_total, n_ablate, replace=False))
                ablated = ablate_model(model_orig, [keys[c] for c in chosen], layer_names)
                accs_list.append(
                    per_class_accuracy(
                        ablated, test_loader, label_transform, device, pred_transform
                    )
                )
            classes = sorted(accs_list[0].keys())
            results[f] = {d: float(np.mean([a[d] for a in accs_list])) for d in classes}
        else:
            ablated = ablate_model(model_orig, ranked[:n_ablate], layer_names)
            results[f] = per_class_accuracy(
                ablated, test_loader, label_transform, device, pred_transform
            )
    return results


def ablation_sweep(
    model,
    bft_result,
    test_loader,
    *,
    target_class,
    fractions=(0.05, 0.10, 0.20, 0.30, 0.50),
    layer_indices=None,
    methods=("bft_top", "bft_bottom", "random"),
    label_transform=None,
    device=None,
    n_random_repeats=10,
    normalize_bft=True,
    layer_names=None,
    targets=None,
    pred_transform=None,
    verbose=0,
):
    """Single entrypoint for a pruning experiment on one target class.

    Paper: App. C.7 (Validation Suite, "Causal pruning"); results in Sec. 3.1-3.3 and App. E:
    Fig. 2e (even/odd MLP), Fig. 13d (digit MLP), Fig. 4f (CIFAR-10 CNN), Fig. 5c / Fig. 16d
    (ImageNet spine). The defaults below are not the paper's sweep: the pipeline passes
    fractions rho in {0.02, 0.05, 0.1, 0.2} (even/odd: 0.02-0.5) and n_random_repeats from
    src/pipeline/setups/*.py (App. C.7).

    Computes the BFT circuit importance scores, then runs run_ablation_sweep for
    each ranking and returns an AblationResult.

    Parameters
    ----------
    model         : nn.Module — any model whose BFT layer_idx maps onto
                    Conv2d/Linear modules (see layer_names)
    bft_result    : BFTResult from bft()
    test_loader   : DataLoader — evaluation set
    target_class  : int — which class circuit to extract
    fractions     : pruning fractions to sweep
    layer_indices : list[int] or None — restrict pruning to these layer indices
                    (0 = input-side layer, n_layers-1 = output layer).
                    None means all layers.
    methods       : subset of ('bft_top', 'bft_bottom', 'random'). 'bft_top' and
                    'bft_bottom' prune the most / least important weights of the
                    class circuit; 'random' prunes a matched count drawn uniformly
                    from the same prunable pool.
    label_transform : callable or None
    device        : torch device or None
    n_random_repeats : repeats for the 'random' method
    normalize_bft : if True, min-max normalise BFT scores per layer before using
                    them for BOTH 'bft_top' and 'bft_bottom' (prevents wide early
                    layers from dominating and keeps top/bottom selection symmetric)
    layer_names   : list[str] or None — module names aligned with BFT layer_idx.
                    None resolves to all Conv2d/Linear modules in named_modules()
                    order, which is correct whenever the trace hooked every such
                    module. When the trace covered a chain of named layers (e.g. the
                    SqueezeNet spine), pass the module names of the collected records.
    targets       : (N,) array or None — task-class labels of the traced samples.
                    None uses bft_result.targets, which must be in the task-class
                    space that per_class_accuracy scores (see label_transform).
    pred_transform : callable or None — maps argmax predictions to task classes
                    (see per_class_accuracy); needed when the model's output
                    space is finer than the task classes (e.g. ImageNet
                    super-categories).
    verbose       : 0 = silent, 1 = print method progress

    Returns
    -------
    AblationResult
    """
    from ..types import BFTResult, AblationResult

    if not isinstance(bft_result, BFTResult):
        raise TypeError("bft_result must be a BFTResult")
    if targets is None:
        targets = bft_result.targets
    targets = np.asarray(targets)

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    # Guard the label-space invariant: select_class_circuit compares target_class
    # against the trace targets, while per_class_accuracy compares against
    # label_transform(target). They only agree if the targets live in the
    # transformed task space (trace on the label-transformed loader, or pass targets=
    # with the traced samples' task labels).
    uniq = set(int(t) for t in np.unique(targets))
    assert target_class in uniq, (
        f"target_class={target_class} not in trace targets {sorted(uniq)}; "
        "trace BFT on the label-transformed loader (primary mode) or pass "
        "targets= (layer-dict mode) so targets match the space used by "
        "per_class_accuracy(label_transform=...)."
    )

    # Alignment guard: every traced node must map onto the module its layer_idx
    # resolves to, else the wrong weights would be pruned silently. Fails for
    # traces over non-module weights (e.g. the ViT attn slice) — those cannot be
    # weight-pruned through this entrypoint.
    _, _mods = _prunable_modules(model, layer_names)
    for nd in bft_result.nodes():
        if nd.layer_idx >= len(_mods) or tuple(_mods[nd.layer_idx].weight.shape) != tuple(
            nd.weight.shape
        ):
            raise ValueError(
                f"BFT node at layer_idx={nd.layer_idx} (weight {nd.weight.shape}) does "
                f"not match the resolved prunable module list ({len(_mods)} modules); "
                "pass layer_names= with the module names the trace was collected from "
                "([d['name'] for d in layer_data])."
            )

    # Compute importance scores (App. C.7: selectivity-weighted root, then the chain below k*)
    bft_sc, bft_info = select_class_circuit(bft_result, targets, target_class)
    if bft_info["warning"] and verbose:
        print(f"[ablation_sweep] {bft_info['warning']}")

    # App. C.7: min-max normalized within each layer.
    # Use per-layer-normalized BFT scores for BOTH bft_top and bft_bottom so that,
    # when a layer-depth sweep pools layers of different widths/NMF scales, top- and
    # bottom-selection are on the same footing (fixes the raw-vs-normalized asymmetry).
    bft_sc_norm = normalize_scores_per_layer(bft_sc) if normalize_bft else bft_sc

    # bft_top: top of the BFT ranking; bft_bottom and random: the two matched controls of
    # App. C.7 (least-important end of the same ranking; uniform draw over every prunable weight
    # of the modules in layer_names, restricted to layer_indices)
    _score_map = {
        "bft_top": (bft_sc_norm, "algo_top"),
        "bft_bottom": (bft_sc_norm, "algo_bottom"),
        "random": ({k: 0.0 for k in all_weight_keys(model, layer_names)}, "random"),
    }

    # unpruned per-class accuracy: the rho = 0 point of every curve
    baseline = per_class_accuracy(model, test_loader, label_transform, device, pred_transform)

    results = {}
    for method in methods:
        if method not in _score_map:
            raise ValueError(f"Unknown method: {method!r}. Choose from {list(_score_map)}.")
        scores, run_method = _score_map[method]
        if verbose:
            print(f"[ablation_sweep] method={method}  layers={layer_indices}")
        results[method] = run_ablation_sweep(
            model,
            scores,
            list(fractions),
            test_loader,
            label_transform,
            device,
            method=run_method,
            n_random_repeats=n_random_repeats,
            layer_indices=layer_indices,
            layer_names=layer_names,
            pred_transform=pred_transform,
        )

    all_layer_indices = (
        layer_indices if layer_indices is not None else sorted({k[0] for k in bft_sc})
    )

    return AblationResult(
        results=results,
        baseline=baseline,
        target_class=target_class,
        layer_indices=all_layer_indices,
        bft_info=bft_info,
    )
