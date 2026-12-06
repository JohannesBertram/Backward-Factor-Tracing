"""Full validation suite → the nb09 results schema, as a library.

Paper: App. C.7 (Validation Suite), with the evaluation axes of App. B.8; its numbers are
Fig. 6 (drawn by figures/paper_validation.py) and the tests of App. C.8.

Assembles the data of the cross-model validation figure (Fig. 6) for one model
from its already-built trees, reusing the existing src pieces:
  - faithfulness: causal reconstruction (Fig. 6a, read off the circuit tree after
    recon_validation.validate_tree), NNLS round-trip fidelity (Fig. 6b), NMF
    init-stability (Fig. 6c) + K*±1 sensitivity (Fig. 6f);
  - class-relevant structure: fingerprint vs activation separability (native,
    PCA-matched, random-projection null, shuffled-label null; Fig. 6d) and the weight-term
    control (arbor-NMF vs activation-NMF; Fig. 6e);
  - rank robustness: the per-layer arbor-R² sweep (key FU1_rank_sweep; Fig. 6g).

`run_validation(...)` returns a dict in the exact schema that
`src.export.bundles.validation_bundle` re-encodes into `nb09_<exp>_validation`; the validation
stage writes it to `logs/results/nb09_<exp>.json` and the bundle, which Fig. 6 reads.

Recon-control tick marks (exact ceiling / random-rank floor, App. C.7) are computed only at
the output fc node (where they are well defined without the traced connection
weights); deeper controls are left out and Fig. 6a simply omits those ticks.
"""

import numpy as np

from ..core.arbors import node_pos_arbor
from ..core.tree import nodes_by_layer
from .robustness import compute_nmf_stability, compute_k_sensitivity
from .recon_validation import summarize_validation
from ..core.factorize import run_nmf_minibatch, full_nmf_pipeline
from .fingerprints import extract_fingerprint_matrix
from .projection import project_stimuli_onto_tree
from . import separability as _sep


# ── faithfulness: causal reconstruction (read off the validate=True tree) ──────


def _recon_from_tree(tree):
    """recon dict {per_node, overall, per_layer} from a tree traced with validate=True.

    Paper: App. C.7 ("Causal reconstruction"), Fig. 6a (median preact_r2 over the
    reconstructable nodes). preact_r2 is computed on the bias-free pre-activation
    (see recon_validation.validate_node_reconstruction).

    Returns None when no node carries a causal-reconstruction result (conv/attn or
    a tree built with validate=False)."""
    summ = summarize_validation(tree.nodes())
    if summ is None:
        return None
    # preact_r2: true-scale R^2 (de-normalized by 1/pi); preact_r2_weighted: R^2 on the scale the
    # factors were fitted on (see recon_validation). None when the tree predates the weighted key.
    per_node = [
        {
            "layer_idx": int(d["layer_idx"]),
            "preact_r2": float(d["preact_r2"]),
            "preact_r2_weighted": (
                float(d["preact_r2_weighted"]) if d.get("preact_r2_weighted") is not None else None
            ),
        }
        for d in summ["individual"]
        if d.get("preact_r2") is not None
    ]
    return {
        "per_node": per_node,
        "overall": summ["overall"],
        "per_layer": {str(k): v for k, v in summ["per_layer"].items()},
    }


def _recon_controls_root(tree, layer_inputs, n_seeds=3, max_iter=300, seed=0):
    """Exact-ceiling and random-rank-floor preact-R² at the output fc node.

    Paper: App. C.7 ("Causal reconstruction"), the two controls that bracket Fig. 6a.

    Well defined only where the traced connection weights are uniform (the root),
    so we compute it there; Fig. 6a reads just `exact` and `random_R`.

    App. C.7: the ceiling, injecting the exact pre-activation, gives R^2 = 1 by definition,
    so it is set, not computed. The floor is a rank-matched (K = K* of the root) NMF of J+
    alone, refit from random init with max_iter=300, median over n_seeds=3 refits; it is not
    injected: its R^2 is computed on the pre-activation directly, without a forward pass.
    Like preact_r2 it is bias-free.
    """
    root = tree.root
    if root.layer_type != "fc":
        return {}
    li = root.layer_idx
    W = root.weight
    act = layer_inputs[li]
    z_true = act @ W.T
    ss_tot = float(((z_true - z_true.mean()) ** 2).sum())
    if ss_tot <= 0:
        return {}
    K = int(root.img_factors.shape[1])
    Xpos = node_pos_arbor(root, act)
    node_id = f"L{li}:{root.layer_name}:root".replace(".", "_")
    # The root's trace weights are uniform, so the weighted and true-scale R^2 coincide here.
    ctrl = {"exact": {"preact_r2": 1.0, "preact_r2_weighted": 1.0}}
    # App. C.7 floor: NMF at K from random inits, reconstruct, median preact-R² (J+ only)
    r2s = []
    rng = np.random.default_rng(seed)
    for s in range(n_seeds):
        W_s, H_s, _ = run_nmf_minibatch(
            Xpos, K, random_state=int(rng.integers(1 << 30)), init="random", max_iter=max_iter
        )
        Xhat = (W_s @ H_s.T).reshape(len(act), W.shape[0], W.shape[1]).sum(2)  # (N, n_out)
        # de-normalize: root arbor is unnormalized (pi=1), so Xhat is already z-scale
        ss_res = float(((z_true - Xhat) ** 2).sum())
        r2s.append(1.0 - ss_res / ss_tot)
    ctrl["random_R"] = {
        "preact_r2": float(np.median(r2s)),
        "preact_r2_weighted": float(np.median(r2s)),
    }
    return {node_id: ctrl}


# ── faithfulness: NNLS round-trip fidelity ─────────────────────────────────────


def _roundtrip_hist(tree, layer_inputs, bins=30):
    """Histogram + summary of per-stimulus NNLS re-projection cosine.

    Paper: App. B.5 (round trip) and App. B.8, Fig. 6b (median cosine). The compared vectors are
    the loadings over every node of the circuit tree (not only the top-2 fingerprint slice),
    before and after re-projecting the traced population with Eq. 10.

    Re-projects the traced population onto the fixed factors and measures how well
    each stimulus's recovered fingerprint matches its original. Skipped (None) when
    the tree has an attn node (projection is not defined through attention)."""
    if any(nd.layer_type == "attn" for nd in tree.nodes()):
        return None
    try:
        proj = project_stimuli_onto_tree(tree, layer_inputs)
    except Exception:
        return None
    n = tree.root.img_factors.shape[0]
    F0 = extract_fingerprint_matrix(tree, np.arange(n))
    F1 = extract_fingerprint_matrix(proj, np.arange(n))

    def u(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    # Per-stimulus cosine between the traced and the re-projected loading vectors
    cos = (u(F0) * u(F1)).sum(1)
    counts, edges = np.histogram(cos, bins=bins)
    return {
        "counts": counts.tolist(),
        "bin_edges": edges.tolist(),
        "n": int(cos.size),
        "mean": float(cos.mean()),
        "std": float(cos.std()),
        "min": float(cos.min()),
        "max": float(cos.max()),
        "q25": float(np.percentile(cos, 25)),
        "median": float(np.percentile(cos, 50)),
        "q75": float(np.percentile(cos, 75)),
    }


# ── faithfulness: NMF stability + K*±1 sensitivity ─────────────────────────────


def _stability(tree, layer_inputs, n_seeds=5, max_iter=300, sub=800):
    """NMF init-stability and K*±1 sensitivity per traced layer.

    Paper: App. C.7 ("Stability"), Fig. 6c (mean matched cosine, ±1 SD over layers) and Fig. 6f
    (K*±1). Each layer is represented by one node, the first in BFS order
    (core.tree.nodes_by_layer), refitted on its positive arbor J+ (pi-weighted, tau-gated)
    subsampled to 800 rows; 5 seeds at K*, max_iter 300; K*±1 with max(2, n_seeds // 2) seeds.
    """
    nbl = nodes_by_layer(tree)
    per_layer, ksens = {}, {"k_star": [], "k_minus1": [], "k_plus1": []}
    rng = np.random.default_rng(0)
    for li in sorted(nbl):
        nd = nbl[li]
        X = node_pos_arbor(nd, layer_inputs[li])
        if X.shape[0] > sub:
            X = X[rng.choice(X.shape[0], sub, replace=False)]
        k = int(nd.img_factors.shape[1])
        # App. C.7: refits at this node's K*, mean matched cosine over off-diagonal pairs
        sim, _ = compute_nmf_stability(X, k, n_seeds=n_seeds, max_iter=max_iter)
        m = sim[~np.eye(len(sim), dtype=bool)]
        per_layer[str(li)] = {"mean": float(m.mean()), "std": float(m.std()), "k": k}
        # App. C.7: rank sensitivity, each K* factor vs its best match at K*-1 and K*+1
        ks, _ = compute_k_sensitivity(X, k, n_seeds=max(2, n_seeds // 2), max_iter=max_iter)

        def _m(a):
            return float(np.nanmean(a)) if a is not None else float("nan")

        ksens["k_star"].append(_m(ks.get("k_star")))
        ksens["k_minus1"].append(_m(ks.get("k_minus1")))
        ksens["k_plus1"].append(_m(ks.get("k_plus1")))
    return {"per_layer": per_layer, "k_sensitivity": ksens}


# ── class-relevant structure: separability with all baselines ──────────────────


def _sep_block(fp_tree, layer_inputs, labels, seed=0):
    """{bft_fingerprint, raw_activations, bft_matched, act_matched, act_randproj}
    plus the penultimate and (fc/attn roots) same-layer-output controls.

    Paper: App. C.7 ("Separability"), Fig. 6d. bft_fingerprint is Eq. 5 on the top-2 tree;
    raw_activations is the full-concatenation baseline at native width, act_matched it
    PCA-reduced and act_randproj it randomly projected to d = min(fingerprint dim, its dim);
    act_penult / act_penult_matched are the penultimate-activation baseline. bft_matched is the
    fingerprint PCA-reduced to d (unchanged when the fingerprint is the narrower code).
    act_out (the logits) is reported for completeness only (App. C.8).
    """
    y = np.asarray(labels).astype(int)
    n = fp_tree.root.img_factors.shape[0]
    fp = _sep.fingerprint_slices(fp_tree, n, with_per_layer=False)["full"]
    reps = _sep.activation_reps(layer_inputs, root=fp_tree.root)
    acts = reps["full"]
    d = int(min(fp.shape[1], acts.shape[1]))
    out = {
        "bft_fingerprint": _mk(_sep.metrics(fp, y)),
        "raw_activations": _mk(_sep.metrics(acts, y)),
        "bft_matched": _mk(_sep.metrics(_sep._match(fp, d, "pca"), y)),
        "act_matched": _mk(_sep.metrics(_sep._match(acts, d, "pca"), y)),
        "act_randproj": _mk(_sep.metrics(_sep._match(acts, d, "grp", seed), y)),
        "act_penult": _mk(_sep.metrics(reps["penult"], y)),
        "act_penult_matched": _mk(
            _sep.metrics(
                _sep._match(reps["penult"], min(fp.shape[1], reps["penult"].shape[1]), "pca"), y
            )
        ),
    }
    if "out" in reps:
        out["act_out"] = _mk(_sep.metrics(reps["out"], y))
    return out, fp.shape[1], acts.shape[1], d


def _mk(m):
    """Plumbing: rename the metrics keys to the results schema."""
    return {"silhouette": m["sil"], "knn_acc": m["knn"]}


def _separability(fp_tree, layer_inputs, labels_task, labels_fine, seed=0):
    """Separability under the task label and under the fine label.

    Paper: App. B.8 ("Class-relevant structure": also against a finer label where the task
    label is coarse), App. C.7, Fig. 6d (which reads by_fine). The shuffled-label null on the
    fingerprint is not described in the paper (its shuffled-label null, App. C.8, is for
    purity).
    """
    by_task, fpd, actd, md = _sep_block(fp_tree, layer_inputs, labels_task, seed)
    by_fine, _, _, _ = _sep_block(fp_tree, layer_inputs, labels_fine, seed)
    # shuffled-label null on the fingerprint
    n = fp_tree.root.img_factors.shape[0]
    fp = _sep.fingerprint_slices(fp_tree, n, with_per_layer=False)["full"]
    rng = np.random.default_rng(seed + 7)
    yl = rng.permutation(np.asarray(labels_fine).astype(int))
    null = _sep.metrics(fp, yl)
    return {
        "by_task": by_task,
        "by_fine": by_fine,
        "dims": {"fingerprint": int(fpd), "activations": int(actd), "matched": int(md)},
        "null_shuffled_labels": {"silhouette": null["sil"], "knn_acc": null["knn"]},
    }


# ── rank robustness: FU1 per-layer arbor-R² sweep ──────────────────────────────


def _fu1(tree, layer_inputs, cap_extra=4, max_iter=200):
    """Arbor reconstruction R^2 against rank K for every traced layer.

    Paper: Fig. 6g (dot: the rank used). This is an in-sample sweep, separate from the held-out
    selection of App. C.5 (analysis.hp_selection): per layer, the first node in BFS order, its
    positive arbor J+, refits from random init at K = 1..cap with
    cap = min(12, n_cols, max(8, K* + cap_extra)), max_iter 200, and
    R^2 = 1 - ||J+ - W H^T||_F^2 / ||J+ - mean(J+)||_F^2. r2_targets are not used in the paper.
    """
    nbl = nodes_by_layer(tree)
    per_layer = {}
    for li in sorted(nbl):
        nd = nbl[li]
        X = node_pos_arbor(nd, layer_inputs[li]).astype(np.float32)
        kdef = int(nd.img_factors.shape[1])
        cap = int(min(12, X.shape[1], max(8, kdef + cap_extra)))
        ss = float(((X - X.mean()) ** 2).sum())
        sweep = []
        for K in range(1, cap + 1):
            W, H, _ = full_nmf_pipeline(X, K, init="random", max_iter=max_iter)
            Xhat = W @ H.T
            r2 = 1.0 - float(((X - Xhat) ** 2).sum()) / ss if ss > 0 else float("nan")
            sweep.append({"K": int(K), "recon_r2": float(r2)})
        per_layer[str(li)] = {"default_k": kdef, "cap": cap, "sweep": sweep}
    return {"r2_targets": [0.90, 0.95], "per_layer": per_layer}


# ── top-level ─────────────────────────────────────────────────────────────────


def run_validation(
    exp,
    circuit_tree,
    fp_tree,
    layer_inputs,
    labels_task,
    labels_fine,
    *,
    caps=None,
    stab_seeds=5,
    seed=0,
):
    """Assemble the full nb09-format validation dict for one model.

    Paper: App. C.7 (Validation Suite), run once per setting on the full traced population;
    faithfulness, stability and rank robustness on the full tree, separability and the
    weight-term control on its top-2 fingerprint slice (fp_tree). The weight-term control is
    scored with labels_fine.

    circuit_tree : the model's tree (Table 1 settings), with the causal reconstruction set on its
                   fc nodes (trace(validate=True) or recon_validation.validate_tree).
    fp_tree      : its top-2 fingerprint slice (core.tree.truncate_tree(tree, depth=2),
                   Sec. 2.4) — separability/weight-term.
    layer_inputs : per-layer input feature maps aligned to circuit_tree's rows.
    labels_task/labels_fine : class labels (task = trained label, fine = e.g. digit).
    """
    caps = caps or {}
    recon = _recon_from_tree(circuit_tree)
    # Both trees are traced on the same population, so the
    # circuit layer inputs align to the fp tree's rows too.
    fp_li = layer_inputs
    out = {
        "experiment": exp,
        "mode": "cluster",
        "notebook": "01-05-merged",
        "caps": {
            "recon": recon is not None,
            "roundtrip": not any(n.layer_type == "attn" for n in circuit_tree.nodes()),
            **{k: caps[k] for k in caps},
        },
        "stability": _stability(circuit_tree, layer_inputs, n_seeds=stab_seeds),
        "recon": recon,
        "recon_controls": _recon_controls_root(circuit_tree, layer_inputs, seed=seed),
        "roundtrip": _roundtrip_hist(circuit_tree, layer_inputs),
        "separability": _separability(fp_tree, fp_li, labels_task, labels_fine, seed),
        "A1_weight_vs_activation": {
            "fingerprint_separability": {
                "arbor_nmf": _mk(_wt(fp_tree, fp_li, labels_fine)["arbor_nmf"]),
                "activation_nmf": _mk(_wt(fp_tree, fp_li, labels_fine)["activation_nmf"]),
            }
        },
        "FU1_rank_sweep": _fu1(circuit_tree, layer_inputs),
    }
    return out


def _wt(fp_tree, layer_inputs, labels):
    return _sep.weight_term_control(fp_tree, labels, layer_inputs)
