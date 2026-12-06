"""tau sensitivity: retrace the published tree at other stimulus-weight quantiles.

Paper: App. C.12 (Sensitivity to the Gate tau), Fig. 9b (pruning drops) and Fig. 9c (fingerprint
silhouette on the task labels). The gate is that of Sec. 2.3 and App. B.1; summarize_tau.py makes
the tables, build_appendix_bundle.py the figure data.

tau zeroes the stimuli in the lowest tau-quantile of a child's incoming weights pi before its arbor
is factorized (inactive at the root, where pi = 1). For each tau in TAUS the full circuit tree is
retraced with every other setting at its published value, and re-measured:

  agreement   each node against the paper-tau tree: nodes aligned recursively from the root
              (Hungarian matching on connection-factor cosine; a child is paired with the
              reference child traced from the matched parent factor). Per node: matched cosine,
              best match per reference factor, K* and its reference K*.
  kept        fraction of the population a node actually factorizes (1 at the root)
  purity      lambda-weighted class purity per layer (fine labels)
  recon       causal reconstruction pre-activation R^2 per layer (MLPs; validated trace; not
              reported in the paper)
  sep         top-2 fingerprint silhouette / 5-NN accuracy (fine and task labels)
  prune       the paper's class-circuit pruning (select_class_circuit, per-layer min-max, whole
              network) on the fractions 0.1% to 20% (FRACTIONS of prune_baselines.py, for the
              CNN too): absolute target / bystander accuracy drop

For the MLPs every tau is retraced, the paper's tau included (so causal reconstruction is
measured with the same validation settings at every tau); its agreement with the reference tree
checks the retrace. For the CNN the paper-tau tree is the reference tree itself.
Models: the two MLPs (paper tau 0.5 / 0.7; the even/odd MLP over its 5 seeds, the seeds 1 to 4
traced as in prune_baselines.py) and the CIFAR-10 CNN (paper tau 0; the reference is the full
tree of cnn_full_tree.py, conv4 branching 1).

Usage: tau_sensitivity.py <mlp_even_odd|mlp_digit|cnn_cifar> [--out DIR]
       writes logs/results/appendix/tau_sensitivity_<model>.json, trees under tau_trees/
"""

import argparse
import pickle
import time

import numpy as np
from common import cache_dir, use_output_dir, write_results
from prune_baselines import FRACTIONS, N_RANDOM, load_cnn_replicate, load_mlp_replicate
from scipy.optimize import linear_sum_assignment

from src.analysis import separability as sep
from src.analysis.ablation import (
    all_weight_keys,
    normalize_scores_per_layer,
    per_class_accuracy,
    run_ablation_sweep,
    select_class_circuit,
)
from src.analysis.recon_validation import validate_tree
from src.analysis.validation import _recon_from_tree
from src.core.trace import trace
from src.core.tree import truncate_tree

TAUS = (0.0, 0.25, 0.5, 0.7, 0.9)  # App. C.12
# the published settings of Table 1; the CNN with conv4 branching 1 instead of 3 (App. C.12)
SETTINGS = {
    "mlp_even_odd": dict(
        tau=0.5, seeds=range(5), trace=dict(k_max=[7, 6, 4], n_branches=[1, 2, 4])
    ),
    "mlp_digit": dict(tau=0.7, seeds=[0], trace=dict(k_max=[10, 11, 14], n_branches=[1, 2, 14])),
    "cnn_cifar": dict(
        tau=0.0,
        seeds=[0],
        trace=dict(k_max=[6, 7, 7, 10, 14], n_branches=[1, 1, 1, 1, 14], conv_pool_method="avg"),
    ),
}
# causal reconstruction of the MLP trees, as the sweep ran: at most 2000 stimuli per non-root
# node, those with an incoming weight of at least 0.5. The validation suite of App. C.7 (the
# experiments' VALIDATE) uses sw_floor 0.0, the top 2000 by incoming weight only; the recon
# numbers of this sweep are not reported in the paper
VALIDATE = dict(top_m=2000, sw_floor=0.5)


# ── data and trees ────────────────────────────────────────────────────────────


def load(name, seed):
    """The prune_baselines replicate (its tree is the reference) and the fine labels.

    Returns
    -------
    R : Replicate
    fine : (N,) int fine labels of the traced stimuli (the digits; the classes for the CNN)
    """
    if name == "cnn_cifar":
        R = load_cnn_replicate()
        return R, R.targets
    R = load_mlp_replicate(name, seed)
    return R, R.acts.labels_raw.astype(int)


def tau_tree(name, seed, R, tau):
    """The tree traced at this tau (cached under tau_trees/).

    Paper: App. C.12: Alg. 1 retraced with tau changed and every other setting at its published
    value (Table 1).

    The MLP trees carry the causal reconstruction (VALIDATE). The CNN reference was traced with
    the same code and has no causal reconstruction, so its paper-tau tree is the reference
    itself.
    """
    if name == "cnn_cifar" and tau == SETTINGS[name]["tau"]:
        return R.tree
    path = cache_dir("tau_trees") / f"{name}_seed{seed}_tau{tau}.pkl"
    if not path.exists():
        t_start = time.time()
        tree = trace(
            R.acts,
            **SETTINGS[name]["trace"],
            stimulus_threshold=tau,
            weighting="img_selectivity",
            factorization_params={"n_jobs": 3},
        )
        if name != "cnn_cifar":
            validate_tree(tree, R.model, R.acts, **VALIDATE)
        print(f"  traced seed {seed} tau {tau} in {time.time() - t_start:.0f}s", flush=True)
        with open(path, "wb") as f:
            pickle.dump(tree, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(path, "rb") as f:
        return pickle.load(f)


# ── measures ──────────────────────────────────────────────────────────────────


def unit_columns(M):
    """M with every column scaled to unit norm."""
    return M / (np.linalg.norm(M, axis=0) + 1e-12)


def align(ref, node, out):
    """Pair node with the reference node ref, record their factor agreement, recurse.

    Paper: App. C.12, the agreement of the retraced factors with the published ones ("match the
    published ones at cosine 0.90-1.00", "best-match cosine"): Hungarian matching on cosine (as in
    App. C.7) and the best-match cosine per reference factor ('ref_best_cos').

    Appends one dict per aligned node to `out`; a child of node is aligned with the reference
    child traced from the matched reference factor.
    """
    C = unit_columns(ref.connection_factors).T @ unit_columns(node.connection_factors)
    rows, cols = linear_sum_assignment(-C)
    out.append(
        {
            "layer": int(node.layer_idx),
            "path": list(ref.path),
            "k_ref": int(C.shape[0]),
            "k": int(C.shape[1]),
            "matched_cos": float(C[rows, cols].mean()),
            "ref_best_cos": float(C.max(1).mean()),
        }
    )
    match = dict(zip(rows, cols))
    kids = {child.factor_idx: child for child in node.children}
    for ref_child in ref.children:
        k = match.get(ref_child.factor_idx)
        if k in kids:
            align(ref_child, kids[k], out)


def kept_fraction(node):
    """Fraction of the population the node's arbor keeps after pi-weighting and the tau gate.

    Paper: the gate of Sec. 2.3 / App. B.1 (inactive at the root); a diagnostic of App. C.12.
    """
    sw, tau = node.stimulus_weights, node.stimulus_threshold
    if sw is None or np.allclose(sw, 1.0):
        return 1.0
    keep = sw > 0
    if tau > 0:
        keep &= sw >= np.quantile(sw, tau)
    return float(keep.mean())


def purity_by_layer(tree, labels):
    """{layer: lambda-weighted class purity}: max class share of each factor's mean loading.

    Paper: App. C.7, Eq. 11 per factor and Eq. 12 (lambda-weighted) per layer, on the fine labels
    (digits; CIFAR-10 classes); App. C.12 quotes it for CNN conv1-conv3. Over the nodes of a layer
    each node's lambda is normalized to sum 1, so every node of the layer weighs the same; Eq. 12
    does not say how nodes are combined.
    """
    classes = np.unique(labels)
    pur, lam = {}, {}
    for node in tree.nodes():
        prof = np.stack([node.img_factors[labels == c].mean(0) for c in classes], 1)
        pur.setdefault(node.layer_idx, []).append(prof.max(1) / (prof.sum(1) + 1e-12))
        lam.setdefault(node.layer_idx, []).append(node.lambdas / node.lambdas.sum())
    return {
        str(layer): float(
            np.average(np.concatenate(pur[layer]), weights=np.concatenate(lam[layer]))
        )
        for layer in pur
    }


def recon_by_layer(tree):
    """{layer: {measure: median}} of the pre-activation reconstruction, None without validation."""
    recon = _recon_from_tree(tree)
    if recon is None:
        return None
    return {
        layer: {m: v["median"] for m, v in stats.items() if v and m.startswith("preact")}
        for layer, stats in recon["per_layer"].items()
    }


def separability(tree, targets, fine):
    """Silhouette and 5-NN accuracy of the top-2 fingerprint, on the fine and the task labels.

    Paper: Sec. 2.4 (Eq. 5, the top-2 slice) and the separability measures of App. C.7 (cosine
    silhouette, 3-fold kNN with k <= 5). Fig. 9c plots the task-label silhouette.
    """
    slices = sep.fingerprint_slices(
        truncate_tree(tree, depth=2), len(targets), with_per_layer=False
    )
    fp = slices["full"]
    out = {"dim": int(fp.shape[1])}
    for label_kind, y in (("fine", fine), ("task", targets)):
        m = sep.metrics(fp, y)
        out[label_kind] = {"silhouette": m["sil"], "knn_acc": m["knn"]}
    return out


def prune(tree, R, base):
    """The paper's pruning protocol per target class (the random sweep is run once per seed).

    Paper: App. C.7 causal pruning (select_class_circuit, per-layer min-max, whole network), on
    the 0.1-20% grid of App. C.12; Fig. 9b.
    """
    obs = []
    for d in sorted(base):
        scores, info = select_class_circuit(tree, R.targets, d)
        curve = run_ablation_sweep(
            R.model,
            normalize_scores_per_layer(scores),
            list(FRACTIONS),
            R.batches,
            R.label_transform,
            R.device,
            method="algo_top",
            layer_names=R.layer_names,
        )
        obs.append(
            {
                "target_class": int(d),
                "k_star": info.get("k_star"),
                "curve": {
                    float(f): {int(c): float(a) for c, a in per.items()} for f, per in curve.items()
                },
            }
        )
    return obs


def measure_tree(tree, R, fine, base):
    """Every measure of one tau's tree against the replicate's reference tree."""
    nodes = []
    align(R.tree.root, tree.root, nodes)
    res = {
        "n_nodes": sum(1 for _ in tree.nodes()),
        "kept": {str(n.layer_idx): [] for n in tree.nodes()},
        "agreement": nodes,
        "purity": purity_by_layer(tree, fine),
        "recon": recon_by_layer(tree),
        "separability": separability(tree, R.targets, fine),
        "prune": prune(tree, R, base),
    }
    for n in tree.nodes():
        res["kept"][str(n.layer_idx)].append(kept_fraction(n))
    return res


def run_seed(name, seed, log):
    """The tau sweep of one model seed.

    Returns
    -------
    dict with seed, baseline (per-class accuracy), random (the class-agnostic random pruning
    curve) and per_tau ({tau: measures of that tree})
    """
    # 1. the replicate, its baseline accuracy and the random pruning curve (global numpy RNG)
    R, fine = load(name, seed)
    base = per_class_accuracy(R.model, R.batches, R.label_transform, R.device)
    keys = all_weight_keys(R.model, R.layer_names)
    np.random.seed(seed)
    rand = run_ablation_sweep(
        R.model,
        {k: 0.0 for k in keys},
        list(FRACTIONS),
        R.batches,
        R.label_transform,
        R.device,
        method="random",
        n_random_repeats=N_RANDOM,
        layer_names=R.layer_names,
    )
    out = {
        "seed": int(seed),
        "baseline": {int(k): float(v) for k, v in base.items()},
        "random": {float(f): {int(c): float(a) for c, a in per.items()} for f, per in rand.items()},
        "per_tau": {},
    }

    # 2. per tau: the tree and its measures
    for tau in TAUS:
        tree = tau_tree(name, seed, R, tau)
        res = measure_tree(tree, R, fine, base)
        out["per_tau"][str(tau)] = res
        best_cos = {}
        for row in res["agreement"]:
            best_cos.setdefault(row["layer"], []).append(row["ref_best_cos"])
        log(
            f"seed {seed} tau {tau}: {res['n_nodes']} nodes | ref-factor best cos per layer "
            + " ".join(f"L{k}={np.mean(v):.2f}" for k, v in sorted(best_cos.items(), reverse=True))
            + f" | fp sil {res['separability']['fine']['silhouette']:.3f}"
            + " | purity "
            + " ".join(f"L{k}={v:.2f}" for k, v in sorted(res["purity"].items(), reverse=True))
        )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=tuple(SETTINGS))
    parser.add_argument("--out", help="write under this folder instead of the repo (check run)")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    name = args.model
    runs = []
    for seed in SETTINGS[name]["seeds"]:
        runs.append(run_seed(name, seed, lambda s: print(s, flush=True)))
        results = {
            "model": name,
            "paper_tau": SETTINGS[name]["tau"],
            "taus": list(TAUS),
            "fractions": list(FRACTIONS),
            "runs": runs,
        }
        # written after every seed, so a stopped run keeps the finished seeds
        write_results(f"tau_sensitivity_{name}", results)
    print("saved", len(runs), "seeds")


if __name__ == "__main__":
    main()
