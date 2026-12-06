"""Sub-circuit pruning in the CIFAR-10 CNN (the mirror test): classifier or last conv layer.

Paper: App. C.10 (Sub-Circuit Pruning, "CNN"), Fig. 8b (conv4 mode: horse f1 vs f2 = node 2,
ship f1 vs f3 = node 10) and the CNN panel of Fig. 3. The fc mode backs the statement that
pruning only the classifier cannot separate sub-factors (drive cosine >= 0.98); its accuracy
sweeps are not reported. The test groups are the class's 800 held-out test images split into
thirds by their two loadings, plus the same images mirrored (App. C.10).

A circuit's node at the last conv layer (conv4) splits its class into sub-factors. For a pair
(a, b) of them, pruning sub-circuit a should hurt the images that prefer a and spare those that
prefer b. Groups, on the class's test images that are not in the traced population:
  a / b            the third of the images whose projected loading prefers a (b), by
                   log(load_a / load_b); defined by the unpruned 2-level tree (cnn_top2.py)
  flip_a / flip_b  the very same images mirrored (identical pixels, opposite orientation)
  all_cls_heldout  all of them
  other_classes    every test image of the other classes

Mode fc prunes the classifier, a single Linear(256 -> 10) behind global average pooling: sub-factor
k drives a profile over the 256 conv4 channels (positive plus negative arbor mass per channel),
and pruning it zeros the classifier weights W[class, c] of its top n channels. Rankings: own
(drive of a), sibling (drive of b), class (the classifier node's factor on the class's row),
random (20 draws); n in N_PRUNE of 256. Sub-factors of one circuit cannot separate here: behind
the pool they drive the same channels (drive cosine at least 0.98 for every pair of every node).

Mode conv4 prunes the conv4 weights (256 x 128 x 3 x 3), where such a pair does differ (which
input channel at which kernel position). Rankings: own (connection factor a, positive plus
negative), sibling (b), contrast (a - b), class (all factors of the node), random (3 draws); the
top fraction of FRACTIONS of the weights.

Writes logs/results/appendix/cnn_{fc,conv4}_prune_<node>_<a>v<b>.json; the held-out loadings are
cached per node as data/cache/appendix/cnn_heldproj_node<node>.npy.
Usage: cnn_subcircuit_prune.py fc|conv4 <node> <a> <b> [--out DIR]
"""

import argparse
import copy

import numpy as np
import torch
from cnn_top2 import cifar_test_set, circuit_class, conv_nodes, load_top2, top_layer_inputs
from common import cache_dir, load_cnn_model, use_output_dir, write_results

from src.analysis.projection import project_stimuli_onto_tree

N_PRUNE = (2, 4, 8, 16, 32, 64)  # fc: pruned channels of the class's row
N_RANDOM_FC = 20
# conv4: pruned share of the weights (App. C.10 quotes 2% and 5%; Fig. 8b draws all)
FRACTIONS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1)
N_RANDOM_CONV4 = 3


# ── the groups, shared by both modes ──────────────────────────────────────────


def held_out_loadings(tree, node, node_i, x_held):
    """Loadings of the class's held-out images on the factors of one conv node (cached).

    Paper: App. B.5 (NNLS projection, Eq. 10, mirroring the backward pass), restricted to the
    circuit's branch; App. C.10 splits the held-out images by these loadings.

    Parameters
    ----------
    tree : BFTResult, the 2-level tree
    node : BFTNode, the circuit's conv node, child number node_i of the root in path order
    x_held : [conv_in (M, 128, 4, 4), fc_in (M, 256)] of the M held-out images

    Returns
    -------
    array, shape (M, K)
    """
    path = cache_dir() / f"cnn_heldproj_node{node_i}.npy"
    if path.exists():
        return np.load(path)
    root = copy.copy(tree.root)  # project through this circuit only
    root.children = [node]
    # a bare node records no weight rule; the tree was traced with the non-cumulative one
    projected = project_stimuli_onto_tree(root, x_held, cumulative_weights=False)
    loadings = projected.children[0].img_factors
    np.save(path, loadings)
    return loadings


def preference_groups(loadings, a, b):
    """Rows of the third of the images that prefer factor a, and of the third that prefer b.

    Paper: App. C.10, "split by the ratio of their two loadings (top and bottom thirds)"; the 1e-6
    is a numerical guard, not in the paper.

    Parameters
    ----------
    loadings : array, shape (M, K)

    Returns
    -------
    dict with a and b, each (M // 3,) row indices, strongest preference first

    Notes
    -----
    Images whose two loadings are both 0 tie at score 0. Where a third reaches into the ties,
    which of them it takes follows the tie order of np.argsort, which is not the same on
    every machine.
    """
    score = np.log((loadings[:, a] + 1e-6) / (loadings[:, b] + 1e-6))
    third = len(loadings) // 3
    order = np.argsort(score)
    return {"a": order[::-1][:third], "b": order[:third]}


def mean_over_draws(draws):
    """Per group, the mean accuracy over the random draws."""
    return {g: float(np.mean([draw[g] for draw in draws])) for g in draws[0]}


def print_drops(label, res, level):
    """One line per ranking: the accuracy drop of every group at one pruning level."""
    baseline = res["baseline"]
    for method, by_level in res["runs"].items():
        acc = by_level[level]
        drops = "  ".join(f"{g}:{baseline[g] - acc[g]:+.2f}" for g in acc)
        print(f"  {label} {method:8s} {drops}")


# ── mode fc: prune the classifier row of the class ────────────────────────────


def channel_drive(node, k, n_channels):
    """(n_channels,) arbor mass of factor k per output channel, positive plus negative.

    Paper: App. C.10, "after global pooling all sub-factors of a circuit drive the same conv4
    channels (cosine >= 0.98)". The sum of the stored connection factors (each carrying
    sqrt(lambda_k), App. B.4) over a channel's connections; not scaled by the stimulus loading
    mass as in the MLP's importance (subcircuit_prune_mlp.factor_importance).

    The negative factor k is taken to belong to the positive factor k (separate factorizations;
    for the sub-factors of the paper's pairs the best-matching negative factor has the same index).
    """
    drive = node.connection_factors[:, k].reshape(n_channels, -1).sum(1)
    neg = node.neg_connection_factors
    if neg is not None and k < neg.shape[1]:
        drive = drive + neg[:, k].reshape(n_channels, -1).sum(1)
    return drive


def prune_classifier(model, tree, node, node_i, cls, a, b, X_all, y_all, held, groups, x_held):
    """Accuracy of every group after zeroing classifier weights of the class's row.

    Diagnostic for App. C.10 (pruning the classifier cannot separate sub-factors); the sweeps
    are not reported in the paper.

    Parameters
    ----------
    node : BFTNode, the circuit's conv node (child node_i of the root), of class cls
    a, b : int, the pair of sub-factors
    X_all : Tensor, shape (10000, 3, 32, 32); y_all : array, shape (10000,)
    held : array of int, test-set positions of the class's held-out images
    groups : dict with a and b, rows of held (preference_groups)
    x_held : top_layer_inputs of the held-out images

    Returns
    -------
    dict, the results JSON
    """
    # 1. the classifier and what each ranking orders its 256 inputs by
    W = model.classifier.weight.detach().cpu().numpy().astype(np.float64)
    bias = model.classifier.bias.detach().cpu().numpy().astype(np.float64)
    C = W.shape[1]
    drive_a = channel_drive(node, a, C)
    drive_b = channel_drive(node, b, C)
    root_rank = tree.root.connection_factors[:, node.factor_idx].reshape(W.shape)[cls]
    rankings = {"own": drive_a, "sibling": drive_b, "class": root_rank}

    # 2. classifier inputs of every group; pruning the classifier leaves them unchanged
    feat_all = top_layer_inputs(model, X_all)[1].astype(np.float64)
    fc_held = x_held[1]
    fc_flip = top_layer_inputs(model, X_all[held].flip(-1))[1]
    feats = {
        "a": fc_held[groups["a"]],
        "b": fc_held[groups["b"]],
        "flip_a": fc_flip[groups["a"]],
        "flip_b": fc_flip[groups["b"]],
        "all_cls_heldout": fc_held,
    }
    feats = {g: f.astype(np.float64) for g, f in feats.items()}

    def evaluate(W_pruned):
        acc = {}
        for g, f in feats.items():
            acc[g] = float(((f @ W_pruned.T + bias).argmax(1) == cls).mean())
        pred = (feat_all @ W_pruned.T + bias).argmax(1)
        acc["other_classes"] = float((pred == y_all)[y_all != cls].mean())
        return acc

    def prune_row(rank, n):
        W_pruned = W.copy()
        W_pruned[cls, np.argsort(rank)[::-1][:n]] = 0
        return W_pruned

    # 3. the sweep over the number of pruned channels
    drive_cos = float(drive_a @ drive_b / np.linalg.norm(drive_a) / np.linalg.norm(drive_b))
    res = {
        "node": node_i,
        "class": cls,
        "a": a,
        "b": b,
        "n_held": len(held),
        "group_sizes": {g: len(f) for g, f in feats.items()},
        "baseline": evaluate(W),
        "drive_cos_ab": drive_cos,
        "runs": {method: {} for method in list(rankings) + ["random"]},
    }
    print(
        f"class {cls}, sub-factors f{a} vs f{b}; drive cosine {res['drive_cos_ab']:.2f}; "
        f"groups {res['group_sizes']}"
    )
    print("baseline", {g: round(v, 3) for g, v in res["baseline"].items()})
    rng = np.random.default_rng(0)
    for n in N_PRUNE:
        for method, rank in rankings.items():
            res["runs"][method][n] = evaluate(prune_row(rank, n))
        draws = [evaluate(prune_row(rng.random(C), n)) for _ in range(N_RANDOM_FC)]
        res["runs"]["random"][n] = mean_over_draws(draws)
        print_drops(f"n={n:3d}", res, n)
    return res


# ── mode conv4: prune weights of the last conv layer ──────────────────────────


def connection(node, k):
    """(n_weights,) connection factor k, positive plus negative (paired as in channel_drive).

    Paper: App. C.10, a weight's importance for a CNN sub-circuit: the excitatory plus the
    same-index inhibitory connection factor, H+[:, k] + H-[:, k] as stored (each scaled by its
    own sqrt(lambda_k), App. B.4). The MLP script uses the arbor mass instead (App. C.10).
    """
    conn = node.connection_factors[:, k].copy()
    neg = node.neg_connection_factors
    if neg is not None and k < neg.shape[1]:
        conn += neg[:, k]
    return conn


def prune_conv4(model, node, node_i, cls, a, b, layer_name, X_all, y_all, held, groups):
    """Accuracy of every group after zeroing the top weights of the last conv layer.

    Paper: App. C.10 (CNN), Fig. 8b: prune the top fraction of the conv4 weights (kernel entries,
    as in App. C.7) by a sub-factor's importance ('own'), its sibling's ('sibling'), all factors
    of the conv4 node ('class', "the whole horse circuit" of App. C.10) or at random; 'contrast'
    is a diagnostic.

    Parameters
    ----------
    node : BFTNode, the circuit's conv node (child node_i of the root), of class cls
    a, b : int, the pair of sub-factors
    layer_name : str, module path of the last conv layer
    X_all : Tensor, shape (10000, 3, 32, 32); y_all : array, shape (10000,)
    held : array of int, test-set positions of the class's held-out images
    groups : dict with a and b, rows of held (preference_groups)

    Returns
    -------
    dict, the results JSON
    """
    # 1. the conv layer and what each ranking orders its weights by
    conv = dict(model.named_modules())[layer_name]
    W0 = conv.weight.detach().clone()
    device = W0.device
    n_w = W0.numel()
    conn_a = connection(node, a)
    conn_b = connection(node, b)
    conn_all = node.connection_factors.sum(1)
    if node.neg_connection_factors is not None:
        conn_all = conn_all + node.neg_connection_factors.sum(1)
    if conn_a.size != n_w:
        raise ValueError(f"the node has {conn_a.size} connections, the layer {n_w} weights")
    rankings = {"own": conn_a, "sibling": conn_b, "contrast": conn_a - conn_b, "class": conn_all}

    # 2. the images of every group
    sets = {"a": X_all[held[groups["a"]]], "b": X_all[held[groups["b"]]]}
    sets["flip_a"] = sets["a"].flip(-1)
    sets["flip_b"] = sets["b"].flip(-1)
    sets["all_cls_heldout"] = X_all[held]
    other = X_all[y_all != cls]
    y_other = torch.as_tensor(y_all[y_all != cls])

    @torch.no_grad()
    def accuracy(x, y):
        batches = [
            model(x[i : i + 1000].to(device)).argmax(1).cpu() for i in range(0, len(x), 1000)
        ]
        return float((torch.cat(batches) == y).float().mean())

    def evaluate():
        acc = {g: accuracy(x, torch.full((len(x),), cls)) for g, x in sets.items()}
        acc["other_classes"] = accuracy(other, y_other)
        return acc

    @torch.no_grad()
    def with_pruned(idx):
        conv.weight.copy_(W0)
        conv.weight.view(-1)[torch.as_tensor(np.ascontiguousarray(idx))] = 0
        acc = evaluate()
        conv.weight.copy_(W0)
        return acc

    # 3. the sweep over the pruned fraction
    conn_cos = float(conn_a @ conn_b / np.linalg.norm(conn_a) / np.linalg.norm(conn_b))
    res = {
        "node": node_i,
        "class": cls,
        "a": a,
        "b": b,
        "n_held": len(held),
        "n_weights": n_w,
        "conn_cos_ab": conn_cos,
        "group_sizes": {g: len(x) for g, x in sets.items()},
        "baseline": evaluate(),
        "runs": {method: {} for method in list(rankings) + ["random"]},
    }
    print(
        f"class {cls}, conv4 sub-factors f{a} vs f{b}; connection cosine "
        f"{res['conn_cos_ab']:.2f}; groups {res['group_sizes']}"
    )
    print("baseline", {g: round(v, 3) for g, v in res["baseline"].items()})
    rng = np.random.default_rng(0)
    for fraction in FRACTIONS:
        n = int(round(fraction * n_w))
        for method, rank in rankings.items():
            res["runs"][method][fraction] = with_pruned(np.argsort(rank)[::-1][:n])
        draws = [with_pruned(rng.choice(n_w, n, replace=False)) for _ in range(N_RANDOM_CONV4)]
        res["runs"]["random"][fraction] = mean_over_draws(draws)
        print_drops(f"{fraction:6.2%}", res, fraction)
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("fc", "conv4"), help="the layer whose weights are pruned")
    parser.add_argument("node", type=int, help="the circuit: child of the root in path order")
    parser.add_argument("a", type=int, help="the pruned sub-factor")
    parser.add_argument("b", type=int, help="its sibling")
    parser.add_argument("--out", help="write under this folder instead of the repo")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    # 1. the circuit: its conv node and its class
    top2 = load_top2()
    tree = top2["tree"]
    model = load_cnn_model()
    node = conv_nodes(tree)[args.node]
    cls = circuit_class(tree, node, top2["targets"])

    # 2. the class's test images outside the traced population, split by preferred sub-factor
    X_all, y_all = cifar_test_set()
    held = np.setdiff1d(np.flatnonzero(y_all == cls), top2["test_index"])
    x_held = top_layer_inputs(model, X_all[held])
    loadings = held_out_loadings(tree, node, args.node, x_held)
    groups = preference_groups(loadings, args.a, args.b)

    # 3. the pruning sweep of the chosen layer
    if args.mode == "fc":
        res = prune_classifier(
            model, tree, node, args.node, cls, args.a, args.b, X_all, y_all, held, groups, x_held
        )
    else:
        conv_name = top2["layer_names"][0]
        res = prune_conv4(
            model, node, args.node, cls, args.a, args.b, conv_name, X_all, y_all, held, groups
        )
    write_results(f"cnn_{args.mode}_prune_{args.node}_{args.a}v{args.b}", res, indent=1)


if __name__ == "__main__":
    main()
