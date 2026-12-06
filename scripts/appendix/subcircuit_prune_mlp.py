"""Sub-circuit pruning in the even/odd MLP: can one digit's sub-circuit be destroyed selectively?

Paper: App. C.10 (Sub-Circuit Pruning, "MLP"), Fig. 8a and the MLP panel of Fig. 3. Layer names
here are 0-based in forward order: L0 is the paper's L1 (the 784 -> 8 input layer, W_1), L1 the
paper's L2. The paper reports the layer set L0 on the test split: 'factor_own' (the digit
sub-circuit), 'branch_own' (the whole branch below the 0 or 4 factor), 'attr_own' (the
digit-conditioned mean |W a| baseline) and 'random', at 5% (Fig. 8a: all fractions). The other
rankings, layer sets and the train split are diagnostics.

Seed-0 8x4x2 even/odd MLP on the digits {0, 1, 3, 4}. The class circuits split into digit
sub-circuits: even into {0, 4} (already at L1: c1:f0 ~ 4, c1:f1 ~ 0), odd into {1, 3} (only at L0,
inside c00). For each pair (target d, sibling e) the weights of d's sub-circuit are pruned and the
per-digit accuracy of the even/odd task is measured: success means d breaks while its same-class
sibling e survives.

Sub-circuit labeling (digit labels only name factors, they never enter the trace): every factor
(pos and neg) of the class subtree is labeled with the digit that carries at least PURITY of its
stimulus-loading mass within the pair, and stays unassigned otherwise.
  branch   structural: the whole branch below c1:f_k (even pair only)
  factor   union of the factors labeled d across the subtree's nodes
Weight importance of a factor set S at a layer: sum over k in S of (sum_n img[n, k]) * conn[:, k]
(the arbor mass the factor reconstructs), pos and neg factors.

Rankings, pruned per layer at matched counts:
  own       top weights by S_d importance
  contrast  top weights by S_d - S_e (weights d uses and e does not)
  sibling   top weights by S_e (the mirror: should hit e, not d)
  class     the paper's class-level circuit (select_class_circuit): should hit both
  random    uniform over the same layer(s), 20 draws
  attr_*    label-supervised reference: mean |w * a| on digit d (own), minus that of e (contrast)
  own_pos / own_neg   'own' from the excitatory / inhibitory factors only
Evaluated on the full test set of the four digits (the traced population is its correctly
classified images; the paper's convention) and on the MNIST train split (never traced).

Usage: subcircuit_prune_mlp.py [--out DIR]
       writes logs/results/appendix/subcircuit_prune_mlp.json
"""

import argparse

import numpy as np
from common import load_mlp, tag, use_output_dir, write_results

from src.analysis.ablation import select_class_circuit
from src.pipeline.setups.common import loaders_from_config

PURITY = 0.6  # App. C.10: a factor is named by the digit holding >= 60% of its loading mass
FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
N_RANDOM = 20  # random draws at matched count
LAYER_SETS = {"L1": (1,), "L0": (0,), "L0+L1": (0, 1)}
PAIRS = [(0, 4), (4, 0), (1, 3), (3, 1)]  # (target, sibling)
DIGITS = (0, 1, 3, 4)
HIDDEN = (0, 1)  # the two layers a sub-circuit is pruned in (forward order)


# ── the network as arrays, and its evaluation sets ────────────────────────────


def network_arrays(model):
    """Weights and biases of the MLP's linear layers in forward order, as float64 arrays."""
    linear = [model.layers[i] for i in model.linear_layer_indices()]
    weights = [m.weight.detach().numpy().astype(np.float64) for m in linear]
    biases = [m.bias.detach().numpy().astype(np.float64) for m in linear]
    return weights, biases


def load_split(config, train):
    """(x, y) of the MNIST train or test split of the model's digits: (M, 784) float64, (M,)."""
    loader = loaders_from_config(config)[0 if train else 1]
    xs, ys = zip(*[(x.reshape(len(x), -1).numpy(), y.numpy()) for x, y in loader])
    return np.concatenate(xs).astype(np.float64), np.concatenate(ys)


def forward(weights, biases, x):
    """Predicted class of every row of x under the given weights (sigmoid hidden units)."""
    a = x
    for m, W in enumerate(weights):
        a = a @ W.T + biases[m]
        if m + 1 < len(weights):
            a = 1 / (1 + np.exp(-a))
    return a.argmax(1)


def digit_acc(weights, biases, xy):
    """{digit: accuracy of the even/odd task} on one evaluation set (class = parity)."""
    x, y = xy
    correct = forward(weights, biases, x) == (y % 2)
    return {int(d): float(correct[y == d].mean()) for d in DIGITS}


# ── sub-circuit importance from the tree ──────────────────────────────────────


def purity(img_f, pair, digits):
    """Share of a factor's stimulus-loading mass on each digit of the pair, shape (2,).

    Paper: App. C.10, the share of a factor's loading mass within the class that each digit holds
    (summed loadings, not the class-mean purity of Eq. 11).

    The 1e-12 in the denominator gives a factor without mass the shares (0, 0); it also puts a
    share of exactly PURITY marginally below the threshold.
    """
    m = np.array([img_f[digits == d].sum() for d in pair])
    return m / (m.sum() + 1e-12)


def factor_terms(node, signs=("pos", "neg")):
    """(stimulus loadings, connection factor) of every pos and/or neg factor of a node."""
    out = []
    if "pos" in signs:
        out = [
            (node.img_factors[:, k], node.connection_factors[:, k])
            for k in range(node.img_factors.shape[1])
        ]
    if "neg" in signs and node.neg_img_factors is not None:
        out += [
            (node.neg_img_factors[:, k], node.neg_connection_factors[:, k])
            for k in range(node.neg_img_factors.shape[1])
        ]
    return out


def subtree(node):
    """The node and every node below it, parents first."""
    return [node] + [n for c in node.children for n in subtree(c)]


def factor_importance(cls_node, pair, digits, sizes, signs=("pos", "neg")):
    """Per layer and digit of the pair: summed arbor mass of the factors labeled with it.

    Paper: App. C.10: the sub-circuit of digit d is the set of all factors named d in the class
    subtree; a weight's importance is the arbor mass its factors reconstruct on it, excitatory and
    inhibitory: sum_k (sum_s W_stim[s, k]) H_conn[:, k] over the factors k named d.

    Parameters
    ----------
    cls_node : BFTNode, the class branch carrying the pair
    pair : (target digit, sibling digit)
    digits : (N,) digit of every traced stimulus
    sizes : list of int, number of weights per layer
    signs : which factors enter, 'pos' and/or 'neg'

    Returns
    -------
    imp : {layer: {digit: (n_weights,) importance}} for the two hidden layers
    labels : list of dicts (node, term, purity, label), one per factor of the subtree
    """
    imp = {layer: {d: np.zeros(sizes[layer]) for d in pair} for layer in HIDDEN}
    labels = []
    for node in subtree(cls_node):
        for i, (img_f, con_f) in enumerate(factor_terms(node, signs)):
            p = purity(img_f, pair, digits)
            if p.max() >= PURITY:
                d = pair[int(p.argmax())]
                imp[node.layer_idx][d] += img_f.sum() * con_f
            labels.append(
                {
                    "node": tag(node),
                    "term": i,
                    "purity": p.round(3).tolist(),
                    "label": pair[int(p.argmax())] if p.max() >= PURITY else None,
                }
            )
    return imp, labels


def branch_importance(cls_node, pair, digits, sizes):
    """Even pair only: each L1 factor of the class node and the branch traced from it.

    Paper: App. C.10, "ranking instead by the whole branch below the 0 or the 4 factor of the even
    circuit (a factor and its subtree)" (the paper's L2 factor; L1 here is 0-based).

    Returns
    -------
    {layer: {digit: (n_weights,) importance}}; a branch belongs to the digit of the pair that
    carries most of its L1 factor's loading mass. The class node's inhibitory factor k is counted
    with the branch of its excitatory factor k: the two come from separate factorizations, and
    the pairing by index holds in the paper's tree (the same digit dominates both).
    """
    imp = {layer: {d: np.zeros(sizes[layer]) for d in pair} for layer in HIDDEN}
    for child in sorted(cls_node.children, key=lambda c: c.factor_idx):
        k = child.factor_idx
        d = pair[int(purity(cls_node.img_factors[:, k], pair, digits).argmax())]
        terms = [(cls_node.img_factors[:, k], cls_node.connection_factors[:, k])]
        if cls_node.neg_img_factors is not None:
            terms.append((cls_node.neg_img_factors[:, k], cls_node.neg_connection_factors[:, k]))
        for img_f, con_f in terms:
            imp[1][d] += img_f.sum() * con_f
        for img_f, con_f in factor_terms(child):
            imp[0][d] += img_f.sum() * con_f
    return imp


def attribution_importance(pair, acts, weights):
    """Label-supervised reference: mean |w_ij a_j| on each digit, and its contrast to the other.

    Paper: App. C.10, the digit-supervised attribution baseline (digit-conditioned mean |W a|),
    'own'; the contrast is not reported.

    Returns
    -------
    own : {layer: {digit: (n_weights,)}}, |W| times the digit's mean |input|
    contrast : {layer: {digit: (n_weights,)}}, own of the digit minus own of the other
    """
    digits = acts.labels_raw
    X = [rec.input.reshape(len(digits), -1).astype(np.float64) for rec in acts.layers]
    own = {
        layer: {
            d: (np.abs(weights[layer]) * np.abs(X[layer][digits == d]).mean(0)).ravel()
            for d in pair
        }
        for layer in HIDDEN
    }
    contrast = {
        layer: {
            pair[0]: own[layer][pair[0]] - own[layer][pair[1]],
            pair[1]: own[layer][pair[1]] - own[layer][pair[0]],
        }
        for layer in HIDDEN
    }
    return own, contrast


def class_importance(tree, targets, cls, weights):
    """{layer: (n_weights,)} scores of the paper's class circuit of class cls, hidden layers.

    Paper: the class-level ranking of the causal pruning (App. C.7); a diagnostic here.
    """
    scores, _ = select_class_circuit(tree, targets, cls)
    out = {layer: np.zeros(weights[layer].size) for layer in HIDDEN}
    for (layer, i, j), v in scores.items():
        if layer in out:
            out[layer][i * weights[layer].shape[1] + j] = v
    return out


# ── pruning ───────────────────────────────────────────────────────────────────


def prune(weights, scores, layers, frac, rng=None):
    """Copy of the weights with the top-`frac` of each layer in `layers` zeroed.

    Paper: App. C.10, prune the top fraction of a layer's weights by the importance.

    The top weights are those with the largest score; with an rng they are drawn uniformly.
    """
    pruned = [w.copy() for w in weights]
    for layer in layers:
        n = max(1, int(round(frac * weights[layer].size)))
        if rng is not None:
            idx = rng.choice(weights[layer].size, n, replace=False)
        else:
            idx = np.argsort(scores[layer])[::-1][:n]
        pruned[layer].ravel()[idx] = 0
    return pruned


def class_branch(tree, pair, digits):
    """The root's child whose factor has more than 90% of its loading mass on the pair.

    The class circuit (Sec. 2.3, Terminology) of the pair's class; the 90% rule is this script's
    way of finding it, not stated in the paper.
    """
    root = tree.root
    in_pair = np.isin(digits, pair)
    return next(
        c
        for c in root.children
        if in_pair @ root.img_factors[:, c.factor_idx]
        > 0.9 * root.img_factors[:, c.factor_idx].sum()
    )


def rankings(tree, acts, weights, pair):
    """Every weight ranking of one (target, sibling) pair.

    Returns
    -------
    rank : {name: {layer: (n_weights,) scores}}
    fimp : the factor importance of the pair (pos and neg), which decides where rankings are usable
    labels : the factor labels of the pair's class subtree
    """
    tgt, sib = pair
    digits = acts.labels_raw
    sizes = [w.size for w in weights]
    cls = int(acts.targets[digits == tgt][0])
    cls_node = class_branch(tree, pair, digits)
    fimp, labels = factor_importance(cls_node, pair, digits, sizes)
    fimp_pos = factor_importance(cls_node, pair, digits, sizes, ("pos",))[0]
    fimp_neg = factor_importance(cls_node, pair, digits, sizes, ("neg",))[0]
    rank = {
        "factor_own": {layer: fimp[layer][tgt] for layer in HIDDEN},
        "factor_contrast": {layer: fimp[layer][tgt] - fimp[layer][sib] for layer in HIDDEN},
        "factor_sibling": {layer: fimp[layer][sib] for layer in HIDDEN},
        "factor_own_pos": {layer: v[tgt] for layer, v in fimp_pos.items()},
        "factor_own_neg": {layer: v[tgt] for layer, v in fimp_neg.items()},
        "class": class_importance(tree, acts.targets, cls, weights),
    }
    att_own, att_con = attribution_importance(pair, acts, weights)
    rank["attr_own"] = {layer: att_own[layer][tgt] for layer in HIDDEN}
    rank["attr_contrast"] = {layer: att_con[layer][tgt] for layer in HIDDEN}
    if len(cls_node.children) > 1:
        bimp = branch_importance(cls_node, pair, digits, sizes)
        rank["branch_own"] = {layer: bimp[layer][tgt] for layer in HIDDEN}
        rank["branch_contrast"] = {layer: bimp[layer][tgt] - bimp[layer][sib] for layer in HIDDEN}
    return rank, fimp, labels


def usable_rankings(rank, fimp, tgt, layers):
    """The rankings that have a sub-circuit of the target in every layer of `layers`.

    A ranking with no mass for the target at a layer has no sub-circuit there. The factor
    rankings are all judged by the pos + neg factor importance of the target, the branch
    rankings by their own scores; class and attribution rankings are always usable.
    """
    usable = {}
    for name, scores in rank.items():
        if name == "class" or name.startswith("attr"):
            usable[name] = scores
        elif name.startswith("factor"):
            if all(np.any(fimp[layer][tgt] > 0) for layer in layers):
                usable[name] = scores
        elif all(np.any(scores[layer] > 0) for layer in layers):
            usable[name] = scores
    return usable


def sweep_pair(weights, biases, evals, base, rank, fimp, pair, layer_set):
    """Per-digit accuracy after pruning, for every usable ranking, fraction and evaluation set.

    Returns
    -------
    {ranking: {split: {fraction: {digit: accuracy}}}}; 'random' holds the mean over N_RANDOM
    draws and, under '<split>_sd', their standard deviation.
    """
    tgt, sib = pair
    lname, layers = layer_set
    usable = usable_rankings(rank, fimp, tgt, layers)
    R = {name: {} for name in list(usable) + ["random"]}
    print(f"\n=== destroy {tgt}, spare {sib}  [{lname}]  rankings {list(usable)}")
    for f in FRACTIONS:
        for split, xy in evals.items():
            for name, scores in usable.items():
                pruned = prune(weights, scores, layers, f)
                R[name].setdefault(split, {})[f] = digit_acc(pruned, biases, xy)
            # the random draws restart from the same stream at every fraction and split
            rng = np.random.default_rng(0)
            accs = [
                digit_acc(prune(weights, None, layers, f, rng), biases, xy) for _ in range(N_RANDOM)
            ]
            R["random"].setdefault(split, {})[f] = {
                d: float(np.mean([a[d] for a in accs])) for d in DIGITS
            }
            R["random"].setdefault(split + "_sd", {})[f] = {
                d: float(np.std([a[d] for a in accs])) for d in DIGITS
            }
        line = "  ".join(
            f"{name}:{base['test'][tgt] - R[name]['test'][f][tgt]:+.2f}"
            f"/{base['test'][sib] - R[name]['test'][f][sib]:+.2f}"
            for name in R
        )
        print(f"  f={f:.2f} drop {tgt}/{sib} (test)  {line}")
    return R


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="write under this folder instead of the repo (check run)")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    # 1. the model, its traced population and tree; the two evaluation sets
    model, config, acts, tree = load_mlp("mlp_even_odd")
    weights, biases = network_arrays(model)
    evals = {"test": load_split(config, False), "train": load_split(config, True)}
    for split, (x, y) in evals.items():
        print(f"{split}: {len(y)} samples, digits {np.unique(y).tolist()}")

    # 2. baseline accuracy per digit
    base = {split: digit_acc(weights, biases, xy) for split, xy in evals.items()}
    print("baseline", base)
    results = {
        "baseline": base,
        "fractions": FRACTIONS,
        "purity": PURITY,
        "layer_sizes": [w.size for w in weights],
        "runs": {},
    }

    # 3. per (target, sibling) pair and layer set: prune by every ranking
    factor_labels = {}
    for pair in PAIRS:
        tgt, sib = pair
        rank, fimp, labels = rankings(tree, acts, weights, pair)
        # stored under one key per digit pair, so the labels of (4, 0) replace those of (0, 4):
        # the 'purity' entries are in the order of the later pair (the layout of the stored JSON)
        factor_labels[f"{min(pair)}v{max(pair)}"] = labels
        for layer_set in LAYER_SETS.items():
            key = f"{tgt}_not_{sib}|{layer_set[0]}"
            results["runs"][key] = sweep_pair(
                weights, biases, evals, base, rank, fimp, pair, layer_set
            )
    results["factor_labels"] = factor_labels

    write_results("subcircuit_prune_mlp", results, indent=1)


if __name__ == "__main__":
    main()
