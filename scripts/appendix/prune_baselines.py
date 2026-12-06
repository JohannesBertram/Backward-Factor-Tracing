"""Pruning baselines: BFT's class-circuit ranking against simpler weight rankings.

Paper: App. C.11 (Pruning Baselines), Fig. 9a; the pruning protocol is the causal pruning of
App. C.7. summarize_prune_baselines.py computes the specificities and tests the paper reports.

Every ranking scores the weights of the same prunable layers from the same traced population that
BFT factorizes, and is pruned by the paper's protocol unchanged
(src.analysis.ablation.run_ablation_sweep: zero the top fraction of all prunable weights, score
per-class test accuracy). With S_c[x] the mean of x over the traced class-c stimuli:

  bft         the paper's class circuit (select_class_circuit, per-layer min-max)
  magnitude   |W_ij|                                class-agnostic
  wxa         S_d |W_ij a_j|                        weight x activation magnitude
  taylor      S_d |W_ij dz_d/dW_ij|                 gradient x weight of the target logit
  lrp         S_d R_ij                              LRP edge relevance of the target logit
  *_ctr       S_d[x_d] - mean_{c != d} S_c[x_c]     class-contrastive version (x_c: logit c)
  random      matched count, uniform over the pool (5 draws, shared by all targets)

Each baseline runs with BFT's per-layer min-max normalization (`<m>`) and with raw scores ranked
globally (`<m>@global`), so a baseline is not handicapped by the layer allocation. LRP: LRP-0 at
the output layer, LRP-eps (eps = 0.25 std z) in hidden dense layers, z+ with the sign split
(Conv+BN canonized) in conv layers; activations pass relevance, max-pool is winner-take-all,
average pooling proportional.

bft_kstar is a diagnostic variant that follows only the target factor k*'s path. The 'bft'
ranking the paper reports (select_class_circuit, App. C.7) scores the output layer by the
selectivity-weighted sum of all root factors (each ratio > 0) and the layers below along the
chain from the most selective factor's child.
--per-layer restricts the pool to one prunable layer at a time (curves keyed `<m>/L<l>`), so no
ranking can win by severing the target's output unit.

The even/odd MLP runs over its five model seeds: seed 0 on the experiment's circuit tree, seeds
1 to 4 on trees traced here with the same settings (cached under prune_trees/). The CIFAR-10 CNN
reads the full tree that cnn_full_tree.py writes.

Usage: prune_baselines.py <mlp_even_odd|mlp_digit|cnn_cifar> [--per-layer] [--out DIR]
       writes logs/results/appendix/prune_baselines_<model>[_perlayer].json
"""

import argparse
import pickle
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from common import (
    MLP_SETUPS,
    cache_dir,
    load_cnn,
    load_mlp,
    load_mlp_population,
    use_output_dir,
    write_results,
)

from src.analysis.ablation import (
    all_weight_keys,
    extract_importance_scores,
    normalize_scores_per_layer,
    path_from_child,
    per_class_accuracy,
    run_ablation_sweep,
    select_class_circuit,
)
from src.core.trace import trace
from src.io.checkpoint import get_transform
from src.pipeline.experiment import DATA_DIR
from src.pipeline.setups import cnn_cifar
from src.pipeline.setups.common import loaders_from_config

# App. C.11: log-spaced grid of pruning fractions, 0.1-20%; 0.01-20% on the CNN in the
# whole-network runs
FRACTIONS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
# 0.1% of the CNN is 390 weights and already saturates
CNN_FRACTIONS = (0.0001, 0.0002, 0.0005) + FRACTIONS
N_RANDOM = 5  # random draws at matched count (App. C.7: averaged over random draws)
CLASS_METHODS = ("wxa", "taylor", "lrp")
# App. C.11 observations: 5 seeds x 2 classes for the even/odd MLP, 10 classes otherwise
SEEDS = {"mlp_even_odd": range(5), "mlp_digit": [0], "cnn_cifar": [0]}
# the published settings of the even/odd tree, for tracing the seeds 1 to 4 (Table 1, MLP 8x4)
EVEN_ODD_TRACE = dict(
    k_max=[7, 6, 4], n_branches=[1, 2, 4], stimulus_threshold=0.5, weighting="img_selectivity"
)
EVAL_BATCH = 1000
LRP_BATCH = 256


@dataclass
class Replicate:
    """One model with what its pruning sweeps need.

    Fields
    ------
    model : nn.Module in eval mode
    logits : nn.Module mapping stimuli to the class logits (the model without a softmax head)
    tree : BFTResult traced on the population below
    label_transform : callable or None, maps the test labels to the task classes
    batches : list of (x, y) tensor pairs on `device`, the whole test set
    acts : Activations of the N traced stimuli
    images : (N, ...) the traced stimuli
    targets : (N,) int, their task classes
    layer_names : module names of the prunable layers, forward order (index = BFT layer_idx)
    device : torch device of the model and the batches
    """

    model: nn.Module
    logits: nn.Module
    tree: object
    label_transform: object
    batches: list
    acts: object
    images: np.ndarray
    targets: np.ndarray
    layer_names: list
    device: torch.device


# ── models, traced populations, trees ─────────────────────────────────────────


def seed_tree(name, seed, acts):
    """The even/odd tree of a seed other than 0, traced with the published settings (cached)."""
    if name != "mlp_even_odd":
        raise ValueError(f"only mlp_even_odd has replicate seeds, got {name} seed {seed}")
    path = cache_dir("prune_trees") / f"{MLP_SETUPS[name].exp_dir(seed).name}.pkl"
    if not path.exists():
        tree = trace(acts, **EVEN_ODD_TRACE, factorization_params={"n_jobs": 3})
        with open(path, "wb") as f:
            pickle.dump(tree, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(path, "rb") as f:
        return pickle.load(f)


def test_batches(X, y, device):
    """The test set as a list of (x, y) batches on the device."""
    return [
        (X[i : i + EVAL_BATCH].to(device), y[i : i + EVAL_BATCH].to(device))
        for i in range(0, len(y), EVAL_BATCH)
    ]


def load_mlp_replicate(name, seed):
    """Model, traced population, tree and test batches of one MLP replicate (on the CPU)."""
    if seed == 0:
        model, config, acts, tree = load_mlp(name, 0)
    else:
        model, config, acts = load_mlp_population(name, seed)
        tree = seed_tree(name, seed, acts)
    if not np.array_equal(tree.targets, acts.targets):
        raise ValueError(f"{name} seed {seed}: the tree and the collected population differ")
    _, test_loader = loaders_from_config(config)
    X, y = (torch.cat(t) for t in zip(*test_loader))
    device = torch.device("cpu")
    return Replicate(
        model=model.eval(),
        logits=model.layers[:-1],  # without the softmax head
        tree=tree,
        label_transform=get_transform(config["label_transform"]),
        batches=test_batches(X, y, device),
        acts=acts,
        images=acts.images,
        targets=acts.targets.astype(int),
        layer_names=[rec.module for rec in acts.layers],
        device=device,
    )


def read_full_tree():
    """The CNN's full tree and the classes of the stimuli it was traced on (cnn_full_tree.pkl).

    The file is the dict cnn_full_tree.py writes; its 'targets' hold the classes.
    """
    path = cache_dir() / "cnn_full_tree.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run cnn_full_tree.py first")
    with open(path, "rb") as f:
        stored = pickle.load(f)
    return stored["tree"], stored["targets"]


def load_cnn_replicate():
    """The CIFAR-10 CNN, its traced population, its full tree and the test batches."""
    model, acts = load_cnn()
    device = next(model.parameters()).device
    tree, tree_targets = read_full_tree()
    if not np.array_equal(tree_targets, acts.targets):
        raise ValueError("cnn_cifar: the full tree and the collected population differ")
    test_set = torchvision.datasets.CIFAR10(
        str(DATA_DIR), False, download=False, transform=cnn_cifar.test_transform()
    )
    X = torch.stack([test_set[i][0] for i in range(len(test_set))])
    y = torch.tensor(test_set.targets)
    return Replicate(
        model=model.eval(),
        logits=model,
        tree=tree,
        label_transform=None,
        batches=test_batches(X, y, device),
        acts=acts,
        images=acts.images,
        targets=acts.targets.astype(int),
        layer_names=[rec.module for rec in acts.layers],
        device=device,
    )


# ── class-conditional weight scores ───────────────────────────────────────────


def grad_scores(R, x, cls, chunk=64):
    """Weight x activation and Taylor scores of logit `cls`, summed over the stimuli x.

    Paper: App. C.11 baselines |W a| and the first-order Taylor score |W dz_c/dW| per stimulus
    (Molchanov et al. 2019). Conv layers: |W a| sums |a| over the positions a kernel entry sees;
    Taylor takes a stimulus's gradient of the kernel entry (summed over positions), then |.|.

    Returns
    -------
    wxa : list per prunable layer of (n_out, n_in_flat) tensors, |W| times the summed |a|
    taylor : same shapes, |W| times the per-stimulus |dz_cls/dW| summed over stimuli
    """
    mods = [R.model.get_submodule(n) for n in R.layer_names]
    layer_in, grads = {}, {}

    def hook(i):
        def capture(module, inp, out):
            layer_in[i] = inp[0].detach()
            out.register_hook(lambda g: grads.__setitem__(i, g.detach()))

        return capture

    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mods)]
    wxa = [torch.zeros_like(m.weight).flatten(1) for m in mods]
    tay = [torch.zeros_like(m.weight).flatten(1) for m in mods]
    try:
        for s in range(0, len(x), chunk):
            R.model.zero_grad()
            R.logits(x[s : s + chunk])[:, cls].sum().backward()
            for i, m in enumerate(mods):
                a, g = layer_in[i], grads[i]
                if isinstance(m, nn.Conv2d):
                    a = F.unfold(a, m.kernel_size, m.dilation, m.padding, m.stride)  # (n, C k k, L)
                    g = g.flatten(2)  # (n, O, L)
                    wxa[i] += a.abs().sum((0, 2))[None]
                    tay[i] += torch.einsum("nol,nkl->nok", g, a).abs().sum(0)
                else:
                    wxa[i] += a.abs().sum(0)[None]
                    tay[i] += g.abs().T @ a.abs()
    finally:
        for h in handles:
            h.remove()
    W = [m.weight.detach().abs().flatten(1) for m in mods]
    return [w * s for w, s in zip(W, wxa)], [w * s for w, s in zip(W, tay)]


def _lrp_chain(model):
    """Forward op list (kind, module, W, b) of the explicit LRP pass.

    Conv + BatchNorm are fused into one conv op; the softmax head of the MLP is dropped.
    """
    if hasattr(model, "layers"):
        seq = list(model.layers)[:-1]
    else:
        if isinstance(model.classifier, nn.Sequential):
            head = list(model.classifier)
        else:
            head = [model.classifier]
        seq = list(model.features) + [model.pool, nn.Flatten()] + head
    ops, i = [], 0
    while i < len(seq):
        m = seq[i]
        if isinstance(m, nn.Conv2d):
            W = m.weight.detach()
            b = m.bias.detach() if m.bias is not None else 0
            if i + 1 < len(seq) and isinstance(seq[i + 1], nn.BatchNorm2d):
                bn = seq[i + 1]
                s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
                W = W * s[:, None, None, None]
                b = bn.bias.detach() + (b - bn.running_mean) * s
                i += 1
            ops.append(("conv", m, W, b))
        elif isinstance(m, nn.Linear):
            ops.append(("linear", m, m.weight.detach(), m.bias.detach()))
        elif isinstance(m, (nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Flatten)):
            ops.append((type(m).__name__, m, None, None))
        elif isinstance(m, (nn.ReLU, nn.Sigmoid, nn.Tanh)):
            ops.append(("act", m, None, None))
        else:
            raise TypeError(f"no LRP rule for {m}")
        i += 1
    return ops


def _fwd(op, x):
    """Apply one op of the LRP chain."""
    kind, m, W, b = op
    if kind == "conv":
        return F.conv2d(x, W, b, m.stride, m.padding, m.dilation, m.groups)
    if kind == "linear":
        return F.linear(x, W, b)
    if kind == "act":
        return F.relu(x) if isinstance(m, nn.ReLU) else m(x)  # ReLU modules are in-place
    return m(x)


def lrp_scores(R, x, cls, eps_rel=0.25):
    """LRP edge relevance R_{i<-j} of logit `cls`, summed over the stimuli x.

    Paper: App. C.11, "the LRP relevance of each connection for the target logit" (Bach et al.
    2015). The rules (LRP-0 / LRP-eps / z+ with sign split, eps_rel = 0.25) are this
    implementation's choice; the paper does not state them.

    Returns
    -------
    list per prunable layer of (n_out, n_in_flat) tensors
    """
    # 1. forward pass through the op chain, keeping every op's input
    ops = _lrp_chain(R.model)
    names = {id(m): n for n, m in R.model.named_modules()}
    with torch.no_grad():
        ins = [x]
        for op in ops:
            ins.append(_fwd(op, ins[-1]))

    # 2. relevance starts as the target logit and is passed back op by op
    rel = torch.zeros_like(ins[-1])
    rel[:, cls] = ins[-1][:, cls]
    out = [None] * len(R.layer_names)
    last_linear = max(i for i, op in enumerate(ops) if op[0] == "linear")
    for i in reversed(range(len(ops))):
        kind, m, W, b = ops[i]
        a = ins[i].detach().requires_grad_()
        if kind == "linear":
            # LRP-0 at the output layer, LRP-eps in the hidden dense layers
            Wl = W.clone().requires_grad_()
            z = F.linear(a, Wl, b)
            eps = 1e-9 if i == last_linear else eps_rel * float(z.std())
            q = rel / (z + eps * torch.where(z >= 0, 1.0, -1.0))
            ga, gW = torch.autograd.grad((z * q.detach()).sum(), [a, Wl])
            rel = (a * ga).detach()
            E = (Wl * gW).detach()
        elif kind == "conv":
            # z+ rule with the sign split: positive inputs through positive weights and
            # negative inputs through negative weights
            ap = ins[i].clamp(min=0).requires_grad_()
            an = ins[i].clamp(max=0).requires_grad_()
            Wp = W.clamp(min=0).requires_grad_()
            Wn = W.clamp(max=0).requires_grad_()
            zp = F.conv2d(ap, Wp, None, m.stride, m.padding, m.dilation, m.groups)
            zn = F.conv2d(an, Wn, None, m.stride, m.padding, m.dilation, m.groups)
            z = zp + zn
            q = rel / (z + 1e-9)
            gap, gan, gWp, gWn = torch.autograd.grad((z * q.detach()).sum(), [ap, an, Wp, Wn])
            rel = (ap * gap + an * gan).detach()
            E = (Wp * gWp + Wn * gWn).detach()
        elif kind == "MaxPool2d":
            rel = torch.autograd.grad(m(a), a, rel)[0]
        elif kind == "AdaptiveAvgPool2d":
            y = m(a)
            sign = torch.where(y >= 0, 1.0, -1.0)
            rel = (a * torch.autograd.grad(y, a, rel / (y + 1e-9 * sign))[0]).detach()
        elif kind == "Flatten":
            rel = rel.reshape(a.shape)
        if kind in ("linear", "conv"):
            out[R.layer_names.index(names[id(m)])] = E.flatten(1)
    return out


def class_scores(R):
    """The class-conditional baseline scores of every class.

    Paper: App. C.11: computed on the same traced stimuli of the target class that BFT uses.

    Returns
    -------
    {method: [per class c: list per prunable layer of (n_out, n_in_flat) arrays]}, each the mean
    over the traced class-c stimuli of the method's score for logit c
    """
    S = {m: [] for m in CLASS_METHODS}
    X = torch.as_tensor(R.images, dtype=torch.float32)
    for c in range(int(R.targets.max()) + 1):
        x = X[R.targets == c].to(R.device)
        wxa, tay = grad_scores(R, x, c)
        lrp_parts = [lrp_scores(R, x[s : s + LRP_BATCH], c) for s in range(0, len(x), LRP_BATCH)]
        lrp = [sum(t) for t in zip(*lrp_parts)]
        for m, v in zip(CLASS_METHODS, (wxa, tay, lrp)):
            S[m].append([(t / len(x)).cpu().numpy() for t in v])
    return S


def to_scores(arrs, keys, norm):
    """Per-layer arrays as {(layer_idx, i, j): score}.

    Paper: App. C.11, "each baseline is ranked with BFT's per-layer normalization and globally"
    (per-layer min-max as in App. C.7).

    norm 'layer' min-max normalizes each layer (a constant layer becomes 0), 'global' keeps the
    raw scores.
    """
    if norm == "layer":
        arrs = [(a - a.min()) / (a.max() - a.min()) if a.max() > a.min() else 0 * a for a in arrs]
    return dict(
        zip(keys, np.concatenate([np.asarray(a, np.float64).ravel() for a in arrs]).tolist())
    )


def contrast_scores(per_class, d):
    """Class d's per-layer scores minus the mean of the other classes' scores.

    Paper: App. C.11, the class-contrastive form (target minus the other classes).
    """
    own = per_class[d]
    others = [c for c in range(len(per_class)) if c != d]
    return [
        own[layer] - np.mean([per_class[c][layer] for c in others], 0) for layer in range(len(own))
    ]


# ── sweep ─────────────────────────────────────────────────────────────────────


def bft_kstar_scores(tree, info):
    """Variant, not the paper's score: the target factor k*'s path only, no other root factor."""
    child = next(c for c in tree.root.children if c.factor_idx == info["k_star"])
    return extract_importance_scores(path_from_child(tree.root, child))


def class_rankings(R, S, d, keys, norms):
    """Every class-d weight ranking as a score dict, and the info of its BFT class circuit.

    Paper: 'bft' is the causal-pruning ranking of App. C.7 (select_class_circuit, per-layer
    min-max); the others are the App. C.11 baselines.
    """
    bft_scores, info = select_class_circuit(R.tree, R.targets, d)
    rank = {
        "bft": normalize_scores_per_layer(bft_scores),
        "bft_kstar": normalize_scores_per_layer(bft_kstar_scores(R.tree, info)),
    }
    for m in CLASS_METHODS:
        own = S[m][d]
        ctr = contrast_scores(S[m], d)
        for norm in norms:
            sfx = "" if norm == "layer" else "@global"
            rank[m + sfx] = to_scores(own, keys, norm)
            rank[m + "_ctr" + sfx] = to_scores(ctr, keys, norm)
    return rank, info


def run_replicate(R, seed, fractions, log, per_layer=False):
    """All pruning sweeps of one replicate: one observation per target class.

    Parameters
    ----------
    R : Replicate
    seed : int, the model seed; seeds the global numpy RNG of the random sweeps
    fractions : pruned fractions of the pool
    log : callable(str), progress lines
    per_layer : bool, one pool per prunable layer instead of the whole network. The whole-network
        pool is the paper's protocol (App. C.7) and runs both normalizations; the per-layer pools
        are the "pruning one layer at a time" comparison of App. C.11

    Returns
    -------
    list of dicts (seed, target_class, baseline, bft_info, curves), curves as
    {method: {fraction: {class: accuracy}}}
    """
    # 1. scores, baseline accuracy and the pools
    keys = all_weight_keys(R.model, R.layer_names)
    S = class_scores(R)
    n_cls = len(S["wxa"])
    base = per_class_accuracy(R.model, R.batches, R.label_transform, R.device)
    if per_layer:
        pools = [(f"/L{layer}", [layer]) for layer in range(len(R.layer_names))]
        norms = ("layer",)  # within one layer the min-max is monotone
    else:
        pools = [("", None)]
        norms = ("layer", "global")

    def sweep(scores, pool, method="algo_top"):
        return run_ablation_sweep(
            R.model,
            scores,
            list(fractions),
            R.batches,
            R.label_transform,
            R.device,
            method=method,
            n_random_repeats=N_RANDOM,
            layer_indices=pool,
            layer_names=R.layer_names,
        )

    # 2. the class-agnostic rankings, shared by all targets; the random sweeps draw from the
    # global numpy RNG, pool after pool
    np.random.seed(seed)
    W = [
        R.model.get_submodule(n).weight.detach().abs().flatten(1).cpu().numpy()
        for n in R.layer_names
    ]
    shared = {}
    for pool_tag, pool in pools:
        shared["random" + pool_tag] = sweep({k: 0.0 for k in keys}, pool, "random")
        for norm in norms:
            sfx = "" if norm == "layer" else "@global"
            shared["magnitude" + sfx + pool_tag] = sweep(to_scores(W, keys, norm), pool)

    # 3. per target class: BFT and the class-conditional baselines; every ranking is pruned by
    #    run_ablation_sweep (zero the top fraction of the pool, per-class test accuracy, App. C.7)
    obs = []
    for d in range(n_cls):
        rank, info = class_rankings(R, S, d, keys, norms)
        curves = dict(shared)
        for pool_tag, pool in pools:
            curves.update({m + pool_tag: sweep(scores, pool) for m, scores in rank.items()})
        obs.append(
            {
                "seed": int(seed),
                "target_class": int(d),
                "baseline": {int(k): float(v) for k, v in base.items()},
                "bft_info": {k: info.get(k) for k in ("k_star", "selectivity", "is_selective")},
                "curves": {
                    m: {
                        float(f): {int(c): float(a) for c, a in per.items()}
                        for f, per in fr.items()
                    }
                    for m, fr in curves.items()
                },
            }
        )
        drop_auc = {m: base[d] - np.mean([fr[f][d] for f in fractions]) for m, fr in curves.items()}
        log(
            f"  seed {seed} class {d}: base {base[d]:.3f} | target-drop AUC "
            + " ".join(
                f"{m}={v:.2f}" for m, v in drop_auc.items() if "@" not in m and "/L" not in m
            )
        )
    return obs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=tuple(SEEDS))
    parser.add_argument("--per-layer", action="store_true", help="one pool per prunable layer")
    parser.add_argument("--out", help="write under this folder instead of the repo (check run)")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    name, per_layer = args.model, args.per_layer
    fractions = CNN_FRACTIONS if name == "cnn_cifar" and not per_layer else FRACTIONS
    obs = []
    for seed in SEEDS[name]:
        R = load_cnn_replicate() if name == "cnn_cifar" else load_mlp_replicate(name, seed)
        obs += run_replicate(R, seed, fractions, lambda s: print(s, flush=True), per_layer)
        results = {
            "model": name,
            "fractions": list(fractions),
            "n_random": N_RANDOM,
            "per_layer": per_layer,
            "layer_names": R.layer_names,
            "methods": list(obs[0]["curves"]),
            "per_obs": obs,
        }
        # written after every seed, so a stopped run keeps the finished seeds
        write_results(f"prune_baselines_{name}" + ("_perlayer" if per_layer else ""), results)
    print("saved", len(obs), "observations")


if __name__ == "__main__":
    main()
