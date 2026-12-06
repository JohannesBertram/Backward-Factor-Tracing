"""The top two levels (classifier and last conv layer) of the CIFAR-10 CNN circuit tree.

Traces the classifier and the last conv layer of the cnn_cifar population with the experiment's
settings for those two layers (k_max 10 / 14, branches 3 / 14, average pooling, tau 0). The trace
runs from the output down, so the classifier node and its conv children are those of the
experiment's full tree; the run raises unless they agree with the committed circuits bundle
factor by factor. The mirror test (cnn_subfactors.py, cnn_subcircuit_prune.py) and the link test
(link_cnn.py) read the tree from here, with the helpers below.

Paper: Alg. 1 run on the top two layers only (L5 classifier and L4 = conv4 in the paper's
numbering; Table 1, SmallCNN: k_max 10 / 14, B 3 / 14, tau 0; App. B.6 average pooling). It is
the tree of App. C.10 (CNN mirror test, Fig. 8b and the CNN panel of Fig. 3) and the reference
that link_cnn.py checks its refits against (App. C.9). The paper reports no number from this
script itself.

Writes data/cache/appendix/cnn_top2.pkl = {tree, images, targets, test_index, layer_names}.
Usage: cnn_top2.py [--out DIR]
"""

import argparse
import pickle
import time
from dataclasses import replace

import numpy as np
import torch
import torchvision
from common import cache_dir, committed_bundle, load_cnn, use_output_dir
from torch.utils.data import DataLoader, TensorDataset

from src.core.collect import collect
from src.core.trace import trace
from src.pipeline.experiment import DATA_DIR
from src.pipeline.setups.cnn_cifar import test_transform

TOP_LAYERS = ["features.12", "classifier"]  # the last conv layer and the classifier
K_MAX = [10, 14]  # k_max of conv4 and the classifier (Table 1, last two entries)
N_BRANCHES = [3, 14]  # B of conv4 and the classifier (Table 1, last two entries)
# a retraced factor must correlate at least this much with the bundle's factor of the same index
MIN_BUNDLE_CORR = 0.9


# ── what the scripts that read the tree share ─────────────────────────────────


def load_top2():
    """The cached 2-level tree and its stimuli, the dict main() writes."""
    path = cache_dir() / "cnn_top2.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/appendix/cnn_top2.py first")
    with open(path, "rb") as f:
        return pickle.load(f)


def conv_nodes(tree):
    """The last conv layer's nodes, one per followed classifier factor, ordered by path."""
    return sorted(tree.root.children, key=lambda node: node.path)


def circuit_class(tree, node, targets):
    """The class that carries most of the loading of the classifier factor `node` follows.

    Summed loading per class; the circuit's class in App. C.10 (horse, ship).
    """
    loading = tree.root.img_factors[:, node.factor_idx]
    return int(np.bincount(targets, weights=loading).argmax())


def cifar_test_set():
    """The CIFAR-10 test set as the cnn_cifar experiment loads it.

    Returns
    -------
    images : Tensor, shape (10000, 3, 32, 32), normalized
    labels : array of int, shape (10000,)
    """
    dataset = torchvision.datasets.CIFAR10(
        str(DATA_DIR), False, download=True, transform=test_transform()
    )
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])
    return images, np.array(dataset.targets)


def top_layer_inputs(model, images):
    """The inputs of the last conv layer and of the classifier for a batch of images.

    Parameters
    ----------
    model : SmallCNN
    images : Tensor or array, shape (M, 3, 32, 32), normalized

    Returns
    -------
    [conv_in (M, 128, 4, 4), fc_in (M, 256)], the layout project_stimuli_onto_tree reads for
    the 2-level tree
    """
    images = torch.as_tensor(images).float()
    dataset = TensorDataset(images, torch.zeros(len(images), dtype=torch.long))
    acts = collect(model, DataLoader(dataset, 256), layers=TOP_LAYERS, only_correct=False)
    return [rec.input for rec in acts.layers]


# ── the trace ─────────────────────────────────────────────────────────────────


def trace_top2(acts):
    """Trace the last two records of the population.

    Paper: Alg. 1 from the root down one level (Trace(L, 1, []), then one child per followed
    classifier factor, pi by Eq. 4); top-down, so these nodes equal those of the full tree.

    Parameters
    ----------
    acts : Activations of the cnn_cifar population (all five records)

    Returns
    -------
    BFTResult whose root is the classifier node (layer_idx 1) with its conv children
    (layer_idx 0)
    """
    top = replace(acts, layers=acts.layers[-2:])
    return trace(
        top,
        k_max=K_MAX,
        n_branches=N_BRANCHES,
        conv_pool_method="avg",
        stimulus_threshold=0.0,
        weighting="img_selectivity",
        verbose=1,
    )


def check_bundle_agreement(tree, bundle, min_corr=MIN_BUNDLE_CORR):
    """Raise unless every node has the bundle's factors, in the bundle's order.

    A reproducibility check against the committed circuits bundle; not in the paper.

    Per node and sign, factor k's stimulus loadings are correlated with those of the bundle's
    factor k. The mirror test names its sub-factors by node and factor index (see the README)
    and adds the inhibitory factor k to the excitatory factor k, so a retrace whose excitatory
    or inhibitory factors come out in another order must not be used for it. The bundle lists
    the root first and then its children in path order, as the tree here.
    """
    for i, node in enumerate([tree.root] + conv_nodes(tree)):
        stored = bundle["nodes"][i]
        for sign, key in (("excitatory", "img_factors"), ("inhibitory", "neg_img_factors")):
            a, b = getattr(node, key), stored.get(key)
            if a is None and b is None:
                continue
            if a is None or b is None:
                raise ValueError(f"node {node.path}: {sign} factors on one side only")
            a = a[stored["stim_idx"]]
            if a.shape[1] != b.shape[1]:
                raise ValueError(
                    f"node {node.path}: {sign} rank {a.shape[1]}, the bundle has {b.shape[1]}"
                )
            corr = [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(a.shape[1])]
            print(f"node {i} path {node.path} {sign}: K {a.shape[1]}  min corr {np.min(corr):.3f}")
            if not np.min(corr) >= min_corr:
                raise ValueError(
                    f"node {node.path}: {sign} factor {int(np.argmin(corr))} correlates "
                    f"{np.min(corr):.3f} with the bundle's factor of the same index "
                    "(another factor order?)"
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="write under this folder instead of the repo")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    # 1. the population, which must be the one the committed bundle was exported from
    model, acts = load_cnn()
    names = [rec.name for rec in acts.layers[-2:]]
    print("layers", [(rec.name, rec.kind, rec.weight.shape) for rec in acts.layers])
    if names != TOP_LAYERS:
        raise ValueError(f"expected the records {TOP_LAYERS} last, got {names}")
    bundle = committed_bundle("cnn_cifar")
    if not np.array_equal(bundle["stim_labels"], acts.targets):
        raise ValueError("population mismatch with the circuits bundle")

    # 2. the trace and its agreement with the bundle
    t = time.time()
    tree = trace_top2(acts)
    print(f"traced in {time.time() - t:.0f}s")
    check_bundle_agreement(tree, bundle)

    # 3. the tree with its stimuli and their test-set positions
    out = dict(
        tree=tree,
        images=acts.images,
        targets=acts.targets,
        test_index=acts.index,
        layer_names=names,
    )
    path = cache_dir() / "cnn_top2.pkl"
    with open(path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
