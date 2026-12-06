"""The full CIFAR-10 CNN circuit tree (all five layers) for the pruning baselines.

cnn_top2.py traces only the top two levels; pruning ranks weights along the whole path from the
classifier to the first conv layer, so the baselines and the tau sweep need the full tree. Same
population and settings as the cnn_cifar experiment (k_max [6, 7, 7, 10, 14], average pooling,
tau 0), except that the last conv layer follows 1 factor instead of the experiment's 3: pruning
follows children[0] below the root, and a child depends only on its parent's stimulus weights,
so these are the same path nodes at a third of the cost below. Every traced node is checked
against the committed circuits bundle by path, and the tree is written only when every factor
(both signs) correlates with the bundle's above MIN_BUNDLE_CORR.

Paper: Alg. 1 with the SmallCNN settings of Table 1 except B_{L-1} (see above). The tree is the
one ranked by BFT in App. C.11 (pruning baselines, Fig. 9a, CNN) and the reference tree at
tau = 0 in App. C.12 (Fig. 9b,c; "the CNN with one conv4 branch per circuit instead of three").
The reduced branching does not change the BFT class ranking of App. C.11, which follows
children[0] below the root (src.analysis.ablation.path_from_child, App. C.7).

Writes data/cache/appendix/cnn_full_tree.pkl = {tree, images, targets, layer_names}.
Usage: cnn_full_tree.py [--out DIR]
"""

import argparse
import pickle
import time

import numpy as np
from common import cache_dir, committed_bundle, load_cnn, use_output_dir

from src.core.trace import trace

K_MAX = [6, 7, 7, 10, 14]  # Table 1, SmallCNN
N_BRANCHES = [1, 1, 1, 1, 14]  # the experiment: [1, 1, 1, 3, 14]
# below this correlation with the committed bundle the tree is not written (as cnn_top2.py)
MIN_BUNDLE_CORR = 0.9


def trace_full(acts):
    """Trace all five records of the population with the experiment's ranks.

    Paper: Alg. 1 (Sec. 2.3), tau = 0 and average pooling (Table 1; App. B.6).
    """
    return trace(
        acts,
        k_max=K_MAX,
        n_branches=N_BRANCHES,
        conv_pool_method="avg",
        stimulus_threshold=0.0,
        weighting="img_selectivity",
        factorization_params={"n_jobs": 3},
        verbose=1,
    )


def worst_bundle_corr(tree, bundle):
    """Smallest correlation of a factor's stimulus loadings with the bundle's, over all traced
    nodes and both signs (NaN when one of the two loadings is constant).

    A reproducibility check against the committed circuits bundle; not in the paper.

    Raises when a traced node is missing in the bundle, or when its rank or the presence of its
    inhibitory factors differs there.
    """
    nodes = {tuple(node.path): node for node in tree.nodes()}
    corrs = []
    n_checked = 0
    for stored in bundle["nodes"]:
        path = tuple(int(p) for p in stored["path"])
        if path not in nodes:
            continue
        n_checked += 1
        for key in ("img_factors", "neg_img_factors"):
            a, b = getattr(nodes[path], key), stored.get(key)
            if a is None and b is None:
                continue
            if a is None or b is None:
                raise ValueError(f"{key} on one side only at path {path}")
            a = a[stored["stim_idx"]]
            if a.shape[1] != b.shape[1]:
                raise ValueError(f"rank of {key} differs at path {path}: {a.shape} vs {b.shape}")
            corrs += [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(a.shape[1])]
    if n_checked != len(nodes):
        raise ValueError(f"{n_checked} of {len(nodes)} traced nodes are in the bundle")
    return float(np.min(corrs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="write under this folder instead of the repo")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    # 1. the population, which must be the one the committed bundle was exported from
    model, acts = load_cnn()
    bundle = committed_bundle("cnn_cifar")
    if not np.array_equal(bundle["stim_labels"], acts.targets):
        raise ValueError("population mismatch with the circuits bundle")

    # 2. the trace and its agreement with the bundle
    t = time.time()
    tree = trace_full(acts)
    print(f"traced in {time.time() - t:.0f}s")
    worst = worst_bundle_corr(tree, bundle)
    n_nodes = len(tree.nodes())
    print(f"{n_nodes} nodes, all matched in the bundle; worst factor corr vs bundle {worst:.4f}")
    if not worst >= MIN_BUNDLE_CORR:
        raise ValueError(
            f"the retraced tree does not agree with the committed bundle (worst factor "
            f"correlation {worst:.4f}, required {MIN_BUNDLE_CORR}): another factor order?"
        )

    # 3. the tree with its stimuli
    out = dict(
        tree=tree,
        images=acts.images,
        targets=acts.targets,
        layer_names=[rec.name for rec in acts.layers],
    )
    path = cache_dir() / "cnn_full_tree.pkl"
    with open(path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
