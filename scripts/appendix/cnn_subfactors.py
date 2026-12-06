"""Mirror test for the last conv layer's sub-factors of every CIFAR-10 CNN circuit.

Reads the 2-level tree (cnn_top2.py). All traced stimuli and their horizontal mirrors are
projected onto the tree (NNLS, as for unseen stimuli). For every conv node (one per output
circuit), F[k, k'] is the correlation, over the circuit's class, of factor k on the originals
with factor k' on the mirrors. A left/right-coded pair (a, b) shows up as low F[a, a] and high
F[a, b]; mirror-invariant factors have F[a, a] near 1.

Paper: App. C.10 (Sub-Circuit Pruning, "CNN"): the mirror test that finds the orientation-coded
conv4 sub-factor pairs (a left/right pair is a pair of conv4 sub-factors whose loadings swap
under mirroring). The projection is the NNLS of App. B.5. Its output picks the pairs that
cnn_subcircuit_prune.py prunes (README); the correlations themselves are not reported.

Writes logs/results/appendix/cnn_subfactors.json and the cache data/cache/appendix/cnn_proj.pkl
(the two projections, about 2 h); with --figs DIR also one contact sheet per node (the 12
strongest traced stimuli of every factor) as DIR/node<ii>_<class>.png.
Usage: cnn_subfactors.py [--figs DIR] [--out DIR]
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
from cnn_top2 import circuit_class, conv_nodes, load_top2, top_layer_inputs
from common import cache_dir, load_cnn_model, use_output_dir, write_results

from src.analysis.projection import project_stimuli_onto_tree
from src.pipeline.setups.cnn_cifar import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD

N_TOP = 12  # stimuli per factor on a contact sheet


def project_originals_and_mirrors(tree, images):
    """The tree with the loadings of the traced stimuli and of their mirrors (cached).

    Paper: App. B.5 (Projecting New Stimuli, Eq. 10): NNLS at the root with pi = 1, child weights
    by Eq. 4 from the projected loadings, NNLS at the children; App. C.10 projects the traced
    images and their horizontal mirrors.

    Parameters
    ----------
    tree : BFTResult, the 2-level tree
    images : array, shape (N, 3, 32, 32), the traced stimuli

    Returns
    -------
    dict with orig and flip, each the projected root BFTNode
    """
    path = cache_dir() / "cnn_proj.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    model = load_cnn_model()
    projected = {}
    for name, x in (("orig", images), ("flip", images[..., ::-1].copy())):
        # the 2-level tree is traced with the non-cumulative rule (a tree cached before
        # BFTResult.params existed does not record it)
        projected[name] = project_stimuli_onto_tree(
            tree, top_layer_inputs(model, x), cumulative_weights=False
        )
    with open(path, "wb") as f:
        pickle.dump(projected, f, protocol=pickle.HIGHEST_PROTOCOL)
    return projected


def mirror_correlations(loadings_orig, loadings_flip):
    """F[a, b]: correlation of factor a on the originals with factor b on the mirrors.

    Paper: App. C.10, the mirror test: a left/right pair (a, b) has loadings that swap under
    mirroring (high F[a, b] and F[b, a]).

    Parameters
    ----------
    loadings_orig, loadings_flip : array, shape (M, K), the same M stimuli in both

    Returns
    -------
    array, shape (K, K)
    """
    K = loadings_orig.shape[1]
    F = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            F[a, b] = np.corrcoef(loadings_orig[:, a], loadings_flip[:, b])[0, 1]
    return F


def best_other(F, k):
    """(factor, correlation) of the factor other than k whose mirrored loading follows k best."""
    others = np.where(np.arange(len(F)) == k, -np.inf, F[k])
    return int(np.argmax(others)), float(np.max(others))


def rgb(image):
    """A normalized (3, H, W) stimulus as an (H, W, 3) image in [0, 1]."""
    return np.clip(image.transpose(1, 2, 0) * np.array(CIFAR10_STD) + np.array(CIFAR10_MEAN), 0, 1)


def contact_sheet(path, i, node, cls, F, images, targets):
    """Draw the strongest stimuli of every factor of one conv node, with its mirror numbers.

    Inspection plot, not a paper figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K = node.img_factors.shape[1]
    on = targets == cls
    purity = node.img_factors[on].sum(0) / (node.img_factors.sum(0) + 1e-12)
    share = node.lambdas / node.lambdas.sum()
    name = CIFAR10_CLASSES[cls]
    fig, axes = plt.subplots(K, N_TOP + 1, figsize=((N_TOP + 1) * 0.9, K * 0.95))
    for k in range(K):
        top = np.argsort(node.img_factors[:, k])[::-1][:N_TOP]
        mirror, mirror_corr = best_other(F, k)
        axes[k, 0].text(
            0,
            0.5,
            f"f{k}  {share[k]:.2f}\n{name[:5]} {purity[k]:.2f}\n"
            f"flip-self {F[k, k]:.2f}\nflip->f{mirror} {mirror_corr:.2f}",
            fontsize=6,
            va="center",
        )
        axes[k, 0].axis("off")
        for j, s in enumerate(top):
            axes[k, j + 1].imshow(rgb(images[s]))
            axes[k, j + 1].set_title(CIFAR10_CLASSES[targets[s]][:4], fontsize=5, pad=1)
    for ax in axes[:, 1:].ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"circuit {i} (root f{node.factor_idx}) = {name}: last conv layer sub-factors", fontsize=9
    )
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figs", help="also write the contact sheets into this folder")
    parser.add_argument("--out", help="write under this folder instead of the repo")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    # 1. the tree and the projections of its stimuli and their mirrors
    top2 = load_top2()
    tree, images, targets = top2["tree"], top2["images"], top2["targets"]
    projected = project_originals_and_mirrors(tree, images)
    children = {
        name: sorted(root.children, key=lambda c: c.path) for name, root in projected.items()
    }

    # 2. per circuit: the mirror correlations over the stimuli of its class
    summary = []
    for i, node in enumerate(conv_nodes(tree)):
        cls = circuit_class(tree, node, targets)
        on = targets == cls
        K = node.img_factors.shape[1]
        F = mirror_correlations(
            children["orig"][i].img_factors[on], children["flip"][i].img_factors[on]
        )
        others = [best_other(F, k) for k in range(K)]
        summary.append(
            {
                "node": i,
                "class": CIFAR10_CLASSES[cls],
                "flip_self": np.diag(F).round(2).tolist(),
                "flip_best_other": [(k_other, round(corr, 2)) for k_other, corr in others],
            }
        )
        print(f"node {i:2d} {CIFAR10_CLASSES[cls]:10s} flip-self {np.diag(F).round(2)}")
        flip_other = [f"f{a}:{b}" for a, b in summary[-1]["flip_best_other"]]
        print(f"{'':16s}flip-other {flip_other}")
        if args.figs:
            fig_dir = Path(args.figs)
            fig_dir.mkdir(parents=True, exist_ok=True)
            sheet = fig_dir / f"node{i:02d}_{CIFAR10_CLASSES[cls]}.png"
            contact_sheet(sheet, i, node, cls, F, images, targets)
    write_results("cnn_subfactors", summary, indent=1)


if __name__ == "__main__":
    main()
