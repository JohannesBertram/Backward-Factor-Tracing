# Additional experiments of the appendix

The additional experiments of the paper's appendix (App. C.9-C.14 of the extended version; section, figure and table numbers below are those of the compiled extended paper). Each script loads its model, stimuli and circuit tree through the experiment runner (`src/pipeline/`), so the trees are the ones `scripts/run_experiment.py` traces (taken from its cache in `data/cache/` when they are there). Results are written to `logs/results/appendix/<name>.json`, intermediate fits and trees to `data/cache/appendix/`. The stored JSONs in `logs/results/appendix/` are the results in the paper; `python scripts/build_appendix_bundle.py` turns them into the bundle the `figR_*` figures read.

Run every script from the repository root. `--out DIR` writes results and the scripts' caches under `DIR` instead of the repository (a check run that leaves the stored results alone; the trees of the five experiments are still read from and cached in `data/cache/`); the `summarize_*` scripts take the same option to read from there. Install the package first (`pip install -e .`).

| appendix section | command | writes | cost |
|---|---|---|---|
| C.9 Links Between Layers (MLPs; Table 3, Fig. 7a) | `python scripts/appendix/link_mlp.py mlp_even_odd` and `... mlp_digit`; a child layer index (`0`, `1`) restricts the run to one layer pair; `--fits-only` stops after the control refits | `link_mlp{0,1}.json`, `link_mlp_digit{0,1}.json` | about 1 h each, almost all of it the refits |
| C.9 Links Between Layers (CNN; Table 3, Fig. 7b) | `python scripts/appendix/cnn_top2.py`, then `python scripts/appendix/link_cnn.py` (`--fits-only`, `--only NAME`, `--skip NAME` to split the fits) | `link_cnn.json` | 2-level tree 10 min, fits about 5 h |
| C.10 Sub-Circuit Pruning (MLP; Fig. 8a, Fig. 3) | `python scripts/appendix/subcircuit_prune_mlp.py` | `subcircuit_prune_mlp.json` | minutes |
| C.10 Sub-Circuit Pruning (CNN, mirror test; Fig. 8b, Fig. 3) | `python scripts/appendix/cnn_top2.py`, `python scripts/appendix/cnn_subfactors.py [--figs DIR]`, then `python scripts/appendix/cnn_subcircuit_prune.py fc\|conv4 <node> <a> <b>` per pair of sub-factors | `cnn_subfactors.json`, `cnn_{fc,conv4}_prune_<node>_<a>v<b>.json` | projections about 2 h, each pair minutes on a GPU |
| C.11 Pruning Baselines (Fig. 9a) | `python scripts/appendix/prune_baselines.py <model> [--per-layer]` for `mlp_even_odd`, `mlp_digit`, `cnn_cifar`; the CNN needs `python scripts/appendix/cnn_full_tree.py` first | `prune_baselines_<model>[_perlayer].json` | MLPs minutes, CNN tree 1 h |
| C.12 Sensitivity to the Gate τ (Fig. 9b,c) | `python scripts/appendix/tau_sensitivity.py <model>` for the same three models | `tau_sensitivity_<model>.json` | MLPs up to 1 h, CNN about 7 h |
| C.13 ImageNet on Held-Out Images, C.14 ImageNet Class Mix (Fig. 10) | `python scripts/appendix/imagenet_heldout.py [--stage trace\|project\|analyze]` | `imagenet_heldout.json`, `imagenet_traced.json` | about 1.5 h with a GPU |

The pairs of the mirror test in the paper are `<node> <a> <b>` = `0 1 0`, `2 1 2`, `2 2 1`, `5 2 3`, `5 3 2`, `7 6 7`, `7 7 6`, `10 1 3`, `10 3 1`, each in mode `fc` and `conv4`.

`summarize_links.py`, `summarize_mlp.py`, `summarize_subcircuit.py`, `summarize_cnn_conv4.py`, `summarize_prune_baselines.py` and `summarize_tau.py` print the tables of the appendix from the results JSONs (`summarize_links.py` gives Table 3; the link scripts name the paper's measures M1 and M2 "M2" and "M4", see the docstring of `link_mlp.py`). `scripts/compute_checklist_stats.py` computes the bootstrap intervals and tests of App. C.8 from the committed figure bundles.

## Data

MNIST and CIFAR-10 download into `data/` on first use. `imagenet_heldout.py` reads the ImageNet validation split as the `imagenet_cnn` experiment does (`data/val`, `data/meta.bin`) and, for its training-image pool, an ImageNet root at `$BFT_IMAGENET_DIR` (default `data/imagenet`) that holds `train/<wnid>/` and the development kit `ILSVRC2012_devkit_t12.tar.gz`.

## Reproducing the stored numbers

The experiments are seeded. Four things still move a rerun away from the stored JSON:

- **Thread count.** The layer inputs that the forward pass returns differ in the last float32 bit between BLAS thread counts, and NMF can amplify this. The stored MLP results were computed with 4 threads (`OMP_NUM_THREADS=4`): with that setting, the stored trees and the stored refits, the link test reproduces the stored JSONs byte for byte; with another thread count the differences are of the order 1e-9, and a fresh refit can land up to 1e-2 away.
- **CPU or GPU.** The stored CNN and ImageNet results used a GPU for the forward passes. On a CPU the activations differ by about 1e-6, which moves fitted factors by up to 1e-3 and can flip a borderline image in an accuracy (1 of 9,000).
- **Ties in a ranking.** Where a pruning cut or a split of images falls inside a block of equal (or numerically zero) scores, the outcome depends on the sort order of ties on the machine: the conv-layer mirror test for eight of its nine pairs (group accuracies move by up to 0.03), and the MLP sub-circuit pruning at fractions of 0.2 and above (up to 0.01; every value up to a fraction of 0.1 is exact).
- **Retraced trees.** The stored results were computed from the trees of the paper's bundles. A tree retraced on another machine agrees with them to float noise.

The caches in `data/cache/appendix/` (refits, projections, the two CNN trees, the ImageNet tree) are found by file name only. Delete the folder when a tree they were computed from changes, for example after retracing on another machine; otherwise a script pairs the new tree with fits of the old one.
