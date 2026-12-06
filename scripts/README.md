# Reproducing the paper

How to run the experiments, redraw the figures, and what a rerun reproduces. The additional experiments of the appendix have their own page, [`appendix/README.md`](appendix/README.md). All commands run from the repository root.

## The experiments

| name | model | data | traced stimuli |
|---|---|---|---|
| `mlp_even_odd` | MLP 784→8→4→2 | MNIST even/odd on digits 0, 1, 3, 4 | 4,080 |
| `mlp_digit` | MLP 784→40→20→10 | MNIST | 9,652 |
| `cnn_cifar` | SmallCNN (4 conv layers + classifier) | CIFAR-10 | 2,000 |
| `vit_mnist` | TinyViT (one block) | MNIST even/odd | 9,820 |
| `imagenet_cnn` | pretrained SqueezeNet 1.1 | ImageNet, 8 super-categories | 544 |

```bash
python scripts/run_experiment.py mlp_even_odd          # every stage of one experiment
python scripts/run_experiment.py all                   # all five
python scripts/run_experiment.py cnn_cifar --stages model,collect,trace
python scripts/run_experiment.py mlp_digit --from validation --out /tmp/check
```

Stages, in order: `model`, `collect`, `trace`, `export_circuits`, `fingerprints`, `export_fingerprints`, `rank_check`, `validation`, `pruning`, `separability`, `stats`, `figures`. A run writes the experiment's plot-data bundles to `figures/figdata/` and redraws the figures that read them. With `--out DIR` everything is written under `DIR` and the figures are left alone. Trees and analysis results are cached in `data/cache/`; `--no-cache` or `--force <stage>` recompute. The trace settings of each experiment (rank bounds, branching, τ) are in its definition in `src/pipeline/setups/` and match the settings table of the paper's appendix.

Rough cost on 8 CPU cores: the two MLPs and the ViT take minutes to an hour each, the CNN and the SqueezeNet several hours each (most of it the validation suite); the CNN's fingerprint stage needs about 100 GB of memory.

**Data.** MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100 download into `data/` on first use. ImageNet is not downloaded: put the validation split at `data/val` with the devkit file `data/meta.bin` (the layout `torchvision.datasets.ImageNet` expects, or an `ImageFolder`). The held-out experiment of the appendix also reads training images from `$BFT_IMAGENET_DIR` (default `data/imagenet`).

**Checkpoints.** `data/models/` holds the trained models (five seeds each of the two MLPs, the CNN and the ViT). They are part of the repository. A checkpoint that is missing (another seed) is trained on first use with the recipe in the experiment's definition.

## Figures

Data and drawing are separate: an experiment writes small bundles (`figures/figdata/<name>.npz` + `.json`), and the figure code reads only those, with numpy and matplotlib. The bundles of the paper are committed, so every figure can be redrawn without running an experiment:

```bash
PYTHONPATH=. python figures/render.py            # all figures
PYTHONPATH=. python figures/render.py --list     # names and the bundles each reads
PYTHONPATH=. python figures/render.py fig2_mlp_circuits
```

| figure | name | experiment or script |
|---|---|---|
| MLP circuits | `fig2_mlp_circuits` | `mlp_even_odd` |
| Sub-circuit pruning | `fig5_subcircuits` | `scripts/appendix/` |
| CNN circuits | `fig6_cnn_circuits` | `cnn_cifar` |
| ImageNet circuits | `fig8_imagenet_circuits` | `imagenet_cnn` |
| Appendix: model details | `figA_mlp_details`, `figB_digit_mlp_details`, `figE_cnn_details`, `figN_imagenet_details`, `figG_vit_circuits` | the model's experiment |
| Appendix: fingerprint separability | `fig4_fingerprints_main` | `mlp_even_odd`, `cnn_cifar`, `imagenet_cnn` |
| Appendix: fingerprint structure, OOD | `figfp_structure`, `figfp_ood` | all five |
| Appendix: validation | `figP_validation` | all five |
| Appendix: additional experiments | `figR_links`, `figR_subcircuits`, `figR_baselines_tau`, `figR_imagenet` | `scripts/appendix/` |

The method overview figure (`figures/BFT_overview.pdf`, and as `.png` for the README) was drawn by hand. Captions and the message of every figure are in `figures/FIGURES.md`. `scripts/compute_checklist_stats.py` prints the numbers the text states, from the bundles. `scripts/build_validation_bundles.py` and `scripts/build_appendix_bundle.py` rebuild their bundles from the results stored in `logs/results/`; the pruning bundles were written by the pruning stage itself, and `scripts/build_pruning_bundle.py` re-encodes the results JSON that a pruning run of your own leaves in `logs/results/`.

## Additional experiments (appendix)

The link test between consecutive factorizations, sub-circuit pruning, the pruning baselines, the sensitivity to τ, and the frozen ImageNet tree on held-out images are in `scripts/appendix/`; `scripts/appendix/README.md` lists each command with its inputs, outputs and cost. Their results are stored in `logs/results/appendix/`, and `scripts/build_appendix_bundle.py` turns them into the bundle the `figR_*` figures read.

## Reproducibility

The committed bundles in `figures/figdata/` and the stored results in `logs/results/` are the results in the paper, and every figure is drawn from them. Most were computed in September 2026 on a GPU cluster; the bundles of the two MLPs (all but the even/odd circuits bundle), the fingerprints bundle of the ViT and the digit-MLP results of the appendix experiments were regenerated with this code on CPUs in December 2026. NMF is seeded, so a rerun on one machine gives the same trees; between machines (CPU or GPU, number of BLAS threads) the forward pass differs in the last float32 bit, which NMF turns into differences of the order 1e-4 in the factors. In a few places this flips a near-tie: the order of two stimuli in a top-stimulus list, one image in an accuracy, one round-trip count.

A rerun of this code differs from the committed results beyond float noise in these places, none of which changes a conclusion:

- **Random pruning baseline.** The random baseline of the pruning curves is not seeded, so its curves and the tests against it vary from run to run (the tests stay far below any threshold).
- **Two Wilcoxon p-values of the ImageNet pruning test.** Three of the eight category observations tie exactly. The stored values (0.043 and 0.95) use the normal approximation that older SciPy versions applied in this case; SciPy 1.13 and newer compute the exact test on the five remaining pairs (0.0625 and 0.97). The curves are identical, and the paired t-test of the same comparison (p = 0.014) does not depend on the version.
- **Mirror test on the conv layer** (appendix, sub-circuit pruning of the CNN). For eight of the nine pairs, many held-out images load on neither sub-factor, and which of them fall into the two image groups depends on the sort order of ties on the machine; the group accuracies move by up to 0.03. The classifier-layer variant of the test has no such dependence.

The appendix experiments reproduce their stored results exactly when they start from the stored trees and run with the thread count of the original runs (`OMP_NUM_THREADS=4`); `scripts/appendix/README.md` has the details.

## Tests

```bash
pytest -q -m "not slow"   # the quick subset, a few minutes
pytest -q                 # everything
```

The slow tests load the trained checkpoints and trace the two MLP trees when `data/cache/` does not hold them yet (about 40 minutes on the first run).
