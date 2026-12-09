# Backward Factor Tracing (BFT)

Code for the paper **"Discovering Circuits by Factorizing Weight–Activation Products"** by Johannes Bertram and Luciano Dyballa (AAAI 2027). **[Paper on arXiv](https://arxiv.org/abs/2612.13196)**

**[Project page](https://johannesbertram.github.io/Backward-Factor-Tracing/)**: an interactive walkthrough of the method and an explorer of the circuits of all five models.

![Overview of Backward Factor Tracing: a neuron's input arbor, the factorization and backward tracing step, and the resulting factor tree](figures/BFT_overview.png)

BFT decomposes a trained network into a tree of circuits that are read from its connections. **(a)** A unit can reach the same activation through different connections; the *arbor* of a stimulus, its weight–activation products before they are summed, keeps them apart. **(b)** At each layer BFT factorizes the arbors of all stimuli with NMF into stimulus factors and connection factors, and traces each factor one layer back by reweighting the stimuli with their loading on it. **(c)** The result is a tree of factors from the output to the input.

## Installation

```bash
git clone https://github.com/JohannesBertram/Backward-Factor-Tracing.git
cd Backward-Factor-Tracing
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Python 3.11 or newer and PyTorch 2.1 or newer; a GPU helps for the larger models but is not required. `requirements.txt` holds lower bounds, `requirements-lock.txt` the exact versions the results were checked with (`pip install -r requirements-lock.txt`).

## Using the library

```python
from src import bft, truncate_tree, extract_fingerprint_matrix, project_onto_bft

# model: a torch module built from Linear, Conv2d and MultiheadAttention layers
# loader: a DataLoader of (stimulus, label) batches
tree = bft(model, loader, k_max=5, n_branches=2)

root = tree.root                 # BFTNode of the output layer
root.img_factors                 # (N, K) loading of each stimulus on each factor
root.connection_factors          # (n_out * n_in, K) each factor in arbor space
root.children                    # nodes one layer toward the input, one per traced factor

# the fingerprint of a stimulus: its loadings on the tree's top two levels
slice2 = truncate_tree(tree, depth=2)
F = extract_fingerprint_matrix(slice2, range(len(tree.targets)))      # (N, D)

# new stimuli are projected onto the fixed factors, nothing is refitted
F_new = project_onto_bft(slice2, model, other_loader)
```

`bft(model, loader)` is `collect(model, loader)` followed by `trace(acts)`; call the two yourself to select stimuli in between. The arguments of `trace` (rank bounds, branching, the stimulus threshold τ, weighting, the factorization) are described in its docstring in `src/core/trace.py`. Further analyses: `validate_tree` and `run_validation` (reconstruction, round trip, stability), `separability_evaluate` and `weight_term_control`, `ablation_sweep` and `run_pruning` (pruning by BFT importance), `select_ranks` (held-out rank selection), `build_scaffold_edges` (a circuit as weighted edges through the network).

## Code and paper

The comments and docstrings in the code name the part of the paper each step implements, by the numbering of the extended version (main text and appendix): sections (`Sec. 2.3`), equations (`Eq. 4`), lines of Algorithm 1 (`Alg. 1, line 7`), appendix sections (`App. B.1`), figures and tables. The method itself is in `src/core/`: `trace.py` follows Algorithm 1, `arbors.py` builds the arbor matrices (Sec. 2.1, App. B.1, B.6, B.7), `factorize.py` holds the NMF and the rank selection (Sec. 2.2, App. B.3). Options and defaults that the paper does not use are marked as such where they are defined.

## Reproducing the paper

```bash
python scripts/run_experiment.py mlp_even_odd    # or mlp_digit, cnn_cifar, vit_mnist, imagenet_cnn, all
PYTHONPATH=. python figures/render.py            # redraw every figure from the committed plot data
```

The plot data of every figure (`figures/figdata/`) and the trained models (`data/models/`) are part of the repository, so the figures can be redrawn without running an experiment. [`scripts/README.md`](scripts/README.md) describes the experiments, their stages, data and cost, and the figures; [`scripts/appendix/README.md`](scripts/appendix/README.md) the additional experiments of the appendix.

## Reproducibility

The committed plot data and the stored results in `logs/results/` are the results in the paper. NMF is seeded, so a rerun on one machine gives the same trees; between machines the results differ at the level of float noise. The details, and the few places where a rerun differs beyond float noise, are in [`scripts/README.md`](scripts/README.md#reproducibility).

## Layout

```
src/            the library: core/ (the method), analysis/, export/, io/, pipeline/ (the experiment runner)
scripts/        run_experiment.py, the appendix experiments, bundle builders
figures/        the figure code, the plot data (figdata/) and the PDFs (paper/, appendix/)
data/models/    the trained checkpoints
logs/results/   stored results of the validation suite and the appendix experiments
docs/           the project page (see docs/README.md)
tests/          pytest suite: pytest -q -m "not slow" for the quick subset
```

## Citation

```bibtex
@inproceedings{bertram2027discovering,
  title     = {Discovering Circuits by Factorizing Weight--Activation Products},
  author    = {Bertram, Johannes and Dyballa, Luciano},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`.
