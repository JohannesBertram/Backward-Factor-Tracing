"""An experiment definition: everything that is specific to one model.

The stages (stages.py) hold what the experiments share; a definition under setups/ holds one
model's configuration and the few functions that are its own.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data"
MODEL_ROOT = DATA_DIR / "models"


def output_root():
    """Where results are written: $BFT_OUTPUT_DIR when set (check runs), else the repo."""
    out = os.environ.get("BFT_OUTPUT_DIR")
    return Path(out) if out else REPO


def validation_dir():
    """Folder of the validation results JSONs."""
    return output_root() / "logs" / "results"


def pruning_dir():
    """Folder of the pruning results JSONs."""
    return output_root() / "data" / "results"


# Bundle names per experiment (the names of the original analysis notebooks, nb01 to nb14).
BUNDLE_NAMES = {
    "mlp_even_odd": dict(
        circuits="nb01_circuits",
        fingerprints="nb01_fingerprints",
        validation="nb09_mlp_even_odd_validation",
        pruning="nb13_pruning_mlp_even_odd",
    ),
    "mlp_digit": dict(
        circuits="nb02_circuits",
        fingerprints="nb02_fingerprints",
        validation="nb09_mlp_digit_validation",
        pruning="nb14_pruning_mlp_digit",
    ),
    "cnn_cifar": dict(
        circuits="nb03_circuits",
        fingerprints="nb03_fingerprints",
        validation="nb09_cnn_cifar_validation",
        pruning="nb14_pruning_cnn_cifar",
    ),
    "vit_mnist": dict(
        circuits="nb04_circuits",
        fingerprints="nb04_fingerprints",
        validation="nb09_vit_mnist_validation",
    ),
    "imagenet_cnn": dict(
        circuits="nb05_circuits",
        fingerprints="nb05_fingerprints",
        validation="nb09_imagenet_cnn_validation",
        pruning="nb14_pruning_imagenet_cnn",
    ),
}

EXPERIMENTS = {}


@dataclass
class Experiment:
    """One model's configuration and model-specific functions.

    Fields
    ------
    name : str, prefixes the results and names the validation bundle
    tag : str, prefix of the cache files
    n_classes : int, number of task classes
    trace : dict, the arguments of trace()
    analysis : dict with k_cap, last_extra (rank check) and stab_seeds (validation)
    load_model : callable(seed, device) -> model; trains with its own recipe when the
        checkpoint is missing
    load_data : callable(ctx) -> namespace with at least trace_loader and eval_loader
    export_circuits, export_fingerprints : callable(ctx) -> dict, the bundle contents
    fingerprints : callable(ctx) -> dict, the projections of the ID and OOD stimuli onto the
        fingerprint tree that export_fingerprints reads
    layers, label_transform, token, only_correct : passed to collect()
    select : callable(acts) -> index array, or None; stimulus selection after collection
    labels_task, labels_fine : callable(ctx) -> (N,) labels of the kept stimuli; default the
        collected targets and raw labels
    validate : dict or None, the arguments of validate_tree(), None to skip it
    pruning : dict or None with fractions, n_random, seeds and optionally eval_loader,
        label_transform, pred_transform (callables of ctx); None skips pruning
    skip_pruning : str, why pruning is skipped
    """

    name: str
    tag: str
    n_classes: int
    trace: dict
    analysis: dict
    load_model: Callable
    load_data: Callable
    export_circuits: Callable
    export_fingerprints: Callable
    fingerprints: Callable
    layers: object = None
    label_transform: Optional[Callable] = None
    token: int = 0
    only_correct: bool = True
    select: Optional[Callable] = None
    labels_task: Optional[Callable] = None
    labels_fine: Optional[Callable] = None
    validate: Optional[dict] = None
    pruning: Optional[dict] = None
    skip_pruning: str = ""


def register(exp):
    """Add an experiment definition to the registry under its name."""
    EXPERIMENTS[exp.name] = exp
    return exp


@dataclass
class Context:
    """What the stages of one run share: the definition, the run settings and the artifacts.

    Fields
    ------
    exp : Experiment
    seed : int, the model seed that is traced
    device : torch device
    force : set of stage names whose cache is recomputed
    artifacts : dict, named results of the stages run so far (model, data, acts, tree, ...)
    written : list of bundle names written in this run
    """

    exp: Experiment
    seed: int = 0
    device: object = None
    force: set = field(default_factory=set)
    artifacts: dict = field(default_factory=dict)
    written: list = field(default_factory=list)

    def __getitem__(self, name):
        """An artifact by name; made by its stage when it is not there yet."""
        if name not in self.artifacts:
            from .stages import make

            make(self, name)
        return self.artifacts[name]

    def __setitem__(self, name, value):
        self.artifacts[name] = value
