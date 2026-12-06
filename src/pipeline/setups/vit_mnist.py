"""The one-block vision transformer on MNIST even/odd."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from torchvision.transforms import ToTensor

from ...analysis.fingerprints import extract_fingerprint_matrix
from ...analysis.projection import project_stimuli_onto_tree, projection_inputs
from ...core.collect import collect
from ...export import figexport
from ...export.figstats import unit
from ...io.checkpoint import load_experiment, save_experiment
from ...io.data import get_mnist_loaders
from ...io.models import TinyViT
from ...io.training import label_transform_even_odd
from ..experiment import DATA_DIR, MODEL_ROOT, Experiment, register
from .common import fingerprint_dims

EXP_BASE = "mnist_even_odd_vit_tiny"
EMBED_DIM = 32
N_HEADS = 2
FFN_DIM = 64
N_CLASSES = 2
CLASS_NAMES = {0: "even", 1: "odd"}
IMAGE_SIDE = 28
N_EPOCHS = 30
BATCH_SIZE = 64

BASE_CONFIG = {
    "arch": "TinyViT",
    "arch_kwargs": {
        "embed_dim": EMBED_DIM,
        "n_heads": N_HEADS,
        "ffn_dim": FFN_DIM,
        "n_classes": N_CLASSES,
    },
    "dataset": "MNIST",
    "dataset_kwargs": {"root": "../data/", "batch_size": BATCH_SIZE},
    "label_transform": "even_odd",
}

# The traced modules; the attention module gives two records (value and output projection).
LAYERS = ["block.attn", "block.ffn1", "block.ffn2"]
# Record name -> the layer name the bundles carry.
LAYER_LABELS = {
    "block.attn:V": "B0-V",
    "block.attn:O": "B0-O",
    "block.ffn1": "B0-FFN1",
    "block.ffn2": "B0-FFN2",
}

# The published circuit tree, in forward record order [B0-V, B0-O, B0-FFN1, B0-FFN2]
# (the held-out rank selection, see the rank_check stage; k_cap 16).
# Paper: Table 1 (App. C.4).
K_MAX = [7, 10, 7, 10]
N_BRANCHES = [1, 1, 2, 10]
STIM_THRESHOLD = 0.0
TRACE = dict(
    k_max=K_MAX,
    n_branches=N_BRANCHES,
    stimulus_threshold=STIM_THRESHOLD,
    weighting="img_selectivity",
    factorization_params={"n_jobs": 3},
)

N_FMNIST = 2000  # Fashion-MNIST test images that are projected
N_FAR = 500  # images per synthetic far-OOD set
N_FP = 100  # stimuli per OOD condition whose fingerprints are exported


# ── model and data ────────────────────────────────────────────────────────────


def exp_dir(seed):
    return MODEL_ROOT / f"{EXP_BASE}_seed{seed}"


def load_model(seed, device):
    """The trained transformer of a seed; trained with the recipe below when no checkpoint exists."""
    if (exp_dir(seed) / "weights.pt").exists():
        model, _ = load_experiment(exp_dir(seed), device)
        return model
    return train(seed, device)


def train(seed, device):
    """Train the transformer for 30 epochs with Adam (lr 1e-3, cosine schedule) and save it."""
    train_loader, _ = get_mnist_loaders(batch_size=BATCH_SIZE, root=str(DATA_DIR) + "/")
    torch.manual_seed(seed)
    model = TinyViT(**BASE_CONFIG["arch_kwargs"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)
    criterion = nn.NLLLoss()
    for _ in range(N_EPOCHS):
        model.train()
        for imgs, digits in train_loader:
            imgs = imgs.to(device)
            labels = label_transform_even_odd(digits).to(device)
            loss = criterion(model(imgs), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    config = dict(BASE_CONFIG, description=f"TinyViT on MNIST even/odd (seed {seed})")
    save_experiment(model, config, exp_dir(seed))
    model.eval()
    return model


def load_data(ctx):
    """The MNIST test loader the tree is traced on; there is no pruning evaluation set."""
    _, test_loader = get_mnist_loaders(batch_size=BATCH_SIZE, root=str(DATA_DIR) + "/")
    return SimpleNamespace(trace_loader=test_loader, eval_loader=None)


# ── circuits bundle (was section 3) ───────────────────────────────────────────


def relabel(node):
    """Copy of a subtree whose nodes carry the bundle's layer names; the source is not modified.

    Parameters
    ----------
    node : BFTNode with a record name as layer_name

    Returns
    -------
    BFTNode, the same subtree with layer_name mapped through LAYER_LABELS (arrays shared).
    """
    children = [relabel(child) for child in node.children]
    return dataclasses.replace(node, layer_name=LAYER_LABELS[node.layer_name], children=children)


def export_circuits(ctx):
    """The circuits bundle: one circuit per root factor and the whole trace as a superset."""
    tree, acts = ctx["tree"], ctx["acts"]
    images, targets, digits = acts.images, acts.targets, acts.labels_raw
    root = relabel(tree.root)
    classes = list(range(N_CLASSES))  # even / odd
    digit_classes = list(range(10))

    # 1. one circuit per root factor, traced down to the attention layer
    circuits = []
    for child in root.children:
        chain, leaf = [root, child], child
        while leaf.children:
            leaf = leaf.children[0]
            chain.append(leaf)
        k = int(child.path[0])
        circuits.append(
            dict(
                k=k,
                profile=figexport.class_profile(root, targets, classes)[k],
                digit_profile=figexport.class_profile(root, digits, digit_classes)[k],
                layer_names=[str(n.layer_name) for n in reversed(chain)],
                layer_types=[str(n.layer_type) for n in reversed(chain)],
                depth=len(chain),
            )
        )

    # 2. the whole trace, with class profiles for parity and for digit identity; the
    #    per-stimulus arrays are subsampled to 150 stimuli per digit
    stim = figexport.subsample_by_class(digits, digit_classes, 150, seed=0)
    nodes = figexport.export_tree(
        root,
        labels=targets,
        classes=classes,
        images=images,
        img_max_side=28,
        stim_idx=stim,
        max_matrix=30_000,
    )
    for summary, node in zip(nodes, tree.nodes()):  # both breadth-first
        summary["digit_profile"] = figexport.class_profile(node, digits, digit_classes)

    return dict(
        n_classes=N_CLASSES,
        class_names=[str(CLASS_NAMES[c]) for c in classes],
        digits=digit_classes,
        image_side=IMAGE_SIDE,
        stim_labels=targets.astype(int),
        stim_digits=digits.astype(int),
        images=figexport.stimulus_pool(images, nodes, max_side=28),
        meta=figexport.trace_meta(
            tree,
            k_max=K_MAX,
            n_branches=N_BRANCHES,
            stimulus_threshold=STIM_THRESHOLD,
            embed_dim=EMBED_DIM,
            n_heads=N_HEADS,
            ffn_dim=FFN_DIM,
        ),
        circuits=circuits,
        nodes=nodes,
        stimuli=figexport.example_stimuli(images, digits, digit_classes, per_class=8, max_side=28),
    )


# ── fingerprints of ID and OOD stimuli (was section 4) ────────────────────────


def notebook_gaussian():
    """The gaussian far-OOD images, drawn as the notebook drew them from torch's global generator.

    The notebook seeded the global generator with 42 in its first cell. Before this draw the
    generator had been advanced by building the model (load_experiment initializes it before it
    loads the weights) and by starting four DataLoader passes, each of which draws one seed:
    the test accuracy, the collection, the round-trip collection and Fashion-MNIST. Those steps
    are replayed here; the global generator is left in the state it was found in.

    Returns
    -------
    Tensor, shape (N_FAR, 1, 28, 28), values in [0, 1]
    """
    state = torch.get_rng_state()
    torch.default_generator.manual_seed(42)
    TinyViT(**BASE_CONFIG["arch_kwargs"])
    for _ in range(4):
        iter(DataLoader([0]))
    images = torch.clamp(torch.randn(N_FAR, 1, 28, 28) * 0.3 + 0.5, 0, 1)
    torch.set_rng_state(state)
    return images


def far_ood_images(test_dataset):
    """The four synthetic far-OOD stimulus sets.

    Parameters
    ----------
    test_dataset : the MNIST test set; its first N_FAR images are inverted

    Returns
    -------
    dict name -> Tensor, shape (N_FAR, 1, 28, 28)
    """
    checker = np.tile([[0, 1], [1, 0]], (N_FAR, 1, 14, 14)).astype(np.float32)
    return {
        "gaussian": notebook_gaussian(),
        "uniform": torch.zeros(N_FAR, 1, 28, 28) + 0.5,
        "checkerboard": torch.tensor(checker),
        "inverted": 1.0 - torch.stack([test_dataset[i][0] for i in range(N_FAR)]),
    }


def project_ood(tree_fp, model, dataset, device, n_max):
    """Project the first n_max stimuli of a dataset onto the fingerprint tree.

    The stimuli run through the model in the notebook's batches of 64 over the whole dataset
    (the layer inputs depend on the batch a stimulus is in at the last float32 bit), and the
    first n_max are kept afterwards.

    Parameters
    ----------
    tree_fp : BFTResult, the fingerprint tree
    model : TinyViT
    dataset : torch Dataset of (x, y)
    device : torch device
    n_max : int, number of leading stimuli that are projected

    Returns
    -------
    BFTNode, root of the tree with img_factors of the n_max stimuli
    """
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    acts = collect(
        model, loader, layers=LAYERS, only_correct=False, token=0, device=device, check_chain=False
    )
    acts = acts.select(np.arange(n_max))
    return project_stimuli_onto_tree(tree_fp, projection_inputs(acts))


def fingerprints(ctx):
    """Project the test set (round trip), Fashion-MNIST and the far-OOD sets onto the tree.

    Returns
    -------
    dict with roundtrip (projected root of the traced stimuli), near (projected root of the
    first N_FMNIST Fashion-MNIST test images) and far (name -> projected root of each
    synthetic set).
    """
    tree_fp, acts, model = ctx["tree_fp"], ctx["acts"], ctx["model"]

    # 1. round trip: project the traced stimuli back onto the fixed factors
    roundtrip = project_stimuli_onto_tree(tree_fp, projection_inputs(acts))

    # 2. near OOD: Fashion-MNIST
    fmnist = datasets.FashionMNIST(
        str(DATA_DIR) + "/", train=False, download=True, transform=ToTensor()
    )
    near = project_ood(tree_fp, model, fmnist, ctx.device, N_FMNIST)
    print(f"  Fashion-MNIST: {N_FMNIST} stimuli projected")

    # 3. far OOD: synthetic images
    far = {}
    for name, tensor in far_ood_images(ctx["data"].trace_loader.dataset).items():
        dataset = TensorDataset(tensor, torch.zeros(N_FAR, dtype=torch.long))
        far[name] = project_ood(tree_fp, model, dataset, ctx.device, N_FAR)
        print(f"  {name}: {N_FAR} stimuli projected")
    return dict(roundtrip=roundtrip, near=near, far=far)


# ── fingerprints bundle (was section 5) ───────────────────────────────────────


def centroid_cos(Fm):
    """Cosine of every fingerprint to its own condition's mean fingerprint."""
    U = unit(Fm)
    c = U.mean(0)
    return U @ (c / (np.linalg.norm(c) + 1e-12))


def condition_similarity(fp_matrices):
    """Mean pairwise cosine similarity between the fingerprints of every two conditions.

    Parameters
    ----------
    fp_matrices : dict name -> (n, D) fingerprints of one condition

    Returns
    -------
    array, shape (n_conditions, n_conditions), in the order of the dict
    """
    names = list(fp_matrices)
    sim_matrix = np.zeros((len(names), len(names)))
    for i, ci in enumerate(names):
        for j, cj in enumerate(names):
            S = cosine_similarity(fp_matrices[ci], fp_matrices[cj])
            sim_matrix[i, j] = S.mean()
    return sim_matrix


def export_fingerprints(ctx):
    """The fingerprints bundle: fingerprints of ID, Fashion-MNIST and far-OOD stimuli and their statistics."""
    tree_fp, acts, proj = ctx["tree_fp"], ctx["acts"], ctx["projections"]
    targets, digits = acts.targets, acts.labels_raw
    near, far = proj["near"], proj["far"]
    classes = list(range(N_CLASSES))
    digit_classes = list(range(10))

    # 1. round-trip agreement: Pearson r of traced and projected loadings per root factor
    orig_f = tree_fp.root.img_factors
    nnls_f = proj["roundtrip"].img_factors
    corrs = [np.corrcoef(orig_f[:, k], nnls_f[:, k])[0, 1] for k in range(orig_f.shape[1])]

    # 2. fingerprints of every condition on the tree's factors
    F = extract_fingerprint_matrix(tree_fp, np.arange(len(targets)))
    F_fm = extract_fingerprint_matrix(near, np.arange(N_FP))
    F_far = {name: extract_fingerprint_matrix(root, np.arange(N_FP)) for name, root in far.items()}

    # 3. similarity between conditions, on the first N_FP stimuli of each
    fp_matrices = {
        "even (ID)": extract_fingerprint_matrix(tree_fp, np.where(targets == 0)[0][:N_FP]),
        "odd (ID)": extract_fingerprint_matrix(tree_fp, np.where(targets == 1)[0][:N_FP]),
        "FashionMNIST": F_fm,
        **F_far,
    }
    sim_matrix = condition_similarity(fp_matrices)

    # 4. the fingerprint dims in blocks: each root factor followed by its sub-circuit's factors
    dims = fingerprint_dims(tree_fp)
    top = dims[:, 0].max()
    blocks = []
    for r in np.where(dims[:, 0] == top)[0]:
        below = [i for i in range(len(dims)) if dims[i, 0] != top and dims[i, 1] == dims[r, 2]]
        blocks.append([int(r)] + below)

    # 5. how tightly each condition clusters, and its largest cosine to a class mean
    cent = unit(np.stack([F[targets == c].mean(0) for c in classes]))
    sets = [("ID test", F, "id_data"), ("Fashion-MNIST", F_fm, "near_ood")]
    sets += [(name, F_far[name], "far_ood") for name in far]
    cond = [dict(label=lab, values=centroid_cos(X), color_key=ck) for lab, X, ck in sets]
    like = [dict(label=lab, values=(unit(X) @ cent.T).max(1), color_key=ck) for lab, X, ck in sets]

    # 6. the activation baseline on the same stimuli, row-aligned with the fingerprint
    act_reps = [
        {"label": "attn out", "X": np.asarray(acts.layers[1].input, np.float32)},
        {"label": "FFN act.", "X": np.asarray(acts.layers[3].input, np.float32)},
    ]
    for rep in act_reps:
        rep["dim"] = int(rep["X"].shape[1])
    act = {
        "reps": act_reps,
        "aligned": 1,
        "index": np.arange(len(digits)),
        "labels": np.asarray(digits),
    }

    # 7. the ID stimuli whose raw fingerprints are exported: every traced stimulus (the
    #    statistics read them, so they are computed on the population the validation uses)
    sub = np.arange(len(digits))
    return dict(
        n_classes=N_CLASSES,
        n_factors=F.shape[1],
        dims=dims,
        col_order=[c for b in blocks for c in b],
        blk_edge=np.cumsum([len(b) for b in blocks])[:-1],
        block_sizes=[len(b) for b in blocks],
        fp_mean_by_class=np.stack([F[targets == c].mean(0) for c in classes]),
        fp_mean_by_digit=np.stack([F[digits == d].mean(0) for d in digit_classes]),
        cond=cond,
        like=like,
        roundtrip_corrs=np.asarray(corrs, float),
        condition_similarity=dict(
            names=[str(c) for c in fp_matrices], matrix=np.asarray(sim_matrix, np.float32)
        ),
        # superset: the raw fingerprint matrices (all traced stimuli)
        fp=dict(
            id=F[sub].astype(np.float32),
            id_targets=np.asarray(targets)[sub],
            id_digits=np.asarray(digits)[sub],
            id_index=sub,
            fmnist=F_fm.astype(np.float32),
            far=[dict(label=name, F=F_far[name].astype(np.float32)) for name in far],
        ),
        act=act,
    )


EXPERIMENT = register(
    Experiment(
        name="vit_mnist",
        tag="nb04",
        n_classes=N_CLASSES,
        trace=TRACE,
        analysis=dict(k_cap=16, last_extra=2, stab_seeds=5),
        load_model=load_model,
        load_data=load_data,
        export_circuits=export_circuits,
        export_fingerprints=export_fingerprints,
        fingerprints=fingerprints,
        layers=LAYERS,
        label_transform=label_transform_even_odd,
        token=0,
        pruning=None,
        skip_pruning="ViT: pruning not wired (attention arbor); see limitations",
    )
)
