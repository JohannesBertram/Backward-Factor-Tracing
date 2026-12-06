"""The 40x20 MLP on all ten MNIST digits."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from torchvision.transforms import ToTensor

from ...analysis.fingerprints import extract_fingerprint_matrix
from ...analysis.projection import project_onto_bft, project_stimuli_onto_tree
from ...analysis.scaffold import (
    build_scaffold_edges,
    scaffold_layer_sizes_from_edges,
    scaffold_loading_from_edges,
)
from ...analysis.separability import pool_activations
from ...export import figexport
from ...export.figstats import unit
from ...io.checkpoint import load_experiment, save_experiment
from ...io.models import SimpleMLP
from ...io.training import train_epoch
from ..experiment import DATA_DIR, MODEL_ROOT, Experiment, register
from .common import fingerprint_dims, loaders_from_config, model_predictions

EXP_BASE = "mnist_digit_mlp_40_20"
N_EPOCHS = 30
N_CLASSES = 10
IMAGE_SIDE = 28
N_SHOW = 3  # L1 factors shown per circuit
N_FAR_OOD = 500
FAR_LABEL = {
    "gaussian_noise": "noise",
    "uniform_gray": "gray",
    "checkerboard": "checker",
    "inverted_test": "inverted",
}
FM_SHORT = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot",
]

BASE_CONFIG = {
    "arch": "SimpleMLP",
    "arch_kwargs": {"input_dim": 784, "hidden_dims": [40, 20], "output_dim": 10},
    "dataset": "MNIST",
    "dataset_kwargs": {"root": "../data/", "batch_size": 64},
    "label_transform": "identity",
    "analysis_layer_indices": [2, 4, 6],
    "n_per_class": 1000,
    "input_side": 28,
}

# The published circuit tree (the held-out rank selection, see the rank_check stage).
# Paper: Table 1 (App. C.4): k_max, B and tau of this model, in forward layer order; k_max
# selected by the held-out rank sweep and the structural constraints of App. C.5.
K_TRACE = [10, 11, 14]
B_CIRC = [1, 2, 14]
STIM_THRESHOLD = 0.7
TRACE = dict(
    k_max=K_TRACE,
    n_branches=B_CIRC,
    stimulus_threshold=STIM_THRESHOLD,
    weighting="img_selectivity",
    factorization_params={"n_jobs": 3},
)
# App. C.7 (Causal reconstruction). The paper's rule: a non-root node is evaluated on its 2000
# stimuli with the largest incoming weight, without a weight floor (with fewer stimuli the
# reconstruction is a noisy estimate).
VALIDATE = dict(top_m=2000, sw_floor=0.0)


# ── model and data ────────────────────────────────────────────────────────────


def exp_dir(seed):
    return MODEL_ROOT / f"{EXP_BASE}_seed{seed}"


def load_model(seed, device):
    """The trained MLP of a seed; trained with the recipe below when no checkpoint exists."""
    if (exp_dir(seed) / "weights.pt").exists():
        model, _ = load_experiment(exp_dir(seed), device)
        return model
    return train(seed, device)


def train(seed, device):
    """Train the MLP for 30 epochs with Adam (lr 3e-3, cosine schedule) on the digits; save it."""
    train_loader, _ = loaders_from_config(BASE_CONFIG)
    torch.manual_seed(seed)
    model = SimpleMLP(**BASE_CONFIG["arch_kwargs"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)
    criterion = nn.CrossEntropyLoss()
    for _ in range(N_EPOCHS):
        train_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
    description = f"SimpleMLP 784->40->20->10 on MNIST digit classification, seed {seed}"
    save_experiment(model, dict(BASE_CONFIG, description=description), exp_dir(seed))
    model.eval()
    return model


def load_data(ctx):
    """The MNIST test loader the tree is traced on and pruning is evaluated on."""
    model = ctx["model"]
    _, test_loader = loaders_from_config(BASE_CONFIG)
    layer_sizes = [model.layers[li].out_features for li in model.linear_layer_indices()]
    return SimpleNamespace(
        trace_loader=test_loader,
        eval_loader=test_loader,
        layer_sizes=layer_sizes,
    )


def labels_fine(ctx):
    """(N,) fine labels of the traced stimuli: the digit, which is also the task label here."""
    return ctx["acts"].targets


# ── circuits bundle (was section 3) ───────────────────────────────────────────


def digit_profile(node, k, targets):
    """Share of factor k's mean stimulus loading contributed by each digit."""
    col = node.img_factors[:, k]
    m = np.array([col[targets == d].mean() for d in range(N_CLASSES)])
    return m / (m.sum() + 1e-12)


def digit_profiles(node, targets):
    """(K, 10): digit_profile of every factor of a node."""
    return np.stack([digit_profile(node, k, targets) for k in range(node.img_factors.shape[1])])


def pixel_arbors(node):
    """(K, 28, 28): pixel-space arbor of every factor of an input-layer node."""
    n_out, n_in = node.weight.shape
    F = node.connection_factors
    return np.stack(
        [
            F[:, k].reshape(n_out, n_in).sum(0).reshape(IMAGE_SIDE, IMAGE_SIDE)
            for k in range(F.shape[1])
        ]
    )


def weighted_avg_stimuli(node, flat_images):
    """(K, 28, 28): the stimulus average each factor's loadings define."""
    W = node.img_factors
    avg = [
        (W[:, k, None] * flat_images).sum(0) / (W[:, k].sum() + 1e-12) for k in range(W.shape[1])
    ]
    return np.stack(avg).reshape(-1, IMAGE_SIDE, IMAGE_SIDE)


def class_circuit(child, root, targets, flat_images, n_l1_units):
    """Everything the figures draw of one circuit: a root factor traced to the input layer.

    Parameters
    ----------
    child : BFTNode, the layer-2 node below one root factor
    root : BFTNode, the output-layer node
    targets : array of int, shape (N,), digit of every traced stimulus
    flat_images : array, shape (N, 784), the traced stimuli
    n_l1_units : int, number of units of the first hidden layer

    Returns
    -------
    dict with the root factor k, its digit profile, the input-layer node's factors (lambdas,
    digit profiles, pixel arbors, weighted-average stimuli), the scaffold of the chain and
    its loading on the first hidden layer's units (support).
    """
    # 1. the chain below the root factor: always the first child, down to the input layer
    leaf = child.children[0]
    while leaf.children:
        leaf = leaf.children[0]
    ci = int(child.path[0])
    chain = list(reversed([root, child, leaf]))  # L1-first

    # 2. the scaffold of the chain and the digit profiles at both ends
    E, negE = build_scaffold_edges(chain[1:], fi="path", fi_seed=chain[0], top_pct=0.05)
    prof = digit_profile(root, ci, targets)
    l1_profiles = digit_profiles(leaf, targets)
    return dict(
        k=ci,
        profile=prof,
        pooled=[int(d) for d in np.argsort(prof)[::-1] if prof[d] >= 0.15],
        l1_lam=leaf.lambdas / leaf.lambdas.sum(),
        l1_profiles=l1_profiles,
        l1_pur=l1_profiles.max(1),
        l1_arbors=pixel_arbors(leaf),
        l1_wavg=weighted_avg_stimuli(leaf, flat_images),
        scaffold=dict(
            edges=E,
            neg_edges=negE,
            loading=scaffold_loading_from_edges(E),
            layer_sizes=scaffold_layer_sizes_from_edges(E),
        ),
        support=np.asarray(scaffold_loading_from_edges(E)[:n_l1_units], float),
    )


def export_circuits(ctx):
    """The circuits bundle: one circuit per output-layer factor and the whole trace as a superset."""
    tree, acts, data = ctx["tree"], ctx["acts"], ctx["data"]
    all_targets, all_images = acts.targets, acts.images
    root = tree.root
    layer_sizes = data.layer_sizes

    # 1. circuits: one per output-layer factor, traced to the input layer
    flat = all_images.reshape(len(all_images), -1)
    circuits = []
    for child in root.children:
        circuits.append(class_circuit(child, root, all_targets, flat, layer_sizes[0]))

    # 2. digit purity at the output layer, and each circuit's share of the L1 units
    root_pur = np.array([c["profile"].max() for c in circuits])
    Sup = np.stack([c["support"] for c in circuits])
    Sup = Sup / (Sup.sum(1, keepdims=True) + 1e-12)

    # 3. the whole trace, a stimulus subsample and a few real images, so panels can be
    #    redesigned without tracing again
    stim = figexport.subsample_by_class(all_targets, range(N_CLASSES), 200, seed=0)
    nodes = figexport.export_tree(
        root,
        labels=all_targets,
        classes=range(N_CLASSES),
        images=all_images,
        stim_idx=stim,
        max_matrix=50_000,
    )
    return dict(
        n_digits=N_CLASSES,
        n_show=N_SHOW,
        layer_sizes=layer_sizes,
        root_lam=root.lambdas / root.lambdas.sum(),
        support=Sup,
        root_pur=root_pur,
        circuits=circuits,
        stim_labels=all_targets.astype(int),
        images=figexport.stimulus_pool(all_images, nodes, max_side=28),
        meta=figexport.trace_meta(
            tree,
            k_max=K_TRACE,
            n_branches=B_CIRC,
            stimulus_threshold=STIM_THRESHOLD,
            classes=list(range(N_CLASSES)),
        ),
        nodes=nodes,
        stimuli=figexport.example_stimuli(
            all_images, all_targets, range(N_CLASSES), per_class=8, max_side=28
        ),
    )


# ── fingerprints of ID and OOD stimuli (was section 4) ────────────────────────


def far_ood_images(id_images):
    """The four synthetic far-OOD stimulus sets, each (N_FAR_OOD, 1, 28, 28) in [0, 1]."""
    rng = np.random.default_rng(99)
    shape = (N_FAR_OOD, 1, IMAGE_SIDE, IMAGE_SIDE)
    checker = (np.indices((IMAGE_SIDE, IMAGE_SIDE)).sum(0) % 2).astype(np.float32)
    return {
        "gaussian_noise": np.clip(rng.normal(0.5, 0.25, shape).astype(np.float32), 0, 1),
        "uniform_gray": np.full(shape, 0.5, dtype=np.float32),
        "checkerboard": np.broadcast_to(checker, shape).copy().astype(np.float32),
        "inverted_test": np.clip(1.0 - id_images[:N_FAR_OOD], 0, 1).astype(np.float32),
    }


def fingerprints(ctx):
    """Project a test subsample (round trip), Fashion-MNIST and the far-OOD sets onto the tree.

    Returns
    -------
    dict with roundtrip (projected root of the subsample), rt_sub (its (500,) positions among
    the traced stimuli), near (Fashion-MNIST projected, a BFTResult with images and targets),
    near_preds ((10000,) class the model predicts on Fashion-MNIST) and far (name -> projected
    BFTResult of each synthetic set).
    """
    tree_fp, acts, model = ctx["tree_fp"], ctx["acts"], ctx["model"]
    layer_inputs = [rec.input for rec in acts.layers]
    n_samples = acts.n

    # 1. round trip: project a subsample of the traced stimuli back onto the fixed factors
    n_rt = min(500, n_samples)
    rng_rt = np.random.default_rng(0)
    rt_sub = rng_rt.choice(n_samples, n_rt, replace=False)
    rt_inputs = [x[rt_sub] for x in layer_inputs]
    projected_rt = project_stimuli_onto_tree(tree_fp, rt_inputs)

    # 2. near OOD: Fashion-MNIST, and what the network itself predicts on it
    fmnist_test = datasets.FashionMNIST(
        str(DATA_DIR) + "/", train=False, download=True, transform=ToTensor()
    )
    fmnist_loader = DataLoader(fmnist_test, batch_size=128, shuffle=False)
    near = project_onto_bft(tree_fp, model, fmnist_loader, device=ctx.device)
    near_preds = model_predictions(model, near.images, ctx.device, batch_size=128)
    print(f"  near OOD (Fashion-MNIST) samples: {len(near.images)}")

    # 3. far OOD: synthetic images
    far = {}
    for name, imgs in far_ood_images(acts.images).items():
        ds = TensorDataset(torch.from_numpy(imgs), torch.zeros(len(imgs), dtype=torch.long))
        loader = DataLoader(ds, batch_size=128, shuffle=False)
        far[name] = project_onto_bft(tree_fp, model, loader, only_correct=False, device=ctx.device)
        print(f"  {name:20s} n={len(imgs)}")
    return dict(roundtrip=projected_rt, rt_sub=rt_sub, near=near, near_preds=near_preds, far=far)


# ── fingerprints bundle (was section 5) ───────────────────────────────────────


def column_blocks(dims):
    """Fingerprint columns grouped by circuit: each root factor, then the dims of its branch.

    Parameters
    ----------
    dims : array of int, shape (D, 3), (layer_idx, root branch, factor) of every dimension

    Returns
    -------
    list of lists of int, one block of column indices per root factor.
    """
    top = dims[:, 0].max()
    blocks = []
    for r in np.where(dims[:, 0] == top)[0]:
        below = [i for i in range(len(dims)) if dims[i, 0] != top and dims[i, 1] == dims[r, 2]]
        blocks.append([int(r)] + below)
    return blocks


def class_shares(assigned, labels):
    """(10, 10): row c is the distribution of the assigned digit over the stimuli of class c."""
    return np.stack(
        [
            np.bincount(assigned[labels == c], minlength=N_CLASSES) / (labels == c).sum()
            for c in range(N_CLASSES)
        ]
    )


def centroid_cos(Fm):
    """Cosine of every fingerprint to its own condition's mean fingerprint."""
    U = unit(Fm)
    c = U.mean(0)
    return U @ (c / (np.linalg.norm(c) + 1e-12))


def export_fingerprints(ctx):
    """The fingerprints bundle: fingerprints of ID, Fashion-MNIST and far-OOD stimuli, statistics."""
    tree_fp, acts, proj = ctx["tree_fp"], ctx["acts"], ctx["projections"]
    all_targets = acts.targets
    layer_inputs = [rec.input for rec in acts.layers]
    near, far, rt_sub = proj["near"], proj["far"], proj["rt_sub"]
    ood_targets, ood_preds = near.targets, proj["near_preds"]
    n_samples, n_ood = acts.n, len(near.images)
    classes = range(N_CLASSES)

    # 1. fingerprints of every condition on the tree's factors, and the round-trip agreement
    F = extract_fingerprint_matrix(tree_fp, np.arange(n_samples))
    F_ood = extract_fingerprint_matrix(near, np.arange(n_ood))
    F_far = {}
    for name, d in far.items():
        F_far[name] = extract_fingerprint_matrix(d, np.arange(len(d.images)))
    F_orig_rt = extract_fingerprint_matrix(tree_fp, rt_sub)
    F_rt = extract_fingerprint_matrix(proj["roundtrip"], np.arange(len(rt_sub)))
    rt_sims = 1.0 - paired_cosine_distances(F_orig_rt, F_rt)

    # 2. the fingerprint columns grouped by circuit
    blocks = column_blocks(fingerprint_dims(tree_fp))
    col_order = [c for b in blocks for c in b]
    blk_edge = np.cumsum([len(b) for b in blocks])[:-1]

    # 3. what the fingerprint says against what the network says, on Fashion-MNIST
    cent = unit(np.stack([F[all_targets == c].mean(0) for c in classes]))
    near_ood = (unit(F_ood) @ cent.T).argmax(1)  # nearest ID-digit fingerprint
    p_model = class_shares(ood_preds, ood_targets)
    p_fprint = class_shares(near_ood, ood_targets)
    r_ood = np.corrcoef(p_model.ravel(), p_fprint.ravel())[0, 1]
    agree = (near_ood == ood_preds).mean()

    # 4. how tightly each condition's fingerprints cluster
    cond = [
        dict(label="ID test", values=centroid_cos(F), color_key="id_data"),
        dict(label="Fashion-MNIST", values=centroid_cos(F_ood), color_key="near_ood"),
    ]
    for name in far:
        cond.append(
            dict(label=FAR_LABEL[name], values=centroid_cos(F_far[name]), color_key="far_ood")
        )
    sil = silhouette_score(unit(F), all_targets, metric="cosine")
    print(f"  fingerprint dim {F.shape[1]}  digit silhouette {sil:.3f}", end=" ")
    print(f"| Fashion-MNIST r={r_ood:.3f} agreement={agree:.3f}")

    # 5. the stimulus sample the similarity matrix is drawn from
    per = 40
    rng_v = np.random.default_rng(1)
    sel = np.concatenate(
        [rng_v.choice(np.where(all_targets == c)[0], per, replace=False) for c in classes]
    )

    # 6. condition means and their grouping
    rows = [
        dict(label=str(c), mean=F[all_targets == c].mean(0), color_key="id_data") for c in classes
    ]
    rows.append(dict(label="Fashion-MNIST", mean=F_ood.mean(0), color_key="near_ood"))
    for name in far:
        rows.append(dict(label=FAR_LABEL[name], mean=F_far[name].mean(0), color_key="far_ood"))
    group = [
        dict(label="digits", start=0, stop=N_CLASSES),
        dict(label="OOD", start=N_CLASSES, stop=len(rows)),
    ]

    # 7. digit-likeness: largest cosine to a digit's mean fingerprint
    like_sets = [("ID test", F, "id_data"), ("Fashion-MNIST", F_ood, "near_ood")]
    like_sets += [(FAR_LABEL[name], F_far[name], "far_ood") for name in far]
    like = [
        dict(label=lab, values=(unit(X) @ cent.T).max(1), color_key=ck) for lab, X, ck in like_sets
    ]

    # 8. digit separability of the fingerprint against activation controls
    reps = [
        ("BFT\nfingerprint", unit(F), F.shape[1], "ours"),
        (r"$L_2$ act.", layer_inputs[1], layer_inputs[1].shape[1], "0.55"),
        (r"$L_3$ act.", layer_inputs[2], layer_inputs[2].shape[1], "0.55"),
        (
            "all act.",
            np.concatenate(layer_inputs, axis=1),
            sum(li.shape[1] for li in layer_inputs),
            "0.55",
        ),
        ("pixels", layer_inputs[0], layer_inputs[0].shape[1], "0.55"),
    ]
    sep = []
    for lab, X, dim, ck in reps:
        sil_rep = silhouette_score(X, all_targets, metric="cosine")
        knn = cross_val_score(KNeighborsClassifier(5, metric="cosine"), X, all_targets, cv=5).mean()
        sep.append(dict(label=lab, silhouette=sil_rep, knn=knn, dim=dim, color_key=ck))

    # 9. the fingerprint matrices for the superset: every traced stimulus (the statistics read
    #    them, so they are computed on the population the validation uses), near-OOD subsampled
    fp_sub = np.arange(len(all_targets))
    ood_sub = figexport.subsample_by_class(ood_targets, classes, 100, seed=0)

    # 10. blocks of ID digits and Fashion-MNIST classes, cross-compared; the order of these
    #     draws from rng_blk is part of the result
    n_block = 30
    rng_blk = np.random.default_rng(2)
    block_fp, block_labels, block_color_keys = [], [], []
    for c in classes:
        idx = rng_blk.choice(np.where(all_targets == c)[0], n_block, replace=False)
        block_fp.append(F[idx])
        block_labels.append(str(c))
        block_color_keys.append("id_data")
    for c in classes:
        idx = rng_blk.choice(np.where(ood_targets == c)[0], n_block, replace=False)
        block_fp.append(F_ood[idx])
        block_labels.append(FM_SHORT[c])
        block_color_keys.append("near_ood")

    # 11. the activation baseline on the same stimuli, row-aligned with the fingerprint
    act_reps = [
        {"label": "$L_2$ act.", "X": pool_activations(layer_inputs[1]).astype(np.float32)},
        {"label": "$L_3$ act.", "X": pool_activations(layer_inputs[2]).astype(np.float32)},
    ]
    for rep in act_reps:
        rep["dim"] = int(rep["X"].shape[1])
    act = {
        "reps": act_reps,
        "aligned": 1,
        "index": np.arange(len(all_targets)),
        "labels": np.asarray(all_targets),
    }

    return dict(
        n_classes=N_CLASSES,
        n_factors=F.shape[1],
        col_order=col_order,
        blk_edge=blk_edge,
        block_sizes=[len(b) for b in blocks],
        fp_mean_by_digit=np.stack([F[all_targets == c].mean(0) for c in classes]),
        fp_sel=F[sel],
        sel_per_digit=per,
        sil=sil,
        r_ood=r_ood,
        agree=agree,
        p_model=p_model,
        p_fprint=p_fprint,
        cond=cond,
        rows=rows,
        group=group,
        like=like,
        sep=sep,
        rt_sims=rt_sims,
        n_block=n_block,
        block_fp=np.concatenate(block_fp),
        block_labels=block_labels,
        block_color_keys=block_color_keys,
        # superset: the fingerprint matrices themselves (all traced stimuli) and every OOD
        # condition
        fp=dict(
            id=F[fp_sub].astype(np.float32),
            id_targets=all_targets[fp_sub],
            id_index=fp_sub,
            ood=F_ood[ood_sub].astype(np.float32),
            ood_targets=ood_targets[ood_sub],
            ood_preds=ood_preds[ood_sub],
            ood_index=ood_sub,
            far=[
                dict(label=FAR_LABEL[name], F=F_far[name][:300].astype(np.float32)) for name in far
            ],
        ),
        act=act,
    )


EXPERIMENT = register(
    Experiment(
        name="mlp_digit",
        tag="nb02",
        n_classes=N_CLASSES,
        trace=TRACE,
        # App. C.5: sweep ceiling k_cap 16, output rank floored at n_classes + 4;
        # App. C.7: 5 stability seeds
        analysis=dict(k_cap=16, last_extra=4, stab_seeds=5),
        load_model=load_model,
        load_data=load_data,
        export_circuits=export_circuits,
        export_fingerprints=export_fingerprints,
        fingerprints=fingerprints,
        labels_fine=labels_fine,
        validate=VALIDATE,
        pruning=dict(fractions=(0.02, 0.05, 0.1, 0.2), n_random=5, seeds=(0,)),
    )
)
