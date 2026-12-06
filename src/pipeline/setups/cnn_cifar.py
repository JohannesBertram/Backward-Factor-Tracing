"""The 4-block CNN on CIFAR-10."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from sklearn.metrics.pairwise import paired_cosine_distances
from torch.utils.data import DataLoader, TensorDataset

from ...analysis.fingerprints import extract_fingerprint_matrix
from ...analysis.projection import project_onto_bft, project_stimuli_onto_tree
from ...analysis.separability import pool_activations
from ...core.collect import collect
from ...export import figexport
from ...export.figstats import unit
from ...io.checkpoint import load_experiment, save_experiment
from ...io.models import SmallCNN
from ..experiment import DATA_DIR, MODEL_ROOT, Experiment, register
from .common import fingerprint_dims, model_predictions

EXP_BASE = "cifar10_cnn"
N_EPOCHS = 150

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
N_CLASSES = 10
CLASSES = list(range(N_CLASSES))
IMAGE_SIDE = 32
N_CHANNELS = 3
N_FAR = 200
FAR_LABEL = {
    "gaussian_noise": "noise",
    "uniform_gray": "gray",
    "checkerboard": "checker",
    "inverted_test": "inverted",
}

BASE_CONFIG = {
    "arch": "SmallCNN",
    "arch_kwargs": {"channels": [32, 64, 128, 256], "n_classes": 10, "global_pool": True},
    "dataset": "CIFAR10",
    "dataset_kwargs": {"root": "../data/", "batch_size": 128},
    "label_transform": "identity",
}

# The published circuit tree (the held-out rank selection, see the rank_check stage).
# Paper: Table 1 (App. C.4): k_max, B and tau of this model, in forward layer order; k_max
# selected by the held-out rank sweep and the structural constraints of App. C.5.
K_MAX = [6, 7, 7, 10, 14]
N_BRANCHES = [1, 1, 1, 3, 14]
POOL_METHOD = "avg"  # never swept
STIM_THRESHOLD = 0.0
N_TOP_PER_CLASS = 200  # traced stimuli per class, the most confident ones (App. C.3, m = 200)
TRACE = dict(
    k_max=K_MAX,
    n_branches=N_BRANCHES,
    conv_pool_method=POOL_METHOD,
    stimulus_threshold=STIM_THRESHOLD,
    weighting="img_selectivity",
    factorization_params={"n_jobs": 3},
)


# ── model and data ────────────────────────────────────────────────────────────


def exp_dir(seed):
    return MODEL_ROOT / f"{EXP_BASE}_seed{seed}"


def test_transform():
    """ToTensor followed by the CIFAR-10 normalization."""
    return T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


def load_model(seed, device):
    """The trained CNN of a seed, in eval mode; trained with the recipe below when missing."""
    if (exp_dir(seed) / "weights.pt").exists():
        model, _ = load_experiment(exp_dir(seed), device)
    else:
        model = train(seed, device)
    model.eval()
    return model


def train(seed, device):
    """Train the CNN for 150 epochs with SGD (lr 0.1, cosine schedule) and save it."""
    normalize = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    train_tf = T.Compose([T.RandomCrop(32, 4), T.RandomHorizontalFlip(), T.ToTensor(), normalize])
    train_ds_aug = torchvision.datasets.CIFAR10(
        str(DATA_DIR), True, download=True, transform=train_tf
    )
    train_loader = DataLoader(train_ds_aug, 128, shuffle=True, num_workers=0, pin_memory=True)

    torch.manual_seed(seed)
    model = SmallCNN(**BASE_CONFIG["arch_kwargs"]).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    crit = nn.CrossEntropyLoss()
    for _ in range(N_EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        sch.step()
    config = dict(BASE_CONFIG, description=f"SmallCNN on CIFAR-10, seed {seed}")
    save_experiment(model, config, exp_dir(seed))
    return model


def load_data(ctx):
    """The CIFAR-10 test loader the tree is traced on and pruning is evaluated on."""
    test_ds = torchvision.datasets.CIFAR10(
        str(DATA_DIR), False, download=True, transform=test_transform()
    )
    test_loader = DataLoader(test_ds, 256, shuffle=False, num_workers=0)
    return SimpleNamespace(trace_loader=test_loader, eval_loader=test_loader)


def confidence_filter(acts, top_k=N_TOP_PER_CLASS, n_classes=N_CLASSES):
    """The top_k most confident stimuli of every class.

    Paper: App. C.3 (Stimulus Populations): the restriction to high-confidence stimuli, the top
    m = 200 correct samples per CIFAR-10 class (S = 2,000), which bounds the size of the arbor.

    Parameters
    ----------
    acts : Activations of N collected stimuli (reads targets and confidences)
    top_k : int, stimuli kept per class
    n_classes : int

    Returns
    -------
    array of int, shape (M,), sorted row indices into acts; M <= top_k * n_classes
    """
    return np.sort(
        np.concatenate(
            [
                np.where(acts.targets == c)[0][
                    np.argsort(acts.confidences[acts.targets == c])[::-1][:top_k]
                ]
                for c in range(n_classes)
            ]
        )
    )


# ── circuits bundle (was section 3) ───────────────────────────────────────────


def spatial_maps(node, model, images, device, n_images=6):
    """Top and bottom stimuli of factor 0 and their channel-weighted activation maps.

    Needs the model, so a figure that shows where a circuit fires can only get this from the
    export.

    Parameters
    ----------
    node : BFTNode of a conv layer
    model : nn.Module, the traced model
    images : array, shape (N, 3, 32, 32), the traced stimuli
    device : torch device
    n_images : int, stimuli per end

    Returns
    -------
    dict with top and bottom, each a dict of index (n_images,) rows of images and maps
    (n_images, H, W) float16, the layer's output weighted by factor 0's share per output
    channel, summed over channels and clipped at zero.
    """
    C_out = node.weight.shape[0]
    ch = np.maximum(node.connection_factors[:, 0].reshape(C_out, -1).sum(1), 0)
    ch = ch / (ch.sum() + 1e-12)
    scores = node.img_factors[:, 0]
    sel = dict(top=np.argsort(scores)[::-1][:n_images], bottom=np.argsort(scores)[:n_images])
    out = {}
    for tag, idx in sel.items():
        store = {}
        mod = dict(model.named_modules())[node.layer_name]
        h = mod.register_forward_hook(lambda m, i, o: store.update(out=o.detach().cpu()))
        with torch.no_grad():
            model(torch.from_numpy(images[idx]).float().to(device))
        h.remove()
        fm = store["out"].numpy()
        # the images live in the bundle's shared pool (gathered via index)
        maps = np.maximum((fm * ch[None, :, None, None]).sum(1), 0)
        out[tag] = dict(index=idx, maps=maps.astype(np.float16))
    return out


def class_circuits(root, targets):
    """One circuit per followed output-layer factor, traced to the input layer.

    Parameters
    ----------
    root : BFTNode, the output-layer node
    targets : array of int, shape (N,), class of every traced stimulus

    Returns
    -------
    list of dict with k (root factor), profile (n_classes,), top_classes (classes with a
    share of at least 0.15, largest first), leaf_layer and depth (nodes on the chain).
    """
    circuits = []
    for child in root.children:
        chain, leaf = [root, child], child
        while leaf.children:
            leaf = leaf.children[0]
            chain.append(leaf)
        prof = figexport.class_profile(root, targets, CLASSES)[int(child.path[0])]
        # no scaffold edges: only the MLP figures draw circuit graphs
        circuits.append(
            dict(
                k=int(child.path[0]),
                profile=prof,
                top_classes=[int(c) for c in np.argsort(prof)[::-1] if prof[c] >= 0.15],
                leaf_layer=str(leaf.layer_name),
                depth=len(chain),
            )
        )
    return circuits


def export_circuits(ctx):
    """The circuits bundle: the class circuits and the whole trace as a superset."""
    tree, acts, model = ctx["tree"], ctx["acts"], ctx["model"]
    images, targets = acts.images, acts.targets
    root = tree.root

    # 1. one circuit per output-layer factor
    circuits = class_circuits(root, targets)

    # 2. the whole trace, with per-stimulus arrays on a class-balanced subsample
    stim = figexport.subsample_by_class(targets, CLASSES, 100, seed=0)
    nodes = figexport.export_tree(
        root,
        labels=targets,
        classes=CLASSES,
        images=images,
        stim_idx=stim,
        img_max_side=32,
        max_matrix=30_000,
        img_mean=CIFAR10_MEAN,
        img_std=CIFAR10_STD,
    )

    # 3. what only the model can give: where each conv node's first factor fires
    for d, node in zip(nodes, tree.nodes()):
        if node.layer_type == "conv":
            d["spatial"] = spatial_maps(node, model, images, ctx.device)

    # 4. the shared stimulus pool, including the stimuli of the spatial maps
    extra = [sp["index"] for d in nodes if "spatial" in d for sp in d["spatial"].values()]
    images_pool = figexport.stimulus_pool(
        images, nodes, extra_idx=extra, max_side=32, mean=CIFAR10_MEAN, std=CIFAR10_STD
    )

    return dict(
        n_classes=N_CLASSES,
        class_names=[str(c) for c in CIFAR10_CLASSES],
        image_mean=list(CIFAR10_MEAN),
        image_std=list(CIFAR10_STD),
        stim_labels=targets.astype(int),
        images=images_pool,
        meta=figexport.trace_meta(
            tree,
            k_max=K_MAX,
            n_branches=N_BRANCHES,
            pool_method=POOL_METHOD,
            stimulus_threshold=STIM_THRESHOLD,
        ),
        circuits=circuits,
        nodes=nodes,
        stimuli=figexport.example_stimuli(
            images, targets, CLASSES, per_class=8, max_side=32, mean=CIFAR10_MEAN, std=CIFAR10_STD
        ),
    )


# ── fingerprints of ID and OOD stimuli (was section 4) ────────────────────────


def far_ood_images(id_images):
    """The four synthetic far-OOD stimulus sets.

    Parameters
    ----------
    id_images : array, shape (N, 3, 32, 32), the traced (normalized) stimuli

    Returns
    -------
    dict name -> float32 array, shape (N_FAR, 3, 32, 32). Noise, gray and checkerboard are in
    [0, 1] and are not normalized; inverted_test is the first N_FAR traced stimuli inverted
    in pixel space and normalized again.
    """
    rng_f = np.random.default_rng(99)
    shape = (N_FAR, N_CHANNELS, IMAGE_SIDE, IMAGE_SIDE)
    mn = np.array(CIFAR10_MEAN)[:, None, None]
    st = np.array(CIFAR10_STD)[:, None, None]
    chk3 = (np.indices((IMAGE_SIDE, IMAGE_SIDE)).sum(axis=0) % 2)[None].astype(np.float32)

    orig = id_images[:N_FAR] * st + mn
    inverted = np.clip(1.0 - orig, 0, 1)
    inv_norm = (inverted - mn) / st

    return {
        "gaussian_noise": np.clip(rng_f.normal(0.5, 0.25, shape).astype(np.float32), 0, 1),
        "uniform_gray": np.full(shape, 0.5, dtype=np.float32),
        "checkerboard": np.broadcast_to(chk3, shape).copy().astype(np.float32),
        "inverted_test": inv_norm.astype(np.float32),
    }


def fingerprints(ctx):
    """Project a round-trip sample, the training set, CIFAR-100 and the far-OOD sets onto the tree.

    Returns
    -------
    dict with rt_sub ((200,) rows of the traced stimuli) and roundtrip (their projected root);
    train (namespace: targets, projected_root of the most confident training stimuli); near
    (namespace: projected, the BFTResult of the CIFAR-100 test set, and preds, the model's
    CIFAR-10 predictions on it); far (name -> BFTResult of each synthetic set).
    """
    tree_fp, acts, model = ctx["tree_fp"], ctx["acts"], ctx["model"]
    layer_inputs = [rec.input for rec in acts.layers]

    # 1. round trip: project a sample of the traced stimuli back onto the fixed factors
    n_rt = min(200, acts.n)
    rng_rt = np.random.default_rng(0)
    rt_sub = rng_rt.choice(acts.n, n_rt, replace=False)
    roundtrip = project_stimuli_onto_tree(tree_fp, [x[rt_sub] for x in layer_inputs])

    # 2. ID check: the most confident correctly classified training stimuli
    train_ds_eval = torchvision.datasets.CIFAR10(
        str(DATA_DIR), True, download=True, transform=test_transform()
    )
    train_loader_eval = DataLoader(train_ds_eval, 256, shuffle=False, num_workers=0)
    raw_train = collect(model, train_loader_eval, only_correct=True, device=ctx.device)
    acts_train = raw_train.select(confidence_filter(raw_train, N_TOP_PER_CLASS))
    train = SimpleNamespace(
        targets=acts_train.targets,
        projected_root=project_stimuli_onto_tree(tree_fp, [rec.input for rec in acts_train.layers]),
    )

    # 3. near OOD: the CIFAR-100 test set under the CIFAR-10 normalization
    cifar100_test = torchvision.datasets.CIFAR100(
        str(DATA_DIR), train=False, download=True, transform=test_transform()
    )
    cifar100_loader = DataLoader(cifar100_test, 256, shuffle=False, num_workers=0)
    projected_ood = project_onto_bft(
        tree_fp, model, cifar100_loader, only_correct=False, device=ctx.device
    )
    near = SimpleNamespace(
        projected=projected_ood,
        preds=model_predictions(model, projected_ood.images, ctx.device),
    )

    # 4. far OOD: synthetic images
    far = {}
    for name, imgs in far_ood_images(acts.images).items():
        ds = TensorDataset(torch.from_numpy(imgs), torch.zeros(len(imgs), dtype=torch.long))
        loader = DataLoader(ds, 128, shuffle=False)
        far[name] = project_onto_bft(tree_fp, model, loader, only_correct=False, device=ctx.device)
        print(f"  {name:20s} n={len(imgs)}")
    return dict(rt_sub=rt_sub, roundtrip=roundtrip, train=train, near=near, far=far)


# ── fingerprints bundle (was section 5) ───────────────────────────────────────


def centroid_cos(Fm):
    """Cosine of every fingerprint to its own condition's mean fingerprint."""
    U = unit(Fm)
    c = U.mean(0)
    return U @ (c / (np.linalg.norm(c) + 1e-12))


def export_fingerprints(ctx):
    """The fingerprints bundle: fingerprints of ID, training, CIFAR-100 and far-OOD stimuli."""
    tree_fp, acts, proj = ctx["tree_fp"], ctx["acts"], ctx["projections"]
    all_targets = acts.targets
    n_samples = acts.n
    train, near, far = proj["train"], proj["near"], proj["far"]
    train_targets = train.targets
    ood_targets, ood_preds = near.projected.targets, near.preds
    n_ood = len(near.projected.images)

    # 1. fingerprints of every condition on the tree's factors, and the round-trip agreement
    F = extract_fingerprint_matrix(tree_fp, np.arange(n_samples))
    F_train = extract_fingerprint_matrix(train.projected_root, np.arange(len(train_targets)))
    F_ood = extract_fingerprint_matrix(near.projected, np.arange(n_ood))
    F_far = {}
    for name, d in far.items():
        F_far[name] = extract_fingerprint_matrix(d, np.arange(len(d.images)))
    rt_sub = proj["rt_sub"]
    F_orig_rt = extract_fingerprint_matrix(tree_fp, rt_sub)
    F_rt = extract_fingerprint_matrix(proj["roundtrip"], np.arange(len(rt_sub)))
    rt_sims = 1.0 - paired_cosine_distances(F_orig_rt, F_rt)

    # 2. which fingerprint dim belongs to which (layer, root branch, factor), and the dims
    #    of every root factor's block: the factor itself, then its sub-circuit
    dims = fingerprint_dims(tree_fp)
    top = dims[:, 0].max()
    blocks = [
        [int(r)] + [i for i in range(len(dims)) if dims[i, 0] != top and dims[i, 1] == dims[r, 2]]
        for r in np.where(dims[:, 0] == top)[0]
    ]

    # 3. how tightly each condition clusters, and its largest cosine to a class mean
    cent = unit(np.stack([F[all_targets == c].mean(0) for c in CLASSES]))
    cond = [
        dict(label="ID test", values=centroid_cos(F), color_key="id_data"),
        dict(label="CIFAR-100", values=centroid_cos(F_ood), color_key="near_ood"),
    ]
    for name in far:
        label = FAR_LABEL.get(name, name)
        cond.append(dict(label=label, values=centroid_cos(F_far[name]), color_key="far_ood"))
    like_sets = [("ID test", F, "id_data"), ("CIFAR-100", F_ood, "near_ood")]
    like_sets += [(FAR_LABEL.get(name, name), F_far[name], "far_ood") for name in far]
    like = [
        dict(label=lab, values=(unit(X) @ cent.T).max(1), color_key=ck) for lab, X, ck in like_sets
    ]

    # 4. the stimulus subsamples whose raw fingerprints are exported
    sub = figexport.subsample_by_class(all_targets, CLASSES, 150, seed=0)
    sub_tr = figexport.subsample_by_class(train_targets, CLASSES, 150, seed=0)
    sub_ood = np.arange(min(1500, len(F_ood)))

    # 5. the activation baseline on the same stimuli, row-aligned with the fingerprint
    layer_inputs = [rec.input for rec in acts.layers]
    act_reps = [
        {"label": "conv4 act.", "X": pool_activations(layer_inputs[-2]).astype(np.float32)},
        {"label": "classifier act.", "X": pool_activations(layer_inputs[-1]).astype(np.float32)},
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
        class_names=[str(c) for c in CIFAR10_CLASSES],
        n_factors=F.shape[1],
        dims=dims,
        col_order=[c for b in blocks for c in b],
        blk_edge=np.cumsum([len(b) for b in blocks])[:-1],
        block_sizes=[len(b) for b in blocks],
        fp_mean_by_class=np.stack([F[all_targets == c].mean(0) for c in CLASSES]),
        fp_mean_ood=F_ood.mean(0),
        cond=cond,
        like=like,
        rt_sims=rt_sims,
        fp=dict(
            id=F[sub].astype(np.float32),
            id_targets=all_targets[sub],
            id_index=sub,
            train=F_train[sub_tr].astype(np.float32),
            train_targets=np.asarray(train_targets)[sub_tr],
            ood=F_ood[sub_ood].astype(np.float32),
            ood_targets=np.asarray(ood_targets)[sub_ood],
            ood_preds=np.asarray(ood_preds)[sub_ood],
            far=[
                dict(label=FAR_LABEL.get(name, name), F=F_far[name][:300].astype(np.float32))
                for name in far
            ],
        ),
        act=act,
    )


EXPERIMENT = register(
    Experiment(
        name="cnn_cifar",
        tag="nb03",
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
        select=confidence_filter,
        pruning=dict(fractions=(0.02, 0.05, 0.1, 0.2), n_random=5, seeds=(0,)),
    )
)
