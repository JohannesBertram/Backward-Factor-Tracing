"""The pretrained SqueezeNet 1.1 on eight ImageNet categories (was 05_imagenet_cnn.ipynb).

SqueezeNet's Fire modules have parallel expand branches, so only the sequential spine is traced:
the initial conv, the eight squeeze convs and the classifier conv.
"""

import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from sklearn.metrics.pairwise import paired_cosine_distances
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

from ...analysis.fingerprints import compute_stimulus_similarity, extract_fingerprint_matrix
from ...analysis.projection import project_onto_bft, project_stimuli_onto_tree
from ...export import figexport
from ...export.figstats import unit
from ..experiment import DATA_DIR, Experiment, register
from .common import fingerprint_dims

IMAGENET_DIR = str(DATA_DIR)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_CLASSES = 1000
IMG_SIZE = 224

# The focus categories, each the union of two ImageNet classes.
N_SAMPLES_PER_CATEGORY = 250
CATEGORY_CLASSES = {
    "airplane": [404, 895],
    "ship": [403, 724],
    "car": [609, 751],
    "bicycle": [444, 671],
    "elephant": [101, 385],
    "bear": [294, 297],
    "dog": [151, 251],
    "bird": [7, 9],
}
CATEGORY_NAMES = list(CATEGORY_CLASSES.keys())
N_FOCUS = len(CATEGORY_NAMES)
ALL_FOCUS_IDX = sorted(set(i for idxs in CATEGORY_CLASSES.values() for i in idxs))
IDX_TO_CAT = {idx: ci for ci, idxs in enumerate(CATEGORY_CLASSES.values()) for idx in idxs}
CAT_CLASS_NAMES = {i: CATEGORY_NAMES[i] for i in range(N_FOCUS)}

# (1000,) category of every ImageNet class, -1 outside the focus classes
CAT_MAP = torch.full((N_CLASSES,), -1, dtype=torch.long)
for _idx, _ci in IDX_TO_CAT.items():
    CAT_MAP[_idx] = _ci

# The published circuit tree: the "rank x1.3" profile of the original rank sweep. The trailing
# entries are ranks, not category counts.
# Paper: Table 1 (App. C.4): k_max, B and tau of this model, in forward layer order.
K_MAX = [6, 5, 7, 6, 7, 6, 6, 4, 6, 16]
N_BRANCHES = [1, 1, 1, 1, 1, 1, 1, 1, 2, 16]
POOL_METHOD = "avg"
STIM_THRESHOLD = 0.0
TRACE = dict(
    k_max=K_MAX,
    n_branches=N_BRANCHES,
    conv_pool_method=POOL_METHOD,
    stimulus_threshold=STIM_THRESHOLD,
    weighting="img_selectivity",
    factorization_params={"n_jobs": 3},
)

N_RT = 200  # stimuli of the round trip
N_BLK = 40  # largest block of the split-half check
N_FAR = 200  # stimuli per far-OOD set
FAR_LABEL = {
    "gaussian_noise": "noise",
    "uniform_gray": "gray",
    "checkerboard": "checker",
    "inverted_test": "inverted",
}


# ── model and data ────────────────────────────────────────────────────────────


def load_model(seed, device):
    """The pretrained torchvision SqueezeNet 1.1 in eval mode; seed is ignored."""
    model = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1).to(device)
    model.eval()
    return model


def make_imagenet(split, transform):
    """Load ImageNet; falls back to ImageFolder if the ILSVRC structure is absent."""
    try:
        return torchvision.datasets.ImageNet(IMAGENET_DIR, split=split, transform=transform)
    except Exception:
        folder = "train" if split == "train" else "val"
        return torchvision.datasets.ImageFolder(
            os.path.join(IMAGENET_DIR, folder), transform=transform
        )


def load_data(ctx):
    """The ImageNet validation set and its focus-category subset, which is traced.

    Returns
    -------
    namespace with trace_loader (validation images of the 16 focus classes), eval_loader (the
    whole validation set), val_ds (the validation dataset) and val_targets ((50000,) ImageNet
    class of every validation image).
    """
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    test_tfm = T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE), T.ToTensor(), normalize])
    val_ds = make_imagenet("val", test_tfm)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    val_targets = np.array(val_ds.targets)
    focus_idx = np.where(np.isin(val_targets, ALL_FOCUS_IDX))[0]
    focus_val_ds = Subset(val_ds, focus_idx)
    focus_loader = DataLoader(focus_val_ds, batch_size=256, shuffle=False, num_workers=4)
    return SimpleNamespace(
        trace_loader=focus_loader,
        eval_loader=val_loader,
        val_ds=val_ds,
        val_targets=val_targets,
    )


def squeezenet_spine_filter(name, mod):
    """Select the sequential squeeze spine: initial conv, squeeze convs, classifier conv.

    Paper: App. C.2 (SqueezeNet 1.1): the Fire modules' parallel expand branches violate BFT's
    sequential-chain assumption, so only the squeeze spine is traced (ten layers).
    """
    return (
        name == "features.0"
        or name == "classifier.1"
        or (isinstance(mod, nn.Conv2d) and name.endswith(".squeeze"))
    )


def category_labels(targets):
    """Category of every ImageNet class index.

    Parameters
    ----------
    targets : array of int, shape (N,), ImageNet class indices

    Returns
    -------
    array of int, shape (N,), category labels 0..7; -1 outside the focus classes.
    """
    return np.array([IDX_TO_CAT.get(int(t), -1) for t in targets])


def filter_by_category(acts):
    """The stimuli that are traced: per category the most confident, at most 250.

    Paper: App. C.3: the cap of m = 250 per super-category, never reached on the validation split
    (all 544 correctly classified images are traced).

    Parameters
    ----------
    acts : Activations of the correctly classified focus-category images

    Returns
    -------
    array of int, shape (M,), sorted row indices into acts.
    """
    cat_targets = category_labels(acts.targets)
    keep = []
    for ci in range(N_FOCUS):
        ci_idx = np.where(cat_targets == ci)[0]
        if len(ci_idx):
            ci_idx = ci_idx[np.argsort(acts.confidences[ci_idx])[::-1]]
        if len(ci_idx) > N_SAMPLES_PER_CATEGORY:
            ci_idx = ci_idx[:N_SAMPLES_PER_CATEGORY]
        keep.append(ci_idx)
    return np.sort(np.concatenate(keep))


def category_targets(ctx):
    """(N,) category labels 0..7 of the kept stimuli, the task and the fine labels."""
    return category_labels(ctx["acts"].targets)


# ── pruning evaluation ────────────────────────────────────────────────────────


def cat_label_transform(y):
    """Map ImageNet class indices (labels or predictions) to categories; -1 outside the focus."""
    return CAT_MAP.to(y.device)[y]


def prune_eval_loader(ctx):
    """A seeded subsample of at most 50 validation images per category, for the pruning sweep."""
    val_ds, val_targets = ctx["data"].val_ds, ctx["data"].val_targets
    prng = np.random.default_rng(0)
    pidx = np.concatenate(
        [
            prng.choice(
                np.where(np.isin(val_targets, idxs))[0],
                min(50, int(np.isin(val_targets, idxs).sum())),
                replace=False,
            )
            for idxs in CATEGORY_CLASSES.values()
        ]
    )
    return DataLoader(Subset(val_ds, pidx), batch_size=64, shuffle=False, num_workers=4)


# ── circuits bundle (was section 3) ───────────────────────────────────────────


def spatial_maps(node, model, images, device, n_images=4):
    """Top stimuli of factor 0 and their channel-weighted activation maps.

    Parameters
    ----------
    node : BFTNode of a conv layer
    model : nn.Module, the traced model
    images : array, shape (N, 3, 224, 224), the traced stimuli
    device : torch device
    n_images : int, number of top stimuli

    Returns
    -------
    dict with index ((n_images,) stimulus rows, to gather from the bundle's image pool) and
    maps ((n_images, h, w) float16, at most 28 px per side).
    """
    C_out = node.weight.shape[0]
    ch = np.maximum(node.connection_factors[:, 0].reshape(C_out, -1).sum(1), 0)
    ch = ch / (ch.sum() + 1e-12)
    idx = np.argsort(node.img_factors[:, 0])[::-1][:n_images]
    store = {}
    mod = dict(model.named_modules())[node.layer_name]
    h = mod.register_forward_hook(lambda m, i, o: store.update(out=o.detach().cpu()))
    with torch.no_grad():
        model(torch.from_numpy(images[idx]).float().to(device))
    h.remove()
    fm = store["out"].numpy()
    maps = np.maximum((fm * ch[None, :, None, None]).sum(1), 0)
    step = max(1, int(np.ceil(max(maps.shape[-2:]) / 28)))
    return dict(index=idx, maps=maps[..., ::step, ::step].astype(np.float16))


def export_circuits(ctx):
    """The circuits bundle: one circuit per followed root factor, and the whole trace."""
    tree, acts, model = ctx["tree"], ctx["acts"], ctx["model"]
    all_images, all_targets = acts.images, category_labels(acts.targets)
    root = tree.root
    classes = [int(c) for c in np.unique(all_targets)]

    # 1. the circuit below every followed root factor: its class profile and its chain
    circuits = []
    for child in root.children:
        chain, leaf = [root, child], child
        while leaf.children:
            leaf = leaf.children[0]
            chain.append(leaf)
        prof = figexport.class_profile(root, all_targets, classes)[int(child.path[0])]
        # no scaffold edges: only the MLP figures draw circuit graphs
        circuits.append(
            dict(
                k=int(child.path[0]),
                profile=prof,
                top_classes=[int(classes[c]) for c in np.argsort(prof)[::-1] if prof[c] >= 0.15],
                leaf_layer=str(leaf.layer_name),
                depth=len(chain),
            )
        )

    # 2. the whole trace; per-stimulus arrays on 60 stimuli per category, images downsampled
    #    and connection maps above max_matrix stored as marginals
    stim = figexport.subsample_by_class(all_targets, classes, 60, seed=0)
    nodes = figexport.export_tree(
        root,
        labels=all_targets,
        classes=classes,
        images=all_images,
        stim_idx=stim,
        n_top=5,
        max_matrix=25_000,
        img_max_side=32,
        img_mean=IMAGENET_MEAN,
        img_std=IMAGENET_STD,
    )

    # 3. spatial activation maps of every conv node (export_tree and tree.nodes() are both
    #    breadth-first)
    for d, node in zip(nodes, tree.nodes()):
        if node.layer_type == "conv":
            try:
                d["spatial"] = spatial_maps(node, model, all_images, ctx.device)
            except Exception as err:  # never lose the bundle over a hook
                print(f"  spatial maps skipped for {node.layer_name}: {err}")

    # 4. the shared stimulus pool: every node's top stimuli and the spatial-map stimuli
    extra = [d["spatial"]["index"] for d in nodes if "spatial" in d]
    images_pool = figexport.stimulus_pool(
        all_images, nodes, extra_idx=extra, max_side=64, mean=IMAGENET_MEAN, std=IMAGENET_STD
    )

    return dict(
        classes=classes,
        category_names=[str(c) for c in CATEGORY_NAMES],
        stim_labels=all_targets.astype(int),
        images=images_pool,
        class_names=[str(CAT_CLASS_NAMES[c]) if c in CAT_CLASS_NAMES else str(c) for c in classes],
        image_mean=list(IMAGENET_MEAN),
        image_std=list(IMAGENET_STD),
        img_size=IMG_SIZE,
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
            all_images,
            all_targets,
            classes,
            per_class=4,
            max_side=64,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    )


# ── fingerprints of ID and OOD stimuli (was section 4) ────────────────────────


def split_half_blocks(tree_fp, layer_inputs, all_targets):
    """Fingerprints of two random halves of the first four categories' stimuli.

    Half A keeps the tree's own loadings; half B is projected onto the fixed factors again.

    Parameters
    ----------
    tree_fp : BFTResult, the fingerprint tree
    layer_inputs : list of arrays, shape (N, ...), the input of every record
    all_targets : array of int, shape (N,), category labels

    Returns
    -------
    dict label -> array (n_block, D): 'A-<category>' and 'B-<category>' per category, in order.
    """
    rng_id = np.random.default_rng(42)
    blocks = {}
    for ci in range(4):
        ci_idx = np.where(all_targets == ci)[0].copy()
        rng_id.shuffle(ci_idx)
        half = len(ci_idx) // 2
        idx_A = ci_idx[:half]
        idx_B = ci_idx[half:]
        if len(idx_A) > N_BLK:
            idx_A = rng_id.choice(idx_A, N_BLK, replace=False)
        if len(idx_B) > N_BLK:
            idx_B = rng_id.choice(idx_B, N_BLK, replace=False)
        li_B = [layer[idx_B] for layer in layer_inputs]
        proj_B = project_stimuli_onto_tree(tree_fp, li_B)
        if len(idx_A):
            blocks[f"A-{CATEGORY_NAMES[ci]}"] = extract_fingerprint_matrix(tree_fp, idx_A)
        if len(idx_B):
            blocks[f"B-{CATEGORY_NAMES[ci]}"] = extract_fingerprint_matrix(
                proj_B, np.arange(len(idx_B))
            )
    return blocks


def far_ood_images(id_images):
    """The four synthetic far-OOD stimulus sets, each (N_FAR, 3, 224, 224), ImageNet-normalized.

    Parameters
    ----------
    id_images : array, shape (N, 3, 224, 224), the traced stimuli (normalized)

    Returns
    -------
    dict name -> float32 array: gaussian_noise, uniform_gray, checkerboard, inverted_test.
    """
    rng_f = np.random.default_rng(99)
    C = 3
    mn = np.array(IMAGENET_MEAN)[:, None, None]
    st = np.array(IMAGENET_STD)[:, None, None]
    chk = (np.indices((IMG_SIZE, IMG_SIZE)).sum(0) % 2)[None].astype(np.float32)
    shape = (N_FAR, C, IMG_SIZE, IMG_SIZE)

    noise_raw = np.clip(rng_f.normal(0.5, 0.25, shape).astype(np.float32), 0, 1)
    orig_px = id_images[:N_FAR] * st + mn
    inv_norm = (np.clip(1.0 - orig_px, 0, 1) - mn) / st
    return {
        "gaussian_noise": ((noise_raw - mn) / st).astype(np.float32),
        "uniform_gray": np.zeros(shape, dtype=np.float32),
        "checkerboard": np.broadcast_to(chk, shape).copy().astype(np.float32),
        "inverted_test": inv_norm.astype(np.float32),
    }


def fingerprints(ctx):
    """Project a round-trip sample, split halves of four categories and the far-OOD sets.

    Returns
    -------
    dict with roundtrip (index: (200,) rows of the traced stimuli, root: their projected tree),
    split (label -> fingerprint block of the split-half check) and far (name -> BFTResult of
    the projected synthetic set).
    """
    tree_fp, acts, model = ctx["tree_fp"], ctx["acts"], ctx["model"]
    layer_inputs = [rec.input for rec in acts.layers]
    n_samples = acts.n

    # 1. round trip: project a sample of the traced stimuli back onto the fixed factors
    n_rt = min(N_RT, n_samples)
    rng_rt = np.random.default_rng(0)
    rt_sub = rng_rt.choice(n_samples, n_rt, replace=False)
    rt_inputs = [layer[rt_sub] for layer in layer_inputs]
    projected_rt = project_stimuli_onto_tree(tree_fp, rt_inputs)

    # 2. ID check: the tree's loadings of one half against the projection of the other
    blocks = split_half_blocks(tree_fp, layer_inputs, category_labels(acts.targets))

    # 3. far OOD: synthetic images
    far = {}
    for name, imgs in far_ood_images(acts.images).items():
        ds = TensorDataset(torch.from_numpy(imgs), torch.zeros(len(imgs), dtype=torch.long))
        loader = DataLoader(ds, 128, shuffle=False)
        far[name] = project_onto_bft(
            tree_fp,
            model,
            loader,
            only_correct=False,
            device=ctx.device,
            layers=squeezenet_spine_filter,
        )
        print(f"  {name:20s}  n={len(imgs)}")
    return dict(roundtrip=dict(index=rt_sub, root=projected_rt), split=blocks, far=far)


# ── fingerprints bundle (was section 5) ───────────────────────────────────────


def centroid_cos(Fm):
    """Cosine of every fingerprint to its own condition's mean fingerprint."""
    U = unit(Fm)
    c = U.mean(0)
    return U @ (c / (np.linalg.norm(c) + 1e-12))


def channel_means(x):
    """A feature map (N, C, H, W) averaged over space to (N, C); other arrays unchanged."""
    return x.reshape(len(x), x.shape[1], -1).mean(2) if x.ndim == 4 else x


def activation_baseline(acts, all_targets):
    """The network's own representation of the traced stimuli, row-aligned with the fingerprint.

    Every spine layer's input is averaged over space to one value per channel; the input of
    features.0 is the raw image and is dropped.

    Parameters
    ----------
    acts : Activations of the traced stimuli
    all_targets : array of int, shape (N,), category labels

    Returns
    -------
    dict with aligned, index, labels and reps: the concatenation over all layers and the
    classifier's input alone, each with label, X (N, dim) float32 and dim.
    """
    layer_acts = [
        (rec.name, channel_means(np.asarray(rec.input, np.float32)))
        for rec in acts.layers
        if rec.name != "features.0"
    ]
    act_all = np.concatenate([A for _, A in layer_acts], axis=1)
    act_cls = next(A for n, A in layer_acts if n.startswith("classifier"))
    return dict(
        aligned=1,
        index=np.arange(acts.n),
        labels=np.asarray(all_targets),
        reps=[
            dict(label="all layers act.", X=act_all.astype(np.float32), dim=int(act_all.shape[1])),
            dict(label="classifier act.", X=act_cls.astype(np.float32), dim=int(act_cls.shape[1])),
        ],
    )


def export_fingerprints(ctx):
    """The fingerprints bundle: fingerprints of ID and far-OOD stimuli and their statistics."""
    tree_fp, acts, proj = ctx["tree_fp"], ctx["acts"], ctx["projections"]
    all_targets = category_labels(acts.targets)
    n_samples = acts.n
    far = proj["far"]
    classes = [int(c) for c in np.unique(all_targets)]

    # 1. round-trip agreement of the projected sample
    rt_sub, projected_rt = proj["roundtrip"]["index"], proj["roundtrip"]["root"]
    F_orig_rt = extract_fingerprint_matrix(tree_fp, rt_sub)
    F_rt = extract_fingerprint_matrix(projected_rt, np.arange(len(rt_sub)))
    rt_sims = 1.0 - paired_cosine_distances(F_orig_rt, F_rt)

    # 2. cross-similarity of the split halves
    blocks = proj["split"]
    F_cross = np.concatenate(list(blocks.values()), axis=0)
    bl_sizes = [len(v) for v in blocks.values()]
    S_cross = compute_stimulus_similarity(F_cross)

    # 3. fingerprints of every condition on the tree's factors
    F = extract_fingerprint_matrix(tree_fp, np.arange(n_samples))
    F_far = {}
    for name, d in far.items():
        F_far[name] = extract_fingerprint_matrix(d, np.arange(len(d.images)))

    # 4. the fingerprint dims grouped by root factor: each root dim, then the dims below it
    dims = fingerprint_dims(tree_fp)
    top = dims[:, 0].max()
    col_blocks = [
        [int(r)] + [i for i in range(len(dims)) if dims[i, 0] != top and dims[i, 1] == dims[r, 2]]
        for r in np.where(dims[:, 0] == top)[0]
    ]

    # 5. how tightly each condition clusters, and its largest cosine to a category mean
    cent = unit(np.stack([F[all_targets == c].mean(0) for c in classes]))
    cond = [dict(label="ID val", values=centroid_cos(F), color_key="id_data")]
    for name in far:
        cond.append(
            dict(
                label=FAR_LABEL.get(name, name),
                values=centroid_cos(F_far[name]),
                color_key="far_ood",
            )
        )
    like_sets = [("ID val", F, "id_data")]
    like_sets += [(FAR_LABEL.get(name, name), F_far[name], "far_ood") for name in far]
    like = [
        dict(label=lab, values=(unit(X) @ cent.T).max(1), color_key=ck) for lab, X, ck in like_sets
    ]

    return dict(
        classes=classes,
        n_classes=len(classes),
        category_names=[str(c) for c in CATEGORY_NAMES],
        class_names=[str(CAT_CLASS_NAMES[c]) if c in CAT_CLASS_NAMES else str(c) for c in classes],
        n_factors=F.shape[1],
        dims=dims,
        col_order=[c for b in col_blocks for c in b],
        blk_edge=np.cumsum([len(b) for b in col_blocks])[:-1],
        block_sizes=[len(b) for b in col_blocks],
        fp_mean_by_class=np.stack([F[all_targets == c].mean(0) for c in classes]),
        cond=cond,
        like=like,
        rt_sims=rt_sims,
        act=activation_baseline(acts, all_targets),
        split_cross=dict(
            matrix=np.asarray(S_cross, np.float32), block_sizes=np.asarray(bl_sizes, int)
        ),
        fp=dict(
            id=F.astype(np.float32),
            id_targets=np.asarray(all_targets),
            far=[
                dict(label=FAR_LABEL.get(name, name), F=F_far[name][:200].astype(np.float32))
                for name in far
            ],
        ),
    )


EXPERIMENT = register(
    Experiment(
        name="imagenet_cnn",
        tag="nb05",
        n_classes=8,
        trace=TRACE,
        # App. C.5: sweep ceiling k_cap 16, output rank floored at n_classes + 4;
        # App. C.7: 5 stability seeds
        analysis=dict(k_cap=16, last_extra=4, stab_seeds=5),
        load_model=load_model,
        load_data=load_data,
        export_circuits=export_circuits,
        export_fingerprints=export_fingerprints,
        fingerprints=fingerprints,
        layers=squeezenet_spine_filter,
        select=filter_by_category,
        labels_task=category_targets,
        labels_fine=category_targets,
        validate=None,
        pruning=dict(
            fractions=(0.02, 0.05, 0.1, 0.2),
            n_random=3,
            seeds=(0,),
            eval_loader=prune_eval_loader,
            label_transform=cat_label_transform,
            pred_transform=cat_label_transform,
        ),
    )
)
