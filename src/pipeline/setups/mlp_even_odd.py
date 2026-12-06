"""The 8x4 even/odd MLP on the MNIST digits 0, 1, 3, 4."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import Subset, TensorDataset
from torchvision import datasets
from torchvision.transforms import ToTensor

from ...analysis.fingerprints import extract_fingerprint_matrix
from ...analysis.projection import project_stimuli_onto_tree
from ...analysis.scaffold import build_scaffold_edges, scaffold_loading_from_edges
from ...analysis.separability import pool_activations
from ...export import figexport
from ...export.figstats import unit
from ...io.checkpoint import load_experiment, save_experiment
from ...io.data import get_mnist_loaders
from ...io.models import SimpleMLP
from ...io.training import evaluate, label_transform_even_odd, train_epoch
from ..experiment import DATA_DIR, MODEL_ROOT, Experiment, register
from .common import collect_ood, fingerprint_dims, loaders_from_config, read_config

EXP_BASE = "mnist_even_odd_mlp_8_4_0134"
N_EPOCHS = 30
DIGIT_FILTER = [0, 1, 3, 4]
DIGIT_ORDER = [0, 4, 1, 3]  # even digits first, then odd
IMAGE_SIDE = 28
N_FAR_OOD = 300
FAR_LABEL = {
    "gaussian_noise": "noise",
    "uniform_gray": "gray",
    "checkerboard": "checker",
    "inverted_test": "inverted",
}

BASE_CONFIG = {
    "arch": "SimpleMLP",
    "arch_kwargs": {"input_dim": 784, "hidden_dims": [8, 4], "output_dim": 2},
    "dataset": "MNIST",
    "dataset_kwargs": {"root": "../data/", "batch_size": 32, "digit_filter": DIGIT_FILTER},
    "label_transform": "even_odd",
    "analysis_layer_indices": [2, 4, 6],
    "n_per_class": 1000,
    "input_side": 28,
}

# The published circuit tree (the held-out rank selection, see the rank_check stage).
# Paper: Table 1 (App. C.4): k_max, B and tau of this model, in forward layer order; k_max
# selected by the held-out rank sweep and the structural constraints of App. C.5.
K_MAX = [7, 6, 4]
N_BRANCHES = [1, 2, 4]
STIMULUS_THRESHOLD = 0.5
TRACE = dict(
    k_max=K_MAX,
    n_branches=N_BRANCHES,
    stimulus_threshold=STIMULUS_THRESHOLD,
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
    """Train the MLP for 30 epochs with Adam (lr 1e-3) on even/odd labels and save it."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleMLP(**BASE_CONFIG["arch_kwargs"]).to(device)
    config = dict(BASE_CONFIG, description=f"{EXP_BASE} seed {seed}")
    train_loader, _ = get_mnist_loaders(
        batch_size=32, root=str(DATA_DIR) + "/", digit_filter=DIGIT_FILTER
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for _ in range(N_EPOCHS):
        train_epoch(model, train_loader, optimizer, criterion, device, label_transform_even_odd)
    save_experiment(model, config, exp_dir(seed))
    return model


def load_data(ctx):
    """The test loader the tree is traced on and pruning is evaluated on, and the test accuracy."""
    model = ctx["model"]
    config = read_config(exp_dir(ctx.seed))
    _, test_loader = loaders_from_config(config)
    _, test_acc = evaluate(
        model, test_loader, nn.CrossEntropyLoss(), ctx.device, label_transform_even_odd
    )
    layer_sizes = [model.layers[li].out_features for li in model.linear_layer_indices()]
    return SimpleNamespace(
        trace_loader=test_loader,
        eval_loader=test_loader,
        test_acc=float(test_acc),
        digit_filter=config["dataset_kwargs"]["digit_filter"],
        layer_sizes=layer_sizes,
    )


# ── circuits bundle (was section 3) ───────────────────────────────────────────


def digit_loading(node, k, digits, digit_order=DIGIT_ORDER):
    """Share of factor k's mean stimulus loading contributed by each digit."""
    col = node.img_factors[:, k]
    m = np.array([col[digits == d].mean() for d in digit_order])
    return m / (m.sum() + 1e-12)


def digit_profiles(node, digits):
    """(K, n_digits): digit_loading of every factor of a node."""
    return np.stack([digit_loading(node, k, digits) for k in range(node.img_factors.shape[1])])


def pixel_arbors(node, neg=False):
    """(K, 28, 28): pixel-space arbor of every factor of an input-layer node."""
    F = node.neg_connection_factors if neg else node.connection_factors
    n_out, n_in = node.weight.shape
    return np.stack(
        [
            F[:, k].reshape(n_out, n_in).sum(0).reshape(IMAGE_SIDE, IMAGE_SIDE)
            for k in range(F.shape[1])
        ]
    )


def conn_map(node, k, neg=False):
    """One factor's connection map, shaped (out unit, in unit)."""
    F = node.neg_connection_factors if neg else node.connection_factors
    return F[:, k].reshape(node.weight.shape)


def weighted_avg_stimuli(node, flat_images):
    """(K, 28, 28): the stimulus average each factor's loadings define."""
    W = node.img_factors
    avg = [
        (W[:, k, None] * flat_images).sum(0) / (W[:, k].sum() + 1e-12) for k in range(W.shape[1])
    ]
    return np.stack(avg).reshape(-1, IMAGE_SIDE, IMAGE_SIDE)


def class_circuit(name, k, root, by_path, digits, flat_images, layer_sizes):
    """Everything the figures draw of one class circuit: root factor k and the chain below it."""
    l2, l1 = by_path[(k,)], by_path[(k, 0)]
    chain = [l1, l2, root]  # input side first
    E, negE = build_scaffold_edges(chain[1:], fi="path", fi_seed=chain[0], top_pct=0.05)
    cf0 = l1.connection_factors[:, 0].reshape(l1.weight.shape)
    # per-unit receptive fields of every L1 factor, not just the dominant one
    unit_rf_all = np.stack(
        [
            l1.connection_factors[:, kk].reshape(l1.weight.shape)
            for kk in range(l1.img_factors.shape[1])
        ]
    ).reshape(-1, l1.weight.shape[0], IMAGE_SIDE, IMAGE_SIDE)
    return dict(
        name=name,
        color_key=name,
        k=k,
        l3_profile=digit_loading(root, k, digits),
        l3_conn=conn_map(root, k),
        l3_conn_neg=conn_map(root, k, neg=True),
        l2_lam=l2.lambdas / l2.lambdas.sum(),
        l2_profiles=digit_profiles(l2, digits),
        l2_conn=conn_map(l2, 0),
        l2_conn_neg=conn_map(l2, 0, neg=True),
        l1_lam=l1.lambdas / l1.lambdas.sum(),
        l1_profiles=digit_profiles(l1, digits),
        l1_arbors=pixel_arbors(l1),
        l1_neg_arbors=pixel_arbors(l1, neg=True),
        l1_unit_rf_all=unit_rf_all,
        l1_unit_rf=cf0.reshape(-1, IMAGE_SIDE, IMAGE_SIDE),
        l1_unit_share=cf0.sum(1) / (cf0.sum() + 1e-12),
        l1_wavg=weighted_avg_stimuli(l1, flat_images),
        scaffold=figexport.scaffold_summary(E, negE, scaffold_loading_from_edges(E), layer_sizes),
    )


def export_circuits(ctx):
    """The circuits bundle: the two class circuits and the whole trace as a superset."""
    tree, acts, data = ctx["tree"], ctx["acts"], ctx["data"]
    digits, images, targets = acts.labels_raw, acts.images, acts.targets
    root = tree.root

    # 1. index the tree by path; read off from the data which root factor is the even one
    by_path = {tuple(node.path): node for node in tree.nodes()}
    even_cols = [i for i, d in enumerate(DIGIT_ORDER) if d % 2 == 0]
    even_share = [
        digit_loading(root, k, digits)[even_cols].sum() for k in range(root.img_factors.shape[1])
    ]
    root_even_k = int(np.argmax(even_share))
    flat = images.reshape(len(images), -1)

    # 2. the two class circuits
    circuits = []
    for name, k in (("even", root_even_k), ("odd", 1 - root_even_k)):
        circuits.append(class_circuit(name, k, root, by_path, digits, flat, data.layer_sizes))

    # 3. the whole trace, the shared stimulus pool and a few real images, so panels can be
    #    redesigned without tracing again
    nodes = figexport.export_tree(root, labels=digits, classes=DIGIT_ORDER, images=images)
    root_colors = ["even" if i == root_even_k else "odd" for i in range(root.img_factors.shape[1])]
    return dict(
        digit_order=DIGIT_ORDER,
        layer_sizes=data.layer_sizes,
        out_labels=["even", "odd"],
        root_lam=root.lambdas / root.lambdas.sum(),
        root_factor_color_keys=root_colors,
        circuits=circuits,
        stim_labels=targets.astype(int),
        stim_digits=digits.astype(int),
        images=figexport.stimulus_pool(images, nodes, max_side=28),
        meta=figexport.trace_meta(
            tree,
            k_max=K_MAX,
            n_branches=N_BRANCHES,
            stimulus_threshold=STIMULUS_THRESHOLD,
            classes=DIGIT_ORDER,
            test_acc=data.test_acc,
        ),
        nodes=nodes,
        stimuli=figexport.example_stimuli(images, digits, DIGIT_ORDER, per_class=8, max_side=28),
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
    """Project the test set (round trip), the held-out digits and the far-OOD sets onto the tree.

    Returns
    -------
    dict with roundtrip (projected root of the traced stimuli), near (the held-out digits:
    collect_ood namespace plus projected_root) and far (name -> the same for each synthetic set).
    """
    tree_fp, acts, model = ctx["tree_fp"], ctx["acts"], ctx["model"]
    inputs = [rec.input for rec in acts.layers]

    # 1. round trip: project the traced stimuli back onto the fixed factors
    roundtrip = project_stimuli_onto_tree(tree_fp, inputs)

    # 2. near OOD: the MNIST test digits the model was not trained on
    ood_digits = [d for d in range(10) if d not in ctx["data"].digit_filter]
    mnist_test = datasets.MNIST(
        str(DATA_DIR) + "/", train=False, download=True, transform=ToTensor()
    )
    ood_indices = np.where(np.isin(np.array(mnist_test.targets), ood_digits))[0]
    near = collect_ood(
        model, Subset(mnist_test, ood_indices), ctx.device, label_transform=label_transform_even_odd
    )
    near.projected_root = project_stimuli_onto_tree(tree_fp, near.layer_inputs)

    # 3. far OOD: synthetic images
    far = {}
    for name, imgs in far_ood_images(acts.images).items():
        ds = TensorDataset(torch.from_numpy(imgs), torch.zeros(len(imgs), dtype=torch.long))
        d = collect_ood(model, ds, ctx.device, label_transform=label_transform_even_odd)
        d.projected_root = project_stimuli_onto_tree(tree_fp, d.layer_inputs)
        far[name] = d
        print(f"  {name:20s} model acc={(d.preds == d.targets).mean():.3f}")
    return dict(roundtrip=roundtrip, near=near, far=far)


# ── fingerprints bundle (was section 5) ───────────────────────────────────────


def centroid_cos(Fm):
    """Cosine of every fingerprint to its own condition's mean fingerprint."""
    U = unit(Fm)
    c = U.mean(0)
    return U @ (c / (np.linalg.norm(c) + 1e-12))


def export_fingerprints(ctx):
    """The fingerprints bundle: fingerprints of ID, held-out and far-OOD stimuli and their statistics."""
    tree_fp, acts, proj = ctx["tree_fp"], ctx["acts"], ctx["projections"]
    all_targets, all_digits = acts.targets, acts.labels_raw
    layer_inputs = [rec.input for rec in acts.layers]
    near, far = proj["near"], proj["far"]
    ood_digits, ood_preds = near.digits, near.preds
    n_samples, n_ood = acts.n, len(near.images)

    # 1. fingerprints of every condition on the tree's factors, and the round-trip agreement
    F = extract_fingerprint_matrix(tree_fp, np.arange(n_samples))
    F_rt = extract_fingerprint_matrix(proj["roundtrip"], np.arange(n_samples))
    rt_sims = 1.0 - paired_cosine_distances(F, F_rt)
    F_ood = extract_fingerprint_matrix(near.projected_root, np.arange(n_ood))
    F_far = {}
    for name, d in far.items():
        F_far[name] = extract_fingerprint_matrix(d.projected_root, np.arange(len(d.images)))

    # 2. which fingerprint dims belong to the even and the odd circuit
    dims = fingerprint_dims(tree_fp)
    top = dims[:, 0].max()
    root_k = np.where(dims[:, 0] == top)[0]
    is_even = all_targets == 0
    k_even = int(root_k[np.argmax([F[is_even, k].mean() - F[~is_even, k].mean() for k in root_k])])
    k_odd = int([k for k in root_k if k != k_even][0])

    def circuit_cols(k_root):
        below = [i for i in range(len(dims)) if dims[i, 0] != top and dims[i, 1] == dims[k_root, 2]]
        return [int(k_root)] + below

    cols_even, cols_odd = circuit_cols(k_even), circuit_cols(k_odd)

    # 3. what the fingerprint says against what the network says
    def odd_share(Fm):
        o, e = Fm[:, k_odd], Fm[:, k_even]
        return o / (o + e + 1e-12)

    ood_pts = [
        (d, (ood_preds[ood_digits == d] == 1).mean(), odd_share(F_ood[ood_digits == d]).mean())
        for d in sorted(np.unique(ood_digits))
    ]
    id_pts = [
        (d, (all_targets[all_digits == d] == 1).mean(), odd_share(F[all_digits == d]).mean())
        for d in DIGIT_ORDER
    ]
    r_ood = np.corrcoef([p[1] for p in ood_pts], [p[2] for p in ood_pts])[0, 1]

    # 4. how tightly each condition's fingerprints cluster
    cond = [
        dict(label="ID test", values=centroid_cos(F), color_key="id_data"),
        dict(label="held-out digits", values=centroid_cos(F_ood), color_key="near_ood"),
    ]
    for name in far:
        cond.append(
            dict(label=FAR_LABEL[name], values=centroid_cos(F_far[name]), color_key="far_ood")
        )
    sil_class = silhouette_score(unit(F), all_targets, metric="cosine")
    sil_digit = silhouette_score(unit(F), all_digits, metric="cosine")
    print(
        f"  fingerprint dim {F.shape[1]}  silhouette {sil_class:.3f} (even/odd), {sil_digit:.3f} (digit)"
    )

    # 5. the stimulus sample the similarity matrix is drawn from
    per = 100
    rng_v = np.random.default_rng(1)
    sel = np.concatenate(
        [rng_v.choice(np.where(all_digits == d)[0], per, replace=False) for d in DIGIT_ORDER]
    )

    # 6. condition means and their grouping
    rows = [
        dict(label=str(d), mean=F[all_digits == d].mean(0), color_key=f"digit:{d}")
        for d in DIGIT_ORDER
    ]
    for d in sorted(np.unique(ood_digits)):
        rows.append(dict(label=str(d), mean=F_ood[ood_digits == d].mean(0), color_key="near_ood"))
    for name in far:
        rows.append(dict(label=FAR_LABEL[name], mean=F_far[name].mean(0), color_key="far_ood"))
    n_ood_d = len(np.unique(ood_digits))
    group = [
        dict(label="trained", start=0, stop=4),
        dict(label="held-out", start=4, stop=4 + n_ood_d),
        dict(label="far-OOD", start=4 + n_ood_d, stop=len(rows)),
    ]

    # 7. digit-likeness: largest cosine to a trained digit's mean fingerprint
    cent = unit(np.stack([F[all_digits == d].mean(0) for d in DIGIT_ORDER]))
    like_sets = [("ID test", F, "id_data"), ("held-out digits", F_ood, "near_ood")]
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
        knn = cross_val_score(KNeighborsClassifier(5, metric="cosine"), X, all_digits, cv=5).mean()
        sil = silhouette_score(X, all_digits, metric="cosine")
        sep.append(dict(label=lab, silhouette=sil, knn=knn, dim=dim, color_key=ck))

    # 9. PCA of the fingerprints, fitted on the ID stimuli
    pca = PCA(n_components=2).fit(unit(F))
    rng_e = np.random.default_rng(3)

    def emb(X, n):
        idx = rng_e.choice(len(X), min(n, len(X)), replace=False)
        return pca.transform(unit(X[idx]))

    # the order of these draws from rng_e is part of the result
    pca_far = [dict(label=name, coords=emb(F_far[name], 120)) for name in far]
    pca_ood = emb(F_ood, 500)
    pca_digits = [dict(digit=d, coords=emb(F[all_digits == d], 250)) for d in DIGIT_ORDER]
    pca_coords = dict(
        evr=pca.explained_variance_ratio_[:2], far=pca_far, ood_coords=pca_ood, digits=pca_digits
    )

    # 10. the activation baseline on the same stimuli, row-aligned with the fingerprint
    act_reps = [
        {"label": "$L_2$ act.", "X": pool_activations(layer_inputs[1]).astype(np.float32)},
        {"label": "$L_3$ act.", "X": pool_activations(layer_inputs[2]).astype(np.float32)},
    ]
    for rep in act_reps:
        rep["dim"] = int(rep["X"].shape[1])
    act = {
        "reps": act_reps,
        "aligned": 1,
        "index": np.arange(len(all_digits)),
        "labels": np.asarray(all_digits),
    }

    return dict(
        digit_order=DIGIT_ORDER,
        dims=dims,
        col_order=cols_even + cols_odd,
        n_ev=len(cols_even),
        cols_even=cols_even,
        cols_odd=cols_odd,
        fp_mean_by_digit=np.stack([F[all_digits == d].mean(0) for d in DIGIT_ORDER]),
        fp_sel=F[sel],
        sel_per_digit=per,
        sil_class=sil_class,
        sil_digit=sil_digit,
        r_ood=r_ood,
        id_pts=np.array(id_pts),
        ood_pts=np.array(ood_pts),
        cond=cond,
        rows=rows,
        group=group,
        like=like,
        sep=sep,
        rt_sims=rt_sims,
        pca=pca_coords,
        # superset: the raw fingerprint matrices, which any new fingerprint panel would need
        fp=dict(
            id=F.astype(np.float32),
            id_digits=all_digits,
            id_targets=all_targets,
            ood=F_ood.astype(np.float32),
            ood_digits=ood_digits,
            ood_preds=ood_preds,
            far=[dict(label=FAR_LABEL[name], F=F_far[name].astype(np.float32)) for name in far],
        ),
        act=act,
    )


EXPERIMENT = register(
    Experiment(
        name="mlp_even_odd",
        tag="nb01",
        n_classes=2,
        trace=TRACE,
        # App. C.5: sweep ceiling k_cap 8, output rank floored at n_classes + 2 (binary model);
        # App. C.7: 5 stability seeds
        analysis=dict(k_cap=8, last_extra=2, stab_seeds=5),
        load_model=load_model,
        load_data=load_data,
        export_circuits=export_circuits,
        export_fingerprints=export_fingerprints,
        fingerprints=fingerprints,
        label_transform=label_transform_even_odd,
        validate=VALIDATE,
        # the paper's protocol for this model: all five seeds (10 seed x class observations)
        # and a sweep that continues to 0.5
        pruning=dict(
            fractions=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5),
            n_random=5,
            seeds=(0, 1, 2, 3, 4),
        ),
    )
)
