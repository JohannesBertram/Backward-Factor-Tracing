"""The frozen ImageNet SqueezeNet factor tree on held-out images.

    python scripts/appendix/imagenet_heldout.py [--stage trace|project|analyze] [--out DIR]

Paper: App. C.13 (ImageNet on Held-Out Images), Fig. 10a, and the input of App. C.14 (ImageNet
Class Mix, Fig. 10b,c): imagenet_traced.json holds the root loadings from which
build_appendix_bundle.py computes the class mix and its pairing null
(src.export.figstats.imagenet_class_mix).

The imagenet_cnn tree is traced on the S = 544 correctly classified validation images of 16
ImageNet classes (two per category). Here the tree is frozen and held-out images are projected
onto it with the backward-weighted NNLS of App. B.5 (Projecting New Stimuli, Eq. 10), with no
confidence or correctness filter:

  traced      the 544 traced images, projected again (round trip, the reference numbers)
  val_rest    every other validation image of the 16 traced classes (misclassified ones)
  val_new     random validation images of the other ImageNet classes of each category
              (WordNet leaves under the category synset; at most 250 per category, seed 0)
  train16     random train images of the 16 traced classes (100 per class; seen by the
              network in training, never by BFT)

As the paper's fingerprint, the tree is the top-2 slice (classifier root and its
features.12.squeeze children). Tracing is top-down, so the 2-layer trace equals that slice of
the experiment's full tree (compared with the committed circuits bundle).

Stages, each cached under data/cache/appendix/ and each running the ones before it when their
cache is missing: trace (imagenet_top2.pkl), project (imagenet_heldout_proj.pkl), analyze
(writes imagenet_heldout.json and imagenet_traced.json to logs/results/appendix/).

Data: the validation images as the imagenet_cnn experiment reads them (data/val, data/meta.bin),
and under $BFT_IMAGENET_DIR (default data/imagenet) the train images, train/<wnid>/<file>, and
the development kit ILSVRC2012_devkit_t12.tar.gz (the WordNet hierarchy).
"""

import argparse
import io
import os
import pickle
import tarfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.io as sio
import torch
from common import REPO, cache_dir, committed_bundle, use_output_dir, write_results
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import SqueezeNet1_1_Weights

from src.analysis.fingerprints import extract_fingerprint_matrix
from src.analysis.projection import project_stimuli_onto_tree
from src.analysis.separability import metrics, paired_matched, pool_activations
from src.core.trace import trace
from src.export import figexport
from src.pipeline.experiment import BUNDLE_NAMES, EXPERIMENTS, Context
from src.pipeline.setups.imagenet_cnn import (
    ALL_FOCUS_IDX,
    CATEGORY_CLASSES,
    CATEGORY_NAMES,
    IDX_TO_CAT,
    category_labels,
    squeezenet_spine_filter,
)

# rank caps and followed factors of the two traced records (features.12.squeeze, classifier.1):
# the last two entries of the imagenet_cnn experiment's profile (Table 1, SqueezeNet: k_max ... 6,
# 16; B ... 2, 16)
K_MAX = [6, 16]
N_BRANCHES = [2, 16]
# WordNet synset of each category (ILSVRC2012 development kit hierarchy)
CATEGORY_SYNSET = dict(
    airplane="n02691156",
    ship="n04194289",
    car="n02958343",
    bicycle="n02834778",
    elephant="n02503517",
    bear="n02131653",
    dog="n02084071",
    bird="n01503061",
)
N_NEW_PER_CATEGORY = 250  # App. C.13: val_new, up to 250 per category
N_TRAIN_PER_CLASS = 100  # App. C.13: train16, 100 per traced class
CHUNK = 128  # stimuli projected at once
POOLS = ["traced", "val_rest", "val_new", "train16"]
REPRESENTATIONS = ("fingerprint", "penult", "full")
TREE_CACHE = "imagenet_top2.pkl"
PROJECTION_CACHE = "imagenet_heldout_proj.pkl"
CIRCUITS_BUNDLE = BUNDLE_NAMES["imagenet_cnn"]["circuits"]


def imagenet_dir():
    """Folder with the ImageNet train images and the development kit."""
    return Path(os.environ.get("BFT_IMAGENET_DIR", REPO / "data" / "imagenet"))


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(path, obj):
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


# ── stage 1: trace the top two levels of the experiment's tree ────────────────


def trace_top2(ctx):
    """The 2-level tree of the traced population (cached as imagenet_top2.pkl).

    Paper: App. C.13, "the root and its 16 children, the fingerprint slice" (Sec. 2.4, Eq. 5):
    Alg. 1 on the top two layers with the settings of Table 1 (tau 0, App. B.6 average pooling).

    Parameters
    ----------
    ctx : Context of the imagenet_cnn experiment; the model, the validation loader of the 16
        focus classes, the layer chain and the stimulus selection are the experiment's

    Returns
    -------
    dict with tree (BFTResult: classifier.1 root, features.12.squeeze children), val_index
    ((S,) positions of the traced stimuli in the validation set), cat ((S,) categories 0..7)
    and fine ((S,) ImageNet classes).
    """
    path = cache_dir() / TREE_CACHE
    if path.exists():
        return load_pickle(path)

    # 1. the experiment's traced population; the trace reads its last two records
    acts = ctx["acts"]
    focus_idx = np.asarray(ctx["data"].trace_loader.dataset.indices)
    val_index = focus_idx[acts.index]
    cat = category_labels(acts.targets)
    top2 = replace(acts, layers=acts.layers[-2:])
    print("traced layers", [(rec.name, rec.weight.shape) for rec in top2.layers], "S =", acts.n)
    bundle = committed_bundle("imagenet_cnn")
    if not np.array_equal(bundle["stim_labels"], cat):
        raise ValueError(f"the traced population differs from the {CIRCUITS_BUNDLE} bundle")

    # 2. the trace
    t = time.time()
    tree = trace(
        top2,
        k_max=K_MAX,
        n_branches=N_BRANCHES,
        conv_pool_method="avg",
        stimulus_threshold=0.0,
        weighting="img_selectivity",
        verbose=1,
        factorization_params={"n_jobs": 3},
    )
    print(f"traced in {time.time() - t:.0f}s")
    print_bundle_agreement(tree, bundle)

    traced = dict(tree=tree, val_index=val_index, cat=cat, fine=acts.targets)
    save_pickle(path, traced)
    return traced


def print_bundle_agreement(tree, bundle):
    """Print, per node, the smallest loading correlation with the committed circuits bundle.

    A reproducibility check; not in the paper.
    """
    nodes = [tree.root] + sorted(tree.root.children, key=lambda c: c.path)
    for i, node in enumerate(nodes):
        ref = bundle["nodes"][i]
        if list(ref["path"]) != list(node.path):
            raise ValueError(f"node {i}: path {list(node.path)}, bundle {list(ref['path'])}")
        a = node.img_factors[ref["stim_idx"]]
        b = ref["img_factors"]
        K = min(a.shape[1], b.shape[1])
        r = [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(K)]
        print(
            f"  node {i} path {list(node.path)}: K {a.shape[1]} vs bundle {b.shape[1]}, "
            f"min corr {np.min(r):.3f}"
        )


# ── stage 2: collect and project every pool ───────────────────────────────────


def category_leaves(wnids):
    """ImageNet classes under each category's WordNet synset.

    Paper: App. C.13, val_new draws from "its other ImageNet classes" of each category; the
    WordNet leaves define which classes those are.

    Parameters
    ----------
    wnids : list of str, the WordNet id of every ImageNet class, in class order

    Returns
    -------
    dict category -> sorted list of class indices (the leaves under the category synset).
    """
    with tarfile.open(imagenet_dir() / "ILSVRC2012_devkit_t12.tar.gz") as tf:
        raw = tf.extractfile("ILSVRC2012_devkit_t12/data/meta.mat").read()
    synsets = sio.loadmat(io.BytesIO(raw), squeeze_me=True)["synsets"]
    by_id = {int(s["ILSVRC2012_ID"]): s for s in synsets}
    wnid_to_id = {str(s["WNID"]): int(s["ILSVRC2012_ID"]) for s in synsets}

    def leaves(wnid):
        s = by_id[wnid_to_id[wnid]]
        if int(s["num_children"]) == 0:
            return [wnid]
        children = np.atleast_1d(s["children"])
        return sum((leaves(str(by_id[int(c)]["WNID"])) for c in children), [])

    return {
        c: sorted({wnids.index(x) for x in leaves(w) if x in wnids})
        for c, w in CATEGORY_SYNSET.items()
    }


class Files(Dataset):
    """Images read from file paths, with given targets."""

    def __init__(self, paths, targets, transform):
        self.paths, self.targets, self.transform = paths, targets, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.targets[i]


def spine_inputs(model, loader, device, n_top=2):
    """Inputs of the spine layers and the network's decision for every stimulus of a loader.

    Parameters
    ----------
    model : the SqueezeNet in eval mode
    loader : iterable of (x, y) batches; its order is kept, nothing is filtered
    device : torch device
    n_top : int, the last n_top spine layers keep their feature maps

    Returns
    -------
    dict with top (list of n_top arrays (N, C, H, W), forward order), pooled (list of (N, C)
    arrays, the spatial mean of every spine layer's input but the image), pred ((N,) predicted
    class), conf ((N,) softmax probability of the predicted class) and fine ((N,) labels).
    """
    names = [n for n, m in model.named_modules() if squeezenet_spine_filter(n, m)]
    acc = {n: [] for n in names}
    hooks = [
        m.register_forward_hook(lambda m, i, o, n=n: acc[n].append(i[0].detach().cpu()))
        for n, m in model.named_modules()
        if n in acc
    ]
    logits, fine = [], []
    with torch.no_grad():
        for x, y in loader:
            logits.append(model(x.to(device)).cpu())
            fine.append(y)
            # the feature maps below the top layers are pooled per batch to save memory
            for n in names[:-n_top]:
                acc[n][-1] = acc[n][-1].mean((2, 3))
    for h in hooks:
        h.remove()
    inputs = {n: torch.cat(v).numpy() for n, v in acc.items()}
    logits = torch.cat(logits)
    return dict(
        top=[inputs[n] for n in names[-n_top:]],
        pooled=[pool_activations(inputs[n]) for n in names[1:]],  # names[0] reads the image
        pred=logits.argmax(1).numpy(),
        conf=logits.softmax(1).max(1).values.numpy(),
        fine=torch.cat(fine).numpy(),
    )


def project_fingerprint(tree, top):
    """Top-2 fingerprint of new stimuli on the frozen tree.

    Paper: App. B.5 (Eq. 10): NNLS at the root with pi = 1, child weights by Eq. 4 from the
    projected root loadings, NNLS at each child; the projected loadings form the fingerprint of
    Sec. 2.4 (Eq. 5). The tree is never refit.

    Parameters
    ----------
    tree : BFTResult, the 2-level tree
    top : list of two arrays (N, C, H, W), the inputs of the tree's two records, forward order

    Returns
    -------
    array, shape (N, D): root loadings, then the children's (extract_fingerprint_matrix order).
    """
    parts = []
    for s in range(0, len(top[0]), CHUNK):
        chunk = [t[s : s + CHUNK] for t in top]
        # the tree was traced with the paper's rule: a child's weights are the transition alone
        proj = project_stimuli_onto_tree(tree, chunk, cumulative_weights=False)
        parts.append(extract_fingerprint_matrix(proj, np.arange(len(chunk[0]))))
    return np.concatenate(parts)


def build_pools(val_ds, traced, leaves):
    """The stimuli of the four pools; the random draws share one generator (seed 0).

    Paper: App. C.13, the pools val_rest, val_new and train16 (and the traced images).

    Parameters
    ----------
    val_ds : the ImageNet validation dataset (targets, wnids, transform)
    traced : dict of trace_top2
    leaves : dict of category_leaves

    Returns
    -------
    pools : dict name -> (n,) validation indices of traced, val_rest and val_new
    train_ds : Files, 100 train images of each of the 16 traced classes, in class order
    """
    rng = np.random.default_rng(0)
    val_targets = np.array(val_ds.targets)
    focus_idx = np.where(np.isin(val_targets, ALL_FOCUS_IDX))[0]
    pools = {
        "traced": traced["val_index"],
        "val_rest": np.setdiff1d(focus_idx, traced["val_index"]),
    }

    # 1. val_new: per category, validation images of its other classes
    new = []
    for c in CATEGORY_NAMES:
        new_classes = np.setdiff1d(leaves[c], ALL_FOCUS_IDX)
        cand = np.where(np.isin(val_targets, new_classes))[0]
        n_draw = min(N_NEW_PER_CATEGORY, len(cand))
        new.append(np.sort(rng.choice(cand, n_draw, replace=False)))
        print(f"  val_new {c}: {n_draw} of {len(cand)} images ({len(new_classes)} classes)")
    pools["val_new"] = np.concatenate(new)

    # 2. train16: per traced class, train images drawn from the sorted file list
    paths, targets = [], []
    for i in ALL_FOCUS_IDX:
        d = os.path.join(imagenet_dir(), "train", val_ds.wnids[i])
        files = sorted(os.listdir(d))
        drawn = rng.choice(files, N_TRAIN_PER_CLASS, replace=False)
        paths += [os.path.join(d, f) for f in drawn]
        targets += [i] * N_TRAIN_PER_CLASS
    return pools, Files(paths, targets, val_ds.transform)


def project_pools(model, val_ds, traced, leaves, device, num_workers=4):
    """Every pool's fingerprint, pooled activations and network decision (cached).

    Parameters
    ----------
    model : the SqueezeNet in eval mode
    val_ds : the ImageNet validation dataset
    traced : dict of trace_top2
    leaves : dict of category_leaves
    device : torch device
    num_workers : int, workers of the image loaders

    Returns
    -------
    dict pool -> dict with F ((n, D) fingerprint), pooled, pred, conf, fine (spine_inputs),
    cat ((n,) category of the label), pred_cat ((n,) category of the predicted class, -1
    outside the eight categories) and index ((n,) validation indices; row numbers for train16).
    """
    path = cache_dir() / PROJECTION_CACHE
    if path.exists():
        return load_pickle(path)
    pools, train_ds = build_pools(val_ds, traced, leaves)
    fine_to_cat = {i: ci for ci, c in enumerate(CATEGORY_NAMES) for i in leaves[c]}
    fine_to_cat.update(IDX_TO_CAT)  # tusker and warplane sit outside their category's synset
    out = {}
    for name in POOLS:
        ds = train_ds if name == "train16" else Subset(val_ds, pools[name])
        t = time.time()
        d = spine_inputs(model, DataLoader(ds, 128, shuffle=False, num_workers=num_workers), device)
        d["F"] = project_fingerprint(traced["tree"], d.pop("top"))
        d["cat"] = np.array([fine_to_cat[int(y)] for y in d["fine"]])
        d["pred_cat"] = np.array([fine_to_cat.get(int(p), -1) for p in d["pred"]])
        d["index"] = pools.get(name, np.arange(len(ds)))
        out[name] = d
        print(
            f"{name}: n={len(ds)}  fp dim {d['F'].shape[1]}  "
            f"fine acc {np.mean(d['pred'] == d['fine']):.3f}  "
            f"cat acc {np.mean(d['pred_cat'] == d['cat']):.3f}  ({time.time() - t:.0f}s)"
        )
    save_pickle(path, out)
    return out


# ── stage 3: analysis ─────────────────────────────────────────────────────────


def unit(X):
    """Rows of X scaled to unit length."""
    X = np.asarray(X, float)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def centroid_clf(X_train, y_train, classes):
    """Nearest-centroid classifier by cosine: a function X -> predicted class per row.

    Paper: App. C.13, "centroid classifies by cosine to the traced category centroids".
    """
    C = unit(np.stack([unit(X_train[y_train == c]).mean(0) for c in classes]))
    return lambda X: np.asarray(classes)[np.argmax(unit(X) @ C.T, 1)]


def boot_ci(hit, n_boot=1000, seed=0):
    """[mean, 2.5th, 97.5th percentile] of the bootstrap means of hit; nan when hit is empty.

    Paper: Fig. 10a, 95% bootstrap intervals (1000 resamples here; App. C.8 does not state the
    count for this figure).
    """
    hit = np.asarray(hit, float)
    if len(hit) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    b = hit[rng.integers(0, len(hit), (n_boot, len(hit)))].mean(1)
    return [float(hit.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def weighted_purity(H, lam, labels, classes):
    """Lambda-weighted mean over factors of the largest class share of the mean loading.

    Paper: App. C.7, Eq. 12 (lambda-weighted purity, class means mu_{c,k} of Eq. 11), with the
    categories as classes. Not quoted in App. C.13.

    Parameters
    ----------
    H : array, shape (N, K), loadings
    lam : array, shape (K,), factor magnitudes
    labels : array, shape (N,)
    classes : array of the class values that count
    """
    prof = np.zeros((H.shape[1], len(classes)))
    for j, c in enumerate(classes):
        if (labels == c).any():
            prof[:, j] = H[labels == c].mean(0)
    prof /= prof.sum(1, keepdims=True) + 1e-12
    return float((prof.max(1) * lam).sum() / lam.sum())


def representation(d, name):
    """A pool's stimuli as 'fingerprint', 'penult' (classifier input) or 'full' (all layers)."""
    if name == "fingerprint":
        return d["F"]
    if name == "penult":
        return d["pooled"][-1]
    return np.concatenate(d["pooled"], 1)


def root_call(F, readout):
    """The category the root assigns: the largest lambda-weighted loading sum over its factors.

    Paper: App. C.13, the "root call": the category with the largest lambda-weighted root loading,
    each root factor taking the category it loads on most in the traced population. The stored
    loadings carry sqrt(lambda) (App. B.4), so lambda * F weighs the unit loadings by
    lambda^{3/2}, the w~ of Eq. 4.

    Parameters
    ----------
    F : array, shape (n, D), fingerprints; the first K0 columns are the root loadings
    readout : namespace with lam ((K0,)) and fcat ((K0,) category of every root factor)

    Returns
    -------
    array of int, shape (n,), categories 0..7.
    """
    K0 = len(readout.lam)
    weighted = F[:, :K0] * readout.lam
    classes = np.arange(len(CATEGORY_NAMES))
    score = np.stack([weighted[:, readout.fcat == c].sum(1) for c in classes], 1)
    return score.argmax(1)


def evaluate(d, readout, mask=None):
    """Accuracies, with bootstrap intervals, on the stimuli of a pool that mask selects.

    Paper: App. C.13 / Fig. 10a: root call vs the network's top-1 prediction mapped to the
    super-category (a prediction outside the eight categories counts as wrong, pred_cat = -1).

    Parameters
    ----------
    d : dict of one pool (F, pooled, cat, fine, pred, pred_cat)
    readout : namespace with lam, fcat and clfs (representation -> centroid classifier fitted
        on the traced stimuli)
    mask : array of bool, shape (n,), or None for all stimuli

    Returns
    -------
    dict with n and [mean, lo, hi] of the network's class and category accuracy, the root
    call's and the centroid classifiers' category accuracy, and the agreement of the root call
    with the network's category where the network predicts one of the eight.
    """
    m = np.ones(len(d["cat"]), bool) if mask is None else mask
    y = d["cat"][m]
    call = root_call(d["F"][m], readout)
    res = dict(
        n=int(m.sum()),
        net_fine_acc=boot_ci(d["pred"][m] == d["fine"][m]),
        net_cat_acc=boot_ci(d["pred_cat"][m] == y),
        root_call_acc=boot_ci(call == y),
    )
    for r in REPRESENTATIONS:
        res[f"centroid_acc_{r}"] = boot_ci(readout.clfs[r](representation(d, r)[m]) == y)
    in_eight = d["pred_cat"][m] >= 0
    res["root_call_eq_net_cat"] = boot_ci((call == d["pred_cat"][m])[in_eight])
    return res


def pool_results(name, d, readout):
    """One pool: accuracies, root purity, separability and the per-category accuracies.

    Paper: App. C.13 (Fig. 10a accuracies; the held-out silhouette, fingerprint vs penultimate
    activations, cosine silhouette of App. C.7; per-category root call, e.g. dog 0.42).
    """
    K0 = len(readout.lam)
    res = evaluate(d, readout)
    present = np.unique(d["cat"])
    res["categories_present"] = [CATEGORY_NAMES[c] for c in present]
    res["root_purity"] = weighted_purity(d["F"][:, :K0], readout.lam, d["cat"], present)
    res["root_purity_chance"] = 1.0 / len(present)
    if len(d["cat"]) >= 12 and len(present) > 1:
        pm = paired_matched(d["F"], representation(d, "penult"), d["cat"])
        res["separability"] = dict(
            match_dim=pm["match_dim"],
            fp=pm["A_native"],
            penult=pm["B_native"],
            penult_pca=pm["B_pca"],
            full=metrics(representation(d, "full"), d["cat"]),
        )
    res["per_category"] = {CATEGORY_NAMES[c]: evaluate(d, readout, d["cat"] == c) for c in present}
    print(
        f"\n[{name}] n={res['n']}  net cat acc {res['net_cat_acc'][0]:.3f}  "
        f"root call {res['root_call_acc'][0]:.3f}  "
        f"centroid fp {res['centroid_acc_fingerprint'][0]:.3f}"
        f" / penult {res['centroid_acc_penult'][0]:.3f}"
        f" / full {res['centroid_acc_full'][0]:.3f}"
        f"  purity {res['root_purity']:.3f} (chance {res['root_purity_chance']:.3f})"
    )
    if "separability" in res:
        s = res["separability"]
        print(
            f"    silhouette fp {s['fp']['sil']:.3f}  penult {s['penult']['sil']:.3f} "
            f"(pca@{s['match_dim']} {s['penult_pca']['sil']:.3f})  full {s['full']['sil']:.3f}"
            f"   kNN fp {s['fp']['knn']:.3f}  penult {s['penult']['knn']:.3f}"
        )
    return res


def strata_results(d, readout):
    """The held-out validation images by the network's outcome and by confidence tertile.

    Asks whether the tree is still right when the network is not. Paper: App. C.13, the root call
    on the held-out images the network misclassifies at the fine level (stratum
    'net_fine_wrong'); the other strata are not reported.

    Parameters
    ----------
    d : dict of the pooled held-out validation images (val_rest and val_new)
    readout : namespace of evaluate

    Returns
    -------
    strata : dict stratum -> dict of evaluate; where the network picks another of the eight
        categories, also whether the root call follows the network or the label
    edges : array, shape (2,), the confidence tertile edges
    """
    wrong_cat = d["pred_cat"] != d["cat"]
    in_eight = d["pred_cat"] >= 0
    edges = np.quantile(d["conf"], [1 / 3, 2 / 3])
    masks = {
        "net_fine_correct": d["pred"] == d["fine"],
        "net_fine_wrong": d["pred"] != d["fine"],
        "net_cat_correct": d["pred_cat"] == d["cat"],
        "net_cat_wrong": wrong_cat,
        "net_cat_wrong_other8": wrong_cat & in_eight,
        "net_cat_wrong_outside8": d["pred_cat"] < 0,
        "conf_low": d["conf"] < edges[0],
        "conf_mid": (d["conf"] >= edges[0]) & (d["conf"] < edges[1]),
        "conf_high": d["conf"] >= edges[1],
    }
    strata = {}
    for name, m in masks.items():
        res = evaluate(d, readout, m)
        w = m & in_eight & wrong_cat
        if w.any():
            call = root_call(d["F"][w], readout)
            res["wrong8_root_call_eq_net_pred"] = boot_ci(call == d["pred_cat"][w])
            res["wrong8_root_call_eq_true"] = boot_ci(call == d["cat"][w])
        strata[name] = res
        print(
            f"  stratum {name:24s} n={res['n']:4d}  net cat {res['net_cat_acc'][0]:.3f}  "
            f"root call {res['root_call_acc'][0]:.3f}  "
            f"centroid fp {res['centroid_acc_fingerprint'][0]:.3f}"
            f" / penult {res['centroid_acc_penult'][0]:.3f}"
        )
    return strata, edges


def best_child_factor(traced_pool, ci, second, factors, block):
    """The child factor that best separates a category's two classes on the traced stimuli.

    Parameters
    ----------
    traced_pool : dict of the traced pool (F, cat, fine)
    ci : int, the category
    second : int, the ImageNet class counted as positive
    factors : array of int, the root factors assigned to the category
    block : dict root factor -> slice, the fingerprint columns of that factor's child

    Returns
    -------
    (root factor, child factor, AUC) of the largest |AUC - 0.5|, or None when no factor of the
    category has a child.
    """
    best = None
    m = traced_pool["cat"] == ci
    for k in factors:
        if int(k) not in block:
            continue
        cols = block[int(k)]
        for j in range(cols.stop - cols.start):
            x = traced_pool["F"][m, cols.start + j]
            auc = roc_auc_score(traced_pool["fine"][m] == second, x)
            if best is None or abs(auc - 0.5) > abs(best[2] - 0.5):
                best = (int(k), j, float(auc))
    return best


def subcategory_results(P, fcat, block, fine_names):
    """The split of each category into its two classes, one module back.

    Related to Sec. 3.3 and Fig. 5b (sub-factors at L_9 separate groups within a category, e.g.
    jeep vs race car); the held-out AUCs computed here are not reported in the paper.

    Per category: over the children of the root factors assigned to it, the child factor that
    best separates the two traced classes on the traced images is fixed (with its sign) and its
    AUC is measured again on held-out images of those classes. The same rule on the classifier
    input (best single channel) is the reference.

    Parameters
    ----------
    P : dict of project_pools
    fcat : array of int, shape (K0,), category of every root factor
    block : dict root factor -> slice of fingerprint columns of its child
    fine_names : list of str, name of every ImageNet class

    Returns
    -------
    dict category -> dict with the chosen factors, the AUCs on the traced and held-out images
    and the stimulus counts.
    """
    traced_pool = P["traced"]
    held_out = {
        k: np.concatenate([P["val_rest"][k], P["train16"][k]]) for k in ["F", "fine", "cat"]
    }
    penult_held_out = np.concatenate([P["val_rest"]["pooled"][-1], P["train16"]["pooled"][-1]])
    out = {}
    for ci, c in enumerate(CATEGORY_NAMES):
        first, second = CATEGORY_CLASSES[c]

        # 1. the child factor chosen on the traced images
        best = best_child_factor(traced_pool, ci, second, np.where(fcat == ci)[0], block)
        if best is None:
            continue
        k, j, auc_traced = best
        col = block[k].start + j
        sign = 1 if auc_traced >= 0.5 else -1
        rec = dict(
            fine_classes=[fine_names[first], fine_names[second]],
            root_factor=k,
            child_factor=j,
            auc_traced=max(auc_traced, 1 - auc_traced),
        )

        # 2. its AUC on the held-out images of the two classes
        for name, d in [
            ("val_rest", P["val_rest"]),
            ("train16", P["train16"]),
            ("heldout", held_out),
        ]:
            m = np.isin(d["fine"], [first, second])
            y = d["fine"][m] == second
            auc = float("nan")
            if 0 < y.sum() < len(y):
                auc = float(roc_auc_score(y, sign * d["F"][m, col]))
            rec[f"auc_{name}"] = auc
            rec[f"n_{name}"] = int(m.sum())

        # 3. the same rule on the classifier input: the best single channel
        m = traced_pool["cat"] == ci
        X = representation(traced_pool, "penult")[m]
        y = traced_pool["fine"][m] == second
        aucs = np.array([roc_auc_score(y, X[:, u]) for u in range(X.shape[1])])
        u = int(np.argmax(np.abs(aucs - 0.5)))
        sign_u = 1 if aucs[u] >= 0.5 else -1
        mh = np.isin(held_out["fine"], [first, second])
        yh = held_out["fine"][mh] == second
        rec["penult_best_channel_auc_traced"] = float(max(aucs[u], 1 - aucs[u]))
        rec["penult_best_channel_auc_heldout"] = float(
            roc_auc_score(yh, sign_u * penult_held_out[mh, u])
        )
        out[c] = rec
        print(
            f"  sub {c:8s} {rec['fine_classes']}: root f{k} child f{j}  "
            f"AUC traced {rec['auc_traced']:.3f}  held-out {rec['auc_heldout']:.3f} "
            f"(val {rec['auc_val_rest']:.3f}, n={rec['n_val_rest']}; "
            f"train {rec['auc_train16']:.3f})   "
            f"penult best ch {rec['penult_best_channel_auc_traced']:.3f}"
            f" -> {rec['penult_best_channel_auc_heldout']:.3f}"
        )
    return out


def analyze(traced, P, fine_names):
    """The results of imagenet_heldout.json (all but n_new_classes).

    Parameters
    ----------
    traced : dict of trace_top2
    P : dict of project_pools
    fine_names : list of str, name of every ImageNet class

    Returns
    -------
    dict with round_trip_mean_corr, root_factor_category, lam_share, pools, strata,
    subcategory and conf_tertile_edges.
    """
    tree = traced["tree"]
    root = tree.root
    K0 = root.img_factors.shape[1]
    lam = np.asarray(root.lambdas, float)
    classes = np.arange(len(CATEGORY_NAMES))
    traced_pool = P["traced"]

    # 1. each root factor's category, from the traced loadings (the bundle's class profile):
    #    App. C.13, "each root factor taking the category it loads on most in the traced
    #    population"
    prof = figexport.class_profile(root, traced["cat"], classes)
    fcat = prof.argmax(1)
    print("root factor -> category:", [CATEGORY_NAMES[c] for c in fcat])
    without = [CATEGORY_NAMES[c] for c in classes if c not in fcat]
    print("categories without a root factor:", without)

    # 2. the children's blocks of the fingerprint (root first, then the children by path)
    kids = sorted(root.children, key=lambda c: c.path)
    off = np.cumsum([K0] + [c.img_factors.shape[1] for c in kids])
    block = {int(c.path[0]): slice(off[i], off[i + 1]) for i, c in enumerate(kids)}

    # 3. round trip (App. B.5 / App. C.7): the projected fingerprint of the traced stimuli against
    #    the tree's own, as a mean correlation; not the statistic of Fig. 6b (median cosine) and
    #    not quoted in the paper
    F_tree = extract_fingerprint_matrix(tree, np.arange(len(traced_pool["F"])))
    rt = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(traced_pool["F"], F_tree)])

    # 4. centroid classifiers fitted on the traced stimuli, one per representation
    clfs = {
        r: centroid_clf(representation(traced_pool, r), traced_pool["cat"], classes)
        for r in REPRESENTATIONS
    }
    readout = SimpleNamespace(lam=lam, fcat=fcat, clfs=clfs)

    out = dict(
        round_trip_mean_corr=float(rt),
        root_factor_category=[CATEGORY_NAMES[c] for c in fcat],
        lam_share=(lam / lam.sum()).tolist(),
        pools={},
        strata={},
        subcategory={},
    )

    # 5. every pool, and the two held-out validation pools together
    val_heldout = {
        k: np.concatenate([P["val_rest"][k], P["val_new"][k]])
        for k in ["F", "cat", "fine", "pred", "pred_cat", "conf"]
    }
    val_heldout["pooled"] = [
        np.concatenate([a, b]) for a, b in zip(P["val_rest"]["pooled"], P["val_new"]["pooled"])
    ]
    for name, d in {**P, "val_heldout": val_heldout}.items():
        out["pools"][name] = pool_results(name, d, readout)

    # 6. strata of the held-out validation images
    out["strata"], edges = strata_results(val_heldout, readout)
    out["conf_tertile_edges"] = edges.tolist()

    # 7. the within-category split one module back
    out["subcategory"] = subcategory_results(P, fcat, block, fine_names)
    return out


# ── the traced population (imagenet_traced.json) ──────────────────────────────


def class_shares(W, labels):
    """(K, n_classes): each factor's mean loading per class, divided by its sum over classes."""
    out = np.stack([W[labels == c].mean(0) for c in np.unique(labels)], axis=1)
    return out / (out.sum(1, keepdims=True) + 1e-12)


def max_rel(a, b):
    """Largest absolute difference of a and b relative to the largest |b|."""
    return float(np.abs(a - b).max() / np.abs(b).max())


def export_traced(traced):
    """The traced population: fine labels, categories and root loadings.

    Paper: the input of App. C.14 (ImageNet Class Mix, Fig. 10b,c); the split, the purities and
    the pairing null are computed from it in build_appendix_bundle.py.

    The 2-level tree must be the committed tree on the committed population; raises otherwise.

    Parameters
    ----------
    traced : dict of trace_top2

    Returns
    -------
    dict with fine, cat ((S,) lists), root_W ((S, K0)), lam ((K0,)), fine_ids, fine_names,
    category_names, source, and checks (the differences to the committed circuits bundle).
    """
    # 1. the 2-level tree and the committed bundle
    root = traced["tree"].root
    W = np.asarray(root.img_factors, float)
    lam = np.asarray(root.lambdas, float)
    fine = np.asarray(traced["fine"], int)
    cat = np.asarray(traced["cat"], int)
    bundle = committed_bundle("imagenet_cnn")
    node = bundle["nodes"][0]

    # 2. the tree must be the committed tree on the committed population
    profile_diff = class_shares(W, cat) - np.asarray(node["class_profile"])
    checks = {
        "cat_equals_stim_labels": bool(np.array_equal(cat, np.asarray(bundle["stim_labels"]))),
        "root_W_max_rel_diff": max_rel(W[np.asarray(node["stim_idx"])], node["img_factors"]),
        "lam_max_rel_diff": max_rel(lam, np.asarray(node["lam"], float)),
        "class_profile_max_abs_diff": float(np.abs(profile_diff).max()),
    }
    print(checks)
    if not checks["cat_equals_stim_labels"]:
        raise ValueError(f"categories differ from {CIRCUITS_BUNDLE}.stim_labels")
    if checks["root_W_max_rel_diff"] > 1e-3 or checks["lam_max_rel_diff"] > 1e-3:
        raise ValueError(f"root loadings or lambda differ from {CIRCUITS_BUNDLE}")
    if checks["class_profile_max_abs_diff"] > 1e-4:
        raise ValueError(f"class profile differs from {CIRCUITS_BUNDLE}")

    # 3. class names: ImageNet's own for the fine ids, the bundle's for the categories
    fine_ids = np.unique(fine)
    names = SqueezeNet1_1_Weights.IMAGENET1K_V1.meta["categories"]
    return {
        "source": f"data/cache/appendix/{TREE_CACHE} (imagenet_heldout.py --stage trace)",
        "fine": fine.tolist(),
        "cat": cat.tolist(),
        "root_W": W.tolist(),
        "lam": lam.tolist(),
        "fine_ids": fine_ids.tolist(),
        "fine_names": [names[i] for i in fine_ids],
        "category_names": list(bundle["category_names"]),
        "checks": checks,
    }


# ── entry point ───────────────────────────────────────────────────────────────


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--stage",
        default="analyze",
        choices=["trace", "project", "analyze"],
        help="the last stage to run (default: analyze, which writes the results)",
    )
    ap.add_argument("--out", help="write results and caches under this folder (a check run)")
    args = ap.parse_args(argv)
    use_output_dir(args.out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Context(exp=EXPERIMENTS["imagenet_cnn"], seed=0, device=device)
    traced = trace_top2(ctx)
    if args.stage == "trace":
        return
    val_ds = ctx["data"].val_ds
    leaves = category_leaves(val_ds.wnids)
    P = project_pools(ctx["model"], val_ds, traced, leaves, device)
    if args.stage == "project":
        return
    res = analyze(traced, P, fine_names=[names[0] for names in val_ds.classes])
    res["n_new_classes"] = {c: len(np.setdiff1d(leaves[c], ALL_FOCUS_IDX)) for c in CATEGORY_NAMES}
    write_results("imagenet_heldout", res, indent=1)
    traced_export = export_traced(traced)
    write_results("imagenet_traced", traced_export)
    n_stimuli, n_factors = np.shape(traced_export["root_W"])
    print(f"{n_stimuli} traced stimuli, {n_factors} root factors")


if __name__ == "__main__":
    main()
