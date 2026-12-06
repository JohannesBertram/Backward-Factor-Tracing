"""The numbers the figures and the checklist state, computed from the exported bundles. numpy only.

Paper: App. C.7 (Validation Suite): class purity (Eq. 11, Eq. 12), color spread, separability
(cosine silhouette); App. C.8 (Statistical Reporting): stimulus-bootstrap CIs, support-overlap
permutation null; App. C.14 (ImageNet class mix, pairing null); App. D / Fig. 11 (fingerprint
vs activations), Fig. 17 (fingerprint structure), Fig. 18 (OOD signature). The figure error bars
come from here (1,000 silhouette and 800 purity resamples, App. C.8). The bracketed CIs of the
text (2,000 resamples), the paired fingerprint-vs-activation intervals, the shuffled-label
purity null, the 20,000-permutation support-overlap p-values and the Wilcoxon tests are computed
in scripts/compute_checklist_stats.py (with helpers from here); the pruning tests in
src.export.bundles.pruning_bundle.
"""

import re

import numpy as np


def unit(X):
    """Rows of X scaled to unit Euclidean norm.

    Parameters
    ----------
    X : array, shape (n, d)

    Returns
    -------
    array, shape (n, d); a zero row stays zero (the norm is offset by 1e-12).
    """
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def unit_support(node):
    """lambda-weighted share of a node's incoming connection mass per input unit.

    Paper: App. C.8 ("Support-overlap permutation test": the even/odd support is the connection
    mass of the L2 node's excitatory factors on each unit, weighted by each factor's share of
    lambda); Fig. 12c. m[j] = sum_k (lambda_k / sum lambda) sum_i H_conn[(i, j), k], normalized
    to sum 1, with H_conn as stored (scaled by sqrt(lambda_k), App. B.4).
    """
    m = (node["lam_share"][:, None] * node["conn"]["in_mass"]).sum(0)
    return m / (m.sum() + 1e-12)


def support_overlap(S, n_shuffle=2000, seed=0):
    """Mean pairwise cosine between circuit supports, and a within-row shuffle null.

    Paper: App. C.8 ("Support-overlap permutation test"); Fig. 12c, Fig. 13c. Each circuit's
    support row is permuted across units, the mean pairwise support cosine recomputed. The
    default n_shuffle=2000 is not the paper's: its p-values use 20,000 permutations
    (scripts/compute_checklist_stats.py). The p-value itself is computed by the caller.

    The null keeps each circuit's mass distribution and only moves it to other
    units, so it answers "do the circuits avoid each other more than mass of this
    shape would by chance".
    """

    def mean_cos(M):
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        C = Mn @ Mn.T
        iu = np.triu_indices(len(M), 1)
        return float(C[iu].mean())

    rng = np.random.default_rng(seed)
    null = np.array([mean_cos(np.stack([rng.permutation(r) for r in S])) for _ in range(n_shuffle)])
    return mean_cos(S), null


def pca_fit(X):
    """2-D PCA basis of the (cosine-normalized) rows, via SVD. numpy only.

    Paper: the PCA panels of Fig. 11d,e,g,h (display only; no number in the text depends on it).

    Sign is canonicalized on each component's largest-magnitude loading, so the
    embedding of a given bundle always comes out the same way up.
    """
    U = unit(np.asarray(X, dtype=float))
    mu = U.mean(0)
    _, S, Vt = np.linalg.svd(U - mu, full_matrices=False)
    Vt = Vt[:2].copy()
    for j in range(len(Vt)):
        if Vt[j][np.argmax(np.abs(Vt[j]))] < 0:
            Vt[j] = -Vt[j]
    return mu, Vt, (S**2 / (S**2).sum())[:2]


def pca_apply(X, mu, Vt):
    return (unit(np.asarray(X, dtype=float)) - mu) @ Vt.T


def pca2(X):
    mu, Vt, evr = pca_fit(X)
    return pca_apply(X, mu, Vt), evr


def act_rep(D, which=-1):
    """The activation baseline stored next to the fingerprints, or None.

    Paper: App. D / Fig. 11 (the network's penultimate activations; App. C.7 "Separability").

    Written by `scripts/add_activation_baselines.py`; `aligned` says whether the
    rows are the very stimuli the fingerprints came from (then `index` selects
    them) or an independent sample of the same test set (then `labels` are its
    own).
    """
    act = D.get("act")
    if not act:
        return None
    rep = act["reps"][which]
    # the bundle names a hidden layer one index higher than the circuit figures do
    # (it counts the pixels as $L_1$), so shift it down to match what the reader sees
    label = re.sub(r"\$L_(\d)\$", lambda m: f"$L_{int(m.group(1)) - 1}$", str(rep["label"]))
    return dict(
        X=rep["X"],
        label=label,
        dim=int(rep["dim"]),
        aligned=bool(act.get("aligned", 0)),
        index=act.get("index"),
        labels=act.get("labels"),
    )


def fp_vs_act(D, fp_labels, which=-1):
    """(fingerprint X, labels) and (activation X, labels) over the same stimuli.

    Paper: App. C.8 ("Bootstrap confidence intervals": fingerprint and activations compared on
    the same stimuli). Only when the baseline is aligned; otherwise the activation rows are an
    independent sample of the same test set and the comparison is not paired.
    """
    rep = act_rep(D, which)
    if rep is None:
        return None
    if rep["aligned"]:
        F = np.asarray(D["fp"]["id"])
        idx = np.asarray(rep["index"])
        if len(idx) > len(F) and "id_index" in D["fp"]:
            # the act baseline covers the full traced population while the
            # fingerprint rows are a stimulus subsample (e.g. nb03): gather the
            # act rows at the fingerprint's own stimulus indices so both sides
            # describe the same stimuli, in the same order
            pos = np.searchsorted(idx, np.asarray(D["fp"]["id_index"]))
            return (F, np.asarray(fp_labels), np.asarray(rep["X"])[pos], np.asarray(fp_labels), rep)
        return (F[idx], np.asarray(fp_labels)[idx], rep["X"], np.asarray(fp_labels)[idx], rep)
    return (D["fp"]["id"], np.asarray(fp_labels), rep["X"], np.asarray(rep["labels"]), rep)


def cifar_rgb(D, x):
    """One (3, H, W) image -> (H, W, 3) in [0, 1].

    uint8 images (the shared stimulus pool / wavg are stored denormalized) just
    rescale; float images are undone with the bundle's normalization constants."""
    if np.asarray(x).dtype == np.uint8:
        return np.asarray(x, np.float32).transpose(1, 2, 0) / 255.0
    return np.clip(
        x * D["image_std"][:, None, None] + D["image_mean"][:, None, None], 0, 1
    ).transpose(1, 2, 0)


def top_stims(D, node, k=None):
    """A node's top-loading stimuli, gathered from the bundle's shared pool.

    New-format bundles store every needed stimulus once (``D['images']`` =
    dict(index, images uint8)) and per-node only ``top_idx``; old bundles carried
    per-node ``top_images`` — both render identically through here."""
    if "top_images" in node:
        t = node["top_images"]
        return t if k is None else t[k]
    idx = np.asarray(node["top_idx"])
    if k is not None:
        idx = idx[k]
    pool = D["images"]
    pos = np.searchsorted(np.asarray(pool["index"]), idx)
    return np.asarray(pool["images"])[pos]


def cnn_layers(NODES):
    """(layer_name, [nodes]) in trace order: output first, input last."""
    order, groups = [], {}
    for n in NODES:
        if n["layer_name"] not in groups:
            order.append(n["layer_name"])
            groups[n["layer_name"]] = []
        groups[n["layer_name"]].append(n)
    return [(name, groups[name]) for name in order]


def color_spread(D, imgs):
    """Color spread of a factor's top-stimulus set: the mean pairwise Euclidean
    distance between the stimuli's average RGB colors.

    Paper: App. C.7 ("Color spread"); Fig. 4c (number below each factor), Fig. 4e.

    Each stimulus is reduced to its mean color — a point in the RGB cube
    [0, 1]^3 — and the metric is the mean distance over all pairs of those
    points: exactly 0 when every top stimulus has the same average color (a
    color-coherent factor), growing as the top set spreads across colors (the
    black-to-white diagonal is the maximum, sqrt(3) ~ 1.73). Replaces an earlier
    octant-entropy spread whose 0.5-per-channel quantization made the score a
    boundary artifact — sets straddling neutral gray scored high and sets sitting
    just off it scored ~0, regardless of their actual color variation."""
    c = np.stack([cifar_rgb(D, im).mean((0, 1)) for im in imgs])  # (T, 3) in [0,1]
    if len(c) < 2:
        return 0.0
    d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    return float(d[np.triu_indices(len(c), k=1)].mean())


def cnn_depth_stats(D, seed=0):
    """Per layer: class purity of every factor and color spread of its top set,
    plus the matching chance / random-set references.

    Paper: App. C.7 ("Purity", Eq. 11, per factor; "Color spread"); Fig. 4d,e. The random-set
    reference of App. C.7 is the mean color spread of 300 sets of n_top stimuli drawn from the
    pooled top stimuli of all factors (with repeats across nodes).
    """
    rows = []
    for name, nodes in cnn_layers(D["nodes"]):
        pur = np.concatenate([n["class_profile"].max(1) for n in nodes])
        lam = np.concatenate([n["lam_share"] for n in nodes])
        spread = np.array(
            [color_spread(D, top_stims(D, n, k)) for n in nodes for k in range(n["n_factors"])]
        )
        rows.append(dict(layer=name, purity=pur, lam=lam, spread=spread))
    pool = np.concatenate(
        [top_stims(D, n).reshape(-1, *top_stims(D, n).shape[-3:]) for n in D["nodes"]]
    )
    rng = np.random.default_rng(seed)
    n_top = np.asarray(D["nodes"][0]["top_idx"]).shape[1]
    rand = np.mean(
        [color_spread(D, pool[rng.choice(len(pool), n_top, replace=False)]) for _ in range(300)]
    )
    return rows, float(rand)


def lam_weighted(v, w):
    """sum_k w_k v_k / sum_k w_k. Paper: App. C.7, Eq. 12 (w = lambda or its share)."""
    return float((v * w).sum() / w.sum())


def _purity_point_from_profile(D):
    """Per-layer lambda-weighted purity from the bundle's own precomputed
    class_profile — needs no per-stimulus labels. Used as the point estimate and
    as the CI fallback when aligned labels are unavailable.

    Paper: App. C.7, Eq. 11 per factor, Eq. 12 over all factors of a layer."""
    out = []
    for _name, nodes in cnn_layers(D["nodes"]):
        pur = np.concatenate([np.asarray(nd["class_profile"], float).max(1) for nd in nodes])
        lam = np.concatenate([np.asarray(nd["lam_share"], float) for nd in nodes])
        out.append(lam_weighted(pur, lam))
    return out


def purity_ci_by_layer(D, labels, n_boot=800, seed=0):
    """Per layer (output first): (point, lo, hi) of the lambda-weighted class
    purity with a 95% stimulus-bootstrap CI.

    Paper: App. C.7 ("Purity", Eq. 11, Eq. 12); App. C.8 ("Bootstrap confidence intervals":
    percentile CI, stimuli resampled with replacement; 800 resamples for the figure error bars
    of Fig. 4d and Fig. 5d, the default here). The lambda weighting pools every factor of every
    node at the layer. Reconstructs each factor's class
    profile from per-stimulus loadings + labels so the resample is honest.

    Labels must be aligned to the *circuit* tree's population. When they are not
    (e.g. the circuit and fingerprint trees now use different populations under the
    two-tree split), the per-node stim_idx cannot index them; we then fall back to
    the bundle's precomputed class_profile for the point estimate and return a
    zero-width CI, so the figure still renders the correct purity without error
    bars. Re-export the circuit bundle with `stim_labels` to restore the CI."""
    labels = np.asarray(labels)
    D_labels = D.get("stim_labels")  # circuit-tree's own labels, if exported
    if D_labels is not None:
        labels = np.asarray(D_labels)
    classes = np.unique(labels)
    # Can every node's stim_idx be indexed by these labels?
    max_idx = max(
        (
            int(np.asarray(nd["stim_idx"]).max())
            for _n, nds in cnn_layers(D["nodes"])
            for nd in nds
            if "stim_idx" in nd
        ),
        default=-1,
    )
    if max_idx >= len(labels):
        pts = _purity_point_from_profile(D)
        return [(p, p, p) for p in pts]
    rng = np.random.default_rng(seed)
    out = []
    for _name, nodes in cnn_layers(D["nodes"]):
        packs = []
        for nd in nodes:
            H = np.asarray(nd["img_factors"], float)
            lam = np.asarray(nd["lam_share"], float)
            lab = (
                labels[np.asarray(nd["stim_idx"])]
                if "stim_idx" in nd and H.shape[0] != len(labels)
                else labels
            )
            packs.append((H, lam, lab))
        joint = len({p[0].shape[0] for p in packs}) == 1

        # Eq. 12 on one (re)sample: per factor, Eq. 11 from the class means of its loadings
        # mu_{c,k} = mean_{s in c} W_stim[s, k]; when the nodes of a layer hold different
        # stimulus sets (not joint), each node is resampled on its own
        def wp(ridx):
            purs, lams = [], []
            for H, lam, lab in packs:
                if ridx is None:
                    Hs, labs = H, lab
                else:
                    r = ridx if joint else rng.integers(0, len(lab), len(lab))
                    Hs, labs = H[r], lab[r]
                prof = np.zeros((H.shape[1], len(classes)))
                for j, c in enumerate(classes):
                    m = labs == c
                    if m.any():
                        prof[:, j] = Hs[m].mean(0)
                prof = prof / (prof.sum(1, keepdims=True) + 1e-12)
                purs.append(prof.max(1))
                lams.append(lam)
            return lam_weighted(np.concatenate(purs), np.concatenate(lams))

        # point estimate on all stimuli, then the 2.5 / 97.5 percentiles of the resamples
        point = wp(None)
        n0 = packs[0][0].shape[0]
        vals = np.array([wp(rng.integers(0, n0, n0) if joint else True) for _ in range(n_boot)])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out.append((point, float(lo), float(hi)))
    return out


def cosine_silhouette(X, labels):
    """Mean silhouette under cosine distance — numpy only (no sklearn in figures).

    Paper: App. C.7 ("Separability": silhouette of the l2-normalized codes) and App. B.8.
    """
    U = unit(np.asarray(X, float))
    Dm = 1.0 - U @ U.T
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    out = np.empty(len(labels))
    for i in range(len(labels)):
        same = labels == labels[i]
        n_same = same.sum()
        a = (Dm[i, same].sum() / (n_same - 1)) if n_same > 1 else 0.0
        b = min(Dm[i, labels == c].mean() for c in uniq if c != labels[i])
        out[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(out.mean())


def _sil_from_counts(Dm, yidx, C, w):
    """Silhouette of a bootstrap resample given as per-row draw counts w (implementation
    shortcut, not in the paper): a row drawn w times enters with weight w, its copies at distance
    0; equal to the silhouette of the resampled rows."""
    Wmat = np.zeros((len(w), C))
    for c in range(C):
        Wmat[yidx == c, c] = w[yidx == c]
    M = Dm @ Wmat
    Nc = Wmat.sum(0)
    own = M[np.arange(len(w)), yidx]
    a = np.where(Nc[yidx] > 1, own / np.maximum(Nc[yidx] - 1, 1), 0.0)
    Mmean = M / np.maximum(Nc[None, :], 1e-12)
    Mmean[np.arange(len(w)), yidx] = np.inf
    b = Mmean.min(1)
    denom = np.maximum(a, b)
    s = np.where(denom > 0, (b - a) / denom, 0.0)
    tot = w.sum()
    return float((w * s).sum() / tot) if tot > 0 else 0.0


def silhouette_ci(X, labels, n_boot=1000, seed=0):
    """(point, lo, hi): cosine silhouette with a 95% percentile stimulus-bootstrap
    CI. Matches cosine_silhouette exactly at w=1.

    Paper: App. C.8 ("Bootstrap confidence intervals"; 1,000 resamples for the figure error
    bars, the default here); Fig. 11i. Two calls with the same seed and the same n draw the
    same stimulus indices, so embedding_stats' fingerprint and activation intervals share
    their resamples.
    """
    U = unit(np.asarray(X, float))
    Dm = 1.0 - U @ U.T
    np.clip(Dm, 0, 2, out=Dm)
    np.fill_diagonal(Dm, 0.0)
    uniq, yidx = np.unique(np.asarray(labels), return_inverse=True)
    C, n = len(uniq), len(yidx)
    point = _sil_from_counts(Dm, yidx, C, np.ones(n))
    rng = np.random.default_rng(seed)
    vals = np.array(
        [
            _sil_from_counts(
                Dm, yidx, C, np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            )
            for _ in range(n_boot)
        ]
    )
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def imagenet_depth_purity(D):
    """Per layer (output first): class purity of every factor and its lambda share.

    Paper: App. C.7, Eq. 11 (purity) with the lambda shares for Eq. 12; Fig. 5d (classes are the
    eight super-categories).

    Purity is a factor's largest category share; 1/n_categories if it fires for
    every category equally, 1 if for a single one.
    """
    rows = []
    for name, nodes in cnn_layers(D["nodes"]):
        pur = np.concatenate([n["class_profile"].max(1) for n in nodes])
        lam = np.concatenate([n["lam_share"] for n in nodes])
        rows.append(dict(layer=name, purity=pur, lam=lam))
    return rows


def _cos_to_mean(X):
    """Mean cosine of each fingerprint to its set's mean — how tightly a condition
    collapses onto a single fingerprint (1 = one point, lower = spread out).

    Paper: Fig. 18a."""
    U = unit(np.asarray(X, float))
    m = unit(U.mean(0, keepdims=True))
    return float((U @ m.T).mean())


def ood_signature_one(name, D):
    """The OOD signature of one model: how far each condition collapses, and how
    close its mean fingerprint sits to a trained-class centroid. Near-OOD is the
    model's held-out real distribution (held-out digits / Fashion-MNIST /
    CIFAR-100); the pretrained SqueezeNet ships none, so its near bars are absent.

    Paper: Fig. 18a (collapse_*) and Fig. 18b (cent_*: maximum cosine to a trained-class
    centroid). For the near- and far-OOD conditions cent_* uses the condition's mean
    fingerprint; cent_id is the mean of the maximum cosines of about 80 single
    in-distribution fingerprints (every max(1, len(X) // 80)-th one), as the caption states."""
    fp = D["fp"]
    y = np.asarray(fp["id_targets"])
    X = unit(np.asarray(fp["id"], float))
    cents = unit(np.stack([X[y == c].mean(0) for c in np.unique(y)]))

    def maxc(v):
        return float((unit(np.asarray(v, float)[None]) @ cents.T).max())

    near = fp.get("ood")
    if near is None:
        near = fp.get("fmnist")
    far = fp["far"]
    out = dict(
        name=name,
        collapse_id=_cos_to_mean(fp["id"]),
        collapse_far=float(np.mean([_cos_to_mean(f["F"]) for f in far])),
        cent_far=float(np.mean([maxc(np.asarray(f["F"]).mean(0)) for f in far])),
        cent_id=float(np.mean([maxc(X[i]) for i in range(0, len(X), max(1, len(X) // 80))])),
    )
    if near is not None:
        near = np.asarray(near, float)
        out["collapse_near"] = _cos_to_mean(near)
        out["cent_near"] = maxc(near.mean(0))
    else:
        out["collapse_near"] = out["cent_near"] = None
    return out


def nodes_by_path(D):
    """The exported nodes of a circuits bundle, keyed by their path p from the root (Sec. 2.3)."""
    return {tuple(int(i) for i in n["path"]): n for n in D["nodes"]}


# ── the stats bundle of an experiment: what its figures state, computed once ──


def representation_stats(X, labels):
    """PCA embedding and class silhouette of one representation of the stimuli.

    Paper: App. D / Fig. 11d,e,g,h (PCA) and Fig. 11i (silhouette with bootstrap CI).

    Parameters
    ----------
    X : array, shape (n, d), one row per stimulus
    labels : array, shape (n,), class of each stimulus

    Returns
    -------
    dict with coords (n, 2) and evr (2,) from pca2, labels (n,), dim (d), sil (cosine
    silhouette) and sil_ci with point, lo, hi from silhouette_ci (1000 resamples, seed 0).
    """
    coords, evr = pca2(X)
    point, lo, hi = silhouette_ci(X, labels)
    return {
        "coords": coords,
        "evr": evr,
        "labels": np.asarray(labels),
        "dim": int(np.asarray(X).shape[1]),
        "sil": cosine_silhouette(X, labels),
        "sil_ci": {"point": point, "lo": lo, "hi": hi},
    }


def embedding_stats(D):
    """Embeddings and silhouettes of the fingerprint and of the activation baseline.

    Paper: App. D, Fig. 11d-i (fingerprint vs penultimate activations at native dimension);
    the fingerprint is Eq. 5 (Sec. 2.4).

    Parameters
    ----------
    D : dict, a fingerprints bundle

    Returns
    -------
    dict with fp (the in-distribution fingerprints by class) and, when the bundle carries an
    activation baseline, fp_matched and act: the fingerprint and the activations over the same
    stimuli (fp_vs_act); act also has aligned (1 when its rows are the fingerprint's stimuli),
    label (the baseline's display name) and the baseline's own dim.
    """
    fp = D["fp"]
    out = {"fp": representation_stats(fp["id"], fp["id_targets"])}
    matched = fp_vs_act(D, fp["id_targets"])
    if matched is not None:
        Xf, lf, Xa, la, rep = matched
        out["fp_matched"] = representation_stats(Xf, lf)
        out["act"] = representation_stats(Xa, la)
        out["act"]["aligned"] = int(rep["aligned"])
        out["act"]["label"] = str(rep["label"])
        out["act"]["dim"] = int(rep["dim"])
    return out


def geometry_stats(D, label_key, parity):
    """Cosine silhouette of the in-distribution fingerprints by fine class, and by parity.

    Paper: Fig. 17a-e (parity and digit silhouettes of the two parity models, class silhouette
    of the others).

    Parameters
    ----------
    D : dict, a fingerprints bundle
    label_key : str, the key of D['fp'] holding the fine labels (id_digits or id_targets)
    parity : bool, also report the silhouette by id_targets % 2

    Returns
    -------
    dict with sil and sil_coarse (None without parity)
    """
    fp = D["fp"]
    X = np.asarray(fp["id"], float)
    sil_coarse = None
    if parity:
        sil_coarse = cosine_silhouette(X, np.asarray(fp["id_targets"]) % 2)
    return {"sil": cosine_silhouette(X, np.asarray(fp[label_key])), "sil_coarse": sil_coarse}


def ood_stats(D):
    """The OOD signature of one model (ood_signature_one), without the display name."""
    out = ood_signature_one("", D)
    del out["name"]
    return out


def depth_stats(rows, D, labels):
    """Per-layer purity summaries shared by the two conv models.

    Paper: App. C.7, Eq. 12 per layer, with the App. C.8 bootstrap CI; Fig. 4d, Fig. 5d.

    Parameters
    ----------
    rows : list of dict with purity (F,) and lam (F,) per layer, output first
    D : dict, the circuits bundle the rows come from
    labels : array, shape (N,), stimulus labels for the purity bootstrap

    Returns
    -------
    dict with layers (the rows), purity_weighted (L,) the lambda-weighted purity per layer,
    and purity_ci (L, 3) with point, lo, hi from purity_ci_by_layer (800 resamples, seed 0).
    """
    return {
        "layers": rows,
        "purity_weighted": [lam_weighted(row["purity"], row["lam"]) for row in rows],
        "purity_ci": np.array(purity_ci_by_layer(D, labels)),
    }


def node_color_spread(D):
    """Color spread of every factor's top stimuli, per node of a circuits bundle.

    Paper: App. C.7 ("Color spread"); the per-factor numbers of Fig. 4c.

    Returns
    -------
    dict path key ('0-2-1', the root is 'root') -> (K,) color_spread of the node's factors
    """
    out = {}
    for node in D["nodes"]:
        key = "-".join(str(int(i)) for i in node["path"]) or "root"
        out[key] = [color_spread(D, top_stims(D, node, k)) for k in range(node["n_factors"])]
    return out


def support_stats(D):
    """Input-unit support of each class circuit of an MLP circuits bundle.

    Paper: Fig. 12c, App. C.8 (support-overlap test, 8x4x2 MLP): the support of the node at path
    (k,) below root factor k, over its input units (the L1 units).

    Returns
    -------
    array, shape (n_circuits, n_units): unit_support of the node below each circuit's root factor
    """
    nodes = nodes_by_path(D)
    return np.stack([unit_support(nodes[(int(c["k"]),)]) for c in D["circuits"]])


def support_overlap_stats(support):
    """Mean pairwise cosine between circuit supports and its shuffle null (2000 shuffles, seed 0).

    Paper: App. C.8 ("Support-overlap permutation test"), Fig. 13c (digit MLP, called by the
    pipeline on the digit-MLP support). The paper's null uses 20,000 permutations
    (scripts/compute_checklist_stats.py); the 2,000 here only feed the stats bundle.

    Returns
    -------
    dict with observed, null_mean and null (2000,)
    """
    observed, null = support_overlap(support)
    return {"observed": observed, "null_mean": float(null.mean()), "null": null}


# ── the stats of the appendix experiments: the ImageNet class mix ──


def _pairings(n):
    """Every split of the classes 0..n-1 into n/2 unordered pairs.

    Paper: App. C.14 (all 2,027,025 = 15!! pairings of the 16 classes, enumerated exactly).

    Returns
    -------
    array, shape ((n - 1)!!, n // 2, 2), int16: within a pairing the pairs are ordered by their
    first class and each pair holds its smaller class first
    """
    out = []

    def extend(rest, pairs):
        if not rest:
            out.append(pairs)
            return
        # the smallest remaining class pairs with each of the others in turn
        for i in range(1, len(rest)):
            extend(rest[1:i] + rest[i + 1 :], pairs + [(rest[0], rest[i])])

    extend(list(range(n)), [])
    return np.array(out, dtype=np.int16).reshape(len(out), n // 2, 2)


def _pairing_purity(M, counts, w, pairs):
    """Lambda-weighted coarse purity of the root factors under each pairing of the fine classes.

    Paper: App. C.14 (pairing null), Fig. 10c; Eq. 11-12 with the pairs as classes.

    Parameters
    ----------
    M : array, shape (K, F), mean loading of each factor on each fine class
    counts : array, shape (F,), stimuli per fine class
    w : array, shape (K,), lambda shares
    pairs : array, shape (P, G, 2), pairings from _pairings

    Returns
    -------
    array, shape (P,)
    """
    a = pairs[..., 0]
    b = pairs[..., 1]
    # a pair's mean loading is the count-weighted mean of its two fine means: the mean over the
    # pair's stimuli
    G = (counts[a] * M[:, a] + counts[b] * M[:, b]) / (counts[a] + counts[b])
    P = G / (G.sum(2, keepdims=True) + 1e-12)
    return (w[:, None] * P.max(2)).sum(0)


def imagenet_class_mix(W, lam, fine, cat, chunk=100_000):
    """How the ImageNet root factors divide their loading among fine classes, with a pairing null.

    Paper: App. C.14 (ImageNet Class Mix): category share, split and the pairing null
    (p < 1e-6); Fig. 10b,c.

    The null scores every split of the fine classes into pairs by the lambda-weighted coarse
    purity it would give; p_pairing is the share at least as pure as the true categories.

    Parameters
    ----------
    W : array, shape (N, K), root loadings per stimulus and factor, >= 0
    lam : array, shape (K,), factor informativities, > 0
    fine : array, shape (N,), fine class per stimulus (any int ids)
    cat : array, shape (N,), category per stimulus
    chunk : int, pairings scored at once (memory only)

    Returns
    -------
    dict with fine_ids (F,), fine_profile (K, F), coarse_profile (K, C), category (K,),
    split (K,), lam_share (K,), purity_coarse, purity_fine, split_weighted, n_pairings, n_ge,
    p_pairing, null_mean, null_max, null_quantiles (4,) at 0.5/0.95/0.99/0.999, chance_coarse,
    chance_fine; profile columns follow the sorted fine and category ids, and category is the
    index of each factor's category among the sorted category ids

    Assumes
    -------
    every factor has positive loading on some stimulus of every category it is assigned to

    Notes
    -----
    split does not require a factor to be specific to its category: a factor spread over all
    classes can have split near 0.5; read it next to the factor's largest category share.
    Exact ties between pairings hold only with equal counts per fine class (the 1e-12 in the
    normalization differs per pairing otherwise). The overlap check in step 1 misses overlaps
    when there are more categories than half the fine classes.
    """
    # 1. check that the categories pair the fine classes
    W = np.asarray(W, float)
    fine = np.asarray(fine)
    cat = np.asarray(cat)
    fine_ids, fi = np.unique(fine, return_inverse=True)
    cat_ids, ci = np.unique(cat, return_inverse=True)
    members = [np.unique(fi[ci == c]) for c in range(len(cat_ids))]
    if any(len(m) != 2 for m in members):
        raise ValueError("every category must hold exactly two fine classes")
    if len(np.unique(np.concatenate(members))) != len(fine_ids):
        raise ValueError("a fine class appears in two categories")

    # 2. mean loading per class and the profiles (rows sum to 1, as figexport.class_profile):
    # App. C.14, fine-class shares over the 16 classes and category shares over the eight
    counts = np.bincount(fi).astype(float)
    M = np.stack([W[fi == f].mean(0) for f in range(len(fine_ids))], axis=1)
    Mc = np.stack([W[ci == c].mean(0) for c in range(len(cat_ids))], axis=1)
    fine_profile = M / (M.sum(1, keepdims=True) + 1e-12)
    coarse_profile = Mc / (Mc.sum(1, keepdims=True) + 1e-12)
    lam_share = np.asarray(lam, float) / np.sum(lam)

    # 3. per factor: its category and the share of the weaker fine class within it (App. C.14:
    # split = smaller fine-class share / sum of the two shares, 0 one class only, 0.5 both)
    category = coarse_profile.argmax(1)
    split = np.empty(len(category))
    for k, c in enumerate(category):
        m = M[k, members[c]]
        split[k] = m.min() / m.sum()

    # 4. purity of every pairing, the true one located among them; p = share of pairings at
    # least as pure as the true categories (the true pairing included)
    pairs = _pairings(len(fine_ids))
    true = np.array(sorted(tuple(int(i) for i in m) for m in members))
    true_idx = int(np.flatnonzero((pairs == true).all(axis=(1, 2)))[0])
    null = np.concatenate(
        [
            _pairing_purity(M, counts, lam_share, pairs[s : s + chunk])
            for s in range(0, len(pairs), chunk)
        ]
    )
    # the true pairing counts itself; compared on the null's own computation
    n_ge = int((null >= null[true_idx]).sum())

    return {
        "fine_ids": fine_ids,
        "fine_profile": fine_profile,
        "coarse_profile": coarse_profile,
        "category": category,
        "split": split,
        "lam_share": lam_share,
        "purity_coarse": lam_weighted(coarse_profile.max(1), lam_share),
        "purity_fine": lam_weighted(fine_profile.max(1), lam_share),
        "split_weighted": lam_weighted(split, lam_share),
        "n_pairings": len(pairs),
        "n_ge": n_ge,
        "p_pairing": n_ge / len(pairs),
        "null_mean": float(null.mean()),
        "null_max": float(null.max()),
        "null_quantiles": np.quantile(null, [0.5, 0.95, 0.99, 0.999]),
        "chance_coarse": 1 / len(cat_ids),
        "chance_fine": 1 / len(fine_ids),
    }
