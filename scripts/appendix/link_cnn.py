"""Link test for the CIFAR-10 CNN: classifier factor k and its child at the last conv layer.

Paper: App. C.9 (Links Between Layers), Table 3 (CNN column, 13 classifier -> conv4 links) and
Fig. 7b (13 x 13 drops at 0.5% of conv4). As in link_mlp.py the paper's M1 (held-out AUC) is M2
here and the paper's M2 (causal own drop and specificity) is M4 here (dominant-set drops; Table 3
at the first count, 0.5% of conv4). M0, M1 (channel overlap), M3, the uniform fits, the seed
refits and the pi-weighted drops are diagnostics the paper does not report.

Fits. The classifier node (k_max 14) and its conv children (k_max 10, tau 0, average pooling)
are refit with the cnn_cifar settings; below the root only the positive arbor is factorized (the
trace follows the positive factors). Controls per child: seed (random init; for the children
SEED_CHILDREN only), perm (the child's weights pi permuted over stimuli), ho_* (fit on a 70%
stimulus split), and one conv fit under uniform weights, shared by all children. Cached in
data/cache/appendix/cnn_fits/ (about 5 h; the uniform fit alone 2 h).

Every one of the K* = 13 classifier factors gets a child here (the experiment's tree follows
all of them too, B_L = 14 >= K*; Table 1). Children are fit on J+ only (App. C.9), while the
trace fits J- at every node (App. B.1); the paper's M2 ranks by the positive connection factors
only.

Links, as link_mlp.py, adapted to the conv / fc boundary. The parent reads the 256 globally
pooled conv channels; a conv child's drive profile is its arbor mass per output channel.
  M0  routing sharpness of each child's weights
  M1  cosine of the parent factor's read profile and the child's drive profile
  M2  how well a child's basis reconstructs held-out stimuli routed to it against the others
  M3  agreement of a child's factors with refits, permuted-weight and uniform fits
  M4  parent-factor drop when the child's top conv weights are pruned (kernel weights flattened
      to (C_out, C_in * 3 * 3); the real BN -> ReLU -> max-pool -> global-pool path gives the
      classifier input)
A uniform fit that is not in the cache is reported as NaN (None for the per-factor best match);
seed and permuted fits that are missing are left out of their means. The uniform fit is the
same for every child, so its specificity (own minus the mean of the others) averages to 0 over
the children by construction; only its per-child values and its own-factor values say something.

Writes logs/results/appendix/link_cnn.json.
Usage: link_cnn.py [--fits-only] [--only SUBSTR] [--skip SUBSTR] [--out DIR]
       (--only and --skip run a part of the fits and stop, to split them over several jobs)
"""

import argparse
import pickle
import time
from types import SimpleNamespace

import numpy as np
import torch
from common import (
    CNN_K_MAX,
    best_match,
    cache_dir,
    cos,
    dominant_mask,
    fast_nnls,
    fit_conv_pos,
    heldout_split,
    load_cnn,
    matched_cos,
    parent_pis,
    record,
    summarize,
    use_output_dir,
    write_results,
)
from sklearn.metrics import roc_auc_score

from src.core.arbors import compute_conv_joint_arbors
from src.core.trace import trace_single_layer

CONV, FC = "features.12", "classifier"  # the records of the link's child and parent
# App. C.9: 2 perm refits per link for the paper's M2, 1 for its M1; seed refits not reported
N_PERM, N_PERM_HO, SEED_CHILDREN = 2, 1, (0, 1, 2, 3)
# fits run in this order: the children, their held-out fits, the uniform fits, then the controls
FIT_ORDER = ("actual", "ho_actual", "uniform", "ho_uniform", "perm0", "ho_perm0", "seed1", "perm1")
PRUNE_FRACTIONS = (0.005, 0.01, 0.02, 0.05)  # Table 3 and Fig. 7b use the first, 0.5% of conv4
N_RANDOM = 5
NAN = float("nan")


# ── the fits ──────────────────────────────────────────────────────────────────


def fit_path(name):
    return cache_dir("cnn_fits") / f"{name}.pkl"


def load_fit(name):
    """A cached fit: (img_f, con_f, lams) of a conv fit, trace_single_layer's tuple for root."""
    with open(fit_path(name), "rb") as f:
        return pickle.load(f)


def load_fit_or_none(name):
    return load_fit(name) if fit_path(name).exists() else None


def fits_of(k, kind):
    """The cached fits of child k whose name starts with `kind` ('perm', 'ho_perm', 'seed')."""
    prefix = f"c{k}_{kind}"
    names = sorted(p.stem for p in cache_dir("cnn_fits").iterdir() if p.name.startswith(prefix))
    return [load_fit(name) for name in names]


def cached_fit(name, fit):
    """The fit called `name` from the cache, or computed by fit() and cached."""
    if fit_path(name).exists():
        return load_fit(name)
    t = time.time()
    res = fit()
    with open(fit_path(name), "wb") as f:
        pickle.dump(res, f)
    print(f"{name}: K={len(res[2])}  {time.time() - t:.0f}s", flush=True)
    return res


def fit_root(acts):
    """The classifier node under uniform weights, as the trace fits it (cached as 'root').

    Paper: Alg. 1, line 12: Trace(L, 1, []) at the root (pi = 1, no v_hat normalization, no
    gate; App. B.1), J+ and J- by AutoNMF up to k_max = 14 (App. B.3, Table 1).
    """
    fc = record(acts, FC)
    return cached_fit(
        "root",
        lambda: trace_single_layer(
            fc.weight, fc.input, np.ones(acts.n), k_max=CNN_K_MAX["fc"], layer_type="fc"
        ),
    )


def root_pis(root):
    """The weights the trace passes to the child of every classifier factor, K arrays (N,).

    Paper: Sec. 2.3, Eq. 4 (via common.child_weights).
    """
    node = SimpleNamespace(weighting="img_selectivity", img_factors=root[0], lambdas=root[2])
    return parent_pis(node)


def fit_jobs(pis, train):
    """(name, stimulus weights, fit arguments) of every conv fit, in the order FIT_ORDER.

    Paper: App. C.9: the child (pi), its perm controls (pi permuted over stimuli) and the held-out
    fits on the 70% split; the uniform fits are a diagnostic.

    Parameters
    ----------
    pis : list of K arrays, shape (N,), the children's weights
    train : array of bool, shape (N,), the stimuli of the held-out fits' training split
    """
    half = np.full(len(train), 0.5)
    jobs = [("L4_uniform", half, {}), ("L4_ho_uniform", half * train, {})]
    for k, pi in enumerate(pis):
        rng = np.random.default_rng(2000 + k)
        perms = [rng.permutation(pi) for _ in range(N_PERM)]
        jobs.append((f"c{k}_actual", pi, {}))
        jobs.append((f"c{k}_ho_actual", pi * train, {}))
        if k in SEED_CHILDREN:
            jobs.append((f"c{k}_seed1", pi, {"seed": 1, "init": "random"}))
        for r in range(N_PERM):
            jobs.append((f"c{k}_perm{r}", perms[r], {}))
        for r in range(N_PERM_HO):
            jobs.append((f"c{k}_ho_perm{r}", perms[r] * train, {}))
    return sorted(jobs, key=lambda job: FIT_ORDER.index(job[0].split("_", 1)[1]))


def run_fits(acts, only="", skip=""):
    """Compute and cache every fit that is missing.

    only, skip : str, run only the conv fits whose name contains `only` / does not contain
    `skip` (to split the work over several jobs); the root is always fit
    """
    conv = record(acts, CONV)
    root = fit_root(acts)
    train = heldout_split(acts.targets)
    for name, sw, fit_args in fit_jobs(root_pis(root), train):
        if (skip and skip in name) or only not in name:
            continue
        cached_fit(
            name,
            lambda: fit_conv_pos(conv.weight, conv.input, sw, CNN_K_MAX["conv4"], **fit_args),
        )
    print("done")


# ── the link measures ─────────────────────────────────────────────────────────


def check_against_top2(con_r, child):
    """Agreement with the 2-level tree of cnn_top2.py, or None when it is not cached.

    A consistency check of the refits against the traced tree; not in the paper.

    Returns
    -------
    dict with root (matched cosine of the classifier factors) and children (one per followed
    factor, matched cosine of the conv factors)
    """
    path = cache_dir() / "cnn_top2.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        tree = pickle.load(f)["tree"]
    ref = {c.factor_idx: c for c in tree.root.children}
    check = {
        "root": matched_cos(con_r, tree.root.connection_factors),
        "children": [
            matched_cos(child[k][1], ref[k].connection_factors)
            for k in range(len(child))
            if k in ref
        ],
    }
    print(
        "check vs the cnn_top2 tree: root",
        round(check["root"], 4),
        "children min",
        round(min(check["children"]), 4),
    )
    return check


def routing_sharpness(pis, routed, targets):
    """M0: per child, how many stimuli it gets and how its weights concentrate on one class.

    Diagnostic, not reported in the paper; its n_routed (dominant-set size) decides which links
    enter the paper's M2 (at least 20, summarize_links.py) and its top_class names the rows and
    columns of Fig. 7b.
    """
    N = len(targets)
    M0 = []
    for k, pi in enumerate(pis):
        by_cls = np.array([pi[targets == c].mean() for c in range(10)])
        M0.append(
            {
                "child": f"c{k}",
                "n_routed": int(routed[k].sum()),
                "n_pi_ge_half": int((pi >= 0.5).sum()),
                "ess_frac": float(pi.sum() ** 2 / (pi**2).sum() / N),
                "top_class": int(by_cls.argmax()),
                "mean_pi_top_class": float(by_cls.max()),
                "mean_pi_other_classes": float(np.delete(by_cls, by_cls.argmax()).mean()),
            }
        )
    print(
        "M0 routed counts",
        [m["n_routed"] for m in M0],
        " ESS/N",
        np.round([m["ess_frac"] for m in M0], 2),
    )
    print(
        "   top class",
        [m["top_class"] for m in M0],
        " mean pi top class",
        np.round([m["mean_pi_top_class"] for m in M0], 2),
    )
    return M0


def channel_overlap(con_r, child, unif, W_fc, n_channels, gamma):
    """M1: cosine of each parent factor's read profile with each child's drive profile.

    Diagnostic, not reported in the paper.

    Parameters
    ----------
    con_r : array, shape (10 * 256, K), the classifier factors
    child : list of K conv fits; unif : the uniform conv fit or None
    W_fc : array, shape (10, 256); n_channels : 256, the conv layer's output channels
    gamma : array, shape (256,), the weights of the batch norm behind the conv layer
    """
    K = len(child)
    reads = [con_r[:, k].reshape(W_fc.shape).sum(0) for k in range(K)]

    def drive(fit):
        # arbor mass per output channel: connection factors scaled by their total loading
        img_f, con_f = fit[0], fit[1]
        return (con_f * img_f.sum(0)).reshape(n_channels, -1, con_f.shape[1]).sum((1, 2))

    def spec_of(dv, i):
        other = np.mean([cos(r, dv) for j, r in enumerate(reads) if j != i])
        return cos(reads[i], dv) - other

    M = np.array([[cos(r, drive(c)) for c in child] for r in reads])
    spec = [spec_of(drive(child[i]), i) for i in range(K)]
    spec_perm = [[spec_of(drive(f), i) for f in fits_of(i, "perm")] for i in range(K)]
    spec_unif = [spec_of(drive(unif), i) if unif is not None else NAN for i in range(K)]
    own_perm = [summarize([cos(reads[i], drive(f)) for f in fits_of(i, "perm")]) for i in range(K)]
    own_unif = [cos(reads[i], drive(unif)) if unif is not None else NAN for i in range(K)]
    print(
        "M1 own cos",
        np.round(np.diag(M), 2),
        "\n   specificity",
        np.round(spec, 2),
        "\n   perm",
        np.round([np.mean(x) for x in spec_perm], 2),
        "\n   uniform",
        np.round(spec_unif, 2),
        f"\n   BN gamma < 0: {(gamma < 0).mean():.3f}",
    )
    return {
        "matrix_parent_x_child": M.tolist(),
        "diag": np.diag(M).tolist(),
        "specificity": spec,
        "specificity_perm": [summarize(x) for x in spec_perm],
        "specificity_uniform": spec_unif,
        "own_perm": own_perm,
        "own_uniform": own_unif,
        "frac_bn_gamma_negative": float((gamma < 0).mean()),
    }


def heldout_specificity(conv, test, routed, ho_unif):
    """M2: how well each child's held-out basis reconstructs the test stimuli routed to it.

    Paper: App. C.9, measure M1 (held-out), Table 3 row "M1 held-out AUC" (CNN: 0.95 vs 0.45
    perm, over the 10 of 13 links with at least 20 held-out dominant stimuli): NNLS fit R^2 of
    each held-out stimulus's arbor on the child's basis (App. B.5, Eq. 10), AUC for the dominant
    set against the rest. The sibling AUC and the uniform basis are not reported.

    Parameters
    ----------
    conv : LayerRecord of the last conv layer
    test : array of bool, shape (N,), the stimuli the held-out fits did not see
    routed : list of K arrays of bool, shape (N,), the stimuli each child dominates
    ho_unif : the held-out uniform conv fit or None
    """
    K = len(routed)
    n_test = int(test.sum())
    # App. B.6 conv arbor of the held-out stimuli, J+ only; a constant per-row weight (0.5: inputs
    # normalized, no gate) does not change a row's fit R^2
    J = compute_conv_joint_arbors(conv.weight, conv.input[test], np.full(n_test, 0.5))
    J = np.clip(J, 0, None).astype(np.float64)
    J_norm = (J**2).sum(1) + 1e-12

    def fit_score(con_f):
        # (n_test,) share of each stimulus's arbor that the basis reconstructs (NNLS)
        x = fast_nnls(con_f, J)
        return 1 - ((J - x @ con_f.T) ** 2).sum(1) / J_norm

    s_unif = fit_score(ho_unif[1]) if ho_unif is not None else np.full(n_test, NAN)
    S = [fit_score(load_fit(f"c{k}_ho_actual")[1]) for k in range(K)]
    M2 = []
    for k in range(K):
        y = routed[k][test]
        other = np.any([routed[j][test] for j in range(K) if j != k], 0) & ~y
        both = y | other
        perm_auc = [roc_auc_score(y, fit_score(f[1])) for f in fits_of(k, "ho_perm")]
        M2.append(
            {
                "child": f"c{k}",
                "auc": float(roc_auc_score(y, S[k])),
                "auc_vs_sibling_routed": float(roc_auc_score(y[both], S[k][both])),
                "auc_perm": summarize(perm_auc),
                "auc_uniform": float(roc_auc_score(y, s_unif)) if ho_unif is not None else NAN,
                "n_pos": int(y.sum()),
            }
        )
    own = np.array([[float(S[i][routed[j][test]].mean()) for j in range(K)] for i in range(K)])
    unif_own = [float(s_unif[routed[j][test]].mean()) for j in range(K)]
    print(
        "M2 AUC",
        np.round([m["auc"] for m in M2], 2),
        "\n   vs sibling",
        np.round([m["auc_vs_sibling_routed"] for m in M2], 2),
        "\n   perm",
        np.round([m["auc_perm"]["mean"] for m in M2], 2),
        "\n   uniform",
        np.round([m["auc_uniform"] for m in M2], 2),
    )
    print(
        "   fit own set",
        np.round(np.diag(own), 3),
        " mean other",
        np.round([np.delete(own[i], i).mean() for i in range(K)], 3),
        " uniform basis",
        np.round(unif_own, 3),
    )
    return {
        "per_child": M2,
        "mean_fit_basis_x_routed_set": own.tolist(),
        "uniform_basis_x_routed_set": unif_own,
    }


def routing_effect(child, unif):
    """M3: matched cosine of each child's factors with its refits and with the controls.

    Diagnostic, not reported in the paper.
    """
    K = len(child)
    M3 = []
    for k in range(K):
        H = child[k][1]
        others = [matched_cos(H, child[j][1]) for j in range(K) if j != k]
        M3.append(
            {
                "child": f"c{k}",
                "seed_refit": [matched_cos(H, f[1]) for f in fits_of(k, "seed")],
                "perm": summarize([matched_cos(H, f[1]) for f in fits_of(k, "perm")]),
                "uniform": matched_cos(H, unif[1]) if unif is not None else NAN,
                "best_match_uniform_per_factor": (
                    best_match(H, unif[1]).tolist() if unif is not None else None
                ),
                "other_children_mean": float(np.mean(others)),
            }
        )
    print(
        "M3 vs uniform",
        np.round([m["uniform"] for m in M3], 2),
        "\n   vs perm",
        np.round([m["perm"]["mean"] for m in M3], 2),
        "\n   seed",
        [np.round(m["seed_refit"], 2).tolist() for m in M3 if m["seed_refit"]],
        "\n   other children",
        np.round([m["other_children_mean"] for m in M3], 2),
    )
    return M3


def own_minus_other(row, i):
    """Entry i of a row minus the mean of the others."""
    return row[i] - np.delete(row, i).mean()


def causal_link(model, conv, fc, con_r, pis, routed, child, unif):
    """M4: drop of every parent factor when a child's top conv weights are pruned.

    Paper: App. C.9, measure M2 (causal), Table 3 rows "M2 own drop" and "M2 specificity" and
    Fig. 7b: prune the conv4 weights ranked highest by the child's (positive) connection factors,
    rerun the network to the classifier input, re-project the root arbor onto the fixed root
    factors (NNLS, App. B.5), relative drop of each root factor on its dominant stimuli.

    Parameters
    ----------
    model : SmallCNN
    conv, fc : LayerRecord of the last conv layer and of the classifier
    con_r : array, shape (10 * 256, K), the classifier factors
    pis, routed : per child, its weights (N,) and the stimuli it dominates (N,) bool
    child : list of K conv fits; unif : the uniform conv fit or None

    Returns
    -------
    (M4, M4_pi_weighted) : per number of pruned weights, the drops (pruned child x parent
    factor) on each factor's dominated stimuli, and weighted by each factor's pi
    """
    # 1. the classifier input as a function of the conv weights
    K = len(child)
    N = len(fc.input)
    W4, W_fc = conv.weight, fc.weight
    C_out = W4.shape[0]
    device = next(model.parameters()).device
    x4 = torch.from_numpy(conv.input).float().to(device)
    tail = model.features[13:16]

    def fc_input(W_flat):
        with torch.no_grad():
            w = torch.from_numpy(W_flat.reshape(W4.shape)).float().to(device)
            h = tail(torch.nn.functional.conv2d(x4, w, padding=1))
            return model.pool(h).flatten(1).cpu().numpy().astype(np.float64)

    if not np.allclose(fc_input(W4.reshape(C_out, -1)), fc.input, atol=1e-4):
        raise ValueError("the unpruned conv weights do not give the collected classifier input")

    # 2. the parent's loadings on a classifier input, and their drop under pruned weights
    def root_loadings(a):
        # the root's arbor: pi = 1, no normalization (App. B.1, Eq. 6 skipped at the root); J+
        # projected onto the fixed H_conn by NNLS (App. B.5, Eq. 10)
        J_root = np.clip((a[:, None, :] * W_fc[None]).reshape(N, -1), 0, None)
        return fast_nnls(con_r, J_root)

    base = root_loadings(fc.input)

    def drops(W_flat):
        # (2, K): drop on each factor's dominated stimuli, and weighted by its pi
        new = root_loadings(fc_input(W_flat))
        hard = [1 - new[routed[k], k].sum() / base[routed[k], k].sum() for k in range(K)]
        soft = [1 - (pis[k] * new[:, k]).sum() / (pis[k] * base[:, k]).sum() for k in range(K)]
        return np.array([hard, soft])

    def prune_top(importance, n):
        W_pruned = W4.reshape(C_out, -1).copy()
        W_pruned.ravel()[np.argsort(importance.ravel())[::-1][:n]] = 0
        return W_pruned

    # 3. prune by each child, its permuted-weight controls, the uniform fit, and at random. A
    #    child's importance is the sum of its connection factors over k (each carrying
    #    sqrt(lambda_k), App. B.4); conv kernels are ranked flattened to (C_out, C_in k_H k_W),
    #    as in the causal pruning of App. C.7
    n_w = W4.size
    counts = [int(round(q * n_w)) for q in PRUNE_FRACTIONS]
    rng = np.random.default_rng(0)
    M4 = {"n_weights": n_w, "counts": counts}
    M4w = {"n_weights": n_w, "counts": counts}
    for n in counts:
        A2 = np.array([drops(prune_top(child[k][1].sum(1), n)) for k in range(K)])
        P2 = []
        for k in range(K):
            perm_drops = [drops(prune_top(f[1].sum(1), n)) for f in fits_of(k, "perm")]
            P2.append(np.array(perm_drops).reshape(-1, 2, K))
        if unif is not None:
            U2 = drops(prune_top(unif[1].sum(1), n))
        else:
            U2 = np.full((2, K), NAN)
        R2 = np.array([drops(prune_top(rng.random(n_w), n)) for _ in range(N_RANDOM)])
        for j, out in ((1, M4w), (0, M4)):
            A, P, U, Rn = A2[:, j], [x[:, j] for x in P2], U2[j], R2[:, j]  # rows: pruned child
            sa = [own_minus_other(A[k], k) for k in range(K)]
            sp = []
            for k in range(K):
                own = [own_minus_other(r, k) for r in P[k]]
                sp.append(np.mean(own) if len(P[k]) else NAN)
            su = [own_minus_other(U, k) for k in range(K)]
            out[n] = {
                "actual": A.tolist(),
                "perm": [np.asarray(x).tolist() for x in P],
                "uniform": U.tolist(),
                "random_mean": Rn.mean(0).tolist(),
                "spec_actual": sa,
                "spec_perm": sp,
                "spec_uniform": su,
                "diag_is_row_max": int(sum(np.argmax(A[k]) == k for k in range(K))),
                "diag_is_col_max": int(sum(np.argmax(A[:, k]) == k for k in range(K))),
            }
            mean_other = [np.delete(A[k], k).mean() for k in range(K)]
            print(
                f"M4{'' if j == 0 else ' pi-weighted'} prune {n}/{n_w}: "
                f"own drop {np.round(np.diag(A), 2)}  (mean other {np.round(mean_other, 2)})"
            )
            print(
                f"   spec actual {np.mean(sa):.3f}  perm {np.mean(sp):.3f}  "
                f"uniform {np.mean(su):.3f}  random own {np.mean(Rn.mean(0)):.3f}; "
                f"own is largest drop in row {out[n]['diag_is_row_max']}/{K}, "
                f"column {out[n]['diag_is_col_max']}/{K}"
            )
    return M4, M4w


def link_measures(model, acts):
    """The results JSON: M0 to M4 for the links from the classifier to the last conv layer.

    Paper: App. C.9 (CNN column of Table 3, Fig. 7b).
    """
    # 1. the fits: the root, its children's weights, the children and the uniform controls
    conv, fc = record(acts, CONV), record(acts, FC)
    targets = acts.targets
    test = ~heldout_split(targets)
    root = load_fit("root")
    con_r, lam_r = root[1], root[2]
    K = len(lam_r)
    pis = root_pis(root)
    child = [load_fit(f"c{k}_actual") for k in range(K)]
    unif = load_fit_or_none("L4_uniform")
    ho_unif = load_fit_or_none("L4_ho_uniform")
    routed = [dominant_mask(pis, k) for k in range(K)]
    gamma = model.features[13].weight.detach().cpu().numpy()
    R = {"K_root": K, "lambdas_root": lam_r.tolist()}

    # 2. consistency with the 2-level tree, when it is there
    check = check_against_top2(con_r, child)
    if check is not None:
        R["check_vs_retrace"] = check

    # 3. the measures
    R["M0"] = routing_sharpness(pis, routed, targets)
    R["M1"] = channel_overlap(con_r, child, unif, fc.weight, conv.weight.shape[0], gamma)
    R["M2"] = heldout_specificity(conv, test, routed, ho_unif)
    R["M3"] = routing_effect(child, unif)
    R["M4"], R["M4_pi_weighted"] = causal_link(model, conv, fc, con_r, pis, routed, child, unif)
    return R


def to_json(obj):
    """json.dump fallback for numpy values."""
    return obj.tolist() if hasattr(obj, "tolist") else str(obj)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fits-only", action="store_true", help="stop after the fits")
    parser.add_argument(
        "--only", default="", help="run only the conv fits whose name has this, then stop"
    )
    parser.add_argument(
        "--skip", default="", help="skip the conv fits whose name has this, then stop"
    )
    parser.add_argument("--out", help="write under this folder instead of the repo")
    args = parser.parse_args(argv)
    use_output_dir(args.out)

    model, acts = load_cnn()
    run_fits(acts, only=args.only, skip=args.skip)
    # a filtered run is one part of the fits: the links are scored when all fits are there
    if args.fits_only or args.only or args.skip:
        return
    write_results("link_cnn", link_measures(model, acts), indent=1, default=to_json)


if __name__ == "__main__":
    main()
