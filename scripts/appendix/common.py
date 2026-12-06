"""Shared setup and helpers of the appendix experiments (paper App. C.9-C.14).

Paper: the helpers re-run single steps of BFT (Sec. 2, Alg. 1, App. B) for the control
experiments of App. C.9 (links), C.10 (sub-circuits), C.11 (pruning baselines), C.12 (tau) and
C.13/C.14 (ImageNet held-out images and class mix).

The scripts of this folder import from here: the models, populations and trees of the paper's
experiments (loaded through the pipeline, so a tree comes from the runner's cache or is traced
with the experiment's own settings), refits of one node under other stimulus weights, the masks
that say which stimuli a link routes, and a few measures. Results go to logs/results/appendix/,
caches to data/cache/appendix/ (both under $BFT_OUTPUT_DIR when it is set, which --out does; the
runner's own tree cache stays in data/cache/ of the repository).
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import linear_sum_assignment, nnls

from src.core.arbors import compute_conv_joint_arbors, compute_joint_arbors_normalized
from src.core.factorize import _nmf_factorize, _run_factorization
from src.core.trace import _compute_trace_transition, trace_single_layer
from src.export import figdata
from src.pipeline import setups  # noqa: F401  (registers the experiments)
from src.pipeline.experiment import BUNDLE_NAMES, EXPERIMENTS, Context, output_root
from src.pipeline.setups import mlp_digit, mlp_even_odd
from src.pipeline.setups.common import read_config

REPO = Path(__file__).resolve().parents[2]
MLP_SETUPS = {"mlp_even_odd": mlp_even_odd, "mlp_digit": mlp_digit}
# rank caps k_max of the classifier and the last conv layer (Table 1, SmallCNN: [6, 7, 7, 10, 14])
CNN_K_MAX = {"fc": 14, "conv4": 10}
NMF_MAX_ITER = 500  # Table 2 (App. C.6): max iterations 500


# ── where things are written ──────────────────────────────────────────────────


def use_output_dir(out):
    """Write results and caches under `out` instead of the repo (a check run); None keeps it."""
    if out:
        os.environ["BFT_OUTPUT_DIR"] = str(Path(out).resolve())


def results_dir():
    """Folder of the appendix results JSONs."""
    path = output_root() / "logs" / "results" / "appendix"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(name=""):
    """Folder of the appendix caches (refits, retraced trees), or its subfolder `name`."""
    path = output_root() / "data" / "cache" / "appendix" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_results(name, results, **dump_args):
    """Write results as logs/results/appendix/<name>.json and print the path."""
    path = results_dir() / f"{name}.json"
    with open(path, "w") as f:
        json.dump(results, f, **dump_args)
    print(f"wrote {path}")
    return path


def read_results(name):
    """The stored results of logs/results/appendix/<name>.json."""
    with open(results_dir() / f"{name}.json") as f:
        return json.load(f)


def committed_bundle(experiment, kind="circuits"):
    """An experiment's bundle as committed in figures/figdata, also in a check run under --out."""
    return figdata.load(BUNDLE_NAMES[experiment][kind], root=figdata.FIGDATA_DIR)


# ── models, populations, trees ────────────────────────────────────────────────


def _mlp_context(name, seed):
    return Context(exp=EXPERIMENTS[name], seed=seed, device=torch.device("cpu"))


def load_mlp_population(name, seed=0, ctx=None):
    """One of the paper's MLPs and its traced population, without its tree.

    Returns
    -------
    model : SimpleMLP on the CPU
    config : dict, the checkpoint's config
    acts : Activations of the N traced stimuli (targets are the task labels, labels_raw the digits)
    """
    ctx = _mlp_context(name, seed) if ctx is None else ctx
    config = read_config(MLP_SETUPS[name].exp_dir(seed))
    return ctx["model"], config, ctx["acts"]


def load_mlp(name, seed=0):
    """One of the paper's MLPs with its traced population and its circuit tree.

    Parameters
    ----------
    name : 'mlp_even_odd' or 'mlp_digit'
    seed : int, the model seed

    Returns
    -------
    model, config, acts : as load_mlp_population
    tree : BFTResult, the experiment's circuit tree (runner cache, or traced now)
    """
    ctx = _mlp_context(name, seed)
    model, config, acts = load_mlp_population(name, seed, ctx)
    tree = ctx["tree"]
    if not np.array_equal(tree.targets, acts.targets):
        raise ValueError(f"{name}: the tree and the collected population differ")
    return model, config, acts, tree


def trace_settings(name):
    """(k_max per layer in forward order, tau) the experiment's circuit tree is traced with.

    Paper: Table 1 (App. C.4), columns k_max and tau.
    """
    trace_args = EXPERIMENTS[name].trace
    return list(trace_args["k_max"]), float(trace_args["stimulus_threshold"])


def _cnn_context(device):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return Context(exp=EXPERIMENTS["cnn_cifar"], seed=0, device=device)


def load_cnn_model(device=None, ctx=None):
    """The seed-0 CIFAR-10 CNN in eval mode (on the GPU when there is one)."""
    ctx = _cnn_context(device) if ctx is None else ctx
    model = ctx["model"]
    model.eval()
    return model


def load_cnn(device=None):
    """The seed-0 CIFAR-10 CNN and the traced population of the cnn_cifar experiment.

    Returns
    -------
    model : SmallCNN in eval mode
    acts : Activations of the top 200 confident correct test images per class, as collect()
        returns them (records in forward order; acts.index holds their test-set positions)
    """
    ctx = _cnn_context(device)
    return load_cnn_model(ctx=ctx), ctx["acts"]


def record(acts, name):
    """The LayerRecord called `name`."""
    for rec in acts.layers:
        if rec.name == name:
            return rec
    raise KeyError(f"no record {name!r}; have {[rec.name for rec in acts.layers]}")


# ── refits of one node ────────────────────────────────────────────────────────


def fit_node(W, layer_input, sw, k_max, tau, seed=0, init=None, connection_weights=None):
    """Refit an fc node as the trace does (auto-K up to k_max) under stimulus weights sw.

    Paper: Alg. 1, lines 2-3 for one node: the arbor of App. B.1 (Eq. 6-8) reweighted by pi = sw
    and tau-gated, split into J+ and J- (Sec. 2.2, Eq. 3), each factorized by AutoNMF with
    K* <= k_max (App. B.3, Eq. 9; solver settings of Table 2).

    Returns
    -------
    (img_f, con_f, lams, neg_img_f, neg_con_f, neg_lams)
    """
    img_f, con_f, lams, _, neg_img_f, neg_con_f, neg_lams = trace_single_layer(
        W,
        layer_input,
        sw,
        k_max=k_max,
        stimulus_threshold=tau,
        random_state=seed,
        init=init,
        max_iter=NMF_MAX_ITER,
        connection_weights=connection_weights,
    )
    return img_f, con_f, lams, neg_img_f, neg_con_f, neg_lams


def fit_node_pos(W, layer_input, sw, k_max, tau, seed=0, init=None):
    """Factorize the positive fc arbor only (half the cost of fit_node), same auto-K rule.

    Paper: as fit_node, J+ only (Sec. 2.2, Eq. 3; App. B.1, Eq. 6-8; App. B.3). The trace itself
    also fits J- at every node; the refits of App. C.9 that only need the connection factors
    of J+ skip it (App. C.9: the held-out and seed refits, and the perm refits of the digit
    MLP).

    Returns
    -------
    (img_f, con_f, lams)
    """
    # App. B.1, Eq. 6-8: v_hat-normalized, pi-weighted, tau-gated arbor; Sec. 2.2: J+ = [J]_+
    joint = compute_joint_arbors_normalized(W, layer_input, sw, stimulus_threshold=tau)
    joint = np.clip(joint, 0, None)
    # App. B.3: AutoNMF up to k_max (recon_threshold None = eps_r 0.4; l1_ratio 0 as in Table 2)
    return _run_factorization(
        joint,
        _nmf_factorize,
        None,
        k_max,
        None,
        random_state=seed,
        init=init,
        max_iter=NMF_MAX_ITER,
        l1_ratio=0,
    )


def fit_conv_pos(W, fmap, sw, k_max, seed=0, init=None):
    """Factorize the positive conv arbor (average pooling, no gate), same auto-K rule.

    Paper: App. B.6 (Convolutional Arbor Approximation: unfold, average-pool over positions) and
    App. B.1 (Eq. 6-8), J+ only (Sec. 2.2), AutoNMF (App. B.3). No tau gate: the CNN is traced at
    tau = 0 (Table 1).

    Returns
    -------
    (img_f, con_f, lams)
    """
    joint = compute_conv_joint_arbors(W, fmap, sw, pool_method="avg")
    joint = np.clip(joint, 0, None)
    return _run_factorization(
        joint,
        _nmf_factorize,
        None,
        k_max,
        None,
        random_state=seed,
        init=init,
        max_iter=NMF_MAX_ITER,
        l1_ratio=0,
    )


# ── links and the stimuli they route ──────────────────────────────────────────


def child_weights(parent, k):
    """(N,) stimulus weights the trace passes to the child of factor k (the paper's pi).

    Paper: Sec. 2.3, Eq. 4 (Alg. 1, line 7): pi[s] = w~[s, k] / (sum_k' w~[s, k'] + eps) with
    w~ = lambda * stored loading = lambda^{3/2} * unit loading (the stored loadings carry
    sqrt(lambda), App. B.4). The non-cumulative rule of the paper: pi is not multiplied by the
    parent's own weights.
    """
    return _compute_trace_transition(parent.weighting, parent.img_factors, parent.lambdas, k)[0]


def parent_pis(parent):
    """The child weights of every factor of a node, a list of K arrays of shape (N,)."""
    return [child_weights(parent, k) for k in range(len(parent.lambdas))]


def links(tree):
    """(parent, factor k, child) for every traced edge of the tree."""
    return [(p, c.factor_idx, c) for p in tree.nodes() for c in p.children]


def gate_mask(sw, tau):
    """(N,) bool, the stimuli the trace's tau gate keeps for incoming weights sw.

    Paper: Sec. 2.3 and App. B.1: rows in the lowest tau-quantile of pi are zeroed; inactive at
    the root (pi = 1). Stimuli with pi = 0 count as dropped, since their arbor rows are zero.
    """
    if np.allclose(sw, 1.0):
        return np.ones(len(sw), bool)
    return (sw >= np.quantile(sw, tau)) & (sw > 0)


def routed_mask(sw, floor=0.5):
    """(N,) bool, the stimuli for which this node carries at least `floor` of their trace.

    Not used by the measures the paper reports (App. C.9 uses dominant_mask).

    Unlike gate_mask this separates siblings: below the first split the tau gate is inactive
    (half the population already has weight 0), so siblings share their gate set and differ
    only through their soft weights.
    """
    return sw >= floor


def dominant_mask(pis, k):
    """(N,) bool, the stimuli whose largest child weight is factor k's.

    Paper: App. C.9, "the stimuli the parent factor dominates" (the dominant set of M1 and M2).

    pis : the K weight vectors of one parent (parent_pis). Equals routed_mask at 0.5 for K = 2;
    for wider parents the weights are spread so thinly that a floor of 0.5 leaves most factors
    without stimuli.
    """
    P = np.asarray(pis)
    return (P.argmax(0) == k) & (P[k] > 0)


def heldout_split(labels, frac=0.7, seed=0):
    """(N,) bool train mask, stratified by label: `frac` of every label's stimuli.

    Paper: App. C.9, M1 refits the child on a label-stratified 70% of the stimuli (stratified
    as in the rank sweep of App. C.5).
    """
    rng = np.random.default_rng(seed)
    train = np.zeros(len(labels), bool)
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        train[rng.choice(idx, int(round(frac * len(idx))), replace=False)] = True
    return train


# ── measures ──────────────────────────────────────────────────────────────────


def tag(node_or_path):
    """Short name of a node from its path, 'c' followed by the branch indices ('c01').

    Raises for a branch index above 9, where two paths would share a name ((1, 0) and (10,)).
    """
    path = node_or_path if isinstance(node_or_path, tuple) else node_or_path.path
    if any(k > 9 for k in path):
        raise ValueError(f"tag() needs branch indices below 10, got the path {tuple(path)}")
    return "c" + "".join(map(str, path))


def cos(a, b):
    """Cosine of two vectors."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def matched_cos(H1, H2):
    """Mean cosine of the columns of H1 and H2 under the best one-to-one matching.

    Paper: Hungarian matching on cosine, as in the stability check of App. C.7.
    """
    C = (H1 / np.linalg.norm(H1, axis=0)).T @ (H2 / np.linalg.norm(H2, axis=0))
    rows, cols = linear_sum_assignment(-C)
    return float(C[rows, cols].mean())


def best_match(H, H2):
    """Per column of H: the cosine of its best match among the columns of H2.

    Paper: the best-match cosine of App. C.7 (rank sensitivity) and App. C.12.
    """
    C = (H / np.linalg.norm(H, axis=0)).T @ (H2 / np.linalg.norm(H2, axis=0))
    return C.max(1)


def summarize(null):
    """Mean, sd, n and max of a list of control values (NaN and n = 0 when it is empty)."""
    null = np.asarray(null, float)
    if null.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0, "max": float("nan")}
    return {
        "mean": float(null.mean()),
        "sd": float(null.std()),
        "n": int(len(null)),
        "max": float(null.max()),
    }


def fast_nnls(A, Y):
    """NNLS of every row of Y onto the columns of A, through the K x K Gram matrix.

    Paper: the NNLS of App. B.5, Eq. 10 (min_{x >= 0} ||H_conn x - J[s, :]||^2), solved in a
    reduced form for speed (an implementation shortcut, not in the paper).

    min_x ||A x - y||^2 = ||R x - R^-T A^T y||^2 + const with A^T A = R^T R, so each problem
    shrinks to K x K; the solutions are those of scipy.optimize.nnls on A up to a ridge of
    1e-10 on the Gram matrix (close, not bit-identical).

    Parameters
    ----------
    A : (n_features, K)
    Y : (M, n_features)

    Returns
    -------
    (M, K) non-negative coefficients
    """
    A = np.asarray(A, np.float64)
    G = A.T @ A + 1e-10 * np.eye(A.shape[1])
    R = cholesky(G)  # upper triangular, G = R^T R
    T = solve_triangular(R, (np.asarray(Y, np.float64) @ A).T, trans="T").T
    return np.array([nnls(R, t, maxiter=300)[0] for t in T])
