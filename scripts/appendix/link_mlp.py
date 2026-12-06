"""Inter-layer link test on the two MLPs: how strongly are consecutive factorizations linked?

Paper: App. C.9 (Links Between Layers), Table 3 (MLP columns) and Fig. 7a (8x4x2 MLP, L2 -> L1).
The measure names below are this script's; the paper reports two of them under other names:
  paper M1 (held-out AUC, perm control)       = M2 here ('auc', 'auc_perm')
  paper M2 (causal own drop and specificity)  = M4 here with positive importance ('pos'),
                                                drops on the dominant sets, at 1% of the child
                                                layer (Table 3; Fig. 7a)
M0, M1 (connection overlap), M3, the uniform fits, the seed refits, the pi-weighted drops and
the pos+neg importance are extra diagnostics that the paper does not report. The child layer
index here is 0-based in forward order: child layer 1 is the paper's L2 (link L3 -> L2), child
layer 0 its L1 (link L2 -> L1). summarize_links.py turns the results into Table 3.

Usage: python link_mlp.py <mlp_even_odd | mlp_digit> [child layer indices ...] [--fits-only]
       [--out DIR]

Two stages on the seed-0 model and its circuit tree.

Stage 1 refits every child of the chosen child layers (default: all) under control stimulus
weights and caches each fit as data/cache/appendix/<model>_fits/<fit>.pkl (a fit that exists is
skipped, so the stage resumes).
For each traced link parent(k) -> child:
  <child>_seed<s>     same weights pi, random NMF init (noise ceiling)       [pos only]
  <child>_perm<r>     pi randomly permuted over stimuli (same distribution)  [pos + neg]
  <child>_ho_*        fit on a 70% stimulus split only, for held-out scoring [pos only]
and once per child layer an unconditioned fit, L<layer>_uniform (uniform weights, no gate)
[pos + neg] and L<layer>_ho_uniform [pos only]. For mlp_digit every fit is pos only; such a fit
is padded to the layout (img, con, lams, neg_img, neg_con, neg_lams).

Stage 2 scores every link of a child layer and writes logs/results/appendix/link_mlp<layer>.json
(even/odd) or link_mlp_digit<layer>.json, one file per child layer:
  M0 routing sharpness     how binary the link weights pi are
  M1 connection overlap    cos(parent factor's input-neuron read profile,
                               child's output-neuron drive profile)
  M2 held-out specificity  AUC of the child's connection basis (fit on 70% of the stimuli) for
                           telling routed from non-routed held-out stimuli
  M3 routing effect        matched cosine of the child's connection factors vs the refits
  M4 causal link           prune the child's top weights, re-project the parent arbor, drop of
                           every parent factor's loading on its routed stimuli
Controls: the perm refits, the uniform fit, random weights pruned at matched count.
"""

import argparse
import os
import pickle
import time
from functools import partial

import numpy as np
from sklearn.metrics import roc_auc_score

from common import (
    best_match,
    cache_dir,
    child_weights,
    cos,
    dominant_mask,
    fast_nnls,
    fit_node,
    fit_node_pos,
    gate_mask,
    heldout_split,
    links,
    load_mlp,
    matched_cos,
    parent_pis,
    summarize,
    tag,
    trace_settings,
    use_output_dir,
    write_results,
)
from src.core.arbors import compute_joint_arbors_normalized

# per model and child layer: (n_perm, n_perm_heldout, seeds); one fit of child layer 0 takes
# 1 to 5 min, one of child layer 1 seconds. n_perm: perm refits of the paper's M2, n_perm_heldout:
# those of its M1 (App. C.9: 20 / 5 and 10 / 3 in the 8x4x2 MLP, 10 / 3 and 5 / 2 in the digit
# MLP, for L3 -> L2 / L2 -> L1); the seed refits are not reported in the paper
BUDGET = {
    "mlp_even_odd": {1: (20, 10, (1, 2)), 0: (5, 3, (1, 2))},
    "mlp_digit": {1: (10, 5, (1, 2)), 0: (3, 2, (1,))},
}
POS_ONLY = {"mlp_even_odd": False, "mlp_digit": True}  # control refits without the neg arbor
N_RANDOM = {"mlp_even_odd": 20, "mlp_digit": 10}  # random prunings per count in M4
RESULT_STEM = {"mlp_even_odd": "link_mlp", "mlp_digit": "link_mlp_digit"}
HELDOUT_TAU = 0.0  # the held-out fits are gated by hand (gate and split), not by the trace


# ── stage 1: the control refits ───────────────────────────────────────────────


def fits_dir(name):
    """Folder of the cached control refits of model `name`."""
    return cache_dir(f"{name}_fits")


def links_by_child_layer(tree):
    """{child layer index: [(parent, factor k, child), ...]} over the traced links of the tree."""
    groups = {}
    for parent, k, child in links(tree):
        groups.setdefault(child.layer_idx, []).append((parent, k, child))
    return groups


def fit_jobs(name, acts, tree, layers):
    """The control refits of the chosen child layers, as (fit name, function that fits it).

    Parameters
    ----------
    name : 'mlp_even_odd' or 'mlp_digit'
    acts : Activations of the traced population
    tree : BFTResult, the circuit tree of the same population
    layers : child layer indices whose fits are built

    Returns
    -------
    list of (str, callable returning the fit tuple), in the order the fits are run

    Notes
    -----
    The permutations of a child come from default_rng(1000 + hash(child.path) % 1000) and are
    all drawn before its first fit, so a fit does not depend on which other fits run.

    Paper: App. C.9. A perm control is the child refit by the same pipeline (Alg. 1, lines 2-3)
    with its pi permuted over stimuli; the held-out fits (the paper's M1) see the 70% split only.
    """
    # 1. settings, layer inputs (float32, as the trace reads them) and the held-out split
    k_max, tau = trace_settings(name)
    X = [rec.input for rec in acts.layers]
    train = heldout_split(acts.labels_raw)
    groups = links_by_child_layer(tree)

    def fit_pos(layer, W, sw, tau=tau, **nmf_args):
        return fit_node_pos(W, X[layer], sw, k_max[layer], tau, **nmf_args)

    def fit_full(layer, W, sw):
        if POS_ONLY[name]:
            return tuple(fit_pos(layer, W, sw)) + (None, None, None)
        return fit_node(W, X[layer], sw, k_max[layer], tau)

    # 2. per link: seed refits, held-out fits (actual and permuted pi), permuted-pi refits
    jobs = []

    def add(fit_name, fit, *args, **kwargs):
        jobs.append((fit_name, partial(fit, *args, **kwargs)))

    for parent, k, child in links(tree):
        layer, W, child_tag = child.layer_idx, child.weight, tag(child)
        if layer not in layers:
            continue
        pi = child_weights(parent, k)
        keep_train = gate_mask(pi, tau) & train
        rng = np.random.default_rng(1000 + hash(child.path) % 1000)
        n_perm, n_perm_heldout, seeds = BUDGET[name][layer]
        perms = [rng.permutation(pi) for _ in range(n_perm)]
        for seed in seeds:
            add(f"{child_tag}_seed{seed}", fit_pos, layer, W, pi, seed=seed, init="random")
        add(f"{child_tag}_ho_actual", fit_pos, layer, W, pi * keep_train, tau=HELDOUT_TAU)
        for r in range(n_perm_heldout):
            keep_train_perm = gate_mask(perms[r], tau) & train
            sw = perms[r] * keep_train_perm
            add(f"{child_tag}_ho_perm{r}", fit_pos, layer, W, sw, tau=HELDOUT_TAU)
        for r in range(n_perm):
            add(f"{child_tag}_perm{r}", fit_full, layer, W, perms[r])

    # 3. per child layer: the unconditioned fit; weights of 0.5 everywhere are not the root's
    #    all-ones flag, so the inputs are normalized as for a child, and nothing is gated
    for layer in sorted(layers, reverse=True):
        W = groups[layer][0][2].weight
        half = np.full(acts.n, 0.5)
        add(f"L{layer}_uniform", fit_full, layer, W, half)
        add(f"L{layer}_ho_uniform", fit_pos, layer, W, half * train, tau=HELDOUT_TAU)

    # 4. cheap fits first, then the rest interleaved so every control type gets early samples
    order = sorted(range(len(jobs)), key=lambda i: _run_order(jobs[i][0]))
    return [jobs[i] for i in order]


def _run_order(fit_name):
    """Sort key of a fit: (short-named fits first, index of the seed or permutation)."""
    head, last = fit_name.split("_")[0], fit_name.split("_")[-1]
    cheap = len(head) == 2 or fit_name.startswith("L1_")  # 'c<k>': a child of the root; 'L<l>'
    index = "".join(ch for ch in last if ch.isdigit())
    return (0 if cheap else 1, int(index or 0))


def run_fits(name, acts, tree, layers):
    """Stage 1: compute and cache every control refit of the chosen child layers that is missing."""
    out_dir = fits_dir(name)
    for fit_name, fit in fit_jobs(name, acts, tree, layers):
        path = out_dir / f"{fit_name}.pkl"
        if path.exists():
            continue
        start = time.time()
        result = fit()
        with open(path, "wb") as f:
            pickle.dump(result, f)
        print(f"{fit_name}: K={len(result[2])}  {time.time() - start:.0f}s", flush=True)
    print("done")


def load_fits(name, prefix):
    """{fit: tuple} of the cached fits '<prefix>_<fit>.pkl', in sorted file order.

    The order fixes the order of every per-refit list in the results (perm0, perm1, perm10, ...).
    """
    out_dir = fits_dir(name)
    fits = {}
    for file_name in sorted(os.listdir(out_dir)):
        if file_name.startswith(prefix + "_"):
            with open(out_dir / file_name, "rb") as f:
                fits[file_name[len(prefix) + 1 : -4]] = pickle.load(f)
    return fits


def perm_fits(fits):
    """The permuted-pi refits ('perm<r>', not the held-out 'ho_perm<r>') among a child's fits."""
    return [fit for fit_name, fit in fits.items() if fit_name.startswith("perm")]


# ── stage 2: the measures ─────────────────────────────────────────────────────


def read_profile(parent, k):
    """(n_in,) how strongly parent factor k reads each of its input neurons (child outputs)."""
    n_out, n_in = parent.weight.shape
    return parent.connection_factors[:, k].reshape(n_out, n_in).sum(0)


def drive_profile(img_f, con_f, W):
    """(n_out,) arbor mass a child factorization attributes to each of its output neurons."""
    n_out, n_in = W.shape
    mass = img_f.sum(0)  # per-factor stimulus mass
    return (con_f * mass).reshape(n_out, n_in, -1).sum((1, 2))


def routing_sharpness(layer_links, pis, digits, tau):
    """M0: how sharp the routing of every link is (per child: shares of pi near 0 and 1, the
    effective sample size, the gated stimuli and their overlap with the other children's).

    Diagnostic, not reported in the paper.

    The shares are over all stimuli the parent was fitted on, so they include the stimuli that
    the parent's own gate removed (pi = 0): below the root at tau = 0.7 about 70% of the pi are
    below 0.1 for that reason alone (fewer when many stimuli tie at the gate's cutoff).

    Parameters
    ----------
    layer_links : list of (parent, k, child), the links into one child layer
    pis : list of (N,) arrays, the link weights, aligned with layer_links
    digits : (N,) digit labels
    tau : float, the trace's stimulus threshold
    """
    M0 = []
    gates = [gate_mask(pi, tau) for pi in pis]
    for (parent, k, child), pi, gate in zip(layer_links, pis, gates):
        on = parent.stimulus_weights > 0
        by_digit = {int(d): float(pi[digits == d].mean()) for d in np.unique(digits)}
        jaccard = {}
        for (_, _, other), other_gate in zip(layer_links, gates):
            if other is not child:
                jaccard[tag(other)] = float((gate & other_gate).sum() / (gate | other_gate).sum())
        row = {
            "child": tag(child),
            "frac_pi_gt_0.9": float((pi[on] > 0.9).mean()),
            "frac_pi_lt_0.1": float((pi[on] < 0.1).mean()),
            "ess_frac": float(pi.sum() ** 2 / (pi**2).sum() / on.sum()),
            "n_gated_in": int(gate.sum()),
            "mean_pi_by_digit": by_digit,
            "gate_jaccard_with_others": jaccard,
        }
        M0.append(row)
        print(
            f"M0 {tag(child)}: pi>0.9 {row['frac_pi_gt_0.9']:.2f}"
            f"  pi<0.1 {row['frac_pi_lt_0.1']:.2f}  ESS/N {row['ess_frac']:.2f}"
            f"  gated {gate.sum()}  pi by digit { ({d: round(v, 2) for d, v in by_digit.items()}) }"
            f"  jaccard {jaccard}"
        )
    return M0


def connection_overlap(layer_links, fits, unif):
    """M1: cosine of every parent factor's read profile with every child's drive profile.

    Diagnostic, not reported in the paper (App. C.9 motivates it: whether the child sits on the
    connections that the parent factor reads). The paper's M1 is heldout_specificity.

    Parameters
    ----------
    layer_links : list of (parent, k, child)
    fits : {child tag: {fit: tuple}}, the control refits of every child
    unif : {fit: tuple}, the unconditioned fits of the child layer

    Returns
    -------
    dict with the parent x child matrix, its diagonal, the specificity (own parent minus the
    mean of the other parents) and the same for the permuted-pi and uniform refits
    """
    # 1. profiles and the parent x child cosine matrix
    n_links = len(layer_links)
    reads = [read_profile(parent, k) for parent, k, child in layer_links]
    drives = [
        drive_profile(child.img_factors, child.connection_factors, child.weight)
        for parent, k, child in layer_links
    ]
    M = np.array([[cos(read, drive) for drive in drives] for read in reads])

    def other_parents(drive, i):
        return np.mean([cos(read, drive) for j, read in enumerate(reads) if j != i])

    # 2. the same cosines for the control refits of every child
    perm_cos, unif_cos, spec_perm = [], [], []
    for i, (parent, k, child) in enumerate(layer_links):
        perm_drives = [
            drive_profile(fit[0], fit[1], child.weight) for fit in perm_fits(fits[tag(child)])
        ]
        uniform_drive = drive_profile(unif["uniform"][0], unif["uniform"][1], child.weight)
        perm_cos.append([cos(reads[i], drive) for drive in perm_drives])
        unif_cos.append(cos(reads[i], uniform_drive))
        spec_perm.append([cos(reads[i], drive) - other_parents(drive, i) for drive in perm_drives])

    # 3. specificity: how much better a child matches its own parent factor than the others
    spec = [M[i, i] - np.mean(np.delete(M[:, i], i)) for i in range(n_links)]
    uniform_drive = drive_profile(unif["uniform"][0], unif["uniform"][1], layer_links[0][2].weight)
    spec_unif = [
        cos(reads[i], uniform_drive) - other_parents(uniform_drive, i) for i in range(n_links)
    ]
    M1 = {
        "matrix_parent_x_child": M.tolist(),
        "specificity": spec,
        "specificity_perm": [summarize(x) for x in spec_perm],
        "specificity_uniform": spec_unif,
        "diag": np.diag(M).tolist(),
        "perm_null": [summarize(x) for x in perm_cos],
        "perm_p": [float((np.asarray(x) >= d).mean()) for x, d in zip(perm_cos, np.diag(M))],
        "uniform": unif_cos,
    }
    print(
        "   specificity (own - other parents)",
        np.round(spec, 3),
        " perm",
        [f"{np.mean(x):.3f}±{np.std(x):.3f}" for x in spec_perm],
        " uniform",
        np.round(spec_unif, 3),
    )
    print("M1 cos(read, drive) parent x child\n", np.round(M, 3))
    print(
        "   perm null",
        [f"{s['mean']:.3f}±{s['sd']:.3f} (max {s['max']:.3f})" for s in M1["perm_null"]],
        " uniform",
        np.round(unif_cos, 3),
    )
    return M1


def heldout_fit_scores(con_f, joint):
    """(M,) R2 of the non-negative fit of every row of the arbor `joint` (M, n_features) onto the
    connection basis con_f (n_features, K).

    Paper: App. C.9, M1: the NNLS of App. B.5 (Eq. 10) and its fit R^2 per held-out stimulus.
    """
    coefs = fast_nnls(con_f, joint)
    residual = ((joint - coefs @ con_f.T) ** 2).sum(1)
    energy = (joint**2).sum(1) + 1e-12
    return 1 - residual / energy


def heldout_specificity(layer_links, fits, unif, layer_input, train, routed):
    """M2: does a child's connection basis fit its own routed held-out stimuli better?

    Paper: App. C.9, measure M1 (held-out), Table 3 row "M1 held-out AUC, BFT vs perm": the AUC
    with which the fit R^2 separates the held-out stimuli the parent factor dominates from the
    rest ('auc'), against the perm refits ('auc_perm'). The uniform basis and the sibling AUC
    are not reported in the paper.

    Parameters
    ----------
    layer_links : list of (parent, k, child)
    fits : {child tag: {fit: tuple}}; the held-out fits 'ho_actual' and 'ho_perm<r>' are used
    unif : {fit: tuple}; the held-out uniform fit 'ho_uniform' is used
    layer_input : (N, n_in) float64, the input of the child layer
    train : (N,) bool, the stimuli the held-out fits saw
    routed : list of (N,) bool, the dominant set of every link (dominant_mask)

    Returns
    -------
    dict: per child the AUC of the fit score for routed vs other held-out stimuli (actual basis,
    permuted-pi bases, uniform basis, and against the siblings' routed sets only), and the mean
    fit of every child basis on every routed set
    """
    # 1. the positive arbor of the held-out stimuli, unweighted (0.5 everywhere: normalized
    #    inputs, no gate), and the uniform basis' fit to it. A constant weight per row does not
    #    change that row's fit R^2, so this equals the fit of the pi-weighted arbor (App. B.5)
    #    for every stimulus with pi > 0
    test = ~train
    W = layer_links[0][2].weight
    joint = compute_joint_arbors_normalized(W, layer_input[test], np.full(test.sum(), 0.5))
    joint = np.clip(joint, 0, None)
    unif_score = heldout_fit_scores(unif["ho_uniform"][1], joint)

    # 2. per child: AUC of its basis' fit score for telling its routed (dominant) stimuli from the
    #    rest (paper M1); links with fewer than 20 held-out dominant stimuli are left out later,
    #    in summarize_links.py
    per_child = []
    scores_actual = {}
    for (parent, k, child), y_all in zip(layer_links, routed):
        y = y_all[test]
        child_fits = fits[tag(child)]
        score = heldout_fit_scores(child_fits["ho_actual"][1], joint)
        scores_actual[tag(child)] = score
        aucs_perm = []
        for fit_name, fit in child_fits.items():
            if fit_name.startswith("ho_perm"):
                aucs_perm.append(roc_auc_score(y, heldout_fit_scores(fit[1], joint)))
        siblings = [
            routed_2[test]
            for (parent_2, _, child_2), routed_2 in zip(layer_links, routed)
            if parent_2 is parent and child_2 is not child
        ]
        auc_sibling = None
        if siblings:
            other = np.any(siblings, 0) & ~y
            both = y | other
            auc_sibling = float(roc_auc_score(y[both], score[both]))
        row = {
            "child": tag(child),
            "auc": float(roc_auc_score(y, score)),
            "auc_vs_sibling_routed": auc_sibling,
            "auc_perm": summarize(aucs_perm),
            "auc_uniform": float(roc_auc_score(y, unif_score)),
            "n_pos": int(y.sum()),
            "n_neg": int((~y).sum()),
        }
        per_child.append(row)
        print(
            f"M2 {tag(child)}: AUC {row['auc']:.3f}"
            f"  perm {row['auc_perm']['mean']:.3f}±{row['auc_perm']['sd']:.3f}"
            f"  uniform {row['auc_uniform']:.3f}  vs-sibling {auc_sibling}"
            f"  (pos {row['n_pos']}, neg {row['n_neg']})"
        )

    # 3. child vs child: mean fit of every child basis (rows) on every routed set (columns)
    own = np.array(
        [
            [float(scores_actual[tag(child)][routed_j[test]].mean()) for routed_j in routed]
            for _, _, child in layer_links
        ]
    )
    own_unif = [float(unif_score[routed_j[test]].mean()) for routed_j in routed]
    print("   uniform basis", np.round(own_unif, 3))
    print("   mean held-out fit R2: rows=child basis, cols=routed stimulus set\n", np.round(own, 3))
    return {
        "per_child": per_child,
        "mean_fit_basis_x_routed_set": own.tolist(),
        "uniform_basis_x_routed_set": own_unif,
    }


def routing_effect(layer_links, fits, unif):
    """M3: matched cosine of every child's connection factors with its control refits.

    Diagnostic, not reported in the paper.

    Parameters
    ----------
    layer_links : list of (parent, k, child)
    fits : {child tag: {fit: tuple}}; the 'seed<s>' and 'perm<r>' refits are used
    unif : {fit: tuple}; the 'uniform' fit is used

    Returns
    -------
    list of dicts, one per child: the cosines against the seed refits, the permuted-pi refits,
    the uniform fit and the other children of the layer
    """
    M3 = []
    for i, (parent, k, child) in enumerate(layer_links):
        child_fits = fits[tag(child)]
        H = child.connection_factors
        H_perm = [fit[1] for fit in perm_fits(child_fits)]
        H_seed = [fit[1] for fit_name, fit in child_fits.items() if fit_name.startswith("seed")]
        H_unif = unif["uniform"][1]
        others = {}
        for j, (_, _, other) in enumerate(layer_links):
            if j != i:
                others[tag(other)] = matched_cos(H, other.connection_factors)
        row = {
            "child": tag(child),
            "seed_refit": [matched_cos(H, H_2) for H_2 in H_seed],
            "perm": summarize([matched_cos(H, H_2) for H_2 in H_perm]),
            "uniform": matched_cos(H, H_unif),
            "best_match_uniform_per_factor": best_match(H, H_unif).tolist(),
            "best_match_perm_per_factor": np.mean(
                [best_match(H, H_2) for H_2 in H_perm], 0
            ).tolist(),
            "other_children": others,
        }
        M3.append(row)
        print(
            f"M3 {tag(child)}: seed {np.round(row['seed_refit'], 3)}"
            f"  perm {row['perm']['mean']:.3f}  uniform {row['uniform']:.3f}"
            f" (per factor {np.round(row['best_match_uniform_per_factor'], 2)})"
            f"  others { ({a: round(b, 3) for a, b in others.items()}) }"
        )
    return M3


class ParentDrops:
    """Drop of every parent factor's loading when the weights of the child layer are replaced.

    Paper: App. C.9, M2 (causal): rerun the network, re-project the parent arbor onto the fixed
    parent factors, measure the relative drop of each parent factor's contribution on its
    dominant stimuli. The re-projection is the NNLS of App. B.5 (Eq. 10) on the parent's own
    pi-weighted, tau-gated J+ (App. B.1, Eq. 6-8).

    The parent arbors are rebuilt from the activations the changed child layer passes on and
    projected (NNLS) onto the parents' own connection factors; a factor's drop is the share of
    its loading lost on its routed stimuli (dominant set) or under its link weights pi.

    Parameters
    ----------
    layer : int, the child layer whose weights are pruned
    layer_links : list of (parent, k, child), the links into that layer
    X : list of (N, n_in) float64, the inputs of every layer in forward order
    weights, biases : per layer, (n_out, n_in) and (n_out,) float64, the model's parameters
    pis : list of (N,) arrays, the link weights, aligned with layer_links
    routed : list of (N,) bool, the dominant set of every link

    Assumes: a sigmoid after every layer but the last (SimpleMLP).
    """

    def __init__(self, layer, layer_links, X, weights, biases, pis, routed):
        self.layer, self.X, self.weights, self.biases = layer, X, weights, biases
        self.pis, self.routed = pis, routed
        self.factors = [(parent, k) for parent, k, child in layer_links]
        # distinct parent nodes, each with the stimuli any of its links gives a weight to
        self.parents = []
        for parent, _ in self.factors:
            if all(parent is not seen for seen, _ in self.parents):
                weighted = [pi > 0 for (q, _), pi in zip(self.factors, pis) if q is parent]
                self.parents.append((parent, np.any(weighted, 0)))
        self.base = self.loadings(X)

    def forward_from(self, W_layer):
        """Inputs of every layer after the child layer's weights are replaced by W_layer."""
        inputs = list(self.X)
        a = self.X[self.layer]
        n_layers = len(self.weights)
        for m in range(self.layer, n_layers):
            W = W_layer if m == self.layer else self.weights[m]
            z = a @ W.T + self.biases[m]
            if m + 1 < n_layers:
                a = 1 / (1 + np.exp(-z))
                inputs[m + 1] = a
        return inputs

    def loadings(self, inputs):
        """Per parent factor: (N,) true-scale loading on every stimulus (0 outside scored rows)."""
        full = {}
        for parent, rows in self.parents:
            layer_input = inputs[parent.layer_idx]
            J = compute_joint_arbors_normalized(
                parent.weight,
                layer_input,
                parent.stimulus_weights,
                stimulus_threshold=parent.stimulus_threshold,
            )
            J = np.clip(J, 0, None)[rows]
            # true scale: undo the per-stimulus L2 normalization of the inputs of inner nodes
            if np.allclose(parent.stimulus_weights, 1.0):
                scale = 1.0
            else:
                scale = np.linalg.norm(layer_input[rows], axis=1)
            F = np.zeros((len(rows), parent.connection_factors.shape[1]))
            F[rows] = fast_nnls(parent.connection_factors, J) * np.reshape(scale, (-1, 1))
            full[id(parent)] = F
        return [full[id(parent)][:, k] for parent, k in self.factors]

    def __call__(self, W_pruned):
        """(2, n_links): the dominant-set drop and the pi-weighted drop of every parent factor.

        Paper: App. C.9, M2 is the dominant-set drop, 1 - sum(new) / sum(base) over the dominant
        stimuli; the pi-weighted drop is not reported.
        """
        new = self.loadings(self.forward_from(W_pruned))
        hard, soft = [], []
        for a in range(len(self.factors)):
            routed, pi = self.routed[a], self.pis[a]
            hard.append(1 - new[a][routed].sum() / self.base[a][routed].sum())
            soft.append(1 - (pi * new[a]).sum() / (pi * self.base[a]).sum())
        return np.array([hard, soft])


def prune_top(W, importance, n):
    """A copy of W with its n most important weights set to 0; importance has W.size entries."""
    W_pruned = W.copy()
    top = np.argsort(importance.ravel())[::-1][:n]
    W_pruned.ravel()[top] = 0
    return W_pruned


def weight_importance(con_f, neg_con_f, use_neg):
    """(n_out * n_in,) importance of every weight: its mass over the connection factors, plus the
    mass over the inhibitory factors when use_neg and the fit has them.

    Paper: App. C.9, M2 ranks the weights of layer l-1 by the child's connection factors; the
    reported numbers use use_neg=False (the 'pos' block). The stored factors carry sqrt(lambda_k)
    (App. B.4), so this is a sqrt(lambda)-weighted sum of unit connection factors.
    """
    importance = con_f.sum(1)
    if use_neg and neg_con_f is not None:
        importance = importance + neg_con_f.sum(1)
    return importance


def causal_link(layer_links, fits, unif, drops, W_child, n_random, use_neg):
    """M4: prune the child layer's top weights by one fit's importance, measure the parents.

    Paper: App. C.9, measure M2 (causal): Table 3 rows "M2 own drop" and "M2 specificity", and
    Fig. 7a (8x4x2 MLP, L2 -> L1, the first count, 1% of W_1). Own drop = diagonal; specificity =
    own drop minus the mean drop of the other parent factors (in summarize_links.py). Controls:
    perm refits and random weights at matched count (App. C.9); the uniform fit is not reported.

    Parameters
    ----------
    layer_links : list of (parent, k, child)
    fits : {child tag: {fit: tuple}}; the 'perm<r>' refits are used
    unif : {fit: tuple}; the 'uniform' fit is used
    drops : ParentDrops of the child layer
    W_child : (n_out, n_in) float64, the child layer's weights
    n_random : int, random prunings per count
    use_neg : bool, add the inhibitory factors to the importance

    Returns
    -------
    dict: per pruned count the drops (rows: whose importance pruned, columns: parent factor)
    for the traced children ('actual'), their permuted-pi refits, the uniform fit and random
    weights (mean and sd over n_random draws); under 'pi_weighted' the same for pi-weighted drops

    Notes
    -----
    The random prunings draw from default_rng(0), restarted on every call: the counts share one
    stream, the pos and pos+neg runs see the same draws.
    """
    # 1. the pruned counts: fractions of the layer's weights (coarser for a small layer). Table 3
    #    uses 1% of the child layer; the 32 weights of the 8x4x2 MLP's L2 have no 1% count, and
    #    Table 3 gives that model's M2 for L2 -> L1 only
    print(f"M4 importance: {'pos+neg' if use_neg else 'pos only'}")
    n_w = W_child.size
    fractions = (0.0625, 0.125, 0.25) if n_w < 100 else (0.01, 0.02, 0.05, 0.1)
    counts = sorted({max(1, int(round(q * n_w))) for q in fractions})
    rng = np.random.default_rng(0)
    kinds = ("actual", "perm", "uniform", "random")
    M4 = {
        "parent_factors": [f"{tag(parent)}:f{k}" for parent, k in drops.factors],
        "counts": counts,
        "n_weights": n_w,
        "n_routed": [int(r.sum()) for r in drops.routed],
        **{kind: {} for kind in kinds},
        "pi_weighted": {kind: {} for kind in kinds},
    }

    def pruned_drops(con_f, neg_con_f, n):
        return drops(prune_top(W_child, weight_importance(con_f, neg_con_f, use_neg), n))

    for n in counts:
        # 2. drops after pruning by the traced children, their refits, the uniform fit, at random
        actual = np.array(
            [
                pruned_drops(child.connection_factors, child.neg_connection_factors, n)
                for parent, k, child in layer_links
            ]
        )
        perm = []
        for parent, k, child in layer_links:
            perm.append([pruned_drops(fit[1], fit[4], n) for fit in perm_fits(fits[tag(child)])])
        uniform = pruned_drops(unif["uniform"][1], unif["uniform"][4], n)
        random = np.array(
            [drops(prune_top(W_child, rng.random(W_child.shape), n)) for _ in range(n_random)]
        )

        # 3. store the dominant-set drops (j = 0) and the pi-weighted drops (j = 1)
        for j, D in ((0, M4), (1, M4["pi_weighted"])):
            D["actual"][n] = actual[:, j].tolist()
            D["perm"][n] = [np.asarray(x)[:, j].tolist() for x in perm]
            D["uniform"][n] = uniform[j].tolist()
            D["random"][n] = {
                "mean": random[:, j].mean(0).tolist(),
                "sd": random[:, j].std(0).tolist(),
            }
        perm_target = [np.asarray(x)[:, 0, i] for i, x in enumerate(perm)]
        print(f"M4 prune {n}/{n_w}: rows=pruned child, cols=parent factor drop")
        print("   actual\n", np.round(actual[:, 0], 3))
        print("   perm (target factor)", [f"{np.mean(x):.3f}±{np.std(x):.3f}" for x in perm_target])
        print("   uniform", np.round(uniform[0], 3), " random", np.round(random[:, 0].mean(0), 3))
    return M4


def score_layer(name, layer, layer_links, model, acts):
    """Stage 2 for one child layer: the measures M0 to M4 of every link into it.

    Paper: App. C.9; the paper's M1 is M2 here and its M2 is M4 here (see the module docstring).

    Parameters
    ----------
    name : 'mlp_even_odd' or 'mlp_digit'
    layer : int, the child layer index (forward order)
    layer_links : list of (parent, k, child), the links into that layer
    model : SimpleMLP, the traced model
    acts : Activations of the traced population

    Returns
    -------
    dict with 'links' and the measures 'M0' to 'M4', as saved
    """
    # 1. inputs and parameters in float64, the split, the refits, the routed sets
    _, tau = trace_settings(name)
    X = [rec.input.astype(np.float64) for rec in acts.layers]
    linear = [model.layers[i] for i in model.linear_layer_indices()]
    weights = [m.weight.detach().numpy().astype(np.float64) for m in linear]
    biases = [m.bias.detach().numpy().astype(np.float64) for m in linear]
    train = heldout_split(acts.labels_raw)
    unif = load_fits(name, f"L{layer}")
    fits = {tag(child): load_fits(name, tag(child)) for _, _, child in layer_links}
    pis = [child_weights(parent, k) for parent, k, _ in layer_links]
    routed = [dominant_mask(parent_pis(parent), k) for parent, k, _ in layer_links]

    # 2. the measures
    print(f"\n=== L{layer + 2}->L{layer + 1}: {[(tag(p), k, tag(c)) for p, k, c in layer_links]}")
    R = {"links": [f"{tag(p)}:f{k} -> {tag(c)}" for p, k, c in layer_links]}
    R["M0"] = routing_sharpness(layer_links, pis, acts.labels_raw, tau)
    R["M1"] = connection_overlap(layer_links, fits, unif)
    R["M2"] = heldout_specificity(layer_links, fits, unif, X[layer], train, routed)
    R["M3"] = routing_effect(layer_links, fits, unif)
    drops = ParentDrops(layer, layer_links, X, weights, biases, pis, routed)
    R["M4"] = {}
    for use_neg in (False,) if POS_ONLY[name] else (False, True):
        R["M4"]["pos+neg" if use_neg else "pos"] = causal_link(
            layer_links, fits, unif, drops, weights[layer], N_RANDOM[name], use_neg
        )
    return R


def _to_json(value):
    """json.dump fallback for numpy values."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inter-layer link test on one of the MLPs.")
    parser.add_argument("model", choices=sorted(BUDGET))
    parser.add_argument(
        "layers", nargs="*", type=int, help="child layer indices to run (default: all)"
    )
    parser.add_argument("--fits-only", action="store_true", help="stop after the control refits")
    parser.add_argument("--out", help="write results and caches under this folder (check runs)")
    args = parser.parse_intermixed_args(argv)
    use_output_dir(args.out)

    model, _, acts, tree = load_mlp(args.model)
    groups = links_by_child_layer(tree)
    layers = args.layers or sorted(groups)
    if not set(layers) <= set(groups):
        parser.error(f"child layers of this tree: {sorted(groups)}")
    run_fits(args.model, acts, tree, layers)
    if args.fits_only:
        return
    for layer in sorted(layers, reverse=True):
        results = {
            f"L{layer + 2}->L{layer + 1}": score_layer(
                args.model, layer, groups[layer], model, acts
            )
        }
        write_results(f"{RESULT_STEM[args.model]}{layer}", results, indent=1, default=_to_json)


if __name__ == "__main__":
    main()
