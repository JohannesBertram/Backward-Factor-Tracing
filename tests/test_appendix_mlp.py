"""Tests for the MLP appendix experiments and their summaries (scripts/appendix/README.md says
what each experiment and each stored number is).

Units: scripts/appendix/link_mlp.py, subcircuit_prune_mlp.py, summarize_links.py,
summarize_mlp.py and summarize_subcircuit.py.

The expected values come from sources that are not the code under test:
- planted trees and networks whose answer has a closed form (connection factors with disjoint
  supports, so an NNLS loading is an activation; inputs along one direction, so an R2 is a squared
  cosine);
- brute-force references written here (loops over weights, scipy.optimize.nnls on the full
  problem, AUC by counting pairs, a forward pass through the torch model);
- the stored results in logs/results/appendix/, the results the paper reports: the
  summaries are recomputed from the JSON by code written here, and the slow tests recompute the
  parts of the JSONs that need no cached control refit from the trained models.

The fast tests need no model, dataset or GPU. The slow tests at the end load the seed-0 MLPs, their
trees and MNIST through `common.load_mlp` and skip when one of them is missing.
"""

import functools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import nnls

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "appendix"))

import common  # noqa: E402
import link_mlp  # noqa: E402
import subcircuit_prune_mlp as sub  # noqa: E402
import summarize_links  # noqa: E402
import summarize_mlp  # noqa: E402
import summarize_subcircuit  # noqa: E402

from src.core.arbors import compute_joint_arbors_normalized  # noqa: E402
from src.types import Activations, BFTNode, BFTResult, LayerRecord  # noqa: E402

STORED = REPO / "logs" / "results" / "appendix"
LINK_FILES = ["link_mlp1", "link_mlp0", "link_mlp_digit1", "link_mlp_digit0"]


@pytest.fixture(autouse=True)
def _own_output_dir(monkeypatch):
    """BFT_OUTPUT_DIR is unset in every test and restored after it, also when a main() set it."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", "unset-by-the-next-line")
    monkeypatch.delenv("BFT_OUTPUT_DIR")


@functools.lru_cache(maxsize=None)
def _stored(name):
    """A stored results JSON (never mutated by the tests)."""
    with open(STORED / f"{name}.json") as f:
        return json.load(f)


# ── helpers: synthetic nodes, trees, networks ─────────────────────────────────


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _flat(weight, i, j):
    """Arbor column of weight (i, j): the arbor concatenates the output neurons' rows."""
    return i * np.shape(weight)[1] + j


def _node(layer_idx, path, weight, img, con, lams=None, sw=None, neg=None, children=(), tau=0.0):
    """An fc BFTNode; neg is None or (neg_img_factors, neg_connection_factors)."""
    img = np.asarray(img, float)
    neg_img, neg_con = (None, None) if neg is None else (np.asarray(a, float) for a in neg)
    return BFTNode(
        layer_idx=layer_idx,
        layer_name=f"layers.{layer_idx}",
        layer_type="fc",
        path=tuple(path),
        weight=np.asarray(weight, float),
        img_factors=img,
        connection_factors=np.asarray(con, float),
        lambdas=np.ones(img.shape[1]) if lams is None else np.asarray(lams, float),
        stimulus_weights=np.ones(len(img)) if sw is None else np.asarray(sw, float),
        neg_img_factors=neg_img,
        neg_connection_factors=neg_con,
        neg_lambdas=None if neg is None else np.ones(neg_img.shape[1]),
        stimulus_threshold=tau,
        children=list(children),
    )


def _random_node(rng, layer_idx, path, shape, n, k, children=(), k_neg=0):
    """A node with random nonnegative factors on an (n_out, n_in) = shape layer."""
    neg = (rng.random((n, k_neg)), rng.random((shape[0] * shape[1], k_neg))) if k_neg else None
    return _node(
        layer_idx,
        path,
        rng.normal(size=shape),
        rng.random((n, k)),
        rng.random((shape[0] * shape[1], k)),
        lams=np.sort(rng.random(k) + 0.5)[::-1],
        neg=neg,
        children=children,
    )


def _even_odd_shaped_tree(n=40, seed=0, sizes=(6, 4, 3, 2)):
    """A tree shaped like the even/odd one: root (2 factors), c0 (1 factor), c1 (2 factors) and
    the leaves c00, c10, c11; random factors. Returns (BFTResult, dict of the nodes by tag)."""
    rng = np.random.default_rng(seed)
    d_in, h0, h1, d_out = sizes
    leaves = {
        path: _random_node(rng, 0, path, (h0, d_in), n, 2, k_neg=1)
        for path in [(0, 0), (1, 0), (1, 1)]
    }
    c0 = _random_node(rng, 1, (0,), (h1, h0), n, 1, children=[leaves[(0, 0)]])
    c1 = _random_node(rng, 1, (1,), (h1, h0), n, 2, children=[leaves[(1, 0)], leaves[(1, 1)]])
    root = _random_node(rng, 2, (), (d_out, h1), n, 2, children=[c0, c1])
    tree = BFTResult(
        root=root,
        images=np.zeros((n, 1), np.float32),
        targets=np.zeros(n, np.int64),
        confidences=np.ones(n, np.float32),
    )
    nodes = {"c": root, "c0": c0, "c1": c1}
    nodes.update({common.tag(path): leaf for path, leaf in leaves.items()})
    return tree, nodes


def _network(seed=0, sizes=(6, 4, 3, 2), n=40):
    """Weights, biases and layer inputs of a sigmoid MLP with random parameters."""
    rng = np.random.default_rng(seed)
    weights = [rng.normal(size=(sizes[m + 1], sizes[m])) for m in range(len(sizes) - 1)]
    biases = [0.3 * rng.normal(size=sizes[m + 1]) for m in range(len(sizes) - 1)]
    X = [rng.random((n, sizes[0]))]
    for m in range(len(sizes) - 2):
        X.append(_sigmoid(X[-1] @ weights[m].T + biases[m]))
    return weights, biases, X


def _column_factors(W):
    """Planted connection factors, one per input neuron: factor k is the positive part of the
    weights leaving input k. Their supports are disjoint, so the NNLS loading of a positive arbor
    row on factor k is the (normalized, weighted) activation of input k."""
    n_out, n_in = W.shape
    con = np.zeros((n_out * n_in, n_in))
    for i in range(n_out):
        for k in range(n_in):
            con[_flat(W, i, k), k] = max(W[i, k], 0.0)
    return con


def _activations(X, weights, digits):
    """Activations of hand-made fc layers (targets are the parity of the digits)."""
    n = len(digits)
    records = [
        LayerRecord(name=f"layers.{m}", module=f"layers.{m}", kind="fc", weight=W, input=x)
        for m, (W, x) in enumerate(zip(weights, X))
    ]
    return Activations(
        layers=records,
        images=np.zeros((n, 1), np.float32),
        targets=np.asarray(digits) % 2,
        labels_raw=np.asarray(digits),
        confidences=np.ones(n, np.float32),
        index=np.arange(n),
    )


def _auc(positive, scores):
    """AUC by counting pairs: P(score of a positive > score of a negative) + P(tie) / 2."""
    pos, neg = scores[positive], scores[~positive]
    wins = sum(float(p > q) + 0.5 * float(p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def test_helper_flat_is_the_arbor_layout():
    """The helpers above index the arbor as the public arbor function lays it out."""
    W = np.arange(1.0, 7.0).reshape(2, 3)
    x = np.array([[0.0, 1.0, 0.0]])
    J = compute_joint_arbors_normalized(W, x, np.ones(1))
    assert J.shape == (1, 6)
    assert np.flatnonzero(J[0]).tolist() == [_flat(W, 0, 1), _flat(W, 1, 1)]
    assert J[0, _flat(W, 1, 1)] == W[1, 1]


# ══ link_mlp.py ═══════════════════════════════════════════════════════════════

# ── links_by_child_layer, perm_fits ───────────────────────────────────────────


def test_links_by_child_layer_groups_every_traced_link():
    """link_mlp: 'For each traced link parent(k) -> child', grouped by the child's layer."""
    tree, nd = _even_odd_shaped_tree()
    groups = link_mlp.links_by_child_layer(tree)
    assert sorted(groups) == [0, 1]
    expected = {
        1: [("c", 0, "c0"), ("c", 1, "c1")],
        0: [("c0", 0, "c00"), ("c1", 0, "c10"), ("c1", 1, "c11")],
    }
    for layer, triples in expected.items():
        assert len(groups[layer]) == len(triples)
        for (parent, k, child), (p_tag, k_exp, c_tag) in zip(groups[layer], triples):
            assert parent is nd[p_tag] and child is nd[c_tag] and k == k_exp
            assert child.layer_idx == layer


def test_links_by_child_layer_uses_the_factor_a_child_was_traced_from():
    """A child traced from factor 1 only is the link (parent, 1, child), not factor 0."""
    rng = np.random.default_rng(1)
    child = _random_node(rng, 0, (1,), (3, 4), 10, 2)
    root = _random_node(rng, 1, (), (2, 3), 10, 2, children=[child])
    tree = BFTResult(root=root, images=np.zeros(10), targets=np.zeros(10), confidences=np.ones(10))
    (link,) = link_mlp.links_by_child_layer(tree)[0]
    assert link[0] is root and link[1] == 1 and link[2] is child


def test_perm_fits_keeps_the_permuted_refits_and_their_order():
    """link_mlp.perm_fits: 'perm<r>', not the held-out 'ho_perm<r>', nor seeds or ho_actual."""
    names = ["ho_actual", "ho_perm0", "ho_perm1", "perm0", "perm1", "perm10", "perm2", "seed1"]
    fits = {name: (name,) for name in names}
    assert link_mlp.perm_fits(fits) == [("perm0",), ("perm1",), ("perm10",), ("perm2",)]
    assert link_mlp.perm_fits({"seed1": 1, "ho_perm0": 2}) == []


# ── read_profile, drive_profile (M1) ──────────────────────────────────────────


def test_read_profile_of_a_factor_that_reads_one_input_neuron():
    """M1: the read profile says which input neurons (child outputs) a parent factor reads. A
    factor equal to the arbor of a one-hot input reads that neuron only."""
    rng = np.random.default_rng(0)
    W = rng.random((3, 5)) + 0.1
    con = np.stack(
        [compute_joint_arbors_normalized(W, np.eye(5)[[j]], np.ones(1))[0] for j in (4, 1)], 1
    )
    parent = _node(1, (), W, np.ones((2, 2)), con)
    for k, j in enumerate((4, 1)):
        profile = link_mlp.read_profile(parent, k)
        assert profile.shape == (5,)
        expected = np.zeros(5)
        expected[j] = W[:, j].sum()
        np.testing.assert_allclose(profile, expected)


def test_read_profile_agrees_with_a_loop_over_weights():
    """read_profile sums factor k's mass over the output neurons, per input neuron."""
    rng = np.random.default_rng(2)
    W = rng.normal(size=(4, 3))
    parent = _node(1, (), W, np.ones((2, 2)), rng.random((12, 2)))
    for k in range(2):
        expected = [
            sum(parent.connection_factors[_flat(W, i, j), k] for i in range(4)) for j in range(3)
        ]
        np.testing.assert_allclose(link_mlp.read_profile(parent, k), expected)


def test_drive_profile_is_the_reconstructed_arbor_mass_per_output_neuron():
    """M1: the drive profile is the arbor mass a child factorization (loadings x connection
    factors, summed over stimuli) puts on each of its output neurons."""
    rng = np.random.default_rng(3)
    W = rng.normal(size=(4, 3))
    img, con = rng.random((7, 2)), rng.random((12, 2))
    recon = (img @ con.T).sum(0)  # (n_out * n_in,) reconstructed arbor, summed over stimuli
    expected = [sum(recon[_flat(W, i, j)] for j in range(3)) for i in range(4)]
    profile = link_mlp.drive_profile(img, con, W)
    assert profile.shape == (4,)
    np.testing.assert_allclose(profile, expected)


def test_drive_profile_of_planted_factors_and_gain():
    """A factor on the weights of output neuron i drives neuron i only, in proportion to its
    stimulus mass; doubling every loading doubles the profile."""
    W = np.ones((3, 2))
    con = np.zeros((6, 2))
    con[[_flat(W, 0, 0), _flat(W, 0, 1)], 0] = [1.0, 2.0]  # factor 0: neuron 0
    con[_flat(W, 2, 1), 1] = 5.0  # factor 1: neuron 2
    img = np.array([[1.0, 0.0], [1.0, 0.5], [0.0, 0.5]])  # masses 2 and 1
    profile = link_mlp.drive_profile(img, con, W)
    np.testing.assert_allclose(profile, [2 * 3.0, 0.0, 1 * 5.0])
    np.testing.assert_allclose(link_mlp.drive_profile(2 * img, con, W), 2 * profile)


# ── routing_sharpness (M0) ────────────────────────────────────────────────────

M0_DIGITS = np.array([0, 0, 0, 1, 1, 1, 3, 3, 4, 4])
M0_PI = np.array([1, 1, 1, 0.95, 0.5, 0.05, 0, 0, 0, 0])


def _m0_links(parent_sw=None):
    rng = np.random.default_rng(0)
    c0 = _random_node(rng, 0, (0,), (3, 4), 10, 1)
    c1 = _random_node(rng, 0, (1,), (3, 4), 10, 1)
    parent = _random_node(rng, 1, (), (2, 3), 10, 2, children=[c0, c1])
    if parent_sw is not None:
        parent.stimulus_weights = np.asarray(parent_sw, float)
    return [(parent, 0, c0), (parent, 1, c1)]


def test_routing_sharpness_hand_computed():
    """M0 'how binary the link weights pi are': shares of pi above 0.9 and below 0.1, the
    effective sample size (sum pi)^2 / sum pi^2 as a fraction of the stimuli, the stimuli the
    tau gate keeps, the mean pi per digit and the overlap of the gated sets."""
    rows = link_mlp.routing_sharpness(_m0_links(), [M0_PI, 1 - M0_PI], M0_DIGITS, tau=0.0)
    assert [row["child"] for row in rows] == ["c0", "c1"]
    r0, r1 = rows
    assert r0["frac_pi_gt_0.9"] == pytest.approx(4 / 10)
    assert r0["frac_pi_lt_0.1"] == pytest.approx(5 / 10)
    assert r1["frac_pi_gt_0.9"] == pytest.approx(5 / 10)
    assert r1["frac_pi_lt_0.1"] == pytest.approx(4 / 10)
    # sum pi = 4.5, sum pi^2 = 3 + 0.9025 + 0.25 + 0.0025
    assert r0["ess_frac"] == pytest.approx(4.5**2 / 4.155 / 10)
    assert r1["ess_frac"] == pytest.approx(5.5**2 / 5.155 / 10)
    # tau = 0 keeps every stimulus with a positive weight: 0..5 and 3..9, which share 3..5
    assert (r0["n_gated_in"], r1["n_gated_in"]) == (6, 7)
    assert r0["gate_jaccard_with_others"] == pytest.approx({"c1": 3 / 10})
    assert r1["gate_jaccard_with_others"] == pytest.approx({"c0": 3 / 10})
    assert r0["mean_pi_by_digit"] == pytest.approx({0: 1.0, 1: 0.5, 3: 0.0, 4: 0.0})
    assert r1["mean_pi_by_digit"] == pytest.approx({0: 0.0, 1: 0.5, 3: 1.0, 4: 1.0})


def test_routing_sharpness_shares_are_over_the_parents_own_stimuli():
    """The shares and the effective sample size are relative to the stimuli the parent itself
    was traced on (stimulus weight above 0), here the first 8 of 10."""
    parent_sw = np.array([1, 1, 0.5, 0.5, 1, 1, 0.2, 0.2, 0, 0])
    rows = link_mlp.routing_sharpness(_m0_links(parent_sw), [M0_PI, 1 - M0_PI], M0_DIGITS, tau=0.0)
    assert rows[0]["frac_pi_gt_0.9"] == pytest.approx(4 / 8)
    assert rows[0]["frac_pi_lt_0.1"] == pytest.approx(3 / 8)
    assert rows[0]["ess_frac"] == pytest.approx(4.5**2 / 4.155 / 8)


@pytest.mark.parametrize("tau", [0.0, 0.3, 0.5, 0.7])
def test_routing_sharpness_gate_counts_the_rows_the_arbor_keeps(tau):
    """n_gated_in is the number of stimuli the trace's tau gate keeps: the rows of the arbor
    that compute_joint_arbors_normalized leaves non-zero at the same tau."""
    rng = np.random.default_rng(4)
    pis = [M0_PI, 1 - M0_PI]
    rows = link_mlp.routing_sharpness(_m0_links(), pis, M0_DIGITS, tau=tau)
    W, x = rng.random((3, 4)) + 0.1, rng.random((10, 4)) + 0.1
    kept = [
        np.any(compute_joint_arbors_normalized(W, x, pi, stimulus_threshold=tau) != 0, axis=1)
        for pi in pis
    ]
    assert [row["n_gated_in"] for row in rows] == [int(k.sum()) for k in kept]
    jaccard = (kept[0] & kept[1]).sum() / (kept[0] | kept[1]).sum()
    assert rows[0]["gate_jaccard_with_others"]["c1"] == pytest.approx(jaccard)


def test_routing_sharpness_of_a_binary_split():
    """Limit case: binary, complementary weights. Every pi is 0 or 1, the effective sample size
    is the number of routed stimuli, and the gated sets do not overlap."""
    pi = (M0_DIGITS % 2 == 0).astype(float)  # 5 of 10 stimuli
    rows = link_mlp.routing_sharpness(_m0_links(), [pi, 1 - pi], M0_DIGITS, tau=0.5)
    for row in rows:
        assert row["frac_pi_gt_0.9"] + row["frac_pi_lt_0.1"] == pytest.approx(1.0)
        assert row["ess_frac"] == pytest.approx(0.5)
        assert row["n_gated_in"] == 5
        assert list(row["gate_jaccard_with_others"].values()) == [0.0]
    assert rows[0]["mean_pi_by_digit"] == {0: 1.0, 1: 0.0, 3: 0.0, 4: 1.0}


# ── connection_overlap (M1) ───────────────────────────────────────────────────


def _row_factor(W, rows, k=1):
    """(n_out * n_in, k) connection factors with equal mass on the weights of the given output
    neurons (rows of W) and none elsewhere."""
    con = np.zeros((W.size, k))
    for i in rows:
        for j in range(W.shape[1]):
            con[_flat(W, i, j), :] = 1.0
    return con


def _fit(con, n=4, neg_con=None):
    """A cached control refit in the 6-tuple layout, with unit loadings on n stimuli."""
    con = np.asarray(con, float)
    img = np.ones((n, con.shape[1]))
    if neg_con is None:
        return (img, con, np.ones(con.shape[1]), None, None, None)
    return (img, con, np.ones(con.shape[1]), np.ones((n, neg_con.shape[1])), neg_con, None)


def _overlap_setup():
    """Three links of one parent. Parent factor i reads hidden neuron i; child 0 drives neuron
    0, child 1 neurons 0 and 1 equally, child 2 neuron 2. So cos(read_i, drive_j) is
    [[1, 1/sqrt2, 0], [0, 1/sqrt2, 0], [0, 0, 1]] (rows: parent factor, columns: child)."""
    W_parent, W_child = np.ones((2, 3)), np.ones((3, 2))
    parent_con = np.zeros((6, 3))
    for k in range(3):
        parent_con[[_flat(W_parent, 0, k), _flat(W_parent, 1, k)], k] = [1.0, 3.0]
    driven = [[0], [0, 1], [2]]
    children = [
        _node(0, (k,), W_child, np.ones((4, 1)), _row_factor(W_child, rows))
        for k, rows in enumerate(driven)
    ]
    parent = _node(1, (), W_parent, np.ones((4, 3)), parent_con, children=children)
    layer_links = [(parent, k, child) for k, child in enumerate(children)]
    e = [_row_factor(W_child, rows) for rows in ([0], [1], [2])]
    fits = {
        # child 0: one refit like the child (cos 1), one like child 1 (cos 1/sqrt2); the
        # held-out refit drives the wrong neuron and must not enter
        "c0": {"ho_perm0": _fit(e[2]), "perm0": _fit(e[0]), "perm1": _fit(e[0] + e[1])},
        "c1": {"perm0": _fit(e[1]), "seed1": _fit(e[2])},
        "c2": {"perm0": _fit(e[0])},
    }
    unif = {"uniform": _fit(e[0] + e[1] + e[2]), "ho_uniform": _fit(e[0])}
    return layer_links, fits, unif


def test_connection_overlap_planted_matrix_and_specificity():
    """M1 'cos(parent factor's input-neuron read profile, child's output-neuron drive profile)';
    key metric: a child matches its own parent factor better than the other parent factors."""
    s = 1 / np.sqrt(2)
    M1 = link_mlp.connection_overlap(*_overlap_setup())
    np.testing.assert_allclose(
        M1["matrix_parent_x_child"], [[1, s, 0], [0, s, 0], [0, 0, 1]], atol=1e-9
    )
    np.testing.assert_allclose(M1["diag"], [1, s, 1], atol=1e-9)
    # own parent minus the mean of the other parents, per child (a column of the matrix);
    # the row of child 1 would give 1/sqrt2 instead
    np.testing.assert_allclose(M1["specificity"], [1.0, s - s / 2, 1.0], atol=1e-9)


def test_connection_overlap_controls():
    """M1 controls: the permuted-pi refits (not the held-out ones) and the uniform fit get the
    cosine with the child's own parent factor, the share of refits reaching the traced child,
    and the same specificity."""
    s = 1 / np.sqrt(2)
    M1 = link_mlp.connection_overlap(*_overlap_setup())
    null = M1["perm_null"]
    assert [x["n"] for x in null] == [2, 1, 1]
    assert null[0]["mean"] == pytest.approx((1 + s) / 2)
    assert null[0]["max"] == pytest.approx(1.0)
    assert null[0]["sd"] == pytest.approx((1 - s) / 2)
    assert null[1]["mean"] == pytest.approx(1.0)  # refit drives neuron 1, parent 1 reads it
    assert null[2]["mean"] == pytest.approx(0.0, abs=1e-9)
    # share of refits with a cosine at least the traced child's: child 0 1/2, child 1 1/1
    assert M1["perm_p"] == [0.5, 1.0, 0.0]
    # the uniform fit drives all three neurons equally: cos 1/sqrt3 with every parent factor
    np.testing.assert_allclose(M1["uniform"], [1 / np.sqrt(3)] * 3)
    np.testing.assert_allclose(M1["specificity_uniform"], [0, 0, 0], atol=1e-9)
    # child 0's refits: 1 - 0 and 1/sqrt2 - mean(1/sqrt2, 0)
    spec_perm = M1["specificity_perm"]
    assert spec_perm[0]["mean"] == pytest.approx((1 + s / 2) / 2)
    assert spec_perm[0]["max"] == pytest.approx(1.0)
    assert spec_perm[1]["mean"] == pytest.approx(1.0)
    assert spec_perm[2]["mean"] == pytest.approx(0 - (1 + 0) / 2)


# ── heldout_fit_scores, heldout_specificity (M2) ──────────────────────────────


def test_heldout_fit_scores_limits():
    """M2 score: R2 of the non-negative fit. 1 for a row in the cone of the basis, 0 for a row
    orthogonal to it or reachable only with a negative coefficient."""
    con = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    joint = np.array(
        [
            [3.0, 3.0, 4.0, 0.0],  # 3 * factor 0 + 2 * factor 1
            [0.0, 0.0, 0.0, 5.0],  # orthogonal to both
            [1.0, 1.0, 0.0, 0.0],  # factor 0
        ]
    )
    np.testing.assert_allclose(link_mlp.heldout_fit_scores(con, joint), [1, 0, 1], atol=1e-8)
    opposite = np.array([[1.0], [-1.0], [0.0], [0.0]])
    np.testing.assert_allclose(
        link_mlp.heldout_fit_scores(opposite, np.array([[-1.0, 1.0, 0.0, 0.0]])), [0.0], atol=1e-8
    )


def test_heldout_fit_scores_single_factor_is_the_squared_cosine():
    """Closed form for one factor and non-negative rows: R2 = cos^2(row, factor), whatever the
    gain of the row or of the factor."""
    rng = np.random.default_rng(5)
    a, joint = rng.random(9), rng.random((6, 9))
    cos2 = (joint @ a) ** 2 / ((a @ a) * (joint**2).sum(1))
    np.testing.assert_allclose(link_mlp.heldout_fit_scores(a[:, None], joint), cos2, atol=1e-8)
    gains = rng.random(6)[:, None] + 0.5
    np.testing.assert_allclose(
        link_mlp.heldout_fit_scores(7.0 * a[:, None], gains * joint), cos2, atol=1e-8
    )


def test_heldout_fit_scores_agree_with_scipy_nnls():
    """Reference: scipy.optimize.nnls of every row on the full basis."""
    rng = np.random.default_rng(6)
    con = rng.random((12, 3))
    joint = np.clip(rng.normal(size=(15, 12)), 0, None)
    expected = []
    for row in joint:
        coef, _ = nnls(con, row)
        expected.append(1 - ((row - con @ coef) ** 2).sum() / (row**2).sum())
    scores = link_mlp.heldout_fit_scores(con, joint)
    np.testing.assert_allclose(scores, expected, atol=1e-7)
    assert scores.min() >= -1e-9 and scores.max() <= 1 + 1e-9


M2_W = np.array([[1.0, 2.0], [3.0, 4.0]])
M2_BASIS = {"own0": [1.0, 0, 3.0, 0], "own1": [0, 2.0, 0, 4.0], "all": [1.0, 2.0, 3.0, 4.0]}


def _m2_setup(same_parent=True):
    """Two children of a 2x2 layer and three kinds of stimuli, each along one input direction:
    A (routed to child 0) = (1, .5), B (routed to child 1) = (.5, 1), C (routed to nobody) =
    (1, .2), times a random gain. Held out: the last 4 of 10 A, 3 of 6 B, 2 of 8 C."""
    rng = np.random.default_rng(7)
    kinds = np.repeat(["A", "B", "C"], [10, 6, 8])
    direction = {"A": (1.0, 0.5), "B": (0.5, 1.0), "C": (1.0, 0.2)}
    x = np.array([direction[kind] for kind in kinds]) * (rng.random((24, 1)) + 0.5)
    train = np.ones(24, bool)
    train[[6, 7, 8, 9, 13, 14, 15, 22, 23]] = False
    routed = [kinds == "A", kinds == "B"]
    children = [_node(0, (k,), M2_W, np.ones((24, 1)), np.ones((4, 1))) for k in range(2)]
    if same_parent:
        parent = _node(1, (), np.ones((1, 2)), np.ones((24, 2)), np.ones((2, 2)))
        parent.children = children
        layer_links = [(parent, 0, children[0]), (parent, 1, children[1])]
    else:
        children = [_node(0, (k, 0), M2_W, np.ones((24, 1)), np.ones((4, 1))) for k in range(2)]
        parents = [
            _node(1, (k,), np.ones((1, 2)), np.ones((24, 1)), np.ones((2, 1)), children=[c])
            for k, c in enumerate(children)
        ]
        layer_links = [(parents[0], 0, children[0]), (parents[1], 0, children[1])]

    def basis(name):
        return _fit(np.array(M2_BASIS[name])[:, None])[:3]

    tags = [common.tag(c) for c in children]
    fits = {
        # child 0: held-out refits with the sibling's basis and with its own; 'perm0' is not a
        # held-out fit and must not enter
        tags[0]: {
            "ho_actual": basis("own0"),
            "ho_perm0": basis("own1"),
            "ho_perm1": basis("own0"),
            "perm0": _fit(np.array(M2_BASIS["own1"])[:, None]),
        },
        tags[1]: {"ho_actual": basis("own1"), "ho_perm0": basis("all")},
    }
    unif = {"ho_uniform": basis("all"), "uniform": _fit(np.ones((4, 1)))}
    return (layer_links, fits, unif, x, train, routed), kinds[~train], tags


def _m2_expected_scores(kinds_test):
    """Closed form: R2 of a one-factor fit is the squared cosine of the stimulus's arbor (the
    weights times its input direction) with the factor."""
    arbor = {
        "A": (M2_W * [1.0, 0.5]).ravel(),
        "B": (M2_W * [0.5, 1.0]).ravel(),
        "C": (M2_W * [1.0, 0.2]).ravel(),
    }
    scores = {}
    for name, a in M2_BASIS.items():
        a = np.array(a)
        scores[name] = np.array(
            [(arbor[k] @ a) ** 2 / ((a @ a) * (arbor[k] @ arbor[k])) for k in kinds_test]
        )
    return scores


def test_heldout_specificity_auc_from_planted_bases():
    """M2 'AUC of the child's connection basis (fit on 70% of the stimuli) for telling routed
    from non-routed held-out stimuli': scores on the held-out stimuli only, positives are the
    child's dominant set."""
    args, kinds_test, _ = _m2_setup()
    M2 = link_mlp.heldout_specificity(*args)
    score = _m2_expected_scores(kinds_test)
    is_a, is_b = kinds_test == "A", kinds_test == "B"
    c0, c1 = M2["per_child"]
    assert (c0["child"], c1["child"]) == ("c0", "c1")
    assert (c0["n_pos"], c0["n_neg"]) == (4, 5)
    assert (c1["n_pos"], c1["n_neg"]) == (3, 6)
    # child 0: C (unrouted, even closer to its basis than A) outranks A, B does not
    assert _auc(is_a, score["own0"]) == pytest.approx(12 / 20)
    assert c0["auc"] == pytest.approx(_auc(is_a, score["own0"]))
    assert c1["auc"] == pytest.approx(1.0)
    assert c0["auc_uniform"] == pytest.approx(_auc(is_a, score["all"]))
    assert c1["auc_uniform"] == pytest.approx(_auc(is_b, score["all"]))
    # the held-out permuted refits of child 0: the sibling's basis and its own
    perm = [_auc(is_a, score["own1"]), _auc(is_a, score["own0"])]
    assert c0["auc_perm"]["n"] == 2
    assert c0["auc_perm"]["mean"] == pytest.approx(np.mean(perm))
    assert c0["auc_perm"]["max"] == pytest.approx(max(perm))
    assert c1["auc_perm"]["n"] == 1
    assert c1["auc_perm"]["mean"] == pytest.approx(_auc(is_b, score["all"]))


def test_heldout_specificity_sibling_auc_and_mean_fit():
    """M2: against the siblings' dominant sets only (same parent node), the unrouted stimuli
    drop out; the mean fit matrix has the child bases in rows and the routed sets in columns."""
    args, kinds_test, _ = _m2_setup()
    M2 = link_mlp.heldout_specificity(*args)
    score = _m2_expected_scores(kinds_test)
    is_a, is_b = kinds_test == "A", kinds_test == "B"
    c0, c1 = M2["per_child"]
    assert c0["auc_vs_sibling_routed"] == pytest.approx(1.0)  # A against B only
    assert c0["auc_vs_sibling_routed"] > c0["auc"]
    assert c1["auc_vs_sibling_routed"] == pytest.approx(1.0)
    expected = [
        [score["own0"][is_a].mean(), score["own0"][is_b].mean()],
        [score["own1"][is_a].mean(), score["own1"][is_b].mean()],
    ]
    np.testing.assert_allclose(M2["mean_fit_basis_x_routed_set"], expected, atol=1e-7)
    np.testing.assert_allclose(expected, [[2 / 3, 1 / 9], [1 / 3, 8 / 9]])
    np.testing.assert_allclose(
        M2["uniform_basis_x_routed_set"],
        [score["all"][is_a].mean(), score["all"][is_b].mean()],
        atol=1e-7,
    )


def test_heldout_specificity_without_siblings():
    """Children of different parent nodes have no sibling set: the sibling AUC is None."""
    args, _, tags = _m2_setup(same_parent=False)
    M2 = link_mlp.heldout_specificity(*args)
    assert [c["child"] for c in M2["per_child"]] == tags == ["c00", "c10"]
    assert [c["auc_vs_sibling_routed"] for c in M2["per_child"]] == [None, None]
    assert M2["per_child"][0]["auc"] == pytest.approx(12 / 20)


# ── routing_effect (M3) ───────────────────────────────────────────────────────


def test_routing_effect_matched_cosines():
    """M3 'matched cosine of the child's connection factors vs the refits': 1 for a refit with
    the same factors in another order and scale, the mean over the best one-to-one matching
    otherwise; controls are the seed refits, the permuted-pi refits, the uniform fit and the
    other children."""
    e = np.eye(6)
    W = np.ones((3, 2))
    child = _node(0, (0,), W, np.ones((4, 2)), e[:, [0, 1]])
    other = _node(0, (1,), W, np.ones((4, 2)), e[:, [4, 5]])
    parent = _node(
        1, (), np.ones((1, 3)), np.ones((4, 2)), np.ones((3, 2)), children=[child, other]
    )
    fits = {
        "c0": {
            "ho_perm0": _fit(e[:, [4, 5]])[:3],  # held out: not a control of M3
            "perm0": _fit(e[:, [0, 2]]),  # one factor shared: (1 + 0) / 2
            "perm1": _fit(e[:, [1, 0]]),  # the same factors, swapped
            "seed1": _fit(3.0 * e[:, [1, 0]])[:3],
            "seed2": _fit(e[:, [0, 3]])[:3],
        },
        "c1": {"perm0": _fit(e[:, [4, 5]]), "seed1": _fit(e[:, [5, 4]])[:3]},
    }
    mixed = np.stack([(e[:, 0] + e[:, 1]) / np.sqrt(2), e[:, 3]], 1)
    unif = {"uniform": _fit(mixed)}
    s = 1 / np.sqrt(2)
    r0, r1 = link_mlp.routing_effect([(parent, 0, child), (parent, 1, other)], fits, unif)
    assert (r0["child"], r1["child"]) == ("c0", "c1")
    np.testing.assert_allclose(r0["seed_refit"], [1.0, 0.5])
    assert r0["perm"]["n"] == 2
    assert r0["perm"]["mean"] == pytest.approx(0.75)
    assert r0["perm"]["max"] == pytest.approx(1.0)
    # both factors match the mixed uniform factor at 1/sqrt2, but only one can take it
    assert r0["uniform"] == pytest.approx(s / 2)
    np.testing.assert_allclose(r0["best_match_uniform_per_factor"], [s, s])
    np.testing.assert_allclose(r0["best_match_perm_per_factor"], [1.0, 0.5])
    assert r0["other_children"] == pytest.approx({"c1": 0.0})
    assert r1["other_children"] == pytest.approx({"c0": 0.0})
    np.testing.assert_allclose(r1["seed_refit"], [1.0])
    assert r1["perm"]["mean"] == pytest.approx(1.0)
    assert r1["uniform"] == pytest.approx(0.0)


# ── ParentDrops, prune_top, weight_importance (M4) ────────────────────────────

ROOT_W = np.array([[1.0, -0.5, 0.7], [-0.3, 0.8, 0.4]])  # every column has a positive weight


def _root_drops(seed=0, n=40):
    """ParentDrops for child layer 1 of a 6-4-3-2 sigmoid net. The root's planted factor k is
    the positive part of the weights leaving hidden unit k, so its loading on a stimulus is the
    activation of that unit (closed form), and pruning weights into unit k changes factor k only.
    """
    weights, biases, X = _network(seed, n=n)
    weights[2] = ROOT_W
    rng = np.random.default_rng(seed + 100)
    pis = rng.dirichlet([0.3, 0.3, 0.3], size=n).T
    pis[:, :5] = 0  # stimuli no link gives a weight to
    routed = [common.dominant_mask(list(pis), k) for k in range(3)]
    children = [_node(1, (k,), weights[1], np.ones((n, 1)), np.ones((12, 1))) for k in range(3)]
    root = _node(2, (), ROOT_W, np.ones((n, 3)), _column_factors(ROOT_W), children=children)
    layer_links = [(root, k, children[k]) for k in range(3)]
    drops = link_mlp.ParentDrops(1, layer_links, X, weights, biases, list(pis), routed)
    return drops, layer_links, (weights, biases, X), list(pis), routed


def test_parent_drops_unpruned_weights_give_zero():
    """M4: nothing pruned, nothing dropped (both the dominant-set and the pi-weighted drop)."""
    drops, _, (weights, _, _), _, _ = _root_drops()
    out = drops(weights[1])
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, 0.0, atol=1e-12)


def test_parent_drops_forward_from_recomputes_the_layers_above():
    """forward_from: the inputs of the layers above the child layer follow from the replaced
    weights through the sigmoid units; the inputs up to the child layer stay as collected."""
    drops, _, (weights, biases, X), _, _ = _root_drops()
    same = drops.forward_from(weights[1])
    for a, b in zip(same, X):
        np.testing.assert_allclose(a, b)
    W_new = weights[1] * np.array([[0.0], [1.0], [2.0]])
    inputs = drops.forward_from(W_new)
    assert len(inputs) == 3
    np.testing.assert_array_equal(inputs[0], X[0])
    np.testing.assert_array_equal(inputs[1], X[1])
    np.testing.assert_allclose(inputs[2], _sigmoid(X[1] @ W_new.T + biases[1]))


def test_parent_drops_root_loadings_are_the_hidden_activations():
    """Planted root: the loading of factor k is the activation of hidden unit k on the stimuli
    some link gives a weight to, and 0 on the others ('0 outside scored rows')."""
    drops, _, (_, _, X), pis, _ = _root_drops()
    scored = np.any(np.array(pis) > 0, axis=0)
    assert not scored[:5].any() and scored[5:].all()
    loadings = drops.loadings(X)
    assert len(loadings) == 3
    for k in range(3):
        np.testing.assert_allclose(loadings[k], np.where(scored, X[2][:, k], 0.0), atol=1e-7)


@pytest.mark.parametrize("unit", [0, 1, 2])
def test_parent_drops_closed_form_and_specificity(unit):
    """M4 'prune the child's top weights, re-project the parent arbor, drop of every parent
    factor's loading on its routed stimuli'. Zeroing all weights into hidden unit j leaves it at
    sigmoid(bias_j): parent factor j drops by the closed form, the other factors by 0."""
    drops, _, (weights, biases, X), pis, routed = _root_drops()
    W_pruned = weights[1].copy()
    W_pruned[unit] = 0
    hard, soft = drops(W_pruned)
    rest = _sigmoid(biases[1][unit])
    expected_hard = 1 - rest * routed[unit].sum() / X[2][routed[unit], unit].sum()
    expected_soft = 1 - rest * pis[unit].sum() / (pis[unit] * X[2][:, unit]).sum()
    assert hard[unit] == pytest.approx(expected_hard, abs=1e-7)
    assert soft[unit] == pytest.approx(expected_soft, abs=1e-7)
    others = [k for k in range(3) if k != unit]
    np.testing.assert_allclose(hard[others], 0.0, atol=1e-7)
    np.testing.assert_allclose(soft[others], 0.0, atol=1e-7)


def test_parent_drops_partial_pruning_closed_form():
    """Any replaced child weights: the drop of root factor k is the share of unit k's activation
    lost on the routed set (hard) or under pi (soft)."""
    drops, _, (weights, biases, X), pis, routed = _root_drops(seed=3)
    rng = np.random.default_rng(8)
    W_pruned = weights[1] * (rng.random(weights[1].shape) > 0.4)
    new = _sigmoid(X[1] @ W_pruned.T + biases[1])
    hard, soft = drops(W_pruned)
    for k in range(3):
        assert hard[k] == pytest.approx(
            1 - new[routed[k], k].sum() / X[2][routed[k], k].sum(), abs=1e-7
        )
        assert soft[k] == pytest.approx(
            1 - (pis[k] * new[:, k]).sum() / (pis[k] * X[2][:, k]).sum(), abs=1e-7
        )


def _inner_drops(planted, seed=0, n=40, tau=0.5):
    """ParentDrops for child layer 0: the parents are two inner nodes of layer 1 (c0 with one
    link, c1 with two), traced under stimulus weights and a tau gate."""
    weights, biases, X = _network(seed, n=n)
    rng = np.random.default_rng(seed + 200)
    weights[1] = np.abs(weights[1]) * np.where(rng.random(weights[1].shape) > 0.3, 1, -1)
    weights[1][0] = np.abs(weights[1][0])  # every column keeps a positive weight
    X[2] = _sigmoid(X[1] @ weights[1].T + biases[1])
    sw = [rng.random(n), rng.random(n)]
    parents = []
    for p in range(2):
        if planted:
            con = _column_factors(weights[1])
        else:
            con = rng.random((weights[1].size, 1 + p))
        parents.append(
            _node(1, (p,), weights[1], np.ones((n, con.shape[1])), con, sw=sw[p], tau=tau)
        )
    link_ids = [(0, 0), (1, 0), (1, 1)]
    leaves = [_node(0, (p, k), weights[0], np.ones((n, 1)), np.ones((24, 1))) for p, k in link_ids]
    layer_links = [(parents[p], k, leaf) for (p, k), leaf in zip(link_ids, leaves)]
    pis = [rng.random(n) * (rng.random(n) > 0.25) for _ in link_ids]
    routed = [pi > 0.5 for pi in pis]
    drops = link_mlp.ParentDrops(0, layer_links, X, weights, biases, pis, routed)
    return drops, layer_links, (weights, biases, X), pis, routed


def _reference_loadings(layer_links, inputs, pis):
    """Reference for ParentDrops.loadings, from its docstring: the parent's arbor as the trace
    builds it, clipped, NNLS (scipy, full problem) on the parent's connection factors, and for an
    inner node times the L2 norm of the stimulus's input; 0 where no link of the parent has a
    weight."""
    out = []
    for parent, k, _ in layer_links:
        x = inputs[parent.layer_idx]
        J = compute_joint_arbors_normalized(
            parent.weight, x, parent.stimulus_weights, stimulus_threshold=parent.stimulus_threshold
        )
        J = np.clip(J, 0, None)
        scored = np.any([pi > 0 for (q, _, _), pi in zip(layer_links, pis) if q is parent], axis=0)
        is_root = np.allclose(parent.stimulus_weights, 1.0)
        loading = np.zeros(len(x))
        for s in np.flatnonzero(scored):
            coef, _ = nnls(parent.connection_factors, J[s])
            loading[s] = coef[k] * (1.0 if is_root else np.linalg.norm(x[s]))
        out.append(loading)
    return out


def test_parent_drops_inner_parent_true_scale_closed_form():
    """Inner parents: the loading is at the true scale of the activations (the per-stimulus L2
    normalization is undone). With planted factors it is weight x activation of the unit the
    factor reads on the stimuli the parent's tau gate keeps, and 0 on the gated ones."""
    drops, layer_links, (_, _, X), pis, _ = _inner_drops(planted=True)
    loadings = drops.loadings(X)
    for (parent, k, _), loading in zip(layer_links, loadings):
        sw = parent.stimulus_weights
        scored = np.any([pi > 0 for (q, _, _), pi in zip(layer_links, pis) if q is parent], axis=0)
        gate = sw >= np.quantile(sw, parent.stimulus_threshold)
        np.testing.assert_allclose(loading, scored * gate * sw * X[1][:, k], atol=1e-6)
        assert (loading[scored & gate] > 0).all() and (gate.sum() < len(sw))


@pytest.mark.parametrize("planted", [True, False])
def test_parent_drops_inner_parents_agree_with_reference(planted):
    """Two distinct parent nodes, one of them with two links: base loadings and both drops agree
    with the reference projection (scipy NNLS) after a random pruning of the child layer."""
    drops, layer_links, (weights, biases, X), pis, routed = _inner_drops(planted)
    base = _reference_loadings(layer_links, X, pis)
    for got, expected in zip(drops.loadings(X), base):
        np.testing.assert_allclose(got, expected, atol=1e-6)
    rng = np.random.default_rng(9)
    W_pruned = weights[0] * (rng.random(weights[0].shape) > 0.3)
    inputs = [X[0], _sigmoid(X[0] @ W_pruned.T + biases[0]), None]
    new = _reference_loadings(layer_links, inputs, pis)
    hard, soft = drops(W_pruned)
    for a in range(3):
        assert hard[a] == pytest.approx(
            1 - new[a][routed[a]].sum() / base[a][routed[a]].sum(), abs=1e-6
        )
        assert soft[a] == pytest.approx(
            1 - (pis[a] * new[a]).sum() / (pis[a] * base[a]).sum(), abs=1e-6
        )
    assert np.abs(hard).max() > 1e-3  # the pruning did change the loadings


def test_prune_top_zeroes_the_n_most_important_weights():
    """prune_top: a copy with the n most important weights at 0; the rest and W itself stay."""
    W = np.arange(1.0, 13.0).reshape(3, 4)
    importance = np.array([5, 0, 9, 1, 2, 8, 0, 3, 7, 4, 6, 0.5])
    W_before = W.copy()
    pruned = link_mlp.prune_top(W, importance, 3)
    expected = W.copy()
    expected.ravel()[[2, 5, 8]] = 0  # importance 9, 8, 7
    np.testing.assert_array_equal(pruned, expected)
    np.testing.assert_array_equal(W, W_before)
    # importance may come in the shape of W
    np.testing.assert_array_equal(link_mlp.prune_top(W, importance.reshape(3, 4), 3), expected)
    np.testing.assert_array_equal(link_mlp.prune_top(W, importance, 0), W)
    np.testing.assert_array_equal(link_mlp.prune_top(W, importance, 12), np.zeros((3, 4)))


def test_prune_top_counts_are_nested():
    """Pruning more weights prunes a superset (the M4 counts form a nested sweep)."""
    rng = np.random.default_rng(10)
    W, importance = rng.normal(size=(5, 6)), rng.random(30)
    zero_2 = link_mlp.prune_top(W, importance, 2) == 0
    zero_7 = link_mlp.prune_top(W, importance, 7) == 0
    assert zero_2.sum() == 2 and zero_7.sum() == 7 and (zero_7 | ~zero_2).all()


def test_weight_importance_sums_the_factor_mass_per_weight():
    """weight_importance: mass over the connection factors, plus the inhibitory factors only
    when use_neg and the fit has them."""
    con = np.array([[1.0, 2.0], [0.0, 0.5], [3.0, 0.0]])
    neg = np.array([[10.0], [20.0], [0.0]])
    np.testing.assert_allclose(link_mlp.weight_importance(con, neg, False), [3.0, 0.5, 3.0])
    np.testing.assert_allclose(link_mlp.weight_importance(con, neg, True), [13.0, 20.5, 3.0])
    np.testing.assert_allclose(link_mlp.weight_importance(con, None, True), [3.0, 0.5, 3.0])
    np.testing.assert_allclose(link_mlp.weight_importance(con, None, False), [3.0, 0.5, 3.0])


# ── causal_link (M4) ──────────────────────────────────────────────────────────


def _row_importance(W, row, values):
    """(W.size, 1) connection factor with the given mass on the weights of one output neuron."""
    con = np.zeros((W.size, 1))
    for j, v in enumerate(values):
        con[_flat(W, row, j), 0] = v
    return con


def _causal_setup(n_random=4):
    """The planted root of _root_drops with a 4-unit input layer of the child layer (12 child
    weights -> 16 with a 4x4 child layer). Child k's connection factor lies on the weights into
    hidden unit k, with decreasing mass over the inputs; its inhibitory factor on the weights
    into unit (k + 1) % 3, with ten times the mass."""
    weights, biases, X = _network(seed=1, sizes=(6, 4, 4, 2), n=40)
    W_root = np.array([[1.0, -0.5, 0.7, 0.2], [-0.3, 0.8, 0.4, 0.6]])
    weights[2] = W_root
    rng = np.random.default_rng(11)
    pis = list(rng.dirichlet([0.3] * 3, size=40).T)
    routed = [common.dominant_mask(pis, k) for k in range(3)]
    mass = [4.0, 3.0, 2.0, 1.0]
    children = [
        _node(
            1,
            (k,),
            weights[1],
            np.ones((40, 1)),
            _row_importance(weights[1], k, mass),
            neg=(np.ones((40, 1)), _row_importance(weights[1], (k + 1) % 3, 10 * np.array(mass))),
        )
        for k in range(3)
    ]
    root = _node(2, (), W_root, np.ones((40, 4)), _column_factors(W_root), children=children)
    layer_links = [(root, k, children[k]) for k in range(3)]
    drops = link_mlp.ParentDrops(1, layer_links, X, weights, biases, pis, routed)
    # control refits: the permuted refits of child k prune the weights into unit 3 (which no
    # link reads) and into unit k; the uniform fit prunes the weights into unit 3
    unit3 = _row_importance(weights[1], 3, mass)
    fits = {
        f"c{k}": {
            "ho_perm0": _fit(children[k].connection_factors)[:3],
            "perm0": _fit(unit3),
            "perm1": _fit(children[k].connection_factors, neg_con=unit3 * 100),
        }
        for k in range(3)
    }
    unif = {"uniform": _fit(unit3)}
    args = (layer_links, fits, unif, drops, weights[1], n_random)
    return args, (weights, biases, X), pis, routed


def _unit_drop(net, pis, routed, unit, n_pruned, factor):
    """Closed form of the planted M4: the drops (hard, soft) of root factor `factor` after the
    n_pruned first weights into hidden unit `unit` are zeroed."""
    weights, biases, X = net
    W_pruned = weights[1].copy()
    W_pruned[unit, :n_pruned] = 0
    new = _sigmoid(X[1] @ W_pruned.T + biases[1])[:, factor]
    old = X[2][:, factor]
    hard = 1 - new[routed[factor]].sum() / old[routed[factor]].sum()
    soft = 1 - (pis[factor] * new).sum() / (pis[factor] * old).sum()
    return hard, soft


def test_causal_link_layout_and_counts():
    """M4 layout as stored: the parent factors, the pruned counts (1/16, 1/8 and 1/4 of a small
    layer's weights, as 2, 4, 8 of 32 in link_mlp1.json), the number of weights, the size of
    every dominant set, and per count the four kinds, also under 'pi_weighted'."""
    args, _, _, routed = _causal_setup()
    M4 = link_mlp.causal_link(*args, use_neg=False)
    assert M4["parent_factors"] == ["c:f0", "c:f1", "c:f2"]
    assert M4["counts"] == [1, 2, 4]
    assert M4["n_weights"] == 16
    assert M4["n_routed"] == [int(r.sum()) for r in routed]
    stored = _stored("link_mlp1")["L3->L2"]["M4"]["pos"]
    assert set(M4) == set(stored)
    assert (
        set(M4["pi_weighted"])
        == set(stored["pi_weighted"])
        == {
            "actual",
            "perm",
            "uniform",
            "random",
        }
    )
    for D in (M4, M4["pi_weighted"]):
        for kind in ("actual", "perm", "uniform", "random"):
            assert list(D[kind]) == [1, 2, 4]
        assert np.shape(D["actual"][2]) == (3, 3)  # pruned child x parent factor
        assert np.shape(D["perm"][2]) == (3, 2, 3)  # child x refit x parent factor
        assert np.shape(D["uniform"][2]) == (3,)
        assert set(D["random"][2]) == {"mean", "sd"}
        assert np.shape(D["random"][2]["mean"]) == (3,)


def test_causal_link_actual_rows_are_the_pruned_child_and_only_its_parent_drops():
    """Key metric of the link test: pruning the child's top weights drops its own parent factor
    and not the others (rows: whose importance pruned, columns: parent factor). Closed form of
    the own drop from the forward pass with the child's n top weights zeroed."""
    args, net, pis, routed = _causal_setup()
    M4 = link_mlp.causal_link(*args, use_neg=False)
    for n in (1, 2, 4):
        hard = np.array(M4["actual"][n])
        soft = np.array(M4["pi_weighted"]["actual"][n])
        for k in range(3):
            expected_hard, expected_soft = _unit_drop(net, pis, routed, k, n, k)
            assert hard[k, k] == pytest.approx(expected_hard, abs=1e-7)
            assert soft[k, k] == pytest.approx(expected_soft, abs=1e-7)
            assert abs(hard[k, k]) > 1e-4
            others = [j for j in range(3) if j != k]
            np.testing.assert_allclose(hard[k, others], 0.0, atol=1e-7)
            np.testing.assert_allclose(soft[k, others], 0.0, atol=1e-7)


@pytest.mark.slow
def test_causal_link_inhibitory_factors_enter_only_with_use_neg():
    """M4 'pos+neg': with use_neg the inhibitory factors add to the importance. Here they carry
    ten times the mass on the weights into the next unit, so the pruning moves there."""
    args, net, pis, routed = _causal_setup()
    M4 = link_mlp.causal_link(*args, use_neg=True)
    for n in (1, 2, 4):
        hard = np.array(M4["actual"][n])
        for k in range(3):
            hit = (k + 1) % 3
            assert hard[k, hit] == pytest.approx(
                _unit_drop(net, pis, routed, hit, n, hit)[0], abs=1e-7
            )
            assert hard[k, k] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.slow
def test_causal_link_controls():
    """M4 controls: the permuted-pi refits ('perm<r>' only) and the uniform fit are pruned by
    their own importance. Here the uniform fit and refit 0 prune the weights into a unit no
    parent factor reads (drop 0); refit 1 prunes like the child without use_neg and, through its
    inhibitory factor, like the uniform fit with it."""
    args, net, pis, routed = _causal_setup()
    for use_neg in (False, True):
        M4 = link_mlp.causal_link(*args, use_neg=use_neg)
        for n in (1, 2, 4):
            np.testing.assert_allclose(M4["uniform"][n], 0.0, atol=1e-7)
            perm = np.array(M4["perm"][n])  # child x refit x parent factor
            np.testing.assert_allclose(perm[:, 0], 0.0, atol=1e-7)
            for k in range(3):
                own = 0.0 if use_neg else _unit_drop(net, pis, routed, k, n, k)[0]
                assert perm[k, 1, k] == pytest.approx(own, abs=1e-7)


@pytest.mark.slow
def test_causal_link_random_prunings_share_one_stream():
    """Docstring (the randomness of the stored runs is kept): the random prunings restart from
    default_rng(0) on every call, so the pos and the pos+neg run see the same draws."""
    args, _, _, _ = _causal_setup(n_random=6)
    first = link_mlp.causal_link(*args, use_neg=False)
    again = link_mlp.causal_link(*args, use_neg=False)
    with_neg = link_mlp.causal_link(*args, use_neg=True)
    for n in (1, 2, 4):
        assert first["random"][n] == again["random"][n] == with_neg["random"][n]
        assert first["pi_weighted"]["random"][n] == with_neg["pi_weighted"]["random"][n]
        assert min(first["random"][n]["sd"]) >= 0
    # pruning 4 of 16 weights at random changes some parent factor in some draw
    assert max(first["random"][4]["sd"]) > 0


# ── fit_jobs, run_fits, load_fits (stage 1) ───────────────────────────────────


class _FitRecorder:
    """Stands in for common.fit_node_pos / fit_node: records the call, returns a tiny fit."""

    def __init__(self, n_out):
        self.calls = []
        self.n_out = n_out

    def __call__(self, W, layer_input, sw, k_max, tau, **nmf_args):
        self.calls.append(
            {
                "W": W,
                "input": layer_input,
                "sw": np.array(sw),
                "k_max": k_max,
                "tau": tau,
                **nmf_args,
            }
        )
        return tuple(np.full(1, float(len(self.calls))) for _ in range(self.n_out))


@pytest.fixture
def fitters(monkeypatch):
    """Replace the two fit functions of link_mlp by recorders: (pos-only, pos + neg)."""
    pos, full = _FitRecorder(3), _FitRecorder(6)
    monkeypatch.setattr(link_mlp, "fit_node_pos", pos)
    monkeypatch.setattr(link_mlp, "fit_node", full)
    return pos, full


def _fit_setup(n=40, seed=0):
    tree, nodes = _even_odd_shaped_tree(n=n, seed=seed)
    rng = np.random.default_rng(seed + 1)
    X = [rng.random((n, 6)), rng.random((n, 4)), rng.random((n, 3))]
    weights = [nodes["c00"].weight, nodes["c0"].weight, nodes["c"].weight]
    digits = np.tile([0, 1, 3, 4], n // 4)
    return tree, nodes, _activations(X, weights, digits)


def _expected_fit_names(name, tree):
    """The fit names of the module docstring, with the counts of BUDGET."""
    names = set()
    for layer, layer_links in link_mlp.links_by_child_layer(tree).items():
        n_perm, n_heldout, seeds = link_mlp.BUDGET[name][layer]
        for _, _, child in layer_links:
            c = common.tag(child)
            names |= {f"{c}_seed{s}" for s in seeds} | {f"{c}_ho_actual"}
            names |= {f"{c}_ho_perm{r}" for r in range(n_heldout)}
            names |= {f"{c}_perm{r}" for r in range(n_perm)}
        names |= {f"L{layer}_uniform", f"L{layer}_ho_uniform"}
    return names


@pytest.mark.parametrize("name", ["mlp_even_odd", "mlp_digit"])
def test_fit_jobs_names_follow_the_stage_1_list(name, fitters):
    """Stage 1 of the module docstring: per link the seed refits, the permuted-pi refits and the
    held-out fits, per child layer the two unconditioned fits; counts as in BUDGET."""
    tree, _, acts = _fit_setup()
    jobs = link_mlp.fit_jobs(name, acts, tree, [0, 1])
    names = [fit_name for fit_name, _ in jobs]
    assert len(names) == len(set(names))
    assert set(names) == _expected_fit_names(name, tree)
    only_1 = [fit_name for fit_name, _ in link_mlp.fit_jobs(name, acts, tree, [1])]
    assert set(only_1) == {n for n in names if n.split("_")[0] in ("c0", "c1", "L1")}
    assert fitters[0].calls == [] and fitters[1].calls == []  # building the jobs fits nothing


def test_stored_link_results_have_the_refit_counts_of_the_budget():
    """Must hold: each script's JSON has the keys of the stored one; the stored results were
    computed with the numbers of permuted refits, held-out refits and seeds BUDGET names."""
    for name, stem in link_mlp.RESULT_STEM.items():
        for layer, (n_perm, n_heldout, seeds) in link_mlp.BUDGET[name].items():
            (R,) = _stored(f"{stem}{layer}").values()
            assert {s["n"] for s in R["M1"]["perm_null"]} == {n_perm}
            assert {c["auc_perm"]["n"] for c in R["M2"]["per_child"]} == {n_heldout}
            assert {len(c["seed_refit"]) for c in R["M3"]} == {len(seeds)}
            assert list(R["M4"]) == (["pos"] if link_mlp.POS_ONLY[name] else ["pos", "pos+neg"])
            n_random_sd = R["M4"]["pos"]["random"][str(R["M4"]["pos"]["counts"][0])]
            assert set(n_random_sd) == {"mean", "sd"}


def _pi(parent, k):
    """The paper's pi of factor k for the default weighting, written out: the share of the
    stimulus's lambda-weighted loading that factor k carries."""
    weighted = parent.img_factors * parent.lambdas
    return weighted[:, k] / weighted.sum(1)


def test_fit_jobs_weights_of_every_control(fitters):
    """What each control refit is fit on (module docstring, stage 1): seeds on pi with a random
    init, perm<r> on a permutation of pi, the held-out fits on the 70% split of the gated
    stimuli with the trace's gate off, the unconditioned fits on uniform weights of 0.5."""
    pos, full = fitters
    tree, nodes, acts = _fit_setup()
    k_max, tau = common.trace_settings("mlp_even_odd")
    jobs = dict(link_mlp.fit_jobs("mlp_even_odd", acts, tree, [0, 1]))
    train = common.heldout_split(acts.labels_raw)
    assert 0 < train.sum() < len(train)

    def run(fit_name):
        """Run one job and return (the recorded call, was it the pos + neg fit)."""
        before = len(pos.calls), len(full.calls)
        result = jobs[fit_name]()
        is_full = len(full.calls) > before[1]
        assert len(pos.calls) + len(full.calls) == sum(before) + 1
        assert len(result) == (6 if is_full else 3)
        return (full if is_full else pos).calls[-1], is_full

    for parent_tag, k, child_tag in [("c", 1, "c1"), ("c1", 0, "c10"), ("c1", 1, "c11")]:
        child = nodes[child_tag]
        pi = _pi(nodes[parent_tag], k)
        layer = child.layer_idx
        n_perm, n_heldout, seeds = link_mlp.BUDGET["mlp_even_odd"][layer]
        for seed in seeds:
            call, is_full = run(f"{child_tag}_seed{seed}")
            assert not is_full and call["seed"] == seed and call["init"] == "random"
            np.testing.assert_allclose(call["sw"], pi, atol=1e-9)
            assert call["tau"] == tau and call["k_max"] == k_max[layer]
            assert call["W"] is child.weight and call["input"] is acts.layers[layer].input
        perms = []
        for r in range(n_perm):
            call, is_full = run(f"{child_tag}_perm{r}")
            assert is_full and call["tau"] == tau
            np.testing.assert_allclose(np.sort(call["sw"]), np.sort(pi), atol=1e-9)
            assert not np.allclose(call["sw"], pi)
            perms.append(call["sw"])
        assert len({p.tobytes() for p in perms}) == n_perm  # the permutations differ
        # held out: gated by hand (the stimuli the tau gate keeps, on the 70% split), tau off
        call, is_full = run(f"{child_tag}_ho_actual")
        assert not is_full and call["tau"] == 0.0
        keep = common.gate_mask(pi, tau) & train
        np.testing.assert_allclose(call["sw"], np.where(keep, pi, 0.0), atol=1e-9)
        assert (call["sw"][~train] == 0).all()
        for r in range(n_heldout):
            call, is_full = run(f"{child_tag}_ho_perm{r}")
            keep = common.gate_mask(perms[r], tau) & train
            assert not is_full and call["tau"] == 0.0
            np.testing.assert_allclose(call["sw"], np.where(keep, perms[r], 0.0), atol=1e-9)

    for layer in (0, 1):
        call, is_full = run(f"L{layer}_uniform")
        assert is_full and (call["sw"] == 0.5).all() and call["k_max"] == k_max[layer]
        call, is_full = run(f"L{layer}_ho_uniform")
        assert not is_full and call["tau"] == 0.0
        np.testing.assert_array_equal(call["sw"], np.where(train, 0.5, 0.0))


def test_fit_jobs_permutations_do_not_depend_on_the_other_fits(fitters):
    """fit_jobs, Notes: a child's permutations are all drawn before its first fit, so a fit is
    the same whichever child layers are requested and in whatever order the jobs run."""
    _, full = fitters
    tree, _, acts = _fit_setup()

    def perm_weights(layers, order):
        jobs = dict(link_mlp.fit_jobs("mlp_even_odd", acts, tree, layers))
        out = {}
        for fit_name in order:
            jobs[fit_name]()
            out[fit_name] = full.calls[-1]["sw"]
        return out

    a = perm_weights([0, 1], ["c1_perm3", "c0_perm0", "c1_perm0"])
    b = perm_weights([1], ["c1_perm0", "c1_perm3", "c0_perm0"])
    for fit_name in a:
        np.testing.assert_array_equal(a[fit_name], b[fit_name])


def test_fit_jobs_digit_model_pads_pos_only_fits(fitters):
    """Module docstring: 'For mlp_digit every fit is pos only; such a fit is padded to the
    layout (img, con, lams, neg_img, neg_con, neg_lams)'."""
    pos, full = fitters
    tree, _, acts = _fit_setup()
    jobs = dict(link_mlp.fit_jobs("mlp_digit", acts, tree, [1]))
    for fit_name in ("c0_perm0", "L1_uniform"):
        result = jobs[fit_name]()
        assert len(result) == 6 and result[3:] == (None, None, None)
        assert all(part is not None for part in result[:3])
    assert full.calls == [] and len(pos.calls) == 2


def test_run_fits_caches_and_resumes_and_load_fits_reads_one_childs_fits(
    fitters, tmp_path, monkeypatch
):
    """Stage 1: every fit is cached as <model>_fits/<fit>.pkl under the output folder and a fit
    that exists is skipped; load_fits returns one prefix's fits in sorted file order."""
    pos, full = fitters
    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))
    tree, _, acts = _fit_setup()
    link_mlp.run_fits("mlp_even_odd", acts, tree, [0, 1])
    folder = tmp_path / "data" / "cache" / "appendix" / "mlp_even_odd_fits"
    expected = _expected_fit_names("mlp_even_odd", tree)
    assert {p.stem for p in folder.glob("*.pkl")} == expected
    n_calls = len(pos.calls) + len(full.calls)
    assert n_calls == len(expected)

    (folder / "c1_perm3.pkl").unlink()
    link_mlp.run_fits("mlp_even_odd", acts, tree, [0, 1])
    assert len(pos.calls) + len(full.calls) == n_calls + 1  # only the missing fit is rerun

    # 'c1' must not pick up the fits of 'c10' and 'c11'
    fits = link_mlp.load_fits("mlp_even_odd", "c1")
    n_perm, n_heldout, seeds = link_mlp.BUDGET["mlp_even_odd"][1]
    names = [f"seed{s}" for s in seeds] + ["ho_actual"]
    names += [f"ho_perm{r}" for r in range(n_heldout)] + [f"perm{r}" for r in range(n_perm)]
    assert list(fits) == sorted(names)
    assert len(link_mlp.perm_fits(fits)) == n_perm
    assert all(len(fit) == 6 for fit in link_mlp.perm_fits(fits))
    assert list(link_mlp.load_fits("mlp_even_odd", "L1")) == ["ho_uniform", "uniform"]
    assert set(link_mlp.load_fits("mlp_even_odd", "c10")) == {
        n for n in (f.split("_", 1)[1] for f in expected if f.startswith("c10_"))
    }


def test_to_json_makes_numpy_values_serializable():
    """_to_json: the json.dump fallback turns numpy arrays and scalars into lists and numbers."""
    value = {"a": np.arange(3), "b": np.float32(0.5), "c": np.int64(7), "d": np.bool_(True)}
    assert json.loads(json.dumps(value, default=link_mlp._to_json)) == {
        "a": [0, 1, 2],
        "b": 0.5,
        "c": 7,
        "d": True,
    }
    assert link_mlp._to_json(np.array([[1.5, 2.0]])) == [[1.5, 2.0]]
    assert link_mlp._to_json(Path("x/y")) == "x/y"


# ══ subcircuit_prune_mlp.py ═══════════════════════════════════════════════════

# ── network_arrays, forward, digit_acc ────────────────────────────────────────


def test_network_arrays_and_forward_agree_with_the_torch_model():
    """network_arrays + forward: the predicted class of the SimpleMLP (sigmoid hidden units),
    the same as the argmax of the torch model's own forward pass."""
    import torch

    from src.io.models import SimpleMLP

    torch.manual_seed(0)
    model = SimpleMLP(input_dim=6, hidden_dims=(5, 4), output_dim=3)
    with torch.no_grad():  # parameters large enough that every class is predicted somewhere
        for p in model.parameters():
            p.normal_(0.0, 3.0)
    weights, biases = sub.network_arrays(model)
    assert [W.shape for W in weights] == [(5, 6), (4, 5), (3, 4)]
    assert all(W.dtype == np.float64 for W in weights + biases)
    x = np.random.default_rng(0).normal(size=(200, 6))
    with torch.no_grad():
        expected = model(torch.tensor(x, dtype=torch.float32))[0].argmax(1).numpy()
    predicted = sub.forward(weights, biases, x)
    assert len(np.unique(expected)) >= 2  # several classes occur: the comparison is not trivial
    np.testing.assert_array_equal(predicted, expected)


def test_digit_acc_is_the_parity_accuracy_per_digit():
    """digit_acc: '{digit: accuracy of the even/odd task}', class = parity of the digit. Identity
    layers make the prediction argmax(x), so the correct rows are planted by hand."""
    eye = [np.eye(2), np.eye(2)]
    zero = [np.zeros(2), np.zeros(2)]
    # (x, digit): class 0 when x[0] > x[1]
    rows = [
        ([2, 1], 0),
        ([2, 1], 0),
        ([1, 2], 0),  # digit 0 (even): 2 of 3
        ([1, 2], 1),
        ([0, 3], 1),
        ([1, 2], 1),
        ([1, 2], 1),  # digit 1 (odd): 4 of 4
        ([2, 1], 3),
        ([3, 0], 3),  # digit 3 (odd): 0 of 2
        ([2, 1], 4),
        ([1, 2], 4),
        ([1, 2], 4),
        ([1, 2], 4),
        ([1, 2], 4),  # digit 4: 1 of 5
    ]
    x = np.array([r[0] for r in rows], float)
    y = np.array([r[1] for r in rows])
    acc = sub.digit_acc(eye, zero, (x, y))
    assert acc == pytest.approx({0: 2 / 3, 1: 1.0, 3: 0.0, 4: 0.2})
    assert all(type(d) is int and type(v) is float for d, v in acc.items())


# ── purity, factor_terms, subtree, factor_importance, branch_importance ──────


def test_purity_is_the_share_of_loading_mass_per_digit_of_the_pair():
    """purity: share of the factor's loading mass on each digit of the pair, in pair order;
    stimuli of other digits do not enter."""
    img = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    digits = np.array([0, 4, 4, 1, 0])
    np.testing.assert_allclose(sub.purity(img, (0, 4), digits), [6 / 11, 5 / 11])
    np.testing.assert_allclose(sub.purity(img, (4, 0), digits), [5 / 11, 6 / 11])
    np.testing.assert_allclose(sub.purity(3 * img, (0, 4), digits), [6 / 11, 5 / 11])
    np.testing.assert_allclose(sub.purity(img, (1, 3), digits), [1.0, 0.0])
    # a factor without mass on the pair is pure for neither digit
    np.testing.assert_allclose(sub.purity(img, (3, 7), digits), [0.0, 0.0])


def _sub_tree():
    """A class branch c1 (layer 1, 3x4 weights, two pos factors, one neg) with one child c10
    (layer 0, 4x5 weights, one pos factor, no neg), on six stimuli of digits 0, 0, 0, 4, 4, 1.
      c1 pos 0 : masses (3, 0) on (0, 4) -> labeled 0, stimulus mass 8 (the digit-1 stimulus too)
      c1 pos 1 : masses (1, 2)            -> labeled 4 (2/3 >= 0.6), mass 3
      c1 neg 0 : masses (1, 1)            -> unlabeled
      c10 pos 0: masses (0, 3)            -> labeled 4, mass 3
    """
    rng = np.random.default_rng(12)
    digits = np.array([0, 0, 0, 4, 4, 1])
    c10 = _node(
        0, (1, 0), rng.normal(size=(4, 5)), [[0], [0], [0], [2], [1], [0]], rng.random((20, 1))
    )
    c1 = _node(
        1,
        (1,),
        rng.normal(size=(3, 4)),
        np.array([[1, 0.5], [1, 0.5], [1, 0], [0, 1], [0, 1], [5, 0]]),
        rng.random((12, 2)),
        neg=(np.array([[1.0], [0], [0], [1], [0], [0]]), rng.random((12, 1))),
        children=[c10],
    )
    return c1, c10, digits


def test_factor_terms_and_subtree():
    """factor_terms: (loadings, connection factor) of the pos and/or neg factors, pos first;
    subtree: the node and every node below it, parents first."""
    c1, c10, _ = _sub_tree()
    terms = sub.factor_terms(c1)
    assert len(terms) == 3
    np.testing.assert_array_equal(terms[1][0], c1.img_factors[:, 1])
    np.testing.assert_array_equal(terms[1][1], c1.connection_factors[:, 1])
    np.testing.assert_array_equal(terms[2][0], c1.neg_img_factors[:, 0])
    np.testing.assert_array_equal(terms[2][1], c1.neg_connection_factors[:, 0])
    assert len(sub.factor_terms(c1, ("pos",))) == 2
    (only_neg,) = sub.factor_terms(c1, ("neg",))
    np.testing.assert_array_equal(only_neg[1], c1.neg_connection_factors[:, 0])
    assert sub.factor_terms(c10, ("neg",)) == []  # no inhibitory factors
    leaf = _node(0, (1, 1), np.ones((4, 5)), np.ones((6, 1)), np.ones((20, 1)))
    root = _node(2, (), np.ones((2, 3)), np.ones((6, 2)), np.ones((6, 2)), children=[c1, leaf])
    assert [common.tag(n) for n in sub.subtree(root)] == ["c", "c1", "c10", "c11"]


def test_factor_importance_labels_and_sums_the_arbor_mass_of_the_pure_factors():
    """Module docstring: a factor is labeled with the digit carrying at least PURITY of its
    loading mass within the pair, unassigned otherwise; the importance of a digit at a layer is
    sum over its factors of (sum_n img[n, k]) * conn[:, k], pos and neg factors."""
    c1, c10, digits = _sub_tree()
    sizes = [20, 12, 6]
    imp, labels = sub.factor_importance(c1, (0, 4), digits, sizes)
    assert sorted(imp) == [0, 1] and all(sorted(v) == [0, 4] for v in imp.values())
    np.testing.assert_allclose(imp[1][0], 8.0 * c1.connection_factors[:, 0])
    np.testing.assert_allclose(imp[1][4], 3.0 * c1.connection_factors[:, 1])
    np.testing.assert_allclose(imp[0][4], 3.0 * c10.connection_factors[:, 0])
    np.testing.assert_array_equal(imp[0][0], np.zeros(20))
    assert [(r["node"], r["term"], r["label"]) for r in labels] == [
        ("c1", 0, 0),
        ("c1", 1, 4),
        ("c1", 2, None),
        ("c10", 0, 4),
    ]
    np.testing.assert_allclose(
        [r["purity"] for r in labels], [[1, 0], [0.333, 0.667], [0.5, 0.5], [0, 1]]
    )
    # the pair order only decides the order of the purities, not the labels
    imp_rev, labels_rev = sub.factor_importance(c1, (4, 0), digits, sizes)
    assert [r["label"] for r in labels_rev] == [0, 4, None, 4]
    np.testing.assert_allclose(imp_rev[1][0], imp[1][0])


def test_factor_importance_by_sign():
    """signs=('pos',) / ('neg',): only the excitatory / inhibitory factors enter (rankings
    own_pos / own_neg). A pure neg factor adds its mass to its digit."""
    c1, c10, digits = _sub_tree()
    c1.neg_img_factors = np.array([[0.0], [0], [0], [1], [3], [9]])  # masses (0, 4): digit 4
    sizes = [20, 12, 6]
    pos, _ = sub.factor_importance(c1, (0, 4), digits, sizes, ("pos",))
    neg, labels = sub.factor_importance(c1, (0, 4), digits, sizes, ("neg",))
    both, _ = sub.factor_importance(c1, (0, 4), digits, sizes)
    np.testing.assert_allclose(pos[1][4], 3.0 * c1.connection_factors[:, 1])
    np.testing.assert_allclose(neg[1][4], 13.0 * c1.neg_connection_factors[:, 0])
    np.testing.assert_array_equal(neg[1][0], np.zeros(12))
    np.testing.assert_array_equal(neg[0][4], np.zeros(20))  # c10 has no neg factor
    assert [(r["node"], r["term"], r["label"]) for r in labels] == [("c1", 0, 4)]
    for layer in (0, 1):
        for d in (0, 4):
            np.testing.assert_allclose(both[layer][d], pos[layer][d] + neg[layer][d])


@pytest.mark.parametrize(
    "loadings, label",
    [
        ([1.0, 1.0, 1.01, 1.0, 0.99], 0),  # masses (3.01, 1.99): 0.602 on digit 0
        ([1.0, 1.0, 0.99, 1.0, 1.01], None),  # masses (2.99, 2.01): 0.598 / 0.402, neither
        ([0.66, 0.67, 0.66, 1.505, 1.505], 4),  # masses (1.99, 3.01): 0.602 on digit 4
        ([0.67, 0.67, 0.67, 1.495, 1.495], None),  # masses (2.01, 2.99): 0.598 on digit 4
    ],
)
def test_factor_importance_labels_just_above_but_not_just_below_the_purity_threshold(
    loadings, label
):
    """Module docstring 'carries at least PURITY of its stimulus-loading mass' (PURITY = 0.6):
    a share of 0.602 on a digit of the pair labels the factor with that digit, a share of 0.598
    leaves it unlabeled. Exactly PURITY is not pinned: the purity docstring states that its
    1e-12 guard puts that share marginally below the threshold."""
    assert sub.PURITY == 0.6
    digits = np.array([0, 0, 0, 4, 4])
    W = np.ones((2, 2))
    node = _node(0, (0,), W, np.array(loadings)[:, None], np.ones((4, 1)))
    imp, labels = sub.factor_importance(node, (0, 4), digits, [4, 4])
    assert labels[0]["label"] == label
    mass = float(np.sum(loadings))
    for d in (0, 4):
        expected = mass * np.ones(4) if d == label else np.zeros(4)
        np.testing.assert_allclose(imp[0][d], expected)


def test_branch_importance_assigns_whole_branches_by_their_l1_factor():
    """branch_importance: each L1 factor of the class node (pos and its neg) and every factor of
    the branch traced from it go to the digit of the pair with most of the L1 factor's loading
    mass, also when that share is below PURITY."""
    rng = np.random.default_rng(13)
    digits = np.array([0, 0, 4, 4, 4, 1])
    W0, W1 = rng.normal(size=(4, 5)), rng.normal(size=(3, 4))
    # branch 0 traced from factor 0 (mass (1.1, 0.9): digit 0, share 0.55), branch 1 from factor
    # 1 (mass (0, 3): digit 4)
    img = np.array([[0.6, 0], [0.5, 0], [0.3, 1], [0.3, 1], [0.3, 1], [4, 4]])
    neg_img = rng.random((6, 2))
    b0 = _random_node(rng, 0, (1, 0), (4, 5), 6, 2, k_neg=1)
    b1 = _random_node(rng, 0, (1, 1), (4, 5), 6, 1)
    b0.weight = b1.weight = W0
    cls = _node(
        1, (1,), W1, img, rng.random((12, 2)), neg=(neg_img, rng.random((12, 2))), children=[b1, b0]
    )
    imp = sub.branch_importance(cls, (0, 4), digits, [20, 12, 6])

    def mass(img_f, con_f):
        return img_f.sum(0) * con_f

    expected_1 = {
        0: mass(img[:, 0], cls.connection_factors[:, 0])
        + mass(neg_img[:, 0], cls.neg_connection_factors[:, 0]),
        4: mass(img[:, 1], cls.connection_factors[:, 1])
        + mass(neg_img[:, 1], cls.neg_connection_factors[:, 1]),
    }
    expected_0 = {
        0: (b0.img_factors.sum(0) * b0.connection_factors).sum(1)
        + (b0.neg_img_factors.sum(0) * b0.neg_connection_factors).sum(1),
        4: (b1.img_factors.sum(0) * b1.connection_factors).sum(1),
    }
    for d in (0, 4):
        np.testing.assert_allclose(imp[1][d], expected_1[d])
        np.testing.assert_allclose(imp[0][d], expected_0[d])


# ── attribution_importance, class_importance ──────────────────────────────────


def test_attribution_importance_is_mean_abs_weight_times_input_per_digit():
    """attribution_importance: 'mean |w_ij a_j| on each digit' (|W| times the digit's mean
    |input|) in the arbor layout, and own of the digit minus own of the other; brute force."""
    rng = np.random.default_rng(14)
    digits = np.array([0, 4, 0, 4, 4, 1, 3])
    weights = [rng.normal(size=(4, 5)), rng.normal(size=(3, 4)), rng.normal(size=(2, 3))]
    X = [rng.normal(size=(7, 5)), rng.normal(size=(7, 4)), rng.normal(size=(7, 3))]
    acts = _activations(X, weights, digits)
    own, contrast = sub.attribution_importance((4, 0), acts, weights)
    for layer in (0, 1):
        assert sorted(own[layer]) == sorted(contrast[layer]) == [0, 4]
        W = weights[layer]
        for d in (0, 4):
            rows = np.flatnonzero(digits == d)
            expected = np.zeros(W.size)
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    expected[_flat(W, i, j)] = np.mean(
                        [abs(W[i, j] * X[layer][n, j]) for n in rows]
                    )
            np.testing.assert_allclose(own[layer][d], expected)
        np.testing.assert_allclose(contrast[layer][4], own[layer][4] - own[layer][0])
        np.testing.assert_allclose(contrast[layer][0], -contrast[layer][4])
    assert 2 not in own  # only the two hidden layers


def test_class_importance_places_the_class_circuit_scores_in_the_arbor_layout(monkeypatch):
    """class_importance: the scores of the class circuit, {(layer, i, j): v}, as one flat vector
    per hidden layer (weight (i, j) at i * n_in + j); scores of the output layer are dropped."""
    weights = [np.zeros((4, 5)), np.zeros((3, 4)), np.zeros((2, 3))]
    calls = []

    def fake(tree, targets, cls):
        calls.append((tree, targets, cls))
        return {(0, 3, 4): 0.5, (0, 0, 1): 2.0, (1, 2, 0): 7.0, (2, 1, 1): 9.0}, {}

    monkeypatch.setattr(sub, "select_class_circuit", fake)
    targets = np.array([0, 1, 1])
    out = sub.class_importance("tree", targets, 1, weights)
    assert calls == [("tree", targets, 1)]
    assert sorted(out) == [0, 1]
    expected0, expected1 = np.zeros(20), np.zeros(12)
    expected0[_flat(weights[0], 3, 4)] = 0.5
    expected0[_flat(weights[0], 0, 1)] = 2.0
    expected1[_flat(weights[1], 2, 0)] = 7.0
    np.testing.assert_array_equal(out[0], expected0)
    np.testing.assert_array_equal(out[1], expected1)


# ── prune, class_branch, usable_rankings ──────────────────────────────────────


def test_prune_zeroes_the_top_fraction_of_each_chosen_layer():
    """prune: the top-frac weights (largest score) of every layer in `layers` are 0, at least
    one per layer; the other layers and the input weights stay as they were."""
    rng = np.random.default_rng(15)
    weights = [rng.normal(size=(4, 5)) + 5, rng.normal(size=(3, 4)) + 5, rng.normal(size=(2, 3))]
    before = [W.copy() for W in weights]
    scores = {0: rng.random(20), 1: rng.random(12)}
    pruned = sub.prune(weights, scores, (0, 1), 0.1)  # 2 of 20, round(1.2) = 1 of 12
    for layer, n in ((0, 2), (1, 1)):
        top = set(np.flatnonzero(scores[layer] >= np.sort(scores[layer])[-n]))
        assert set(np.flatnonzero(pruned[layer].ravel() == 0)) == top
        keep = np.ones(weights[layer].size, bool)
        keep[list(top)] = False
        np.testing.assert_array_equal(pruned[layer].ravel()[keep], weights[layer].ravel()[keep])
    np.testing.assert_array_equal(pruned[2], weights[2])
    for W, W0 in zip(weights, before):
        np.testing.assert_array_equal(W, W0)
    # only the chosen layers; a tiny fraction still prunes one weight
    only_1 = sub.prune(weights, scores, (1,), 0.01)
    np.testing.assert_array_equal(only_1[0], weights[0])
    assert (only_1[1] == 0).sum() == 1 and only_1[1].ravel()[scores[1].argmax()] == 0


def test_prune_random_draws_distinct_weights():
    """prune with an rng: n weights per layer drawn uniformly without replacement, ignoring the
    scores; the same seed gives the same draw."""
    rng = np.random.default_rng(16)
    weights = [rng.normal(size=(10, 10)) + 5, rng.normal(size=(5, 4)) + 5]
    drawn = sub.prune(weights, None, (0, 1), 0.3, np.random.default_rng(3))
    assert (drawn[0] == 0).sum() == 30 and (drawn[1] == 0).sum() == 6
    again = sub.prune(weights, None, (0, 1), 0.3, np.random.default_rng(3))
    np.testing.assert_array_equal(drawn[0], again[0])
    # over many draws every weight of a layer is hit, at a rate near the fraction
    gen = np.random.default_rng(4)
    hits = sum((sub.prune(weights, None, (1,), 0.3, gen)[1] == 0) for _ in range(400))
    assert hits.min() > 0.3 * 400 * 0.6 and hits.max() < 0.3 * 400 * 1.4


def test_class_branch_is_the_root_child_with_its_mass_on_the_pair():
    """class_branch: the root's child whose factor has more than 90% of its loading mass on the
    pair (the child is found by the factor it was traced from, not by its position)."""
    digits = np.array([0, 4, 1, 3, 0, 4, 1, 3])
    root_img = np.array([[0.3, 5], [0, 5], [5, 0], [5, 0], [0, 5], [0, 5], [5, 0], [5, 0]])
    odd = _node(1, (0,), np.ones((2, 2)), np.ones((8, 1)), np.ones((4, 1)))
    even = _node(1, (1,), np.ones((2, 2)), np.ones((8, 1)), np.ones((4, 1)))
    root = _node(2, (), np.ones((2, 2)), root_img, np.ones((4, 2)), children=[even, odd])
    tree = BFTResult(root=root, images=np.zeros(8), targets=digits % 2, confidences=np.ones(8))
    assert sub.class_branch(tree, (0, 4), digits) is even
    assert sub.class_branch(tree, (3, 1), digits) is odd
    # 0.3 of 20.3 off the pair (1.5%) is fine, 3 of 23 (13%) is not
    root.img_factors[0, 0] = 3.0
    with pytest.raises(StopIteration):
        sub.class_branch(tree, (1, 3), digits)


def test_usable_rankings_need_a_target_sub_circuit_in_every_pruned_layer():
    """usable_rankings: factor rankings are judged by the target's pos + neg factor importance,
    branch rankings by their own scores, class and attribution rankings are always usable."""
    z, one = np.zeros(3), np.array([0.0, 1.0, 0.0])
    rank = {
        "factor_own": {0: z, 1: z},  # its own scores are zero, the target's fimp is not
        "factor_contrast": {0: -one, 1: -one},
        "branch_own": {0: one, 1: z},
        "class": {0: z, 1: z},
        "attr_own": {0: z, 1: z},
    }
    fimp = {0: {4: z, 0: one}, 1: {4: one, 0: z}}  # target 4 has a sub-circuit at layer 1 only
    assert set(sub.usable_rankings(rank, fimp, 4, (1,))) == {
        "factor_own",
        "factor_contrast",
        "class",
        "attr_own",
    }
    assert set(sub.usable_rankings(rank, fimp, 4, (0,))) == {"branch_own", "class", "attr_own"}
    assert set(sub.usable_rankings(rank, fimp, 4, (0, 1))) == {"class", "attr_own"}
    assert set(sub.usable_rankings(rank, fimp, 0, (0,))) == set(rank)
    usable = sub.usable_rankings(rank, fimp, 4, (1,))
    assert usable["factor_contrast"] is rank["factor_contrast"]


# ── sweep_pair, rankings ──────────────────────────────────────────────────────


def _sweep_setup():
    """A random 6-5-4-2 sigmoid net (every hidden weight non-zero) and 300 stimuli of the digits
    0, 1, 3, 4, evaluated on two identical splits."""
    rng = np.random.default_rng(17)
    weights = [
        rng.normal(size=(5, 6)) * 2,
        rng.normal(size=(4, 5)) * 2,
        rng.normal(size=(2, 4)) * 2,
    ]
    biases = [rng.normal(size=5), rng.normal(size=4), rng.normal(size=2)]
    x = rng.normal(size=(300, 6))
    y = rng.choice([0, 1, 3, 4], 300)
    evals = {"test": (x, y), "train": (x.copy(), y.copy())}
    base = {split: sub.digit_acc(weights, biases, xy) for split, xy in evals.items()}
    return rng, weights, biases, evals, base


def _predict(weights, biases, x):
    """Reference forward pass: sigmoid hidden units, the class with the larger output."""
    a = x
    for m, (W, b) in enumerate(zip(weights, biases)):
        a = a @ W.T + b
        a = _sigmoid(a) if m < len(weights) - 1 else a
    return a.argmax(1)


def test_sweep_pair_accuracy_after_pruning_every_usable_ranking():
    """sweep_pair: per usable ranking, split and fraction, the per-digit accuracy after the
    top-frac weights of the ranking are zeroed in the layers of the layer set; a ranking without
    a target sub-circuit there is left out."""
    rng, weights, biases, evals, base = _sweep_setup()
    rank = {
        "class": {0: rng.random(30), 1: rng.random(20)},
        "factor_own": {0: rng.random(30), 1: rng.random(20)},
    }
    fimp = {0: {0: np.zeros(30), 4: np.ones(30)}, 1: {0: np.ones(20), 4: np.ones(20)}}
    R = sub.sweep_pair(weights, biases, evals, base, rank, fimp, (0, 4), ("L0+L1", (0, 1)))
    assert set(R) == {"class", "random"}  # target 0 has no factor sub-circuit at layer 0
    R = sub.sweep_pair(weights, biases, evals, base, rank, fimp, (0, 4), ("L1", (1,)))
    assert set(R) == {"class", "factor_own", "random"}
    x, y = evals["test"]
    for name in ("class", "factor_own"):
        assert set(R[name]) == {"test", "train"}
        assert list(R[name]["test"]) == list(sub.FRACTIONS)
        for frac in sub.FRACTIONS:
            n = max(1, round(frac * 20))
            W1 = weights[1].copy()
            W1.ravel()[rank[name][1] >= np.sort(rank[name][1])[-n]] = 0
            correct = _predict([weights[0], W1, weights[2]], biases, x) == y % 2
            expected = {d: correct[y == d].mean() for d in (0, 1, 3, 4)}
            assert R[name]["test"][frac] == pytest.approx(expected)
            assert R[name]["train"][frac] == R[name]["test"][frac]


def test_sweep_pair_random_restarts_its_stream_at_every_fraction_and_split():
    """sweep_pair: 'random' holds the mean of N_RANDOM draws and '<split>_sd' their sd; the
    draws restart from the same stream at every fraction and split, so two identical splits get
    identical numbers whatever rankings are evaluated."""
    rng, weights, biases, evals, base = _sweep_setup()
    rank = {"class": {0: rng.random(30), 1: rng.random(20)}}
    R = sub.sweep_pair(weights, biases, evals, base, rank, {}, (1, 3), ("L0", (0,)))
    again = sub.sweep_pair(weights, biases, evals, base, {}, {}, (1, 3), ("L0", (0,)))
    assert set(R["random"]) == {"test", "test_sd", "train", "train_sd"}
    assert R["random"] == again["random"]
    assert R["random"]["test"] == R["random"]["train"]
    assert R["random"]["test_sd"] == R["random"]["train_sd"]
    for frac in sub.FRACTIONS:
        assert all(0 <= v <= 1 for v in R["random"]["test"][frac].values())
        assert all(v >= 0 for v in R["random"]["test_sd"][frac].values())
    # pruning 30% of layer 0 at random changes the accuracy of some digit in some draw
    assert max(R["random"]["test_sd"][0.3].values()) > 0


def test_rankings_of_a_pair(monkeypatch):
    """rankings: own / sibling / contrast from the factor importance (contrast = own - sibling),
    own_pos / own_neg by sign, the attribution references, the class circuit of the target's
    class, and branch rankings only when the class node splits into branches."""
    c1, c10, digits = _sub_tree()
    rng = np.random.default_rng(18)
    # as in the even/odd tree, the class node has as many inhibitory factors as excitatory ones
    # (branch_importance pairs neg factor k with branch k)
    c1.neg_img_factors = np.array([[1.0, 0], [0, 0], [0, 2], [1, 0], [0, 1], [0, 0]])
    c1.neg_connection_factors = rng.random((12, 2))
    weights = [c10.weight, c1.weight, rng.normal(size=(2, 3))]
    odd = _node(1, (0,), c1.weight, np.ones((6, 1)), np.ones((12, 1)))
    root_img = np.where(np.isin(digits, (0, 4))[:, None], [0.0, 1.0], [1.0, 0.0])
    root = _node(2, (), weights[2], root_img, np.ones((6, 2)), children=[odd, c1])
    tree = BFTResult(root=root, images=np.zeros(6), targets=digits % 2, confidences=np.ones(6))
    X = [rng.random((6, 5)), rng.random((6, 4)), rng.random((6, 3))]
    acts = _activations(X, weights, digits)
    calls = []

    def fake(tree_, targets, cls):
        calls.append(cls)
        return {(1, 0, 0): 1.0}, {}

    monkeypatch.setattr(sub, "select_class_circuit", fake)
    rank, fimp, labels = sub.rankings(tree, acts, weights, (4, 0))
    assert calls == [0]  # digit 4 is even: class 0
    imp, expected_labels = sub.factor_importance(c1, (4, 0), digits, [20, 12, 6])
    assert labels == expected_labels
    for layer in (0, 1):
        np.testing.assert_allclose(rank["factor_own"][layer], imp[layer][4])
        np.testing.assert_allclose(rank["factor_sibling"][layer], imp[layer][0])
        np.testing.assert_allclose(rank["factor_contrast"][layer], imp[layer][4] - imp[layer][0])
    assert "branch_own" not in rank  # c1 has a single child
    c1.children.append(_node(0, (1, 1), c10.weight, np.ones((6, 1)), np.ones((20, 1))))
    rank, _, _ = sub.rankings(tree, acts, weights, (4, 0))
    bimp = sub.branch_importance(c1, (4, 0), digits, [20, 12, 6])
    np.testing.assert_allclose(rank["branch_contrast"][1], bimp[1][4] - bimp[1][0])
    assert set(rank) == {
        "factor_own",
        "factor_contrast",
        "factor_sibling",
        "factor_own_pos",
        "factor_own_neg",
        "class",
        "attr_own",
        "attr_contrast",
        "branch_own",
        "branch_contrast",
    }


# ══ summarize_links.py ════════════════════════════════════════════════════════


def _fmt(values):
    """Reference of the table cells: 'mean [min, max]' over the values that are not NaN."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return f"{v.mean():.2f} [{v.min():.2f}, {v.max():.2f}]"


def _need(name):
    if not (STORED / f"{name}.json").exists():
        pytest.skip(f"stored result {name}.json is missing")
    return _stored(name)


def test_summary_cell_format_and_nan_handling():
    """summarize_links.f: 'mean [min, max]' of the values that are not NaN, 'n/a' when none
    is, with their count when some are missing."""
    assert summarize_links.f([1.0, 2.0, 6.0]) == "3.00 [1.00, 6.00]"
    assert summarize_links.f([1.0, np.nan, 2.0]) == "1.50 [1.00, 2.00] (n=2)"
    assert summarize_links.f([np.nan, np.nan]) == "n/a"
    assert summarize_links.f([0.123]) == "0.12 [0.12, 0.12]"


def test_own_minus_other_and_masked():
    """own_minus_other: entry i minus the mean of the other entries, NaN ignored; masked: NaN
    where not valid."""
    assert summarize_links.own_minus_other([1.0, 0.2, 0.4], 0) == pytest.approx(0.7)
    assert summarize_links.own_minus_other([1.0, 0.2, 0.4], 2) == pytest.approx(-0.2)
    assert summarize_links.own_minus_other([1.0, np.nan, 0.4], 0) == pytest.approx(0.6)
    out = summarize_links.masked([1, 2, 3], np.array([True, False, True]))
    np.testing.assert_array_equal(out, [1.0, np.nan, 3.0])


def test_m4_block_hand_computed():
    """m4_block: per count the own-parent drop and the specificity (own minus other parents) of
    the traced children and the controls, and in how many valid rows the own parent drops most;
    links that are not valid are NaN, as rows and as the other parents of a row."""
    A = [[0.5, 0.1, 0.9], [0.2, 0.3, 0.0], [0.4, 0.3, 0.5]]
    D = {
        "actual": {"2": A},
        "perm": {"2": [[[0.2, 0.0, 5.0], [0.4, 0.2, 5.0]], [[0.1, 0.1, 0.0]], [[0.0, 0.0, 0.0]]]},
        "uniform": {"2": [0.3, 0.1, 0.8]},
        "random": {"2": {"mean": [0.01, 0.02, 0.03], "sd": [0, 0, 0]}},
    }
    valid = np.array([True, True, False])
    (block,) = summarize_links.m4_block(D, 3, valid).values()
    assert list(summarize_links.m4_block(D, 3, valid)) == [2]
    np.testing.assert_allclose(block["own"], [0.5, 0.3, np.nan])
    np.testing.assert_allclose(block["spec"], [0.4, 0.1, np.nan])  # column 2 is not valid
    np.testing.assert_allclose(block["own perm"], [0.3, 0.1, np.nan])
    np.testing.assert_allclose(block["spec perm"], [(0.2 + 0.2) / 2, 0.0, np.nan])
    np.testing.assert_allclose(block["own uniform"], [0.3, 0.1, np.nan])
    np.testing.assert_allclose(block["spec uniform"], [0.2, -0.2, np.nan])
    np.testing.assert_allclose(block["own random"], [0.01, 0.02, np.nan])
    assert block["row max"] == 2 and block["n_rows"] == 2
    # every link valid: column 2 enters, row 0's largest drop is no longer its own
    (block,) = summarize_links.m4_block(D, 3, np.ones(3, bool)).values()
    np.testing.assert_allclose(block["spec"], [0.0, 0.2, 0.15])
    assert block["row max"] == 2 and block["n_rows"] == 3  # rows 1 and 2
    # a random control stored as a plain list (link_cnn) is read as the mean
    D["random"]["2"] = [0.5, 0.6, 0.7]
    (block,) = summarize_links.m4_block(D, 3, np.ones(3, bool)).values()
    np.testing.assert_allclose(block["own random"], [0.5, 0.6, 0.7])


@pytest.mark.parametrize("name", LINK_FILES)
def test_rows_mlp_follow_from_the_stored_json(name):
    """summarize_links.rows_mlp on the stored link_mlp*.json: every table value recomputed from
    the JSON here; set-based values (M2, M4 on the dominant sets) only for links with at least
    MIN_N stimuli in their set."""
    (R,) = _need(name).values()
    o, n = summarize_links.rows_mlp(R)
    min_n = summarize_links.MIN_N
    assert n == len(R["links"])
    M1, M2, M3, M4 = R["M1"], R["M2"], R["M3"], R["M4"]["pos"]
    np.testing.assert_allclose(
        o["M1 own cos"], [M1["matrix_parent_x_child"][i][i] for i in range(n)]
    )
    np.testing.assert_allclose(o["M1 own cos perm"], [s["mean"] for s in M1["perm_null"]])
    np.testing.assert_allclose(o["M1 spec perm max"], [s["max"] for s in M1["specificity_perm"]])
    v2 = [c["n_pos"] >= min_n for c in M2["per_child"]]
    v4 = [m >= min_n for m in M4["n_routed"]]
    assert o["n_valid_m2"] == sum(v2) and o["n_valid_m4"] == sum(v4)
    nan = float("nan")
    np.testing.assert_allclose(
        o["M2 auc"], [c["auc"] if ok else nan for c, ok in zip(M2["per_child"], v2)]
    )
    fit = M2["mean_fit_basis_x_routed_set"]
    np.testing.assert_allclose(o["M2 fit own"], [fit[i][i] if v2[i] else nan for i in range(n)])
    for i in range(n):
        others = [fit[i][j] for j in range(n) if j != i and v2[j]]
        assert o["M2 fit other"][i] == pytest.approx(
            np.mean(others) if others else nan, nan_ok=True
        )
    np.testing.assert_allclose(o["M3 perm"], [c["perm"]["mean"] for c in M3])
    np.testing.assert_allclose(o["M3 seed"], [np.mean(c["seed_refit"]) for c in M3])
    assert list(o["M4"]) == list(o["M4w"]) == M4["counts"]
    for count in M4["counts"]:
        A = M4["actual"][str(count)]
        block = o["M4"][count]
        for i in range(n):
            if not v4[i]:
                assert np.isnan(block["own"][i]) and np.isnan(block["spec"][i])
                continue
            others = [A[i][j] for j in range(n) if j != i and v4[j]]
            assert block["own"][i] == pytest.approx(A[i][i])
            assert block["spec"][i] == pytest.approx(A[i][i] - np.mean(others))
        rows = [i for i in range(n) if v4[i]]
        own_largest = [i for i in rows if A[i][i] >= max(A[i][j] for j in rows)]
        assert block["n_rows"] == len(rows) and block["row max"] == len(own_largest)
        W = M4["pi_weighted"]["actual"][str(count)]
        np.testing.assert_allclose(o["M4w"][count]["own"], [W[i][i] for i in range(n)])


def test_rows_cnn_follow_from_the_stored_json():
    """summarize_links.rows_cnn reads link_cnn.json, whose M4 is keyed by count first: the same
    values from the CNN layout (own cos from M1 diag, set sizes from M0)."""
    R = _need("link_cnn")
    o, n = summarize_links.rows_cnn(R)
    assert n == len(R["M3"]) == len(R["M0"])
    np.testing.assert_allclose(o["M1 own cos"], R["M1"]["diag"])
    np.testing.assert_allclose(o["M1 own cos perm"], [s["mean"] for s in R["M1"]["own_perm"]])
    v4 = [m["n_routed"] >= summarize_links.MIN_N for m in R["M0"]]
    assert o["n_valid_m4"] == sum(v4)
    assert o["n_w"] == R["M4"]["n_weights"]
    assert list(o["M4"]) == R["M4"]["counts"]
    for count in R["M4"]["counts"]:
        A = R["M4"][str(count)]["actual"]
        np.testing.assert_allclose(
            o["M4"][count]["own"], [A[i][i] if v4[i] else np.nan for i in range(n)]
        )
        np.testing.assert_allclose(
            o["M4"][count]["own random"],
            np.where(v4, R["M4"][str(count)]["random_mean"], np.nan),
        )
        W = R["M4_pi_weighted"][str(count)]["actual"]
        np.testing.assert_allclose(o["M4w"][count]["own"], [W[i][i] for i in range(n)])


def test_summarize_links_main_prints_one_table_per_stored_file(capsys):
    """summarize_links runs on the stored JSONs without error and prints a table per file that
    exists, whose first row is the M1 own cosine over the links, recomputed here."""
    files = [
        (name, title)
        for name, title, _ in summarize_links.TABLES
        if (STORED / f"{name}.json").exists()
    ]
    if not files:
        pytest.skip("no stored link results")
    summarize_links.main([])
    out = capsys.readouterr().out
    for name, title in files:
        assert f"**{title}**" in out
        R = _stored(name)
        if name != "link_cnn":
            (R,) = R.values()
            diag = np.diag(np.asarray(R["M1"]["matrix_parent_x_child"]))
        else:
            diag = R["M1"]["diag"]
        assert f"| M1 cos(read, drive), own parent | {_fmt(diag)} |" in out
    assert out.count("| measure | BFT child | perm null | uniform |") == len(files)


def test_summarize_links_main_skips_missing_files(tmp_path, capsys):
    """With --out pointing to a folder without results, main prints nothing and does not fail."""
    summarize_links.main(["--out", str(tmp_path)])
    assert capsys.readouterr().out == ""


# ══ summarize_mlp.py ══════════════════════════════════════════════════════════


def _printed_array(line, label):
    """The numbers of the numpy array printed after `label` in a line."""
    body = re.search(re.escape(label) + r"\s*\[([^\]]*)\]", line).group(1)
    return np.array([float(x) for x in body.split()])


def test_summarize_mlp_spec():
    """summarize_mlp.spec: own-parent drop minus the mean drop of the other parent factors."""
    assert summarize_mlp.spec([0.5, 0.1, 0.3], 0) == pytest.approx(0.3)
    assert summarize_mlp.spec([0.5, 0.1], 1) == pytest.approx(-0.4)


def test_summarize_mlp_on_the_stored_json(capsys):
    """summarize_mlp runs on link_mlp1.json and link_mlp0.json; per pruned count it prints the
    own-parent drop and the specificity of the traced children, recomputed here from the JSON."""
    for name in summarize_mlp.RESULTS:
        _need(name)
    summarize_mlp.main([])
    lines = capsys.readouterr().out.splitlines()
    for name in summarize_mlp.RESULTS:
        ((layer, R),) = _stored(name).items()
        start = lines.index(f"== {layer}  {R['links']}")
        M4 = R["M4"]["pos"]
        for c, count in enumerate(M4["counts"]):
            drop_line, spec_line = lines[start + 1 + 2 * c], lines[start + 2 + 2 * c]
            assert drop_line.startswith(f"  M4 n={count}/{M4['n_weights']}:")
            A = np.array(M4["actual"][str(count)])
            n = len(A)
            own = [A[i, i] for i in range(n)]
            spec = [A[i, i] - np.mean([A[i, j] for j in range(n) if j != i]) for i in range(n)]
            np.testing.assert_allclose(_printed_array(drop_line, "own drop"), own, atol=0.0051)
            np.testing.assert_allclose(_printed_array(spec_line, "actual"), spec, atol=0.0051)
            perm = M4["perm"][str(count)]
            own_perm = [np.mean([r[i] for r in perm[i]]) for i in range(n)]
            np.testing.assert_allclose(_printed_array(drop_line, "(perm"), own_perm, atol=0.0051)


# ══ summarize_subcircuit.py ═══════════════════════════════════════════════════


def _drop_lines(out):
    """{(fraction header, pair, ranking): {digit: drop}} parsed from print_tables' output."""
    table, header, pair = {}, None, None
    for line in out.splitlines():
        if line.startswith("#####"):
            header = line
        elif line.startswith("  destroy "):
            pair = line.split()[1]
        elif line.startswith("    "):
            name, *cells = line.split()
            table[(header, pair, name)] = {
                int(c.split(":")[0]): float(c.split(":")[1]) for c in cells
            }
    return table


def test_print_tables_of_a_hand_made_result(capsys):
    """print_tables: per shown fraction and pair of the chosen layer set, the accuracy drop
    (baseline minus pruned accuracy) of every digit and ranking; the '_sd' entries and rankings
    without the split are left out."""
    accs = {f: {"0": 0.5, "1": 0.9, "3": 1.0, "4": 0.75} for f in ("0.05", "0.1", "0.2")}
    results = {
        "baseline": {"test": {"0": 1.0, "1": 1.0, "3": 0.9, "4": 0.75}},
        "runs": {
            "0_not_4|L0": {
                "own": {"test": accs},
                "random": {"test": accs, "test_sd": accs},
                "x": {"train": accs},
            },
            "0_not_4|L1": {"own": {"test": accs}},
        },
    }
    summarize_subcircuit.print_tables(results, "test", "L0")
    table = _drop_lines(capsys.readouterr().out)
    assert {(pair, name) for _, pair, name in table} == {("0_not_4", "own"), ("0_not_4", "random")}
    assert len(table) == 2 * len(summarize_subcircuit.SHOWN_FRACTIONS)
    for drops in table.values():
        assert drops == pytest.approx({0: 0.5, 1: 0.1, 3: -0.1, 4: 0.0})


@pytest.mark.parametrize("split, layers", [("test", "L0"), ("train", "L0+L1")])
def test_summarize_subcircuit_on_the_stored_json(split, layers, capsys):
    """summarize_subcircuit runs on subcircuit_prune_mlp.json; every printed drop is the stored
    baseline minus the stored accuracy after pruning, for every pair of the layer set."""
    R = _need("subcircuit_prune_mlp")
    summarize_subcircuit.main([split, layers])
    table = _drop_lines(capsys.readouterr().out)
    pairs = {key.split("|")[0] for key in R["runs"] if key.endswith("|" + layers)}
    assert pairs == {"0_not_4", "4_not_0", "1_not_3", "3_not_1"}
    assert {pair for _, pair, _ in table} == pairs
    base = R["baseline"][split]
    n_checked = 0
    for f in summarize_subcircuit.SHOWN_FRACTIONS:
        header = next(h for h, _, _ in table if f"prune {float(f):.0%}" in h)
        for pair in pairs:
            for name, run in R["runs"][f"{pair}|{layers}"].items():
                if name.endswith("_sd"):
                    continue
                expected = {d: base[str(d)] - run[split][f][str(d)] for d in (0, 1, 3, 4)}
                assert table[(header, pair, name)] == pytest.approx(expected, abs=0.0051)
                n_checked += 1
    assert n_checked == len(table) >= 3 * 4 * 3


# ══ the stored results from the trained MLPs (slow: checkpoint, MNIST, tree cache) ═════


@functools.lru_cache(maxsize=None)
def _mlp(name):
    """common.load_mlp(name) once per session; skips when the checkpoint or MNIST is missing."""
    if not (common.MLP_SETUPS[name].exp_dir(0) / "weights.pt").exists():
        pytest.skip(f"no checkpoint for {name} seed 0")
    if not (REPO / "data" / "MNIST" / "raw").is_dir():
        pytest.skip("MNIST is missing")
    return common.load_mlp(name)


def _assert_close_nested(got, expected, atol, where=""):
    """Equal structure (dict keys, list lengths, ints and strings exactly), floats within atol."""
    if isinstance(expected, dict):
        assert isinstance(got, dict) and set(got) == set(expected), where
        for key in expected:
            _assert_close_nested(got[key], expected[key], atol, f"{where}/{key}")
    elif isinstance(expected, list):
        assert isinstance(got, list) and len(got) == len(expected), where
        for i, (a, b) in enumerate(zip(got, expected)):
            _assert_close_nested(a, b, atol, f"{where}[{i}]")
    elif isinstance(expected, float):
        assert got == pytest.approx(expected, abs=atol, nan_ok=True), where
    else:
        assert got == expected, where


def _top(scores, n):
    """Indices of the n largest scores, or None when the n-th and the (n+1)-th tie (the
    docstrings do not say which of tied weights is pruned)."""
    order = np.argsort(-np.ravel(scores), kind="stable")
    s = np.ravel(scores)[order]
    if n < len(s) and s[n - 1] == s[n]:
        return None
    return order[:n]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["link_mlp1", "link_mlp0"])
def test_stored_link_m0_and_m4_actual_follow_from_the_tree(name):
    """Must hold: every number equals the stored one, for the parts of link_mlp*.json that need
    no cached control refit: the links, M0 from the tree's link weights, and the M4 drops after
    pruning the traced children's top weights by their (pos) connection-factor mass, recomputed
    by a forward pass of the trained model (within 1e-7: last-bit differences of the BLAS thread
    count). Even/odd model only: the stored digit files were computed from the committed digit
    tree, which a retrace does not reproduce at the node with ties at the gate tau (README.md,
    Reproducibility)."""
    stored = _need(name)
    model_name, layer = "mlp_even_odd", int(name[-1])
    model, _, acts, tree = _mlp(model_name)
    ((key, R),) = stored.items()
    assert key == f"L{layer + 2}->L{layer + 1}"
    layer_links = link_mlp.links_by_child_layer(tree)[layer]
    tag = common.tag
    assert [f"{tag(p)}:f{k} -> {tag(c)}" for p, k, c in layer_links] == R["links"]

    pis = [common.child_weights(parent, k) for parent, k, _ in layer_links]
    _, tau = common.trace_settings(model_name)
    M0 = link_mlp.routing_sharpness(layer_links, pis, acts.labels_raw, tau)
    M0 = json.loads(json.dumps(M0, default=link_mlp._to_json))
    atol = 1e-7
    _assert_close_nested(M0, R["M0"], atol=atol, where="M0")

    weights, biases = sub.network_arrays(model)
    X = [rec.input.astype(np.float64) for rec in acts.layers]
    routed = [common.dominant_mask(common.parent_pis(parent), k) for parent, k, _ in layer_links]
    drops = link_mlp.ParentDrops(layer, layer_links, X, weights, biases, pis, routed)
    M4 = R["M4"]["pos"]
    assert M4["n_weights"] == weights[layer].size
    assert M4["n_routed"] == [int(r.sum()) for r in routed]
    counts = M4["counts"]
    n_checked = 0
    for count in counts:
        for a, (_, _, child) in enumerate(layer_links):
            top = _top(child.connection_factors.sum(1), count)
            if top is None:
                continue
            W = weights[layer].copy()
            W.ravel()[top] = 0
            hard, soft = drops(W)
            np.testing.assert_allclose(hard, M4["actual"][str(count)][a], atol=atol)
            np.testing.assert_allclose(soft, M4["pi_weighted"]["actual"][str(count)][a], atol=atol)
            n_checked += 1
    assert n_checked >= len(counts)


@pytest.mark.slow
def test_stored_subcircuit_baseline_and_factor_labels_follow_from_the_model():
    """Must hold: every number equals the stored one, for subcircuit_prune_mlp.json: the
    per-digit baseline accuracy on the MNIST test and train splits, the layer sizes, and the
    factor labels of the two pairs (stored under '0v4' / '1v3' by the last pair of each)."""
    R = _need("subcircuit_prune_mlp")
    model, config, acts, tree = _mlp("mlp_even_odd")
    weights, biases = sub.network_arrays(model)
    assert R["layer_sizes"] == [W.size for W in weights]
    for split, train in (("test", False), ("train", True)):
        x, y = sub.load_split(config, train)
        assert set(np.unique(y)) == {0, 1, 3, 4}
        correct = _predict(weights, biases, x) == y % 2
        expected = {str(d): float(correct[y == d].mean()) for d in (0, 1, 3, 4)}
        assert R["baseline"][split] == pytest.approx(expected, abs=1e-12)
        got = sub.digit_acc(weights, biases, (x, y))
        assert {str(d): v for d, v in got.items()} == pytest.approx(expected, abs=1e-12)
    assert R["purity"] == sub.PURITY and R["fractions"] == list(sub.FRACTIONS)
    for pair in ((4, 0), (3, 1)):
        _, _, labels = sub.rankings(tree, acts, weights, pair)
        stored = R["factor_labels"][f"{min(pair)}v{max(pair)}"]
        _assert_close_nested(json.loads(json.dumps(labels)), stored, atol=1e-12)


@pytest.mark.slow
def test_stored_subcircuit_sweep_of_one_pair_follows_from_the_rankings():
    """subcircuit_prune_mlp.json, run '0_not_4|L0' on the test split: the per-digit accuracy
    after zeroing each ranking's top fraction of the input-layer weights, recomputed by a
    reference forward pass; and the key metric, the factor ranking breaks digit 0 more than
    its sibling 4."""
    R = _need("subcircuit_prune_mlp")
    model, config, acts, tree = _mlp("mlp_even_odd")
    weights, biases = sub.network_arrays(model)
    x, y = sub.load_split(config, False)
    rank, _, _ = sub.rankings(tree, acts, weights, (0, 4))
    run = R["runs"]["0_not_4|L0"]
    assert set(run) == set(rank) | {"random"}
    n_checked = 0
    for name, scores in rank.items():
        for frac in sub.FRACTIONS:
            top = _top(scores[0], max(1, round(frac * weights[0].size)))
            if top is None:
                continue
            n_checked += 1
            W0 = weights[0].copy()
            W0.ravel()[top] = 0
            correct = _predict([W0] + weights[1:], biases, x) == y % 2
            expected = {str(d): float(correct[y == d].mean()) for d in (0, 1, 3, 4)}
            assert run[name]["test"][str(frac)] == pytest.approx(expected, abs=1e-12), (name, frac)
    assert n_checked >= 3 * len(sub.FRACTIONS)
    base = R["baseline"]["test"]
    drop = {d: base[d] - run["factor_own"]["test"]["0.05"][d] for d in ("0", "4")}
    assert drop["0"] > drop["4"]
