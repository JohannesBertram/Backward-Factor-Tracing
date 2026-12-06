"""Tests for the weight rule of the projection: new stimuli projected onto a tree get their
stimulus weights by the rule the tree was traced with (`cumulative_weights`: a child's weights
are the factor's transition weights alone, or those times the parent's weights).

Units: src/analysis/projection.py::project_stimuli_onto_tree(root_node, new_layer_inputs,
cumulative_weights=None) and src/core/trace.py::child_stimulus_weights(weighting, img_f, lams,
fi, parent_weights, cumulative).

The expected values come from three sources, none of them the projection code:
- a planted tree whose connection factors have disjoint supports (one per input column), so the
  NNLS loadings and every node's weights have a closed form;
- a reference projection written here (the public fc arbor, NNLS by enumeration of the active
  sets, the weight rule as stated above);
- the relation the rule implies between a node's weights, its parent's projected weights and
  the transition weights of the parent's projected loadings.

Everything runs on small synthetic fc trees of three layers, on the CPU, without a model.
"""

import dataclasses
import functools
import importlib
from itertools import combinations

import numpy as np
import pytest

from src.analysis import projection as projection_mod
from src.analysis.projection import (
    project_onto_bft,
    project_stimuli_onto_tree,
    projection_inputs,
)
from src.core.arbors import compute_joint_arbors_normalized
from src.core.trace import _compute_trace_transition, trace, trace_single_layer
from src.core.tree import truncate_tree
from src.types import Activations, BFTNode, BFTResult, LayerRecord

trace_mod = importlib.import_module("src.core.trace")

N = 60
N_NEW = 23
WEIGHTINGS = ["img_selectivity", "img_factor"]


# ── helpers: synthetic layers and trees ───────────────────────────────────────


def _weights(seed=0):
    """The weights of three fc layers, forward order."""
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(6, 8)), rng.normal(size=(5, 6)), rng.normal(size=(4, 5))]


def _activations(x_seed=0, n=N):
    """Activations of a relu chain through _weights() for n random nonnegative stimuli."""
    ws = _weights()
    xs = [np.random.default_rng(1000 + x_seed).random((n, 8))]
    for w in ws[:-1]:
        xs.append(np.maximum(xs[-1] @ w.T, 0.0))
    records = [
        LayerRecord(name=str(i), module=str(i), kind="fc", weight=w, input=x)
        for i, (w, x) in enumerate(zip(ws, xs))
    ]
    return Activations(
        layers=records,
        images=np.zeros((n, 1), dtype=np.float32),
        targets=np.zeros(n, dtype=np.int64),
        labels_raw=np.zeros(n, dtype=np.int64),
        confidences=np.zeros(n, dtype=np.float32),
        index=np.arange(n),
    )


@functools.lru_cache(maxsize=None)
def _tree(cumulative, weighting="img_selectivity"):
    """A traced tree (root, 2 children, 4 grandchildren); never mutated by the tests."""
    return trace(
        _activations(),
        k_max=3,
        k_fixed=[3, 3, 3],
        n_branches=2,
        weighting=weighting,
        cumulative_weights=cumulative,
    )


def _traced_inputs():
    """The layer inputs of the stimuli the trees of _tree() were traced on."""
    return projection_inputs(_activations())


def _new_inputs():
    """The layer inputs of N_NEW stimuli the trees have not seen."""
    return projection_inputs(_activations(x_seed=1, n=N_NEW))


def _walk(node, depth=0, parent=None):
    yield node, depth, parent
    for c in node.children:
        yield from _walk(c, depth + 1, node)


def _by_path(root):
    return {node.path: node for node, _, _ in _walk(root)}


def _transition(parent, fi):
    """The transition weights of factor fi of a node, from the loadings the node holds."""
    return _compute_trace_transition(parent.weighting, parent.img_factors, parent.lambdas, fi)[0]


def _assert_weight_rule(root, cumulative):
    """Every node's weights follow the rule, given its parent's projected weights and loadings."""
    deep = 0
    for node, depth, parent in _walk(root):
        if parent is None:
            np.testing.assert_array_equal(node.stimulus_weights, 1.0)
            continue
        t = _transition(parent, node.path[-1])
        expected = parent.stimulus_weights * t if cumulative else t
        np.testing.assert_allclose(node.stimulus_weights, expected, rtol=1e-10, atol=1e-13)
        deep += depth >= 2
    assert deep >= 4  # the tree has nodes where the two rules differ


def _rules_differ_at_depth_2(root):
    """Whether the two rules give visibly different weights at some node of depth 2."""
    gaps = []
    for node, depth, parent in _walk(root):
        if depth == 2:
            t = _transition(parent, node.path[-1])
            gaps.append(np.abs(parent.stimulus_weights * t - t).max())
    return max(gaps) > 1e-2


def _assert_same_projection(a, b):
    """Two projected trees agree in every node's img_factors and stimulus_weights."""
    na, nb = _by_path(a), _by_path(b)
    assert na.keys() == nb.keys()
    for path in na:
        np.testing.assert_array_equal(na[path].stimulus_weights, nb[path].stimulus_weights)
        np.testing.assert_array_equal(na[path].img_factors, nb[path].img_factors)


def _bare(result):
    """The tree as a bare BFTNode: the form that does not record its rule."""
    assert isinstance(result.root, BFTNode)
    return result.root


def _without_rule(result, how):
    """The tree in one of the three forms that do not record the rule."""
    if how == "bare_node":
        return _bare(result)
    if how == "bare_truncated_node":
        return truncate_tree(_bare(result), depth=2)
    if how == "params_none":
        return dataclasses.replace(result, params=None)
    if how == "params_without_key":
        params = {k: v for k, v in result.params.items() if k != "cumulative_weights"}
        return dataclasses.replace(result, params=params)
    raise ValueError(how)


UNRECORDED = ["bare_node", "params_none", "params_without_key"]


# ── helpers: the reference projection ─────────────────────────────────────────


def _nnls_by_enumeration(basis, rows):
    """min_{x >= 0} ||basis @ x - row||^2 for every row, by trying every active set.

    The optimum is the unconstrained least-squares solution on its own support, so it is the
    feasible candidate with the smallest residual.
    """
    n, k = rows.shape[0], basis.shape[1]
    best = np.zeros((n, k))
    best_res = (rows**2).sum(axis=1)
    for size in range(1, k + 1):
        for support in combinations(range(k), size):
            sub = basis[:, support]
            x = np.linalg.lstsq(sub, rows.T, rcond=None)[0].T  # (n, size)
            res = ((rows - x @ sub.T) ** 2).sum(axis=1)
            better = (x >= 0).all(axis=1) & (res < best_res)
            idx = np.flatnonzero(better)
            best[idx] = 0.0
            best[np.ix_(idx, support)] = x[idx]
            best_res[idx] = res[idx]
    return best


def _reference_projection(root, inputs, cumulative):
    """{path: (stimulus_weights, img_factors)} of the projection as the weight rule defines it."""
    out = {}

    def project(node, w):
        raw = compute_joint_arbors_normalized(
            node.weight,
            inputs[node.layer_idx],
            stimulus_weights=w,
            stimulus_threshold=node.stimulus_threshold,
        )
        loadings = _nnls_by_enumeration(node.connection_factors, np.clip(raw, 0, None))
        out[node.path] = (w, loadings)
        for child in node.children:
            fi = child.path[-1]
            t = _compute_trace_transition(node.weighting, loadings, node.lambdas, fi)[0]
            project(child, w * t if cumulative else t)

    project(root, np.ones(len(inputs[root.layer_idx])))
    return out


def _assert_matches_reference(projected, reference):
    nodes = _by_path(projected)
    assert nodes.keys() == reference.keys()
    for path, (w, loadings) in reference.items():
        np.testing.assert_allclose(nodes[path].stimulus_weights, w, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(nodes[path].img_factors, loadings, rtol=1e-6, atol=1e-9)


# ── helpers: the planted tree ─────────────────────────────────────────────────


class _Planted:
    """A hand-built three-layer fc tree whose projection has a closed form.

    Factor i of a node is gain_i * relu(W[:, i]) on the block of input column i and zero
    elsewhere, so the factors have disjoint supports. With positive inputs x and weights w the
    positive arbor of stimulus s is sum_i w_s x_si relu(W[:, i]) on block i, hence the NNLS
    loading on factor i is exactly w_s x_si / gain_i. The inputs have unit L2 norm per stimulus,
    so a per-stimulus L2 normalization of the inputs leaves them as they are.
    """

    sizes = [(6, 8), (5, 6), (4, 5)]  # (n_out, n_in), forward order

    def __init__(self, weighting, n_new=17, seed=3):
        rng = np.random.default_rng(seed)
        self.weighting = weighting
        self.n_new = n_new
        self.ws = [rng.normal(size=s) for s in self.sizes]
        for w in self.ws:
            w[0] = np.abs(w[0]) + 0.1  # every input column has a positive weight
        self.gains = [rng.uniform(0.5, 2.0, size=n_in) for _, n_in in self.sizes]
        self.lams = [np.sort(rng.uniform(0.5, 2.0, size=n_in))[::-1] for _, n_in in self.sizes]
        self.xs = []
        for _, n_in in self.sizes:
            x = rng.uniform(0.1, 1.0, size=(n_new, n_in))
            self.xs.append(x / np.linalg.norm(x, axis=1, keepdims=True))

    def _node(self, layer, path):
        w, gains = self.ws[layer], self.gains[layer]
        n_out, n_in = w.shape
        factors = np.zeros((n_out * n_in, n_in))
        for i in range(n_in):
            block = np.zeros((n_out, n_in))
            block[:, i] = gains[i] * np.clip(w[:, i], 0, None)
            factors[:, i] = block.ravel()
        node = BFTNode(
            layer_idx=layer,
            layer_name=str(layer),
            layer_type="fc",
            path=path,
            weight=w,
            img_factors=np.zeros((5, n_in)),  # 5 traced stimuli, unlike the n_new projected
            connection_factors=factors,
            lambdas=self.lams[layer],
            stimulus_weights=np.ones(5),
            weighting=self.weighting,
        )
        if layer > 0:
            node.children = [self._node(layer - 1, path + (k,)) for k in (0, 1)]
        return node

    def root(self):
        return self._node(2, ())

    def result(self, params):
        zeros = np.zeros(5)
        return BFTResult(
            root=self.root(), images=zeros, targets=zeros, confidences=zeros, params=params
        )

    def expected(self, cumulative):
        """{path: (stimulus_weights, img_factors)} in closed form."""
        out = {}

        def transition(loadings, lams, k):
            if self.weighting == "img_factor":  # the raw loading
                return loadings[:, k]
            share = loadings * lams  # the fraction of the importance that factor k carries
            return share[:, k] / share.sum(axis=1)

        def descend(layer, path, w):
            loadings = w[:, None] * self.xs[layer] / self.gains[layer][None, :]
            out[path] = (w, loadings)
            if layer > 0:
                for k in (0, 1):
                    t = transition(loadings, self.lams[layer], k)
                    descend(layer - 1, path + (k,), w * t if cumulative else t)

        descend(2, (), np.ones(self.n_new))
        return out


# ── child_stimulus_weights ────────────────────────────────────────────────────


def _child_stimulus_weights():
    """Imported per test, so that a failing import fails only the tests that use it."""
    from src.core.trace import child_stimulus_weights

    return child_stimulus_weights


def _loadings(seed=0, n=40, k=4):
    rng = np.random.default_rng(seed)
    img_f = rng.uniform(0.05, 2.0, size=(n, k))
    lams = np.sort(rng.uniform(0.2, 3.0, size=k))[::-1]
    parent = rng.uniform(0.0, 1.0, size=n)
    return img_f, lams, parent


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_child_weights_are_the_transition_weights_when_not_cumulative(weighting):
    """Signature: child_stimulus_weights is the transition weights of factor fi alone when
    cumulative is False, whatever the parent's weights (both weighting options)."""
    child_stimulus_weights = _child_stimulus_weights()
    img_f, lams, parent = _loadings()
    for fi in range(img_f.shape[1]):
        t = _compute_trace_transition(weighting, img_f, lams, fi)[0]
        got = child_stimulus_weights(weighting, img_f, lams, fi, parent, False)
        np.testing.assert_allclose(got, t, rtol=1e-12, atol=0)
        assert got.shape == (len(img_f),)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_child_weights_times_parent_weights_when_cumulative(weighting):
    """Signature: child_stimulus_weights is the transition weights times parent_weights when
    cumulative is True (both weighting options)."""
    child_stimulus_weights = _child_stimulus_weights()
    img_f, lams, parent = _loadings(seed=1)
    for fi in range(img_f.shape[1]):
        t = _compute_trace_transition(weighting, img_f, lams, fi)[0]
        got = child_stimulus_weights(weighting, img_f, lams, fi, parent, True)
        np.testing.assert_allclose(got, parent * t, rtol=1e-12, atol=0)
    # the two rules are different functions of these inputs
    off = child_stimulus_weights(weighting, img_f, lams, 0, parent, False)
    on = child_stimulus_weights(weighting, img_f, lams, 0, parent, True)
    assert np.abs(on - off).max() > 1e-2


@pytest.mark.parametrize("cumulative", [False, True])
def test_child_weights_closed_form(cumulative):
    """Signature, against the definitions rather than _compute_trace_transition: img_selectivity
    is factor fi's share lam_fi f_fi / sum_k lam_k f_k of each stimulus, img_factor the raw
    loading; times parent_weights when cumulative."""
    child_stimulus_weights = _child_stimulus_weights()
    img_f, lams, parent = _loadings(seed=2)
    scale = parent if cumulative else 1.0
    for fi in range(img_f.shape[1]):
        share = img_f[:, fi] * lams[fi] / (img_f * lams).sum(axis=1)
        got = child_stimulus_weights("img_selectivity", img_f, lams, fi, parent, cumulative)
        np.testing.assert_allclose(got, scale * share, rtol=1e-9)
        got = child_stimulus_weights("img_factor", img_f, lams, fi, parent, cumulative)
        np.testing.assert_allclose(got, scale * img_f[:, fi], rtol=1e-12)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_child_weights_of_the_root_are_equal_under_both_rules(weighting):
    """Must hold (the root and its children get the same weights under both rules): with
    parent_weights all ones the cumulative product changes nothing."""
    child_stimulus_weights = _child_stimulus_weights()
    img_f, lams, _ = _loadings(seed=3)
    ones = np.ones(len(img_f))
    for fi in range(img_f.shape[1]):
        np.testing.assert_array_equal(
            child_stimulus_weights(weighting, img_f, lams, fi, ones, True),
            child_stimulus_weights(weighting, img_f, lams, fi, ones, False),
        )


def test_child_weights_cumulative_limits():
    """Must hold: a stimulus with weight 0 at the parent has weight 0
    at the child; with img_selectivity the cumulative weights never exceed the parent's and the
    weights of all factors of a node sum to the parent's weights."""
    child_stimulus_weights = _child_stimulus_weights()
    img_f, lams, parent = _loadings(seed=4)
    parent[:7] = 0.0
    total = np.zeros(len(img_f))
    for fi in range(img_f.shape[1]):
        for weighting in WEIGHTINGS:
            w = child_stimulus_weights(weighting, img_f, lams, fi, parent, True)
            assert np.all(w[:7] == 0)
        w = child_stimulus_weights("img_selectivity", img_f, lams, fi, parent, True)
        assert np.all(w >= 0) and np.all(w <= parent + 1e-12)
        total += w
    np.testing.assert_allclose(total, parent, rtol=1e-9)


# ── trace ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("cumulative", [False, True])
def test_trace_builds_the_same_trees(cumulative, weighting):
    """Must hold: trace() builds the trees of a hand-built recursion over trace_single_layer
    with the weight rule, for both values of cumulative_weights (all three layers)."""
    acts = _activations()
    tree = _tree(cumulative, weighting)
    nodes = _by_path(tree.root)
    assert len(nodes) == 1 + 2 + 4

    def check(layer, path, w):
        node = nodes[path]
        rec = acts.layers[layer]
        img_f, con_f, lams, *_ = trace_single_layer(rec.weight, rec.input, w, k_max=3, k_fixed=3)
        np.testing.assert_allclose(node.stimulus_weights, w, rtol=1e-12, atol=0)
        np.testing.assert_allclose(node.img_factors, img_f)
        np.testing.assert_allclose(node.connection_factors, con_f)
        np.testing.assert_allclose(node.lambdas, lams)
        if layer > 0:
            for fi in range(2):
                t = _compute_trace_transition(weighting, img_f, lams, fi)[0]
                check(layer - 1, path + (fi,), w * t if cumulative else t)

    check(2, (), np.ones(N))


@pytest.mark.parametrize("cumulative", [False, True])
def test_trace_and_projection_share_child_stimulus_weights(monkeypatch, cumulative):
    """Design choice: trace and the projection both call child_stimulus_weights, so the two cannot
    drift apart: replacing the function changes the weights of both, and both hand it the
    tree's rule."""
    calls = []

    def fake(weighting, img_f, lams, fi, parent_weights, cumulative):
        calls.append(cumulative)
        return np.full(len(img_f), 0.25)

    monkeypatch.setattr(trace_mod, "child_stimulus_weights", fake)
    # the projection may hold the function under its own name
    monkeypatch.setattr(projection_mod, "child_stimulus_weights", fake, raising=False)

    tree = trace(
        _activations(), k_max=3, k_fixed=[3, 3, 3], n_branches=2, cumulative_weights=cumulative
    )
    assert len(calls) >= 2 + 4 and all(c is cumulative for c in calls)
    for node, _, parent in _walk(tree.root):
        np.testing.assert_array_equal(node.stimulus_weights, 1.0 if parent is None else 0.25)

    calls.clear()
    projected = project_stimuli_onto_tree(tree, _new_inputs())
    assert len(calls) >= 2 + 4 and all(bool(c) is cumulative for c in calls)
    for node, _, parent in _walk(projected):
        np.testing.assert_array_equal(node.stimulus_weights, 1.0 if parent is None else 0.25)


# ── projection: the rule is read from the tree ────────────────────────────────


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("stimuli", ["traced", "new"])
def test_false_tree_projects_with_transition_weights_alone(stimuli, weighting):
    """Must hold: for a tree built with cumulative_weights=False the projection equals the
    reference projection with the transition weights alone, in every node's img_factors and
    stimulus_weights."""
    tree = _tree(False, weighting)
    inputs = _traced_inputs() if stimuli == "traced" else _new_inputs()
    projected = project_stimuli_onto_tree(tree, inputs)
    _assert_matches_reference(projected, _reference_projection(tree.root, inputs, False))
    _assert_weight_rule(projected, cumulative=False)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_true_tree_round_trip_weights_are_parent_times_transition(weighting):
    """Must hold: for a tree built with cumulative_weights=True, projecting the stimuli it was
    traced on gives every node at depth 2 and below stimulus_weights equal to the parent's
    projected weights times the transition weights of the parent's projected loadings."""
    tree = _tree(True, weighting)
    assert tree.params["cumulative_weights"] is True
    projected = project_stimuli_onto_tree(tree, _traced_inputs())
    assert _rules_differ_at_depth_2(projected)
    _assert_weight_rule(projected, cumulative=True)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("stimuli", ["traced", "new"])
def test_true_tree_matches_reference_projection(stimuli, weighting):
    """Weight rule (w_child = w_parent * t when cumulative, the root's weights all ones): a tree
    built with cumulative_weights=True is projected with the product along the path, in every
    node's img_factors and stimulus_weights, on traced and on new stimuli."""
    tree = _tree(True, weighting)
    inputs = _traced_inputs() if stimuli == "traced" else _new_inputs()
    reference = _reference_projection(tree.root, inputs, True)
    other = _reference_projection(tree.root, inputs, False)
    # the two rules give different projections at depth 2, so the comparison is a real one
    assert max(np.abs(reference[p][1] - other[p][1]).max() for p in reference if len(p) == 2) > 1e-3
    _assert_matches_reference(project_stimuli_onto_tree(tree, inputs), reference)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_true_tree_weights_do_not_increase_along_a_path(weighting):
    """Must hold, carried over from the trace to the projection of a True tree: a
    stimulus with weight 0 at a node has weight 0 at every descendant, and with img_selectivity
    the weights lie in [0, 1] and never increase along a path."""
    tree = _tree(True, weighting)
    inputs = [x.copy() for x in _new_inputs()]
    for x in inputs:
        x[:5] = 0.0  # five stimuli that drive nothing
    projected = project_stimuli_onto_tree(tree, inputs)
    for node, depth, parent in _walk(projected):
        if parent is None:
            continue
        dead = parent.stimulus_weights == 0
        assert np.all(node.stimulus_weights[dead] == 0)
        assert np.all(node.stimulus_weights[:5] == 0)
        if weighting == "img_selectivity":
            assert node.stimulus_weights.min() >= 0
            assert np.all(node.stimulus_weights <= parent.stimulus_weights + 1e-12)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("cumulative", [False, True])
def test_planted_tree_rule_from_params(cumulative, weighting):
    """Design choice: cumulative_weights=None reads the rule from BFTResult.params. On the planted
    tree every node's weights and loadings equal their closed form under the recorded rule."""
    planted = _Planted(weighting)
    tree = planted.result(params={"cumulative_weights": cumulative})
    projected = project_stimuli_onto_tree(tree, planted.xs)
    expected = planted.expected(cumulative)
    nodes = _by_path(projected)
    assert nodes.keys() == expected.keys() and len(expected) == 7
    for path, (w, loadings) in expected.items():
        np.testing.assert_allclose(nodes[path].stimulus_weights, w, rtol=1e-6)
        np.testing.assert_allclose(nodes[path].img_factors, loadings, rtol=1e-6, atol=1e-12)
        assert nodes[path].img_factors.shape == (planted.n_new, len(nodes[path].lambdas))


def test_planted_tree_keeps_the_conditioning_only_when_cumulative():
    """Weight rule: the paper's rule (cumulative_weights=False) gives a grandchild the same weights
    below either parent (img_selectivity is a ratio, the parent's weights cancel); the
    cumulative rule keeps the parent's weights as a factor."""
    planted = _Planted("img_selectivity")
    off = _by_path(
        project_stimuli_onto_tree(planted.result({"cumulative_weights": False}), planted.xs)
    )
    on = _by_path(
        project_stimuli_onto_tree(planted.result({"cumulative_weights": True}), planted.xs)
    )
    for k in (0, 1):
        np.testing.assert_allclose(
            off[(0, k)].stimulus_weights, off[(1, k)].stimulus_weights, rtol=1e-6
        )
        for a in (0, 1):
            np.testing.assert_allclose(
                on[(a, k)].stimulus_weights,
                on[(a,)].stimulus_weights * off[(a, k)].stimulus_weights,
                rtol=1e-6,
            )
        assert np.abs(on[(0, k)].stimulus_weights - on[(1, k)].stimulus_weights).max() > 1e-2


# ── projection: the explicit argument ─────────────────────────────────────────


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("built_with", [False, True])
def test_explicit_argument_wins_over_params(built_with, weighting):
    """Design choice: an explicit argument wins over params. A tree built with one rule and projected
    with the other follows the argument (an explicit False is an argument, not "read params")."""
    tree = _tree(built_with, weighting)
    assert tree.params["cumulative_weights"] is built_with
    inputs = _new_inputs()
    projected = project_stimuli_onto_tree(tree, inputs, cumulative_weights=not built_with)
    assert _rules_differ_at_depth_2(projected)
    _assert_weight_rule(projected, cumulative=not built_with)
    _assert_matches_reference(projected, _reference_projection(tree.root, inputs, not built_with))


@pytest.mark.parametrize("built_with", [False, True])
def test_explicit_argument_equal_to_params_changes_nothing(built_with):
    """Design choice: cumulative_weights=None reads the rule from params, so passing the recorded
    rule explicitly gives the same projection as passing nothing."""
    tree = _tree(built_with)
    inputs = _new_inputs()
    _assert_same_projection(
        project_stimuli_onto_tree(tree, inputs),
        project_stimuli_onto_tree(tree, inputs, cumulative_weights=built_with),
    )


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("cumulative", [False, True])
def test_planted_bare_node_with_argument(cumulative, weighting):
    """Must hold: a tree without a recorded rule, given the argument, projects by that rule
    (planted bare BFTNode, closed-form weights and loadings)."""
    planted = _Planted(weighting)
    projected = project_stimuli_onto_tree(planted.root(), planted.xs, cumulative_weights=cumulative)
    nodes = _by_path(projected)
    for path, (w, loadings) in planted.expected(cumulative).items():
        np.testing.assert_allclose(nodes[path].stimulus_weights, w, rtol=1e-6)
        np.testing.assert_allclose(nodes[path].img_factors, loadings, rtol=1e-6, atol=1e-12)


# ── projection: a tree that does not record its rule ──────────────────────────


@pytest.mark.parametrize("how", UNRECORDED + ["bare_truncated_node"])
@pytest.mark.parametrize("built_with", [False, True])
def test_tree_without_recorded_rule_raises(built_with, how):
    """Must hold: a tree without a recorded rule and without the argument raises ValueError.
    Design choice: that is a bare BFTNode, or a BFTResult whose params is None or lacks the key."""
    tree = _without_rule(_tree(built_with), how)
    with pytest.raises(ValueError):
        project_stimuli_onto_tree(tree, _new_inputs())


@pytest.mark.parametrize("how", UNRECORDED)
@pytest.mark.parametrize("cumulative", [False, True])
def test_tree_without_recorded_rule_projects_by_the_argument(cumulative, how):
    """Must hold: a tree without a recorded rule projects by the rule of the argument, and
    equals the projection of the same tree with the rule recorded in params."""
    full = _tree(cumulative)
    inputs = _new_inputs()
    projected = project_stimuli_onto_tree(
        _without_rule(full, how), inputs, cumulative_weights=cumulative
    )
    _assert_weight_rule(projected, cumulative=cumulative)
    _assert_matches_reference(projected, _reference_projection(full.root, inputs, cumulative))
    _assert_same_projection(projected, project_stimuli_onto_tree(full, inputs))


# ── projection: the root and its children ─────────────────────────────────────


def test_top2_slices_of_true_and_false_trees_project_equally():
    """Must hold: the root and its children get the same weights under both rules, so the
    projection onto truncate_tree(tree, depth=2) is equal for True and False (each slice
    projected by the rule its params record)."""
    inputs = _new_inputs()
    on = project_stimuli_onto_tree(truncate_tree(_tree(True), depth=2), inputs)
    off = project_stimuli_onto_tree(truncate_tree(_tree(False), depth=2), inputs)
    assert len(_by_path(on)) == 1 + 2
    _assert_same_projection(on, off)


@pytest.mark.parametrize("built_with", [False, True])
def test_top2_slice_projects_equally_under_both_arguments(built_with):
    """Must hold: the projection onto truncate_tree(tree, depth=2) is equal for
    cumulative_weights True and False (one slice, both arguments)."""
    top2 = truncate_tree(_tree(built_with), depth=2)
    inputs = _new_inputs()
    on = project_stimuli_onto_tree(top2, inputs, cumulative_weights=True)
    off = project_stimuli_onto_tree(top2, inputs, cumulative_weights=False)
    assert len(_by_path(on)) == 1 + 2
    _assert_same_projection(on, off)


def test_full_tree_rules_agree_down_to_depth_1_and_differ_below():
    """Must hold: the root and its children get the same weights under both rules; the nodes
    at depth 2 are where the rule acts."""
    tree = _tree(True)
    inputs = _new_inputs()
    on = _by_path(project_stimuli_onto_tree(tree, inputs, cumulative_weights=True))
    off = _by_path(project_stimuli_onto_tree(tree, inputs, cumulative_weights=False))
    deep_gaps = []
    for path in on:
        if len(path) <= 1:
            np.testing.assert_array_equal(on[path].stimulus_weights, off[path].stimulus_weights)
            np.testing.assert_array_equal(on[path].img_factors, off[path].img_factors)
        else:
            deep_gaps.append(np.abs(on[path].stimulus_weights - off[path].stimulus_weights).max())
    assert len(deep_gaps) == 4 and min(deep_gaps) > 1e-3


# ── project_onto_bft ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("built_with", [False, True])
def test_project_onto_bft_reads_the_rule_from_the_tree(monkeypatch, built_with):
    """Design choice: project_onto_bft passes nothing, it reads the rule from the tree it is given
    (collect is replaced by the activations of the new stimuli; no model runs)."""
    acts = _activations(x_seed=1, n=N_NEW)
    monkeypatch.setattr(projection_mod, "collect", lambda model, loader, **kwargs: acts)
    tree = _tree(built_with)
    result = project_onto_bft(tree, None, None)
    assert isinstance(result, BFTResult)
    assert result.params["cumulative_weights"] is built_with
    assert _rules_differ_at_depth_2(result.root)
    _assert_weight_rule(result.root, cumulative=built_with)
    _assert_matches_reference(
        result.root, _reference_projection(tree.root, projection_inputs(acts), built_with)
    )


def test_project_onto_bft_raises_for_a_tree_without_recorded_rule(monkeypatch):
    """Design choice: project_onto_bft passes nothing, so a tree whose params is None (a tree pickled
    by an older version) raises ValueError there too instead of being projected by a guessed rule."""
    acts = _activations(x_seed=1, n=N_NEW)
    monkeypatch.setattr(projection_mod, "collect", lambda model, loader, **kwargs: acts)
    with pytest.raises(ValueError):
        project_onto_bft(dataclasses.replace(_tree(True), params=None), None, None)
