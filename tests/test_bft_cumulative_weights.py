"""Tests for trace(cumulative_weights=...): with False (the default, the paper's rule) a child's
stimulus weights are the factor's transition weights alone; with True they are multiplied by
the parent's weights. The layers are built by hand and traced with trace(Activations).
"""

import numpy as np
import pytest

from src.core.trace import _compute_trace_transition, trace, trace_single_layer
from src.types import Activations, LayerRecord

N = 60


def _layers(seed=0):
    """Three fc layers with nonnegative inputs (relu chain), fixed seed."""
    rng = np.random.default_rng(seed)
    x0 = rng.random((N, 8))
    ws = [rng.normal(size=(6, 8)), rng.normal(size=(5, 6)), rng.normal(size=(4, 5))]
    xs = [x0]
    for w in ws[:-1]:
        xs.append(np.maximum(xs[-1] @ w.T, 0.0))
    return [{"type": "fc", "weight": w, "input_fmap": x} for w, x in zip(ws, xs)]


def _activations(layers):
    """Layer dicts as an Activations; the stimulus metadata is zeros, as the layer-dict mode had."""
    n = len(layers[0]["input_fmap"])
    records = [
        LayerRecord(
            name=d.get("name", str(i)),
            module=d.get("name", str(i)),
            kind=d.get("type", "fc"),
            weight=d["weight"],
            input=d["input_fmap"],
            attn_weights=d.get("attn_weights"),
        )
        for i, d in enumerate(layers)
    ]
    return Activations(
        layers=records,
        images=np.zeros((n, 1), dtype=np.float32),
        targets=np.zeros(n, dtype=np.int64),
        labels_raw=np.zeros(n, dtype=np.int64),
        confidences=np.zeros(n, dtype=np.float32),
        index=np.arange(n),
    )


def _run(layers=None, **kw):
    kw.setdefault("k_max", 3)
    kw.setdefault("k_fixed", [3, 3, 3])
    kw.setdefault("n_branches", 2)
    return trace(_activations(layers if layers is not None else _layers()), **kw)


def _walk(node, depth=0, parent=None):
    yield node, depth, parent
    for c in node.children:
        yield from _walk(c, depth + 1, node)


def _same(a, b):
    na, nb = list(_walk(a.root)), list(_walk(b.root))
    assert len(na) == len(nb)
    for (x, _, _), (y, _, _) in zip(na, nb):
        assert x.path == y.path
        np.testing.assert_array_equal(x.stimulus_weights, y.stimulus_weights)
        np.testing.assert_array_equal(x.img_factors, y.img_factors)
        np.testing.assert_array_equal(x.connection_factors, y.connection_factors)
        np.testing.assert_array_equal(x.lambdas, y.lambdas)


def _transition(parent, fi, weighting="img_selectivity"):
    return _compute_trace_transition(weighting, parent.img_factors, parent.lambdas, fi)[0]


def test_false_reproduces_previous_recursion():
    """Must hold: cumulative_weights=False gives the previous trees (hand-built recursion)."""
    res = _run(cumulative_weights=False)
    layers = _layers()
    root = res.root
    assert np.all(root.stimulus_weights == 1)
    # hand-built: child weights = transition alone, factorized by trace_single_layer
    for fi, child in enumerate(root.children):
        sw = _transition(root, fi)
        np.testing.assert_allclose(child.stimulus_weights, sw)
        img_f, con_f, lams, *_ = trace_single_layer(
            layers[1]["weight"], layers[1]["input_fmap"], sw, k_max=3, k_fixed=3
        )
        np.testing.assert_allclose(child.img_factors, img_f)
        np.testing.assert_allclose(child.lambdas, lams)
        for fj, gc in enumerate(child.children):
            np.testing.assert_allclose(gc.stimulus_weights, _transition(child, fj))


def test_default_equals_false():
    """Must hold: the default call equals cumulative_weights=False."""
    _same(_run(), _run(cumulative_weights=False))


def test_default_params_record_false():
    """Must hold: BFTResult.params["cumulative_weights"] is False for a default call."""
    assert _run().params["cumulative_weights"] is False


def test_true_differs_from_false():
    """Sanity: the flag has an effect at depth 2."""
    a, b = _run(cumulative_weights=True), _run(cumulative_weights=False)
    deep_a = [n for n, d, _ in _walk(a.root) if d == 2]
    deep_b = [n for n, d, _ in _walk(b.root) if d == 2]
    assert any(
        not np.allclose(x.stimulus_weights, y.stimulus_weights) for x, y in zip(deep_a, deep_b)
    )


def test_root_level_children_identical():
    """Must hold: root-level children identical for True and False."""
    a, b = _run(cumulative_weights=True), _run(cumulative_weights=False)
    for x, y in zip(a.root.children, b.root.children):
        np.testing.assert_array_equal(x.stimulus_weights, y.stimulus_weights)
        np.testing.assert_array_equal(x.img_factors, y.img_factors)
        np.testing.assert_array_equal(x.lambdas, y.lambdas)


@pytest.mark.parametrize("weighting", ["img_selectivity", "img_factor"])
@pytest.mark.parametrize("reduce_arbor", [False, True])
def test_weights_are_product_along_path(weighting, reduce_arbor):
    """Must hold: weights at depth d equal the product of transition weights along the path."""
    res = _run(weighting=weighting, reduce_arbor=reduce_arbor, cumulative_weights=True)
    checked = 0
    for node, depth, parent in _walk(res.root):
        if parent is None:
            continue
        t = _transition(parent, node.path[-1], weighting)
        np.testing.assert_allclose(node.stimulus_weights, parent.stimulus_weights * t, atol=1e-12)
        checked += 1
    assert checked >= 6


def test_selectivity_weights_in_unit_interval_and_nonincreasing():
    """Must hold: img_selectivity cumulative weights in [0,1] and never increase along a path."""
    res = _run(cumulative_weights=True)
    for node, _, parent in _walk(res.root):
        w = node.stimulus_weights
        assert w.min() >= 0 and w.max() <= 1 + 1e-9
        if parent is not None:
            assert np.all(w <= parent.stimulus_weights + 1e-9)


def _layers_with_dead_stimuli():
    """Like _layers, but stimuli 0..9 are all-zero so they carry weight 0 from the first child on."""
    layers = _layers()
    rng = np.random.default_rng(1)
    x0 = rng.random((N, 8))
    x0[:10] = 0.0
    xs = [x0]
    for d in layers[:-1]:
        xs.append(np.maximum(xs[-1] @ d["weight"].T, 0.0))
    return [dict(d, input_fmap=x) for d, x in zip(layers, xs)]


@pytest.mark.parametrize("weighting", ["img_selectivity", "img_factor"])
def test_zero_stays_zero(weighting):
    """Must hold: a stimulus with weight 0 at a node has weight 0 at every descendant."""
    res = _run(_layers_with_dead_stimuli(), weighting=weighting, cumulative_weights=True)
    saw_zero = False
    for node, _, parent in _walk(res.root):
        if parent is not None:
            z = parent.stimulus_weights == 0
            saw_zero |= bool(z.any())
            assert np.all(node.stimulus_weights[z] == 0)
    assert saw_zero


def test_single_factor_parent_preserves_weights():
    """Must hold: below a single-factor node the child's weights equal the parent's (up to selectivity ~1)."""
    k_fixed = [3, 1, 3]
    cum = _run(k_fixed=k_fixed, cumulative_weights=True)
    old = _run(k_fixed=k_fixed, cumulative_weights=False)
    p = cum.root.children[0]
    assert len(p.lambdas) == 1
    c = p.children[0]
    mask = p.img_factors[:, 0] > 1e-6
    assert mask.sum() > 10
    np.testing.assert_allclose(c.stimulus_weights[mask], p.stimulus_weights[mask], rtol=1e-3)
    # repo rule gives ~1 where loading is nonzero, losing the conditioning
    po = old.root.children[0]
    co = po.children[0]
    np.testing.assert_allclose(co.stimulus_weights[mask], 1.0, rtol=1e-3)
    assert p.stimulus_weights[mask].std() > 1e-3  # parent weights genuinely non-constant


@pytest.mark.parametrize("cumulative", [True, False])
@pytest.mark.parametrize("reduce_arbor", [False, True])
def test_tree_shape_and_field_shapes_unaffected(cumulative, reduce_arbor):
    """Must hold: n_branches, k_max, tree shape and field shapes are unaffected."""
    res = _run(cumulative_weights=cumulative, reduce_arbor=reduce_arbor, n_branches=[2, 2, 2])
    ref = _run(cumulative_weights=not cumulative, reduce_arbor=reduce_arbor, n_branches=[2, 2, 2])
    na, nb = list(_walk(res.root)), list(_walk(ref.root))
    assert [n.path for n, _, _ in na] == [n.path for n, _, _ in nb]
    assert len(na) == 1 + 2 + 4
    for n, _, _ in na:
        K = len(n.lambdas)
        assert K <= 3
        assert len(n.children) <= 2
        assert n.stimulus_weights.shape == (N,)
        assert n.img_factors.shape == (N, K)
        assert n.connection_factors.shape[1] == K
        assert (
            n.connection_factors.shape[0] == n.weight.shape[1]
            or n.connection_factors.shape[0] == n.weight.size
        )
