"""Tests for trace(), bft() and validate_tree(), the single calling mode of BFT.

Expected values come from the documented interface (defaults, error types, which nodes are
validated), from the single-layer step trace_single_layer (tested on its own in
test_bft_reduced_arbor.py and test_bft_cumulative_weights.py), and from running the synthetic
torch models directly. The properties of cumulative_weights and reduce_arbor are covered by
those two files, which call trace().
"""

import copy
import dataclasses
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from src.analysis.recon_validation import validate_tree
from src.core.collect import collect
from src.core.trace import bft, trace, trace_single_layer
from src.types import Activations, BFTResult, LayerRecord

N = 40
N_CLASSES = 3
FAST = {"k_fixed": 2, "factorization_params": {"max_iter": 60}}
RAISES = (ValueError, TypeError, RuntimeError, NotImplementedError)


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    """One BLAS and torch thread: the arrays are tiny, thread start-up would dominate the run."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(before)


# every argument of trace() with its documented default
TRACE_DEFAULTS = {
    "k_max": 5,
    "n_branches": 2,
    "k_fixed": None,
    "stimulus_threshold": 0.0,
    "weighting": "img_selectivity",
    "cumulative_weights": False,
    "reduce_arbor": False,
    "conv_pool_method": "avg",
    "recon_threshold": None,
    "normalization": "none",
    "factorization": "nmf",
    "factorization_params": None,
    "random_state": 0,
    "verbose": 0,
}
PARAM_KEYS = set(TRACE_DEFAULTS) - {"verbose"}

VALIDATION_KEYS = {
    "loss_ratio_all",
    "loss_ratio_floored",
    "abs_ce_gap",
    "preact_r2",
    "preact_r2_weighted",
    "real_ce",
    "recon_ce",
    "n_eval",
}

_NODE_ARRAYS = (
    "weight",
    "img_factors",
    "connection_factors",
    "lambdas",
    "stimulus_weights",
    "neg_img_factors",
    "neg_connection_factors",
    "neg_lambdas",
    "attn_weights",
)
_NODE_VALUES = (
    "layer_idx",
    "layer_name",
    "layer_type",
    "path",
    "weighting",
    "stimulus_threshold",
)


# --------------------------------------------------------- hand-built inputs


def _stimuli(n, rng):
    return dict(
        images=rng.normal(size=(n, 2, 3)).astype(np.float32),
        targets=rng.integers(0, N_CLASSES, n),
        labels_raw=rng.integers(0, 10, n),
        confidences=rng.random(n).astype(np.float32),
        index=np.arange(n),
    )


def _fc_acts(seed=0, n=N):
    """Three fc records of a relu chain (signed weights, nonnegative inputs)."""
    rng = np.random.default_rng(seed)
    ws = [rng.normal(size=(6, 8)), rng.normal(size=(5, 6)), rng.normal(size=(4, 5))]
    xs = [rng.random((n, 8))]
    for w in ws[:-1]:
        xs.append(np.maximum(xs[-1] @ w.T, 0.0))
    layers = [
        LayerRecord(name=f"fc{i}", module=f"fc{i}", kind="fc", weight=w, input=x)
        for i, (w, x) in enumerate(zip(ws, xs))
    ]
    return Activations(layers=layers, **_stimuli(n, rng))


def _mixed_acts(seed=0, n=N):
    """A conv, an attention and two fc records with row-aligned random inputs."""
    rng = np.random.default_rng(seed)
    attn = rng.random((n, 4))
    attn /= attn.sum(axis=1, keepdims=True)
    layers = [
        LayerRecord(
            name="conv",
            module="conv",
            kind="conv",
            weight=rng.normal(size=(4, 2, 3, 3)).astype(np.float32),
            input=rng.random((n, 2, 5, 5)).astype(np.float32),
            geometry={"stride": (1, 1), "padding": (1, 1), "dilation": (1, 1)},
        ),
        LayerRecord(
            name="blk:V",
            module="blk",
            kind="attn",
            weight=rng.normal(size=(5, 5)).astype(np.float32),
            input=rng.normal(size=(n, 4, 5)).astype(np.float32),
            attn_weights=attn.astype(np.float32),
        ),
        LayerRecord(
            name="blk:O",
            module="blk",
            kind="fc",
            weight=rng.normal(size=(5, 5)).astype(np.float32),
            input=rng.normal(size=(n, 5)).astype(np.float32),
            token=0,
        ),
        LayerRecord(
            name="head",
            module="head",
            kind="fc",
            weight=rng.normal(size=(N_CLASSES, 5)).astype(np.float32),
            input=rng.random((n, 5)).astype(np.float32),
        ),
    ]
    return Activations(layers=layers, **_stimuli(n, rng))


def _walk(node, parent=None):
    yield node, parent
    for child in node.children:
        yield from _walk(child, node)


def _assert_array_or_none(a, b, exact, label):
    if a is None or b is None:
        assert a is None and b is None, label
    elif exact:
        np.testing.assert_array_equal(a, b, err_msg=label)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7, err_msg=label)


def _assert_same_tree(a, b, exact=True, validation=False):
    """Same shape and, per node, equal fields (the Must-hold list plus the layer labels)."""
    nodes_a, nodes_b = list(_walk(a.root)), list(_walk(b.root))
    assert len(nodes_a) == len(nodes_b)
    for (x, _), (y, _) in zip(nodes_a, nodes_b):
        for name in _NODE_VALUES:
            assert getattr(x, name) == getattr(y, name), (x.path, name)
        for name in _NODE_ARRAYS:
            _assert_array_or_none(getattr(x, name), getattr(y, name), exact, (x.path, name))
        assert len(x.children) == len(y.children)
        if validation:
            _assert_same_validation(x.recon_validation, y.recon_validation, x.path)


def _assert_same_validation(a, b, label=""):
    if a is None or b is None:
        assert a is None and b is None, label
        return
    assert a.keys() == b.keys(), label
    for key in a:
        if a[key] is None or b[key] is None:
            assert a[key] is None and b[key] is None, (label, key)
            continue
        np.testing.assert_allclose(
            float(a[key]), float(b[key]), rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=key
        )


def _assert_acts_equal(a, b):
    for name in ("images", "targets", "labels_raw", "confidences", "index"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        assert getattr(a, name).dtype == getattr(b, name).dtype
    assert len(a.layers) == len(b.layers)
    for ra, rb in zip(a.layers, b.layers):
        for f in dataclasses.fields(LayerRecord):
            va, vb = getattr(ra, f.name), getattr(rb, f.name)
            if isinstance(va, np.ndarray):
                np.testing.assert_array_equal(va, vb, err_msg=f"{ra.name}.{f.name}")
                assert va.dtype == vb.dtype
            else:
                assert va == vb, (ra.name, f.name)


def svd_factorize(X, n_components, **params):
    """Deterministic stand-in for NMF whose loadings follow the rows of X exactly."""
    X = np.asarray(X, dtype=np.float64)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    H = np.abs(vt[:n_components].T)
    W = X @ H
    lam = np.linalg.norm(W, axis=0)
    W = W / np.where(lam > 0, lam, 1.0)
    order = np.argsort(-lam)
    return W[:, order], H[:, order], lam[order]


class RecordingFactorizer:
    """Factorization callable that records the keyword arguments it is given."""

    __name__ = "recording_factorizer"

    def __init__(self):
        self.calls = []

    def __call__(self, X, n_components, **params):
        self.calls.append(dict(params))
        return svd_factorize(X, n_components)


# ------------------------------------------------------------------- trace


def test_default_call_equals_defaults_written_out():
    """Must hold: the default call equals the call with every default written out."""
    acts = _fc_acts()
    default = trace(acts)
    written = trace(acts, **TRACE_DEFAULTS)
    assert len(list(_walk(default.root))) >= 1 + 2  # the root follows two factors
    _assert_same_tree(default, written)
    assert default.params == written.params


def test_factorization_defaults_are_500_iterations_no_init_no_l1():
    """Parameters: factorization_params sits on top of max_iter=500, init=None, l1_ratio=0."""
    acts = _fc_acts()
    default = trace(acts, k_fixed=2)
    explicit = trace(
        acts, k_fixed=2, factorization_params={"max_iter": 500, "init": None, "l1_ratio": 0}
    )
    _assert_same_tree(default, explicit)
    # and the argument is not ignored: far fewer iterations give another optimum
    short = trace(acts, k_fixed=2, factorization_params={"max_iter": 1})
    assert not np.allclose(short.root.img_factors, default.root.img_factors)


def test_factorization_receives_defaults_overrides_and_seed():
    """Parameters: the factorization gets the defaults, factorization_params on top, and random_state as seed."""
    acts = _fc_acts()
    plain = RecordingFactorizer()
    trace(acts, factorization=plain, k_fixed=2, random_state=7)
    assert plain.calls
    for call in plain.calls:
        assert call["max_iter"] == 500 and call["init"] is None and call["l1_ratio"] == 0
        assert call["random_state"] == 7
    custom = RecordingFactorizer()
    trace(
        acts,
        factorization=custom,
        k_fixed=2,
        factorization_params={"max_iter": 50, "n_jobs": 1, "extra": "x"},
    )
    for call in custom.calls:
        assert call["max_iter"] == 50 and call["n_jobs"] == 1 and call["extra"] == "x"
        assert call["init"] is None and call["l1_ratio"] == 0
        assert call["random_state"] == 0


@pytest.mark.parametrize("name", ["max_iter", "init", "l1_ratio", "n_jobs"])
def test_nmf_arguments_go_through_factorization_params_only(name):
    """Design choice: max_iter, init, l1_ratio and n_jobs are set through factorization_params only."""
    value = {"max_iter": 100, "init": "random", "l1_ratio": 0.5, "n_jobs": 1}[name]
    with pytest.raises(TypeError):
        trace(_fc_acts(), **{name: value})


def test_unknown_trace_argument_raises():
    """Signature: trace takes no extra keyword arguments."""
    with pytest.raises(TypeError):
        trace(_fc_acts(), alpha_W=0.1)


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {
            "k_max": [4, 3, 2],
            "n_branches": [1, 2, 2],
            "stimulus_threshold": 0.2,
            "weighting": "img_factor",
            "cumulative_weights": True,
            "random_state": 3,
            "factorization_params": {"max_iter": 80},
        },
        {
            "k_fixed": 2,
            "reduce_arbor": True,
            "normalization": "l2_per_stimulus",
            "recon_threshold": 0.3,
            "factorization_params": {"max_iter": 80, "l1_ratio": 0.1},
        },
    ],
    ids=["default", "per-layer-lists", "reduced"],
)
def test_params_reproduce_the_tree(kw):
    """Must hold: result.params reproduces the tree: trace(acts, **result.params) gives an equal tree."""
    acts = _fc_acts()
    first = trace(acts, **kw)
    again = trace(acts, **first.params)
    _assert_same_tree(first, again)
    assert again.params == first.params


def test_params_reproduce_the_tree_for_mixed_layer_kinds():
    """Must hold: result.params reproduces the tree (conv, attn and fc records, max pooling)."""
    acts = _mixed_acts()
    first = trace(acts, conv_pool_method="max", n_branches=1, **FAST)
    assert first.params["conv_pool_method"] == "max"
    _assert_same_tree(first, trace(acts, **first.params))


def test_params_hold_every_argument_with_per_layer_lists():
    """Returns: params is every argument except acts and verbose, per-layer arguments expanded to lists."""
    acts = _fc_acts()
    res = trace(
        acts,
        k_max=4,
        n_branches=[2, 1, 2],
        k_fixed=2,
        stimulus_threshold=0.1,
        weighting="img_factor",
        cumulative_weights=True,
        reduce_arbor=True,
        conv_pool_method="max",
        recon_threshold=0.25,
        normalization="frobenius",
        factorization_params={"max_iter": 70},
        random_state=5,
        verbose=0,
    )
    assert set(res.params) == PARAM_KEYS
    assert res.params["k_max"] == [4, 4, 4]
    assert res.params["n_branches"] == [2, 1, 2]
    assert res.params["k_fixed"] == [2, 2, 2]
    assert res.params["stimulus_threshold"] == 0.1
    assert res.params["weighting"] == "img_factor"
    assert res.params["cumulative_weights"] is True
    assert res.params["reduce_arbor"] is True
    assert res.params["conv_pool_method"] == "max"
    assert res.params["recon_threshold"] == 0.25
    assert res.params["normalization"] == "frobenius"
    assert res.params["factorization"] == "nmf"
    assert res.params["factorization_params"]["max_iter"] == 70
    assert res.params["random_state"] == 5

    default = trace(acts, **FAST)
    assert set(default.params) == PARAM_KEYS
    assert default.params["k_max"] == [5, 5, 5]
    assert default.params["n_branches"] == [2, 2, 2]
    assert default.params["k_fixed"] == [2, 2, 2]
    for key in ("stimulus_threshold", "weighting", "cumulative_weights", "reduce_arbor"):
        assert default.params[key] == TRACE_DEFAULTS[key], key
    assert default.params["cumulative_weights"] is False  # the paper's rule is the default


def test_params_store_a_callable_factorization_by_name():
    """Returns: a callable factorization is stored in params by its name."""
    res = trace(_fc_acts(), factorization=svd_factorize, k_fixed=2)
    assert res.params["factorization"] == "svd_factorize"


@pytest.mark.parametrize("make", [_fc_acts, _mixed_acts], ids=["fc", "mixed"])
def test_result_carries_the_stimuli_of_acts(make):
    """Must hold: result.images, targets, confidences, labels_raw are the arrays of acts; img_factors and stimulus_weights have acts.n rows."""
    acts = make().select(np.arange(3, 3 + 31))  # 31 stimuli, not the builder's N
    res = trace(acts, **FAST)
    assert isinstance(res, BFTResult)
    assert acts.n == 31 and res.n_samples == 31
    np.testing.assert_array_equal(res.images, acts.images)
    np.testing.assert_array_equal(res.targets, acts.targets)
    np.testing.assert_array_equal(res.confidences, acts.confidences)
    np.testing.assert_array_equal(res.labels_raw, acts.labels_raw)
    nodes = list(_walk(res.root))
    assert len(nodes) > len(acts.layers)
    for node, _ in nodes:
        assert node.img_factors.shape[0] == 31
        assert node.stimulus_weights.shape == (31,)
        if node.neg_img_factors is not None:
            assert node.neg_img_factors.shape[0] == 31


@pytest.mark.parametrize("name", ["k_max", "n_branches", "k_fixed"])
@pytest.mark.parametrize("length", [1, 2, 4])
def test_per_layer_list_of_wrong_length_raises(name, length):
    """Must hold: a per-layer list of the wrong length raises ValueError."""
    with pytest.raises(ValueError):
        trace(_fc_acts(), **{name: [2] * length})


@pytest.mark.parametrize("name", ["k_max", "n_branches", "k_fixed"])
def test_per_layer_list_of_right_length_is_accepted(name):
    """Parameters: k_max, n_branches and k_fixed take one entry per record."""
    res = trace(_fc_acts(), **{name: [2, 2, 2]}, factorization_params={"max_iter": 60})
    assert res.params[name] == [2, 2, 2]


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"reduce_arbor": True},
        {"stimulus_threshold": 0.3, "normalization": "l1_per_stimulus"},
        {"conv_pool_method": "max", "weighting": "img_factor"},
    ],
    ids=["default", "reduced", "threshold-normalized", "max-pool"],
)
@pytest.mark.parametrize("make", [_fc_acts, _mixed_acts], ids=["fc", "mixed"])
def test_acts_is_not_modified(make, kw):
    """Must hold: acts is not modified."""
    acts = make()
    before = copy.deepcopy(acts)
    layers_before = list(acts.layers)
    trace(acts, n_branches=1, **FAST, **kw)
    assert all(a is b for a, b in zip(acts.layers, layers_before))
    _assert_acts_equal(acts, before)


def test_tree_follows_the_records_from_last_to_first():
    """Math: the root is record L-1 with weights 1; a child is traced on record l-1; n_branches factors are followed."""
    acts = _fc_acts()
    res = trace(
        acts, k_fixed=[2, 3, 4], n_branches=[9, 1, 2], factorization_params={"max_iter": 60}
    )
    root = res.root
    assert root.layer_idx == 2 and root.path == ()
    np.testing.assert_array_equal(root.stimulus_weights, np.ones(acts.n))
    nodes = list(_walk(root))
    assert [n.layer_idx for n, _ in nodes] == [2, 1, 0, 1, 0]
    assert [n.path for n, _ in nodes] == [(), (0,), (0, 0), (1,), (1, 0)]
    for node, parent in nodes:
        rec = acts.layers[node.layer_idx]
        assert node.layer_name == rec.name and node.layer_type == rec.kind
        np.testing.assert_array_equal(node.weight, rec.weight)
        assert len(node.lambdas) == [2, 3, 4][node.layer_idx]
        assert node.img_factors.shape == (acts.n, len(node.lambdas))
        assert node.connection_factors.shape == (rec.weight.size, len(node.lambdas))
        assert np.all(np.diff(node.lambdas) <= 0)
        if parent is not None:
            assert node.layer_idx == parent.layer_idx - 1
            assert node.path[:-1] == parent.path
        if node.layer_idx == 0:
            assert node.children == []
    assert res.nodes()[0] is root


def test_node_labels_are_the_record_names():
    """Design choice: BFTNode.layer_name is the record's name, '<name>:V' and '<name>:O' for attention; attn nodes carry the attention row."""
    acts = _mixed_acts()
    res = trace(acts, n_branches=1, **FAST)
    nodes = [n for n, _ in _walk(res.root)]
    assert [n.layer_name for n in nodes] == ["head", "blk:O", "blk:V", "conv"]
    assert [n.layer_type for n in nodes] == ["fc", "fc", "attn", "conv"]
    np.testing.assert_array_equal(nodes[2].attn_weights, acts.layers[1].attn_weights)
    assert nodes[0].attn_weights is None and nodes[3].attn_weights is None
    assert nodes[3].connection_factors.shape[0] == acts.layers[0].weight.size


@pytest.mark.parametrize("reduce_arbor", [False, True])
def test_every_node_is_the_single_layer_step_on_its_record(reduce_arbor):
    """Math: each node is the single-layer factorization of its record (kind, attention row, pooling) under the node's stimulus weights."""
    acts = _mixed_acts()
    res = trace(
        acts,
        k_fixed=2,
        n_branches=[1, 1, 2, 2],
        conv_pool_method="max",
        stimulus_threshold=0.1,
        reduce_arbor=reduce_arbor,
        random_state=3,
        factorization_params={"max_iter": 60},
    )
    nodes = list(_walk(res.root))
    assert len(nodes) == 1 + 2 + 4 + 4
    for node, _ in nodes:
        rec = acts.layers[node.layer_idx]
        img_f, con_f, lams, _, neg_img_f, neg_con_f, neg_lams = trace_single_layer(
            rec.weight,
            rec.input,
            node.stimulus_weights,
            k_max=5,
            k_fixed=2,
            stimulus_threshold=0.1,
            random_state=3,
            max_iter=60,
            layer_type=rec.kind,
            conv_pool_method="max",
            attn_weights=rec.attn_weights,
            reduce_arbor=reduce_arbor,
        )
        label = (node.layer_name, node.path)
        _assert_array_or_none(node.img_factors, img_f, False, label)
        _assert_array_or_none(node.connection_factors, con_f, False, label)
        _assert_array_or_none(node.lambdas, lams, False, label)
        _assert_array_or_none(node.neg_img_factors, neg_img_f, False, label)
        _assert_array_or_none(node.neg_connection_factors, neg_con_f, False, label)
        _assert_array_or_none(node.neg_lambdas, neg_lams, False, label)


@pytest.mark.parametrize("make", [_fc_acts, _mixed_acts], ids=["fc", "mixed"])
def test_rows_of_the_tree_follow_the_rows_of_acts(make):
    """Returns: row n of every node's img_factors is stimulus n (permuting acts permutes the rows, nothing else)."""
    acts = make()
    perm = np.random.default_rng(5).permutation(acts.n)
    kw = dict(factorization=svd_factorize, k_fixed=2, n_branches=2)
    ref = trace(acts, **kw)
    out = trace(acts.select(perm), **kw)
    nodes_ref, nodes_out = list(_walk(ref.root)), list(_walk(out.root))
    assert len(nodes_ref) == len(nodes_out) > 3
    for (a, _), (b, _) in zip(nodes_ref, nodes_out):
        assert a.path == b.path and a.layer_name == b.layer_name
        scale = np.abs(a.img_factors).max()
        np.testing.assert_allclose(b.img_factors, a.img_factors[perm], atol=1e-5 * scale)
        np.testing.assert_allclose(b.stimulus_weights, a.stimulus_weights[perm], atol=1e-5)
        np.testing.assert_allclose(b.lambdas, a.lambdas, rtol=1e-4)
        np.testing.assert_allclose(
            b.connection_factors,
            a.connection_factors,
            atol=1e-4 * np.abs(a.connection_factors).max(),
        )
    # a non-root node has genuinely stimulus-dependent weights, so the check is not vacuous
    assert nodes_ref[1][0].stimulus_weights.std() > 1e-3


def test_new_result_fields_default_to_none():
    """Design choice: BFTResult.params and labels_raw default to None, so older trees still load."""
    res = trace(_fc_acts(), n_branches=1, **FAST)
    old = BFTResult(
        root=res.root, images=res.images, targets=res.targets, confidences=res.confidences
    )
    assert old.params is None and old.labels_raw is None


def test_trace_does_no_validation():
    """Design choice: no validation inside the trace; recon_validation stays None."""
    res = trace(_fc_acts(), **FAST)
    assert all(node.recon_validation is None for node, _ in _walk(res.root))
    assert res.validation_summary() is None


# ----------------------------------------------------- models for bft()


class MLP(nn.Module):
    """Three Linear layers with relu between them; returns raw logits."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 16)
        self.fc2 = nn.Linear(16, 12)
        self.fc3 = nn.Linear(12, N_CLASSES)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


class ConvNet(nn.Module):
    """One conv and two Linear layers on 2x6x6 inputs."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 3, 3, padding=1)
        self.fc1 = nn.Linear(3 * 6 * 6, 10)
        self.fc2 = nn.Linear(10, N_CLASSES)

    def forward(self, x):
        h = torch.relu(self.conv1(x)).flatten(1)
        return self.fc2(torch.relu(self.fc1(h)))


class TokenNet(nn.Module):
    """Self-attention on (B, T, d) tokens, a token-wise feed-forward pair, a head on row 0."""

    def __init__(self, d=8, heads=2):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn1 = nn.Linear(d, 12)
        self.ffn2 = nn.Linear(12, d)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        h = x + a
        h = h + self.ffn2(torch.relu(self.ffn1(h)))
        return self.head(h[:, 0])


class ParallelNet(nn.Module):
    """stem -> (branch_a + branch_b) -> head: not a chain."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(6, 8)
        self.branch_a = nn.Linear(8, 5)
        self.branch_b = nn.Linear(8, 5)
        self.head = nn.Linear(5, N_CLASSES)

    def forward(self, x):
        h = torch.relu(self.stem(x))
        return self.head(torch.relu(self.branch_a(h) + self.branch_b(h)))


def _setup(cls, shape, seed=0, n=N, n_wrong=8):
    """A model and a list loader whose labels are the model's predictions, except n_wrong rows."""
    torch.manual_seed(seed)
    model = cls().eval()
    gen = torch.Generator().manual_seed(seed + 1)
    x = torch.randn((n, *shape), generator=gen)
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    wrong = torch.zeros(n, dtype=torch.bool)
    wrong[torch.randperm(n, generator=gen)[:n_wrong]] = True
    y = torch.where(wrong, (pred + 1) % N_CLASSES, pred)
    loader = [(x[i : i + 16], y[i : i + 16]) for i in range(0, n, 16)]
    return model, loader, x, y


def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def _assert_state_equal(model, state):
    now = model.state_dict()
    assert now.keys() == state.keys()
    for key, value in state.items():
        assert torch.equal(now[key], value), key


def _n_hooks(model):
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )


def _mean_ce(model, images, targets):
    """Reference: mean cross-entropy of the (logit) model on the given stimuli."""
    with torch.no_grad():
        logits = model(torch.as_tensor(images))
    return float(F.cross_entropy(logits, torch.as_tensor(targets).long()))


# --------------------------------------------------------------------- bft


@pytest.mark.parametrize(
    "cls,shape,collect_kw,trace_kw",
    [
        (MLP, (6,), {}, {}),
        (
            MLP,
            (6,),
            {"only_correct": False, "layers": ["fc2", "fc3"]},
            {"n_branches": [1, 2], "weighting": "img_factor", "random_state": 2},
        ),
        (ConvNet, (2, 6, 6), {}, {"conv_pool_method": "max", "reduce_arbor": True}),
        (TokenNet, (4, 8), {"token": 2}, {"n_branches": 1}),
    ],
    ids=["mlp", "mlp-layers-all-stimuli", "conv", "tokens-token2"],
)
def test_bft_equals_collect_then_trace(cls, shape, collect_kw, trace_kw):
    """Must hold: bft(model, loader, **kw) equals trace(collect(model, loader, ...), ...)."""
    model, loader, _, _ = _setup(cls, shape)
    trace_kw = {**FAST, **trace_kw}
    res = bft(model, loader, **collect_kw, **trace_kw)
    acts = collect(model, loader, **collect_kw)
    ref = trace(acts, **trace_kw)
    _assert_same_tree(res, ref)
    np.testing.assert_array_equal(res.images, acts.images)
    np.testing.assert_array_equal(res.targets, acts.targets)
    np.testing.assert_array_equal(res.labels_raw, acts.labels_raw)
    np.testing.assert_array_equal(res.confidences, acts.confidences)
    assert res.params == ref.params
    assert all(node.recon_validation is None for node, _ in _walk(res.root))
    assert [n.layer_name for n in res.nodes()][0] == acts.layers[-1].name


def test_bft_passes_label_transform_to_collect():
    """Must hold: bft equals trace(collect(...)) also for label_transform (targets transformed, raw labels kept)."""
    model, loader, _, y = _setup(MLP, (6,))
    raw_loader = [(xb, yb + N_CLASSES) for xb, yb in loader]

    def to_target(labels):
        return labels - N_CLASSES

    res = bft(model, raw_loader, label_transform=to_target, **FAST)
    ref = trace(collect(model, raw_loader, label_transform=to_target), **FAST)
    _assert_same_tree(res, ref)
    assert res.n_samples == N - 8
    np.testing.assert_array_equal(res.labels_raw, res.targets + N_CLASSES)
    assert set(res.targets) <= set(range(N_CLASSES))


def test_bft_keeps_only_correct_stimuli_by_default():
    """Parameters: only_correct is passed to collect; by default the tree holds the correctly classified stimuli."""
    model, loader, x, y = _setup(MLP, (6,))
    res = bft(model, loader, **FAST)
    with torch.no_grad():
        correct = (model(x).argmax(dim=1) == y).numpy()
    assert res.n_samples == correct.sum() == N - 8
    np.testing.assert_array_equal(res.images, x.numpy()[correct])
    everything = bft(model, loader, only_correct=False, **FAST)
    assert everything.n_samples == N


@pytest.mark.parametrize("validate_kw", [{}, {"validate_top_m": 6, "validate_sw_floor": 0.2}])
def test_bft_validate_equals_validate_tree_afterwards(validate_kw):
    """Must hold: with validate=True, bft equals trace(collect(...)) followed by validate_tree (top_m, sw_floor passed on)."""
    model, loader, _, _ = _setup(MLP, (6,))
    res = bft(model, loader, validate=True, **validate_kw, **FAST)
    acts = collect(model, loader)
    ref = trace(acts, **FAST)
    validate_tree(
        ref,
        model,
        acts,
        top_m=validate_kw.get("validate_top_m"),
        sw_floor=validate_kw.get("validate_sw_floor", 0.5),
    )
    _assert_same_tree(res, ref, validation=True)
    assert res.root.recon_validation is not None
    assert res.validation_summary() is not None


def test_bft_validation_arguments_reach_validate_tree():
    """Parameters: validate_top_m and validate_sw_floor are top_m and sw_floor of validate_tree (they change n_eval)."""
    model, loader, _, _ = _setup(MLP, (6,))
    loose = bft(model, loader, validate=True, validate_sw_floor=0.0, **FAST)
    capped = bft(model, loader, validate=True, validate_sw_floor=0.0, validate_top_m=5, **FAST)
    n = loose.n_samples
    for node in loose.nodes()[1:]:
        assert node.recon_validation["n_eval"] == n
    for node in capped.nodes()[1:]:
        assert node.recon_validation["n_eval"] == 5


@pytest.mark.parametrize("kind", ["layer_dicts", "activations", "none"])
def test_bft_first_argument_must_be_a_module(kind):
    """Must hold: a first argument that is not an nn.Module raises TypeError whose message names collect and trace."""
    acts = _fc_acts()
    first = {
        "layer_dicts": [
            {"type": "fc", "weight": rec.weight, "input_fmap": rec.input} for rec in acts.layers
        ],
        "activations": acts,
        "none": None,
    }[kind]
    with pytest.raises(TypeError) as err:
        bft(first, [], k_fixed=2)
    assert "collect" in str(err.value) and "trace" in str(err.value)


@pytest.mark.parametrize(
    "kw", [{"max_iter": 100}, {"n_jobs": 1}, {"not_an_argument": 1}, {"store_outputs": True}]
)
def test_bft_unknown_keyword_raises_type_error(kw):
    """Must hold: an unknown keyword argument raises TypeError (also the NMF arguments removed from the signature)."""
    model, loader, _, _ = _setup(MLP, (6,))
    with pytest.raises(TypeError):
        bft(model, loader, **kw)
    assert _n_hooks(model) == 0


def test_bft_keeps_the_chain_check_on():
    """Design choice: the chain check of collect stays on (parallel branches raise, naming the pair)."""
    model, loader, _, _ = _setup(ParallelNet, (6,))
    with pytest.raises(RAISES) as err:
        bft(model, loader, **FAST)
    assert "branch_a" in str(err.value) and "branch_b" in str(err.value)


def test_bft_leaves_the_model_unchanged():
    """collect/validate_tree Must hold through bft: parameters, training flag, hooks and forward are unchanged."""
    model, loader, x, _ = _setup(MLP, (6,))
    model.train()
    state = _state(model)
    with torch.no_grad():
        before = model(x).clone()
    bft(model, loader, validate=True, **FAST)
    _assert_state_equal(model, state)
    assert model.training and _n_hooks(model) == 0
    with torch.no_grad():
        assert torch.equal(model(x), before)


# ----------------------------------------------------------- validate_tree


def _traced(cls, shape, **trace_kw):
    model, loader, x, y = _setup(cls, shape)
    acts = collect(model, loader)
    return model, acts, trace(acts, **{**FAST, **trace_kw})


def test_validate_tree_sets_a_result_on_every_fc_node():
    """Returns: the same result object, recon_validation a dict holding the eight keys on every fc node."""
    model, acts, res = _traced(MLP, (6,))
    out = validate_tree(res, model, acts)
    assert out is res
    nodes = res.nodes()
    assert len(nodes) == 1 + 2 + 4
    for node in nodes:
        assert isinstance(node.recon_validation, dict)
        assert VALIDATION_KEYS <= set(node.recon_validation)
        assert np.isfinite(node.recon_validation["real_ce"])
        assert np.isfinite(node.recon_validation["recon_ce"])
        assert node.recon_validation["n_eval"] >= 1


@pytest.mark.xfail(
    reason="recon_validation carries a ninth key 'sw_floor' that the Returns section of "
    "validate_node_reconstruction does not name",
    strict=True,
)
def test_validate_tree_result_has_exactly_the_documented_keys():
    """Returns: the dict is loss_ratio_all, loss_ratio_floored, abs_ce_gap, preact_r2, preact_r2_weighted, real_ce, recon_ce, n_eval."""
    model, acts, res = _traced(MLP, (6,), n_branches=1)
    validate_tree(res, model, acts)
    for node in res.nodes():
        assert set(node.recon_validation) == VALIDATION_KEYS


def test_validate_tree_root_real_loss_is_the_models_loss():
    """Math: at the root all stimuli are evaluated; real_ce is the model's cross-entropy, the ratio and gap follow from the two losses."""
    model, acts, res = _traced(MLP, (6,))
    validate_tree(res, model, acts)
    root = res.root.recon_validation
    assert root["n_eval"] == acts.n
    np.testing.assert_allclose(
        root["real_ce"], _mean_ce(model, acts.images, acts.targets), rtol=1e-4
    )
    for node in res.nodes():
        val = node.recon_validation
        np.testing.assert_allclose(
            val["loss_ratio_all"], val["recon_ce"] / val["real_ce"], rtol=1e-5
        )
        # whether the gap is signed is not documented; its size is fixed either way
        np.testing.assert_allclose(
            abs(val["abs_ce_gap"]), abs(val["recon_ce"] - val["real_ce"]), rtol=1e-5, atol=1e-8
        )
        assert val["preact_r2"] <= 1 + 1e-6


@pytest.mark.parametrize("sw_floor,top_m", [(0.5, None), (0.2, None), (0.2, 4), (0.0, 7)])
def test_validate_tree_evaluates_the_stimuli_routed_into_a_node(sw_floor, top_m):
    """Parameters: non-root nodes are evaluated on stimuli with incoming weight >= sw_floor, at most top_m; real_ce is the model's loss on them."""
    model, acts, res = _traced(MLP, (6,))
    for rec in acts.layers:
        assert rec.input.any(axis=1).all()  # every stimulus is active at every layer
    validate_tree(res, model, acts, sw_floor=sw_floor, top_m=top_m)
    checked = 0
    for node in res.nodes()[1:]:
        routed = np.flatnonzero(node.stimulus_weights >= sw_floor)
        if len(routed) == 0:
            continue
        expected = len(routed) if top_m is None else min(top_m, len(routed))
        assert node.recon_validation["n_eval"] == expected, node.path
        if top_m is None:
            np.testing.assert_allclose(
                node.recon_validation["real_ce"],
                _mean_ce(model, acts.images[routed], acts.targets[routed]),
                rtol=1e-4,
                atol=1e-7,
            )
        checked += 1
    assert checked >= 2
    assert res.root.recon_validation["n_eval"] == acts.n  # the root ignores floor and cap


def test_validate_tree_conv_nodes_get_none():
    """Must hold: nodes of kind conv get None (fc nodes of the same tree are validated)."""
    model, acts, res = _traced(ConvNet, (2, 6, 6), n_branches=1)
    validate_tree(res, model, acts)
    by_name = {node.layer_name: node for node in res.nodes()}
    assert set(by_name) == {"conv1", "fc1", "fc2"}
    assert by_name["conv1"].layer_type == "conv"
    assert by_name["conv1"].recon_validation is None
    assert VALIDATION_KEYS <= set(by_name["fc1"].recon_validation)
    assert VALIDATION_KEYS <= set(by_name["fc2"].recon_validation)


def test_validate_tree_attention_and_token_nodes_get_none():
    """Must hold: nodes of kind attn and nodes with a token record get None; the (B, n_in) head is validated."""
    model, acts, res = _traced(TokenNet, (4, 8), n_branches=1)
    validate_tree(res, model, acts)
    records = {rec.name: rec for rec in acts.layers}
    assert records["attn:V"].kind == "attn"
    assert records["ffn1"].token == 0 and records["ffn2"].token == 0
    assert records["head"].token is None
    seen = set()
    for node in res.nodes():
        rec = records[node.layer_name]
        seen.add(node.layer_name)
        if rec.kind != "fc" or rec.token is not None:
            assert node.recon_validation is None, node.layer_name
    assert seen == set(records)
    assert VALIDATION_KEYS <= set(res.root.recon_validation)
    for name in ("attn:V", "ffn1", "ffn2"):
        (node,) = [n for n in res.nodes() if n.layer_name == name]
        assert node.recon_validation is None


def test_validate_tree_attention_output_projection_gets_none():
    """Design choice: the '<name>:O' node is not a (B, n_out) module output that can be replaced, so it gets None."""
    model, acts, res = _traced(TokenNet, (4, 8), n_branches=1)
    validate_tree(res, model, acts)
    (node,) = [n for n in res.nodes() if n.layer_name == "attn:O"]
    assert node.recon_validation is None


def test_validate_tree_module_not_found_gets_none():
    """Must hold: nodes whose module is not found in the model get None."""
    model, acts, res = _traced(MLP, (6,))
    layers = [
        dataclasses.replace(rec, module="not.in.model") if rec.name == "fc2" else rec
        for rec in acts.layers
    ]
    renamed = dataclasses.replace(acts, layers=layers)
    validate_tree(res, model, renamed)
    for node in res.nodes():
        if node.layer_name == "fc2":
            assert node.recon_validation is None
        else:
            assert VALIDATION_KEYS <= set(node.recon_validation)
    assert sum(node.layer_name == "fc2" for node in res.nodes()) == 2


def test_validate_tree_overwrites_a_stale_result_with_none():
    """Returns: recon_validation is set on every node, so a node that cannot be validated ends as None."""
    model, acts, res = _traced(ConvNet, (2, 6, 6), n_branches=1)
    for node in res.nodes():
        node.recon_validation = {"stale": 1.0}
    validate_tree(res, model, acts)
    for node in res.nodes():
        assert node.recon_validation is None or VALIDATION_KEYS <= set(node.recon_validation)


@pytest.mark.parametrize("n_rows", [N - 8 - 1, 5])
def test_validate_tree_wrong_number_of_stimuli_raises(n_rows):
    """Must hold: acts.n different from the tree's number of stimuli raises ValueError."""
    model, acts, res = _traced(MLP, (6,))
    assert acts.n == N - 8
    with pytest.raises(ValueError):
        validate_tree(res, model, acts.select(np.arange(n_rows)))
    assert all(node.recon_validation is None for node in res.nodes())


@pytest.mark.parametrize("training", [True, False])
def test_validate_tree_leaves_the_model_unchanged(training):
    """Must hold: the model's parameters and training flag are unchanged afterwards (and no hook stays behind)."""
    model, acts, res = _traced(MLP, (6,))
    model.train(training)
    state = _state(model)
    x = torch.from_numpy(acts.images)
    with torch.no_grad():
        before = model(x).clone()
    validate_tree(res, model, acts)
    _assert_state_equal(model, state)
    assert model.training is training
    assert all(m.training is training for m in model.modules())
    assert _n_hooks(model) == 0
    with torch.no_grad():
        assert torch.equal(model(x), before)


@pytest.mark.parametrize("cls,shape", [(MLP, (6,)), (TokenNet, (4, 8))])
def test_validate_tree_modifies_only_recon_validation(cls, shape):
    """Must hold: no node field other than recon_validation is modified."""
    model, acts, res = _traced(cls, shape)
    before = copy.deepcopy(res)
    acts_before = copy.deepcopy(acts)
    validate_tree(res, model, acts)
    _assert_same_tree(res, before)
    np.testing.assert_array_equal(res.images, before.images)
    np.testing.assert_array_equal(res.targets, before.targets)
    np.testing.assert_array_equal(res.confidences, before.confidences)
    np.testing.assert_array_equal(res.labels_raw, before.labels_raw)
    assert res.params == before.params
    _assert_acts_equal(acts, acts_before)
    assert any(node.recon_validation is not None for node in res.nodes())


def test_validate_tree_warns_for_a_normalized_tree():
    """Design choice: the warning for a tree built with normalization other than 'none' is kept, read from result.params."""
    model, acts, res = _traced(MLP, (6,), normalization="l2_per_stimulus", n_branches=1)
    assert res.params["normalization"] == "l2_per_stimulus"
    with pytest.warns(Warning, match="normalization"):
        validate_tree(res, model, acts)
    assert res.root.recon_validation is not None

    model, acts, plain = _traced(MLP, (6,), n_branches=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_tree(plain, model, acts)
    assert not [w for w in caught if "normalization" in str(w.message)]
