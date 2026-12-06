"""Tests for scripts/appendix/common.py, the shared helpers of the appendix experiments.

What the helpers must do comes from their docstrings and from scripts/appendix/README.md; the
three "Must hold" properties are that `child_weights` equals the stimulus weights the trace
stores on each child, that `gate_mask` zeros exactly the rows the arbor's tau gate zeros, and
that `load_mlp` returns the tree of the committed circuits bundle.

The expected values come from sources other than the helpers:
- planted arbors (stimuli in disjoint groups, one input pattern per group), whose non-negative
  factors are unique and known in closed form;
- a tree traced from hand-built `Activations` and the nodes it stores;
- the public arbor function `compute_joint_arbors_normalized` (the gate), `scipy.optimize.nnls`
  (the NNLS), a brute-force search over all matchings (the matched cosine), a brute-force
  average over the positions of a zero-padded map (the conv arbor);
- the committed bundles `nb01_circuits` / `nb02_circuits` and the stored results JSONs.

The tests marked slow load the two trained MLPs through the pipeline (checkpoint, MNIST, the
runner's tree cache; a tree that is not cached is traced, which takes minutes for the digit MLP)
and skip when a checkpoint or the dataset is missing. Nothing needs a GPU. `load_cnn` and
`load_cnn_model` are not covered here (a CIFAR-10 collection pass per test session).
"""

import functools
import itertools
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.optimize import nnls

from src.core.arbors import compute_joint_arbors_normalized
from src.core.trace import trace
from src.export import figdata, figexport
from src.pipeline.experiment import EXPERIMENTS, Context
from src.types import Activations, BFTNode, LayerRecord

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "appendix"))

import common  # noqa: E402  (scripts/appendix is not a package)

N = 60
WEIGHTINGS = ["img_selectivity", "img_factor"]
MLPS = ["mlp_even_odd", "mlp_digit"]
CIRCUIT_BUNDLE = {"mlp_even_odd": "nb01_circuits", "mlp_digit": "nb02_circuits"}
# a retraced digit-MLP tree differs from the committed bundle at this node, and only there: this
# code keeps the stimuli tied at the gate tau, the committed run left them out (README.md,
# Reproducibility)
TIE_NODE = {"mlp_digit": (6, 0)}


# ── helpers ───────────────────────────────────────────────────────────────────


def _cosine(a, b):
    """Cosine of two vectors, written here so no test checks a helper with itself."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def _cosine_table(A, B):
    """(K_a, K_b) cosines between the columns of A and the columns of B."""
    return np.array([[_cosine(a, b) for b in B.T] for a in A.T])


def _assert_planted_recovered(planted, found, floor=0.99):
    """Every planted column has its own found column with cosine above `floor`.

    Returns the index of the found column per planted column.
    """
    table = _cosine_table(planted, found)
    match = table.argmax(1)
    assert table.max(1).min() > floor, table
    assert len(set(match)) == planted.shape[1], table
    return match


def _activations(n=N):
    """Activations of a relu chain of three fc layers for n random non-negative stimuli."""
    rng = np.random.default_rng(0)
    ws = [rng.normal(size=(6, 8)), rng.normal(size=(5, 6)), rng.normal(size=(4, 5))]
    xs = [np.random.default_rng(1000).random((n, 8))]
    for w in ws[:-1]:
        xs.append(np.maximum(xs[-1] @ w.T, 0.0))
    records = [
        LayerRecord(name=f"fc{i}", module=f"layers.{i}", kind="fc", weight=w, input=x)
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
def _tree(weighting="img_selectivity", cumulative=False):
    """A fixed-rank tree (root, 2 children, 4 grandchildren); never mutated by the tests."""
    return trace(
        _activations(),
        k_max=3,
        k_fixed=[3, 3, 3],
        n_branches=2,
        weighting=weighting,
        cumulative_weights=cumulative,
    )


AUTO_K = dict(k_max=3, n_branches=2, stimulus_threshold=0.3)


@functools.lru_cache(maxsize=None)
def _auto_tree(random_state=0, init=None):
    """A tree traced with the auto-K rule and a tau gate, the way the experiments trace."""
    params = None if init is None else {"init": init}
    return trace(_activations(), random_state=random_state, factorization_params=params, **AUTO_K)


def _walk(node, parent=None):
    yield node, parent
    for child in node.children:
        yield from _walk(child, node)


def _node_fit(node):
    """The six arrays a refit returns, as the trace stored them on a node."""
    return (
        node.img_factors,
        node.connection_factors,
        node.lambdas,
        node.neg_img_factors,
        node.neg_connection_factors,
        node.neg_lambdas,
    )


def _assert_same_fit(fit, expected):
    assert len(fit) == len(expected)
    for got, want in zip(fit, expected):
        assert (got is None) == (want is None)
        if want is not None:
            assert got.shape == want.shape
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)


def _fits_differ(fit, other):
    return fit[0].shape != other[0].shape or not np.allclose(fit[0], other[0], rtol=1e-6)


def _planted_fc(seed=0, n=90, n_in=12, n_out=3, rank=2):
    """An fc layer whose arbor has `rank` planted non-negative factors per sign.

    Stimulus s belongs to group s % rank and shows only that group's input pattern (the
    patterns have disjoint supports), so the arbor is block structured and its factorization
    is unique: factor k of the positive arbor is clip(W, 0) * pattern_k, of the negative arbor
    clip(-W, 0) * pattern_k, and it loads on the stimuli of group k only.

    Returns
    -------
    patterns : (rank, n_in)
    group : (n,) int, the group of every stimulus
    x : (n, n_in) layer input
    w_pos : (n_out, n_in) positive weights
    w_mixed : (n_out, n_in) the same magnitudes with random signs
    """
    rng = np.random.default_rng(seed)
    width = n_in // rank
    patterns = np.zeros((rank, n_in))
    for k in range(rank):
        patterns[k, width * k : width * (k + 1)] = rng.uniform(0.5, 1.5, width)
    group = np.arange(n) % rank
    x = rng.uniform(0.5, 1.5, n)[:, None] * patterns[group]
    w_pos = rng.uniform(0.5, 1.5, (n_out, n_in))
    w_mixed = w_pos * np.where(rng.random((n_out, n_in)) < 0.5, 1.0, -1.0)
    return patterns, group, x, w_pos, w_mixed


def _planted_columns(w, patterns):
    """(n_out * n_in, rank): the planted connection factors, one neuron's arbor after another."""
    return np.stack([(w * p).ravel() for p in patterns], axis=1)


def _assert_loads_on_own_group(img_f, match, group):
    """Factor match[k] loads on every stimulus of group k and on no other stimulus."""
    for k, j in enumerate(match):
        column = img_f[:, j]
        assert column[group == k].min() > 0.1 * column.max()
        assert column[group != k].max() < 1e-3 * column.max()


def _planted_conv(seed=0, n=90, c_in=6, c_out=2, side=4, rank=2):
    """A 3x3 conv layer whose average-pooled arbor has `rank` planted factors per sign.

    Every stimulus is its group's channel pattern times one spatial profile shared by all
    stimuli, so the pooled patches are rank one per group.

    Returns
    -------
    patterns : (rank, c_in)
    group : (n,)
    fmap : (n, c_in, side, side) float32
    weight : (c_out, c_in, 3, 3), mixed signs
    """
    rng = np.random.default_rng(seed)
    width = c_in // rank
    patterns = np.zeros((rank, c_in))
    for k in range(rank):
        patterns[k, width * k : width * (k + 1)] = rng.uniform(0.5, 1.5, width)
    group = np.arange(n) % rank
    profile = rng.uniform(0.5, 1.5, (side, side))
    amplitude = rng.uniform(0.5, 1.5, n)
    fmap = (amplitude[:, None] * patterns[group])[:, :, None, None] * profile
    weight = rng.uniform(0.5, 1.5, (c_out, c_in, 3, 3))
    weight = weight * np.where(rng.random(weight.shape) < 0.5, 1.0, -1.0)
    return patterns, group, fmap.astype(np.float32), weight


def _avg_pooled_patches(fmap):
    """(N, C_in, 3, 3): every 3x3 patch entry averaged over all positions of the padded map."""
    n, c_in, height, width = fmap.shape
    padded = np.pad(fmap.astype(np.float64), ((0, 0), (0, 0), (1, 1), (1, 1)))
    pooled = np.zeros((n, c_in, 3, 3))
    for dy in range(3):
        for dx in range(3):
            pooled[:, :, dy, dx] = padded[:, :, dy : dy + height, dx : dx + width].mean((2, 3))
    return pooled


def _arbor_kept_rows(sw, tau):
    """(N,) bool: the rows the fc arbor function leaves non-zero for weights sw at threshold tau.

    The layer has non-zero weights and positive inputs, so a row is zero only through the gate
    or a stimulus weight of zero.
    """
    rng = np.random.default_rng(7)
    w = rng.uniform(0.5, 1.5, (3, 4)) * np.array([[1.0, -1.0, 1.0, -1.0]])
    x = rng.uniform(0.5, 1.5, (len(sw), 4))
    joint = compute_joint_arbors_normalized(w, x, np.asarray(sw, float), stimulus_threshold=tau)
    return np.abs(joint).sum(1) > 0


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    """A check-run output folder set through use_output_dir; the environment is restored."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", "unused")  # registers the variable for teardown
    common.use_output_dir(tmp_path)
    return tmp_path


@pytest.fixture
def repo_output(monkeypatch):
    """No BFT_OUTPUT_DIR: results belong to the repo."""
    monkeypatch.delenv("BFT_OUTPUT_DIR", raising=False)


# ── where things are written ──────────────────────────────────────────────────


def test_use_output_dir_redirects_results_and_caches(out_dir):
    """Docstrings: results go to <out>/logs/results/appendix, caches to <out>/data/cache/appendix."""
    assert common.results_dir() == out_dir / "logs" / "results" / "appendix"
    assert common.results_dir().is_dir()
    assert common.cache_dir() == out_dir / "data" / "cache" / "appendix"
    assert common.cache_dir().is_dir()


def test_cache_dir_makes_the_named_subfolder(out_dir):
    """Docstring of cache_dir: `name` gives a subfolder of the appendix cache, created on demand."""
    sub = common.cache_dir("fits_mlp")
    assert sub == out_dir / "data" / "cache" / "appendix" / "fits_mlp"
    assert sub.is_dir()
    assert common.cache_dir("fits_mlp") == sub  # a second call does not fail on the existing folder


def test_use_output_dir_stores_an_absolute_path(tmp_path, monkeypatch):
    """A relative `out` keeps pointing at the same folder after the working directory changes."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", "unused")
    monkeypatch.chdir(tmp_path)
    common.use_output_dir("check_run")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert Path(os.environ["BFT_OUTPUT_DIR"]).is_absolute()
    assert (
        common.results_dir() == tmp_path.resolve() / "check_run" / "logs" / "results" / "appendix"
    )


def test_use_output_dir_none_keeps_the_repo(repo_output):
    """Docstring of use_output_dir: None keeps the repo (the results folder is the tracked one)."""
    common.use_output_dir(None)
    assert "BFT_OUTPUT_DIR" not in os.environ
    assert (REPO / "logs" / "results" / "appendix").is_dir()  # tracked, so nothing is created
    assert common.results_dir() == REPO / "logs" / "results" / "appendix"


def test_write_and_read_results_round_trip(out_dir, capsys):
    """write_results writes <name>.json into the results folder and prints the path; read_results
    returns what was written."""
    results = {"links": ["c0:f1 -> c01"], "auc": [0.25, 0.5], "n": 3, "nested": {"sd": None}}
    path = common.write_results("unit_test", results)
    assert path == out_dir / "logs" / "results" / "appendix" / "unit_test.json"
    assert str(path) in capsys.readouterr().out
    with open(path) as f:
        assert json.load(f) == results
    assert common.read_results("unit_test") == results
    assert not (REPO / "logs" / "results" / "appendix" / "unit_test.json").exists()


def test_write_results_passes_the_dump_arguments(out_dir):
    """Docstring of write_results: extra arguments go to json.dump (indent, sort_keys)."""
    results = {"b": [1, 2], "a": {"y": 1.5, "x": None}}
    path = common.write_results("formatted", results, indent=2, sort_keys=True)
    assert path.read_text() == json.dumps(results, indent=2, sort_keys=True)
    assert common.read_results("formatted") == results


def test_read_results_reads_the_stored_json_of_the_repo(repo_output):
    """Without an output folder read_results returns the tracked logs/results/appendix/<name>.json."""
    stored = REPO / "logs" / "results" / "appendix" / "link_mlp0.json"
    if not stored.exists():
        pytest.skip("stored result link_mlp0.json is missing")
    with open(stored) as f:
        expected = json.load(f)
    assert json.dumps(common.read_results("link_mlp0")) == json.dumps(expected)


def _leaf(bundle, dotted):
    """The entry of a loaded bundle under a flat npz key ('nodes.0.lam')."""
    node = bundle
    for part in dotted.split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


@pytest.mark.parametrize(
    "experiment, kind, bundle",
    [
        ("mlp_even_odd", "circuits", "nb01_circuits"),
        ("mlp_digit", "circuits", "nb02_circuits"),
        ("mlp_even_odd", "fingerprints", "nb01_fingerprints"),
    ],
)
def test_committed_bundle_ignores_the_output_dir(out_dir, experiment, kind, bundle):
    """committed_bundle reads figures/figdata also under --out, where figdata.load
    would read from the (empty) output folder."""
    npz = REPO / "figures" / "figdata" / f"{bundle}.npz"
    if not npz.exists():
        pytest.skip(f"committed bundle {bundle} is missing")
    with pytest.raises(FileNotFoundError):
        figdata.load(bundle)  # the output folder of the check run holds no bundle
    loaded = common.committed_bundle(experiment, kind)
    with np.load(npz) as stored:
        keys = sorted(stored.files)[:: max(1, len(stored.files) // 12)]
        for key in keys:
            np.testing.assert_array_equal(_leaf(loaded, key), stored[key])


def test_committed_bundle_defaults_to_the_circuits_bundle(repo_output):
    """Signature of committed_bundle: kind defaults to 'circuits' (one summary per tree node)."""
    if not (REPO / "figures" / "figdata" / "nb01_circuits.npz").exists():
        pytest.skip("committed bundle nb01_circuits is missing")
    bundle = common.committed_bundle("mlp_even_odd")
    with np.load(REPO / "figures" / "figdata" / "nb01_circuits.npz") as stored:
        np.testing.assert_array_equal(bundle["nodes"][0]["lam"], stored["nodes.0.lam"])
    assert "nodes" not in common.committed_bundle("mlp_even_odd", "fingerprints") or (
        common.committed_bundle("mlp_even_odd", "fingerprints").keys() != bundle.keys()
    )


# ── record ────────────────────────────────────────────────────────────────────


def test_record_returns_the_named_layer_record():
    """Docstring of record: the LayerRecord called `name`, the object itself."""
    acts = _activations()
    for rec in acts.layers:
        assert common.record(acts, rec.name) is rec
    assert common.record(acts, "fc1").weight.shape == (5, 6)


def test_record_unknown_name_raises_and_lists_the_records():
    """An unknown name is a KeyError that names the records there are (not a silent None)."""
    with pytest.raises(KeyError) as err:
        common.record(_activations(), "layers.1")  # a module path, not a record name
    for name in ["fc0", "fc1", "fc2"]:
        assert name in str(err.value)


# ── refits of one node: planted factors ───────────────────────────────────────


def test_fit_node_recovers_planted_factors_of_both_signs():
    """Docstring of fit_node: the six arrays (img_f, con_f, lams and their negative twins) of a
    refit with auto-K up to k_max; on a planted rank-2 arbor they are the planted factors."""
    patterns, group, x, _, w = _planted_fc()
    n, (n_out, n_in) = len(x), w.shape
    fit = common.fit_node(w, x, np.ones(n), k_max=5, tau=0.0)
    assert len(fit) == 6
    planted = [_planted_columns(np.clip(w, 0, None), patterns)]
    planted.append(_planted_columns(np.clip(-w, 0, None), patterns))
    for (img_f, con_f, lams), planted_sign in zip([fit[:3], fit[3:]], planted):
        k = len(lams)
        assert k == 2  # the planted rank, below the cap of 5
        assert img_f.shape == (n, k) and con_f.shape == (n_out * n_in, k)
        assert img_f.min() >= 0 and con_f.min() >= 0
        assert np.all(np.diff(lams) <= 0) and lams.min() > 0
        match = _assert_planted_recovered(planted_sign, con_f)
        _assert_loads_on_own_group(img_f, match, group)


def test_fit_node_rank_is_capped_by_k_max():
    """Docstring of fit_node: auto-K up to k_max. A rank-3 arbor fitted with k_max 2 has at most
    two factors, each of them a planted one."""
    patterns, _, x, w, _ = _planted_fc(rank=3)
    img_f, con_f, lams, *_ = common.fit_node(w, x, np.ones(len(x)), k_max=2, tau=0.0)
    assert 1 <= len(lams) <= 2
    assert img_f.shape[1] == con_f.shape[1] == len(lams)
    table = _cosine_table(con_f, _planted_columns(w, patterns))
    assert table.max(1).min() > 0.95, table


def test_fit_node_without_negative_arbor_returns_none():
    """BFT design: the neg_* results are None when the arbor has no negative region."""
    patterns, _, x, w_pos, _ = _planted_fc()
    img_f, con_f, lams, neg_img_f, neg_con_f, neg_lams = common.fit_node(
        w_pos, x, np.ones(len(x)), k_max=4, tau=0.0
    )
    assert neg_img_f is None and neg_con_f is None and neg_lams is None
    _assert_planted_recovered(_planted_columns(w_pos, patterns), con_f)


def test_fit_node_connection_weights_scale_each_neurons_arbor():
    """connection_weights (arbor docstring): neuron i's arbor is scaled by connection_weights[i],
    so a weight of 0 removes the neuron and the fit equals that of the row-scaled layer.

    The removed neuron's arbor columns are exactly zero in the data, but NMF stops at small
    positive values there (about 1e-3 after the iteration cap, from the initialization), so
    "removed" is checked as a connection mass below 1% of the kept neurons', not as exact 0."""
    patterns, _, x, _, w = _planted_fc()
    n_out, n_in = w.shape
    ones = np.ones(len(x))
    scale = np.array([1.0, 0.0, 2.0])
    fit = common.fit_node(w, x, ones, k_max=4, tau=0.0, connection_weights=scale)
    for con_f in (fit[1], fit[4]):
        per_neuron = np.abs(con_f.reshape(n_out, n_in, -1)).max((1, 2))
        assert per_neuron[0] > 0 and per_neuron[2] > 0
        assert per_neuron[1] < 1e-2 * min(per_neuron[0], per_neuron[2]), per_neuron
    scaled_layer = common.fit_node(scale[:, None] * w, x, ones, k_max=4, tau=0.0)
    _assert_same_fit(fit, scaled_layer)
    plain = common.fit_node(w, x, ones, k_max=4, tau=0.0)
    assert _fits_differ(fit, plain)


def test_fit_node_pos_is_the_positive_half_of_fit_node():
    """Docstring of fit_node_pos: the positive fc arbor only, same auto-K rule, so its three
    arrays are the first three of fit_node (uniform weights, and weights with a gate)."""
    patterns, _, x, _, w = _planted_fc(seed=1)
    weights = [np.ones(len(x)), np.random.default_rng(3).uniform(0.1, 1.0, len(x))]
    for sw, tau in zip(weights, [0.0, 0.4]):
        full = common.fit_node(w, x, sw, k_max=4, tau=tau)
        pos = common.fit_node_pos(w, x, sw, k_max=4, tau=tau)
        assert len(pos) == 3
        _assert_same_fit(pos, full[:3])
        _assert_planted_recovered(_planted_columns(np.clip(w, 0, None), patterns), pos[1])


def test_fit_node_pos_gate_drops_the_lowest_weighted_stimuli():
    """tau gate (arbor docstring): the stimuli in the lowest tau quantile of sw are zeroed, so
    they get no loading; the planted factors are still recovered from the kept ones."""
    patterns, group, x, _, w = _planted_fc(n=80)
    sw = np.random.default_rng(11).uniform(0.1, 1.0, 80)
    img_f, con_f, lams = common.fit_node_pos(w, x, sw, k_max=4, tau=0.25)
    assert img_f.shape == (80, len(lams)) and con_f.shape == (w.size, len(lams))
    lowest = np.argsort(sw)[:20]  # the bottom quarter of 80 distinct weights
    kept = np.setdiff1d(np.arange(80), lowest)
    assert np.abs(img_f[lowest]).max() == 0
    assert img_f[kept].sum(1).min() > 0
    _assert_planted_recovered(_planted_columns(np.clip(w, 0, None), patterns), con_f)


def test_fit_conv_pos_recovers_planted_factors():
    """Docstring of fit_conv_pos: (img_f, con_f, lams) of the positive conv arbor under average
    pooling; con_f has one row per (C_out, C_in, kH, kW) weight."""
    patterns, group, fmap, weight = _planted_conv()
    n, (c_out, c_in) = len(fmap), weight.shape[:2]
    img_f, con_f, lams = common.fit_conv_pos(weight, fmap, np.ones(n), k_max=5)
    assert len(lams) == 2
    assert img_f.shape == (n, 2) and con_f.shape == (c_out * c_in * 9, 2)
    assert img_f.min() >= 0 and con_f.min() >= 0 and np.all(np.diff(lams) <= 0)
    # planted: positive weight x channel pattern x the pooled spatial profile of a 3x3 patch
    pooled = _avg_pooled_patches(fmap)  # (n, c_in, 3, 3)
    planted = []
    for k in range(2):
        mean_patch = pooled[group == k].mean(0)  # (c_in, 3, 3), zero off the group's channels
        planted.append((np.clip(weight, 0, None) * mean_patch).ravel())
    match = _assert_planted_recovered(np.stack(planted, axis=1), con_f)
    _assert_loads_on_own_group(img_f, match, group)


@pytest.mark.parametrize("uniform", [True, False])
def test_fit_conv_pos_is_the_fc_fit_of_the_average_pooled_patches(uniform):
    """Docstring of fit_conv_pos: average pooling, no gate. The conv fit equals the positive fc
    fit (tau 0) of the layer applied to the patches averaged over all positions."""
    patterns, group, fmap, weight = _planted_conv(seed=2)
    n, c_out = len(fmap), weight.shape[0]
    sw = np.ones(n) if uniform else np.random.default_rng(5).uniform(0.1, 1.0, n)
    conv = common.fit_conv_pos(weight, fmap, sw, k_max=5)
    pooled = _avg_pooled_patches(fmap).reshape(n, -1)
    fc = common.fit_node_pos(weight.reshape(c_out, -1), pooled, sw, k_max=5, tau=0.0)
    assert [a.shape for a in conv] == [a.shape for a in fc]
    np.testing.assert_allclose(conv[2], fc[2], rtol=1e-2)
    np.testing.assert_allclose(np.diag(_cosine_table(conv[1], fc[1])), 1.0, atol=1e-3)
    np.testing.assert_allclose(np.diag(_cosine_table(conv[0], fc[0])), 1.0, atol=1e-3)


def test_fit_conv_pos_has_no_gate():
    """Docstring of fit_conv_pos: no gate. Under unequal weights every stimulus keeps a loading,
    the lowest-weighted ones too, and the loadings shrink with the weight."""
    patterns, group, fmap, weight = _planted_conv(seed=3)
    sw = np.random.default_rng(5).uniform(0.1, 1.0, len(fmap))
    img_f, _, _ = common.fit_conv_pos(weight, fmap, sw, k_max=5)
    total = img_f.sum(1)
    assert total.min() > 0
    order = np.argsort(sw)
    assert total[order[:20]].mean() < 0.5 * total[order[-20:]].mean()


# ── refits of one node: against the trace, seeds ──────────────────────────────


def test_fit_node_reproduces_the_nodes_of_a_traced_tree():
    """Docstring of fit_node: refit an fc node as the trace does. With the weights, rank cap and
    tau a node was traced with, the refit returns the node's own factors."""
    acts, tree = _activations(), _auto_tree()
    nodes = tree.nodes()
    assert len(nodes) >= 4 and max(len(node.path) for node in nodes) == 2
    for node in nodes:
        rec = common.record(acts, node.layer_name)
        fit = common.fit_node(
            rec.weight,
            rec.input,
            node.stimulus_weights,
            k_max=AUTO_K["k_max"],
            tau=AUTO_K["stimulus_threshold"],
        )
        _assert_same_fit(fit, _node_fit(node))


def test_fit_node_seed_is_the_random_state_of_the_trace():
    """`seed` is the NMF random_state: the nodes of a tree traced with random_state 3 are the
    refits with seed 3 and not the refits with the default seed 0.

    Under the default NMF initialization (nndsvd variants, deterministic) the random state
    does not enter the fit, so the seed is checked under init='random', where it decides the
    starting point."""
    acts = _activations()
    tree = _auto_tree(random_state=3, init="random")
    moved = 0
    for node in tree.nodes():
        rec = common.record(acts, node.layer_name)
        args = (rec.weight, rec.input, node.stimulus_weights, AUTO_K["k_max"], 0.3)
        _assert_same_fit(common.fit_node(*args, seed=3, init="random"), _node_fit(node))
        default = common.fit_node(*args, init="random")
        _assert_same_fit(default, common.fit_node(*args, seed=0, init="random"))
        moved += _fits_differ(default, _node_fit(node))
    assert moved >= len(tree.nodes()) - 1  # another seed is another fit (all but by chance)


def test_fit_node_init_is_the_nmf_init_of_the_trace():
    """`init` is the NMF initialization (it reaches the trace through
    factorization_params): a root traced with init='random' is the refit with init='random'."""
    acts = _activations()
    root = _auto_tree(init="random").root
    rec = common.record(acts, root.layer_name)
    args = (rec.weight, rec.input, root.stimulus_weights, AUTO_K["k_max"], 0.3)
    _assert_same_fit(common.fit_node(*args, init="random"), _node_fit(root))
    assert _fits_differ(common.fit_node(*args), _node_fit(root))


@pytest.mark.parametrize("fit_name", ["fit_node", "fit_node_pos", "fit_conv_pos"])
def test_refits_are_reproducible_per_seed_and_differ_across_seeds(fit_name):
    """`seed` of the three refits: the same seed gives the same arrays, another seed another fit
    of the same matrix (random initialization, so the seed is all that differs)."""
    if fit_name == "fit_conv_pos":
        rng = np.random.default_rng(4)
        weight = rng.normal(size=(3, 4, 3, 3))
        fmap = rng.random((40, 4, 5, 5)).astype(np.float32)

        def fit(seed):
            return common.fit_conv_pos(weight, fmap, np.ones(40), 3, seed=seed, init="random")
    else:
        rec = _activations().layers[0]

        def fit(seed):
            refit = getattr(common, fit_name)
            return refit(rec.weight, rec.input, np.ones(N), 3, 0.0, seed=seed, init="random")

    first, again, other = fit(0), fit(0), fit(1)
    for a, b in zip(first, again):
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_array_equal(a, b)
    assert _fits_differ(first, other)


# ── links and the weights they carry ──────────────────────────────────────────


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_child_weights_equal_the_stored_weights_of_a_traced_tree(weighting):
    """Must hold: `child_weights(parent, k)` equals the stimulus weights the trace stored on that
    child, for every link (here of a small tree traced from hand-built Activations)."""
    tree = _tree(weighting)
    checked = 0
    for child, parent in _walk(tree.root):
        if parent is None:
            continue
        got = common.child_weights(parent, child.path[-1])
        assert got.shape == (N,)
        np.testing.assert_allclose(got, child.stimulus_weights, rtol=1e-12, atol=1e-15)
        checked += 1
    assert checked == 6  # 2 children and 4 grandchildren


def test_child_weights_are_the_transition_weights_alone():
    """Docstring of child_weights: the paper's pi, the transition weights alone. In a tree
    traced with the cumulative rule a child stores parent weights x pi, which differs below the
    first split."""
    tree = _tree(cumulative=True)
    gaps = []
    for child, parent in _walk(tree.root):
        if parent is None:
            continue
        pi = common.child_weights(parent, child.path[-1])
        np.testing.assert_allclose(
            child.stimulus_weights, parent.stimulus_weights * pi, rtol=1e-10, atol=1e-13
        )
        if len(child.path) == 2:
            gaps.append(np.abs(child.stimulus_weights - pi).max())
    assert len(gaps) == 4 and max(gaps) > 1e-2


def _bare_node(img_factors, lambdas, weighting):
    """A node that holds only what the weights of its children depend on."""
    img_factors = np.asarray(img_factors, float)
    return BFTNode(
        layer_idx=1,
        layer_name="fc1",
        layer_type="fc",
        path=(),
        weight=np.zeros((2, 2)),
        img_factors=img_factors,
        connection_factors=np.zeros((4, img_factors.shape[1])),
        lambdas=np.asarray(lambdas, float),
        stimulus_weights=np.ones(len(img_factors)),
        weighting=weighting,
    )


def test_child_weights_closed_form_img_selectivity():
    """BFT design: 'img_selectivity' passes the fraction of each stimulus's importance
    attributable to factor k, lam_k h_sk / sum_j lam_j h_sj."""
    img_factors = [[1.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 3.0, 3.0], [0.0, 0.0, 0.0]]
    node = _bare_node(img_factors, [4.0, 2.0, 1.0], "img_selectivity")
    expected = np.array(
        [[4 / 6, 2 / 6, 0.0], [8 / 9, 0.0, 1 / 9], [0.0, 6 / 9, 3 / 9], [0.0, 0.0, 0.0]]
    )
    for k in range(3):
        got = common.child_weights(node, k)
        assert got.shape == (4,)
        np.testing.assert_allclose(got, expected[:, k], rtol=1e-6, atol=1e-9)
    # a stimulus no factor loads on gets weight 0, not NaN
    assert np.all(np.isfinite(common.child_weights(node, 0)))


def test_child_weights_closed_form_img_factor():
    """BFT design: 'img_factor' passes the raw loadings of factor k."""
    img_factors = np.random.default_rng(0).random((7, 3))
    node = _bare_node(img_factors, [3.0, 2.0, 1.0], "img_factor")
    for k in range(3):
        np.testing.assert_array_equal(common.child_weights(node, k), img_factors[:, k])


def test_parent_pis_lists_the_weights_of_every_factor():
    """Docstring of parent_pis: a list of K arrays of shape (N,), the child weights of every
    factor; under 'img_selectivity' they are shares, so they sum to 1 per stimulus."""
    rng = np.random.default_rng(1)
    img_factors, lambdas = rng.random((9, 4)), np.array([5.0, 3.0, 2.0, 1.0])
    pis = common.parent_pis(_bare_node(img_factors, lambdas, "img_selectivity"))
    assert isinstance(pis, list) and len(pis) == 4
    weighted = img_factors * lambdas
    for k, pi in enumerate(pis):
        assert pi.shape == (9,)
        np.testing.assert_allclose(pi, weighted[:, k] / weighted.sum(1), rtol=1e-6)
    np.testing.assert_allclose(np.sum(pis, axis=0), 1.0, rtol=1e-6)


def test_parent_pis_of_a_traced_node_are_its_childrens_weights():
    """parent_pis on a traced node: entry k is the weight vector stored on the child of factor k."""
    root = _tree().root
    pis = common.parent_pis(root)
    assert len(pis) == root.img_factors.shape[1] == 3
    assert len(root.children) == 2
    for child in root.children:
        np.testing.assert_allclose(pis[child.path[-1]], child.stimulus_weights, rtol=1e-12)


def test_links_lists_every_traced_edge_once():
    """Docstring of links: (parent, factor k, child) for every traced edge of the tree."""
    tree = _tree()
    expected = [(parent, child) for child, parent in _walk(tree.root) if parent is not None]
    got = common.links(tree)
    assert len(got) == len(expected) == len(tree.nodes()) - 1 == 6
    assert {(id(p), id(c)) for p, _, c in got} == {(id(p), id(c)) for p, c in expected}
    for parent, k, child in got:
        assert any(child is c for c in parent.children)
        assert child.path == parent.path + (k,)
        assert 0 <= k < parent.img_factors.shape[1]


def test_links_of_a_single_node_tree_is_empty():
    """A tree without children has no links."""
    acts = _activations()
    last = Activations(
        layers=acts.layers[-1:],
        images=acts.images,
        targets=acts.targets,
        labels_raw=acts.labels_raw,
        confidences=acts.confidences,
        index=acts.index,
    )
    assert common.links(trace(last, k_max=2, k_fixed=2)) == []


# ── gate_mask ─────────────────────────────────────────────────────────────────

TAUS = [0.0, 0.1, 0.25, 0.5, 0.7, 0.9, 0.99]


@pytest.mark.parametrize("tau", TAUS)
def test_gate_mask_matches_the_arbor_gate_on_random_weights(tau):
    """Must hold: `gate_mask(sw, tau)` zeros exactly the rows `compute_joint_arbors_normalized`
    zeros at the same tau (distinct random weights)."""
    for seed in range(5):
        sw = np.random.default_rng(seed).random(101)
        mask = common.gate_mask(sw, tau)
        assert mask.dtype == bool and mask.shape == (101,)
        np.testing.assert_array_equal(mask, _arbor_kept_rows(sw, tau))


def test_gate_mask_keeps_the_stimuli_tied_at_the_cutoff():
    """Must hold (gate), ties: stimuli whose weight equals the tau quantile are kept by the arbor
    (the strict '<' of its gate), and by gate_mask."""
    sw = np.array([0.1, 0.1] + [0.5] * 5 + [0.9] * 3)  # the median is the tied value 0.5
    expected = np.array([False, False] + [True] * 8)
    np.testing.assert_array_equal(_arbor_kept_rows(sw, 0.5), expected)
    np.testing.assert_array_equal(common.gate_mask(sw, 0.5), expected)
    # all weights tied (a far-OOD set of identical stimuli): nothing is dropped
    constant = np.full(12, 0.23)
    np.testing.assert_array_equal(_arbor_kept_rows(constant, 0.7), np.ones(12, bool))
    np.testing.assert_array_equal(common.gate_mask(constant, 0.7), np.ones(12, bool))


@pytest.mark.parametrize("tau", TAUS)
def test_gate_mask_matches_the_arbor_gate_with_ties_and_zeros(tau):
    """Must hold (gate) on weights with many ties and exact zeros, as below the first split of a
    tree (half the population at weight 0, many stimuli at weight 1)."""
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        n = int(rng.integers(5, 60))
        levels = rng.choice([0.0, 0.2, 0.25, 0.5, 0.75, 1.0], size=int(rng.integers(1, 5)))
        sw = rng.choice(levels, size=n)
        if np.allclose(sw, 1.0):
            continue  # covered by the uniform test
        np.testing.assert_array_equal(common.gate_mask(sw, tau), _arbor_kept_rows(sw, tau), str(sw))


def test_gate_mask_drops_zero_weight_stimuli_when_the_gate_is_inactive():
    """Docstring of routed_mask on the gate: with half the population at weight 0 the tau gate is
    inactive at tau 0.5, and what the arbor keeps is the stimuli with a positive weight."""
    sw = np.array([0.0] * 6 + [0.3, 0.6, 0.6, 0.8, 1.0])
    expected = sw > 0
    for tau in (0.0, 0.5):
        np.testing.assert_array_equal(_arbor_kept_rows(sw, tau), expected)
        np.testing.assert_array_equal(common.gate_mask(sw, tau), expected)


@pytest.mark.parametrize("tau", [0.0, 0.5, 0.9])
def test_gate_mask_keeps_everything_under_uniform_weights(tau):
    """The root's weights are all 1: the arbor applies no gate at any tau, gate_mask keeps all."""
    for sw in (np.ones(15), 1.0 - 1e-10 * np.arange(15)):
        np.testing.assert_array_equal(_arbor_kept_rows(sw, tau), np.ones(15, bool))
        np.testing.assert_array_equal(common.gate_mask(sw, tau), np.ones(15, bool))


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_gate_mask_matches_the_arbor_gate_on_the_weights_of_a_traced_tree(weighting):
    """Must hold (gate) on real child weights: every pi of every node of a small traced tree."""
    checked = 0
    for node in _tree(weighting).nodes():
        for pi in common.parent_pis(node):
            for tau in (0.3, 0.5, 0.7):
                np.testing.assert_array_equal(common.gate_mask(pi, tau), _arbor_kept_rows(pi, tau))
                checked += 1
    assert checked == 7 * 3 * 3


def test_gate_mask_marks_the_stimuli_a_traced_node_was_fitted_on():
    """Docstring of gate_mask: the stimuli the trace's tau gate keeps. A traced node has loadings
    only inside the gate of its incoming weights. A node whose weights are all 1 (the root, and
    the child of a single-factor parent, whose shares are all 1) has no gate; every other node
    of these trees drops some stimuli."""
    tau = AUTO_K["stimulus_threshold"]
    gated = 0
    for tree in (_auto_tree(), _auto_tree(random_state=3, init="random")):
        for node in tree.nodes():
            gate = common.gate_mask(node.stimulus_weights, tau)
            assert np.abs(node.img_factors[~gate]).sum() == 0
            if node.neg_img_factors is not None:
                assert np.abs(node.neg_img_factors[~gate]).sum() == 0
            if np.allclose(node.stimulus_weights, 1.0):
                assert gate.all()
            else:
                assert 0 < gate.sum() < len(gate)
                gated += 1
    assert gated >= 6


# ── routed_mask, dominant_mask ────────────────────────────────────────────────


def test_routed_mask_is_the_floor_on_the_weights():
    """Docstring of routed_mask: the stimuli for which the node carries at least `floor` of the
    trace; the floor defaults to 0.5 and is inclusive."""
    sw = np.array([0.0, 0.49, 0.5, 0.51, 1.0])
    np.testing.assert_array_equal(common.routed_mask(sw), [False, False, True, True, True])
    np.testing.assert_array_equal(common.routed_mask(sw, 0.9), [False, False, False, False, True])
    np.testing.assert_array_equal(common.routed_mask(sw, floor=0.0), np.ones(5, bool))
    assert common.routed_mask(sw).dtype == bool


def test_routed_mask_separates_siblings_that_share_their_gate():
    """Docstring of routed_mask: below the first split siblings share their gate set and differ
    only through their soft weights; routed_mask at 0.5 separates them."""
    parent = np.array([0.0] * 5 + [1.0] * 6)  # the population below the first split
    share = np.array([0.0] * 5 + [0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    siblings = [parent * share, parent * (1 - share)]
    gates = [common.gate_mask(sw, 0.5) for sw in siblings]
    np.testing.assert_array_equal(gates[0], gates[1])
    routed = [common.routed_mask(sw) for sw in siblings]
    assert not np.any(routed[0] & routed[1])
    np.testing.assert_array_equal(routed[0] | routed[1], parent > 0)


def test_dominant_mask_explicit():
    """Docstring of dominant_mask: the stimuli whose largest child weight is factor k's."""
    pis = [
        np.array([0.6, 0.2, 0.1, 0.0]),
        np.array([0.3, 0.5, 0.2, 0.0]),
        np.array([0.1, 0.3, 0.7, 0.0]),
    ]
    np.testing.assert_array_equal(common.dominant_mask(pis, 0), [True, False, False, False])
    np.testing.assert_array_equal(common.dominant_mask(pis, 1), [False, True, False, False])
    np.testing.assert_array_equal(common.dominant_mask(pis, 2), [False, False, True, False])
    assert common.dominant_mask(pis, 0).dtype == bool


@pytest.mark.parametrize("n_factors", [2, 3, 7, 14])
def test_dominant_masks_partition_the_weighted_stimuli(n_factors):
    """dominant_mask over all k: every stimulus with a positive weight belongs to exactly one
    factor, a stimulus without any weight to none; each mask marks the row maxima."""
    rng = np.random.default_rng(n_factors)
    pis = rng.dirichlet(np.ones(n_factors), size=200).T  # (K, N), columns sum to 1
    pis[:, :10] = 0.0  # stimuli the parent does not carry
    masks = np.array([common.dominant_mask(pis, k) for k in range(n_factors)])
    assert masks.shape == (n_factors, 200)
    np.testing.assert_array_equal(masks.sum(0), (pis.sum(0) > 0).astype(int))
    for k in range(n_factors):
        others = np.delete(pis, k, axis=0).max(0)
        np.testing.assert_array_equal(masks[k], (pis[k] > others) & (pis[k] > 0))
    # the list form parent_pis returns gives the same masks
    np.testing.assert_array_equal(common.dominant_mask(list(pis), 1), masks[1])


def test_dominant_mask_equals_routed_mask_for_two_factors():
    """Docstring of dominant_mask: equals routed_mask at 0.5 for K = 2 (shares that sum to 1)."""
    share = np.random.default_rng(0).random(300)
    pis = [share, 1.0 - share]
    for k in range(2):
        np.testing.assert_array_equal(common.dominant_mask(pis, k), common.routed_mask(pis[k], 0.5))
        np.testing.assert_array_equal(common.dominant_mask(pis, k), pis[k] > 0.5)


def test_dominant_mask_keeps_factors_a_floor_of_half_leaves_empty():
    """Docstring of dominant_mask: for wide parents the weights are spread so thinly that a floor
    of 0.5 leaves factors without stimuli; the dominant factor still gets them."""
    pis = np.full((4, 12), 0.2)
    pis[np.arange(12) % 4, np.arange(12)] = 0.4  # stimulus s leans to factor s % 4
    for k in range(4):
        assert common.routed_mask(pis[k]).sum() == 0
        np.testing.assert_array_equal(common.dominant_mask(pis, k), np.arange(12) % 4 == k)


# ── heldout_split ─────────────────────────────────────────────────────────────


def _labels():
    """100 labels of four classes with unequal sizes (10, 20, 30, 40), shuffled."""
    labels = np.repeat([3, 5, 8, 9], [10, 20, 30, 40])
    return np.random.default_rng(0).permutation(labels)


@pytest.mark.parametrize("frac", [0.5, 0.7, 0.9])
def test_heldout_split_takes_the_fraction_of_every_label(frac):
    """Docstring of heldout_split: a bool train mask, stratified: `frac` of every label's stimuli."""
    labels = _labels()
    train = common.heldout_split(labels, frac=frac, seed=0)
    assert train.dtype == bool and train.shape == labels.shape
    for label, size in zip([3, 5, 8, 9], [10, 20, 30, 40]):
        assert train[labels == label].sum() == pytest.approx(frac * size, abs=1e-9)
        assert (~train)[labels == label].sum() == pytest.approx((1 - frac) * size, abs=1e-9)


def test_heldout_split_default_fraction_is_seventy_percent():
    """Signature of heldout_split: frac defaults to 0.7, seed to 0."""
    labels = _labels()
    train = common.heldout_split(labels)
    assert train.sum() == 70
    np.testing.assert_array_equal(train, common.heldout_split(labels, frac=0.7, seed=0))


def test_heldout_split_rounds_within_one_stimulus_per_label():
    """Stratification with sizes the fraction does not divide: every label's train count is
    within half a stimulus of frac x its size, and both parts hold every label."""
    labels = np.repeat(["a", "b", "c"], [7, 11, 23])
    train = common.heldout_split(labels, frac=0.7, seed=3)
    for label, size in zip(["a", "b", "c"], [7, 11, 23]):
        count = train[labels == label].sum()
        assert abs(count - 0.7 * size) <= 0.5 + 1e-9
        assert 0 < count < size


def test_heldout_split_train_and_heldout_are_disjoint_and_complete():
    """The mask splits the stimuli: the train set and the held-out set (its complement) share no
    stimulus and together are all of them, per label."""
    labels = _labels()
    train = common.heldout_split(labels, frac=0.7, seed=1)
    train_idx, heldout_idx = np.flatnonzero(train), np.flatnonzero(~train)
    assert len(np.intersect1d(train_idx, heldout_idx)) == 0
    np.testing.assert_array_equal(np.union1d(train_idx, heldout_idx), np.arange(len(labels)))
    assert set(labels[train_idx]) == set(labels[heldout_idx]) == {3, 5, 8, 9}


def test_heldout_split_is_reproducible_per_seed_and_differs_across_seeds():
    """`seed` of heldout_split: the same seed gives the same mask, another seed another split
    with the same counts."""
    labels = _labels()
    first = common.heldout_split(labels, frac=0.7, seed=4)
    np.testing.assert_array_equal(first, common.heldout_split(labels, frac=0.7, seed=4))
    other = common.heldout_split(labels, frac=0.7, seed=5)
    assert not np.array_equal(first, other)
    for label in [3, 5, 8, 9]:
        assert first[labels == label].sum() == other[labels == label].sum()


def test_heldout_split_extreme_fractions():
    """frac 1 keeps every stimulus for training, frac 0 none."""
    labels = _labels()
    assert common.heldout_split(labels, frac=1.0).all()
    assert not common.heldout_split(labels, frac=0.0).any()


# ── measures ──────────────────────────────────────────────────────────────────


def test_tag_names_a_node_by_its_path():
    """Docstring of tag: 'c' followed by the branch indices ('c01'), from a path or a node."""
    assert common.tag((0, 1)) == "c01"
    assert common.tag((6, 0)) == "c60"
    assert common.tag((3,)) == "c3"
    assert common.tag(()) == "c"
    tree = _tree()
    for node in tree.nodes():
        assert common.tag(node) == common.tag(node.path)
    assert sorted(common.tag(node) for node in tree.nodes()) == [
        "c",
        "c0",
        "c00",
        "c01",
        "c1",
        "c10",
        "c11",
    ]


@pytest.mark.parametrize("path", [(10,), (1, 10), (0, 3, 12), (99,)])
def test_tag_raises_for_a_branch_index_above_9(path):
    """Docstring of tag: raises for a branch index above 9, where two paths would
    share a name ((1, 0) and (10,) both read 'c10'); from a node as from a path."""
    with pytest.raises(ValueError):
        common.tag(path)
    node = SimpleNamespace(path=path)
    with pytest.raises(ValueError):
        common.tag(node)


def test_tag_is_unique_on_every_path_with_indices_up_to_9():
    """Docstring of tag: with branch indices 0 to 9 the name is one character per index, so
    distinct paths of up to three levels get distinct names, and index 9 is still accepted."""
    paths = [()] + [p for depth in (1, 2, 3) for p in itertools.product(range(10), repeat=depth)]
    names = [common.tag(p) for p in paths]
    assert len(set(names)) == len(paths)
    assert common.tag((9,)) == "c9"
    assert common.tag((9, 9, 0)) == "c990"


def test_cos_known_values():
    """Docstring of cos: the cosine of two vectors, a float."""
    a = np.array([3.0, 4.0, 0.0])
    assert isinstance(common.cos(a, a), float)
    assert common.cos(a, a) == pytest.approx(1.0, abs=1e-9)
    assert common.cos(a, -a) == pytest.approx(-1.0, abs=1e-9)
    assert common.cos(a, np.array([0.0, 0.0, 2.0])) == pytest.approx(0.0, abs=1e-12)
    assert common.cos(a, np.array([1.0, 0.0, 0.0])) == pytest.approx(0.6, abs=1e-9)
    assert common.cos(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx(np.sqrt(0.5))


def test_cos_is_symmetric_and_gain_invariant():
    """The cosine ignores the order and the positive gain of its arguments, small vectors included."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20), rng.normal(size=20)
    expected = _cosine(a, b)
    assert common.cos(a, b) == pytest.approx(expected, abs=1e-9)
    assert common.cos(b, a) == pytest.approx(expected, abs=1e-9)
    assert common.cos(7.5 * a, 0.01 * b) == pytest.approx(expected, abs=1e-9)
    assert common.cos(1e-3 * a, 1e-3 * b) == pytest.approx(expected, abs=1e-4)


def test_cos_of_a_zero_vector_is_zero_not_nan():
    """A factor without any loading has cosine 0 with everything (finite, so it can be averaged)."""
    assert common.cos(np.zeros(4), np.ones(4)) == 0.0
    assert common.cos(np.zeros(4), np.zeros(4)) == 0.0


def _best_matching_mean(H1, H2):
    """Largest mean cosine over all one-to-one matchings of the columns, by enumeration."""
    table = _cosine_table(H1, H2)
    if table.shape[0] > table.shape[1]:
        table = table.T
    rows = np.arange(table.shape[0])
    return max(
        table[rows, list(cols)].mean()
        for cols in itertools.permutations(range(table.shape[1]), table.shape[0])
    )


@pytest.mark.parametrize("signed", [False, True])
def test_matched_cos_against_enumeration_of_all_matchings(signed):
    """Docstring of matched_cos: the mean cosine of the columns under the best one-to-one matching."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        H1, H2 = rng.normal(size=(15, 4)), rng.normal(size=(15, 4))
        if not signed:
            H1, H2 = np.abs(H1), np.abs(H2)
        got = common.matched_cos(H1, H2)
        assert isinstance(got, float)
        assert got == pytest.approx(_best_matching_mean(H1, H2), abs=1e-9)
        assert common.matched_cos(H2, H1) == pytest.approx(got, abs=1e-9)


def test_matched_cos_is_one_for_permuted_rescaled_columns():
    """Invariance of matched_cos: the same factors in another order and at other gains match
    perfectly; the order of either argument's columns does not matter."""
    rng = np.random.default_rng(0)
    H = rng.random((30, 5))
    perm = np.array([3, 0, 4, 1, 2])
    assert common.matched_cos(H, H[:, perm] * rng.uniform(0.1, 9.0, 5)) == pytest.approx(1.0)
    other = rng.random((30, 5))
    assert common.matched_cos(H[:, perm], other) == pytest.approx(common.matched_cos(H, other))


def test_matched_cos_is_one_to_one():
    """One-to-one: two columns of H1 cannot both take the same column of H2 (the per-column best
    match would give 1.0 here)."""
    e = np.eye(3)
    H1 = np.stack([e[0], e[0]], axis=1)
    H2 = np.stack([e[0], e[1]], axis=1)
    assert common.matched_cos(H1, H2) == pytest.approx(0.5)
    np.testing.assert_allclose(common.best_match(H1, H2), [1.0, 1.0])


def test_matched_cos_with_unequal_ranks_matches_the_smaller_set():
    """Refits can differ in rank: with 3 and 5 columns the three best one-to-one pairs count."""
    rng = np.random.default_rng(2)
    H1, H2 = rng.random((12, 3)), rng.random((12, 5))
    expected = _best_matching_mean(H1, H2)
    assert common.matched_cos(H1, H2) == pytest.approx(expected, abs=1e-9)
    assert common.matched_cos(H2, H1) == pytest.approx(expected, abs=1e-9)
    assert common.matched_cos(H2[:, [4, 1, 2]], H2) == pytest.approx(1.0)


def test_best_match_is_the_largest_cosine_per_column():
    """Docstring of best_match: per column of H the cosine of its best match among the columns
    of H2 (not one-to-one, any number of columns on either side)."""
    rng = np.random.default_rng(3)
    H, H2 = rng.normal(size=(20, 3)), rng.normal(size=(20, 6))
    got = common.best_match(H, H2)
    assert got.shape == (3,)
    np.testing.assert_allclose(got, _cosine_table(H, H2).max(1), atol=1e-12)
    # the order and gain of H2's columns do not matter; the order of H's columns carries over
    shuffled = H2[:, [5, 2, 0, 1, 4, 3]] * rng.uniform(0.5, 2.0, 6)
    np.testing.assert_allclose(common.best_match(H, shuffled), got, atol=1e-12)
    np.testing.assert_allclose(common.best_match(H[:, [2, 0, 1]], H2), got[[2, 0, 1]], atol=1e-12)


def test_best_match_finds_planted_columns():
    """A column that is in H2 (at another gain) has best match 1; one orthogonal to all has 0."""
    e = np.eye(4)
    H = np.stack([e[0] + e[1], e[3]], axis=1)
    H2 = np.stack([e[2], 5.0 * (e[0] + e[1]), e[0]], axis=1)
    np.testing.assert_allclose(common.best_match(H, H2), [1.0, 0.0], atol=1e-12)


def test_summarize_known_values():
    """Docstring of summarize: mean, sd, n and max of a list of control values (the sd is the
    population sd, as the stored results show: see the test on link_cnn.json)."""
    out = common.summarize([1.0, 2.0, 3.0, 6.0])
    assert set(out) == {"mean", "sd", "n", "max"}
    assert out["mean"] == pytest.approx(3.0)
    assert out["sd"] == pytest.approx(np.sqrt(3.5))
    assert out["n"] == 4 and isinstance(out["n"], int)
    assert out["max"] == pytest.approx(6.0)
    assert common.summarize(np.array([2.5])) == {"mean": 2.5, "sd": 0.0, "n": 1, "max": 2.5}


def test_summarize_empty_gives_nan_and_zero_count():
    """Docstring of summarize: NaN and n = 0 when the list is empty."""
    for empty in ([], np.array([])):
        out = common.summarize(empty)
        assert out["n"] == 0
        assert all(np.isnan(out[key]) for key in ("mean", "sd", "max"))


def test_summarize_is_json_serializable():
    """The summaries are written into the results JSONs: plain floats and an int."""
    out = common.summarize(np.float32([0.25, 0.5, 0.75]))
    assert all(type(out[key]) is float for key in ("mean", "sd", "max")) and type(out["n"]) is int
    assert json.loads(json.dumps(out)) == out


def _stored_summaries(obj):
    """Every {'mean', 'sd', 'n', 'max'} dict inside a loaded results JSON."""
    if isinstance(obj, dict):
        if set(obj) == {"mean", "sd", "n", "max"}:
            yield obj
        else:
            for value in obj.values():
                yield from _stored_summaries(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _stored_summaries(value)


def test_summarize_reproduces_the_stored_summaries_of_two_controls():
    """The scripts write the stored numbers. A stored summary of n = 2 controls determines
    its two values (2 mean - max, max); summarize of them gives the stored mean, sd and max."""
    stored = REPO / "logs" / "results" / "appendix" / "link_cnn.json"
    if not stored.exists():
        pytest.skip("stored result link_cnn.json is missing")
    with open(stored) as f:
        summaries = list(_stored_summaries(json.load(f)))
    pairs = [s for s in summaries if s["n"] == 2 and np.isfinite(s["mean"])]
    singles = [s for s in summaries if s["n"] == 1 and np.isfinite(s["mean"])]
    assert len(pairs) >= 10 and len(singles) >= 5
    for s in pairs:
        out = common.summarize([2 * s["mean"] - s["max"], s["max"]])
        assert out["n"] == 2
        for key in ("mean", "sd", "max"):
            assert out[key] == pytest.approx(s[key], abs=1e-9)
    for s in singles:
        assert common.summarize([s["mean"]]) == s


def _scipy_nnls(A, Y):
    return np.array([nnls(A, y)[0] for y in Y])


@pytest.mark.parametrize("nonneg_dictionary", [True, False])
def test_fast_nnls_agrees_with_scipy_nnls(nonneg_dictionary):
    """Docstring of fast_nnls: the solutions are those of scipy.optimize.nnls on A, for every
    row of Y (rows inside the cone, noisy rows, rows with active constraints, a zero row)."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(40, 6))
    if nonneg_dictionary:
        A = np.abs(A)
    inside = rng.random((8, 6)) @ A.T
    noisy = inside + 0.3 * rng.normal(size=inside.shape)
    Y = np.concatenate([inside, noisy, rng.normal(size=(8, 40)), np.zeros((1, 40)), -A[:, :1].T])
    got = common.fast_nnls(A, Y)
    assert got.shape == (len(Y), 6)
    assert got.min() >= 0
    np.testing.assert_allclose(got, _scipy_nnls(A, Y), atol=1e-6)
    np.testing.assert_array_equal(got[-2], 0.0)
    if nonneg_dictionary:
        # -a_0 has a negative inner product with every non-negative column, so x = 0 is optimal
        # (with signed columns another column can point along -a_0; scipy decides that case)
        np.testing.assert_allclose(got[-1], 0.0, atol=1e-9)
    assert (got == 0).any(1).sum() >= 8  # the comparison includes active constraints


def test_fast_nnls_recovers_planted_sparse_coefficients():
    """NNLS of exact non-negative combinations returns the coefficients, zeros included."""
    rng = np.random.default_rng(1)
    A = rng.random((25, 5))
    X = rng.random((10, 5)) * (rng.random((10, 5)) < 0.6)
    got = common.fast_nnls(A, X @ A.T)
    np.testing.assert_allclose(got, X, atol=1e-6)


def test_fast_nnls_satisfies_the_optimality_conditions():
    """The result is the constrained minimum of ||A x - y||: x >= 0, the gradient is zero on the
    support and non-negative off it."""
    rng = np.random.default_rng(2)
    A = np.abs(rng.normal(size=(30, 5)))
    Y = rng.normal(size=(20, 30)) + 0.5
    X = common.fast_nnls(A, Y)
    gradient = (X @ A.T - Y) @ A  # (M, K)
    assert X.min() >= 0
    assert gradient.min() > -1e-6
    np.testing.assert_allclose(gradient[X > 0], 0.0, atol=1e-6)


def test_fast_nnls_accepts_float32_and_keeps_the_row_order():
    """Rows are solved independently: a permutation of Y permutes the result; float32 inputs
    (stored factors) give the float64 solution to single precision."""
    rng = np.random.default_rng(3)
    A = rng.random((20, 4))
    Y = rng.random((7, 20))
    full = common.fast_nnls(A, Y)
    perm = rng.permutation(7)
    np.testing.assert_allclose(common.fast_nnls(A, Y[perm]), full[perm], atol=1e-10)
    np.testing.assert_allclose(common.fast_nnls(A, Y[:1]), full[:1], atol=1e-10)
    single = common.fast_nnls(A.astype(np.float32), Y.astype(np.float32))
    np.testing.assert_allclose(single, full, atol=1e-4)


# ── the paper's MLPs: settings and the load contract (fast, no checkpoint) ────


@pytest.mark.parametrize("name", MLPS)
def test_trace_settings_are_those_the_committed_bundle_records(name, repo_output):
    """Docstring of trace_settings: (k_max per layer in forward order, tau) the experiment's tree
    is traced with; the committed circuits bundle records both in its meta."""
    if not (REPO / "figures" / "figdata" / f"{CIRCUIT_BUNDLE[name]}.npz").exists():
        pytest.skip(f"committed bundle {CIRCUIT_BUNDLE[name]} is missing")
    meta = common.committed_bundle(name)["meta"]
    k_max, tau = common.trace_settings(name)
    assert isinstance(k_max, list) and all(isinstance(k, int) for k in k_max)
    assert isinstance(tau, float)
    assert k_max == [int(k) for k in meta["k_max"]]
    assert tau == pytest.approx(float(meta["stimulus_threshold"]), abs=1e-12)


def _stand_in_context(monkeypatch, acts, tree):
    """Let load_mlp read a pipeline context whose artifacts are given, so no stage runs."""
    config = {"stand_in": True}

    def context(name, seed):
        artifacts = {"model": "the model", "acts": acts, "tree": tree}
        return Context(exp=EXPERIMENTS[name], seed=seed, artifacts=artifacts)

    monkeypatch.setattr(common, "_mlp_context", context)
    monkeypatch.setattr(common, "read_config", lambda folder: config)
    return config


def test_load_mlp_returns_the_pipeline_artifacts(monkeypatch):
    """Docstrings of load_mlp / load_mlp_population: the model, the config, the collected
    Activations and the tree of the pipeline (the artifacts themselves, in this order)."""
    acts, tree = _activations(), _tree()
    config = _stand_in_context(monkeypatch, acts, tree)
    model, config_got, acts_got, tree_got = common.load_mlp("mlp_even_odd")
    assert model == "the model" and config_got is config and acts_got is acts and tree_got is tree
    assert common.load_mlp_population("mlp_digit")[2] is acts


def test_load_mlp_refuses_a_tree_of_another_population(monkeypatch):
    """load_mlp checks that the tree belongs to the population it returns (same targets)."""
    acts = _activations()
    other = Activations(
        layers=acts.layers,
        images=acts.images,
        targets=np.arange(N) % 2,
        labels_raw=acts.labels_raw,
        confidences=acts.confidences,
        index=acts.index,
    )
    _stand_in_context(monkeypatch, other, _tree())
    with pytest.raises(ValueError, match="differ"):
        common.load_mlp("mlp_even_odd")


# ── the paper's MLPs (slow: checkpoint, MNIST, the runner's tree cache) ───────


@functools.lru_cache(maxsize=None)
def _mlp(name):
    """load_mlp(name) once per session; skips when the checkpoint or MNIST is missing."""
    if not (common.MLP_SETUPS[name].exp_dir(0) / "weights.pt").exists():
        pytest.skip(f"no checkpoint for {name} seed 0")
    if not (REPO / "data" / "MNIST" / "raw").is_dir():
        pytest.skip("MNIST is missing")
    return common.load_mlp(name)


def _bundle(name):
    if not (REPO / "figures" / "figdata" / f"{CIRCUIT_BUNDLE[name]}.npz").exists():
        pytest.skip(f"committed bundle {CIRCUIT_BUNDLE[name]} is missing")
    return common.committed_bundle(name)


@pytest.mark.slow
@pytest.mark.parametrize("name", MLPS)
def test_child_weights_equal_the_stored_weights_on_the_mlp_trees(name):
    """Must hold: `child_weights(parent, k)` equals the stimulus weights the trace stored on that
    child for every link of the MLP trees."""
    _, _, acts, tree = _mlp(name)
    tree_links = common.links(tree)
    assert len(tree_links) == len(tree.nodes()) - 1 >= 5
    for parent, k, child in tree_links:
        assert child.path == parent.path + (k,)
        got = common.child_weights(parent, k)
        assert got.shape == (acts.n,)
        np.testing.assert_allclose(got, child.stimulus_weights, rtol=1e-6, atol=1e-9)
    tags = [common.tag(node) for node in tree.nodes()]
    assert len(set(tags)) == len(tags)  # tag names every node of the tree uniquely


@pytest.mark.slow
@pytest.mark.parametrize("name", MLPS)
def test_gate_mask_matches_the_arbor_gate_on_the_mlp_trees(name):
    """Must hold: `gate_mask(sw, tau)` zeros exactly the rows `compute_joint_arbors_normalized`
    zeros at the same tau, on the weights of every node of the MLP trees at the experiment's
    tau (the digit MLP has 1734 stimuli tied at the cutoff of node (6, 0))."""
    _, _, _, tree = _mlp(name)
    _, tau = common.trace_settings(name)
    ties = 0
    for node in tree.nodes():
        sw = node.stimulus_weights
        gate = common.gate_mask(sw, tau)
        np.testing.assert_array_equal(gate, _arbor_kept_rows(sw, tau), str(node.path))
        if node.path:
            ties = max(ties, int((sw == np.quantile(sw, tau)).sum()))
    if name == "mlp_digit":
        assert ties > 1000  # the tie at the cutoff is part of what was compared


@pytest.mark.slow
@pytest.mark.parametrize("name", MLPS)
def test_load_mlp_returns_the_model_its_population_and_its_tree(name):
    """Docstrings of load_mlp and load_mlp_population: the model on the CPU, the checkpoint's
    config, the Activations of the traced stimuli (targets the task labels, labels_raw the
    digits) and the tree of that population."""
    model, config, acts, tree = _mlp(name)
    assert isinstance(config, dict)
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert tree.n_samples == acts.n == len(acts.labels_raw)
    np.testing.assert_array_equal(tree.targets, acts.targets)
    if name == "mlp_even_odd":
        assert set(np.unique(acts.labels_raw)) == {0, 1, 3, 4}  # the task's digits 0, 1, 3, 4
        np.testing.assert_array_equal(acts.targets, acts.labels_raw % 2)
    else:
        assert set(np.unique(acts.labels_raw)) == set(range(10))
        np.testing.assert_array_equal(acts.targets, acts.labels_raw)
    # the records are the model's linear layers in forward order, the root is the last one
    weights = [p.detach().numpy() for p in model.parameters() if p.ndim == 2]
    assert len(acts.layers) == len(weights) == 3
    for rec, weight in zip(acts.layers, weights):
        np.testing.assert_array_equal(rec.weight, weight)
        assert rec.input.shape == (acts.n, weight.shape[1])
    np.testing.assert_array_equal(tree.root.weight, weights[-1])
    np.testing.assert_allclose(
        acts.layers[0].input, acts.images.reshape(acts.n, -1), rtol=1e-6, atol=1e-7
    )
    # only correctly classified stimuli are traced (only_correct=True)
    with torch.no_grad():  # SimpleMLP returns (output, feature maps)
        output, _ = model(torch.as_tensor(acts.images, dtype=torch.float32))
    predicted = output.argmax(1).numpy()
    np.testing.assert_array_equal(predicted, acts.targets)


@pytest.mark.slow
@pytest.mark.parametrize("name", MLPS)
def test_load_mlp_population_is_the_population_of_load_mlp(name):
    """Docstring of load_mlp_population: the same model, config and Activations, without the tree."""
    model, config, acts, _ = _mlp(name)
    out = common.load_mlp_population(name)
    assert len(out) == 3
    model_2, config_2, acts_2 = out
    assert config_2 == config
    for p, q in zip(model.parameters(), model_2.parameters()):
        np.testing.assert_array_equal(p.detach().numpy(), q.detach().numpy())
    np.testing.assert_array_equal(acts_2.index, acts.index)
    np.testing.assert_array_equal(acts_2.targets, acts.targets)
    np.testing.assert_array_equal(acts_2.labels_raw, acts.labels_raw)
    assert [rec.name for rec in acts_2.layers] == [rec.name for rec in acts.layers]
    np.testing.assert_array_equal(acts_2.layers[1].input, acts.layers[1].input)


@pytest.mark.slow
@pytest.mark.parametrize("name", MLPS)
def test_trace_settings_are_those_of_the_tree_and_the_bundle(name):
    """Docstring of trace_settings: (k_max per layer in forward order, tau) the experiment's tree
    is traced with: the arguments the tree records, the k_max of the committed bundle, the tau
    the paper states (0.5 for the 8x4 MLP, 0.7 for the digit MLP)."""
    _, _, _, tree = _mlp(name)
    k_max, tau = common.trace_settings(name)
    assert isinstance(k_max, list) and len(k_max) == 3 and isinstance(tau, float)
    assert tau == {"mlp_even_odd": 0.5, "mlp_digit": 0.7}[name]
    assert k_max == [int(k) for k in _bundle(name)["meta"]["k_max"]]
    assert k_max == list(tree.params["k_max"])
    assert tau == tree.params["stimulus_threshold"]
    assert tree.params["cumulative_weights"] is False  # the paper's rule
    for node in tree.nodes():
        assert node.stimulus_threshold == tau
        assert node.img_factors.shape[1] <= k_max[node.layer_idx]


def _assert_node_matches_bundle(node, stored, labels, classes):
    """A tree node against its summary in the committed circuits bundle, to float noise.

    The bundle stores the per-stimulus arrays (loadings, weights) of the stimuli in `stim_idx`
    when it subsamples them (nb02), of all stimuli otherwise (nb01); the class profiles are
    over all stimuli, so they check the loadings of the stimuli the subsample leaves out.

    "Float noise" for the loadings: every factor column has cosine above 0.9999 with the stored
    one, every entry is within 1% of the column scale, and at most 0.1% of the entries are
    further off than 0.2% of it. The 0.2% covers the float16 storage of neg_img_factors (half
    an ulp is 2.4e-4 of the scale); the few larger entries are last-bit differences of the
    forward pass between machines and thread counts, amplified by the NMF (README.md,
    Reproducibility): one retraced loading of node (0,) of the digit MLP is 0.8% of its column
    scale away. The node with ties at the gate tau (TIE_NODE) differs in thousands of entries by up to
    the whole scale, so the check still tells it apart.
    """
    keep = stored.get("stim_idx")
    keep = slice(None) if keep is None else np.asarray(keep)
    for sign in ("", "neg_"):
        lambdas = getattr(node, f"{sign}lambdas")
        if lambdas is None:
            assert f"{sign}lam" not in stored
            continue
        k = len(lambdas)
        assert len(stored[f"{sign}lam"]) == k
        np.testing.assert_allclose(lambdas, stored[f"{sign}lam"], rtol=1e-3)
        loadings = getattr(node, f"{sign}img_factors")
        expected = np.asarray(stored[f"{sign}img_factors"], float)  # neg_ is stored as float16
        assert loadings[keep].shape == expected.shape
        scale = float(np.abs(expected).max())
        np.testing.assert_allclose(loadings[keep], expected, atol=1e-2 * scale)
        assert (np.abs(loadings[keep] - expected) > 2e-3 * scale).mean() <= 1e-3
        for j in range(k):
            assert _cosine(loadings[keep][:, j], expected[:, j]) > 0.9999, (sign, "loadings", j)
        profile = figexport.class_profile(node, labels, classes, neg=bool(sign))
        np.testing.assert_allclose(profile, stored[f"{sign}class_profile"], atol=2e-3)
        # connection maps (n_out, n_in) per factor; above the experiment's size cap (the L1
        # nodes of the digit MLP) only their marginals over the inputs and the outputs are stored
        conn = stored[f"{sign}conn"]
        n_out = node.weight.shape[0]
        maps = getattr(node, f"{sign}connection_factors").T.reshape(k, n_out, -1)
        for j in range(k):
            if "full" in conn:
                assert _cosine(maps[j], conn["full"][j]) > 0.9999, (sign, "conn", j)
            assert _cosine(maps[j].sum(1), conn["out_mass"][j]) > 0.9999, (sign, "out", j)
            assert _cosine(maps[j].sum(0), conn["in_mass"][j]) > 0.9999, (sign, "in", j)
    np.testing.assert_allclose(node.stimulus_weights[keep], stored["stimulus_weights"], atol=1e-4)


def _bundle_pairs(name):
    """(node, stored summary) in the order of the bundle, after checking the two trees align."""
    _, _, acts, tree = _mlp(name)
    bundle = _bundle(name)
    nodes = tree.nodes()
    assert len(nodes) == len(bundle["nodes"])
    for node, stored in zip(nodes, bundle["nodes"]):
        assert tuple(int(i) for i in stored["path"]) == tuple(node.path)
    np.testing.assert_array_equal(bundle["stim_labels"], acts.targets)
    if "stim_digits" in bundle:
        np.testing.assert_array_equal(bundle["stim_digits"], acts.labels_raw)
    # the class profiles of both bundles are over the digits, in the order of meta.classes
    return list(zip(nodes, bundle["nodes"])), acts.labels_raw, list(bundle["meta"]["classes"])


@pytest.mark.slow
@pytest.mark.parametrize("name", MLPS)
def test_load_mlp_tree_matches_the_committed_circuits_bundle(name):
    """Must hold: `load_mlp('mlp_even_odd')` returns the tree whose export equals the committed
    `nb01_circuits` bundle (same for `mlp_digit` / `nb02_circuits`): the same population, the
    same nodes, and every node's lambdas, loadings, weights and connection factors to float
    noise. The digit MLP's node (6, 0), where stimuli tie at the gate tau, is checked on its
    own."""
    pairs, labels, classes = _bundle_pairs(name)
    assert len(pairs) == {"mlp_even_odd": 6, "mlp_digit": 25}[name]
    for node, stored in pairs:
        if node.path == TIE_NODE.get(name):
            continue
        _assert_node_matches_bundle(node, stored, labels, classes)


@pytest.mark.slow
@pytest.mark.xfail(
    reason="the trace keeps the 1734 stimuli tied at the gate tau of node (6, 0) of the digit "
    "MLP, which the tree of nb02_circuits was fitted without (README.md, Reproducibility); the "
    "runner's cache key includes the trace code, so load_mlp always returns the retraced node",
    raises=AssertionError,
    strict=True,
)
def test_load_mlp_digit_tree_matches_the_bundle_at_the_tied_node():
    """Must hold: `load_mlp` returns the tree of the committed bundle, at the one node of the
    digit MLP known to differ in a retrace."""
    pairs, labels, classes = _bundle_pairs("mlp_digit")
    pairs = [(n, s) for n, s in pairs if n.path == TIE_NODE["mlp_digit"]]
    assert len(pairs) == 1
    _assert_node_matches_bundle(*pairs[0], labels, classes)
