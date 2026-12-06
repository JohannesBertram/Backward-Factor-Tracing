"""Tests for the CNN and ImageNet scripts of scripts/appendix (scripts/appendix/README.md
describes the experiments).

Units: cnn_top2.py, cnn_full_tree.py, cnn_subfactors.py, cnn_subcircuit_prune.py, link_cnn.py,
summarize_cnn_conv4.py, imagenet_heldout.py. The full experiments are not run here (hours; their
check is the reproduction of the stored JSONs). What is tested is every function whose result
follows from its docstring on a small input:

- planted trees built by hand from BFTNode (no trace), a narrow SmallCNN with random weights, a
  fake ImageNet folder tree and development kit under tmp_path;
- expected values from an independent computation: a forward pass of a pruned copy of the model,
  scipy's NNLS on the full basis, a rank-count AUC, brute-force matching, np.corrcoef on the
  stacked columns, closed forms;
- the stored JSONs of logs/results/appendix/, whose keys the functions' results must have and
  whose derived numbers are recomputed from the stored raw ones.

Every test writes under tmp_path (BFT_OUTPUT_DIR); nothing needs ImageNet, a GPU or a download.
"""

import copy
import io
import itertools
import json
import pickle
import shutil
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io as sio
import torch
from scipy.optimize import nnls

from src.analysis.projection import project_stimuli_onto_tree
from src.core.arbors import compute_conv_joint_arbors
from src.core.trace import trace
from src.export.figexport import class_profile
from src.io.models import SmallCNN
from src.pipeline.experiment import DATA_DIR, EXPERIMENTS, MODEL_ROOT
from src.pipeline.setups.cnn_cifar import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
from src.pipeline.setups.imagenet_cnn import (
    ALL_FOCUS_IDX,
    CATEGORY_CLASSES,
    CATEGORY_NAMES,
    IDX_TO_CAT,
)
from src.types import Activations, BFTNode, BFTResult, LayerRecord

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "appendix"))

import cnn_full_tree  # noqa: E402
import cnn_subcircuit_prune  # noqa: E402
import cnn_subfactors  # noqa: E402
import cnn_top2  # noqa: E402
import imagenet_heldout  # noqa: E402
import link_cnn  # noqa: E402
import summarize_cnn_conv4  # noqa: E402

RESULTS = REPO / "logs" / "results" / "appendix"
CHANNELS = (8, 8, 16, 32)  # the narrow SmallCNN of these tests
GROUPS = ("a", "b", "flip_a", "flip_b", "all_cls_heldout")


def _stored(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """Results and caches of every test go under tmp_path, never into the repo."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))
    return tmp_path


# ── helpers: planted trees, a narrow CNN, references ──────────────────────────


def _bft_node(
    path, img, conn, *, layer_idx=0, kind="conv", weight=None, lam=None, neg=None, children=()
):
    """A BFTNode built by hand: loadings img (N, K), connection factors conn (n_features, K)."""
    img = np.asarray(img, float)
    K = img.shape[1]
    return BFTNode(
        layer_idx=layer_idx,
        layer_name="features.12" if kind == "conv" else "classifier",
        layer_type=kind,
        path=tuple(path),
        weight=np.zeros((1, 1)) if weight is None else weight,
        img_factors=img,
        connection_factors=np.zeros((1, K)) if conn is None else conn,
        lambdas=np.ones(K) if lam is None else np.asarray(lam, float),
        stimulus_weights=np.ones(len(img)),
        neg_connection_factors=neg,
        children=list(children),
    )


def _result(root, targets):
    n = len(targets)
    return BFTResult(
        root=root,
        images=np.zeros((n, 1), np.float32),
        targets=np.asarray(targets),
        confidences=np.ones(n, np.float32),
    )


def _structured_images(n_per, seed, n_templates=5):
    """Noisy copies of a few random templates, so a random CNN spreads them over classes."""
    g = torch.Generator().manual_seed(seed)
    templates = torch.randn(n_templates, 3, 32, 32, generator=g)
    which = torch.arange(n_templates).repeat_interleave(n_per)
    return templates[which] + 0.6 * torch.randn(len(which), 3, 32, 32, generator=g)


@pytest.fixture(scope="module")
def narrow():
    """A narrow SmallCNN with random weights in eval mode, images and its own predictions.

    The batch-norm statistics are set by a few passes in train mode, so the activations are
    scaled as in a trained network. Tests work on a deep copy of the model.
    """
    torch.manual_seed(0)
    model = SmallCNN(channels=CHANNELS)
    X = _structured_images(48, seed=1)
    model.train()
    with torch.no_grad():
        for _ in range(20):
            model(X)
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1).numpy()
    return SimpleNamespace(model=model, X=X, pred=pred)


def _top_inputs(model, x):
    """[conv_in, fc_in] of the last conv layer and the classifier, by a plain forward pass."""
    with torch.no_grad():
        x = torch.as_tensor(np.ascontiguousarray(x)).float()
        conv_in = model.features[:12](x)
        fc_in = model.pool(model.features(x)).flatten(1)
    return [conv_in.numpy(), fc_in.numpy()]


def _predict(model, x):
    with torch.no_grad():
        return model(x).argmax(1).numpy()


def _labels_with_errors(pred, seed, frac=0.25):
    """The model's predictions with a share of the labels replaced, so accuracies are not 1."""
    rng = np.random.default_rng(seed)
    y = pred.copy()
    wrong = rng.random(len(y)) < frac
    y[wrong] = rng.choice(np.unique(pred), wrong.sum())
    return y


def _cnn_tree(model, targets, seed, followed=(0, 2, 3), k_root=4, k_conv=5, k_neg=2):
    """A 2-level tree on the narrow CNN with random factors: fc root, one conv child per factor.

    Root factor k carries its loading on class (2 k + 1) % n_classes of targets.
    """
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    n = len(targets)
    W_fc = model.classifier.weight.detach().numpy().astype(np.float64)
    W4 = model.features[12].weight.detach().numpy().astype(np.float64)
    classes = np.unique(targets)
    root_img = 0.05 * rng.random((n, k_root))
    for k in range(k_root):
        on = targets == classes[(2 * k + 1) % len(classes)]
        root_img[on, k] += 1 + rng.random(on.sum())
    children = [
        _bft_node(
            (k,),
            rng.random((n, k_conv)),
            rng.random((W4.size, k_conv)),
            weight=W4,
            neg=rng.random((W4.size, k_neg)),
        )
        for k in followed
    ]
    root = _bft_node(
        (),
        root_img,
        rng.random((W_fc.size, k_root)),
        layer_idx=1,
        kind="fc",
        weight=W_fc,
        lam=np.sort(rng.random(k_root) + 0.5)[::-1],
        children=children,
    )
    return _result(root, targets)


def _auc(y, score):
    """P(score of a positive > score of a negative) + half the ties, by counting pairs."""
    y = np.asarray(y, bool)
    diff = np.asarray(score)[y][:, None] - np.asarray(score)[~y][None, :]
    return ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size


def _cosine(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def _matched_cos_brute(H1, H2):
    """Mean cosine of the columns of H1 and H2 under the best one-to-one matching."""
    C = np.array([[_cosine(a, b) for b in H2.T] for a in H1.T])
    if C.shape[0] > C.shape[1]:
        C = C.T
    rows = range(C.shape[0])
    return max(
        np.mean([C[i, p[i]] for i in rows])
        for p in itertools.permutations(range(C.shape[1]), len(rows))
    )


# ── cnn_top2: conv_nodes, circuit_class, top_layer_inputs, load_top2 ──────────


def test_conv_nodes_are_the_roots_children_in_path_order():
    """conv_nodes: one node per followed classifier factor, ordered by path."""
    img = np.ones((4, 2))
    children = [_bft_node((k,), img, None) for k in (5, 0, 11, 2)]
    tree = _result(_bft_node((), img, None, layer_idx=1, kind="fc", children=children), np.zeros(4))
    got = cnn_top2.conv_nodes(tree)
    assert [node.path for node in got] == [(0,), (2,), (5,), (11,)]
    assert [node.factor_idx for node in got] == [0, 2, 5, 11]
    assert [node.path for node in tree.root.children] == [(5,), (0,), (11,), (2,)]


def test_circuit_class_recovers_the_planted_class_of_every_factor():
    """circuit_class: the class that carries most of the loading of the factor `node` follows
    (the column node.factor_idx of the root, not the node's position among the children)."""
    rng = np.random.default_rng(0)
    targets = np.repeat(np.arange(10), 6)
    planted = {0: 7, 3: 2, 5: 9, 8: 0}  # root factor -> class
    root_img = 0.02 * rng.random((60, 9))
    for k, c in planted.items():
        root_img[targets == c, k] = 1 + rng.random(6)
    children = [_bft_node((k,), np.ones((60, 2)), None) for k in planted]
    tree = _result(
        _bft_node((), root_img, None, layer_idx=1, kind="fc", children=children), targets
    )
    for node in children:
        assert cnn_top2.circuit_class(tree, node, targets) == planted[node.factor_idx]


def test_circuit_class_counts_total_loading_not_the_mean():
    """circuit_class: "carries most of the loading" is the class's summed loading: ten stimuli
    at 1 (total 10) outweigh two stimuli at 3 (total 6, larger mean)."""
    targets = np.array([4] * 10 + [1] * 2)
    root_img = np.zeros((12, 2))
    root_img[:10, 1] = 1.0
    root_img[10:, 1] = 3.0
    root_img[:, 0] = np.where(targets == 1, 1.0, 0.0)  # the other factor points at class 1
    node = _bft_node((1,), np.ones((12, 1)), None)
    tree = _result(_bft_node((), root_img, None, layer_idx=1, kind="fc", children=[node]), targets)
    assert cnn_top2.circuit_class(tree, node, targets) == 4


@pytest.mark.slow
def test_top_layer_inputs_of_the_default_cnn():
    """top_layer_inputs: [conv_in (M, 128, 4, 4), fc_in (M, 256)], the inputs of the last conv
    layer and of the classifier, equal to a plain forward pass of the SmallCNN."""
    torch.manual_seed(3)
    model = SmallCNN().eval()
    x = torch.randn(6, 3, 32, 32)
    conv_in, fc_in = cnn_top2.top_layer_inputs(model, x)
    assert conv_in.shape == (6, 128, 4, 4) and fc_in.shape == (6, 256)
    want_conv, want_fc = _top_inputs(model, x)
    np.testing.assert_allclose(conv_in, want_conv, atol=1e-5)
    np.testing.assert_allclose(fc_in, want_fc, atol=1e-5)


@pytest.mark.slow
def test_top_layer_inputs_keeps_every_image_in_order(narrow):
    """top_layer_inputs: all M images come back, in order, whatever the network predicts (no
    correctness filter), also across the batches of 256 and for a numpy array."""
    model = copy.deepcopy(narrow.model)
    x = _structured_images(60, seed=5).numpy()  # 300 images, two batches
    conv_in, fc_in = cnn_top2.top_layer_inputs(model, x)
    assert len(conv_in) == len(fc_in) == 300
    for rows in (slice(0, 40), slice(240, 300)):
        want_conv, want_fc = _top_inputs(model, x[rows])
        np.testing.assert_allclose(conv_in[rows], want_conv, atol=1e-5)
        np.testing.assert_allclose(fc_in[rows], want_fc, atol=1e-5)
    assert not model.training


def test_load_top2_reads_the_cache_or_names_the_script(sandbox):
    """load_top2: the dict main() writes (cnn_top2.pkl in the appendix cache); a missing cache
    raises and names the script that writes it."""
    with pytest.raises(FileNotFoundError, match="cnn_top2.py"):
        cnn_top2.load_top2()
    stored = {"tree": None, "targets": np.arange(3), "layer_names": ["features.12", "classifier"]}
    path = sandbox / "data" / "cache" / "appendix" / "cnn_top2.pkl"
    path.write_bytes(pickle.dumps(stored))
    got = cnn_top2.load_top2()
    assert got["layer_names"] == stored["layer_names"]
    np.testing.assert_array_equal(got["targets"], stored["targets"])


def test_top2_settings_are_the_experiments_last_two_layers():
    """Design choice: the 2-level CNN tree uses k [10, 14], branches [3, 14], the last two entries of
    the cnn_cifar experiment's settings."""
    assert cnn_top2.K_MAX == [10, 14] and cnn_top2.N_BRANCHES == [3, 14]
    settings = EXPERIMENTS["cnn_cifar"].trace
    assert cnn_top2.K_MAX == list(settings["k_max"])[-2:]
    assert cnn_top2.N_BRANCHES == list(settings["n_branches"])[-2:]
    assert cnn_top2.TOP_LAYERS == ["features.12", "classifier"]


def _planted_activations(n_cls=2, per=14, seed=0):
    """Three hand-made records (conv, conv, fc) whose classifier arbor has one block per class."""
    rng = np.random.default_rng(seed)
    C, C_in = 2 * n_cls, 4
    y = np.repeat(np.arange(n_cls), per)
    N = len(y)
    fc_in = 0.02 * rng.random((N, C))
    W_fc = -0.5 * np.ones((n_cls, C))
    for c in range(n_cls):
        fc_in[y == c, 2 * c : 2 * c + 2] += 1 + rng.random((per, 2))
        W_fc[c, 2 * c : 2 * c + 2] = 1 + rng.random(2)
    geometry = dict(stride=(1, 1), padding=(1, 1), dilation=(1, 1))
    records = [
        LayerRecord(
            "features.8",
            "features.8",
            "conv",
            rng.normal(size=(C_in, 3, 3, 3)),
            rng.random((N, 3, 8, 8)),
            geometry=geometry,
        ),
        LayerRecord(
            "features.12",
            "features.12",
            "conv",
            rng.normal(size=(C, C_in, 3, 3)),
            rng.random((N, C_in, 4, 4)),
            geometry=geometry,
        ),
        LayerRecord("classifier", "classifier", "fc", W_fc, fc_in),
    ]
    return Activations(
        layers=records,
        images=np.zeros((N, 1), np.float32),
        targets=y,
        labels_raw=y,
        confidences=np.ones(N, np.float32),
        index=np.arange(N),
    )


@pytest.mark.slow
def test_trace_top2_is_the_top_slice_of_the_deeper_tree():
    """trace_top2: the root is the classifier node (layer_idx 1) with its conv children
    (layer_idx 0); the trace runs from the output down, so both levels equal those of a trace
    of one more record. Design choice: k [10, 14], branches [3, 14], tau 0, average pooling,
    non-cumulative."""
    acts = _planted_activations()
    tree = cnn_top2.trace_top2(acts)
    root = tree.root
    assert root.layer_name == "classifier" and root.layer_idx == 1
    assert root.img_factors.shape == (acts.n, 2), "one classifier factor per planted class"
    kids = cnn_top2.conv_nodes(tree)
    assert [k.layer_name for k in kids] == ["features.12"] * 2
    assert [k.layer_idx for k in kids] == [0, 0] and not any(k.children for k in kids)
    assert sorted(cnn_top2.circuit_class(tree, k, acts.targets) for k in kids) == [0, 1]

    params = tree.params
    assert params["k_max"] == [10, 14] and params["n_branches"] == [3, 14]
    assert params["stimulus_threshold"] == 0.0 and params["conv_pool_method"] == "avg"
    assert params["weighting"] == "img_selectivity" and not params["cumulative_weights"]

    deeper = trace(acts, k_max=[2, 10, 14], n_branches=[1, 3, 14], conv_pool_method="avg")
    np.testing.assert_allclose(root.img_factors, deeper.root.img_factors, atol=1e-6)
    np.testing.assert_allclose(root.connection_factors, deeper.root.connection_factors, atol=1e-6)
    for mine, ref in zip(kids, sorted(deeper.root.children, key=lambda c: c.path)):
        assert mine.path == ref.path
        np.testing.assert_allclose(mine.img_factors, ref.img_factors, atol=1e-6)
        np.testing.assert_allclose(mine.stimulus_weights, ref.stimulus_weights, atol=1e-6)


def _top2_tree_and_bundle(seed=0, n=30):
    """A hand-built 2-level tree (root rank 2, children (4,) and (1,) of rank 3) and the bundle
    of the same tree: root first, then the children in path order, loadings on stim_idx, each
    factor rescaled and shifted (which leaves its correlation at 1)."""
    rng = np.random.default_rng(seed)
    kids = [_bft_node((k,), rng.random((n, 3)), None) for k in (4, 1)]
    root = _bft_node((), rng.random((n, 2)), None, layer_idx=1, kind="fc", children=kids)
    tree = _result(root, np.zeros(n))
    idx = np.arange(0, n, 2)
    ordered = [root, kids[1], kids[0]]
    bundle = {
        "nodes": [
            {"stim_idx": idx, "img_factors": 2.5 * nd.img_factors[idx] + 0.3} for nd in ordered
        ]
    }
    return tree, bundle, idx


def _planted_corr_column(a, r, seed):
    """A vector whose correlation with a is exactly r (a's centered direction plus noise
    orthogonal to it), offset so it stays positive."""
    rng = np.random.default_rng(seed)
    a0 = (a - a.mean()) / np.linalg.norm(a - a.mean())
    e = rng.normal(size=len(a))
    e -= e.mean()
    e -= (e @ a0) * a0
    e /= np.linalg.norm(e)
    return 3.0 + r * a0 + np.sqrt(1 - r**2) * e


def test_check_bundle_agreement_passes_when_the_tree_is_the_bundles(capsys):
    """check_bundle_agreement docstring: returns quietly when every node has the bundle's
    factors in the bundle's order (root first, then the children in path order; factor k's
    loadings on stim_idx correlated with the bundle's factor k; gain and offset do not
    matter)."""
    tree, bundle, _ = _top2_tree_and_bundle()
    assert cnn_top2.check_bundle_agreement(tree, bundle) is None
    capsys.readouterr()


def test_check_bundle_agreement_raises_on_another_rank(capsys):
    """check_bundle_agreement docstring: raises when a node's rank differs from the
    bundle's (one factor fewer or one more at a child)."""
    tree, bundle, _ = _top2_tree_and_bundle(seed=1)
    fewer = copy.deepcopy(bundle)
    fewer["nodes"][1]["img_factors"] = fewer["nodes"][1]["img_factors"][:, :2]
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, fewer)
    more = copy.deepcopy(bundle)
    extra = more["nodes"][2]["img_factors"][:, :1] + 1.0
    more["nodes"][2]["img_factors"] = np.hstack([more["nodes"][2]["img_factors"], extra])
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, more)
    capsys.readouterr()


@pytest.mark.parametrize("node", [0, 1, 2])
def test_check_bundle_agreement_raises_on_swapped_factors(node, capsys):
    """check_bundle_agreement docstring: raises when two factors of a node come out
    in another order than the bundle's (the mirror test names its sub-factors by factor
    index), at the root or at either child."""
    tree, bundle, _ = _top2_tree_and_bundle(seed=2)
    F = bundle["nodes"][node]["img_factors"]
    bundle["nodes"][node]["img_factors"] = F[:, [1, 0] + list(range(2, F.shape[1]))]
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, bundle)
    capsys.readouterr()


@pytest.mark.parametrize("r", [0.97, 0.85])
def test_check_bundle_agreement_thresholds_at_min_corr(r, capsys):
    """check_bundle_agreement: a factor must correlate at least min_corr with the bundle's
    factor of the same index. One factor of child (1,) is planted at correlation r: with
    min_corr between r and 1 it raises, with min_corr below r it passes."""
    tree, bundle, idx = _top2_tree_and_bundle(seed=3)
    child = sorted(tree.root.children, key=lambda c: c.path)[0]
    assert child.path == (1,)
    planted = _planted_corr_column(child.img_factors[idx, 2], r, seed=4)
    assert np.corrcoef(planted, child.img_factors[idx, 2])[0, 1] == pytest.approx(r)
    bundle["nodes"][1]["img_factors"][:, 2] = planted
    assert cnn_top2.check_bundle_agreement(tree, bundle, min_corr=r - 0.02) is None
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, bundle, min_corr=r + 0.02)
    # the default threshold: a correlation of 0.97 is accepted, 0.85 is not
    if r > cnn_top2.MIN_BUNDLE_CORR:
        assert cnn_top2.check_bundle_agreement(tree, bundle) is None
    else:
        with pytest.raises(ValueError):
            cnn_top2.check_bundle_agreement(tree, bundle)
    capsys.readouterr()


def _signed_top2_tree_and_bundle(seed=0, n=30, neg_ranks=(1, 2, 2)):
    """The tree and bundle of _top2_tree_and_bundle with inhibitory loadings on every node as
    well (ranks neg_ranks for root, child (1,), child (4,)), stored in the bundle rescaled and
    shifted like the excitatory ones."""
    tree, bundle, idx = _top2_tree_and_bundle(seed=seed, n=n)
    rng = np.random.default_rng(seed + 100)
    kids = sorted(tree.root.children, key=lambda c: c.path)
    for i, (nd, k) in enumerate(zip([tree.root] + kids, neg_ranks)):
        nd.neg_img_factors = rng.random((n, k))
        bundle["nodes"][i]["neg_img_factors"] = 0.7 * nd.neg_img_factors[idx] + 1.1
    return tree, bundle, idx


def test_check_bundle_agreement_passes_on_both_signs(capsys):
    """check_bundle_agreement docstring: per node and sign, factor k's loadings correlate with
    the bundle's factor k; a tree whose excitatory and inhibitory factors are both the bundle's
    (up to gain and offset) passes."""
    tree, bundle, _ = _signed_top2_tree_and_bundle(seed=5)
    assert cnn_top2.check_bundle_agreement(tree, bundle) is None
    capsys.readouterr()


@pytest.mark.parametrize("node", [0, 1, 2])
def test_check_bundle_agreement_raises_on_swapped_inhibitory_factors(node, capsys):
    """check_bundle_agreement docstring: the mirror test adds inhibitory factor k to excitatory
    factor k, so inhibitory factors in another order raise even when every excitatory factor
    agrees (root, child (1,) or child (4,))."""
    tree, bundle, _ = _signed_top2_tree_and_bundle(seed=6, neg_ranks=(2, 2, 3))
    F = bundle["nodes"][node]["neg_img_factors"]
    bundle["nodes"][node]["neg_img_factors"] = F[:, [1, 0] + list(range(2, F.shape[1]))]
    # the excitatory side alone still agrees
    exc_only = copy.deepcopy(bundle)
    tree_exc = copy.deepcopy(tree)
    for nd in [tree_exc.root] + list(tree_exc.root.children):
        nd.neg_img_factors = None
    for st in exc_only["nodes"]:
        del st["neg_img_factors"]
    assert cnn_top2.check_bundle_agreement(tree_exc, exc_only) is None
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, bundle)
    capsys.readouterr()


def test_check_bundle_agreement_raises_on_another_inhibitory_rank(capsys):
    """check_bundle_agreement docstring: the inhibitory factors must have the bundle's rank too
    (one fewer or one more at a child raises; the excitatory ranks agree)."""
    tree, bundle, _ = _signed_top2_tree_and_bundle(seed=7)
    fewer = copy.deepcopy(bundle)
    fewer["nodes"][1]["neg_img_factors"] = fewer["nodes"][1]["neg_img_factors"][:, :1]
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, fewer)
    more = copy.deepcopy(bundle)
    F = more["nodes"][2]["neg_img_factors"]
    more["nodes"][2]["neg_img_factors"] = np.hstack([F, F[:, :1] + 1.0])
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, more)
    capsys.readouterr()


@pytest.mark.parametrize("node", [0, 1, 2])
@pytest.mark.parametrize("side", ["tree", "bundle"])
def test_check_bundle_agreement_raises_on_inhibitory_factors_on_one_side(side, node, capsys):
    """check_bundle_agreement: inhibitory factors present at the tree node but not the bundle
    node, or the other way round, raise ValueError."""
    tree, bundle, _ = _signed_top2_tree_and_bundle(seed=8)
    if side == "tree":
        del bundle["nodes"][node]["neg_img_factors"]
    else:
        nd = [tree.root] + sorted(tree.root.children, key=lambda c: c.path)
        nd[node].neg_img_factors = None
    with pytest.raises(ValueError):
        cnn_top2.check_bundle_agreement(tree, bundle)
    capsys.readouterr()


def test_check_bundle_agreement_skips_a_sign_absent_on_both_sides(capsys):
    """check_bundle_agreement: a sign absent on both sides is skipped. Inhibitory factors on no
    node pass (the bundle may also carry an explicit None); inhibitory factors missing on both
    sides at one node only, while the others agree, pass as well."""
    tree, bundle, _ = _top2_tree_and_bundle(seed=9)
    assert cnn_top2.check_bundle_agreement(tree, bundle) is None
    for st in bundle["nodes"]:
        st["neg_img_factors"] = None
    assert cnn_top2.check_bundle_agreement(tree, bundle) is None
    tree, bundle, _ = _signed_top2_tree_and_bundle(seed=9)
    tree.root.neg_img_factors = None
    del bundle["nodes"][0]["neg_img_factors"]
    assert cnn_top2.check_bundle_agreement(tree, bundle) is None
    capsys.readouterr()


# ── cnn_full_tree: worst_bundle_corr, trace_full ──────────────────────────────


def _chain_tree(n=40, seed=0):
    """Root with two children, the first with one child of its own; random loadings."""
    rng = np.random.default_rng(seed)
    leaf = _bft_node((0, 0), rng.random((n, 3)), None)
    kids = [
        _bft_node((0,), rng.random((n, 4)), None, layer_idx=1, children=[leaf]),
        _bft_node((1,), rng.random((n, 2)), None, layer_idx=1),
    ]
    root = _bft_node((), rng.random((n, 3)), None, layer_idx=2, kind="fc", children=kids)
    return _result(root, np.zeros(n))


def _bundle_of(tree, idx):
    return {
        "nodes": [
            {"path": list(n.path), "stim_idx": idx, "img_factors": n.img_factors[idx].copy()}
            for n in tree.nodes()
        ]
    }


def test_worst_bundle_corr_is_one_for_the_trees_own_loadings():
    """worst_bundle_corr: 1 when every node's loadings are the bundle's (on stim_idx), also when
    the bundle rescales a factor."""
    tree = _chain_tree()
    idx = np.arange(1, 40, 3)
    bundle = _bundle_of(tree, idx)
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(1.0)
    bundle["nodes"][1]["img_factors"][:, 2] *= 7.5
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(1.0)


@pytest.mark.parametrize("r", [0.9, 0.25, -0.6])
def test_worst_bundle_corr_finds_the_planted_worst_factor(r):
    """worst_bundle_corr: the smallest correlation of a factor's loadings with the bundle's,
    over all nodes: one factor of one node planted at correlation r, all others at 1."""
    tree = _chain_tree(seed=1)
    idx = np.arange(40)
    bundle = _bundle_of(tree, idx)
    rng = np.random.default_rng(2)
    a = tree.nodes()[3].img_factors[:, 1]  # the leaf (0, 0), factor 1
    a0 = (a - a.mean()) / np.linalg.norm(a - a.mean())
    e = rng.normal(size=40)
    e -= e.mean() + (e - e.mean()) @ a0 * a0
    e /= np.linalg.norm(e)
    assert bundle["nodes"][3]["path"] == [0, 0]
    bundle["nodes"][3]["img_factors"][:, 1] = 3.0 + r * a0 + np.sqrt(1 - r**2) * e
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(r, abs=1e-9)


def test_worst_bundle_corr_ignores_bundle_nodes_that_were_not_traced():
    """worst_bundle_corr: the bundle of the experiment holds more nodes than this tree (it
    follows 3 conv4 factors, the tree here 1); only the traced paths are compared."""
    tree = _chain_tree(seed=3)
    idx = np.arange(40)
    bundle = _bundle_of(tree, idx)
    rng = np.random.default_rng(4)
    extra = {"path": [1, 0], "stim_idx": idx, "img_factors": rng.random((40, 6))}
    bundle["nodes"].insert(2, extra)
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(1.0)


def test_worst_bundle_corr_raises_on_missing_node_or_other_rank():
    """worst_bundle_corr: raises when a traced node is missing in the bundle or its rank
    differs there."""
    tree = _chain_tree(seed=5)
    idx = np.arange(40)
    missing = _bundle_of(tree, idx)
    del missing["nodes"][2]
    with pytest.raises(ValueError):
        cnn_full_tree.worst_bundle_corr(tree, missing)
    other_rank = _bundle_of(tree, idx)
    other_rank["nodes"][1]["img_factors"] = other_rank["nodes"][1]["img_factors"][:, :3]
    with pytest.raises(ValueError):
        cnn_full_tree.worst_bundle_corr(tree, other_rank)


def test_trace_full_arguments(monkeypatch):
    """Design choice: the CIFAR full tree keeps the experiment's trace arguments except branches
    [1, 1, 1, 1, 14] (the runner: [1, 1, 1, 3, 14]); n_jobs=3 goes through
    factorization_params; non-cumulative (the default)."""
    calls = []
    monkeypatch.setattr(cnn_full_tree, "trace", lambda acts, **kw: calls.append((acts, kw)) or "T")
    acts = object()
    assert cnn_full_tree.trace_full(acts) == "T"
    (got_acts, kw), settings = calls[0], EXPERIMENTS["cnn_cifar"].trace
    assert got_acts is acts
    assert list(kw["k_max"]) == [6, 7, 7, 10, 14] == list(settings["k_max"])
    assert list(kw["n_branches"]) == [1, 1, 1, 1, 14]
    assert list(settings["n_branches"]) == [1, 1, 1, 3, 14]
    assert kw["factorization_params"] == {"n_jobs": 3}
    assert not kw.get("cumulative_weights", False)
    for key in ("conv_pool_method", "stimulus_threshold", "weighting"):
        assert kw[key] == settings[key], key
    assert "n_jobs" not in kw


# ── cnn_subfactors: mirror_correlations, best_other, rgb, the projections ─────


def test_mirror_correlations_match_corrcoef_of_the_stacked_columns():
    """mirror_correlations: F[a, b] is the correlation of factor a on the originals with factor
    b on the mirrors, shape (K, K)."""
    rng = np.random.default_rng(0)
    orig, flip = rng.random((50, 4)), rng.random((50, 4))
    flip[:, 2] += 2 * orig[:, 0]
    F = cnn_subfactors.mirror_correlations(orig, flip)
    assert F.shape == (4, 4)
    full = np.corrcoef(np.hstack([orig, flip]), rowvar=False)
    np.testing.assert_allclose(F, full[:4, 4:], atol=1e-12)
    # rows are the originals: swapping the two arguments transposes F
    np.testing.assert_allclose(cnn_subfactors.mirror_correlations(flip, orig), F.T, atol=1e-12)


def test_mirror_correlations_planted_left_right_pair():
    """Module docstring: a left/right-coded pair (a, b) shows up as low F[a, a] and high
    F[a, b]; mirror-invariant factors have F[a, a] near 1. best_other picks the partner."""
    rng = np.random.default_rng(1)
    orig = rng.random((80, 6))
    flip = orig.copy()
    flip[:, [2, 5]] = orig[:, [5, 2]]  # factors 2 and 5 trade places under the mirror
    F = cnn_subfactors.mirror_correlations(orig, flip)
    for k in (0, 1, 3, 4):
        assert F[k, k] == pytest.approx(1.0)
    assert F[2, 5] == pytest.approx(1.0) and F[5, 2] == pytest.approx(1.0)
    assert F[2, 2] == pytest.approx(np.corrcoef(orig[:, 2], orig[:, 5])[0, 1])
    assert abs(F[2, 2]) < 0.4
    assert cnn_subfactors.best_other(F, 2) == (5, pytest.approx(1.0))
    assert cnn_subfactors.best_other(F, 5) == (2, pytest.approx(1.0))


def test_mirror_correlations_ignore_gain_and_offset():
    """mirror_correlations: a correlation, so a positive gain or an offset of a factor changes
    nothing."""
    rng = np.random.default_rng(2)
    orig, flip = rng.random((40, 3)), rng.random((40, 3))
    F = cnn_subfactors.mirror_correlations(orig, flip)
    F2 = cnn_subfactors.mirror_correlations(orig * [3.0, 0.2, 11.0], flip * [0.5, 7.0, 1.0] + 4.0)
    np.testing.assert_allclose(F2, F, atol=1e-10)


def test_best_other_never_returns_the_factor_itself():
    """best_other: (factor, correlation) of the factor other than k whose mirrored loading
    follows k best, also when F[k, k] is the row's largest entry or all others are negative."""
    F = np.array([[0.9, 0.2, 0.5], [-0.3, 1.0, -0.8], [0.1, 0.7, 0.95]])
    assert cnn_subfactors.best_other(F, 0) == (2, 0.5)
    assert cnn_subfactors.best_other(F, 1) == (0, -0.3)
    assert cnn_subfactors.best_other(F, 2) == (1, 0.7)
    k, corr = cnn_subfactors.best_other(F, 0)
    assert isinstance(k, int) and isinstance(corr, float)


def test_rgb_undoes_the_cifar_normalization():
    """rgb: a normalized (3, H, W) stimulus as an (H, W, 3) image in [0, 1]."""
    rng = np.random.default_rng(0)
    raw = rng.random((5, 7, 3))
    mean, std = np.array(CIFAR10_MEAN), np.array(CIFAR10_STD)
    normalized = ((raw - mean) / std).transpose(2, 0, 1)
    got = cnn_subfactors.rgb(normalized)
    assert got.shape == (5, 7, 3)
    np.testing.assert_allclose(got, raw, atol=1e-12)
    clipped = cnn_subfactors.rgb(normalized * 5)
    assert clipped.min() >= 0 and clipped.max() <= 1


@pytest.mark.slow
def test_project_originals_and_mirrors(narrow, monkeypatch, sandbox):
    """project_originals_and_mirrors: orig is the projection of the stimuli, flip that of their
    horizontal mirrors (the last axis reversed), both by the non-cumulative rule; the result is
    cached as cnn_proj.pkl and read from there on the next call."""
    model = copy.deepcopy(narrow.model)
    monkeypatch.setattr(cnn_subfactors, "load_cnn_model", lambda: model)
    images = narrow.X[:40].numpy()
    tree = _cnn_tree(model, narrow.pred[:40], seed=0)
    got = cnn_subfactors.project_originals_and_mirrors(tree, images)
    assert set(got) == {"orig", "flip"}

    mirrored = np.stack([[channel[:, ::-1] for channel in image] for image in images])
    for name, x in (("orig", images), ("flip", mirrored)):
        want = project_stimuli_onto_tree(tree, _top_inputs(model, x), cumulative_weights=False)
        np.testing.assert_allclose(got[name].img_factors, want.img_factors, rtol=1e-5, atol=1e-7)
        for mine, ref in zip(got[name].children, want.children):
            assert mine.path == ref.path
            np.testing.assert_allclose(mine.img_factors, ref.img_factors, rtol=1e-5, atol=1e-7)
    assert not np.allclose(got["orig"].img_factors, got["flip"].img_factors)

    assert (sandbox / "data" / "cache" / "appendix" / "cnn_proj.pkl").exists()
    again = cnn_subfactors.project_originals_and_mirrors(tree, images[:3])
    np.testing.assert_array_equal(again["orig"].img_factors, got["orig"].img_factors)


def _write_top2(sandbox, tree, images, targets, test_index):
    path = sandbox / "data" / "cache" / "appendix"
    path.mkdir(parents=True, exist_ok=True)
    top2 = dict(
        tree=tree,
        images=images,
        targets=targets,
        test_index=test_index,
        layer_names=["features.12", "classifier"],
    )
    (path / "cnn_top2.pkl").write_bytes(pickle.dumps(top2))


@pytest.mark.slow
def test_cnn_subfactors_main_writes_the_stored_layout(narrow, monkeypatch, sandbox):
    """Must hold: the script's JSON has the keys of the stored one. Per conv node (path order):
    its class, flip_self = diag F and flip_best_other, with F the mirror correlations of the
    projected loadings over the stimuli of the circuit's class."""
    model = copy.deepcopy(narrow.model)
    monkeypatch.setattr(cnn_subfactors, "load_cnn_model", lambda: model)
    images, targets = narrow.X[:120].numpy(), narrow.pred[:120]
    tree = _cnn_tree(model, targets, seed=1)
    _write_top2(sandbox, tree, images, targets, np.arange(120))
    cnn_subfactors.main(["--out", str(sandbox)])
    got = json.loads((sandbox / "logs/results/appendix/cnn_subfactors.json").read_text())

    stored = _stored("cnn_subfactors")
    assert len(got) == len(tree.root.children) == 3
    assert all(set(entry) == set(stored[0]) for entry in got)
    assert [entry["node"] for entry in got] == [0, 1, 2]

    proj = {
        name: project_stimuli_onto_tree(tree, _top_inputs(model, x), cumulative_weights=False)
        for name, x in (("orig", images), ("flip", images[:, :, :, ::-1]))
    }
    for i, entry in enumerate(got):
        k_root = tree.root.children[i].factor_idx
        sums = [tree.root.img_factors[targets == c, k_root].sum() for c in range(10)]
        cls = int(np.argmax(sums))
        assert entry["class"] == CIFAR10_CLASSES[cls]
        on = targets == cls
        a = proj["orig"].children[i].img_factors[on]
        b = proj["flip"].children[i].img_factors[on]
        K = a.shape[1]
        F = np.corrcoef(np.hstack([a, b]), rowvar=False)[:K, K:]
        np.testing.assert_allclose(entry["flip_self"], np.diag(F), atol=0.0051)
        assert len(entry["flip_best_other"]) == K
        for k, (k_other, corr) in enumerate(entry["flip_best_other"]):
            assert k_other != k
            assert corr == pytest.approx(np.delete(F[k], k).max(), abs=0.0051)
            assert F[k, k_other] == pytest.approx(np.delete(F[k], k).max(), abs=1e-6)


def test_stored_cnn_subfactors_layout():
    """Stored cnn_subfactors.json: one entry per circuit, numbered in order, a CIFAR-10 class
    each, K <= 10 correlations in [-1, 1], and no factor listed as its own best other."""
    stored = _stored("cnn_subfactors")
    assert [entry["node"] for entry in stored] == list(range(len(stored)))
    assert len(stored) <= cnn_top2.K_MAX[1]
    for entry in stored:
        assert entry["class"] in CIFAR10_CLASSES
        K = len(entry["flip_self"])
        assert 1 <= K <= cnn_top2.K_MAX[0] and len(entry["flip_best_other"]) == K
        assert all(-1 <= v <= 1 for v in entry["flip_self"])
        for k, (k_other, corr) in enumerate(entry["flip_best_other"]):
            assert k_other != k and 0 <= k_other < K and -1 <= corr <= 1


# ── cnn_subcircuit_prune: groups, drive profiles ──────────────────────────────


def test_preference_groups_are_the_extreme_thirds_of_the_log_ratio():
    """preference_groups: the third of the images that prefer a (largest load_a / load_b) and
    the third that prefer b, each M // 3 rows, strongest preference first."""
    rng = np.random.default_rng(0)
    loadings = rng.random((31, 5)) + 0.01
    groups = cnn_subcircuit_prune.preference_groups(loadings, 3, 1)
    ratio = loadings[:, 3] / loadings[:, 1]
    by_ratio = sorted(range(31), key=lambda i: ratio[i])
    assert set(groups) == {"a", "b"}
    assert list(groups["a"]) == by_ratio[::-1][:10]
    assert list(groups["b"]) == by_ratio[:10]
    assert not set(groups["a"]) & set(groups["b"])


def test_preference_groups_swap_with_the_pair():
    """preference_groups: exchanging a and b exchanges the two groups."""
    rng = np.random.default_rng(1)
    loadings = rng.random((24, 4)) + 0.01
    ab = cnn_subcircuit_prune.preference_groups(loadings, 0, 2)
    ba = cnn_subcircuit_prune.preference_groups(loadings, 2, 0)
    np.testing.assert_array_equal(ab["a"], ba["b"])
    np.testing.assert_array_equal(ab["b"], ba["a"])


def test_preference_groups_with_zero_loadings():
    """preference_groups Notes: an image whose two loadings are 0 scores 0, between the images
    that prefer a and those that prefer b; a loading of 0 on one factor alone is a preference
    for the other (no division by zero)."""
    loadings = np.zeros((9, 3))
    loadings[[0, 4, 7], 0] = [2.0, 1.0, 3.0]  # prefer a = 0, b loading 0
    loadings[[1, 2, 8], 2] = [1.0, 5.0, 0.5]  # prefer b = 2, a loading 0
    groups = cnn_subcircuit_prune.preference_groups(loadings, 0, 2)
    assert list(groups["a"]) == [7, 0, 4]
    assert list(groups["b"]) == [2, 1, 8]


def test_mean_over_draws():
    """mean_over_draws: per group, the mean accuracy over the random draws."""
    draws = [{"a": 0.5, "b": 1.0}, {"a": 0.25, "b": 0.0}, {"a": 0.75, "b": 0.5}]
    got = cnn_subcircuit_prune.mean_over_draws(draws)
    assert got == {"a": pytest.approx(0.5), "b": pytest.approx(0.5)}
    assert all(isinstance(v, float) for v in got.values())


def test_print_drops_prints_baseline_minus_pruned(capsys):
    """print_drops: one line per ranking with the accuracy drop of every group at one level."""
    res = {
        "baseline": {"a": 0.9, "b": 0.8},
        "runs": {"own": {4: {"a": 0.4, "b": 0.85}}, "random": {4: {"a": 0.9, "b": 0.7}}},
    }
    cnn_subcircuit_prune.print_drops("n=4", res, 4)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert "own" in lines[0] and "a:+0.50" in lines[0] and "b:-0.05" in lines[0]
    assert "random" in lines[1] and "a:+0.00" in lines[1] and "b:+0.10" in lines[1]


def _factor_blocks(seed, K, C, C_in):
    """Connection factors as (K, C, C_in, 3, 3) blocks and as the node's (n_weights, K) matrix."""
    blocks = np.random.default_rng(seed).random((K, C, C_in, 3, 3))
    return blocks, blocks.reshape(K, -1).T.copy()


def test_channel_drive_is_the_arbor_mass_per_output_channel():
    """channel_drive: (n_channels,) arbor mass of factor k per output channel, positive plus
    negative; a factor without a negative counterpart counts the positive part alone."""
    pos, conn = _factor_blocks(0, 4, 6, 5)
    neg, neg_conn = _factor_blocks(1, 2, 6, 5)
    img = np.ones((3, 4))
    plain = _bft_node((0,), img, conn)
    for k in range(4):
        got = cnn_subcircuit_prune.channel_drive(plain, k, 6)
        np.testing.assert_allclose(got, pos[k].sum((1, 2, 3)), rtol=1e-12)
    signed = _bft_node((0,), img, conn, neg=neg_conn)
    np.testing.assert_allclose(
        cnn_subcircuit_prune.channel_drive(signed, 1, 6),
        pos[1].sum((1, 2, 3)) + neg[1].sum((1, 2, 3)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        cnn_subcircuit_prune.channel_drive(signed, 3, 6), pos[3].sum((1, 2, 3)), rtol=1e-12
    )


def test_connection_is_positive_plus_negative_and_leaves_the_node():
    """connection: (n_weights,) connection factor k, positive plus negative; the node's factors
    are not changed."""
    pos, conn = _factor_blocks(2, 3, 4, 2)
    neg, neg_conn = _factor_blocks(3, 2, 4, 2)
    node = _bft_node((0,), np.ones((3, 3)), conn, neg=neg_conn)
    before = conn.copy()
    np.testing.assert_allclose(
        cnn_subcircuit_prune.connection(node, 0), (pos[0] + neg[0]).ravel(), rtol=1e-12
    )
    np.testing.assert_allclose(cnn_subcircuit_prune.connection(node, 2), pos[2].ravel(), rtol=1e-12)
    np.testing.assert_array_equal(node.connection_factors, before)
    plain = _bft_node((0,), np.ones((3, 3)), conn)
    np.testing.assert_allclose(cnn_subcircuit_prune.connection(plain, 1), pos[1].ravel())


@pytest.mark.slow
def test_held_out_loadings_project_through_one_circuit(narrow, sandbox):
    """held_out_loadings: (M, K) loadings of the held-out images on the factors of one conv
    node: those of that child in a projection of the whole tree (a child depends only on its
    parent). Cached per node; the tree keeps all its children."""
    model = copy.deepcopy(narrow.model)
    tree = _cnn_tree(model, narrow.pred[:60], seed=2)
    x_held = _top_inputs(model, narrow.X[100:130])
    want = project_stimuli_onto_tree(tree, x_held, cumulative_weights=False)
    for node_i in (0, 2):
        node = tree.root.children[node_i]
        got = cnn_subcircuit_prune.held_out_loadings(tree, node, node_i, x_held)
        assert got.shape == (30, node.img_factors.shape[1])
        np.testing.assert_allclose(got, want.children[node_i].img_factors, rtol=1e-5, atol=1e-7)
        assert (sandbox / f"data/cache/appendix/cnn_heldproj_node{node_i}.npy").exists()
    assert len(tree.root.children) == 3
    other = _top_inputs(model, narrow.X[:5])
    cached = cnn_subcircuit_prune.held_out_loadings(tree, tree.root.children[0], 0, other)
    np.testing.assert_allclose(cached, want.children[0].img_factors, rtol=1e-5, atol=1e-7)


# ── cnn_subcircuit_prune: the two pruning sweeps against a pruned copy ─────────


def _prune_case(narrow, seed):
    """Model, labels, the held-out images of the most predicted class and their groups."""
    model = copy.deepcopy(narrow.model)
    y_all = _labels_with_errors(narrow.pred, seed)
    cls = int(np.bincount(narrow.pred).argmax())
    held = np.flatnonzero(y_all == cls)[2:]  # the first two stand for traced stimuli
    rng = np.random.default_rng(seed)
    rows = rng.permutation(len(held))
    third = len(held) // 3
    groups = {"a": rows[:third], "b": rows[third : 2 * third]}
    return model, y_all, cls, held, groups


def _group_accuracy(model, X, y_all, cls, held, groups):
    """Accuracy of every group by a forward pass of `model` on the group's images."""
    held_x = X[held]
    sets = {
        "a": held_x[groups["a"]],
        "b": held_x[groups["b"]],
        "flip_a": held_x[groups["a"]].flip(-1),
        "flip_b": held_x[groups["b"]].flip(-1),
        "all_cls_heldout": held_x,
    }
    acc = {g: float((_predict(model, x) == cls).mean()) for g, x in sets.items()}
    other = y_all != cls
    acc["other_classes"] = float((_predict(model, X[other]) == y_all[other]).mean())
    return acc


# Mode conv4 takes its accuracies as float32 means (as the stored JSONs hold them, e.g.
# 0.9097744226455688), mode fc as float64; 1e-6 is far below one image of a group (1 / n).
ACC_TOL = 1e-6


def _assert_accuracies(got, want, context):
    assert set(got) == set(want), context
    for g in want:
        assert got[g] == pytest.approx(want[g], abs=ACC_TOL), (context, g)


@pytest.mark.slow
def test_prune_classifier_matches_a_pruned_copy_of_the_model(narrow):
    """prune_classifier (mode fc): pruning zeros the classifier weights W[class, c] of the top n
    channels of a ranking: own (drive of a), sibling (drive of b), class (the classifier
    node's factor on the class's row). Group accuracies are those of the pruned network on
    a / b, their mirrors, all held-out images of the class and the other classes; the model
    itself is left as it was."""
    model, y_all, cls, held, groups = _prune_case(narrow, seed=0)
    state = copy.deepcopy(model.state_dict())
    C, C_in = CHANNELS[3], CHANNELS[2]
    pos, conn = _factor_blocks(5, 5, C, C_in)
    neg, neg_conn = _factor_blocks(6, 2, C, C_in)
    node = _bft_node((2,), np.ones((4, 5)), conn, neg=neg_conn)
    rng = np.random.default_rng(7)
    root_blocks = rng.random((4, 10, C))  # (K0, classes, channels)
    root = _bft_node(
        (), np.ones((4, 4)), root_blocks.reshape(4, -1).T, layer_idx=1, kind="fc", children=[node]
    )
    a, b = 1, 3  # a has a negative factor, b does not
    x_held = _top_inputs(model, narrow.X[held])
    res = cnn_subcircuit_prune.prune_classifier(
        model, _result(root, np.zeros(4)), node, 6, cls, a, b, narrow.X, y_all, held, groups, x_held
    )

    # the layout of the stored results
    stored = _stored("cnn_fc_prune_7_6v7")
    assert set(res) == set(stored)
    assert set(res["runs"]) == set(stored["runs"]) == {"own", "sibling", "class", "random"}
    assert (res["node"], res["class"], res["a"], res["b"]) == (6, cls, a, b)
    assert res["n_held"] == len(held)
    third = len(held) // 3
    assert res["group_sizes"] == dict(zip(GROUPS, [third] * 4 + [len(held)]))
    for method in res["runs"]:
        assert list(res["runs"][method]) == [2, 4, 8, 16, 32, 64]

    # the rankings, from the factor blocks
    drive_a = pos[a].sum((1, 2, 3)) + neg[a].sum((1, 2, 3))
    drive_b = pos[b].sum((1, 2, 3))
    rankings = {"own": drive_a, "sibling": drive_b, "class": root_blocks[2, cls]}
    assert res["drive_cos_ab"] == pytest.approx(_cosine(drive_a, drive_b), rel=1e-9)

    # accuracies: a forward pass of a copy with the pruned classifier row
    _assert_accuracies(
        res["baseline"], _group_accuracy(model, narrow.X, y_all, cls, held, groups), "baseline"
    )
    for method, rank in rankings.items():
        for n in (2, 4, 8, 16, 32, 64):
            pruned = copy.deepcopy(model)
            top = sorted(range(C), key=lambda c: -rank[c])[:n]
            with torch.no_grad():
                pruned.classifier.weight[cls, top] = 0
            want = _group_accuracy(pruned, narrow.X, y_all, cls, held, groups)
            _assert_accuracies(res["runs"][method][n], want, (method, n))

    # with all 32 channels pruned every ranking, also every random draw, gives the same network
    for n in (32, 64):
        _assert_accuracies(res["runs"]["random"][n], res["runs"]["own"][n], ("random", n))
    for n in (2, 4, 8, 16):
        assert all(0 <= v <= 1 for v in res["runs"]["random"][n].values())
    # pruning the class's own row cannot help the class's images against an unpruned row
    assert res["runs"]["own"][32]["all_cls_heldout"] <= res["baseline"]["all_cls_heldout"]

    for key, value in model.state_dict().items():
        assert torch.equal(value, state[key]), key


@pytest.mark.slow
def test_prune_conv4_matches_a_pruned_copy_of_the_model(narrow):
    """prune_conv4 (mode conv4): zeros the top fraction of the conv4 weights by a ranking: own
    (connection factor a, positive plus negative), sibling (b), contrast (a - b), class (all
    factors of the node). Accuracies are those of the pruned network; afterwards the conv
    weights are the unpruned ones again."""
    model, y_all, cls, held, groups = _prune_case(narrow, seed=1)
    state = copy.deepcopy(model.state_dict())
    C, C_in = CHANNELS[3], CHANNELS[2]
    pos, conn = _factor_blocks(8, 4, C, C_in)
    neg, neg_conn = _factor_blocks(9, 2, C, C_in)
    node = _bft_node((0,), np.ones((4, 4)), conn, neg=neg_conn)
    a, b = 0, 2
    res = cnn_subcircuit_prune.prune_conv4(
        model, node, 3, cls, a, b, "features.12", narrow.X, y_all, held, groups
    )

    stored = _stored("cnn_conv4_prune_7_6v7")
    n_w = C * C_in * 9
    assert set(res) == set(stored)
    assert set(res["runs"]) == set(stored["runs"])
    assert (res["node"], res["class"], res["a"], res["b"]) == (3, cls, a, b)
    assert res["n_held"] == len(held) and res["n_weights"] == n_w
    third = len(held) // 3
    assert res["group_sizes"] == dict(zip(GROUPS, [third] * 4 + [len(held)]))
    fractions = [float(f) for f in stored["runs"]["own"]]
    for method in res["runs"]:
        assert list(res["runs"][method]) == fractions

    own, sibling = pos[a] + neg[a], pos[b]
    rankings = {
        "own": own,
        "sibling": sibling,
        "contrast": own - sibling,
        "class": pos.sum(0) + neg.sum(0),
    }
    assert res["conn_cos_ab"] == pytest.approx(_cosine(own.ravel(), sibling.ravel()), rel=1e-9)

    _assert_accuracies(
        res["baseline"], _group_accuracy(model, narrow.X, y_all, cls, held, groups), "baseline"
    )
    changed = 0
    for method, rank in rankings.items():
        for fraction in fractions:
            n = int(round(fraction * n_w))
            threshold = np.sort(rank.ravel())[-n]
            pruned = copy.deepcopy(model)
            with torch.no_grad():
                pruned.features[12].weight[torch.as_tensor(rank >= threshold)] = 0
            assert int((pruned.features[12].weight == 0).sum()) == n
            want = _group_accuracy(pruned, narrow.X, y_all, cls, held, groups)
            _assert_accuracies(res["runs"][method][fraction], want, (method, fraction))
            changed += want != res["baseline"]
    assert changed > 0, "no pruning level changed an accuracy: the case tests nothing"
    for fraction in fractions:
        assert all(0 <= v <= 1 for v in res["runs"]["random"][fraction].values())

    for key, value in model.state_dict().items():
        assert torch.equal(value, state[key]), key


@pytest.mark.slow
def test_prune_conv4_raises_when_the_node_is_not_the_layers(narrow):
    """prune_conv4: raises when the node's connection factors do not have one entry per weight
    of the layer."""
    model, y_all, cls, held, groups = _prune_case(narrow, seed=2)
    _, conn = _factor_blocks(0, 3, CHANNELS[3], CHANNELS[2] - 1)
    node = _bft_node((0,), np.ones((4, 3)), conn)
    with pytest.raises(ValueError):
        cnn_subcircuit_prune.prune_conv4(
            model, node, 0, cls, 0, 1, "features.12", narrow.X, y_all, held, groups
        )


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["fc", "conv4"])
def test_cnn_subcircuit_prune_main_on_a_synthetic_test_set(narrow, monkeypatch, sandbox, mode):
    """main: writes cnn_{fc,conv4}_prune_<node>_<a>v<b>.json with the keys of the stored one;
    the node is the root's child in path order, the class its circuit's, and the held-out
    images are the class's test images outside the traced population (test_index)."""
    model = copy.deepcopy(narrow.model)
    y_all = _labels_with_errors(narrow.pred, seed=3)
    traced = np.arange(0, len(y_all), 4)
    tree = _cnn_tree(model, y_all[traced], seed=4)
    _write_top2(sandbox, tree, narrow.X[traced].numpy(), y_all[traced], traced)
    monkeypatch.setattr(cnn_subcircuit_prune, "load_cnn_model", lambda: model)
    monkeypatch.setattr(cnn_subcircuit_prune, "cifar_test_set", lambda: (narrow.X, y_all))

    cnn_subcircuit_prune.main([mode, "1", "0", "3", "--out", str(sandbox)])
    path = sandbox / "logs/results/appendix" / f"cnn_{mode}_prune_1_0v3.json"
    got = json.loads(path.read_text())
    stored = _stored(f"cnn_{mode}_prune_7_6v7")
    assert set(got) == set(stored)
    assert set(got["runs"]) == set(stored["runs"])
    assert list(got["runs"]["own"]) == list(stored["runs"]["own"])
    assert set(got["baseline"]) == set(stored["baseline"])

    node = sorted(tree.root.children, key=lambda c: c.path)[1]
    sums = [tree.root.img_factors[y_all[traced] == c, node.factor_idx].sum() for c in range(10)]
    cls = int(np.argmax(sums))
    held = np.array([i for i in np.flatnonzero(y_all == cls) if i not in set(traced.tolist())])
    assert (got["node"], got["class"], got["a"], got["b"]) == (1, cls, 0, 3)
    assert got["n_held"] == len(held) > 0
    third = len(held) // 3
    assert got["group_sizes"] == dict(zip(GROUPS, [third] * 4 + [len(held)]))
    want_all = float((_predict(model, narrow.X[held]) == cls).mean())
    assert got["baseline"]["all_cls_heldout"] == pytest.approx(want_all, abs=ACC_TOL)
    other = y_all != cls
    want_other = float((_predict(model, narrow.X[other]) == y_all[other]).mean())
    assert got["baseline"]["other_classes"] == pytest.approx(want_other, abs=ACC_TOL)
    cached = np.load(sandbox / "data/cache/appendix/cnn_heldproj_node1.npy")
    assert cached.shape == (len(held), node.img_factors.shape[1])


@pytest.mark.parametrize("mode", ["fc", "conv4"])
def test_stored_cnn_prune_results_layout(mode):
    """Stored cnn_{fc,conv4}_prune_*.json: the file name states node, a and b; the class is the
    circuit's class in cnn_subfactors.json; a, b and their mirrors are a third of the held-out
    images each; every ranking has every pruning level; accuracies lie in [0, 1]."""
    files = sorted(RESULTS.glob(f"cnn_{mode}_prune_*.json"))
    assert len(files) == 9
    circuits = {entry["node"]: entry["class"] for entry in _stored("cnn_subfactors")}
    levels = cnn_subcircuit_prune.N_PRUNE if mode == "fc" else cnn_subcircuit_prune.FRACTIONS
    methods = {"own", "sibling", "class", "random"} | ({"contrast"} if mode == "conv4" else set())
    for path in files:
        r = json.loads(path.read_text())
        assert path.name == f"cnn_{mode}_prune_{r['node']}_{r['a']}v{r['b']}.json"
        assert CIFAR10_CLASSES[r["class"]] == circuits[r["node"]]
        third = r["n_held"] // 3
        assert r["group_sizes"] == dict(zip(GROUPS, [third] * 4 + [r["n_held"]]))
        assert set(r["baseline"]) == set(GROUPS) | {"other_classes"}
        assert set(r["runs"]) == methods
        for by_level in r["runs"].values():
            assert [float(level) for level in by_level] == [float(level) for level in levels]
            for acc in by_level.values():
                assert set(acc) == set(r["baseline"])
                assert all(0 <= v <= 1 for v in acc.values())
        if mode == "conv4":
            assert r["n_weights"] == 256 * 128 * 3 * 3


@pytest.mark.slow
def test_stored_baseline_on_the_other_classes_with_the_checkpoint():
    """Stored cnn_fc_prune_*.json, baseline.other_classes: the accuracy of the unpruned seed-0
    CNN on every CIFAR-10 test image of the other classes (group other_classes), recomputed on
    the CPU."""
    if not (MODEL_ROOT / "cifar10_cnn_seed0" / "weights.pt").exists():
        pytest.skip("the CIFAR-10 CNN checkpoint is missing")
    if not (DATA_DIR / "cifar-10-batches-py").exists():
        pytest.skip("the CIFAR-10 test set is missing")
    import common

    model = common.load_cnn_model(torch.device("cpu"))
    X, y = cnn_top2.cifar_test_set()
    assert X.shape == (10000, 3, 32, 32) and y.shape == (10000,)
    pred = np.concatenate([_predict(model, X[i : i + 500]) for i in range(0, len(X), 500)])
    for path in sorted(RESULTS.glob("cnn_fc_prune_*.json")):
        r = json.loads(path.read_text())
        other = y != r["class"]
        assert r["baseline"]["other_classes"] == pytest.approx(
            float((pred == y)[other].mean()), abs=5e-4
        ), path.name


# ── link_cnn: the fits cache and the job list ─────────────────────────────────


def _fit(seed, n, n_features, K):
    """A conv fit as the cache stores it: (img_f (n, K), con_f (n_features, K), lams (K,))."""
    rng = np.random.default_rng(seed)
    return rng.random((n, K)), rng.random((n_features, K)), np.sort(rng.random(K))[::-1]


def _store_fit(sandbox, name, fit):
    folder = sandbox / "data" / "cache" / "appendix" / "cnn_fits"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.pkl").write_bytes(pickle.dumps(fit))


def test_cached_fit_computes_once_and_reads_the_cache(sandbox):
    """cached_fit: the fit called `name` from the cache, or computed by fit() and cached under
    data/cache/appendix/cnn_fits/; load_fit_or_none is None for a fit that is not cached."""
    calls = []
    fit = _fit(0, 5, 7, 2)
    assert link_cnn.load_fit_or_none("c3_actual") is None
    first = link_cnn.cached_fit("c3_actual", lambda: calls.append(1) or fit)
    second = link_cnn.cached_fit("c3_actual", lambda: calls.append(1) or _fit(1, 5, 7, 2))
    assert len(calls) == 1
    assert link_cnn.fit_path("c3_actual") == sandbox / "data/cache/appendix/cnn_fits/c3_actual.pkl"
    for got in (
        first,
        second,
        link_cnn.load_fit("c3_actual"),
        link_cnn.load_fit_or_none("c3_actual"),
    ):
        for x, y in zip(got, fit):
            np.testing.assert_array_equal(x, y)


def test_fits_of_selects_one_childs_fits_of_one_kind(sandbox):
    """fits_of: the cached fits of child k whose name starts with `kind`, in name order; other
    children (c1 vs c10, c11), other kinds (perm vs ho_perm) and the actual fit stay out."""
    names = [
        "c1_perm1",
        "c1_perm0",
        "c1_ho_perm0",
        "c1_actual",
        "c1_seed1",
        "c10_perm0",
        "c11_perm0",
        "c0_perm0",
        "L4_uniform",
    ]
    for i, name in enumerate(names):
        _store_fit(sandbox, name, (np.full((1, 1), float(i)), np.zeros((1, 1)), np.ones(1)))
    tags = lambda k, kind: [float(f[0][0, 0]) for f in link_cnn.fits_of(k, kind)]  # noqa: E731
    assert tags(1, "perm") == [1.0, 0.0]  # c1_perm0, c1_perm1
    assert tags(1, "ho_perm") == [2.0]
    assert tags(1, "seed") == [4.0]
    assert tags(10, "perm") == [5.0]
    assert tags(0, "perm") == [7.0]
    assert tags(2, "perm") == []


def test_fit_jobs_weights_and_order():
    """fit_jobs: (name, stimulus weights, fit arguments) of every conv fit in the order
    FIT_ORDER. Module docstring: controls per child are seed (random init), perm (the child's
    weights permuted over stimuli), ho_* (fit on the training split) and the uniform fit."""
    rng = np.random.default_rng(0)
    K, N = 6, 50
    pis = [rng.random(N) for _ in range(K)]
    train = rng.random(N) < 0.7
    jobs = link_cnn.fit_jobs(pis, train)
    by_name = {name: (sw, args) for name, sw, args in jobs}
    assert len(by_name) == len(jobs), "every fit has its own name"

    # the order: grouped by kind as FIT_ORDER lists them
    kinds = [name.split("_", 1)[1] for name, _, _ in jobs]
    position = [link_cnn.FIT_ORDER.index(kind) for kind in kinds]
    assert position == sorted(position)
    n_seed = len([k for k in range(K) if k in link_cnn.SEED_CHILDREN])
    assert len(jobs) == 2 + K * (2 + link_cnn.N_PERM + link_cnn.N_PERM_HO) + n_seed

    # uniform fits: equal weights; the held-out one only on the training split
    sw, args = by_name["L4_uniform"]
    assert len(set(sw.tolist())) == 1 and sw[0] > 0 and args == {}
    sw_ho = by_name["L4_ho_uniform"][0]
    np.testing.assert_array_equal(sw_ho[train], sw[train])
    assert not sw_ho[~train].any()

    for k, pi in enumerate(pis):
        np.testing.assert_array_equal(by_name[f"c{k}_actual"][0], pi)
        assert by_name[f"c{k}_actual"][1] == {}
        np.testing.assert_array_equal(by_name[f"c{k}_ho_actual"][0], np.where(train, pi, 0))
        perms = [by_name[f"c{k}_perm{r}"][0] for r in range(link_cnn.N_PERM)]
        for perm in perms:
            np.testing.assert_array_equal(np.sort(perm), np.sort(pi))
            assert not np.array_equal(perm, pi)
        assert not np.array_equal(perms[0], perms[1])
        np.testing.assert_array_equal(by_name[f"c{k}_ho_perm0"][0], np.where(train, perms[0], 0))
        if k in link_cnn.SEED_CHILDREN:
            np.testing.assert_array_equal(by_name[f"c{k}_seed1"][0], pi)
            assert by_name[f"c{k}_seed1"][1] == {"seed": 1, "init": "random"}
        else:
            assert f"c{k}_seed1" not in by_name

    # the permutations are fixed draws: a second call gives the same jobs
    for (n1, sw1, _), (n2, sw2, _) in zip(jobs, link_cnn.fit_jobs(pis, train)):
        assert n1 == n2
        np.testing.assert_array_equal(sw1, sw2)


def _fc_activations(n=40, seed=0):
    """Two fc records of a relu chain on random nonnegative stimuli."""
    rng = np.random.default_rng(seed)
    W0, W1 = rng.normal(size=(6, 8)), rng.normal(size=(4, 6))
    x0 = rng.random((n, 8))
    x1 = np.maximum(x0 @ W0.T, 0)
    records = [
        LayerRecord(name="0", module="0", kind="fc", weight=W0, input=x0),
        LayerRecord(name="1", module="1", kind="fc", weight=W1, input=x1),
    ]
    zeros = np.zeros(n, np.int64)
    return Activations(
        layers=records,
        images=np.zeros((n, 1), np.float32),
        targets=zeros,
        labels_raw=zeros,
        confidences=np.ones(n, np.float32),
        index=np.arange(n),
    )


def test_root_pis_are_the_weights_the_trace_gives_the_children():
    """root_pis: the weights the trace passes to the child of every classifier factor, K arrays
    (N,): those stored on the children of a traced tree, and each stimulus's weights sum to 1
    over the factors (img_selectivity: the share of its importance per factor)."""
    tree = trace(_fc_activations(), k_fixed=[3, 3], n_branches=[1, 3])
    root = tree.root
    pis = link_cnn.root_pis((root.img_factors, root.connection_factors, root.lambdas))
    assert len(pis) == 3 and all(pi.shape == (40,) for pi in pis)
    assert len(root.children) == 3
    for child in root.children:
        np.testing.assert_allclose(pis[child.factor_idx], child.stimulus_weights, rtol=1e-10)
    np.testing.assert_allclose(np.sum(pis, 0), 1, atol=1e-6)


# ── link_cnn: M0, M1, M2, M3 ─────────────────────────────────────────────────


def test_routing_sharpness_closed_forms(capsys):
    """routing_sharpness (M0): per child its routed count, the stimuli with weight >= 0.5, the
    effective sample size over N (1 for equal weights, n / N for n equal nonzero weights), the
    class with the largest mean weight and the mean weight on it and on the other classes."""
    targets = np.repeat(np.arange(10), 4)
    N = 40
    uniform = np.full(N, 0.3)
    uniform[targets == 6] = 0.300001  # a top class, without changing the effective size
    one_class = np.where(targets == 3, 0.8, 0.0)
    graded = np.where(targets == 7, 0.9, 0.1) * np.where(np.arange(N) % 2, 1.0, 0.5)
    pis = [uniform, one_class, graded]
    routed = [np.arange(N) < 25, targets == 3, np.zeros(N, bool)]
    M0 = link_cnn.routing_sharpness(pis, routed, targets)
    capsys.readouterr()
    assert set(M0[0]) == set(_stored("link_cnn")["M0"][0])
    assert [m["child"] for m in M0] == ["c0", "c1", "c2"]
    assert [m["n_routed"] for m in M0] == [25, 4, 0]
    assert [m["n_pi_ge_half"] for m in M0] == [0, 4, 2]
    assert M0[0]["ess_frac"] == pytest.approx(1.0, abs=1e-6)
    assert M0[1]["ess_frac"] == pytest.approx(4 / 40)
    assert M0[2]["ess_frac"] == pytest.approx(graded.sum() ** 2 / (graded**2).sum() / N)
    assert [m["top_class"] for m in M0] == [6, 3, 7]
    assert M0[1]["mean_pi_top_class"] == pytest.approx(0.8)
    assert M0[1]["mean_pi_other_classes"] == pytest.approx(0.0)
    assert M0[2]["mean_pi_top_class"] == pytest.approx(0.9 * 0.75)
    assert M0[2]["mean_pi_other_classes"] == pytest.approx(0.1 * 0.75)


def _reads_and_drives(con_r, fits, n_classes, C):
    """Read profile of every parent factor and drive profile of every child fit, (.., C)."""
    reads = [con_r[:, k].reshape(n_classes, C).sum(0) for k in range(con_r.shape[1])]
    # arbor mass per output channel of the fit's reconstruction, summed over the stimuli
    drives = [(img @ con.T).sum(0).reshape(C, -1).sum(1) for img, con, _ in fits]
    return reads, drives


def test_channel_overlap_matches_read_and_drive_profiles(sandbox, capsys):
    """channel_overlap (M1): matrix[parent][child] is the cosine of the parent factor's read
    profile over the conv channels with the child's drive profile (its arbor mass per output
    channel); specificity is the own cosine minus the mean cosine with the other parents'
    reads; the controls come from the cached perm fits and the uniform fit."""
    rng = np.random.default_rng(0)
    K, C, n_feat, N = 3, 6, 6 * 4 * 9, 20
    con_r = rng.random((10 * C, K))
    child = [_fit(10 + k, N, n_feat, 2 + k) for k in range(K)]
    unif = _fit(20, N, n_feat, 3)
    perms = {0: [_fit(30, N, n_feat, 2), _fit(31, N, n_feat, 3)], 2: [_fit(32, N, n_feat, 2)]}
    for k, fits in perms.items():
        for r, fit in enumerate(fits):
            _store_fit(sandbox, f"c{k}_perm{r}", fit)
    _store_fit(sandbox, "c1_ho_perm0", _fit(33, N, n_feat, 2))  # not a perm fit of child 1
    gamma = np.array([0.5, -0.1, 0.2, -0.3, 1.0, 0.7])
    M1 = link_cnn.channel_overlap(con_r, child, unif, np.zeros((10, C)), C, gamma)
    capsys.readouterr()
    assert set(M1) == set(_stored("link_cnn")["M1"])

    reads, drives = _reads_and_drives(con_r, child, 10, C)
    want = np.array([[_cosine(r, d) for d in drives] for r in reads])
    np.testing.assert_allclose(M1["matrix_parent_x_child"], want, rtol=1e-9)
    np.testing.assert_allclose(M1["diag"], np.diag(want), rtol=1e-9)

    def specificity(drive, i):
        others = [_cosine(reads[j], drive) for j in range(K) if j != i]
        return _cosine(reads[i], drive) - np.mean(others)

    np.testing.assert_allclose(
        M1["specificity"], [specificity(drives[i], i) for i in range(K)], rtol=1e-9, atol=1e-12
    )
    (drive_u,) = _reads_and_drives(con_r, [unif], 10, C)[1]
    np.testing.assert_allclose(
        M1["specificity_uniform"], [specificity(drive_u, i) for i in range(K)], atol=1e-12
    )
    np.testing.assert_allclose(
        M1["own_uniform"], [_cosine(reads[i], drive_u) for i in range(K)], rtol=1e-9
    )
    for i in range(K):
        perm_drives = _reads_and_drives(con_r, perms.get(i, []), 10, C)[1]
        assert M1["specificity_perm"][i]["n"] == M1["own_perm"][i]["n"] == len(perm_drives)
        if perm_drives:
            assert M1["specificity_perm"][i]["mean"] == pytest.approx(
                np.mean([specificity(d, i) for d in perm_drives]), abs=1e-12
            )
            assert M1["own_perm"][i]["max"] == pytest.approx(
                max(_cosine(reads[i], d) for d in perm_drives), rel=1e-9
            )
        else:
            assert np.isnan(M1["specificity_perm"][i]["mean"])
    assert M1["frac_bn_gamma_negative"] == pytest.approx(2 / 6)


def test_channel_overlap_planted_link_and_missing_uniform(sandbox, capsys):
    """channel_overlap (M1): a child that drives exactly the channels its parent factor reads
    has own cosine 1 and the largest specificity; a uniform fit that is not in the cache is
    reported as NaN."""
    rng = np.random.default_rng(1)
    K, C, C_rest = 3, 6, 5
    read = np.zeros((K, C))
    for k in range(K):
        read[k, 2 * k : 2 * k + 2] = [1.0, 2.0]
    con_r = np.stack([np.outer(rng.random(10) + 0.5, read[k]).ravel() for k in range(K)], 1)
    child = []
    for k in range(K):
        con = np.outer(read[k], np.ones(C_rest)).ravel()[:, None]  # mass per channel ∝ read[k]
        child.append((rng.random((12, 1)), con, np.ones(1)))
    M1 = link_cnn.channel_overlap(con_r, child, None, np.zeros((10, C)), C, np.ones(C))
    capsys.readouterr()
    np.testing.assert_allclose(M1["matrix_parent_x_child"], np.eye(K), atol=1e-9)
    np.testing.assert_allclose(M1["specificity"], 1, atol=1e-9)
    assert all(np.isnan(v) for v in M1["specificity_uniform"] + M1["own_uniform"])
    assert M1["frac_bn_gamma_negative"] == 0


def _conv_record(seed, groups, C_out=4, C_in=6):
    """A conv record whose stimuli of group g drive the input channels 2 g and 2 g + 1."""
    rng = np.random.default_rng(seed)
    N = len(groups)
    x = 0.02 * rng.random((N, C_in, 4, 4))
    for g in np.unique(groups):
        x[groups == g, 2 * g : 2 * g + 2] += 0.5 + rng.random(((groups == g).sum(), 2, 4, 4))
    W = rng.normal(size=(C_out, C_in, 3, 3))
    return LayerRecord("features.12", "features.12", "conv", W, x)


def _fit_scores(basis, J):
    """Per row of J the share of its squared norm that NNLS onto the basis reconstructs."""
    out = []
    for row in J:
        coef, _ = nnls(basis, row)
        out.append(1 - ((row - basis @ coef) ** 2).sum() / (row**2).sum())
    return np.array(out)


def test_heldout_specificity_fit_score_and_auc(sandbox, capsys):
    """heldout_specificity (M2): the fit score is the share of a test stimulus's positive arbor
    that a child's held-out basis reconstructs (NNLS); auc ranks the stimuli routed to the child
    against all others, auc_vs_sibling_routed against those routed to another child only. A
    basis fit on a group's own arbors separates that group (AUC 1)."""
    groups = np.repeat(np.arange(3), 16)
    N, K = len(groups), 3
    conv = _conv_record(0, groups)
    rng = np.random.default_rng(1)
    test = rng.permutation(N) < 20
    routed = [(groups == k) & (rng.random(N) < 0.8) for k in range(K)]  # some are routed nowhere
    assert all((r & test).sum() >= 2 for r in routed) and not np.any(routed, 0)[test].all()

    def arbors(rows):
        return np.clip(compute_conv_joint_arbors(conv.weight, conv.input[rows]), 0, None).astype(
            np.float64
        )

    # held-out bases: the mean training arbor of each group, plus one random direction
    bases = []
    for k in range(K):
        mean_arbor = arbors((groups == k) & ~test).mean(0)
        bases.append(np.stack([mean_arbor, rng.random(len(mean_arbor)) * mean_arbor.mean()], 1))
        _store_fit(sandbox, f"c{k}_ho_actual", (None, bases[k], np.ones(2)))
    ho_unif = (None, rng.random((bases[0].shape[0], 3)), np.ones(3))
    perm_basis = rng.random((bases[0].shape[0], 2))
    _store_fit(sandbox, "c1_ho_perm0", (None, perm_basis, np.ones(2)))

    M2 = link_cnn.heldout_specificity(conv, test, routed, ho_unif)
    capsys.readouterr()
    stored = _stored("link_cnn")["M2"]
    assert set(M2) == set(stored) and set(M2["per_child"][0]) == set(stored["per_child"][0])

    J = arbors(test)
    S = [_fit_scores(basis, J) for basis in bases]
    s_unif = _fit_scores(ho_unif[1], J)
    for k, m in enumerate(M2["per_child"]):
        y = routed[k][test]
        others = np.any([routed[j][test] for j in range(K) if j != k], 0)
        both = y | others
        assert m["child"] == f"c{k}" and m["n_pos"] == int(y.sum())
        assert m["auc"] == pytest.approx(_auc(y, S[k]), abs=1e-9)
        assert m["auc_vs_sibling_routed"] == pytest.approx(_auc(y[both], S[k][both]), abs=1e-9)
        assert m["auc_uniform"] == pytest.approx(_auc(y, s_unif), abs=1e-9)
        assert m["auc_vs_sibling_routed"] == pytest.approx(1.0), "the planted basis separates"
    assert M2["per_child"][1]["auc_perm"]["n"] == 1
    assert M2["per_child"][1]["auc_perm"]["mean"] == pytest.approx(
        _auc(routed[1][test], _fit_scores(perm_basis, J)), abs=1e-9
    )
    assert M2["per_child"][0]["auc_perm"]["n"] == 0

    own = np.array([[S[i][routed[j][test]].mean() for j in range(K)] for i in range(K)])
    np.testing.assert_allclose(M2["mean_fit_basis_x_routed_set"], own, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        M2["uniform_basis_x_routed_set"],
        [s_unif[routed[j][test]].mean() for j in range(K)],
        rtol=1e-5,
        atol=1e-7,
    )
    assert (np.diag(own) > 0.9).all() and (np.argmax(own, 0) == np.arange(K)).all()


def test_heldout_specificity_without_uniform_fit(sandbox, capsys):
    """Module docstring: a control fit that is not in the cache is reported as NaN."""
    groups = np.repeat(np.arange(2), 10)
    conv = _conv_record(2, groups)
    rng = np.random.default_rng(3)
    test = np.arange(20) % 2 == 0
    n_feat = conv.weight.size
    for k in range(2):
        _store_fit(sandbox, f"c{k}_ho_actual", (None, rng.random((n_feat, 2)), np.ones(2)))
    M2 = link_cnn.heldout_specificity(conv, test, [groups == 0, groups == 1], None)
    capsys.readouterr()
    assert all(np.isnan(m["auc_uniform"]) for m in M2["per_child"])
    assert all(np.isnan(v) for v in M2["uniform_basis_x_routed_set"])
    assert all(0 <= m["auc"] <= 1 for m in M2["per_child"])


def test_routing_effect_matched_cosines(sandbox, capsys):
    """routing_effect (M3): the matched cosine (best one-to-one matching of the factors) of each
    child's factors with its seed refits, its permuted-weight fits, the uniform fit and, on
    average, the other children; per factor the best match in the uniform fit."""
    n_feat, K = 30, 3
    child = [_fit(40 + k, 5, n_feat, 3 + (k == 2)) for k in range(K)]
    unif = _fit(50, 5, n_feat, 4)
    # the refit of child 0 has the same factors in another order and scale
    refit = (None, child[0][1][:, [2, 0, 1]] * [1.0, 4.0, 0.3], np.ones(3))
    _store_fit(sandbox, "c0_seed1", refit)
    perm_fits = [_fit(60, 5, n_feat, 3), _fit(61, 5, n_feat, 2)]
    for r, fit in enumerate(perm_fits):
        _store_fit(sandbox, f"c1_perm{r}", fit)
    M3 = link_cnn.routing_effect(child, unif)
    capsys.readouterr()
    assert set(M3[0]) == set(_stored("link_cnn")["M3"][0])
    assert [m["child"] for m in M3] == ["c0", "c1", "c2"]
    assert M3[0]["seed_refit"] == [pytest.approx(1.0)]
    assert M3[1]["seed_refit"] == [] and M3[2]["seed_refit"] == []
    for k, m in enumerate(M3):
        H = child[k][1]
        assert m["uniform"] == pytest.approx(_matched_cos_brute(H, unif[1]), rel=1e-9)
        best = [max(_cosine(h, u) for u in unif[1].T) for h in H.T]
        np.testing.assert_allclose(m["best_match_uniform_per_factor"], best, rtol=1e-9)
        others = [_matched_cos_brute(H, child[j][1]) for j in range(K) if j != k]
        assert m["other_children_mean"] == pytest.approx(np.mean(others), rel=1e-9)
    perm_cos = [_matched_cos_brute(child[1][1], f[1]) for f in perm_fits]
    assert M3[1]["perm"]["n"] == 2
    assert M3[1]["perm"]["mean"] == pytest.approx(np.mean(perm_cos), rel=1e-9)
    assert M3[1]["perm"]["max"] == pytest.approx(max(perm_cos), rel=1e-9)
    assert M3[0]["perm"]["n"] == 0 and np.isnan(M3[0]["perm"]["mean"])

    no_uniform = link_cnn.routing_effect(child, None)
    capsys.readouterr()
    assert all(np.isnan(m["uniform"]) for m in no_uniform)
    assert all(m["best_match_uniform_per_factor"] is None for m in no_uniform)


def test_check_against_top2(sandbox, capsys):
    """check_against_top2: None when the 2-level tree is not cached; otherwise the matched
    cosine of the classifier factors (root) and, per followed factor, of the conv factors."""
    rng = np.random.default_rng(0)
    con_r = rng.random((40, 4))
    child = [_fit(70 + k, 5, 30, 3) for k in range(4)]
    assert link_cnn.check_against_top2(con_r, child) is None

    kids = [
        _bft_node((0,), np.ones((5, 3)), child[0][1][:, ::-1] * 2.0),  # same factors, reordered
        _bft_node((2,), np.ones((5, 3)), rng.random((30, 3))),  # other factors
    ]
    root = _bft_node(
        (), np.ones((5, 4)), con_r[:, [1, 3, 0, 2]], layer_idx=1, kind="fc", children=kids
    )
    _write_top2(sandbox, _result(root, np.zeros(5)), None, None, None)
    check = link_cnn.check_against_top2(con_r, child)
    capsys.readouterr()
    assert set(check) == {"root", "children"}
    assert check["root"] == pytest.approx(1.0)
    assert len(check["children"]) == 2
    assert check["children"][0] == pytest.approx(1.0)
    assert check["children"][1] == pytest.approx(
        _matched_cos_brute(child[2][1], kids[1].connection_factors)
    )


def test_own_minus_other():
    """own_minus_other: entry i of a row minus the mean of the others."""
    row = np.array([0.5, 0.1, 0.3, -0.1])
    assert link_cnn.own_minus_other(row, 0) == pytest.approx(0.5 - 0.1)
    assert link_cnn.own_minus_other(row, 3) == pytest.approx(-0.1 - 0.3)
    assert link_cnn.own_minus_other(np.full(5, 0.7), 2) == pytest.approx(0.0)


def test_to_json_serializes_numpy_values():
    """to_json: the json.dump fallback for numpy values."""
    obj = {"a": np.arange(3), "b": np.float64(0.5), "c": np.int64(4), "d": [np.float32(1.5)]}
    assert json.loads(json.dumps(obj, default=link_cnn.to_json)) == {
        "a": [0, 1, 2],
        "b": 0.5,
        "c": 4,
        "d": [1.5],
    }


def _stub_link_cnn_main(monkeypatch):
    """Replace the heavy parts of link_cnn.main by recorders; return the call log."""
    calls = SimpleNamespace(fits=[], measures=0, written=[])
    model, acts = object(), object()

    def run_fits(a, only="", skip=""):
        assert a is acts
        calls.fits.append((only, skip))

    def link_measures(m, a):
        assert m is model and a is acts
        calls.measures += 1
        return {"M0": 1}

    def write_results(name, results, **kwargs):
        calls.written.append((name, results))

    monkeypatch.setattr(link_cnn, "load_cnn", lambda: (model, acts))
    monkeypatch.setattr(link_cnn, "run_fits", run_fits)
    monkeypatch.setattr(link_cnn, "link_measures", link_measures)
    monkeypatch.setattr(link_cnn, "write_results", write_results)
    return calls


@pytest.mark.parametrize(
    "argv, fits",
    [
        (["--only", "uniform"], ("uniform", "")),
        (["--skip", "uniform"], ("", "uniform")),
        (["--only", "c1_", "--skip", "perm"], ("c1_", "perm")),
        (["--fits-only"], ("", "")),
    ],
)
def test_link_cnn_main_stops_after_the_fits_when_filtered(argv, fits, monkeypatch, sandbox):
    """link_cnn usage: --only and --skip run a part of the fits and stop, as
    --fits-only does: the fits run with the filter, no link is scored, no link_cnn.json is
    written."""
    calls = _stub_link_cnn_main(monkeypatch)
    link_cnn.main(argv + ["--out", str(sandbox)])
    assert calls.fits == [fits]
    assert calls.measures == 0
    assert calls.written == []
    assert not (sandbox / "logs/results/appendix/link_cnn.json").exists()


def test_link_cnn_main_scores_and_writes_without_filters(monkeypatch, sandbox):
    """link_cnn usage: without --only, --skip or --fits-only every fit runs, the links are
    scored and written as link_cnn."""
    calls = _stub_link_cnn_main(monkeypatch)
    link_cnn.main(["--out", str(sandbox)])
    assert calls.fits == [("", "")]
    assert calls.measures == 1
    assert calls.written == [("link_cnn", {"M0": 1})]


# ── link_cnn: M4, the causal link ─────────────────────────────────────────────


def _link_case(narrow, seed, K=3):
    """Model, the two records, classifier factors, child weights and one-factor child fits."""
    from torch.utils.data import DataLoader, TensorDataset

    from src.core.collect import collect

    model = copy.deepcopy(narrow.model)
    X = narrow.X[:36]
    loader = DataLoader(TensorDataset(X, torch.zeros(len(X), dtype=torch.long)), 12)
    acts = collect(model, loader, only_correct=False)
    conv, fc = acts.layers[-2], acts.layers[-1]
    assert (conv.name, fc.name) == ("features.12", "classifier")
    rng = np.random.default_rng(seed)
    N = len(X)
    con_r = rng.random((fc.weight.size, K))
    pis = list(rng.dirichlet(np.ones(K), size=N).T)
    routed = [np.argmax(pis, 0) == k for k in range(K)]
    # one connection factor per child: the weights it ranks highest are unambiguous
    child = [(rng.random((N, 1)), rng.random((conv.weight.size, 1)), np.ones(1)) for _ in range(K)]
    return SimpleNamespace(
        model=model, conv=conv, fc=fc, con_r=con_r, pis=pis, routed=routed, child=child, N=N, K=K
    )


def _drops_after_pruning(case, importance, n):
    """(hard, soft) drop of every parent factor when the n highest-ranked conv weights are 0.

    A copy of the model with the pruned weights gives the classifier input; the parent's
    loadings are NNLS coefficients of the positive classifier arbor on its factors.
    """
    W_fc = case.fc.weight.astype(np.float64)

    def loadings(model):
        with torch.no_grad():
            h = model.features[12:](torch.from_numpy(case.conv.input).float())
            a = model.pool(h).flatten(1).numpy().astype(np.float64)
        arbor = np.clip(a[:, None, :] * W_fc[None], 0, None).reshape(case.N, -1)
        return np.array([nnls(case.con_r, row)[0] for row in arbor])

    pruned = copy.deepcopy(case.model)
    top = np.argsort(-importance.ravel(), kind="stable")[:n]
    with torch.no_grad():
        pruned.features[12].weight.view(-1)[torch.as_tensor(top)] = 0
    base, new = loadings(case.model), loadings(pruned)
    hard = [1 - new[r, k].sum() / base[r, k].sum() for k, r in enumerate(case.routed)]
    soft = [1 - (pi * new[:, k]).sum() / (pi * base[:, k]).sum() for k, pi in enumerate(case.pis)]
    return np.array(hard), np.array(soft)


@pytest.mark.slow
def test_causal_link_matches_a_pruned_copy_of_the_model(narrow, sandbox, capsys):
    """causal_link (M4): per number of pruned weights, actual[child][parent factor] is the drop
    of the parent factor's loadings when that child's top conv weights are zeroed, on each
    factor's dominated stimuli (M4) and weighted by each factor's pi (M4_pi_weighted); spec is
    own minus the mean of the others; the model is left as it was."""
    case = _link_case(narrow, seed=0)
    state = copy.deepcopy(case.model.state_dict())
    unif = (None, np.random.default_rng(5).random((case.conv.weight.size, 1)), np.ones(1))
    perm_fit = (None, np.random.default_rng(6).random((case.conv.weight.size, 1)), np.ones(1))
    _store_fit(sandbox, "c1_perm0", perm_fit)
    M4, M4w = link_cnn.causal_link(
        case.model, case.conv, case.fc, case.con_r, case.pis, case.routed, case.child, unif
    )
    capsys.readouterr()

    n_w = case.conv.weight.size
    counts = [int(round(q * n_w)) for q in (0.005, 0.01, 0.02, 0.05)]
    stored = _stored("link_cnn")["M4"]
    for out in (M4, M4w):
        assert out["n_weights"] == n_w and out["counts"] == counts
        assert set(out) == {"n_weights", "counts", *counts}
        assert set(out[counts[0]]) == set(stored[str(stored["counts"][0])])

    K = case.K
    for n in counts:
        want = [_drops_after_pruning(case, case.child[k][1][:, 0], n) for k in range(K)]
        want_u = _drops_after_pruning(case, unif[1][:, 0], n)
        want_p = _drops_after_pruning(case, perm_fit[1][:, 0], n)
        for j, out in ((0, M4), (1, M4w)):
            A = np.array([w[j] for w in want])  # rows: pruned child, columns: parent factor
            got = out[n]
            np.testing.assert_allclose(got["actual"], A, rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(got["uniform"], want_u[j], rtol=1e-4, atol=1e-6)
            # one row per cached permuted fit; a child without one has the empty list
            assert [len(p) for p in got["perm"]] == [0, 1, 0]
            assert np.shape(got["perm"][1]) == (1, K)
            np.testing.assert_allclose(got["perm"][1][0], want_p[j], rtol=1e-4, atol=1e-6)
            spec = [A[k, k] - np.delete(A[k], k).mean() for k in range(K)]
            np.testing.assert_allclose(got["spec_actual"], spec, rtol=1e-4, atol=1e-6)
            spec_u = [want_u[j][k] - np.delete(want_u[j], k).mean() for k in range(K)]
            np.testing.assert_allclose(got["spec_uniform"], spec_u, rtol=1e-4, atol=1e-6)
            assert np.isnan(got["spec_perm"][0]) and np.isnan(got["spec_perm"][2])
            assert got["spec_perm"][1] == pytest.approx(
                want_p[j][1] - np.delete(want_p[j], 1).mean(), rel=1e-4, abs=1e-6
            )
            assert got["diag_is_row_max"] == sum(int(np.argmax(A[k]) == k) for k in range(K))
            assert got["diag_is_col_max"] == sum(int(np.argmax(A[:, k]) == k) for k in range(K))
            assert np.shape(got["random_mean"]) == (K,) and np.isfinite(got["random_mean"]).all()
    assert np.abs(np.array(M4[counts[-1]]["actual"])).max() > 1e-3, "pruning changed nothing"

    for key, value in case.model.state_dict().items():
        assert torch.equal(value, state[key]), key


@pytest.mark.slow
def test_causal_link_without_uniform_fit_and_with_wrong_input(narrow, sandbox, capsys):
    """causal_link: a uniform fit that is not cached gives NaN; it raises when the unpruned conv
    weights do not give the collected classifier input."""
    case = _link_case(narrow, seed=1, K=2)
    M4, _ = link_cnn.causal_link(
        case.model, case.conv, case.fc, case.con_r, case.pis, case.routed, case.child, None
    )
    capsys.readouterr()
    for n in M4["counts"]:
        assert np.isnan(M4[n]["uniform"]).all() and np.isnan(M4[n]["spec_uniform"]).all()
        assert np.isfinite(M4[n]["actual"]).all()
    wrong = copy.copy(case.fc)
    wrong.input = case.fc.input * 1.5
    with pytest.raises(ValueError):
        link_cnn.causal_link(
            case.model, case.conv, wrong, case.con_r, case.pis, case.routed, case.child, None
        )


def test_stored_link_cnn_derived_numbers():
    """Stored link_cnn.json: counts are the pruned fractions of the 256 x 128 x 3 x 3 conv4
    weights; spec_actual, spec_uniform, diag_is_row_max and diag_is_col_max follow from the
    stored drop matrices (own minus the mean of the others); one M0 to M3 entry per child."""
    R = _stored("link_cnn")
    K = R["K_root"]
    assert 1 <= K <= 14 and len(R["lambdas_root"]) == K
    assert len(R["M0"]) == len(R["M2"]["per_child"]) == len(R["M3"]) == K
    assert np.shape(R["M1"]["matrix_parent_x_child"]) == (K, K)
    np.testing.assert_allclose(R["M1"]["diag"], np.diag(R["M1"]["matrix_parent_x_child"]))
    for m in R["M0"]:
        assert 0 < m["ess_frac"] <= 1 and m["mean_pi_top_class"] >= m["mean_pi_other_classes"]
    assert sum(m["n_routed"] for m in R["M0"]) <= 2000  # each stimulus has one dominant child
    for key in ("M4", "M4_pi_weighted"):
        M4 = R[key]
        assert M4["n_weights"] == 256 * 128 * 3 * 3
        assert M4["counts"] == [int(round(q * M4["n_weights"])) for q in (0.005, 0.01, 0.02, 0.05)]
        for n in M4["counts"]:
            m = M4[str(n)]
            A, U = np.array(m["actual"]), np.array(m["uniform"])
            assert A.shape == (K, K) and U.shape == (K,)
            spec = [A[k, k] - np.delete(A[k], k).mean() for k in range(K)]
            np.testing.assert_allclose(m["spec_actual"], spec, atol=1e-12)
            spec_u = [U[k] - np.delete(U, k).mean() for k in range(K)]
            np.testing.assert_allclose(m["spec_uniform"], spec_u, atol=1e-12)
            assert m["diag_is_row_max"] == sum(int(np.argmax(A[k]) == k) for k in range(K))
            assert m["diag_is_col_max"] == sum(int(np.argmax(A[:, k]) == k) for k in range(K))
            for k, perm in enumerate(m["perm"]):
                P = np.array(perm).reshape(-1, K)
                want = np.mean([row[k] - np.delete(row, k).mean() for row in P])
                assert m["spec_perm"][k] == pytest.approx(want, abs=1e-12)


# ── summarize_cnn_conv4 ───────────────────────────────────────────────────────


def _table_rows(text):
    """The data rows of the printed tables: (fraction, method, seven numbers)."""
    rows = []
    for line in text.splitlines():
        tokens = line.split()
        if (
            len(tokens) == 9
            and tokens[0].endswith("%")
            and tokens[1] in summarize_cnn_conv4.METHODS
        ):
            rows.append((float(tokens[0][:-1]) / 100, tokens[1], [float(t) for t in tokens[2:]]))
    return rows


def test_print_table_on_a_hand_made_result(tmp_path, capsys):
    """print_table: drops in percentage points against the unpruned model per group; the
    a-orientation is the mean of a and flip(b), the b-orientation of b and flip(a); one row per
    pruned fraction and ranking."""
    base = {"a": 0.9, "b": 0.8, "flip_a": 0.7, "flip_b": 0.6, "all_cls_heldout": 0.85}
    base["other_classes"] = 0.95
    same = dict(base)
    own = dict(a=0.5, b=0.7, flip_a=0.66, flip_b=0.2, all_cls_heldout=0.5, other_classes=0.925)
    sibling = dict(a=0.88, b=0.3, flip_a=0.1, flip_b=0.62, all_cls_heldout=0.5, other_classes=0.94)
    runs = {m: {"0.01": same, "0.05": same} for m in summarize_cnn_conv4.METHODS}
    runs["own"] = {"0.01": own, "0.05": same}
    runs["sibling"] = {"0.01": same, "0.05": sibling}
    result = {"class": 4, "a": 6, "b": 7, "conn_cos_ab": 0.4321, "baseline": base, "runs": runs}
    path = tmp_path / "cnn_conv4_prune_7_6v7.json"
    path.write_text(json.dumps(result))
    summarize_cnn_conv4.print_table(path, [0.01, 0.05])
    out = capsys.readouterr().out
    header = next(line for line in out.splitlines() if path.name in line)
    assert "class 4" in header and "f6 vs f7" in header and "0.43" in header

    rows = {(f, m): v for f, m, v in _table_rows(out)}
    assert len(rows) == 2 * 5
    #                              a   b  flip_a flip_b a-ori b-ori other
    assert rows[(0.01, "own")] == [40, 10, 4, 40, 40, 7, 2.5]
    assert rows[(0.05, "sibling")] == [2, 50, 60, -2, 0, 55, 1.0]
    for key in ((0.05, "own"), (0.01, "sibling"), (0.01, "random"), (0.05, "class")):
        assert rows[key] == [0] * 7


def test_main_prints_every_stored_conv4_result(monkeypatch, capsys):
    """main: one table per stored cnn_conv4_prune_*.json in name order, at the fractions 1%, 2%
    and 5% by default; every printed drop is 100 * (baseline - pruned accuracy) of the JSON."""
    monkeypatch.delenv("BFT_OUTPUT_DIR")  # read the repo's stored results
    summarize_cnn_conv4.main([])
    out = capsys.readouterr().out
    files = sorted(RESULTS.glob("cnn_conv4_prune_*.json"))
    headers = [line for line in out.splitlines() if "cnn_conv4_prune_" in line]
    assert [h.split(":")[0].strip() for h in headers] == [p.name for p in files]
    assert not any("cnn_fc_prune" in line for line in out.splitlines())
    rows = _table_rows(out)
    assert len(rows) == len(files) * 3 * 5
    per_file = [rows[i : i + 15] for i in range(0, len(rows), 15)]
    for path, block in zip(files, per_file):
        r = json.loads(path.read_text())
        assert [(f, m) for f, m, _ in block] == [
            (f, m) for f in (0.01, 0.02, 0.05) for m in summarize_cnn_conv4.METHODS
        ]
        for fraction, method, values in block:
            acc = r["runs"][method][str(fraction)]
            d = {g: 100 * (r["baseline"][g] - acc[g]) for g in acc}
            want = [d["a"], d["b"], d["flip_a"], d["flip_b"]]
            want += [(d["a"] + d["flip_b"]) / 2, (d["b"] + d["flip_a"]) / 2]
            np.testing.assert_allclose(values[:6], want, atol=0.5 + 1e-6)
            assert values[6] == pytest.approx(d["other_classes"], abs=0.05 + 1e-6)


def test_main_reads_the_results_of_the_output_folder(sandbox, capsys):
    """main: --out reads the results under that folder; the fractions are arguments."""
    folder = sandbox / "elsewhere" / "logs" / "results" / "appendix"
    folder.mkdir(parents=True)
    for name in ("cnn_conv4_prune_2_1v2.json", "cnn_fc_prune_2_1v2.json"):
        shutil.copy(RESULTS / name, folder / name)
    summarize_cnn_conv4.main(["0.1", "--out", str(sandbox / "elsewhere")])
    out = capsys.readouterr().out
    assert out.count("cnn_conv4_prune_") == 1 and "cnn_fc_prune" not in out
    rows = _table_rows(out)
    assert [(f, m) for f, m, _ in rows] == [(0.1, m) for m in summarize_cnn_conv4.METHODS]


# ── imagenet_heldout: paths, the hierarchy, the pools ─────────────────────────


def test_imagenet_dir_reads_the_environment(monkeypatch, tmp_path):
    """Design choice: the ImageNet path is BFT_IMAGENET_DIR (default data/imagenet), not a cluster
    path."""
    monkeypatch.setenv("BFT_IMAGENET_DIR", str(tmp_path / "inet"))
    assert imagenet_heldout.imagenet_dir() == tmp_path / "inet"
    monkeypatch.delenv("BFT_IMAGENET_DIR")
    assert imagenet_heldout.imagenet_dir() == REPO / "data" / "imagenet"


def test_imagenet_settings_are_the_experiments_last_two_layers():
    """Design choice: the ImageNet tree uses k [6, 16], branches [2, 16], the last two entries of the
    imagenet_cnn experiment's profile."""
    assert imagenet_heldout.K_MAX == [6, 16] and imagenet_heldout.N_BRANCHES == [2, 16]
    settings = EXPERIMENTS["imagenet_cnn"].trace
    assert imagenet_heldout.K_MAX == list(settings["k_max"])[-2:]
    assert imagenet_heldout.N_BRANCHES == list(settings["n_branches"])[-2:]
    assert set(imagenet_heldout.CATEGORY_SYNSET) == set(CATEGORY_NAMES)


def _write_devkit(folder, synsets):
    """A development kit tar with meta.mat holding (id, wnid, children ids) per synset."""
    table = np.zeros(
        len(synsets),
        dtype=[("ILSVRC2012_ID", "O"), ("WNID", "O"), ("num_children", "O"), ("children", "O")],
    )
    for i, (ident, wnid, children) in enumerate(synsets):
        table[i] = (ident, wnid, len(children), np.array(children))
    raw = io.BytesIO()
    sio.savemat(raw, {"synsets": table.reshape(-1, 1)})
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / "ILSVRC2012_devkit_t12.tar.gz", "w:gz") as tf:
        info = tarfile.TarInfo("ILSVRC2012_devkit_t12/data/meta.mat")
        info.size = raw.getbuffer().nbytes
        raw.seek(0)
        tf.addfile(info, raw)


def test_category_leaves_walks_the_wordnet_hierarchy(monkeypatch, tmp_path):
    """category_leaves: per category the sorted class indices (positions in wnids) of the
    leaves under its WordNet synset, through any depth; leaves that are no ImageNet class are
    left out; a category synset that is itself a class is its own leaf."""
    syn = imagenet_heldout.CATEGORY_SYNSET
    synsets = [
        (1, "leaf_a", []),
        (2, "leaf_b", []),
        (3, "leaf_c", []),
        (4, "leaf_d", []),
        (5, "leaf_e", []),
        (6, "leaf_not_a_class", []),
        (7, "leaf_f", []),
        (20, "inner_dogs", [2, 3]),
        (21, "inner_deep", [20, 5]),
        (30, syn["dog"], [21, 1]),  # three levels: a, b, c, e
        (31, syn["airplane"], [4]),  # a single child
        (32, syn["ship"], [6, 7]),  # one leaf outside the classes
        (33, syn["bird"], []),  # the synset is a class itself
        (34, syn["car"], [6]),  # nothing left
        (35, syn["bicycle"], [4, 7]),  # shares leaves with other categories
        (36, syn["elephant"], [5]),
        (37, syn["bear"], [1, 2]),
    ]
    _write_devkit(tmp_path / "inet", synsets)
    monkeypatch.setenv("BFT_IMAGENET_DIR", str(tmp_path / "inet"))
    wnids = ["leaf_f", "leaf_c", syn["bird"], "leaf_a", "unrelated", "leaf_e", "leaf_b", "leaf_d"]
    got = imagenet_heldout.category_leaves(wnids)
    assert got == {
        "dog": [1, 3, 5, 6],
        "airplane": [7],
        "ship": [0],
        "bird": [2],
        "car": [],
        "bicycle": [0, 7],
        "elephant": [5],
        "bear": [3, 6],
    }


def _fake_imagenet(tmp_path, monkeypatch, n_files=130):
    """A validation set, a train folder tree and the leaves of each category, all synthetic.

    Validation: 6 images of each focus class, 50 of each further class. Leaves: dog has 6
    further classes (300 images, above the cap of 250), car 1 (50), bird 2 (100), the others
    none. Train: n_files files per focus class (exactly 100 for the first).
    """
    rng = np.random.default_rng(0)
    wnids = [f"n{i:08d}" for i in range(1000)]
    further = {"dog": [152, 153, 154, 155, 156, 157], "car": [610], "bird": [8, 10]}
    leaves = {c: sorted(CATEGORY_CLASSES[c][:1] + further.get(c, [])) for c in CATEGORY_NAMES}
    leaves["dog"] = sorted(CATEGORY_CLASSES["dog"] + further["dog"])
    targets = [i for i in ALL_FOCUS_IDX for _ in range(6)]
    targets += [i for extra in further.values() for i in extra for _ in range(50)]
    targets += [500] * 30  # a class outside every category
    targets = rng.permutation(targets)
    val_ds = SimpleNamespace(targets=targets.tolist(), wnids=wnids, transform="the transform")
    root = tmp_path / "inet"
    for j, i in enumerate(ALL_FOCUS_IDX):
        folder = root / "train" / wnids[i]
        folder.mkdir(parents=True)
        for f in range(100 if j == 0 else n_files):
            (folder / f"{wnids[i]}_{f:04d}.JPEG").touch()
    monkeypatch.setenv("BFT_IMAGENET_DIR", str(root))
    focus = np.flatnonzero(np.isin(targets, ALL_FOCUS_IDX))
    traced = {"val_index": np.sort(rng.choice(focus, 40, replace=False))}
    return val_ds, traced, leaves, further, root


def test_build_pools_on_a_fake_imagenet(monkeypatch, tmp_path, capsys):
    """build_pools: traced = the traced images; val_rest = every other validation image of the
    16 traced classes; val_new = per category random validation images of its other classes, at
    most 250; train16 = 100 train images of each traced class, in class order."""
    val_ds, traced, leaves, further, root = _fake_imagenet(tmp_path, monkeypatch)
    pools, train_ds = imagenet_heldout.build_pools(val_ds, traced, leaves)
    capsys.readouterr()
    targets = np.array(val_ds.targets)
    assert set(pools) == {"traced", "val_rest", "val_new"}

    np.testing.assert_array_equal(pools["traced"], traced["val_index"])
    focus = set(np.flatnonzero(np.isin(targets, ALL_FOCUS_IDX)).tolist())
    assert set(pools["val_rest"].tolist()) == focus - set(traced["val_index"].tolist())
    assert len(pools["val_rest"]) == 16 * 6 - 40

    # val_new: the categories in order, each a sorted draw without repeats from its new classes
    new = pools["val_new"]
    assert len(set(new.tolist())) == len(new) == 250 + 50 + 100
    start = 0
    for c in CATEGORY_NAMES:
        n = {"dog": 250, "car": 50, "bird": 100}.get(c, 0)
        part = new[start : start + n]
        start += n
        assert set(targets[part].tolist()) <= set(further.get(c, []))
        assert (np.diff(part) > 0).all()
    assert not set(new.tolist()) & focus
    dog_candidates = np.flatnonzero(np.isin(targets, further["dog"]))
    dog_start = sum({"car": 50}.get(c, 0) for c in CATEGORY_NAMES[: CATEGORY_NAMES.index("dog")])
    dog_part = new[dog_start : dog_start + 250]
    assert not np.array_equal(dog_part, dog_candidates[:250]), "a random draw, not the first 250"

    # train16: 100 distinct existing files per traced class, classes in sorted order
    assert len(train_ds) == 1600
    assert list(train_ds.targets) == [i for i in sorted(ALL_FOCUS_IDX) for _ in range(100)]
    assert train_ds.transform == "the transform"
    paths = [Path(p) for p in train_ds.paths]
    assert len(set(paths)) == 1600 and all(p.exists() for p in paths)
    for p, target in zip(paths, train_ds.targets):
        assert p.parent == root / "train" / val_ds.wnids[target]
    first = sorted(p.name for p in paths[:100])
    assert first == sorted(
        q.name for q in (root / "train" / val_ds.wnids[ALL_FOCUS_IDX[0]]).iterdir()
    )
    second = sorted(p.name for p in paths[100:200])
    all_second = sorted(q.name for q in (root / "train" / val_ds.wnids[ALL_FOCUS_IDX[1]]).iterdir())
    assert second != all_second[:100], "a random draw, not the first 100 files"


def test_build_pools_is_reproducible(monkeypatch, tmp_path, capsys):
    """build_pools: the random draws share one generator with seed 0, so a second call draws
    the same stimuli."""
    val_ds, traced, leaves, _, _ = _fake_imagenet(tmp_path, monkeypatch, n_files=110)
    pools1, train1 = imagenet_heldout.build_pools(val_ds, traced, leaves)
    pools2, train2 = imagenet_heldout.build_pools(val_ds, traced, leaves)
    capsys.readouterr()
    for name in pools1:
        np.testing.assert_array_equal(pools1[name], pools2[name])
    assert train1.paths == train2.paths and list(train1.targets) == list(train2.targets)


def test_files_dataset_reads_rgb_images(tmp_path):
    """Files: images read from file paths (as RGB), with given targets and transform."""
    from PIL import Image

    rng = np.random.default_rng(0)
    color = rng.integers(0, 255, (5, 4, 3), dtype=np.uint8)
    gray = rng.integers(0, 255, (5, 4), dtype=np.uint8)
    Image.fromarray(color).save(tmp_path / "color.png")
    Image.fromarray(gray).save(tmp_path / "gray.png")
    ds = imagenet_heldout.Files(
        [str(tmp_path / "color.png"), str(tmp_path / "gray.png")], [7, 3], np.asarray
    )
    assert len(ds) == 2
    image, target = ds[0]
    np.testing.assert_array_equal(image, color)
    assert target == 7
    image, target = ds[1]
    np.testing.assert_array_equal(image, np.repeat(gray[:, :, None], 3, axis=2))
    assert target == 3


@pytest.mark.slow
def test_spine_inputs_of_a_random_squeezenet():
    """spine_inputs: for every stimulus of the loader, in order and unfiltered: top (the feature
    maps entering the last two spine layers), pooled (the spatial mean of every spine layer's
    input but the image), pred, conf (softmax probability of the predicted class) and fine."""
    import torchvision

    torch.manual_seed(0)
    model = torchvision.models.squeezenet1_1(weights=None).eval()
    X = torch.randn(7, 3, 64, 64)
    y = torch.tensor([3, 1, 4, 1, 5, 9, 2])
    loader = [(X[:3], y[:3]), (X[3:5], y[3:5]), (X[5:], y[5:])]
    d = imagenet_heldout.spine_inputs(model, loader, torch.device("cpu"))
    assert set(d) == {"top", "pooled", "pred", "conf", "fine"}

    # reference: one pass over all stimuli with a hook on every spine module
    spine = ["features.0"]
    spine += [n for n, m in model.named_modules() if n.endswith(".squeeze")]
    spine += ["classifier.1"]
    assert len(spine) == 10
    seen = {}
    modules = dict(model.named_modules())
    hooks = [
        modules[n].register_forward_hook(lambda m, i, o, n=n: seen.__setitem__(n, i[0].clone()))
        for n in spine
    ]
    with torch.no_grad():
        logits = model(X)
    for h in hooks:
        h.remove()

    np.testing.assert_array_equal(d["fine"], y.numpy())
    np.testing.assert_array_equal(d["pred"], logits.argmax(1).numpy())
    np.testing.assert_allclose(d["conf"], logits.softmax(1).max(1).values.numpy(), rtol=1e-4)
    assert len(d["top"]) == 2
    for got, name in zip(d["top"], spine[-2:]):
        np.testing.assert_allclose(got, seen[name].numpy(), rtol=1e-4, atol=1e-6)
    assert len(d["pooled"]) == 9
    for got, name in zip(d["pooled"], spine[1:]):
        np.testing.assert_allclose(got, seen[name].mean((2, 3)).numpy(), rtol=1e-4, atol=1e-6)
    assert not model._forward_hooks and not modules["classifier.1"]._forward_hooks


def test_project_fingerprint_equals_the_unchunked_projection():
    """project_fingerprint: (N, D) root loadings, then the children's, of new stimuli on the
    frozen tree by the non-cumulative rule; projecting in chunks of 128 changes nothing."""
    acts = _fc_activations(n=50, seed=1)
    tree = trace(acts, k_fixed=[3, 3], n_branches=[1, 2])
    rng = np.random.default_rng(2)
    x0 = rng.random((300, 8))
    top = [x0, np.maximum(x0 @ acts.layers[0].weight.T, 0)]
    got = imagenet_heldout.project_fingerprint(tree, top)
    whole = project_stimuli_onto_tree(tree, top, cumulative_weights=False)
    want = np.hstack([whole.img_factors] + [c.img_factors for c in whole.children])
    assert got.shape == (300, 3 + 2 * 3)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)


def test_project_fingerprint_asks_for_the_non_cumulative_rule(monkeypatch):
    """project_fingerprint: every chunk is projected by the non-cumulative rule (the tree was
    traced with it). On a 2-level tree the root's stimulus weights are uniform, so the two
    rules give the same loadings and only the argument shows the choice."""
    acts = _fc_activations(n=50, seed=1)
    tree = trace(acts, k_fixed=[3, 3], n_branches=[1, 2])
    rng = np.random.default_rng(3)
    x0 = rng.random((300, 8))
    top = [x0, np.maximum(x0 @ acts.layers[0].weight.T, 0)]
    rules = []

    def spy(tree, inputs, **kw):
        rules.append(kw.get("cumulative_weights", "missing"))
        return project_stimuli_onto_tree(tree, inputs, **kw)

    monkeypatch.setattr(imagenet_heldout, "project_stimuli_onto_tree", spy)
    imagenet_heldout.project_fingerprint(tree, top)
    assert rules == [False] * 3, "one call per chunk of 128, each non-cumulative"


def test_imagenet_print_bundle_agreement_checks_the_paths(capsys):
    """print_bundle_agreement: per node the smallest loading correlation with the bundle;
    raises when a node's path is not the bundle's."""
    rng = np.random.default_rng(0)
    kids = [_bft_node((k,), rng.random((20, 2)), None) for k in (3, 0)]
    root = _bft_node((), rng.random((20, 3)), None, layer_idx=1, children=kids)
    tree = _result(root, np.zeros(20))
    idx = np.arange(0, 20, 2)
    ordered = [root, kids[1], kids[0]]
    bundle = {
        "nodes": [
            {"path": list(n.path), "stim_idx": idx, "img_factors": n.img_factors[idx]}
            for n in ordered
        ]
    }
    imagenet_heldout.print_bundle_agreement(tree, bundle)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and all("min corr 1.000" in line for line in lines)
    bundle["nodes"][2]["path"] = [5]
    with pytest.raises(ValueError):
        imagenet_heldout.print_bundle_agreement(tree, bundle)


def test_trace_top2_reads_its_cache(sandbox):
    """trace_top2 (ImageNet): the 2-level tree is cached as imagenet_top2.pkl and read from
    there without touching the experiment."""
    traced = {"tree": None, "val_index": np.arange(4), "cat": np.zeros(4), "fine": np.ones(4)}
    path = sandbox / "data" / "cache" / "appendix"
    path.mkdir(parents=True)
    (path / "imagenet_top2.pkl").write_bytes(pickle.dumps(traced))
    got = imagenet_heldout.trace_top2(None)  # a cache hit needs no Context
    assert set(got) == set(traced)
    np.testing.assert_array_equal(got["val_index"], traced["val_index"])


# ── imagenet_heldout: the measures ────────────────────────────────────────────


def test_unit_rows_have_length_one():
    """unit: rows of X scaled to unit length, directions kept."""
    X = np.array([[3.0, 4.0], [0.0, -2.0], [1e-3, 0.0]])
    U = imagenet_heldout.unit(X)
    np.testing.assert_allclose(np.linalg.norm(U, axis=1), 1, rtol=1e-6)
    np.testing.assert_allclose(U[0], [0.6, 0.8], rtol=1e-9)
    np.testing.assert_allclose(U[1], [0, -1], atol=1e-9)


def test_centroid_clf_is_nearest_centroid_by_cosine():
    """centroid_clf: nearest-centroid classifier by cosine, returning the class values; every
    stimulus counts by its direction only (a row's length changes nothing, in fitting or in
    prediction)."""
    rng = np.random.default_rng(0)
    classes = np.array([12, 3, 40])
    y = classes[rng.integers(0, 3, 90)]
    X = rng.random((90, 6)) + 2.0 * np.eye(6)[np.searchsorted(np.sort(classes), y) * 2]
    X_new = rng.random((40, 6))
    predict = imagenet_heldout.centroid_clf(X, y, classes)
    got = predict(X_new)

    centroids = []
    for c in classes:
        rows = X[y == c]
        centroids.append((rows / np.linalg.norm(rows, axis=1, keepdims=True)).mean(0))
    want = [classes[int(np.argmax([_cosine(x, m) for m in centroids]))] for x in X_new]
    np.testing.assert_array_equal(got, want)
    assert set(np.unique(got)) <= set(classes.tolist())

    np.testing.assert_array_equal(predict(X_new * rng.uniform(0.1, 50, (40, 1))), got)
    scaled = imagenet_heldout.centroid_clf(X * rng.uniform(0.1, 50, (90, 1)), y, classes)
    np.testing.assert_array_equal(scaled(X_new), got)
    # the planted clusters are recovered on the training stimuli
    assert (predict(X) == y).mean() > 0.95


def test_centroid_clf_differs_from_a_euclidean_centroid():
    """centroid_clf: by cosine, not by distance: a stimulus near the origin goes to the class
    whose direction it shares, not to the class whose centroid is closest."""
    X = np.array([[10.0, 0.0], [12.0, 0.0], [0.0, 1.0], [0.0, 1.2]])
    y = np.array([0, 0, 1, 1])
    predict = imagenet_heldout.centroid_clf(X, y, [0, 1])
    np.testing.assert_array_equal(predict(np.array([[0.5, 0.1], [0.1, 9.0]])), [0, 1])


def test_boot_ci_mean_and_interval():
    """boot_ci: [mean, 2.5th, 97.5th percentile] of the bootstrap means of hit; the interval of
    400 fair coin flips is the binomial one (about +- 1.96 * 0.025)."""
    hit = np.arange(400) % 2 == 0
    mean, lo, hi = imagenet_heldout.boot_ci(hit)
    assert mean == 0.5
    assert lo == pytest.approx(0.5 - 1.96 * 0.025, abs=0.008)
    assert hi == pytest.approx(0.5 + 1.96 * 0.025, abs=0.008)
    assert imagenet_heldout.boot_ci(hit) == [mean, lo, hi], "seeded: the same on every call"
    assert all(isinstance(v, float) for v in (mean, lo, hi))


def test_boot_ci_edge_cases():
    """boot_ci: nan when hit is empty; a constant hit gives a zero-width interval; the mean is
    exact and lies inside the interval."""
    assert all(np.isnan(v) for v in imagenet_heldout.boot_ci([]))
    assert len(imagenet_heldout.boot_ci([])) == 3
    assert imagenet_heldout.boot_ci(np.ones(30, bool)) == [1.0, 1.0, 1.0]
    assert imagenet_heldout.boot_ci(np.zeros(30, bool)) == [0.0, 0.0, 0.0]
    hit = np.random.default_rng(0).random(200) < 0.8
    mean, lo, hi = imagenet_heldout.boot_ci(hit)
    assert mean == pytest.approx(hit.mean()) and lo < mean < hi
    narrow_ci = imagenet_heldout.boot_ci(np.tile(hit, 16))
    assert narrow_ci[2] - narrow_ci[1] < (hi - lo) / 3, "16 times the stimuli: a quarter the width"


def test_weighted_purity_closed_forms():
    """weighted_purity: lambda-weighted mean over factors of the largest class share of the mean
    loading: 1 for one-class factors, 1 / n_classes for flat ones, and by hand for a mix."""
    labels = np.array([0] * 4 + [1] * 12 + [2] * 6)  # unequal class sizes
    classes = np.array([0, 1, 2])
    onehot = np.eye(3)[labels]
    pure = onehot[:, [2, 0, 1, 0]] * 3.0
    assert imagenet_heldout.weighted_purity(pure, np.array([1, 2, 3, 4.0]), labels, classes) == (
        pytest.approx(1.0)
    )
    flat = np.ones((22, 2))
    assert imagenet_heldout.weighted_purity(flat, np.ones(2), labels, classes) == pytest.approx(
        1 / 3
    )
    # factor 0 on class 0 only (share 1), factor 1 equal mean on classes 1 and 2 (share 1/2)
    mix = np.stack([onehot[:, 0], onehot[:, 1] + onehot[:, 2]], 1)
    got = imagenet_heldout.weighted_purity(mix, np.array([3.0, 1.0]), labels, classes)
    assert got == pytest.approx((3 * 1.0 + 1 * 0.5) / 4)
    # the share is of the mean loading per class: the class sizes do not matter
    assert imagenet_heldout.weighted_purity(mix, np.array([1.0, 3.0]), labels, classes) == (
        pytest.approx((1 * 1.0 + 3 * 0.5) / 4)
    )


def test_weighted_purity_matches_the_class_profile_reference():
    """weighted_purity: agrees with the lambda-weighted maximum of figexport.class_profile; a
    positive gain of lam or of one factor changes nothing; only the given classes count."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, 120)
    H = rng.gamma(0.7, size=(120, 6)) * (1 + 2 * (labels[:, None] == np.arange(6) % 5))
    lam = rng.random(6) + 0.1
    for classes in (np.arange(5), np.array([0, 2, 3])):
        prof = class_profile(SimpleNamespace(img_factors=H), labels, classes)
        want = float((prof.max(1) * lam).sum() / lam.sum())
        got = imagenet_heldout.weighted_purity(H, lam, labels, classes)
        assert got == pytest.approx(want, rel=1e-9)
        assert imagenet_heldout.weighted_purity(H, 7 * lam, labels, classes) == pytest.approx(got)
        gain = np.array([1, 30, 1, 0.2, 1, 1.0])
        assert imagenet_heldout.weighted_purity(H * gain, lam, labels, classes) == pytest.approx(
            got, rel=1e-6
        )


def test_class_shares_rows_sum_to_one_and_match_the_reference():
    """class_shares: (K, n_classes) each factor's mean loading per class divided by its sum
    over classes (the bundle's class profile)."""
    rng = np.random.default_rng(1)
    labels = rng.permutation(np.repeat([2, 5, 9], [10, 25, 7]))
    W = rng.gamma(0.8, size=(42, 4))
    got = imagenet_heldout.class_shares(W, labels)
    assert got.shape == (4, 3)
    np.testing.assert_allclose(got.sum(1), 1, atol=1e-9)
    want = class_profile(SimpleNamespace(img_factors=W), labels, [2, 5, 9])
    np.testing.assert_allclose(got, want, atol=1e-10)
    assert got[1, 2] == pytest.approx(
        W[labels == 9, 1].mean() / sum(W[labels == c, 1].mean() for c in (2, 5, 9))
    )


def test_max_rel():
    """max_rel: largest absolute difference of a and b relative to the largest |b|."""
    a = np.array([1.0, -4.0, 2.0])
    b = np.array([1.5, -5.0, 2.0])
    assert imagenet_heldout.max_rel(a, b) == pytest.approx(1.0 / 5.0)
    assert imagenet_heldout.max_rel(b, b) == 0.0
    assert isinstance(imagenet_heldout.max_rel(a, b), float)


def test_representation_selects_the_code():
    """representation: 'fingerprint' is F, 'penult' the classifier input (the last pooled
    layer), 'full' all pooled layers side by side."""
    d = {"F": np.ones((3, 2)), "pooled": [np.zeros((3, 4)), np.full((3, 5), 2.0)]}
    assert imagenet_heldout.representation(d, "fingerprint") is d["F"]
    np.testing.assert_array_equal(imagenet_heldout.representation(d, "penult"), d["pooled"][1])
    full = imagenet_heldout.representation(d, "full")
    assert full.shape == (3, 9)
    np.testing.assert_array_equal(full, np.hstack(d["pooled"]))


def test_root_call_is_the_category_with_the_largest_weighted_loading():
    """root_call: the category with the largest lambda-weighted loading sum over its root
    factors; only the first K0 columns of the fingerprint count."""
    fcat = np.array([0, 0, 3, 5])
    F = np.array(
        [
            [1.0, 0.0, 0.0, 0.9, 99.0],  # lambda decides: 0.9 * 2 > 1.0
            [0.6, 0.6, 0.0, 1.0, 99.0],  # two factors of category 0 add up: 1.2 > 1.0
            [0.0, 0.1, 0.5, 0.0, 99.0],
            [0.3, 0.0, 0.2, 0.2, 99.0],
        ]
    )
    ones = SimpleNamespace(lam=np.ones(4), fcat=fcat)
    np.testing.assert_array_equal(imagenet_heldout.root_call(F, ones), [0, 0, 3, 0])
    weighted = SimpleNamespace(lam=np.array([1.0, 1.0, 1.0, 2.0]), fcat=fcat)
    np.testing.assert_array_equal(imagenet_heldout.root_call(F, weighted), [5, 5, 3, 5])


def _pool(n, seed, k0=8, with_errors=True):
    """A synthetic pool: fingerprints whose root part is one-hot in the category, two pooled
    layers, the two fine classes of every category, and a network that errs on some stimuli."""
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 8, n)
    cat[:16] = np.repeat(np.arange(8), 2)  # every category at least twice
    pair = rng.integers(0, 2, n)
    pair[:16] = np.tile([0, 1], 8)
    fine = np.array([CATEGORY_CLASSES[CATEGORY_NAMES[c]][p] for c, p in zip(cat, pair)])
    root = 0.05 * rng.random((n, k0))
    root[np.arange(n), cat % k0] += 1 + rng.random(n)
    F = np.hstack([root, rng.random((n, 6))])
    pooled = [rng.random((n, 5)) + np.eye(8)[cat][:, :5], rng.random((n, 9)) + np.eye(9)[cat]]
    pred = fine.copy()
    if with_errors:
        wrong = rng.random(n) < 0.3
        pred[wrong] = rng.choice(ALL_FOCUS_IDX + [500, 600], wrong.sum())
    pred_cat = np.array([IDX_TO_CAT.get(int(p), -1) for p in pred])
    return dict(
        F=F,
        pooled=pooled,
        pred=pred,
        conf=rng.random(n),
        fine=fine,
        cat=cat,
        pred_cat=pred_cat,
        index=np.arange(n),
    )


def _readout(lam=None):
    """A readout with one root factor per category and classifiers that read a planted column."""
    clfs = {
        "fingerprint": lambda X: (10 * X[:, -1]).astype(int) % 8,
        "penult": lambda X: (10 * X[:, 0]).astype(int) % 8,
        "full": lambda X: (10 * X[:, 3]).astype(int) % 8,
    }
    return SimpleNamespace(lam=np.ones(8) if lam is None else lam, fcat=np.arange(8), clfs=clfs)


def test_evaluate_accuracies_on_a_planted_pool():
    """evaluate: n and [mean, lo, hi] of the network's class and category accuracy, the root
    call's and the centroid classifiers' category accuracy, and the agreement of the root call
    with the network's category where the network predicts one of the eight; mask selects the
    stimuli."""
    d = _pool(120, seed=0)
    readout = _readout()
    stored = _stored("imagenet_heldout")["pools"]["traced"]["per_category"]["dog"]
    for mask in (None, d["cat"] == 6, d["conf"] > 0.5):
        m = np.ones(120, bool) if mask is None else mask
        res = imagenet_heldout.evaluate(d, readout, mask)
        assert set(res) == set(stored)
        assert res["n"] == int(m.sum())
        y = d["cat"][m]
        assert res["net_fine_acc"][0] == pytest.approx((d["pred"] == d["fine"])[m].mean())
        assert res["net_cat_acc"][0] == pytest.approx((d["pred_cat"][m] == y).mean())
        # the root part is one-hot in the category and every category has its factor
        assert res["root_call_acc"] == [1.0, 1.0, 1.0]
        codes = {"fingerprint": d["F"], "penult": d["pooled"][-1], "full": np.hstack(d["pooled"])}
        for name, X in codes.items():
            want = (readout.clfs[name](X)[m] == y).mean()
            assert res[f"centroid_acc_{name}"][0] == pytest.approx(want), name
        in_eight = d["pred_cat"][m] >= 0
        assert res["root_call_eq_net_cat"][0] == pytest.approx(
            (d["pred_cat"][m] == y)[in_eight].mean()
        )
        for key, value in res.items():
            if key != "n":
                assert len(value) == 3 and value[1] <= value[0] <= value[2], key


def test_evaluate_when_the_network_leaves_the_eight_categories():
    """evaluate: where no selected stimulus is predicted in one of the eight categories, the
    agreement of the root call with the network's category is nan."""
    d = _pool(40, seed=1, with_errors=False)
    d["pred"] = np.full(40, 500)
    d["pred_cat"] = np.full(40, -1)
    res = imagenet_heldout.evaluate(d, _readout())
    assert all(np.isnan(v) for v in res["root_call_eq_net_cat"])
    assert res["net_cat_acc"] == [0.0, 0.0, 0.0] and res["net_fine_acc"][0] == 0.0
    assert res["root_call_acc"][0] == 1.0


def test_pool_results_purity_chance_and_per_category(capsys):
    """pool_results: the accuracies of evaluate, the root purity over the categories present
    with chance 1 / their number, the separability block for 12 or more stimuli of more than
    one category, and evaluate per category."""
    d = _pool(90, seed=2)
    keep = np.isin(d["cat"], [1, 4, 6])
    d = {k: ([p[keep] for p in v] if k == "pooled" else v[keep]) for k, v in d.items()}
    readout = _readout(lam=np.linspace(2, 1, 8))
    res = imagenet_heldout.pool_results("some pool", d, readout)
    capsys.readouterr()
    stored = _stored("imagenet_heldout")["pools"]["val_rest"]
    assert set(res) == set(stored)
    assert res["n"] == int(keep.sum())
    assert res["categories_present"] == [CATEGORY_NAMES[c] for c in (1, 4, 6)]
    assert res["root_purity_chance"] == pytest.approx(1 / 3)
    prof = class_profile(SimpleNamespace(img_factors=d["F"][:, :8]), d["cat"], [1, 4, 6])
    assert res["root_purity"] == pytest.approx(
        float((prof.max(1) * readout.lam).sum() / readout.lam.sum()), rel=1e-9
    )
    assert set(res["per_category"]) == set(res["categories_present"])
    assert sum(v["n"] for v in res["per_category"].values()) == res["n"]
    for c in (1, 4, 6):
        want = imagenet_heldout.evaluate(d, readout, d["cat"] == c)
        assert res["per_category"][CATEGORY_NAMES[c]] == want
    sep = res["separability"]
    assert set(sep) == set(stored["separability"])
    assert sep["match_dim"] == min(d["F"].shape[1], d["pooled"][-1].shape[1])
    assert sep["fp"]["dim"] == d["F"].shape[1] and sep["full"]["dim"] == 5 + 9
    assert sep["fp"]["sil"] > 0.3, "the planted categories are separable in the fingerprint"


def test_pool_results_skips_separability_for_small_or_one_category_pools(capsys):
    """pool_results: no separability block for fewer than 12 stimuli or a single category."""
    d = _pool(60, seed=3)
    readout = _readout()
    for keep in (np.arange(60) < 11, d["cat"] == 2):
        part = {k: ([p[keep] for p in v] if k == "pooled" else v[keep]) for k, v in d.items()}
        res = imagenet_heldout.pool_results("small", part, readout)
        assert "separability" not in res
        assert res["root_purity_chance"] == pytest.approx(1 / len(np.unique(part["cat"])))
    capsys.readouterr()


def test_strata_results_partition_the_pool(capsys):
    """strata_results: the held-out images by the network's outcome and by confidence tertile:
    right and wrong strata add up to the pool, the wrong-category stratum splits into another
    of the eight categories and outside them, the tertiles into thirds; where the network
    picks another of the eight, whether the root call follows the network or the label."""
    d = _pool(150, seed=4)
    readout = _readout()
    strata, edges = imagenet_heldout.strata_results(d, readout)
    capsys.readouterr()
    assert list(strata) == list(_stored("imagenet_heldout")["strata"])
    n = {name: res["n"] for name, res in strata.items()}
    assert n["net_fine_correct"] + n["net_fine_wrong"] == 150
    assert n["net_cat_correct"] + n["net_cat_wrong"] == 150
    assert n["net_cat_wrong_other8"] + n["net_cat_wrong_outside8"] == n["net_cat_wrong"]
    assert n["conf_low"] + n["conf_mid"] + n["conf_high"] == 150
    assert n["conf_low"] == n["conf_mid"] == n["conf_high"] == 50
    np.testing.assert_allclose(edges, np.sort(d["conf"])[[49, 99]], atol=0.02)
    assert np.sort(d["conf"])[49] < edges[0] <= np.sort(d["conf"])[50]

    assert n["net_fine_correct"] == int((d["pred"] == d["fine"]).sum())
    assert n["net_cat_wrong_outside8"] == int((d["pred_cat"] < 0).sum())
    assert strata["net_cat_correct"]["net_cat_acc"][0] == 1.0
    assert strata["net_cat_wrong"]["net_cat_acc"][0] == 0.0
    assert strata["net_fine_correct"]["net_fine_acc"][0] == 1.0

    # the planted root call is always the label, so it never follows a wrong network
    other8 = strata["net_cat_wrong_other8"]
    assert other8["wrong8_root_call_eq_true"] == [1.0, 1.0, 1.0]
    assert other8["wrong8_root_call_eq_net_pred"] == [0.0, 0.0, 0.0]
    wrong8 = (d["pred_cat"] != d["cat"]) & (d["pred_cat"] >= 0)
    for name in ("net_cat_correct", "net_cat_wrong_outside8", "net_fine_correct"):
        assert "wrong8_root_call_eq_true" not in strata[name], name
    assert ("wrong8_root_call_eq_true" in strata["conf_low"]) == bool(
        (wrong8 & (d["conf"] < edges[0])).any()
    )


def test_best_child_factor_finds_the_planted_split():
    """best_child_factor: (root factor, child factor, AUC) of the child factor that best
    separates the category's two classes on the traced stimuli of that category (largest
    |AUC - 0.5|, so an inverted factor counts too); None when no factor has a child."""
    rng = np.random.default_rng(0)
    n = 80
    cat = np.repeat([2, 5], 40)
    fine = np.where(np.arange(n) % 2, 751, 609)
    fine[cat == 5] = np.where(np.arange(40) % 2, 297, 294)
    F = rng.random((n, 10))
    block = {0: slice(4, 7), 2: slice(7, 10)}
    in_cat = cat == 2
    # root factor 2, child factor 1 (column 8): higher on the second class, within category 2
    F[in_cat, 8] = np.where(fine[in_cat] == 751, 2.0, 1.0) + 0.1 * rng.random(40)
    # a column that would separate perfectly over all stimuli, but not within the category
    F[:, 5] = np.where(cat == 2, 5.0, 0.0) + rng.random(n)
    pool = {"F": F, "cat": cat, "fine": fine}
    best = imagenet_heldout.best_child_factor(pool, 2, 751, np.array([0, 1, 2]), block)
    assert best == (2, 1, 1.0)

    F[in_cat, 8] = np.where(fine[in_cat] == 751, 1.0, 2.0) + 0.1 * rng.random(40)  # inverted
    best = imagenet_heldout.best_child_factor(pool, 2, 751, np.array([0, 1, 2]), block)
    assert best == (2, 1, 0.0)

    # only the listed root factors are searched; the best of factor 0's block by rank counting
    k, j, auc = imagenet_heldout.best_child_factor(pool, 2, 751, np.array([0, 1]), block)
    aucs = [_auc(fine[in_cat] == 751, F[in_cat, 4 + c]) for c in range(3)]
    assert k == 0 and j == int(np.argmax(np.abs(np.array(aucs) - 0.5)))
    assert auc == pytest.approx(aucs[j])
    assert imagenet_heldout.best_child_factor(pool, 2, 751, np.array([1, 3]), block) is None


def test_subcategory_results_fix_the_factor_and_its_sign_on_the_traced_images(capsys):
    """subcategory_results: per category the child factor that best separates its two classes
    on the traced images is fixed with its sign and its AUC measured again on held-out images
    of those classes; categories whose root factors have no child are left out."""
    rng = np.random.default_rng(0)
    first, second = CATEGORY_CLASSES["dog"]
    ci = CATEGORY_NAMES.index("dog")
    # root factors 1 and 3 are dog factors, only 3 has a child; factors 0 (airplane) and 2
    # (ship) have none, so their categories are left out
    fcat = np.array([0, ci, 1, ci])
    block = {3: slice(7, 10)}
    col = 9  # root factor 3, child factor 2

    def pool(n_dog, n_other, direction, seed):
        r = np.random.default_rng(seed)
        fine = np.concatenate([np.tile([first, second], n_dog // 2), np.full(n_other, 404)])
        cat = np.concatenate([np.full(n_dog, ci), np.zeros(n_other, int)])
        F = r.random((len(fine), 10))
        is_second = fine == second
        F[:, col] = np.where(is_second, direction, -direction) + 0.2 * r.random(len(fine))
        penult = r.random((len(fine), 5))
        penult[:, 3] = np.where(is_second, 1.0, 0.0) + 0.5 * r.random(len(fine))  # the best channel
        return {"F": F, "fine": fine, "cat": cat, "pooled": [r.random((len(fine), 2)), penult]}

    # on the traced images the factor is lower on the second class (AUC 0, sign -1)
    P = {
        "traced": pool(20, 12, -1.0, 1),
        "val_rest": pool(10, 6, -1.0, 2),  # the same direction: AUC 1 with the fixed sign
        "train16": pool(14, 4, +1.0, 3),  # the opposite direction: AUC 0
    }
    names = [f"class{i}" for i in range(1000)]
    out = imagenet_heldout.subcategory_results(P, fcat, block, names)
    capsys.readouterr()
    assert list(out) == ["dog"]
    rec = out["dog"]
    assert set(rec) == set(_stored("imagenet_heldout")["subcategory"]["dog"])
    assert rec["fine_classes"] == [f"class{first}", f"class{second}"]
    assert (rec["root_factor"], rec["child_factor"]) == (3, 2)
    assert rec["auc_traced"] == pytest.approx(1.0)
    assert rec["auc_val_rest"] == pytest.approx(1.0) and rec["n_val_rest"] == 10
    assert rec["auc_train16"] == pytest.approx(0.0) and rec["n_train16"] == 14
    held_y = np.concatenate([P[p]["fine"] for p in ("val_rest", "train16")])
    held_x = np.concatenate([P[p]["F"][:, col] for p in ("val_rest", "train16")])
    dog = np.isin(held_y, [first, second])
    assert rec["n_heldout"] == 24
    assert rec["auc_heldout"] == pytest.approx(_auc(held_y[dog] == second, -held_x[dog]))

    # the reference: the best single channel of the classifier input, chosen on the traced images
    traced_dog = P["traced"]["cat"] == ci
    y = P["traced"]["fine"][traced_dog] == second
    aucs = [_auc(y, P["traced"]["pooled"][-1][traced_dog, u]) for u in range(5)]
    assert int(np.argmax(np.abs(np.array(aucs) - 0.5))) == 3
    assert rec["penult_best_channel_auc_traced"] == pytest.approx(max(aucs[3], 1 - aucs[3]))
    held_penult = np.concatenate([P[p]["pooled"][-1][:, 3] for p in ("val_rest", "train16")])
    assert rec["penult_best_channel_auc_heldout"] == pytest.approx(
        _auc(held_y[dog] == second, held_penult[dog])
    )
    assert rng is not None


def test_subcategory_results_with_one_class_held_out(capsys):
    """subcategory_results: a held-out pool that holds only one of the two classes has no AUC
    (nan)."""
    first, second = CATEGORY_CLASSES["bear"]
    ci = CATEGORY_NAMES.index("bear")
    rng = np.random.default_rng(1)

    def pool(fine):
        fine = np.asarray(fine)
        return {
            "F": rng.random((len(fine), 6)),
            "fine": fine,
            "cat": np.full(len(fine), ci),
            "pooled": [rng.random((len(fine), 3))],
        }

    P = {
        "traced": pool([first, second] * 8),
        "val_rest": pool([first] * 5),
        "train16": pool([first, second] * 6),
    }
    fcat = np.full(3, ci)
    out = imagenet_heldout.subcategory_results(
        P, fcat, {1: slice(3, 6)}, [str(i) for i in range(1000)]
    )
    capsys.readouterr()
    rec = out["bear"]
    assert np.isnan(rec["auc_val_rest"]) and rec["n_val_rest"] == 5
    assert 0 <= rec["auc_train16"] <= 1 and 0.5 <= rec["auc_traced"] <= 1
    assert rec["root_factor"] == 1


# ── imagenet_heldout: analyze and export_traced ───────────────────────────────


def test_analyze_on_synthetic_pools(capsys):
    """analyze: the layout of imagenet_heldout.json (all but n_new_classes): each root factor's
    category from the traced loadings, lam_share, the round trip of the traced fingerprints,
    the four pools and the two held-out validation pools together, the strata of the latter and
    the within-category split."""
    rng = np.random.default_rng(0)
    pools = {
        "traced": _pool(96, seed=10, with_errors=False),
        "val_rest": _pool(60, seed=11),
        "val_new": _pool(70, seed=12),
        "train16": _pool(64, seed=13),
    }
    # the tree whose fingerprint the traced pool is: root (8 factors), children of factors 2, 6
    F = pools["traced"]["F"]
    planted = np.array([3, 0, 6, 1, 7, 2, 5, 4])  # root factor -> category
    for d in pools.values():  # reorder the root factors so that factor k means planted[k]
        d["F"] = np.hstack([d["F"][:, :8][:, planted], d["F"][:, 8:]])
    F = pools["traced"]["F"]
    lam = np.sort(rng.random(8) + 0.2)[::-1]
    kids = [_bft_node((2,), F[:, 8:11], None), _bft_node((6,), F[:, 11:14], None)]
    root = _bft_node((), F[:, :8], None, layer_idx=1, lam=lam, children=kids)
    traced = {"tree": _result(root, pools["traced"]["fine"]), "cat": pools["traced"]["cat"]}
    names = [f"class{i}" for i in range(1000)]
    out = imagenet_heldout.analyze(traced, pools, names)
    capsys.readouterr()

    stored = _stored("imagenet_heldout")
    assert set(out) | {"n_new_classes"} == set(stored)
    assert list(out["pools"]) == list(stored["pools"])
    for name in out["pools"]:
        assert set(out["pools"][name]) == set(stored["pools"][name]), name
    assert list(out["strata"]) == list(stored["strata"])

    assert out["round_trip_mean_corr"] == pytest.approx(1.0)
    assert out["root_factor_category"] == [CATEGORY_NAMES[c] for c in planted]
    np.testing.assert_allclose(out["lam_share"], lam / lam.sum(), rtol=1e-12)
    n = {name: res["n"] for name, res in out["pools"].items()}
    assert n == {"traced": 96, "val_rest": 60, "val_new": 70, "train16": 64, "val_heldout": 130}
    # the root part is one-hot in the category: the root call recovers it in every pool
    held = {k: np.concatenate([pools["val_rest"][k], pools["val_new"][k]]) for k in ("F", "cat")}
    for name, res in out["pools"].items():
        assert res["root_call_acc"][0] == 1.0, name
        # root purity: the lambda-weighted largest class share of each root factor's mean
        # loading (class_profile, the reference); about 1.5 / (1.5 + 7 * 0.025) = 0.9 here
        d = held if name == "val_heldout" else pools[name]
        prof = class_profile(SimpleNamespace(img_factors=d["F"][:, :8]), d["cat"], range(8))
        want = float((prof.max(1) * lam).sum() / lam.sum())
        assert res["root_purity"] == pytest.approx(want, abs=1e-9), name
        assert res["root_purity"] > 0.85 and res["root_purity_chance"] == pytest.approx(1 / 8)
    # centroid classifiers fitted on the traced stimuli recover the planted categories
    assert out["pools"]["traced"]["centroid_acc_fingerprint"][0] == 1.0
    assert out["pools"]["val_heldout"]["centroid_acc_fingerprint"][0] == 1.0
    assert out["pools"]["val_heldout"]["centroid_acc_penult"][0] > 0.6
    held_pred = np.concatenate([pools[p]["pred"] for p in ("val_rest", "val_new")])
    held_fine = np.concatenate([pools[p]["fine"] for p in ("val_rest", "val_new")])
    assert out["pools"]["val_heldout"]["net_fine_acc"][0] == pytest.approx(
        (held_pred == held_fine).mean()
    )
    conf = np.concatenate([pools[p]["conf"] for p in ("val_rest", "val_new")])
    np.testing.assert_allclose(out["conf_tertile_edges"], np.quantile(conf, [1 / 3, 2 / 3]))
    assert sum(out["strata"][s]["n"] for s in ("conf_low", "conf_mid", "conf_high")) == 130
    # only the categories of the root factors with a child (2 and 6) have a split one layer down
    assert set(out["subcategory"]) == {CATEGORY_NAMES[planted[2]], CATEGORY_NAMES[planted[6]]}
    for rec in out["subcategory"].values():
        assert rec["root_factor"] in (2, 6) and 0 <= rec["child_factor"] < 3
        assert rec["n_heldout"] == rec["n_val_rest"] + rec["n_train16"]


def _traced_from_the_stored_export():
    """The dict of trace_top2 that reproduces the stored imagenet_traced.json."""
    stored = _stored("imagenet_traced")
    W = np.array(stored["root_W"])
    root = _bft_node((), W, None, layer_idx=1, lam=stored["lam"])
    traced = {
        "tree": _result(root, stored["fine"]),
        "fine": np.array(stored["fine"]),
        "cat": np.array(stored["cat"]),
    }
    return stored, traced


@pytest.mark.slow
def test_export_traced_reproduces_the_stored_json(capsys):
    """Must hold: the script's JSON has the keys of the stored one and every number equals it:
    export_traced on the stored population and root loadings gives imagenet_traced.json again
    (fine, cat, root_W, lam, fine_ids, the names, the source that names the ported cache) and
    its checks against the committed circuits bundle pass."""
    stored, traced = _traced_from_the_stored_export()
    out = imagenet_heldout.export_traced(traced)
    capsys.readouterr()
    assert set(out) == set(stored)
    for key in ("fine", "cat", "root_W", "lam", "fine_ids", "fine_names", "category_names"):
        assert out[key] == stored[key], key
    assert out["source"] == stored["source"]
    assert "data/cache/appendix/imagenet_top2.pkl" in out["source"]
    assert np.shape(out["root_W"]) == (544, 16) and len(out["lam"]) == 16
    assert out["fine_ids"] == sorted(ALL_FOCUS_IDX) and len(out["fine_names"]) == 16
    assert out["category_names"] == CATEGORY_NAMES
    assert [IDX_TO_CAT[f] for f in out["fine"]] == out["cat"]
    assert set(out["checks"]) == set(stored["checks"])
    assert out["checks"]["cat_equals_stim_labels"] is True
    for key in ("root_W_max_rel_diff", "lam_max_rel_diff", "class_profile_max_abs_diff"):
        assert out["checks"][key] == pytest.approx(stored["checks"][key], rel=1e-6, abs=1e-12)
        assert out["checks"][key] < 1e-3


@pytest.mark.slow
def test_export_traced_raises_for_another_tree_or_population(capsys):
    """export_traced: the 2-level tree must be the committed tree on the committed population;
    raises when the categories, the root loadings or lambda differ from the circuits bundle."""
    _, traced = _traced_from_the_stored_export()
    other_cat = dict(traced, cat=np.roll(traced["cat"], 1))
    with pytest.raises(ValueError):
        imagenet_heldout.export_traced(other_cat)

    root = traced["tree"].root
    scaled = dict(
        traced,
        tree=_result(
            _bft_node((), root.img_factors * 1.01, None, lam=root.lambdas), traced["fine"]
        ),
    )
    with pytest.raises(ValueError):
        imagenet_heldout.export_traced(scaled)

    lam = root.lambdas.copy()
    lam[3] *= 1.05
    other_lam = dict(
        traced, tree=_result(_bft_node((), root.img_factors, None, lam=lam), traced["fine"])
    )
    with pytest.raises(ValueError):
        imagenet_heldout.export_traced(other_lam)
    capsys.readouterr()


def test_stored_imagenet_heldout_is_consistent():
    """Stored imagenet_heldout.json: 544 traced stimuli; the pooled held-out validation images
    are val_rest and val_new together; val_new holds at most 250 of the 50 validation images
    of each new class per category; train16 is 100 images of each of the 16 classes; the strata
    partition the held-out validation images; every interval contains its mean."""
    R = _stored("imagenet_heldout")
    pools = R["pools"]
    assert pools["traced"]["n"] == 544
    assert pools["val_rest"]["n"] == 16 * 50 - 544
    assert pools["val_heldout"]["n"] == pools["val_rest"]["n"] + pools["val_new"]["n"]
    assert list(R["n_new_classes"]) == CATEGORY_NAMES
    assert pools["val_new"]["n"] == sum(min(250, 50 * n) for n in R["n_new_classes"].values())
    assert pools["train16"]["n"] == 16 * 100
    assert pools["val_new"]["categories_present"] == [
        c for c in CATEGORY_NAMES if R["n_new_classes"][c] > 0
    ]
    for c, res in pools["val_new"]["per_category"].items():
        assert res["n"] == min(250, 50 * R["n_new_classes"][c]), c

    assert np.sum(R["lam_share"]) == pytest.approx(1.0)
    assert len(R["lam_share"]) == len(R["root_factor_category"]) == 16
    assert set(R["root_factor_category"]) <= set(CATEGORY_NAMES)
    assert R["round_trip_mean_corr"] > 0.99

    for name, res in pools.items():
        assert sum(v["n"] for v in res["per_category"].values()) == res["n"], name
        assert res["root_purity_chance"] == pytest.approx(1 / len(res["categories_present"]))
        assert res["root_purity_chance"] <= res["root_purity"] <= 1
        for key, value in res.items():
            if key.endswith("_acc") or key == "root_call_eq_net_cat":
                assert value[1] <= value[0] <= value[2] and 0 <= value[1] and value[2] <= 1, key

    n = {name: res["n"] for name, res in R["strata"].items()}
    total = pools["val_heldout"]["n"]
    assert n["net_fine_correct"] + n["net_fine_wrong"] == total
    assert n["net_cat_correct"] + n["net_cat_wrong"] == total
    assert n["net_cat_wrong_other8"] + n["net_cat_wrong_outside8"] == n["net_cat_wrong"]
    assert n["conf_low"] + n["conf_mid"] + n["conf_high"] == total
    assert max(n["conf_low"], n["conf_mid"], n["conf_high"]) - total / 3 < 1
    assert R["conf_tertile_edges"][0] < R["conf_tertile_edges"][1]
    # the accuracies of a pool are the count-weighted means of its strata
    whole = pools["val_heldout"]
    for key in ("net_cat_acc", "root_call_acc", "centroid_acc_fingerprint"):
        parts = [R["strata"][s] for s in ("conf_low", "conf_mid", "conf_high")]
        mixed = sum(p["n"] * p[key][0] for p in parts) / total
        assert mixed == pytest.approx(whole[key][0], abs=1e-9), key

    for c, rec in R["subcategory"].items():
        assert rec["n_heldout"] == rec["n_val_rest"] + rec["n_train16"], c
        assert rec["n_train16"] == 200 and 0.5 <= rec["auc_traced"] <= 1
        assert R["root_factor_category"][rec["root_factor"]] == c
