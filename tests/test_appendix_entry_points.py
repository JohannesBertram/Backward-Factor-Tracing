"""Tests for the entry points and loaders of the appendix experiment scripts (scripts/appendix).

Units:
- cnn_full_tree.py: worst_bundle_corr (agreement of a retraced tree with the committed circuits
  bundle, both signs) and main (the tree is written only when that agreement is high enough);
- common.py: load_cnn (the seed-0 CIFAR-10 CNN and its traced population);
- cnn_top2.py: main; cnn_subfactors.py: contact_sheet;
- imagenet_heldout.py: save_pickle / load_pickle, project_pools, main (stage dispatch);
- link_cnn.py: fit_root, run_fits, link_measures; link_mlp.py: main, score_layer;
- prune_baselines.py: main, load_mlp_replicate, load_cnn_replicate;
- subcircuit_prune_mlp.py: main; tau_sensitivity.py: load, run_seed, main;
- summarize_tau.py: main; summarize_prune_baselines.py: main.

The expected values come from the docstrings and from computations written here: planted trees
and bundles built by hand, small random networks whose forward pass is recomputed with hooks,
correlations and accuracies recomputed with numpy, the CIFAR-10 / MNIST test sets read with
torchvision, and the stored results in logs/results/appendix/ (the tables the summaries print
are recomputed from the JSON; the sub-circuit pruning is compared with its stored result).

Heavy collaborators (a full trace, hours of refits) are replaced by small stand-ins where a unit
only orchestrates them. Every test writes under tmp_path (BFT_OUTPUT_DIR); tests that need a
trained checkpoint or a dataset are marked slow and skip when the file is missing. Nothing needs
ImageNet or a GPU.
"""

import copy
import json
import math
import pickle
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "appendix"))

import cnn_full_tree  # noqa: E402
import cnn_subfactors  # noqa: E402
import cnn_top2  # noqa: E402
import common  # noqa: E402
import imagenet_heldout  # noqa: E402
import link_cnn  # noqa: E402
import link_mlp  # noqa: E402
import prune_baselines as pb  # noqa: E402  (as a module: it defines a function `test_batches`)
import subcircuit_prune_mlp  # noqa: E402
import summarize_prune_baselines  # noqa: E402
import summarize_tau  # noqa: E402
import tau_sensitivity as ts  # noqa: E402

import src.io.cache as cache_module  # noqa: E402
import src.pipeline.stages as stages_module  # noqa: E402
from src.core.collect import collect  # noqa: E402
from src.core.trace import trace  # noqa: E402
from src.io.models import SimpleMLP, SmallCNN  # noqa: E402
from src.pipeline.experiment import DATA_DIR, EXPERIMENTS, MODEL_ROOT  # noqa: E402
from src.pipeline.setups.cnn_cifar import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD  # noqa: E402
from src.pipeline.setups.cnn_cifar import test_transform as cifar_test_transform  # noqa: E402
from src.pipeline.setups.imagenet_cnn import (  # noqa: E402
    ALL_FOCUS_IDX,
    CATEGORY_CLASSES,
    CATEGORY_NAMES,
    IDX_TO_CAT,
)
from src.types import Activations, BFTNode, BFTResult  # noqa: E402

RESULTS = REPO / "logs" / "results" / "appendix"
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """Results and caches of every test go under tmp_path; the variable is restored afterwards."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def repo_results(monkeypatch):
    """Read the stored results of the repository (the summaries only read)."""
    monkeypatch.delenv("BFT_OUTPUT_DIR", raising=False)


def _stored(name):
    path = RESULTS / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.name} is not in this checkout")
    return json.loads(path.read_text())


def _appendix_cache(root):
    return Path(root).resolve() / "data" / "cache" / "appendix"


def _results_dir(root):
    return Path(root).resolve() / "logs" / "results" / "appendix"


# ── planted trees and bundles ─────────────────────────────────────────────────


def _node(path, img, *, neg=None, layer_idx=0, lam=None, con=None, children=()):
    """A BFTNode built by hand: stimulus loadings img (N, K), inhibitory loadings neg or None."""
    img = np.asarray(img, float)
    K = img.shape[1]
    return BFTNode(
        layer_idx=layer_idx,
        layer_name=f"layer{layer_idx}",
        layer_type="fc",
        path=tuple(path),
        weight=np.zeros((1, 1)),
        img_factors=img,
        connection_factors=np.ones((1, K)) if con is None else con,
        lambdas=np.ones(K) if lam is None else np.asarray(lam, float),
        stimulus_weights=np.ones(len(img)),
        neg_img_factors=neg,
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


N_FULL = 60
STIM_IDX = np.arange(0, N_FULL, 2)  # the bundle keeps every second stimulus


def _full_tree(seed=0):
    """A 3-level tree: root (3 factors, 2 inhibitory), children (0,) and (2,), grandchild (0, 0).

    Child (0,) has two inhibitory factors, child (2,) none, the grandchild one.
    """
    rng = np.random.default_rng(seed)

    def r(k):
        return rng.random((N_FULL, k))

    grand = _node((0, 0), r(2), neg=r(1), layer_idx=0)
    c0 = _node((0,), r(3), neg=r(2), layer_idx=1, children=[grand])
    c2 = _node((2,), r(2), neg=None, layer_idx=1)
    root = _node((), r(3), neg=r(2), layer_idx=2, children=[c0, c2])
    return _result(root, rng.integers(0, 10, N_FULL))


def _bundle_of(tree, stim_idx=STIM_IDX):
    """The circuits bundle a tree exports: per node its path and the loadings of the kept stimuli."""
    nodes = []
    for node in tree.nodes():
        neg = node.neg_img_factors
        nodes.append(
            {
                "path": list(node.path),
                "stim_idx": stim_idx,
                "img_factors": node.img_factors[stim_idx].copy(),
                "neg_img_factors": None if neg is None else neg[stim_idx].copy(),
            }
        )
    return {"nodes": nodes, "stim_labels": np.asarray(tree.targets)}


def _bundle_node(bundle, path):
    return next(n for n in bundle["nodes"] if tuple(n["path"]) == tuple(path))


def _with_corr(a, r, seed=0):
    """A column whose Pearson correlation with a is exactly r (up to rounding), shifted by 3."""
    rng = np.random.default_rng(seed)
    a = a - a.mean()
    e = rng.normal(size=len(a))
    e -= e.mean()
    e -= (e @ a) / (a @ a) * a
    return r * a / np.linalg.norm(a) + math.sqrt(1 - r * r) * e / np.linalg.norm(e) + 3.0


# ══ cnn_full_tree.worst_bundle_corr ═══════════════════════════════════════════


def test_worst_bundle_corr_is_one_when_the_bundle_is_the_tree():
    """worst_bundle_corr: a bundle exported from the tree itself gives 1 (every factor of every
    traced node, both signs, correlates perfectly with itself)."""
    tree = _full_tree()
    assert cnn_full_tree.worst_bundle_corr(tree, _bundle_of(tree)) == pytest.approx(1.0)


def test_worst_bundle_corr_sees_swapped_inhibitory_factors_below_the_root():
    """worst_bundle_corr: two inhibitory factors swapped at a non-root node lower the value,
    although every excitatory factor agrees: the result is the correlation of the two swapped
    columns on the bundle's stimuli."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    node = _bundle_node(bundle, (0,))
    node["neg_img_factors"] = node["neg_img_factors"][:, ::-1].copy()
    neg = tree.root.children[0].neg_img_factors[STIM_IDX]
    want = np.corrcoef(neg[:, 0], neg[:, 1])[0, 1]
    got = cnn_full_tree.worst_bundle_corr(tree, bundle)
    assert got == pytest.approx(want, abs=1e-12)
    assert got < 0.5


def test_worst_bundle_corr_is_the_minimum_over_nodes_and_signs():
    """worst_bundle_corr: the smallest correlation over all traced nodes and both signs; planted
    correlations 0.93 (an excitatory factor of the grandchild) and 0.8 (an inhibitory factor of
    the root) give 0.8, and 0.93 once the root agrees again."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    grand = _bundle_node(bundle, (0, 0))
    grand["img_factors"][:, 1] = _with_corr(grand["img_factors"][:, 1], 0.93, seed=1)
    root = _bundle_node(bundle, ())
    original = root["neg_img_factors"].copy()
    root["neg_img_factors"][:, 0] = _with_corr(original[:, 0], 0.8, seed=2)
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(0.8, abs=1e-9)
    root["neg_img_factors"] = original
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(0.93, abs=1e-9)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("side", ["tree", "bundle"])
@pytest.mark.parametrize("key", ["img_factors", "neg_img_factors"])
def test_worst_bundle_corr_is_nan_for_a_constant_loading(side, key):
    """worst_bundle_corr: NaN (not 1, not the minimum of the others) when one of the two
    loadings of a factor is constant on the bundle's stimuli, on either side and for either
    sign."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    if side == "tree":
        node = tree.root.children[0]
        values = getattr(node, key).copy()
        values[:, 0] = 0.25
        setattr(node, key, values)
    else:
        _bundle_node(bundle, (0,))[key][:, 0] = 0.25
    assert np.isnan(cnn_full_tree.worst_bundle_corr(tree, bundle))


@pytest.mark.parametrize("side", ["tree", "bundle"])
def test_worst_bundle_corr_raises_for_inhibitory_factors_on_one_side_only(side):
    """worst_bundle_corr: raises when a traced node has inhibitory factors in the tree but not in
    the bundle, or the other way round."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    if side == "tree":  # the tree has them at (0,), the bundle not
        _bundle_node(bundle, (0,))["neg_img_factors"] = None
    else:  # the bundle has them at (2,), the tree not
        _bundle_node(bundle, (2,))["neg_img_factors"] = np.random.default_rng(3).random(
            (len(STIM_IDX), 1)
        )
    with pytest.raises(ValueError):
        cnn_full_tree.worst_bundle_corr(tree, bundle)


@pytest.mark.parametrize("key", ["img_factors", "neg_img_factors"])
@pytest.mark.parametrize("change", ["fewer", "more"])
def test_worst_bundle_corr_raises_for_another_rank(key, change):
    """worst_bundle_corr: raises when the bundle has fewer or more factors of either sign at a
    traced node than the tree."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    node = _bundle_node(bundle, (0,))
    values = node[key]
    if change == "fewer":
        node[key] = values[:, :1].copy()
    else:
        node[key] = np.hstack([values, values[:, :1] + 1.0])
    with pytest.raises(ValueError):
        cnn_full_tree.worst_bundle_corr(tree, bundle)


def test_worst_bundle_corr_raises_for_a_traced_node_missing_from_the_bundle():
    """worst_bundle_corr: raises when a node of the tree has no node of the same path in the
    bundle."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    bundle["nodes"] = [n for n in bundle["nodes"] if tuple(n["path"]) != (0, 0)]
    with pytest.raises(ValueError):
        cnn_full_tree.worst_bundle_corr(tree, bundle)


def test_worst_bundle_corr_ignores_untraced_bundle_nodes_and_their_order():
    """worst_bundle_corr: nodes are matched by path; bundle nodes the tree did not trace (here
    with another rank and unrelated loadings) are ignored, and the order of the bundle's nodes
    does not matter."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    rng = np.random.default_rng(4)
    bundle["nodes"].append(
        {
            "path": [1],
            "stim_idx": STIM_IDX,
            "img_factors": rng.random((len(STIM_IDX), 5)),
            "neg_img_factors": rng.random((len(STIM_IDX), 4)),
        }
    )
    bundle["nodes"] = bundle["nodes"][::-1]
    assert cnn_full_tree.worst_bundle_corr(tree, bundle) == pytest.approx(1.0)


# ══ cnn_full_tree.main ════════════════════════════════════════════════════════

FULL_LAYERS = ["features.0", "features.4", "features.8", "features.12", "classifier"]


def _full_tree_stand_ins(monkeypatch, tree, bundle, acts=None):
    """Replace the model loading, the committed bundle and the trace by small stand-ins."""
    if acts is None:
        acts = SimpleNamespace(
            images=np.random.default_rng(5).random((N_FULL, 3, 4, 4)).astype(np.float32),
            targets=np.asarray(tree.targets),
            layers=[SimpleNamespace(name=name) for name in FULL_LAYERS],
        )
    calls = SimpleNamespace(traced=[], bundles=[])

    def trace_full(a):
        calls.traced.append(a)
        return tree

    def committed_bundle(experiment, kind="circuits"):
        calls.bundles.append((experiment, kind))
        return bundle

    monkeypatch.setattr(cnn_full_tree, "load_cnn", lambda: (object(), acts))
    monkeypatch.setattr(cnn_full_tree, "committed_bundle", committed_bundle)
    monkeypatch.setattr(cnn_full_tree, "trace_full", trace_full)
    return acts, calls


def test_cnn_full_tree_main_writes_an_agreeing_tree(monkeypatch, tmp_path, capsys):
    """cnn_full_tree main: a retraced tree that agrees with the cnn_cifar circuits bundle is
    written to data/cache/appendix/cnn_full_tree.pkl under the output folder, as the dict
    {tree, images, targets, layer_names} of the population it was traced on."""
    tree = _full_tree()
    acts, calls = _full_tree_stand_ins(monkeypatch, tree, _bundle_of(tree))
    cnn_full_tree.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert calls.traced == [acts]
    assert calls.bundles == [("cnn_cifar", "circuits")]
    path = _appendix_cache(tmp_path) / "cnn_full_tree.pkl"
    with open(path, "rb") as f:
        stored = pickle.load(f)
    assert set(stored) == {"tree", "images", "targets", "layer_names"}
    np.testing.assert_array_equal(stored["images"], acts.images)
    np.testing.assert_array_equal(stored["targets"], acts.targets)
    assert stored["layer_names"] == FULL_LAYERS
    for got, want in zip(stored["tree"].nodes(), tree.nodes()):
        assert got.path == want.path
        np.testing.assert_array_equal(got.img_factors, want.img_factors)


@pytest.mark.parametrize("corr", [0.5, 0.89])
def test_cnn_full_tree_main_refuses_a_tree_below_the_threshold(monkeypatch, tmp_path, capsys, corr):
    """cnn_full_tree main: a tree whose worst factor correlation with the bundle is below
    MIN_BUNDLE_CORR (0.9) raises and writes no file."""
    assert cnn_full_tree.MIN_BUNDLE_CORR == 0.9
    tree = _full_tree()
    bundle = _bundle_of(tree)
    node = _bundle_node(bundle, (2,))
    node["img_factors"][:, 1] = _with_corr(node["img_factors"][:, 1], corr, seed=6)
    _full_tree_stand_ins(monkeypatch, tree, bundle)
    with pytest.raises(ValueError):
        cnn_full_tree.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert not (_appendix_cache(tmp_path) / "cnn_full_tree.pkl").exists()


def test_cnn_full_tree_main_accepts_a_tree_just_above_the_threshold(monkeypatch, tmp_path, capsys):
    """cnn_full_tree main: a worst correlation of 0.91 (at least MIN_BUNDLE_CORR) is accepted."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    node = _bundle_node(bundle, (2,))
    node["img_factors"][:, 1] = _with_corr(node["img_factors"][:, 1], 0.91, seed=6)
    _full_tree_stand_ins(monkeypatch, tree, bundle)
    cnn_full_tree.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert (_appendix_cache(tmp_path) / "cnn_full_tree.pkl").exists()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_cnn_full_tree_main_refuses_a_nan_correlation(monkeypatch, tmp_path, capsys):
    """cnn_full_tree main: a constant loading (NaN correlation) is not taken as agreement: the
    run raises and writes no file."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    _bundle_node(bundle, (0, 0))["neg_img_factors"][:, 0] = 1.0
    _full_tree_stand_ins(monkeypatch, tree, bundle)
    with pytest.raises(ValueError):
        cnn_full_tree.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert not (_appendix_cache(tmp_path) / "cnn_full_tree.pkl").exists()


def test_cnn_full_tree_main_checks_the_population_before_the_trace(monkeypatch, tmp_path, capsys):
    """cnn_full_tree main: when the collected targets differ from the bundle's stim_labels the run
    raises before tracing and writes no file."""
    tree = _full_tree()
    bundle = _bundle_of(tree)
    bundle["stim_labels"] = np.roll(bundle["stim_labels"], 1)
    assert not np.array_equal(bundle["stim_labels"], tree.targets)
    _, calls = _full_tree_stand_ins(monkeypatch, tree, bundle)
    with pytest.raises(ValueError):
        cnn_full_tree.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert calls.traced == []
    assert not (_appendix_cache(tmp_path) / "cnn_full_tree.pkl").exists()


# ══ common.load_cnn (checkpoint and CIFAR-10) ═════════════════════════════════


def _require(path, what):
    if not Path(path).exists():
        pytest.skip(f"{what} is not available ({path})")


@pytest.fixture(scope="module")
def cnn_population(tmp_path_factory):
    """common.load_cnn on the CPU, loaded once for the module (about 30 s)."""
    _require(MODEL_ROOT / "cifar10_cnn_seed0", "the seed-0 CIFAR-10 checkpoint")
    _require(DATA_DIR / "cifar-10-batches-py", "CIFAR-10")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("BFT_OUTPUT_DIR", str(tmp_path_factory.mktemp("cnn_population")))
        model, acts = common.load_cnn(CPU)
    return SimpleNamespace(model=model, acts=acts)


@pytest.fixture(scope="module")
def cifar_test():
    """The CIFAR-10 test set as the cnn_cifar experiment normalizes it."""
    _require(DATA_DIR / "cifar-10-batches-py", "CIFAR-10")
    dataset = torchvision.datasets.CIFAR10(
        str(DATA_DIR), False, download=False, transform=cifar_test_transform()
    )
    X = torch.stack([dataset[i][0] for i in range(len(dataset))])
    return X, np.array(dataset.targets)


@pytest.mark.slow
def test_load_cnn_model_and_records(cnn_population):
    """load_cnn: a SmallCNN in eval mode, and the records of its four conv layers and its
    classifier in forward order (each layer reads the previous layer's channels; the first
    record's input is the image)."""
    model, acts = cnn_population.model, cnn_population.acts
    assert isinstance(model, SmallCNN) and not model.training
    assert [rec.kind for rec in acts.layers] == ["conv"] * 4 + ["fc"]
    assert [rec.module for rec in acts.layers] == FULL_LAYERS
    for lower, upper in zip(acts.layers[:-1], acts.layers[1:]):
        assert upper.weight.shape[1] == lower.weight.shape[0]
    np.testing.assert_array_equal(acts.layers[0].input, acts.images)
    for rec in acts.layers:
        np.testing.assert_array_equal(
            rec.weight, model.get_submodule(rec.module).weight.detach().numpy()
        )


@pytest.mark.slow
def test_load_cnn_population_is_200_correct_images_per_class_from_the_test_set(
    cnn_population, cifar_test
):
    """load_cnn: 200 images per class; acts.index holds their test-set positions (the images
    and labels there are the population's), and the model classifies every one correctly."""
    model, acts = cnn_population.model, cnn_population.acts
    X, y = cifar_test
    assert np.bincount(acts.targets.astype(int), minlength=10).tolist() == [200] * 10
    assert len(np.unique(acts.index)) == acts.n == 2000
    np.testing.assert_array_equal(acts.targets, y[acts.index])
    np.testing.assert_allclose(acts.images, X[acts.index].numpy(), atol=1e-6)
    with torch.no_grad():
        pred = model(torch.as_tensor(acts.images)).argmax(1).numpy()
    np.testing.assert_array_equal(pred, acts.targets)


@pytest.fixture(scope="module")
def cifar_scores(cnn_population, cifar_test):
    """The class scores of the CNN for every CIFAR-10 test image."""
    X, _ = cifar_test
    with torch.no_grad():
        return torch.cat([cnn_population.model(X[i : i + 500]) for i in range(0, len(X), 500)])


def _top_correct(score, pred, y, c, n=200):
    """Positions of the n correctly classified class-c test images with the largest score."""
    correct = np.flatnonzero((y == c) & (pred == c))
    return set(correct[np.argsort(score[correct])[::-1][:n]].tolist())


@pytest.mark.slow
def test_load_cnn_keeps_the_most_confident_correct_images_of_each_class(
    cnn_population, cifar_test, cifar_scores
):
    """load_cnn: per class the kept images are the 200 correctly classified test images with the
    highest confidence as the collected population reports it. For this network, whose class
    scores include negative values, that confidence is the exponential of the largest class
    score, so the ranking is the one of the largest class score."""
    acts = cnn_population.acts
    _, y = cifar_test
    top, pred = cifar_scores.max(1)
    top, pred = top.numpy(), pred.numpy()
    np.testing.assert_allclose(acts.confidences, np.exp(top[acts.index]), rtol=1e-5)
    for c in range(10):
        assert set(acts.index[acts.targets == c].tolist()) == _top_correct(top, pred, y, c), c


@pytest.mark.slow
def test_load_cnn_population_is_the_one_of_the_committed_bundle(cnn_population):
    """load_cnn: the population is the one the committed cnn_cifar circuits bundle was exported
    from (its stimulus labels, in order)."""
    try:
        bundle = common.committed_bundle("cnn_cifar")
    except FileNotFoundError:
        pytest.skip("the cnn_cifar circuits bundle is not in this checkout")
    np.testing.assert_array_equal(np.asarray(bundle["stim_labels"]), cnn_population.acts.targets)


# ══ cnn_top2.main ═════════════════════════════════════════════════════════════


def _top2_tree(seed=0, n=40):
    """Classifier root (3 factors, 1 inhibitory) with conv children (0,) and (2,)."""
    rng = np.random.default_rng(seed)
    kids = [
        _node((0,), rng.random((n, 2)), neg=rng.random((n, 2))),
        _node((2,), rng.random((n, 3)), neg=None),
    ]
    root = _node((), rng.random((n, 3)), neg=rng.random((n, 1)), layer_idx=1, children=kids)
    return _result(root, rng.integers(0, 10, n))


def _top2_bundle(tree, stim_idx):
    """The bundle's node list: the root first, then its children in path order."""
    nodes = [tree.root] + sorted(tree.root.children, key=lambda c: c.path)
    out = []
    for node in nodes:
        neg = node.neg_img_factors
        out.append(
            {
                "path": list(node.path),
                "stim_idx": stim_idx,
                "img_factors": node.img_factors[stim_idx].copy(),
                "neg_img_factors": None if neg is None else neg[stim_idx].copy(),
            }
        )
    return {"nodes": out, "stim_labels": np.asarray(tree.targets)}


def _top2_stand_ins(monkeypatch, tree, bundle, names=FULL_LAYERS):
    n = len(tree.targets)
    acts = SimpleNamespace(
        images=np.random.default_rng(1).random((n, 3, 4, 4)).astype(np.float32),
        targets=np.asarray(tree.targets),
        index=np.arange(n) * 3 + 7,
        layers=[SimpleNamespace(name=nm, kind="fc", weight=np.zeros((2, 2))) for nm in names],
    )
    traced = []
    monkeypatch.setattr(cnn_top2, "load_cnn", lambda: (object(), acts))
    monkeypatch.setattr(cnn_top2, "committed_bundle", lambda experiment, kind="circuits": bundle)
    monkeypatch.setattr(cnn_top2, "trace_top2", lambda a: traced.append(a) or tree)
    return acts, traced


def test_cnn_top2_main_writes_the_tree_with_its_stimuli(monkeypatch, tmp_path, capsys):
    """cnn_top2 main: an agreeing 2-level tree is written as data/cache/appendix/cnn_top2.pkl =
    {tree, images, targets, test_index, layer_names}, with the population's test-set positions
    and the names of the two traced records."""
    tree = _top2_tree()
    acts, traced = _top2_stand_ins(monkeypatch, tree, _top2_bundle(tree, np.arange(0, 40, 3)))
    cnn_top2.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert traced == [acts]
    with open(_appendix_cache(tmp_path) / "cnn_top2.pkl", "rb") as f:
        stored = pickle.load(f)
    assert set(stored) == {"tree", "images", "targets", "test_index", "layer_names"}
    np.testing.assert_array_equal(stored["test_index"], acts.index)
    np.testing.assert_array_equal(stored["targets"], acts.targets)
    np.testing.assert_array_equal(stored["images"], acts.images)
    assert stored["layer_names"] == ["features.12", "classifier"]
    np.testing.assert_array_equal(stored["tree"].root.img_factors, tree.root.img_factors)


def test_cnn_top2_main_raises_when_the_last_records_are_not_the_top_layers(
    monkeypatch, tmp_path, capsys
):
    """cnn_top2 main: raises before tracing unless the last two records are the last conv layer
    and the classifier."""
    tree = _top2_tree()
    names = ["features.0", "features.4", "features.8", "classifier", "features.12"]
    _, traced = _top2_stand_ins(monkeypatch, tree, _top2_bundle(tree, np.arange(40)), names)
    with pytest.raises(ValueError):
        cnn_top2.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert traced == []


def test_cnn_top2_main_raises_for_another_population(monkeypatch, tmp_path, capsys):
    """cnn_top2 main: raises before tracing when the targets differ from the bundle's labels."""
    tree = _top2_tree()
    bundle = _top2_bundle(tree, np.arange(40))
    bundle["stim_labels"] = (bundle["stim_labels"] + 1) % 10
    _, traced = _top2_stand_ins(monkeypatch, tree, bundle)
    with pytest.raises(ValueError):
        cnn_top2.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert traced == []
    assert not (_appendix_cache(tmp_path) / "cnn_top2.pkl").exists()


def test_cnn_top2_main_writes_nothing_for_a_disagreeing_tree(monkeypatch, tmp_path, capsys):
    """cnn_top2 main: a retrace whose inhibitory factors come out in another order raises and
    writes no file."""
    tree = _top2_tree()
    bundle = _top2_bundle(tree, np.arange(40))
    bundle["nodes"][1]["neg_img_factors"] = bundle["nodes"][1]["neg_img_factors"][:, ::-1].copy()
    _top2_stand_ins(monkeypatch, tree, bundle)
    with pytest.raises(ValueError):
        cnn_top2.main(["--out", str(tmp_path)])
    capsys.readouterr()
    assert not (_appendix_cache(tmp_path) / "cnn_top2.pkl").exists()


# ══ cnn_subfactors.contact_sheet ══════════════════════════════════════════════


@pytest.mark.slow
def test_contact_sheet_draws_the_strongest_stimuli_of_every_factor(monkeypatch, tmp_path):
    """contact_sheet: one row per factor of the conv node; per row a label with the factor's
    lambda share, its purity for the circuit's class, its flip-self correlation F[k, k] and its
    best other mirror factor, then the N_TOP stimuli with the largest loading, strongest first,
    as un-normalized images titled with their class. The sheet is written as a PNG."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    N, K, cls = 30, 3, 4
    img = rng.random((N, K))
    lam = np.array([3.0, 2.0, 1.0])
    node = SimpleNamespace(img_factors=img, lambdas=lam, factor_idx=5)
    F = np.array([[0.9, 0.1, 0.7], [0.2, 0.3, 0.8], [0.6, 0.05, 0.4]])
    images = rng.normal(size=(N, 3, 8, 8)).astype(np.float32)
    targets = rng.integers(0, 10, N)
    targets[:6] = cls

    figures = []
    save = plt.savefig

    def spy(path, **kwargs):
        figures.append(plt.gcf())
        return save(path, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy)
    path = tmp_path / "sheet.png"
    cnn_subfactors.contact_sheet(path, 2, node, cls, F, images, targets)

    n_top = cnn_subfactors.N_TOP
    with Image.open(path) as png:
        width, height = png.size
    assert abs(width - (n_top + 1) * 0.9 * 110) <= 1 and abs(height - K * 0.95 * 110) <= 1
    (fig,) = figures
    axes = np.array(fig.axes).reshape(K, n_top + 1)
    name = CIFAR10_CLASSES[cls]
    mean, std = np.array(CIFAR10_MEAN), np.array(CIFAR10_STD)
    for k in range(K):
        label = " ".join(t.get_text() for t in axes[k, 0].texts)
        share = lam[k] / lam.sum()
        purity = img[targets == cls, k].sum() / img[:, k].sum()
        other = max((j for j in range(K) if j != k), key=lambda j: F[k, j])
        assert f"f{k}  {share:.2f}" in label
        assert f"{name[:5]} {purity:.2f}" in label
        assert f"flip-self {F[k, k]:.2f}" in label
        assert f"flip->f{other} {F[k, other]:.2f}" in label
        strongest = np.argsort(-img[:, k])[:n_top]
        for j, s in enumerate(strongest):
            ax = axes[k, j + 1]
            want = np.clip(images[s].transpose(1, 2, 0) * std + mean, 0, 1)
            np.testing.assert_allclose(np.asarray(ax.images[0].get_array()), want, atol=1e-6)
            assert ax.get_title() == CIFAR10_CLASSES[targets[s]][:4]
    assert "circuit 2" in fig._suptitle.get_text() and "f5" in fig._suptitle.get_text()
    assert name in fig._suptitle.get_text()


# ══ imagenet_heldout: save_pickle / load_pickle ═══════════════════════════════


def test_save_pickle_and_load_pickle_round_trip(tmp_path):
    """save_pickle / load_pickle: an object written is read back equal (arrays, nested dicts and
    a circuit tree); writing again replaces the file; a missing file raises."""
    tree = _top2_tree()
    obj = {"tree": tree, "val_index": np.arange(5), "nested": {"a": [1, 2.5, "x"], "b": None}}
    path = tmp_path / "obj.pkl"
    imagenet_heldout.save_pickle(path, obj)
    back = imagenet_heldout.load_pickle(path)
    assert back["nested"] == obj["nested"]
    np.testing.assert_array_equal(back["val_index"], obj["val_index"])
    np.testing.assert_array_equal(back["tree"].root.img_factors, tree.root.img_factors)
    assert [n.path for n in back["tree"].nodes()] == [n.path for n in tree.nodes()]
    imagenet_heldout.save_pickle(path, [1, 2])
    assert imagenet_heldout.load_pickle(path) == [1, 2]
    with pytest.raises(FileNotFoundError):
        imagenet_heldout.load_pickle(tmp_path / "missing.pkl")


# ══ imagenet_heldout.project_pools ════════════════════════════════════════════

IMG = 64  # side of the synthetic ImageNet images
NON_FOCUS = [c for c in range(1000) if c not in ALL_FOCUS_IDX]
# per category two classes the network was never traced on
NEW_CLASSES = {c: NON_FOCUS[2 * i : 2 * i + 2] for i, c in enumerate(CATEGORY_NAMES)}
# a focus class that sits outside its category's synset, like tusker and warplane
OUTSIDE_SYNSET = CATEGORY_CLASSES[CATEGORY_NAMES[3]][1]
UNRELATED = NON_FOCUS[-1]  # in no category


def _leaves():
    return {
        c: sorted([x for x in CATEGORY_CLASSES[c] if x != OUTSIDE_SYNSET] + NEW_CLASSES[c])
        for c in CATEGORY_NAMES
    }


def _category_of(fine):
    """The category of an ImageNet class in the synthetic hierarchy (-1 outside)."""
    if fine in IDX_TO_CAT:
        return IDX_TO_CAT[fine]
    for ci, c in enumerate(CATEGORY_NAMES):
        if fine in NEW_CLASSES[c]:
            return ci
    return -1


def _image(i):
    g = torch.Generator().manual_seed(int(i))
    return torch.rand(3, IMG, IMG, generator=g)


class _FakeVal(Dataset):
    """A validation set: image i is a fixed random image, with the given ImageNet class."""

    def __init__(self, targets):
        self.targets = list(targets)
        self.wnids = [f"n{i:08d}" for i in range(1000)]
        self.classes = [(f"name{i}", f"alias{i}") for i in range(1000)]
        self.transform = torchvision.transforms.ToTensor()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return _image(i), self.targets[i]


def _train_image(cls):
    """The one image every train file of a class holds (so any draw is known)."""
    rng = np.random.default_rng(10_000 + cls)
    return rng.integers(0, 256, (IMG, IMG, 3), dtype=np.uint8)


def _squeezenet(forced_class):
    """A random SqueezeNet 1.1 whose classifier always predicts forced_class."""
    torch.manual_seed(0)
    model = torchvision.models.squeezenet1_1(weights=None).eval()
    with torch.no_grad():
        model.classifier[1].weight.zero_()
        model.classifier[1].bias.fill_(-1.0)
        model.classifier[1].bias[forced_class] = 1.0
    return model


def _top_inputs_by_hooks(model, x):
    """Inputs of the last squeeze conv and of the classifier conv, by a plain forward pass."""
    seen = {}
    mods = dict(model.named_modules())
    hooks = [
        mods[n].register_forward_hook(lambda m, i, o, n=n: seen.__setitem__(n, i[0].clone()))
        for n in ("features.12.squeeze", "classifier.1")
    ]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return [seen["features.12.squeeze"].numpy(), seen["classifier.1"].numpy()]


def _fingerprint_stand_in(tree, top):
    """Stand-in for the projection: the spatial means of the two inputs, side by side."""
    return np.hstack([t.mean((2, 3)) for t in top])


@pytest.fixture
def fake_imagenet(tmp_path, monkeypatch):
    """A validation set and a train folder of the 16 focus classes, small pool sizes."""
    targets = []
    for c in ALL_FOCUS_IDX:
        targets += [c] * 3
    for c in CATEGORY_NAMES:
        for x in NEW_CLASSES[c]:
            targets += [x] * 2
    targets += [UNRELATED] * 3
    val_ds = _FakeVal(targets)
    t = np.array(targets)
    val_index = np.sort(np.concatenate([np.flatnonzero(t == c)[:2] for c in ALL_FOCUS_IDX]))
    root = tmp_path / "imagenet"
    for c in ALL_FOCUS_IDX:
        folder = root / "train" / val_ds.wnids[c]
        folder.mkdir(parents=True)
        for j in range(3):
            Image.fromarray(_train_image(c)).save(folder / f"img{j}.png")
    monkeypatch.setenv("BFT_IMAGENET_DIR", str(root))
    monkeypatch.setattr(imagenet_heldout, "N_TRAIN_PER_CLASS", 2)
    monkeypatch.setattr(imagenet_heldout, "N_NEW_PER_CATEGORY", 3)
    traced = {"tree": object(), "val_index": val_index}
    return SimpleNamespace(val_ds=val_ds, targets=t, traced=traced)


@pytest.mark.slow
@pytest.mark.parametrize("forced", ["focus", "new", "outside"])
def test_project_pools_on_a_synthetic_imagenet(fake_imagenet, monkeypatch, capsys, forced):
    """project_pools: per pool, in pool order, the fingerprint of the inputs of the tree's two
    records, the network's decision, the labels, their categories (from the hierarchy, focus
    classes outside their synset by their own category), the category of the predicted class
    (-1 outside the eight) and the indices: validation indices of the traced images, of the
    other images of the 16 traced classes and of a draw of the new classes, row numbers for the
    train images. The result is cached and read back without recomputation."""
    fake = fake_imagenet
    forced_class = {"focus": ALL_FOCUS_IDX[5], "new": NEW_CLASSES["dog"][0], "outside": UNRELATED}
    forced_class = forced_class[forced]
    model = _squeezenet(forced_class)
    received = []

    def fingerprint(tree, top):
        received.append(tree)
        return _fingerprint_stand_in(tree, top)

    monkeypatch.setattr(imagenet_heldout, "project_fingerprint", fingerprint)
    P = imagenet_heldout.project_pools(
        model, fake.val_ds, fake.traced, _leaves(), CPU, num_workers=0
    )
    capsys.readouterr()
    assert list(P) == ["traced", "val_rest", "val_new", "train16"]
    assert all(tree is fake.traced["tree"] for tree in received) and len(received) == 4

    t = fake.targets
    focus = np.flatnonzero(np.isin(t, ALL_FOCUS_IDX))
    np.testing.assert_array_equal(P["traced"]["index"], fake.traced["val_index"])
    np.testing.assert_array_equal(
        P["val_rest"]["index"], np.setdiff1d(focus, fake.traced["val_index"])
    )
    new_index = P["val_new"]["index"]
    new_cats = [_category_of(int(t[i])) for i in new_index]
    assert np.bincount(new_cats, minlength=8).tolist() == [3] * 8
    assert all(t[i] in NEW_CLASSES[CATEGORY_NAMES[ci]] for i, ci in zip(new_index, new_cats))
    np.testing.assert_array_equal(P["train16"]["index"], np.arange(32))

    pred_cat = _category_of(forced_class)
    for name, d in P.items():
        n = len(d["index"])
        if name == "train16":
            fine = np.repeat(ALL_FOCUS_IDX, 2)
            x = torch.stack([torch.as_tensor(_train_image(c)).permute(2, 0, 1) / 255 for c in fine])
        else:
            fine = t[d["index"]]
            x = torch.stack([_image(i) for i in d["index"]])
        np.testing.assert_array_equal(d["fine"], fine)
        np.testing.assert_array_equal(d["cat"], [_category_of(int(f)) for f in fine])
        np.testing.assert_array_equal(d["pred"], np.full(n, forced_class))
        np.testing.assert_array_equal(d["pred_cat"], np.full(n, pred_cat))
        np.testing.assert_allclose(d["conf"], np.e / (np.e + 999), rtol=1e-5)
        want_F = _fingerprint_stand_in(None, _top_inputs_by_hooks(model, x))
        np.testing.assert_allclose(d["F"], want_F, rtol=1e-4, atol=1e-6)
        assert len(d["pooled"]) == 9 and all(p.shape[0] == n for p in d["pooled"])
    outside = P["val_rest"]["fine"] == OUTSIDE_SYNSET
    assert outside.any() and (P["val_rest"]["cat"][outside] == IDX_TO_CAT[OUTSIDE_SYNSET]).all()

    assert (imagenet_heldout.cache_dir() / imagenet_heldout.PROJECTION_CACHE).exists()

    def fail(*args, **kwargs):
        raise AssertionError("the cached projection must be read, not recomputed")

    monkeypatch.setattr(imagenet_heldout, "build_pools", fail)
    monkeypatch.setattr(imagenet_heldout, "spine_inputs", fail)
    again = imagenet_heldout.project_pools(model, fake.val_ds, fake.traced, _leaves(), CPU)
    for name in P:
        np.testing.assert_array_equal(again[name]["F"], P[name]["F"])
        np.testing.assert_array_equal(again[name]["index"], P[name]["index"])


# ══ imagenet_heldout.main ═════════════════════════════════════════════════════


def _pool(n, seed, k0=8, with_errors=True):
    """A synthetic pool: fingerprints whose root part is one-hot in the category, two pooled
    layers, the two traced classes of every category, a network that errs on some stimuli."""
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 8, n)
    cat[:16] = np.repeat(np.arange(8), 2)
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


class _RecordingContext(dict):
    """A stand-in for the experiment Context that records which entries are read."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read = []

    def __getitem__(self, key):
        self.read.append(key)
        return super().__getitem__(key)


@pytest.fixture
def imagenet_main_case(monkeypatch, tmp_path):
    """Cached stand-ins for the trace and the projection, a recording Context and hierarchy."""
    pools = {
        "traced": _pool(96, seed=10, with_errors=False),
        "val_rest": _pool(60, seed=11),
        "val_new": _pool(70, seed=12),
        "train16": _pool(64, seed=13),
    }
    F = pools["traced"]["F"]
    lam = np.linspace(2.0, 0.6, 8)
    kids = [_node((2,), F[:, 8:11]), _node((6,), F[:, 11:14])]
    root = _node((), F[:, :8], layer_idx=1, lam=lam, children=kids)
    cat, fine = pools["traced"]["cat"], pools["traced"]["fine"]
    traced = {
        "tree": _result(root, fine),
        "val_index": np.arange(96),
        "cat": cat,
        "fine": fine,
    }
    cache = _appendix_cache(tmp_path)
    cache.mkdir(parents=True)
    imagenet_heldout.save_pickle(cache / imagenet_heldout.TREE_CACHE, traced)

    val_ds = _FakeVal([0])
    ctx = _RecordingContext(data=SimpleNamespace(val_ds=val_ds), model=object())
    contexts = []

    def context(exp, seed, device):
        contexts.append((exp, seed))
        return ctx

    leaves = {
        c: sorted(CATEGORY_CLASSES[c] + NEW_CLASSES[c][: i % 3])
        for i, c in enumerate(CATEGORY_NAMES)
    }
    leaves_calls = []
    monkeypatch.setattr(imagenet_heldout, "Context", context)
    monkeypatch.setattr(
        imagenet_heldout, "category_leaves", lambda wnids: leaves_calls.append(wnids) or leaves
    )

    # the committed bundle of the imagenet_cnn tree: the planted root on the planted population
    W = F[:, :8]
    shares = np.stack([W[cat == c].mean(0) for c in range(8)], axis=1)
    shares /= shares.sum(1, keepdims=True)
    stim_idx = np.arange(0, 96, 4)
    bundle = {
        "nodes": [
            {"class_profile": shares, "stim_idx": stim_idx, "img_factors": W[stim_idx], "lam": lam}
        ],
        "stim_labels": cat,
        "category_names": list(CATEGORY_NAMES),
    }
    monkeypatch.setattr(
        imagenet_heldout, "committed_bundle", lambda experiment, kind="circuits": bundle
    )
    return SimpleNamespace(
        pools=pools,
        traced=traced,
        ctx=ctx,
        contexts=contexts,
        leaves=leaves,
        leaves_calls=leaves_calls,
        val_ds=val_ds,
        cache=cache,
        W=W,
        lam=lam,
    )


def test_imagenet_main_stage_trace_stops_after_the_tree(imagenet_main_case, tmp_path, capsys):
    """imagenet_heldout main --stage trace: the 2-level tree is read from its cache and the run
    stops: neither the data nor the model is touched, nothing is projected or written."""
    case = imagenet_main_case
    imagenet_heldout.main(["--stage", "trace", "--out", str(tmp_path)])
    capsys.readouterr()
    assert case.contexts == [(EXPERIMENTS["imagenet_cnn"], 0)]
    assert case.ctx.read == [] and case.leaves_calls == []
    assert not (case.cache / imagenet_heldout.PROJECTION_CACHE).exists()
    assert not list(_results_dir(tmp_path).glob("*.json"))


def test_imagenet_main_stage_project_stops_after_the_projection(
    imagenet_main_case, tmp_path, capsys
):
    """imagenet_heldout main --stage project: the hierarchy is read for the validation set's
    WordNet ids, the projection comes from its cache, and the run stops before the analysis
    (no results JSON)."""
    case = imagenet_main_case
    imagenet_heldout.save_pickle(case.cache / imagenet_heldout.PROJECTION_CACHE, case.pools)
    imagenet_heldout.main(["--stage", "project", "--out", str(tmp_path)])
    capsys.readouterr()
    assert case.leaves_calls == [case.val_ds.wnids]
    assert "model" in case.ctx.read and "data" in case.ctx.read
    assert not list(_results_dir(tmp_path).glob("*.json"))


def test_imagenet_main_analyze_writes_both_results(imagenet_main_case, tmp_path, capsys):
    """imagenet_heldout main (default stage analyze): writes imagenet_heldout.json, whose
    n_new_classes counts the classes under each category that the trace did not see and whose
    class names are the validation set's first names, and imagenet_traced.json with the traced
    population and root loadings."""
    case = imagenet_main_case
    imagenet_heldout.save_pickle(case.cache / imagenet_heldout.PROJECTION_CACHE, case.pools)
    imagenet_heldout.main(["--out", str(tmp_path)])
    capsys.readouterr()
    res = json.loads((_results_dir(tmp_path) / "imagenet_heldout.json").read_text())
    stored = _stored("imagenet_heldout")
    assert set(res) == set(stored)
    assert res["n_new_classes"] == {
        c: len(set(case.leaves[c]) - set(ALL_FOCUS_IDX)) for c in CATEGORY_NAMES
    }
    assert res["round_trip_mean_corr"] == pytest.approx(1.0)
    assert {name: r["n"] for name, r in res["pools"].items()} == {
        "traced": 96,
        "val_rest": 60,
        "val_new": 70,
        "train16": 64,
        "val_heldout": 130,
    }
    assert res["subcategory"], "the planted children give a split one module back"
    for c, rec in res["subcategory"].items():
        assert rec["fine_classes"] == [f"name{i}" for i in CATEGORY_CLASSES[c]]

    exported = json.loads((_results_dir(tmp_path) / "imagenet_traced.json").read_text())
    np.testing.assert_allclose(exported["root_W"], case.W)
    np.testing.assert_allclose(exported["lam"], case.lam)
    assert exported["fine"] == case.traced["fine"].tolist()
    assert exported["cat"] == case.traced["cat"].tolist()
    assert exported["checks"]["cat_equals_stim_labels"] is True


# ══ link_cnn: fit_root, run_fits, link_measures ═══════════════════════════════


def _structured_images(n_per, seed, n_templates=4):
    g = torch.Generator().manual_seed(seed)
    templates = torch.randn(n_templates, 3, 32, 32, generator=g)
    which = torch.arange(n_templates).repeat_interleave(n_per)
    return templates[which] + 0.6 * torch.randn(len(which), 3, 32, 32, generator=g)


@pytest.fixture(scope="module")
def small_cnn():
    """A narrow 4-class SmallCNN with random weights, and the records of all its layers on
    images it classifies as their targets (batch-norm statistics set by passes in train mode)."""
    torch.manual_seed(0)
    model = SmallCNN(channels=(8, 8, 16, 32), n_classes=4)
    X = _structured_images(30, seed=1)
    model.train()
    with torch.no_grad():
        for _ in range(20):
            model(X)
    model.eval()
    with torch.no_grad():
        y = model(X).argmax(1)
    acts = collect(model, DataLoader(TensorDataset(X, y), 40), only_correct=True)
    assert [rec.name for rec in acts.layers[-2:]] == ["features.12", "classifier"]
    return SimpleNamespace(model=model, acts=acts)


def _top_records(acts):
    """The last two records only, as an Activations (the link test's two layers)."""
    return Activations(
        layers=acts.layers[-2:],
        images=acts.images,
        targets=acts.targets,
        labels_raw=acts.labels_raw,
        confidences=acts.confidences,
        index=acts.index,
    )


def test_fit_root_is_the_traced_classifier_node_and_is_cached(small_cnn, monkeypatch, capsys):
    """fit_root: the classifier node under uniform weights as the trace fits it (k_max 14):
    loadings, connection factors and lambdas of both signs equal the root of a trace of the
    classifier record; the fit is cached as 'root' and read back without refitting."""
    acts = small_cnn.acts
    fit = link_cnn.fit_root(acts)
    capsys.readouterr()
    fc_only = Activations(
        layers=acts.layers[-1:],
        images=acts.images,
        targets=acts.targets,
        labels_raw=acts.labels_raw,
        confidences=acts.confidences,
        index=acts.index,
    )
    root = trace(fc_only, k_max=[14], n_branches=[1]).root
    np.testing.assert_allclose(fit[0], root.img_factors, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(fit[1], root.connection_factors, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(fit[2], root.lambdas, rtol=1e-6)
    for got, want in zip(
        fit[4:7], (root.neg_img_factors, root.neg_connection_factors, root.neg_lambdas)
    ):
        if want is None:
            assert got is None
        else:
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)
    assert link_cnn.fit_path("root").exists()

    def no_refit(*args, **kwargs):
        raise AssertionError("the cached root must be read")

    monkeypatch.setattr(link_cnn, "trace_single_layer", no_refit)
    again = link_cnn.fit_root(acts)
    np.testing.assert_array_equal(again[0], fit[0])


def _expected_fit_names(K):
    """The conv fits the module docstring lists: per child the fit under its weights, its held-out
    fit, a seed refit for the first four children, two permuted-weight fits and one held-out
    permuted fit; once the uniform fit and its held-out fit."""
    names = {"L4_uniform", "L4_ho_uniform"}
    for k in range(K):
        names |= {f"c{k}_actual", f"c{k}_ho_actual", f"c{k}_perm0", f"c{k}_perm1", f"c{k}_ho_perm0"}
        if k < 4:
            names.add(f"c{k}_seed1")
    return names


def _recording_conv_fit(calls):
    """Stand-in for fit_conv_pos: returns the weights it was given in place of loadings."""

    def fit(W, fmap, sw, k_max, seed=0, init=None):
        calls.append(k_max)
        return (np.asarray(sw).copy(), {"seed": seed, "init": init}, np.ones(2))

    return fit


@pytest.mark.slow
def test_run_fits_fits_every_control_under_the_right_weights(small_cnn, monkeypatch, capsys):
    """run_fits: the root and every conv fit of the docstring's list are computed and cached.
    A child's fit uses the weights the trace passes to that child; its held-out fit the same
    weights on a stratified 70% split (zero elsewhere); the permuted fits a permutation of them;
    the seed refit seed 1 with random init; the uniform fit 0.5 for every stimulus and its
    held-out fit 0.5 on the same split. The conv fits use the rank cap 10."""
    acts = small_cnn.acts
    calls = []
    monkeypatch.setattr(link_cnn, "fit_conv_pos", _recording_conv_fit(calls))
    link_cnn.run_fits(acts)
    capsys.readouterr()
    root = link_cnn.load_fit("root")
    K = len(root[2])
    names = {p.stem for p in common.cache_dir("cnn_fits").iterdir()}
    assert names == _expected_fit_names(K) | {"root"}
    assert set(calls) == {10}

    # the children's weights as the trace passes them (every root factor followed)
    tree = trace(_top_records(acts), k_max=[10, 14], n_branches=[1, 14])
    assert len(tree.root.lambdas) == K
    pis = {child.factor_idx: child.stimulus_weights for child in tree.root.children}
    assert sorted(pis) == list(range(K))

    labels = acts.targets
    train = link_cnn.load_fit("L4_ho_uniform")[0] > 0
    for c in np.unique(labels):
        assert train[labels == c].sum() == round(0.7 * (labels == c).sum())
    np.testing.assert_array_equal(link_cnn.load_fit("L4_uniform")[0], np.full(acts.n, 0.5))
    np.testing.assert_array_equal(link_cnn.load_fit("L4_ho_uniform")[0], 0.5 * train)
    for k in range(K):
        pi = pis[k]
        np.testing.assert_allclose(link_cnn.load_fit(f"c{k}_actual")[0], pi, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(link_cnn.load_fit(f"c{k}_ho_actual")[0], pi * train, atol=1e-12)
        for r in (0, 1):
            np.testing.assert_allclose(np.sort(link_cnn.load_fit(f"c{k}_perm{r}")[0]), np.sort(pi))
        perm = link_cnn.load_fit(f"c{k}_perm0")[0]
        np.testing.assert_allclose(link_cnn.load_fit(f"c{k}_ho_perm0")[0], perm * train, atol=1e-12)
        if k < 4:
            seed_fit = link_cnn.load_fit(f"c{k}_seed1")
            np.testing.assert_allclose(seed_fit[0], pi, rtol=1e-9, atol=1e-12)
            assert seed_fit[1] == {"seed": 1, "init": "random"}
        assert link_cnn.load_fit(f"c{k}_actual")[1] == {"seed": 0, "init": None}


def test_run_fits_filters_and_resumes(small_cnn, monkeypatch, capsys):
    """run_fits: only= runs the conv fits whose name contains it, skip= leaves out those that
    contain it, the root is always fit, and fits already cached are not computed again."""
    acts = small_cnn.acts
    calls = []
    monkeypatch.setattr(link_cnn, "fit_conv_pos", _recording_conv_fit(calls))
    link_cnn.run_fits(acts, only="uniform")
    names = {p.stem for p in common.cache_dir("cnn_fits").iterdir()}
    assert names == {"root", "L4_uniform", "L4_ho_uniform"}
    K = len(link_cnn.load_fit("root")[2])

    link_cnn.run_fits(acts, skip="perm")
    names = {p.stem for p in common.cache_dir("cnn_fits").iterdir()}
    assert names == {n for n in _expected_fit_names(K) if "perm" not in n} | {"root"}

    calls.clear()
    link_cnn.run_fits(acts)
    names = {p.stem for p in common.cache_dir("cnn_fits").iterdir()}
    assert names == _expected_fit_names(K) | {"root"}
    assert len(calls) == sum("perm" in n for n in _expected_fit_names(K))
    capsys.readouterr()


def _nan_or_none(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


@pytest.mark.slow
def test_link_measures_layout_controls_and_check_against_the_2_level_tree(
    small_cnn, monkeypatch, capsys
):
    """link_measures: the keys of the stored link_cnn.json; K_root and lambdas_root are the root
    fit's; with the 2-level tree of cnn_top2.py cached, check_vs_retrace compares with it (a
    tree made of the same fits matches with cosine 1); without the uniform fits their entries
    are NaN (None for the per-factor best match), with them they are numbers."""
    model, acts = copy.deepcopy(small_cnn.model), small_cnn.acts
    link_cnn.run_fits(acts)
    root = link_cnn.load_fit("root")
    K = len(root[2])
    children = [link_cnn.load_fit(f"c{k}_actual") for k in range(K)]

    # the 2-level tree of the same fits
    kids = [_node((k,), c[0], con=c[1], lam=c[2]) for k, c in enumerate(children)]
    top2 = _result(
        _node((), root[0], con=root[1], lam=root[2], layer_idx=1, children=kids), acts.targets
    )
    with open(common.cache_dir() / "cnn_top2.pkl", "wb") as f:
        pickle.dump({"tree": top2}, f)

    R = link_cnn.link_measures(model, acts)
    stored = _stored("link_cnn")
    assert set(R) == set(stored)
    assert R["K_root"] == K
    np.testing.assert_allclose(R["lambdas_root"], root[2])
    assert R["check_vs_retrace"]["root"] == pytest.approx(1.0)
    assert R["check_vs_retrace"]["children"] == pytest.approx([1.0] * K)
    assert all(not _nan_or_none(v) for v in R["M1"]["specificity_uniform"])
    for row in R["M3"]["per_child"] if isinstance(R["M3"], dict) else R["M3"]:
        assert not _nan_or_none(row["uniform"])
        assert row["best_match_uniform_per_factor"] is not None
    json.dumps(R, default=link_cnn.to_json)

    for name in ("L4_uniform", "L4_ho_uniform"):
        link_cnn.fit_path(name).unlink()
    (common.cache_dir() / "cnn_top2.pkl").unlink()
    R = link_cnn.link_measures(model, acts)
    capsys.readouterr()
    assert set(R) == set(stored) - {"check_vs_retrace"}
    assert all(_nan_or_none(v) for v in R["M1"]["specificity_uniform"])
    assert all(_nan_or_none(v) for v in R["M1"]["own_uniform"])
    for row in R["M3"]["per_child"] if isinstance(R["M3"], dict) else R["M3"]:
        assert _nan_or_none(row["uniform"])
        assert row["best_match_uniform_per_factor"] is None
    for row in R["M2"]["per_child"]:
        assert _nan_or_none(row["auc_uniform"])


# ══ link_mlp: main and score_layer ════════════════════════════════════════════


def _tiny_mlp_population(seed=0, n=120):
    """A random 8-6-4-2 sigmoid MLP and the records of its three linear layers on random
    stimuli; each stimulus gets a digit of {0, 4} when the network calls it even (class 0) and
    of {1, 3} otherwise, so the targets are the parity of the digits."""
    torch.manual_seed(seed)
    model = SimpleMLP(input_dim=8, hidden_dims=(6, 4), output_dim=2, activation=nn.Sigmoid).eval()
    rng = np.random.default_rng(seed)
    X = torch.tensor(rng.normal(size=(n, 8)), dtype=torch.float32)
    with torch.no_grad():
        z = model.layers[:-1](X)
        model.layers[-2].bias[1] -= (z[:, 1] - z[:, 0]).median()  # both classes predicted
        pred = model(X)[0].argmax(1).numpy()
    digits = np.where(pred == 0, rng.choice([0, 4], n), rng.choice([1, 3], n))
    loader = [(X[i : i + 40], torch.as_tensor(digits[i : i + 40])) for i in range(0, n, 40)]
    acts = collect(model, loader, only_correct=True, label_transform=lambda d: d % 2)
    assert acts.n == n
    return model, acts, X


def _settings_tree(name, acts):
    """The tree of the population traced with the experiment's rank caps and tau."""
    k_max, tau = common.trace_settings(name)
    return trace(acts, k_max=k_max, n_branches=[1, 2, 4], stimulus_threshold=tau)


@pytest.mark.parametrize("name", ["mlp_even_odd", "mlp_digit"])
def test_score_layer_on_a_tiny_network(name, monkeypatch, capsys):
    """score_layer: for the links into one child layer, the stored layout (links, M0 to M4);
    the link names 'parent:f<k> -> child'; M0 per link from the weights the trace gave the
    child and the digit labels; M4 with and without the inhibitory factors for mlp_even_odd and
    excitatory only for mlp_digit (whose refits are excitatory only)."""
    model, acts, _ = _tiny_mlp_population()
    tree = _settings_tree(name, acts)
    monkeypatch.setitem(link_mlp.BUDGET, name, {1: (3, 2, (1,)), 0: (2, 1, (1,))})
    monkeypatch.setitem(link_mlp.N_RANDOM, name, 3)
    groups = link_mlp.links_by_child_layer(tree)
    layer = 1
    assert layer in groups
    link_mlp.run_fits(name, acts, tree, [layer])
    R = link_mlp.score_layer(name, layer, groups[layer], model, acts)
    capsys.readouterr()

    stored = _stored("link_mlp1")["L3->L2"]
    assert list(R) == list(stored)
    tags = {(): "c", (0,): "c0", (1,): "c1", (2,): "c2", (3,): "c3"}
    want_links = [
        f"{tags[tuple(p.path)]}:f{c.factor_idx} -> {tags[tuple(c.path)]}"
        for p in tree.nodes()
        for c in p.children
        if c.layer_idx == layer
    ]
    assert R["links"] == want_links
    assert list(R["M4"]) == (["pos"] if name == "mlp_digit" else ["pos", "pos+neg"])

    parent_on = tree.root.stimulus_weights > 0
    digits = acts.labels_raw
    children = [c for c in tree.root.children]
    assert [row["child"] for row in R["M0"]] == [tags[tuple(c.path)] for c in children]
    for row, child in zip(R["M0"], children):
        pi = child.stimulus_weights
        assert row["frac_pi_gt_0.9"] == pytest.approx(np.mean(pi[parent_on] > 0.9))
        assert row["frac_pi_lt_0.1"] == pytest.approx(np.mean(pi[parent_on] < 0.1))
        for d in np.unique(digits):
            assert row["mean_pi_by_digit"][int(d)] == pytest.approx(pi[digits == d].mean())
    json.dumps(R, default=link_mlp._to_json)


def _two_layer_tree():
    """A tree with links into child layers 1 and 0 (as the MLP trees)."""
    rng = np.random.default_rng(0)
    leaf = _node((0, 0), rng.random((10, 2)), layer_idx=0)
    c0 = _node((0,), rng.random((10, 2)), layer_idx=1, children=[leaf])
    c1 = _node((1,), rng.random((10, 2)), layer_idx=1)
    return _result(_node((), rng.random((10, 2)), layer_idx=2, children=[c0, c1]), np.zeros(10))


@pytest.fixture
def link_mlp_recorders(monkeypatch):
    """Stand-ins for the model loading, the refits and the scoring of link_mlp.main."""
    tree = _two_layer_tree()
    model, acts = object(), object()
    calls = SimpleNamespace(loaded=[], fits=[], scored=[])

    def load_mlp(name, seed=0):
        calls.loaded.append(name)
        return model, {}, acts, tree

    def run_fits(name, a, t, layers):
        assert a is acts and t is tree
        calls.fits.append((name, sorted(layers)))

    def score_layer(name, layer, layer_links, m, a):
        assert m is model and a is acts
        calls.scored.append(
            (name, layer, [(tuple(p.path), k, tuple(c.path)) for p, k, c in layer_links])
        )
        return {"layer": layer}

    monkeypatch.setattr(link_mlp, "load_mlp", load_mlp)
    monkeypatch.setattr(link_mlp, "run_fits", run_fits)
    monkeypatch.setattr(link_mlp, "score_layer", score_layer)
    return calls


@pytest.mark.parametrize(
    "name, stem", [("mlp_even_odd", "link_mlp"), ("mlp_digit", "link_mlp_digit")]
)
def test_link_mlp_main_scores_every_child_layer_by_default(
    link_mlp_recorders, tmp_path, capsys, name, stem
):
    """link_mlp main without layer arguments: refits every child layer of the tree, then scores
    the links into each child layer, upper layer first, and writes one file per child layer
    (link_mlp<l>.json for even/odd, link_mlp_digit<l>.json for the digit MLP) holding
    {'L<l+2>->L<l+1>': its scores}."""
    calls = link_mlp_recorders
    link_mlp.main([name, "--out", str(tmp_path)])
    capsys.readouterr()
    assert calls.loaded == [name]
    assert calls.fits == [(name, [0, 1])]
    assert calls.scored == [
        (name, 1, [((), 0, (0,)), ((), 1, (1,))]),
        (name, 0, [((0,), 0, (0, 0))]),
    ]
    for layer in (0, 1):
        got = json.loads((_results_dir(tmp_path) / f"{stem}{layer}.json").read_text())
        assert got == {f"L{layer + 2}->L{layer + 1}": {"layer": layer}}


def test_link_mlp_main_restricts_to_the_named_child_layer(link_mlp_recorders, tmp_path, capsys):
    """link_mlp main <model> 0: only child layer 0 is refit, scored and written (the layer may
    follow the options)."""
    calls = link_mlp_recorders
    link_mlp.main(["mlp_digit", "--out", str(tmp_path), "0"])
    capsys.readouterr()
    assert calls.fits == [("mlp_digit", [0])]
    assert [s[1] for s in calls.scored] == [0]
    assert [p.name for p in _results_dir(tmp_path).glob("*.json")] == ["link_mlp_digit0.json"]


def test_link_mlp_main_fits_only_writes_nothing(link_mlp_recorders, tmp_path, capsys):
    """link_mlp main --fits-only: the refits run, no link is scored, no file is written."""
    calls = link_mlp_recorders
    link_mlp.main(["mlp_even_odd", "--fits-only", "--out", str(tmp_path)])
    capsys.readouterr()
    assert calls.fits == [("mlp_even_odd", [0, 1])]
    assert calls.scored == []
    assert not list(_results_dir(tmp_path).glob("*.json"))


def test_link_mlp_main_rejects_a_layer_the_tree_has_no_links_into(
    link_mlp_recorders, tmp_path, capsys
):
    """link_mlp main with a child layer the tree has no links into: a usage error before any
    refit."""
    calls = link_mlp_recorders
    with pytest.raises(SystemExit):
        link_mlp.main(["mlp_even_odd", "2", "--out", str(tmp_path)])
    capsys.readouterr()
    assert calls.fits == [] and calls.scored == []


# ══ prune_baselines: main, load_mlp_replicate, load_cnn_replicate ═════════════


def _tiny_replicate(seed=0):
    """A Replicate of the tiny MLP: tree traced with the even/odd settings at tau 0.5, its whole
    test set as batches (labels are the classes)."""
    model, acts, X = _tiny_mlp_population(seed)
    with torch.no_grad():
        y = model(X)[0].argmax(1)
    y = torch.where(torch.as_tensor(np.arange(len(y)) % 9 == 0), 1 - y, y)  # some errors
    tree = trace(
        acts,
        **ts.SETTINGS["mlp_even_odd"]["trace"],
        stimulus_threshold=ts.SETTINGS["mlp_even_odd"]["tau"],
        weighting="img_selectivity",
    )
    return pb.Replicate(
        model=model,
        logits=model.layers[:-1],
        tree=tree,
        label_transform=None,
        batches=pb.test_batches(X, y, CPU),
        acts=acts,
        images=acts.images,
        targets=acts.targets.astype(int),
        layer_names=[rec.module for rec in acts.layers],
        device=CPU,
    )


@pytest.fixture
def prune_main_recorders(monkeypatch):
    """Stand-ins for the replicate loaders and the sweeps of prune_baselines.main."""
    calls = SimpleNamespace(loaded=[], swept=[])

    def replicate(tag):
        return SimpleNamespace(layer_names=[f"{tag}.a", f"{tag}.b"])

    def load_mlp_replicate(name, seed):
        calls.loaded.append((name, seed))
        return replicate(name)

    def load_cnn_replicate():
        calls.loaded.append(("cnn_cifar", 0))
        return replicate("cnn")

    def run_replicate(R, seed, fractions, log, per_layer=False):
        calls.swept.append((seed, tuple(fractions), per_layer, R.layer_names[0]))
        return [{"seed": seed, "curves": {"bft": {}, "random": {}}}]

    monkeypatch.setattr(pb, "load_mlp_replicate", load_mlp_replicate)
    monkeypatch.setattr(pb, "load_cnn_replicate", load_cnn_replicate)
    monkeypatch.setattr(pb, "run_replicate", run_replicate)
    return calls


@pytest.mark.parametrize(
    "argv, seeds, fractions, stem",
    [
        (["mlp_even_odd"], [0, 1, 2, 3, 4], pb.FRACTIONS, "prune_baselines_mlp_even_odd"),
        (["mlp_digit", "--per-layer"], [0], pb.FRACTIONS, "prune_baselines_mlp_digit_perlayer"),
        (["cnn_cifar"], [0], pb.CNN_FRACTIONS, "prune_baselines_cnn_cifar"),
        (["cnn_cifar", "--per-layer"], [0], pb.FRACTIONS, "prune_baselines_cnn_cifar_perlayer"),
    ],
)
def test_prune_baselines_main_dispatch(
    prune_main_recorders, tmp_path, capsys, argv, seeds, fractions, stem
):
    """prune_baselines main: the even/odd MLP runs its five seeds, the others seed 0; the CNN's
    whole-network run uses the grid that starts at 0.01%, every other run the 0.1% to 20% grid;
    the results go to prune_baselines_<model>[_perlayer].json with the stored layout."""
    calls = prune_main_recorders
    pb.main(argv + ["--out", str(tmp_path)])
    capsys.readouterr()
    name = argv[0]
    assert [seed for _, seed in calls.loaded] == seeds
    assert all(model == name for model, _ in calls.loaded)
    per_layer = "--per-layer" in argv
    assert [s[:3] for s in calls.swept] == [(seed, tuple(fractions), per_layer) for seed in seeds]
    got = json.loads((_results_dir(tmp_path) / f"{stem}.json").read_text())
    assert set(got) == set(_stored(stem))
    assert got["model"] == name and got["per_layer"] == per_layer
    assert got["fractions"] == list(fractions) and got["n_random"] == pb.N_RANDOM
    assert [o["seed"] for o in got["per_obs"]] == seeds
    assert got["methods"] == ["bft", "random"]


def test_prune_baselines_main_writes_after_every_seed(
    prune_main_recorders, monkeypatch, tmp_path, capsys
):
    """prune_baselines main: the results file is written after every seed, so a stopped run
    keeps the seeds it finished."""
    path = _results_dir(tmp_path) / "prune_baselines_mlp_even_odd.json"
    seen = []

    def run_replicate(R, seed, fractions, log, per_layer=False):
        seen.append(json.loads(path.read_text())["per_obs"] if path.exists() else None)
        return [{"seed": seed, "curves": {"bft": {}}}]

    monkeypatch.setattr(pb, "run_replicate", run_replicate)
    pb.main(["mlp_even_odd", "--out", str(tmp_path)])
    capsys.readouterr()
    assert seen[0] is None
    for seed in range(1, 5):
        assert [o["seed"] for o in seen[seed]] == list(range(seed))


@pytest.mark.parametrize("per_layer", [False, True])
def test_prune_baselines_main_on_a_tiny_replicate_has_the_stored_methods(
    monkeypatch, tmp_path, capsys, per_layer
):
    """prune_baselines main on a tiny 3-layer MLP standing in for the digit MLP (also 3 linear
    layers): the file lists the rankings of the stored results, in the same order, and one
    observation per target class with its baseline accuracy and a curve per ranking over the
    fraction grid."""
    R = _tiny_replicate()
    monkeypatch.setattr(pb, "load_mlp_replicate", lambda name, seed: R)
    argv = ["mlp_digit", "--out", str(tmp_path)] + (["--per-layer"] if per_layer else [])
    pb.main(argv)
    capsys.readouterr()
    stem = "prune_baselines_mlp_digit" + ("_perlayer" if per_layer else "")
    got = json.loads((_results_dir(tmp_path) / f"{stem}.json").read_text())
    stored = _stored(stem)
    assert got["methods"] == stored["methods"]
    assert got["layer_names"] == ["layers.1", "layers.3", "layers.5"] == stored["layer_names"]
    assert [o["target_class"] for o in got["per_obs"]] == [0, 1]
    X = torch.cat([x for x, _ in R.batches])
    y = torch.cat([t for _, t in R.batches]).numpy()
    with torch.no_grad():
        pred = R.model(X)[0].argmax(1).numpy()
    for o in got["per_obs"]:
        for c in (0, 1):
            assert o["baseline"][str(c)] == pytest.approx(np.mean(pred[y == c] == c))
        for m in got["methods"]:
            assert [float(f) for f in o["curves"][m]] == list(pb.FRACTIONS)


def _even_odd_paths():
    _require(MODEL_ROOT / "mnist_even_odd_mlp_8_4_0134_seed0", "the even/odd MLP checkpoint")
    _require(DATA_DIR / "MNIST", "MNIST")


@pytest.fixture(scope="module")
def even_odd_population(tmp_path_factory):
    """common.load_mlp_population of the seed-0 even/odd MLP, loaded once (about 15 s)."""
    _even_odd_paths()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("BFT_OUTPUT_DIR", str(tmp_path_factory.mktemp("even_odd")))
        return common.load_mlp_population("mlp_even_odd", 0)


@pytest.fixture(scope="module")
def mnist_0134_test():
    """The MNIST test images of the digits 0, 1, 3 and 4, as torchvision reads them."""
    _even_odd_paths()
    dataset = torchvision.datasets.MNIST(str(DATA_DIR), train=False, download=False)
    keep = np.isin(dataset.targets.numpy(), [0, 1, 3, 4])
    return dataset.targets.numpy()[keep]


@pytest.mark.slow
def test_load_mlp_replicate_seed_0(even_odd_population, mnist_0134_test, monkeypatch):
    """load_mlp_replicate seed 0: the model in eval mode; logits is the model without its
    softmax head; the whole test set of the task's digits as batches of at most 1000 on the CPU,
    with the label transform that maps digits to the task classes (the traced targets are the
    transformed digits); the traced population, its classes and the module names of the three
    linear layers; the experiment's tree."""
    model, config, acts = even_odd_population
    tree = SimpleNamespace(targets=acts.targets.copy())
    monkeypatch.setattr(pb, "load_mlp", lambda name, seed=0: (model, config, acts, tree))
    R = pb.load_mlp_replicate("mlp_even_odd", 0)
    assert R.tree is tree and not R.model.training and R.device == CPU
    linear = [n for n, m in R.model.named_modules() if isinstance(m, nn.Linear)]
    assert R.layer_names == linear == ["layers.1", "layers.3", "layers.5"]
    np.testing.assert_array_equal(R.targets, acts.targets.astype(int))
    assert R.targets.dtype.kind == "i"
    np.testing.assert_array_equal(R.images, acts.images)

    sizes = [len(y) for _, y in R.batches]
    assert all(s == 1000 for s in sizes[:-1]) and sizes[-1] <= 1000
    y = torch.cat([y for _, y in R.batches]).numpy()
    assert sorted(y.tolist()) == sorted(mnist_0134_test.tolist())
    assert all(x.device == CPU for x, _ in R.batches)
    transformed = np.asarray(R.label_transform(torch.as_tensor(acts.labels_raw)))
    np.testing.assert_array_equal(transformed, acts.targets)

    x = R.batches[0][0]
    with torch.no_grad():
        probs = model(x)[0]
        logits = R.logits(x)
    torch.testing.assert_close(logits.softmax(1), probs)
    pred = probs.argmax(1).numpy()
    task = np.asarray(R.label_transform(R.batches[0][1]))
    assert (pred == task).mean() > 0.9


@pytest.mark.slow
def test_load_mlp_replicate_other_seed_reads_its_tree_cache(even_odd_population, monkeypatch):
    """load_mlp_replicate seed > 0: the population of that seed and its tree from the cache
    prune_trees/<checkpoint>.pkl (no trace when it is there); raises when the tree's targets
    differ from the population's; only the even/odd MLP has other seeds."""
    model, config, acts = even_odd_population
    seeds = []

    def population(name, seed=0, ctx=None):
        seeds.append(seed)
        return model, config, acts

    def no_trace(*args, **kwargs):
        raise AssertionError("the cached tree must be read")

    monkeypatch.setattr(pb, "load_mlp_population", population)
    monkeypatch.setattr(pb, "trace", no_trace)
    path = common.cache_dir("prune_trees") / "mnist_even_odd_mlp_8_4_0134_seed1.pkl"
    with open(path, "wb") as f:
        pickle.dump(SimpleNamespace(targets=acts.targets.copy(), tag="seed1"), f)
    R = pb.load_mlp_replicate("mlp_even_odd", 1)
    assert seeds == [1] and R.tree.tag == "seed1"

    with open(path, "wb") as f:
        pickle.dump(SimpleNamespace(targets=np.roll(acts.targets, 1), tag="other"), f)
    with pytest.raises(ValueError):
        pb.load_mlp_replicate("mlp_even_odd", 1)
    with pytest.raises(ValueError):
        pb.load_mlp_replicate("mlp_digit", 1)


@pytest.mark.slow
def test_load_cnn_replicate(cnn_population, cifar_test, monkeypatch, tmp_path):
    """load_cnn_replicate: the CNN in eval mode (logits is the model itself, no label
    transform), its traced population, the full tree of cnn_full_tree.pkl, the whole CIFAR-10
    test set as batches in test-set order and the module names of the five layers; raises when
    the tree's population differs and when the tree file is missing."""
    model, acts = cnn_population.model, cnn_population.acts
    X, y = cifar_test
    monkeypatch.setattr(pb, "load_cnn", lambda: (model, acts))
    with pytest.raises(FileNotFoundError):
        pb.load_cnn_replicate()
    path = _appendix_cache(tmp_path) / "cnn_full_tree.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = SimpleNamespace(tag="full")
    with open(path, "wb") as f:
        pickle.dump({"tree": tree, "images": None, "targets": acts.targets, "layer_names": []}, f)
    R = pb.load_cnn_replicate()
    assert R.tree.tag == "full" and R.logits is R.model and R.label_transform is None
    assert not R.model.training
    assert R.layer_names == FULL_LAYERS
    np.testing.assert_array_equal(R.targets, acts.targets.astype(int))
    np.testing.assert_array_equal(torch.cat([t for _, t in R.batches]).numpy(), y)
    np.testing.assert_allclose(R.batches[0][0].numpy(), X[:1000].numpy(), atol=1e-6)
    assert [len(t) for _, t in R.batches] == [1000] * 10

    with open(path, "wb") as f:
        pickle.dump({"tree": tree, "targets": np.roll(acts.targets, 1)}, f)
    with pytest.raises(ValueError):
        pb.load_cnn_replicate()


# ══ subcircuit_prune_mlp.main (checkpoint, MNIST, cached tree) ════════════════


@pytest.fixture
def cached_trees_only(monkeypatch, tmp_path):
    """The runner reads its trees from a copy of the repository's tree cache under tmp_path and
    never traces: a tree that is not cached skips the test (nothing is written to data/cache)."""
    cache = tmp_path / "tree_cache"
    cache.mkdir()
    for path in (REPO / "data" / "cache").glob("*_circuit__*.pkl"):
        (cache / path.name).symlink_to(path)
    monkeypatch.setattr(cache_module, "CACHE_DIR", str(cache))
    original = stages_module.cached_tree

    def cached_tree(tag, build_fn, **kwargs):
        def no_build():
            pytest.skip(f"the {tag} tree is not cached in this checkout")

        return original(tag, no_build, **kwargs)

    monkeypatch.setattr(stages_module, "cached_tree", cached_tree)


def _assert_values_close(got, want, path, tol):
    if isinstance(want, dict):
        assert set(got) == set(want), path
        for k in want:
            _assert_values_close(got[k], want[k], f"{path}/{k}", tol)
    elif isinstance(want, list):
        assert len(got) == len(want), path
        for i, (a, b) in enumerate(zip(got, want)):
            _assert_values_close(a, b, f"{path}[{i}]", tol)
    elif isinstance(want, float):
        assert got == pytest.approx(want, abs=tol, nan_ok=True), path
    else:
        assert got == want, path


@pytest.mark.slow
def test_subcircuit_prune_mlp_main_reproduces_the_stored_result(
    cached_trees_only, monkeypatch, tmp_path, capsys
):
    """subcircuit_prune_mlp main on the even/odd MLP, its cached tree and the MNIST test and
    train sets, for the even pair in both directions and the layer set L1 (the full run takes
    minutes): the results have the stored layout and equal the stored values; every accuracy
    up to a pruned fraction of 0.1 exactly, and within 0.011 above, where the order of tied
    scores decides which weights are cut."""
    _even_odd_paths()
    stored = _stored("subcircuit_prune_mlp")
    monkeypatch.setattr(subcircuit_prune_mlp, "PAIRS", [(0, 4), (4, 0)])
    monkeypatch.setattr(subcircuit_prune_mlp, "LAYER_SETS", {"L1": (1,)})
    subcircuit_prune_mlp.main(["--out", str(tmp_path)])
    capsys.readouterr()
    got = json.loads((_results_dir(tmp_path) / "subcircuit_prune_mlp.json").read_text())
    assert set(got) == set(stored)
    assert got["baseline"] == stored["baseline"]
    assert got["fractions"] == stored["fractions"] and got["purity"] == stored["purity"]
    assert got["layer_sizes"] == stored["layer_sizes"] == [784 * 8, 8 * 4, 4 * 2]
    assert got["factor_labels"]["0v4"] == stored["factor_labels"]["0v4"]
    assert set(got["runs"]) == {"0_not_4|L1", "4_not_0|L1"}
    for key, run in got["runs"].items():
        want = stored["runs"][key]
        assert set(run) == set(want), key
        for ranking, per_split in run.items():
            for split, curve in per_split.items():
                for f, accs in curve.items():
                    tol = 1e-12 if float(f) <= 0.1 else 0.011
                    _assert_values_close(
                        accs, want[ranking][split][f], f"{key}/{ranking}/{split}/{f}", tol
                    )


# ══ tau_sensitivity: load, run_seed, main ═════════════════════════════════════


def test_tau_load_takes_the_digits_of_an_mlp_and_the_classes_of_the_cnn(monkeypatch):
    """tau_sensitivity load: the prune_baselines replicate of the model and seed; the fine
    labels are the digits (labels_raw) for an MLP and the classes for the CNN."""
    digits = np.array([0, 4, 1, 3, 3])
    calls = []
    mlp = SimpleNamespace(
        acts=SimpleNamespace(labels_raw=digits.astype(np.float32)), targets=digits % 2
    )
    cnn = SimpleNamespace(targets=np.array([7, 2, 2]))
    monkeypatch.setattr(
        ts, "load_mlp_replicate", lambda name, seed: calls.append((name, seed)) or mlp
    )
    monkeypatch.setattr(ts, "load_cnn_replicate", lambda: calls.append(("cnn_cifar",)) or cnn)
    R, fine = ts.load("mlp_digit", 3)
    assert R is mlp and calls == [("mlp_digit", 3)]
    np.testing.assert_array_equal(fine, digits)
    assert fine.dtype.kind == "i"
    R, fine = ts.load("cnn_cifar", 0)
    assert R is cnn and calls[-1] == ("cnn_cifar",)
    np.testing.assert_array_equal(fine, cnn.targets)


@pytest.mark.slow
def test_tau_run_seed_on_a_tiny_network(monkeypatch, capsys):
    """tau_sensitivity run_seed: the baseline per-class accuracy of the replicate, the random
    pruning curve over the fraction grid (drawn from the global numpy RNG seeded with the model
    seed, so it repeats), and the measures of the tree retraced at every tau; the retrace at the
    paper's tau agrees with the reference tree (matched cosine 1 at every node). The trees are
    cached and read back on a second run."""
    R = _tiny_replicate()
    fine = R.acts.labels_raw.astype(int)
    monkeypatch.setattr(ts, "load", lambda name, seed: (R, fine))
    lines = []
    out = ts.run_seed("mlp_even_odd", 2, lines.append)
    capsys.readouterr()
    assert out["seed"] == 2
    X = torch.cat([x for x, _ in R.batches])
    y = torch.cat([t for _, t in R.batches]).numpy()
    with torch.no_grad():
        pred = R.model(X)[0].argmax(1).numpy()
    assert out["baseline"] == {c: pytest.approx(np.mean(pred[y == c] == c)) for c in (0, 1)}
    assert list(out["random"]) == [float(f) for f in pb.FRACTIONS]
    assert list(out["per_tau"]) == [str(t) for t in ts.TAUS]
    paper = out["per_tau"][str(ts.SETTINGS["mlp_even_odd"]["tau"])]
    assert paper["n_nodes"] == len(R.tree.nodes())
    for row in paper["agreement"]:
        assert row["matched_cos"] == pytest.approx(1.0, abs=1e-6), row
        assert row["k"] == row["k_ref"]
    assert len(lines) == len(ts.TAUS)
    cached = sorted(p.name for p in common.cache_dir("tau_trees").iterdir())
    assert cached == sorted(f"mlp_even_odd_seed2_tau{t}.pkl" for t in ts.TAUS)

    def no_trace(*args, **kwargs):
        raise AssertionError("the cached trees must be read")

    monkeypatch.setattr(ts, "trace", no_trace)
    np.random.seed(999)  # the sweep seeds the global RNG itself
    again = ts.run_seed("mlp_even_odd", 2, lambda s: None)
    capsys.readouterr()
    assert again["random"] == out["random"]
    assert again["per_tau"][str(0.9)]["agreement"] == out["per_tau"][str(0.9)]["agreement"]


@pytest.mark.parametrize("name", ["mlp_even_odd", "mlp_digit", "cnn_cifar"])
def test_tau_main_runs_the_seeds_and_writes_after_each(monkeypatch, tmp_path, capsys, name):
    """tau_sensitivity main: one run per seed of the model (five for even/odd, one otherwise),
    the results tau_sensitivity_<model>.json with the stored layout (model, paper tau, the taus,
    the fraction grid, the runs), written after every seed."""
    path = _results_dir(tmp_path) / f"tau_sensitivity_{name}.json"
    seen = []

    def run_seed(model, seed, log):
        seen.append(json.loads(path.read_text())["runs"] if path.exists() else None)
        return {"seed": seed, "model": model}

    monkeypatch.setattr(ts, "run_seed", run_seed)
    ts.main([name, "--out", str(tmp_path)])
    capsys.readouterr()
    seeds = list(ts.SETTINGS[name]["seeds"])
    assert seeds == ([0, 1, 2, 3, 4] if name == "mlp_even_odd" else [0])
    assert seen[0] is None
    for i in range(1, len(seeds)):
        assert [r["seed"] for r in seen[i]] == seeds[:i]
    got = json.loads(path.read_text())
    assert set(got) == set(_stored(f"tau_sensitivity_{name}"))
    assert (
        got["model"] == name
        and got["paper_tau"] == {"mlp_even_odd": 0.5, "mlp_digit": 0.7, "cnn_cifar": 0.0}[name]
    )
    assert got["taus"] == [0.0, 0.25, 0.5, 0.7, 0.9]
    assert got["fractions"] == list(pb.FRACTIONS)
    assert got["runs"] == [{"seed": s, "model": name} for s in seeds]


# ══ summarize_tau.main and summarize_prune_baselines.main on the stored results ══


def _table_rows(text):
    """{first cell: [the other cells]} of the markdown table rows in text."""
    rows = {}
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            # cells are separated by " | " (a label such as |W| holds bars of its own)
            cells = [c.strip() for c in line.strip()[2:-2].split(" | ")]
            rows.setdefault(cells[0], cells[1:])
    return rows


def _num(cell):
    return float("nan") if cell == "—" else float(cell)


def _tau_drops(run, res):
    """Target and bystander drop of one seed at one tau, from the JSON: per target class the
    baseline minus the mean accuracy over the fractions, averaged over target classes."""
    base = {int(c): v for c, v in run["baseline"].items()}
    tgt, bys = [], []
    for obs in res["prune"]:
        d = int(obs["target_class"])
        drop = {}
        for c in base:
            accs = [per[str(c)] for per in obs["curve"].values()]
            drop[c] = base[c] - np.mean(accs)
        tgt.append(drop[d])
        bys.append(np.mean([v for c, v in drop.items() if c != d]))
    return np.mean(tgt), np.mean(bys)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["mlp_even_odd", "mlp_digit", "cnn_cifar"])
def test_summarize_tau_prints_the_stored_sweep(repo_results, capsys, name):
    """summarize_tau main <model>: one column per tau with the paper's tau marked; the number of
    nodes, the layer purities and the pruning target drop, bystander drop and specificity are
    the means over seeds of the values in the stored JSON; the closing line states the mean
    drop of random pruning and the fraction grid."""
    R = _stored(f"tau_sensitivity_{name}")
    summarize_tau.main([name])
    text = capsys.readouterr().out
    rows = _table_rows(text)
    taus = [str(t) for t in R["taus"]]
    header = rows["measure"]
    assert header == [f"τ = {t}" + (" (paper)" if float(t) == R["paper_tau"] else "") for t in taus]
    runs = R["runs"]
    for j, t in enumerate(taus):
        res = [r["per_tau"][t] for r in runs]
        assert _num(rows["nodes in tree"][j]) == pytest.approx(
            np.mean([x["n_nodes"] for x in res]), abs=0.51
        )
        drops = np.array([_tau_drops(r, r["per_tau"][t]) for r in runs])
        assert _num(rows["pruning: target drop"][j]) == pytest.approx(
            drops[:, 0].mean(), abs=0.0051
        )
        assert _num(rows["pruning: bystander drop"][j]) == pytest.approx(
            drops[:, 1].mean(), abs=0.0051
        )
        assert _num(rows["pruning: specificity"][j]) == pytest.approx(
            (drops[:, 0] - drops[:, 1]).mean(), abs=0.0051
        )
        for layer in res[0]["purity"]:
            label = f"L{layer} λ-weighted class purity"
            want = np.mean([x["purity"][layer] for x in res])
            assert _num(rows[label][j]) == pytest.approx(want, abs=0.0051), label
    rnd = np.mean(
        [
            np.mean(
                [
                    r["baseline"][c] - np.mean([r["random"][f][c] for f in r["random"]])
                    for c in r["baseline"]
                ]
            )
            for r in runs
        ]
    )
    match = re.search(r"drops every class by (-?[0-9.]+)\. Fraction grid: (.*)\.", text)
    assert float(match.group(1)) == pytest.approx(rnd, abs=0.0051)
    assert match.group(2) == ", ".join(f"{f:g}" for f in R["fractions"])


@pytest.mark.slow
def test_summarize_tau_without_arguments_prints_every_stored_model(repo_results, capsys):
    """summarize_tau main without models: one table per stored tau_sensitivity_<model>.json, in
    the order of the file names."""
    stored = sorted(
        p.stem[len("tau_sensitivity_") :] for p in RESULTS.glob("tau_sensitivity_*.json")
    )
    if not stored:
        pytest.skip("no stored tau sweep in this checkout")
    summarize_tau.main([])
    headings = re.findall(r"^### (\S+)", capsys.readouterr().out, flags=re.M)
    assert headings == stored


def test_summarize_tau_on_an_output_folder_without_results(tmp_path, capsys):
    """summarize_tau main --out DIR: with no results under DIR, nothing is printed."""
    summarize_tau.main(["--out", str(tmp_path / "empty")])
    assert capsys.readouterr().out.strip() == ""


def _relative_drops(obs, method, fractions):
    """Target and bystander drop of one observation relative to its baseline, over the grid."""
    d = str(obs["target_class"])
    others = [c for c in obs["baseline"] if c != d]
    base_t = obs["baseline"][d]
    base_b = np.mean([obs["baseline"][c] for c in others])
    curve = obs["curves"][method]
    t = np.mean([curve[str(f)][d] / base_t for f in fractions])
    b = np.mean([np.mean([curve[str(f)][c] for c in others]) / base_b for f in fractions])
    return 1 - t, 1 - b


def _ranking_metrics(R, method):
    drops = np.array([_relative_drops(o, method, R["fractions"]) for o in R["per_obs"]])
    target, bystander = drops[:, 0], drops[:, 1]
    return target, bystander, target - bystander


@pytest.mark.slow
@pytest.mark.parametrize("name", ["mlp_even_odd", "mlp_digit", "cnn_cifar"])
def test_summarize_prune_baselines_prints_the_stored_whole_network_table(
    repo_results, capsys, name
):
    """summarize_prune_baselines main <model>: the whole-network table states, for BFT, random
    and every baseline in its better normalization (per-layer min-max or global, the one with
    the larger mean specificity), the mean relative target and bystander drop and their
    difference, and for the baselines on how many observations BFT's specificity is larger;
    all recomputed here from the stored JSON."""
    R = _stored(f"prune_baselines_{name}")
    summarize_prune_baselines.main([name])
    text = capsys.readouterr().out
    whole = text.split(f"## {name}, whole network", 1)[1].split("\n### ", 1)[0]
    rows = _table_rows(whole)
    assert f"{len(R['per_obs'])} observations" in whole

    def check(cells, method):
        target, bystander, spec = _ranking_metrics(R, method)
        assert _num(cells[1]) == pytest.approx(np.nanmean(target), abs=0.0051), method
        assert _num(cells[2]) == pytest.approx(np.nanmean(bystander), abs=0.0051), method
        assert _num(cells[3]) == pytest.approx(np.nanmean(spec), abs=0.0051), method
        return spec

    bft_spec = check(rows["BFT"], "bft")
    check(rows["random"], "random")
    labels = summarize_prune_baselines.LABEL
    for b in summarize_prune_baselines.BASELINES:
        variants = [v for v in (b, b + "@global") if v in R["methods"]]
        specs = {v: np.mean(_ranking_metrics(R, v)[2]) for v in variants}
        best = max(variants, key=lambda v: specs[v])
        cells = rows[labels[b]]
        assert cells[0] == ("global" if "@" in best else "layer"), b
        spec = check(cells, best)
        wins = int((bft_spec > spec + 1e-9).sum())
        differ = int((np.abs(bft_spec - spec) > 1e-9).sum())
        assert cells[6] == f"{wins}/{differ}", b


@pytest.mark.slow
def test_summarize_prune_baselines_per_layer_specificity_and_rank(repo_results, capsys):
    """summarize_prune_baselines main: the per-layer summary states, per prunable layer, BFT's
    mean specificity and its rank among the non-variant rankings (1 + the number of rankings
    with a larger mean specificity), recomputed here from the stored per-layer JSON."""
    name = "mlp_even_odd"
    R = _stored(f"prune_baselines_{name}_perlayer")
    summarize_prune_baselines.main([name])
    text = capsys.readouterr().out
    part = text.split(f"### {name}, specificity per layer", 1)[1]
    rows = _table_rows(part)
    rankings = ["bft", *summarize_prune_baselines.BASELINES, "random"]
    for layer in range(len(R["layer_names"])):
        spec = {m: np.mean(_ranking_metrics(R, f"{m}/L{layer}")[2]) for m in rankings}
        cells = rows[str(layer)]
        assert _num(cells[0]) == pytest.approx(spec["bft"], abs=0.0051)
        rank = 1 + sum(spec[m] > spec["bft"] for m in rankings if m not in ("bft", "bft_kstar"))
        assert int(cells[-1]) == rank, layer


def test_summarize_prune_baselines_on_an_output_folder_without_results(tmp_path, capsys):
    """summarize_prune_baselines main --out DIR: with no results under DIR, each of the three
    models is reported as having no results, and no table is printed."""
    summarize_prune_baselines.main(["--out", str(tmp_path / "empty")])
    text = capsys.readouterr().out
    for name in ("mlp_even_odd", "mlp_digit", "cnn_cifar"):
        assert f"## {name}: no results yet" in text
    assert "|" not in text
