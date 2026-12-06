#!/usr/bin/env python
"""Build the data of the walkthrough on the story page (docs/index.html).

The walkthrough follows one circuit of the 784-8-4-2 even/odd MLP: the two output-layer
factors, the even factor traced back into a "0" and a "4" factor, their input-layer factors,
and what deleting one sub-circuit's first-layer weights does to each digit. Everything the page
draws is written to docs/models/mlp_even_odd/walkthrough.json: the model's weights (the page
runs the network itself), the factors on the path, a pool of stimuli, and the pruning rankings
with their accuracy curves on the test set.

Needs the trained model (data/models/), the cached circuit tree (data/cache/) and MNIST, so it
runs where the experiments run. The tree is the one the committed circuits bundle was exported
from, so the story page and the explorer show the same factors. The explorer's data needs only
the bundles (build_data.py).

    python docs/build_walkthrough.py
"""

from __future__ import annotations

import base64
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core.collect import collect  # noqa: E402
from src.export import figdata  # noqa: E402
from src.pipeline import setups  # noqa: E402, F401  (registers the experiments)
from src.pipeline.experiment import BUNDLE_NAMES, EXPERIMENTS, Context  # noqa: E402
from src.pipeline.setups.common import loaders_from_config, read_config  # noqa: E402
from src.pipeline.setups.mlp_even_odd import (  # noqa: E402
    DIGIT_ORDER,
    digit_profiles,
    exp_dir,
    weighted_avg_stimuli,
)

EXP = "mlp_even_odd"
OUT = ROOT / "docs" / "models" / EXP / "walkthrough.json"
SEED = 0
# the committed circuits bundle of the model, and the cache tag of its circuit trees
BUNDLE = BUNDLE_NAMES[EXP]["circuits"]
TREE_TAG = f"{EXPERIMENTS[EXP].tag}_circuit"
N_TOP = 8  # strongest stimuli stored per factor
N_SAMPLE = 8  # stimuli per factor drawn in proportion to their loading
N_EXAMPLES = 8  # test images per digit the reader can send through the network
PURITY = 0.6  # a factor belongs to a digit when the digit holds this share of its loading
MAX_FRACTION = 0.10  # largest share of first-layer weights the page can remove
N_STEPS = 20  # fractions on the slider: MAX_FRACTION / N_STEPS apart
N_RANDOM = 20  # random draws averaged for the random-weights control
# the stored sub-circuit pruning results the curves are checked against (appendix bundle)
CHECK_FRACTIONS = (0.01, 0.02, 0.05, 0.10)


# ── encoding ──────────────────────────────────────────────────────────────────


def b64(array, dtype):
    """An array as base64 of its little-endian bytes in the given dtype."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def u8(array):
    """A non-negative array scaled by its own maximum to uint8; returns (base64, maximum)."""
    array = np.asarray(array, np.float64)
    top = float(array.max())
    if top <= 0:
        return b64(np.zeros(array.shape), np.uint8), 0.0
    return b64(np.round(255 * array / top), np.uint8), top


def rounded(array, digits=4):
    """An array as nested lists of rounded floats."""
    return np.round(np.asarray(array, np.float64), digits).tolist()


# ── the model and the data ────────────────────────────────────────────────────


def same_as_committed(tree):
    """Whether the committed circuits bundle was exported from this tree (same factor scales)."""
    nodes = figdata.load(BUNDLE)["nodes"]
    if len(nodes) != len(tree.nodes()):
        return False
    for stored, node in zip(nodes, tree.nodes()):
        if len(stored["lam"]) != len(node.lambdas):
            return False
        if not np.allclose(stored["lam"], node.lambdas, rtol=1e-4):
            return False
    return True


def load_tree():
    """The cached circuit tree of the model that the committed circuits bundle shows."""
    paths = glob.glob(str(ROOT / "data" / "cache" / f"{TREE_TAG}__*.pkl"))
    for path in sorted(paths, key=os.path.getmtime, reverse=True):
        with open(path, "rb") as f:
            tree = pickle.load(f)
        if same_as_committed(tree):
            print(f"tree: {Path(path).relative_to(ROOT)}")
            return tree
    raise FileNotFoundError(
        f"no cached {TREE_TAG} tree in data/cache matches the committed {BUNDLE} bundle: "
        f"run scripts/run_experiment.py {EXP} --stages model,collect,trace"
    )


def load_test_set():
    """The test images of the trained digits, shape (n, 784) in [0, 1], and their digits."""
    _, test_loader = loaders_from_config(read_config(exp_dir(SEED)))
    xs, ys = [], []
    for x, y in test_loader:
        xs.append(x.reshape(len(x), -1).numpy())
        ys.append(y.numpy())
    return np.concatenate(xs).astype(np.float64), np.concatenate(ys)


def context_of(tree):
    """A pipeline context holding the model, its data, the traced stimuli and the given tree.

    The stimuli are collected again from the model and must reproduce the tree's exactly. The
    trace stage is not run: it would key its cache on this collection and may trace again.
    """
    exp = EXPERIMENTS[EXP]
    ctx = Context(exp=exp, seed=SEED, device=torch.device("cpu"))
    ctx["model"] = exp.load_model(SEED, ctx.device)
    ctx["data"] = exp.load_data(ctx)
    acts = collect(
        ctx["model"],
        ctx["data"].trace_loader,
        layers=exp.layers,
        only_correct=exp.only_correct,
        label_transform=exp.label_transform,
        token=exp.token,
        device=ctx.device,
    )
    same_targets = np.array_equal(acts.targets, tree.targets)
    if not same_targets or not np.allclose(acts.images, tree.images):
        raise ValueError("the collected stimuli are not the stimuli the tree was traced on")
    ctx["acts"] = acts
    ctx["tree"] = tree
    return ctx


def forward(weights, biases, x):
    """Class probabilities of the MLP (sigmoid hidden units, softmax output), shape (n, 2)."""
    a = x
    for m, W in enumerate(weights):
        a = a @ W.T + biases[m]
        if m + 1 < len(weights):
            a = 1 / (1 + np.exp(-a))
    a = a - a.max(1, keepdims=True)
    return np.exp(a) / np.exp(a).sum(1, keepdims=True)


def digit_accuracy(weights, biases, x, y):
    """Accuracy of the even/odd decision per digit, as {digit: accuracy}."""
    correct = forward(weights, biases, x).argmax(1) == (y % 2)
    return {int(d): float(correct[y == d].mean()) for d in DIGIT_ORDER}


# ── factors ───────────────────────────────────────────────────────────────────


def pair_purity(loading, digits, pair):
    """Share of a factor's summed stimulus loading that falls on each digit of a pair."""
    mass = np.array([loading[digits == d].sum() for d in pair])
    return mass / (mass.sum() + 1e-12)


def signed_factors(node):
    """(sign, k, loading (N,), connections (n_out, n_in)) of every factor of a node, both signs."""
    out = []
    for k in range(node.img_factors.shape[1]):
        conn = node.connection_factors[:, k].reshape(node.weight.shape)
        out.append(("pos", k, node.img_factors[:, k], conn))
    if node.neg_img_factors is not None:
        for k in range(node.neg_img_factors.shape[1]):
            conn = node.neg_connection_factors[:, k].reshape(node.weight.shape)
            out.append(("neg", k, node.neg_img_factors[:, k].astype(np.float64), conn))
    return out


def loading_profile(loading, digits):
    """Share of a factor's mean stimulus loading per digit, in DIGIT_ORDER."""
    mean = np.array([loading[digits == d].mean() for d in DIGIT_ORDER])
    return mean / (mean.sum() + 1e-12)


def stimulus_sample(loading, path):
    """N_SAMPLE stimuli drawn in proportion to their loading on a factor, strongest first.

    The strongest stimuli of a factor are often of one digit only; a draw in proportion to the
    loading shows the mix of stimuli the factor actually stands for.
    """
    rng = np.random.default_rng([SEED] + [int(p) for p in path])
    chosen = rng.choice(len(loading), N_SAMPLE, replace=False, p=loading / loading.sum())
    return chosen[np.argsort(loading[chosen])[::-1]]


def factor_record(node, k, digits, pool, wavg):
    """What the page draws of one excitatory factor: its connections, stimuli and digit profile."""
    loading = node.img_factors[:, k].astype(np.float64)
    conn = node.connection_factors[:, k].reshape(node.weight.shape)
    path = [int(p) for p in node.path] + [k]
    record = dict(
        path=path,
        layer=int(node.layer_idx),
        share=float(node.lambdas[k] / node.lambdas.sum()),
        mass=float(loading.sum()),
        profile=rounded(digit_profiles(node, digits)[k]),
        top=pool.add(np.argsort(loading)[::-1][:N_TOP]),
        sample=pool.add(stimulus_sample(loading, path)),
        wavg=b64(np.round(255 * wavg[k] / (wavg[k].max() + 1e-12)), np.uint8),
    )
    if conn.size > 1024:  # the input layer: 8 x 784, stored as bytes
        record["conn_u8"], record["conn_max"] = u8(conn)
    else:
        record["conn"] = rounded(conn)
    return record


def inhibitory_connections(node, digits, belongs):
    """Summed connections of the inhibitory factors of a node that belong to a circuit.

    belongs maps a factor's digit profile (in DIGIT_ORDER) to True when the factor is part of
    the circuit. Returns the (n_out, n_in) sum as nested lists, zeros when no factor belongs.
    """
    total = np.zeros(node.weight.shape)
    for sign, _, loading, conn in signed_factors(node):
        if sign == "neg" and belongs(loading_profile(loading, digits)):
            total += conn
    return rounded(total)


class StimulusPool:
    """The images the page shows, stored once; add() returns positions in the pool."""

    def __init__(self):
        self.images = []
        self.digits = []
        self.position = {}

    def add(self, indices, images=None, digits=None, source="traced"):
        out = []
        for i in indices:
            key = (source, int(i))
            if key not in self.position:
                self.position[key] = len(self.images)
                self.images.append(np.asarray(images[i]).reshape(-1))
                self.digits.append(int(digits[i]))
            out.append(self.position[key])
        return out


class TracedPool(StimulusPool):
    """A pool whose default source is the traced stimuli of the tree."""

    def __init__(self, images, digits):
        super().__init__()
        self.traced_images = images
        self.traced_digits = digits

    def add(self, indices, images=None, digits=None, source="traced"):
        if images is None:
            images, digits = self.traced_images, self.traced_digits
        return super().add(indices, images, digits, source)


# ── sub-circuit pruning ───────────────────────────────────────────────────────


def subtree(node):
    """A node and every node traced below it."""
    return [node] + [n for child in node.children for n in subtree(child)]


def subcircuit_importance(class_node, digits, pair, layer_idx=0):
    """Importance of every weight of a layer for the sub-circuit of each digit of a pair.

    A factor of the class subtree (excitatory or inhibitory) belongs to the digit that holds
    at least PURITY of its stimulus loading within the pair. A weight's importance for a digit
    is the arbor mass the digit's factors reconstruct on it: the sum over those factors of
    (summed stimulus loading) x (connection factor). The ranking of
    scripts/appendix/subcircuit_prune_mlp.py ("factor_own").

    Returns
    -------
    dict {digit: array, shape (n_out * n_in,)} for the layer's weights, flattened row-major.
    """
    importance = {}
    for node in subtree(class_node):
        if node.layer_idx != layer_idx:
            continue
        for _, _, loading, conn in signed_factors(node):
            purity = pair_purity(loading, digits, pair)
            if purity.max() < PURITY:
                continue
            d = pair[int(purity.argmax())]
            importance.setdefault(d, np.zeros(conn.size))
            importance[d] += loading.sum() * conn.ravel()
    return importance


def pruned(weights, order, n):
    """The weights with the first n entries of a first-layer ranking set to zero."""
    out = [W.copy() for W in weights]
    out[0].ravel()[order[:n]] = 0
    return out


def pruning_curves(weights, biases, x, y, rankings, counts):
    """Per-digit accuracy after removing the top weights of each ranking, and of random weights."""
    curves = {}
    for name, order in rankings.items():
        accs = [digit_accuracy(pruned(weights, order, n), biases, x, y) for n in counts]
        curves[name] = {str(d): rounded([a[d] for a in accs], 5) for d in DIGIT_ORDER}
    rng = np.random.default_rng(0)
    size = weights[0].size
    mean = {d: [] for d in DIGIT_ORDER}
    for n in counts:
        draws = [
            digit_accuracy(pruned(weights, rng.permutation(size), n), biases, x, y)
            for _ in range(N_RANDOM)
        ]
        for d in DIGIT_ORDER:
            mean[d].append(np.mean([a[d] for a in draws]))
    curves["random"] = {str(d): rounded(mean[d], 5) for d in DIGIT_ORDER}
    return curves


def compare_with_stored(curves, baseline, fractions):
    """Print the accuracy drops next to the stored sub-circuit pruning results (appendix bundle).

    The stored results were computed on the same tree, so the two agree.
    """
    stored = figdata.load("appendix")["sub_mlp"]
    stored_fractions = np.asarray(stored["fractions"], np.float64)
    stored_digits = [int(d) for d in stored["digits"]]
    for name, key in (("zero", "0_not_4"), ("four", "4_not_0")):
        for f in CHECK_FRACTIONS:
            j = int(np.argmin(np.abs(stored_fractions - f)))
            i = int(np.argmin(np.abs(np.asarray(fractions) - f)))
            drop_stored = np.asarray(stored[key]["factor_own"])[j]
            here = "  ".join(
                f"{d}: {100 * (baseline[d] - curves[name][str(d)][i]):5.1f}"
                f" ({100 * drop_stored[q]:5.1f})"
                for q, d in enumerate(stored_digits)
            )
            print(f"  remove {name:4s} {100 * f:3.0f}%  drop in pp, stored in ()  {here}")


def unit_orders(even_node, odd_node, root, even_k, zero_k):
    """Display order of the hidden units: the even circuit's units first, 0-specific ones on top."""
    # second hidden layer: by the share of the unit's outgoing mass that the even factor holds
    root_in = root.connection_factors.T.reshape(-1, *root.weight.shape).sum(1)  # (K, 4)
    even_share = root_in[even_k] / (root_in.sum(0) + 1e-12)
    order_h2 = np.argsort(-even_share, kind="stable")
    # first hidden layer: even units first, among them by the share the 0 factor holds
    even_in = even_node.connection_factors.T.reshape(-1, *even_node.weight.shape).sum(1)
    odd_in = odd_node.connection_factors.T.reshape(-1, *odd_node.weight.shape).sum(1)
    even_mass = even_in.sum(0)
    is_even = even_mass > odd_in.sum(0)
    zero_share = even_in[zero_k] / (even_mass + 1e-12)
    key = np.where(is_even, 1 + zero_share, 0.0)
    order_h1 = np.argsort(-key, kind="stable")
    return [int(i) for i in order_h1], [int(i) for i in order_h2]


def main():
    # 1. the model, the tree it was traced into, and the test set
    tree = load_tree()
    ctx = context_of(tree)
    model, acts = ctx["model"], ctx["acts"]
    linear = [model.layers[i] for i in model.linear_layer_indices()]
    weights = [m.weight.detach().numpy().astype(np.float64) for m in linear]
    biases = [m.bias.detach().numpy().astype(np.float64) for m in linear]
    x_test, y_test = load_test_set()
    digits = np.asarray(acts.labels_raw)
    images = np.asarray(acts.images).reshape(acts.n, -1)
    pool = TracedPool(images, digits)

    # 2. the nodes on the path: root -> even -> its "0" and "4" factors -> their input nodes
    root = tree.root
    by_path = {tuple(node.path): node for node in tree.nodes()}
    root_profiles = digit_profiles(root, digits)
    even_cols = [i for i, d in enumerate(DIGIT_ORDER) if d % 2 == 0]
    even_k = int(np.argmax(root_profiles[:, even_cols].sum(1)))
    odd_k = 1 - even_k
    even_node, odd_node = by_path[(even_k,)], by_path[(odd_k,)]
    even_profiles = digit_profiles(even_node, digits)
    zero_k = int(np.argmax(even_profiles[:, DIGIT_ORDER.index(0)]))
    four_k = int(np.argmax(even_profiles[:, DIGIT_ORDER.index(4)]))
    if zero_k == four_k or even_node.img_factors.shape[1] != 2:
        raise ValueError("the even node does not split into a 0 and a 4 factor")

    def records(node):
        wavg = weighted_avg_stimuli(node, images)
        return [
            factor_record(node, k, digits, pool, wavg) for k in range(node.img_factors.shape[1])
        ]

    # an inhibitory factor joins the circuit whose digits hold most of its loading
    i0, i4 = DIGIT_ORDER.index(0), DIGIT_ORDER.index(4)

    def is_even(profile):
        return profile[even_cols].sum() > 0.5

    def is_zero(profile):
        return profile[i0] >= PURITY * (profile[i0] + profile[i4])

    def is_four(profile):
        return profile[i4] >= PURITY * (profile[i0] + profile[i4])

    factors = dict(
        even=records(root)[even_k],
        odd=records(root)[odd_k],
        zero=records(even_node)[zero_k],
        four=records(even_node)[four_k],
        odd_below=records(odd_node)[0],
    )
    factors["even"]["inhibitory"] = inhibitory_connections(root, digits, is_even)
    factors["odd"]["inhibitory"] = inhibitory_connections(root, digits, lambda p: not is_even(p))
    factors["zero"]["inhibitory"] = inhibitory_connections(even_node, digits, is_zero)
    factors["four"]["inhibitory"] = inhibitory_connections(even_node, digits, is_four)
    factors["odd_below"]["inhibitory"] = inhibitory_connections(odd_node, digits, lambda p: True)
    input_factors = dict(
        zero=records(by_path[(even_k, zero_k)]),
        four=records(by_path[(even_k, four_k)]),
    )

    # 3. the first-layer rankings of the two sub-circuits, and what removing them does
    size = weights[0].size
    counts = [int(round(MAX_FRACTION * size * s / N_STEPS)) for s in range(N_STEPS + 1)]
    fractions = [n / size for n in counts]
    importance = subcircuit_importance(even_node, digits, (0, 4))
    rankings = {
        "zero": np.argsort(importance[0])[::-1][: counts[-1]],
        "four": np.argsort(importance[4])[::-1][: counts[-1]],
    }
    baseline = digit_accuracy(weights, biases, x_test, y_test)
    curves = pruning_curves(weights, biases, x_test, y_test, rankings, counts)

    # 4. test images the reader can send through the network
    rng = np.random.default_rng(0)
    examples = {}
    for d in DIGIT_ORDER:
        chosen = rng.choice(np.where(y_test == d)[0], N_EXAMPLES, replace=False)
        examples[str(d)] = pool.add(chosen, x_test, y_test, source="test")

    # 5. write the file
    order_h1, order_h2 = unit_orders(even_node, odd_node, root, even_k, zero_k)
    predictions = forward(weights, biases, x_test).argmax(1)
    data = dict(
        experiment=EXP,
        digits=[int(d) for d in DIGIT_ORDER],
        outputs=["even", "odd"],
        net=dict(
            sizes=[weights[0].shape[1]] + [W.shape[0] for W in weights],
            weights=[b64(W, "<f4") for W in weights],
            biases=[b64(b, "<f4") for b in biases],
            unit_order=[order_h1, order_h2],
            test_accuracy=float((predictions == y_test % 2).mean()),
            n_test=int(len(y_test)),
            n_traced=int(len(digits)),
        ),
        pool=dict(
            n=len(pool.images),
            side=28,
            images=b64(np.round(255 * np.stack(pool.images)), np.uint8),
            digits=pool.digits,
        ),
        examples=examples,
        factors=factors,
        input_factors=input_factors,
        pruning=dict(
            layer_size=int(size),
            purity=PURITY,
            counts=counts,
            fractions=rounded(fractions, 5),
            baseline={str(d): round(a, 5) for d, a in baseline.items()},
            n_per_digit={str(d): int((y_test == d).sum()) for d in DIGIT_ORDER},
            n_random=N_RANDOM,
            order={name: [int(i) for i in order] for name, order in rankings.items()},
            accuracy=curves,
        ),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} kB)")
    print(f"  test accuracy {data['net']['test_accuracy']:.4f} on {len(y_test)} images")
    compare_with_stored(curves, baseline, fractions)


if __name__ == "__main__":
    main()
