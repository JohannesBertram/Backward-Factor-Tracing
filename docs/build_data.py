#!/usr/bin/env python
"""Build the explorer's data (docs/models/) from the circuits bundles.

For every model listed in SHOWN this writes docs/models/<id>/manifest.json (the factor
tree, the layers, per factor its share, class profile and connections) and one sprite sheet
per tree node (per factor: its weighted-average image, its top stimuli and, for an input layer
of pixels, the pixels it listens to). docs/models/index.json lists the models; the
explorer (docs/explorer.html) reads nothing else.

Only the committed bundles in figures/figdata/ are needed, no model and no dataset.

    python docs/build_data.py              # every model in SHOWN, and the index
    python docs/build_data.py cnn_cifar    # one model, without rewriting the index

To add a model to the explorer: add its id to SHOWN and run this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.export import figdata  # noqa: E402
from src.pipeline.experiment import BUNDLE_NAMES  # noqa: E402

OUT_DIR = ROOT / "docs" / "models"
BACKGROUND = (11, 12, 16)
MAX_GRAPH_EDGES = 512  # a layer with at most this many weights is drawn as a graph per factor

# The models the explorer shows, in this order.
SHOWN = ["mlp_even_odd", "mlp_digit", "cnn_cifar", "vit_mnist", "imagenet_cnn"]

# Every model that can be shown: id (the experiment name), display title and subtitle, and the
# side in pixels of a sprite tile. story names the page that walks through the model, if any.
# layers gives each traced module a readable name. accuracy is the test accuracy of the traced
# checkpoint when the bundle does not store it: the seed-0 models on their full test sets
# (MNIST 10,000 images, CIFAR-10 10,000; evaluated once on 2026-12-06, and they agree with the
# correctly classified counts the trace keeps), and for SqueezeNet the ImageNet top-1 of the
# pretrained checkpoint as the paper states it. intro is a short paragraph above the tree, and
# start lists places worth opening first: the text of the link, the node's path, and the factor
# of that node to point at (or None).
FC_LAYERS = {
    "layers.1": "hidden layer 1",
    "layers.3": "hidden layer 2",
    "layers.5": "output layer",
}
MODELS = [
    dict(
        id="mlp_even_odd",
        tile=56,
        title="MLP · even or odd",
        subtitle="784–8–4–2 fully connected network on MNIST digits 0, 1, 3, 4",
        story="index.html#walkthrough",
        layers=FC_LAYERS,
        intro=(
            "The network of the walkthrough: 8 and then 4 units between the pixels and the "
            "answer, trained to tell even from odd on the digits 0, 1, 3 and 4. Its tree has one "
            "circuit per answer."
        ),
        start=[
            ("the odd circuit: the 1s and the 3s come apart only at the first layer", [0, 0], None),
        ],
    ),
    dict(
        id="mlp_digit",
        tile=56,
        title="MLP · ten digits",
        subtitle="784–40–20–10 fully connected network on MNIST",
        layers=FC_LAYERS,
        accuracy=0.9652,
        intro=(
            "A larger fully connected network that tells all ten digits apart. None of its eight "
            "output factors is a single digit; traced back toward the pixels, the digits a factor "
            "pools come apart."
        ),
        start=[
            (
                "an output factor of 2s, 0s and 7s, one layer back: separate factors for each",
                [3],
                None,
            ),
        ],
    ),
    dict(
        id="cnn_cifar",
        tile=64,
        title="CNN · CIFAR-10",
        subtitle="small convolutional network, four blocks",
        layers={
            "features.0": "conv 1",
            "features.4": "conv 2",
            "features.8": "conv 3",
            "features.12": "conv 4",
            "classifier": "classifier",
        },
        accuracy=0.9029,
        intro=(
            "A four-block convolutional network on the photographs of CIFAR-10, traced through "
            "all five of its weight layers. Below the class circuits, some factors split a class by "
            "how the object is shown, for example by which way it faces."
        ),
        start=[
            (
                "a ship circuit at conv 4: one factor takes the ships with the bow to the left",
                [10],
                1,
            ),
            ("a horse circuit at conv 4: one factor takes the left-facing horses", [2], 1),
        ],
    ),
    dict(
        id="vit_mnist",
        tile=56,
        title="ViT · even or odd",
        subtitle="tiny vision transformer, one block, two heads",
        layers={
            "B0-V": "attention · values",
            "B0-O": "attention · output",
            "B0-FFN1": "feed-forward · in",
            "B0-FFN2": "feed-forward · out",
        },
        accuracy=0.982,
        intro=(
            "A vision transformer with a single block that tells even from odd on all ten "
            "digits. The trace runs back through the block's feed-forward network and into the "
            "attention layer, which it enters through the attention-weighted token."
        ),
        start=[],
    ),
    dict(
        id="imagenet_cnn",
        tile=64,
        title="SqueezeNet · ImageNet",
        subtitle="SqueezeNet on an 8-category subset of ImageNet",
        layers={
            "features.0": "stem conv",
            "features.3.squeeze": "Fire 2 · squeeze",
            "features.4.squeeze": "Fire 3 · squeeze",
            "features.6.squeeze": "Fire 4 · squeeze",
            "features.7.squeeze": "Fire 5 · squeeze",
            "features.9.squeeze": "Fire 6 · squeeze",
            "features.10.squeeze": "Fire 7 · squeeze",
            "features.11.squeeze": "Fire 8 · squeeze",
            "features.12.squeeze": "Fire 9 · squeeze",
            "classifier.1": "classifier",
        },
        accuracy=0.582,
        accuracy_note="top-1 on ImageNet (pretrained)",
        intro=(
            "The pretrained SqueezeNet 1.1, traced on 16 ImageNet classes from 8 categories. Its "
            "Fire modules branch, so the trace follows the squeeze spine: the stem convolution, "
            "the eight 1×1 squeeze convolutions and the classifier."
        ),
        start=[
            ("the airplane circuit, followed down the spine", [1], None),
        ],
    ),
]


def profile_of(node):
    """The class profile of a node's factors, shape (K, n_classes); the digit profile if stored."""
    for key in ("digit_profile", "class_profile"):
        if key in node:
            return np.asarray(node[key], np.float32)
    return None


def profile_labels(bundle, width):
    """Names of the profile's classes: the first stored list of labels of the profile's width."""
    candidates = [
        bundle.get("category_names"),
        bundle.get("class_names"),
        bundle.get("digit_order"),
        bundle.get("digits"),
        bundle.get("meta", {}).get("classes"),
    ]
    for labels in candidates:
        if labels is not None and len(labels) == width:
            return [str(x) for x in np.asarray(labels).tolist()]
    return [str(i) for i in range(width)]


def factor_label(profile, labels, fallback):
    """A factor's name: its dominant class and that class's share of the profile."""
    if profile is None:
        return fallback
    i = int(np.argmax(profile))
    share = float(profile[i]) / (float(profile.sum()) + 1e-12)
    return f"{labels[i]} · {share * 100:.0f}%"


# ── images ────────────────────────────────────────────────────────────────────


def to_image(chw, tile, stretch=False):
    """A (C, H, W) uint8 array as an RGB tile; stretch scales it to its own maximum."""
    x = np.asarray(chw, np.float32)
    if stretch and x.max() > 0:
        x = 255 * x / x.max()
    x = np.clip(x, 0, 255).astype(np.uint8)
    if x.shape[0] == 1:
        img = Image.fromarray(x[0], "L").convert("RGB")
        return img.resize((tile, tile), Image.NEAREST)  # digits stay crisp
    return Image.fromarray(np.transpose(x, (1, 2, 0)), "RGB").resize((tile, tile), Image.LANCZOS)


def pixel_arbors(node, image_shape):
    """(K, 1, H, W) pixels each factor listens to, for an fc layer that reads the image; else None.

    A factor's connection factor summed over the layer's units, per pixel, summed over color
    channels and compressed by a square root so that weak pixels stay visible.
    """
    in_mass = node["conn"].get("in_mass")
    n_pixels = int(np.prod(image_shape))
    if node["layer_type"] != "fc" or in_mass is None or in_mass.shape[1] != n_pixels:
        return None
    maps = np.asarray(in_mass, np.float32).reshape(-1, *image_shape).sum(1, keepdims=True)
    return np.sqrt(maps / (maps.max(axis=(1, 2, 3), keepdims=True) + 1e-12)) * 255


def graph_connections(node):
    """(K, n_out, n_in) connection factors scaled to the node's maximum, for a small fc layer."""
    full = node["conn"].get("full")
    if node["layer_type"] != "fc" or full is None or full[0].size > MAX_GRAPH_EDGES:
        return None
    full = np.asarray(full, np.float32)
    return full / (full.max() + 1e-12)


# ── one model ─────────────────────────────────────────────────────────────────


def build_model(spec):
    """Write the manifest and the sprites of one model; returns its entry of the index."""
    # 1. the bundle and what is the same for every node
    bundle = figdata.load(BUNDLE_NAMES[spec["id"]]["circuits"])
    nodes = bundle["nodes"]
    meta = bundle.get("meta", {})
    tile = spec["tile"]
    pool = bundle["images"]
    pool_images, pool_index = np.asarray(pool["images"]), np.asarray(pool["index"])
    is_rgb = pool_images.shape[1] == 3
    width = profile_of(nodes[0]).shape[1] if profile_of(nodes[0]) is not None else 0
    labels = profile_labels(bundle, width) if width else None
    root_names = {}
    for circuit in bundle.get("circuits", []):
        if isinstance(circuit, dict) and "name" in circuit and "k" in circuit:
            root_names[int(circuit["k"])] = str(circuit["name"])

    def key(path):
        return ",".join(str(int(p)) for p in np.asarray(path).ravel())

    index_of = {key(node["path"]): i for i, node in enumerate(nodes)}
    root = index_of.get("", 0)
    sprite_dir = OUT_DIR / spec["id"] / "sprites"
    sprite_dir.mkdir(parents=True, exist_ok=True)

    # 2. per node: a sprite sheet (one row per factor) and the factors' records
    out_nodes = []
    for i, node in enumerate(nodes):
        wavg = np.asarray(node["wavg"])  # (K, C, H, W)
        examples = pool_images[np.searchsorted(pool_index, np.asarray(node["top_idx"]))]
        arbors = pixel_arbors(node, wavg.shape[1:])
        graph = graph_connections(node)
        n_factors, n_examples = wavg.shape[0], examples.shape[1]
        cols = 1 + n_examples + (arbors is not None)
        profile = profile_of(node)
        path = [int(p) for p in np.asarray(node["path"]).ravel()]
        share = np.asarray(node.get("lam_share", np.ones(n_factors) / n_factors), np.float32)

        sprite = Image.new("RGB", (cols * tile, n_factors * tile), BACKGROUND)
        factors = []
        for k in range(n_factors):
            sprite.paste(to_image(wavg[k], tile, stretch=not is_rgb), (0, k * tile))
            for t in range(n_examples):
                sprite.paste(to_image(examples[k, t], tile), ((1 + t) * tile, k * tile))
            if arbors is not None:
                sprite.paste(to_image(arbors[k], tile), ((cols - 1) * tile, k * tile))
            child = index_of.get(key(path + [k]))
            row = profile[k] if profile is not None else None
            label = factor_label(row, labels, f"factor {k}")
            if i == root and k in root_names:
                label = root_names[k]
            factors.append(
                dict(
                    k=k,
                    child=child,
                    lam=round(float(share[k]), 4),
                    label=label,
                    profile=None if row is None else [round(float(v), 4) for v in row],
                    n_ex=int(n_examples),
                    conn=None if graph is None else np.round(graph[k], 3).tolist(),
                )
            )

        # photographs compress far better as JPEG; digits stay crisp as PNG
        sprite_name = f"n{i:03d}.jpg" if is_rgb else f"n{i:03d}.png"
        if is_rgb:
            sprite.save(sprite_dir / sprite_name, quality=88, optimize=True)
        else:
            sprite.save(sprite_dir / sprite_name, optimize=True)
        out_nodes.append(
            dict(
                id=i,
                path=path,
                depth=len(path),
                layer_idx=int(node["layer_idx"]),
                layer_name=str(node["layer_name"]),
                layer_type=str(node["layer_type"]),
                n_factors=int(n_factors),
                sprite=f"sprites/{sprite_name}",
                tile=tile,
                cols=cols,
                arbor_col=cols - 1 if arbors is not None else None,
                weight_shape=[int(x) for x in np.asarray(node["weight_shape"]).ravel()],
                factors=factors,
            )
        )

    # 3. the traced layers, input side first, for the network panel
    layer_of = {}
    for n in out_nodes:
        layer_of.setdefault(
            n["layer_idx"],
            dict(
                idx=n["layer_idx"],
                name=n["layer_name"],
                label=spec["layers"][n["layer_name"]],
                type=n["layer_type"],
                size=n["weight_shape"][0],
                n_in=n["weight_shape"][1],
            ),
        )
    layers = [layer_of[idx] for idx in sorted(layer_of)]

    if "accuracy" in spec:
        accuracy = spec["accuracy"]
    else:
        accuracy = round(float(meta["test_acc"]), 4) if "test_acc" in meta else None
    for text, path, factor in spec["start"]:  # a start link must name a node and factor that exist
        node = next(n for n in out_nodes if n["path"] == path)
        assert factor is None or factor < node["n_factors"], (spec["id"], path, factor)
    manifest = dict(
        id=spec["id"],
        title=spec["title"],
        subtitle=spec["subtitle"],
        story=spec.get("story"),
        intro=spec["intro"],
        start=[dict(text=text, path=path, factor=factor) for text, path, factor in spec["start"]],
        image_kind="rgb" if is_rgb else "gray",
        tile=tile,
        root=int(root),
        depth=max(n["depth"] for n in out_nodes),
        profile_labels=labels,
        layers=layers,
        meta=dict(
            n_stimuli=int(meta.get("n_stimuli", 0)),
            test_acc=accuracy,
            acc_note=spec.get("accuracy_note", "test accuracy"),
            n_layers=len(layers),
            n_nodes=len(out_nodes),
        ),
        nodes=out_nodes,
    )
    with open(OUT_DIR / spec["id"] / "manifest.json", "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    size_kb = sum(p.stat().st_size for p in sprite_dir.iterdir()) / 1024
    print(f"[{spec['id']}] {len(out_nodes)} nodes, {size_kb:.0f} kB of sprites")
    return dict(
        id=spec["id"],
        title=spec["title"],
        subtitle=spec["subtitle"],
        file=f"models/{spec['id']}/manifest.json",
        n_nodes=len(out_nodes),
        depth=manifest["depth"],
    )


def main(argv):
    by_id = {spec["id"]: spec for spec in MODELS}
    unknown = [name for name in argv if name not in by_id]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; models are {', '.join(by_id)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = [build_model(by_id[name]) for name in (argv or SHOWN)]
    if not argv:  # the index is rewritten only by a full build
        with open(OUT_DIR / "index.json", "w") as f:
            json.dump(dict(models=entries), f, indent=1)
        print(f"[index] {', '.join(e['id'] for e in entries)}")


if __name__ == "__main__":
    main(sys.argv[1:])
