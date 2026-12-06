"""The stages that read bundles only: the stats bundle and the figures. numpy only, no torch.

These run wherever the exported bundles are, so a panel
redesign that needs no new number needs no cluster round trip.
"""

import os
import subprocess
import sys

from ..export import figdata, figstats
from .experiment import BUNDLE_NAMES, REPO

# fine-label key of the fingerprints bundle and whether a parity silhouette is reported
GEOMETRY = {
    "mlp_even_odd": ("id_digits", True),
    "mlp_digit": ("id_targets", False),
    "cnn_cifar": ("id_targets", False),
    "vit_mnist": ("id_digits", True),
    "imagenet_cnn": ("id_targets", False),
}


def stats_bundle(name):
    """Name of an experiment's stats bundle."""
    return f"{name}_stats"


def stage_stats(name):
    """Compute the numbers an experiment's figures state from its bundles; write <name>_stats.

    Parameters
    ----------
    name : str, an experiment name

    Returns
    -------
    list with the name of the bundle written
    """
    # 1. the exported bundles; a missing one leaves its metrics out
    have = set(figdata.available())
    names = BUNDLE_NAMES[name]
    circuits = figdata.load(names["circuits"]) if names["circuits"] in have else None
    fingerprints = figdata.load(names["fingerprints"]) if names["fingerprints"] in have else None
    for kind, bundle in (("circuits", circuits), ("fingerprints", fingerprints)):
        if bundle is None:
            print(f"  stats: bundle {names[kind]} is missing; its metrics are left out")
    stats = {}

    # 2. fingerprint metrics, every experiment: OOD signature and class geometry
    if fingerprints is not None:
        label_key, parity = GEOMETRY[name]
        stats["ood"] = figstats.ood_stats(fingerprints)
        stats["geometry"] = figstats.geometry_stats(fingerprints, label_key, parity)

    # 3. the two conv models: embeddings against the activation baseline, purity by depth
    if name in ("cnn_cifar", "imagenet_cnn") and fingerprints is not None:
        stats["embedding"] = figstats.embedding_stats(fingerprints)
    if name == "cnn_cifar" and circuits is not None:
        rows, rand = figstats.cnn_depth_stats(circuits)
        # the circuits bundle carries the traced stimuli's labels; older ones did not
        labels = circuits.get("stim_labels")
        if labels is None and fingerprints is not None:
            labels = fingerprints["fp"]["id_targets"]
        stats["depth"] = figstats.depth_stats(rows, circuits, labels)
        stats["depth"]["rand"] = rand
        stats["color_spread"] = figstats.node_color_spread(circuits)
    if name == "imagenet_cnn" and circuits is not None and fingerprints is not None:
        rows = figstats.imagenet_depth_purity(circuits)
        stats["depth"] = figstats.depth_stats(rows, circuits, fingerprints["fp"]["id_targets"])

    # 4. the two MLPs: how the class circuits share the first-layer units
    if name == "mlp_even_odd" and circuits is not None:
        stats["support"] = figstats.support_stats(circuits)
    if name == "mlp_digit" and circuits is not None:
        stats["support_overlap"] = figstats.support_overlap_stats(circuits["support"])

    figdata.save(stats_bundle(name), stats)
    return [stats_bundle(name)]


def stage_figures(written):
    """Redraw the figures that read one of the bundles written in this run.

    The figure code runs in its own process (figures/render.py).

    Parameters
    ----------
    written : list of str, bundle names
    """
    if not written:
        print("  figures: no bundle was written, nothing to redraw")
        return
    env = dict(os.environ, PYTHONPATH=str(REPO))
    cmd = [sys.executable, str(REPO / "figures" / "render.py"), "--reads", ",".join(written)]
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
