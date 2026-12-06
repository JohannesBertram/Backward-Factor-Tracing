"""Helpers the experiment definitions share: checkpoint data, OOD collection, small statistics."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from ...core.collect import collect
from ...io.checkpoint import get_loaders_from_config
from ..experiment import DATA_DIR


def read_config(exp_dir):
    """The config.json saved next to a checkpoint."""
    with open(exp_dir / "config.json") as f:
        return json.load(f)


def loaders_from_config(config):
    """Train and test loaders of a checkpoint config, with the dataset root at the repo's data folder.

    The saved configs carry a root relative to the notebooks folder they were written from.
    """
    dataset_kwargs = dict(config.get("dataset_kwargs", {}), root=str(DATA_DIR) + "/")
    return get_loaders_from_config(dict(config, dataset_kwargs=dataset_kwargs))


def model_predictions(model, images, device, batch_size=256):
    """Predicted class of every stimulus.

    Parameters
    ----------
    model : nn.Module returning (B, C) class scores or a tuple starting with them
    images : array, shape (N, ...)
    device : torch device
    batch_size : int

    Returns
    -------
    array of int, shape (N,)
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = torch.as_tensor(images[start : start + batch_size]).to(device)
            out = model(x)
            if isinstance(out, tuple):
                out = out[0]
            preds.append(out.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def collect_ood(model, dataset, device, *, label_transform=None, layers=None, token=0):
    """Layer inputs, labels and model predictions for every stimulus of an OOD dataset.

    Parameters
    ----------
    model : nn.Module
    dataset : torch Dataset of (x, y)
    device : torch device
    label_transform, layers, token : passed to collect

    Returns
    -------
    namespace with acts (Activations of all stimuli, none dropped), images, digits (raw
    labels), targets (transformed labels), preds (predicted class) and layer_inputs (the
    input array of every record).
    """
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    acts = collect(
        model,
        loader,
        layers=layers,
        only_correct=False,
        label_transform=label_transform,
        token=token,
        device=device,
        check_chain=False,
    )
    return SimpleNamespace(
        acts=acts,
        images=acts.images,
        digits=acts.labels_raw,
        targets=acts.targets,
        preds=model_predictions(model, acts.images, device),
        layer_inputs=[rec.input for rec in acts.layers],
    )


def fingerprint_dims(tree_fp):
    """(layer_idx, root branch, factor) of every fingerprint dimension.

    extract_fingerprint_matrix concatenates the nodes in breadth-first order, so the rows
    follow the column order of the fingerprint matrix.

    Returns
    -------
    array of int, shape (D, 3); the root branch is -1 for the root's own factors.
    """
    dims, queue = [], [tree_fp.root]
    while queue:
        node = queue.pop(0)
        for k in range(node.img_factors.shape[1]):
            dims.append((node.layer_idx, node.path[0] if node.path else -1, k))
        queue.extend(node.children)
    return np.array(dims)
