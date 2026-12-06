"""Projecting new stimuli onto the fixed factors of a tree by non-negative least squares.

Paper: App. B.5 (Projecting New Stimuli), Eq. 10; the projected loadings form the fingerprint
of Sec. 2.4, Eq. 5. Re-projecting the traced population is the round trip of Fig. 6b
(analysis.validation).
"""

import copy

import numpy as np
from scipy.optimize import nnls as scipy_nnls

from ..core.arbors import (
    compute_attn_joint_arbors,
    compute_conv_joint_arbors,
    compute_joint_arbors_normalized,
)
from ..core.collect import collect
from ..core.trace import child_stimulus_weights
from ..types import BFTResult


def _nnls_project(connection_factors, pos_joint):
    """Solve NNLS per row of pos_joint against the fixed connection_factors basis.

    Paper: App. B.5, Eq. 10, w^_{s'} = argmin_{x >= 0} ||H_conn x - J^[s', :]||_2^2.

    Solves:  min_{x >= 0}  ||connection_factors @ x − pos_joint[s]||²  for each row s.
    The basis is H_conn as stored, i.e. rescaled by sqrt(lambda) (App. B.4), so the solution is
    on the scale of the stored loadings W_stim that the trace and the fingerprint use.
    Not in the paper: scipy's NNLS iteration cap is set to 300.

    Parameters
    ----------
    connection_factors : (n_features, K)  — fixed NMF basis from bft()
    pos_joint          : (n_new, n_features)

    Returns
    -------
    np.ndarray  (n_new, K)
    """
    n_new = pos_joint.shape[0]
    K = connection_factors.shape[1]
    img_f = np.zeros((n_new, K))
    for s in range(n_new):
        img_f[s], _ = scipy_nnls(connection_factors, pos_joint[s], maxiter=300)
    return img_f


def _joint_for_node_weighted(node, new_input, stimulus_weights):
    """Compute the raw signed joint arbor for new_input at a BFT node.

    Paper: App. B.1 (Arbor Construction), Eq. 6-8, built exactly as in the trace: phi per layer
    type (App. B.6 conv, App. B.7 attention), l2 normalization (Eq. 6) unless pi is uniform,
    row weighting by pi and the tau gate. It always uses average pooling and no extra transform of
    the arbor, the settings the paper runs (App. C.4); a tree traced with another
    conv_pool_method or normalization is not reproduced here. App. B.5: each node's tau gate,
    with its quantile taken over the pi of the stimuli being projected (the new population).

    Parameters
    ----------
    node             : BFTNode
    new_input        : ndarray (fc/conv) or dict with 'x_tokens'/'attn_weights' (attn)
    stimulus_weights : (n_new,) per-sample importance weights

    Returns
    -------
    np.ndarray  (n_new, n_out * n_in)
    """
    ltype = node.layer_type
    W = node.weight
    st = node.stimulus_threshold

    if ltype == "conv":
        return compute_conv_joint_arbors(
            W, new_input, stimulus_weights=stimulus_weights, stimulus_threshold=st
        )
    elif ltype == "attn":
        # App. B.7: phi uses the new stimulus's own attention row; the paper does not evaluate
        # the projection through attention nodes (the round trip skips them, Fig. 6b)
        if not isinstance(new_input, dict):
            raise ValueError(
                "For 'attn' nodes, new_layer_inputs[layer_idx] must be a dict "
                "with keys 'x_tokens' (N,T,d_model) and 'attn_weights' (N,T)."
            )
        return compute_attn_joint_arbors(
            W,
            new_input["x_tokens"],
            new_input["attn_weights"],
            stimulus_weights=stimulus_weights,
            stimulus_threshold=st,
        )
    else:
        return compute_joint_arbors_normalized(
            W, new_input, stimulus_weights=stimulus_weights, stimulus_threshold=st
        )


def project_stimuli_onto_tree(root_node, new_layer_inputs, cumulative_weights=None):
    """Project new stimuli onto fixed BFT factors via backward-weighted NNLS.

    Paper: App. B.5 (Projecting New Stimuli), Eq. 10, with child weights by Eq. 4 (Sec. 2.3).

    Mirrors the BFT backward pass: starts at the root with uniform stimulus
    weights and works toward the input, giving each child the stimulus weights the
    trace would give it (child_stimulus_weights), computed from the projected loadings.

    Parameters
    ----------
    root_node        : BFTNode or BFTResult
    new_layer_inputs : list — one entry per layer in forward order (0 = input side).
                       FC/conv: ndarray (n_new, ...).
                       Attn: dict with 'x_tokens' (n_new, T, d_model) and
                             'attn_weights' (n_new, T).
    cumulative_weights : bool or None — whether a child's weights are multiplied by its
                       parent's, as in the trace that built the tree. None reads it from
                       BFTResult.params; a tree that does not record it (a bare BFTNode,
                       or a BFTResult without params) needs it passed. A falsy value,
                       recorded or passed, means the non-cumulative rule, as in trace().

    Returns
    -------
    BFTNode — deep copy of the tree with img_factors replaced by NNLS projections.
    """
    # 1. the weight rule the tree was traced with. The paper's rule (Eq. 4) is non-cumulative:
    #    pi for a child depends only on the parent's loadings, not on the parent's own pi.
    if cumulative_weights is None:
        params = getattr(root_node, "params", None) or {}
        if "cumulative_weights" not in params:
            raise ValueError(
                "this tree does not record the weight rule it was traced with; pass "
                "cumulative_weights (False is the paper's rule and the default of trace())"
            )
        cumulative_weights = params["cumulative_weights"]
    if isinstance(root_node, BFTResult):
        root_node = root_node.root

    # 2. project node by node from the root, weighting the stimuli as the trace does (App. B.5)

    new_root = copy.deepcopy(root_node)

    root_input = new_layer_inputs[root_node.layer_idx]
    n_new = root_input["x_tokens"].shape[0] if isinstance(root_input, dict) else root_input.shape[0]

    def _project(node, stimulus_weights):
        l_idx = node.layer_idx
        new_input = new_layer_inputs[l_idx]

        # App. B.1, Eq. 7-8: the pi-weighted, tau-gated arbor of the new stimuli at this node,
        # then the sign split J+ = [J]_+, J- = [-J]_+ (Sec. 2.2, Eq. 3)
        raw_joint = _joint_for_node_weighted(node, new_input, stimulus_weights)
        pos_joint = np.clip(raw_joint, 0, None)
        neg_joint = np.clip(-raw_joint, 0, None)

        # Eq. 10 (App. B.5): NNLS against the node's fixed H_conn gives the projected W_stim
        node.img_factors = _nnls_project(node.connection_factors, pos_joint)

        # App. B.5: inhibitory loadings projected the same way against J- (not used in Eq. 5)
        if node.neg_connection_factors is not None:
            node.neg_img_factors = _nnls_project(node.neg_connection_factors, neg_joint)

        node.stimulus_weights = stimulus_weights.copy()

        # Eq. 4 (Sec. 2.3) from the projected loadings and the stored lambda: the child's pi
        # (Alg. 1, line 7), then recurse into the fixed child node (Alg. 1, line 8)
        for child in node.children:
            fi = child.factor_idx
            child_weights = child_stimulus_weights(
                node.weighting,
                node.img_factors,
                node.lambdas,
                fi,
                stimulus_weights,
                cumulative_weights,
            )
            _project(child, child_weights)

    # Root: pi = 1 (Alg. 1, line 12), so the root arbor is unnormalized and ungated (App. B.1)
    _project(new_root, np.ones(n_new))
    return new_root


def project_onto_bft(
    bft_result,
    model,
    loader,
    *,
    layers=None,
    only_correct=False,
    label_transform=None,
    token=0,
    device=None,
):
    """Project the stimuli of a loader onto the fixed factors of a tree.

    Paper: App. B.5 (Projecting New Stimuli), Eq. 10; Sec. 2.4, Eq. 5. Collects the layer
    inputs of the new stimuli (collect), then projects them with project_stimuli_onto_tree.

    Parameters
    ----------
    bft_result : BFTResult, the fixed tree
    model : nn.Module, the model the tree was traced on
    loader : iterable of (x, y) batches
    layers, only_correct, label_transform, token, device : passed to collect; layers must
        select the same chain the tree was traced on

    Returns
    -------
    BFTResult with the same tree structure and connection factors, img_factors of the new
    stimuli, and the new stimuli as images, targets, confidences and labels_raw.
    """
    acts = collect(
        model,
        loader,
        layers=layers,
        only_correct=only_correct,
        label_transform=label_transform,
        token=token,
        device=device,
    )
    projected_root = project_stimuli_onto_tree(bft_result, projection_inputs(acts))
    return BFTResult(
        root=projected_root,
        images=acts.images,
        targets=acts.targets,
        confidences=acts.confidences,
        params=bft_result.params,
        labels_raw=acts.labels_raw,
    )


def projection_inputs(acts):
    """The per-layer inputs of collected activations in the layout project_stimuli_onto_tree reads.

    Plumbing; an attention record carries the token activations and CLS attention row that the
    attention arbor's phi needs (App. B.7).

    Parameters
    ----------
    acts : Activations

    Returns
    -------
    list, one entry per record in forward order: the input array, or for an attention record
    a dict with x_tokens (N, T, d) and attn_weights (N, T).
    """
    inputs = []
    for rec in acts.layers:
        if rec.kind == "attn":
            inputs.append({"x_tokens": rec.input, "attn_weights": rec.attn_weights})
        else:
            inputs.append(rec.input)
    return inputs
