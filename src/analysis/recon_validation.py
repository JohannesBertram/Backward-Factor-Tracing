"""Causal reconstruction validation for BFT factorizations.

Paper: App. B.8 (Evaluation Protocol, "Faithfulness") and App. C.7 (Validation Suite, "Causal
reconstruction"); the per-node R^2 is summarized in Fig. 6a (analysis.validation).

The NMF reconstruction error reported during a BFT trace is purely algebraic: it
measures how well the factors reproduce the *joint arbor matrix*. It says nothing
about whether the factorized approximation, when used *in place of* the real
activity, still drives the rest of the network correctly.

This module provides a *causal* check. For a single node's factorization it:

  1. reconstructs the layer's pre-activation implied by the factors (signed: the excitatory
     reconstruction minus the inhibitory one, summed over the input axis and de-normalized),
  2. injects that reconstruction plus the layer bias b^l in place of the layer's real output
     via a forward hook, and runs the rest of the model unchanged,
  3. reports the pre-activation R^2 against the true pre-activation and the absolute
     cross-entropy gap CE(recon_forward) - CE(real_forward), the headline numbers of
     App. C.7, and the loss ratio CE(recon_forward) / CE(real_forward), raw and floored
     (recorded, not headline: the raw ratio is dominated by samples with near-zero real loss).

Reconstruction math
-------------------
BFT factorizes the *normalized, stimulus-weighted, threshold-zeroed* joint arbor
(App. B.1, Eq. 6-8; ``compute_joint_arbors_normalized`` in ``src/core/arbors.py``). For an
FC layer the arbor row for output neuron ``i`` on sample ``s`` is

    arbor[s, i, :] = pi[s] * cw[i] * (v_hat[s] * W[i])          (App. B.1, Eq. 7)

with ``v_hat = act / (||act|| + eps)`` (Eq. 6; no normalization when pi is uniform, i.e. at
the root). ``cw`` is an optional per-neuron connection weight that is not part of the paper
(validate_tree always passes None). Summing the *signed* reconstructed arbor over the input
axis gives the pre-activation in this weighted space; dividing out ``pi`` (and ``cw[i]``)
and multiplying back the per-sample norm recovers an estimate z^ of the bias-free
pre-activation ``z = W @ act`` (App. C.7). Output neurons with ``cw[i] == 0`` are not modeled
and fall back to the real pre-activation.

Only ``fc`` layers whose input is a plain (N, n_in) activation vector are validated
(App. B.8): ``conv`` layers pool away spatial structure (App. B.6), so the full feature map
is not recoverable; ``attn`` layers and the TinyViT's fc layers, which read one token of a
sequence, are skipped by validate_tree.
"""

import warnings

import numpy as np
import torch
import torch.nn.functional as F


# Floor on the real cross-entropy denominator (the "floored variant" of App. C.7). With
# only_correct=True and a small top_m of high-confidence images, real_ce can be ~1e-3, which
# makes the raw ratio recon_ce/real_ce explode for a negligible absolute error.
# loss_ratio_floored uses this floor; prefer abs_ce_gap and preact_r2 as the headline
# fidelity metrics.
CE_FLOOR = 1e-2


# ── reconstruction ────────────────────────────────────────────────────────────


def reconstruct_preactivation(
    W,
    act_input,
    img_f,
    con_f,
    neg_img_f,
    neg_con_f,
    stimulus_weights,
    connection_weights,
    stimulus_threshold,
    eps=1e-8,
    factor_subset=None,
):
    """Reconstruct an FC layer's true-scale pre-activation from its NMF factors.

    Paper: App. B.8 and App. C.7 ("Causal reconstruction"): de-normalize the signed
    reconstruction by multiplying back the per-stimulus activation norm and dividing out pi.

    Mirrors and inverts the weighting applied in ``compute_joint_arbors_normalized``
    (App. B.1, Eq. 6-7).

    Parameters
    ----------
    W                : (n_out, n_in) layer weight matrix
    act_input        : (N, n_in) input activations to the layer
    img_f, con_f     : (N, K) / (n_out*n_in, K) positive NMF factors
    neg_img_f, neg_con_f : inhibitory factors, or None
    stimulus_weights : (N,) per-sample importance used during tracing
    connection_weights : (n_out,) per-neuron importance, or None (root layer)
    stimulus_threshold : fraction in [0, 1) zeroed during tracing
    factor_subset    : sequence of positive-factor indices to use, or None (all)

    Returns
    -------
    z_recon     : (N, n_out) reconstructed pre-activation (pre-bias)
    active_mask : (N,) bool — samples that were not threshold-zeroed during tracing
    """
    N = act_input.shape[0]
    n_out = W.shape[0]
    n_in = W.shape[1]

    # App. B.8: signed reconstruction W_stim Lambda H_conn^T - W-_stim Lambda- H-_conn^T. The
    # stored factors each carry sqrt(lambda) (App. B.4), so img_f @ con_f.T is W Lambda H^T.
    # factor_subset (positive factors only) is not used by the paper's suite.
    S = list(range(con_f.shape[1])) if factor_subset is None else list(factor_subset)
    X = img_f[:, S] @ con_f[:, S].T  # (N, n_out*n_in)
    if neg_img_f is not None and neg_con_f is not None:
        X = X - (neg_img_f @ neg_con_f.T)
    # Sum over the input axis j of each output unit's arbor (Eq. 8 column (i-1) n_{l-1} + j)
    z_norm = X.reshape(N, n_out, n_in).sum(axis=2)  # (N, n_out)

    uniform = stimulus_weights is None or np.allclose(stimulus_weights, 1.0)
    if uniform:
        # No normalization / stimulus weighting was applied during tracing.
        z = z_norm
    else:
        # App. C.7: z^ = z_norm * (||a_s|| + eps) / pi[s], inverting Eq. 6 and the pi weighting
        # of Eq. 7. Rows with pi = 0 carry no signal; dividing by 1 there is a numerical guard,
        # and they are excluded from evaluation by active_mask below.
        norms = np.linalg.norm(act_input, axis=1, keepdims=True) + eps  # (N, 1)
        sw = np.where(stimulus_weights > 0, stimulus_weights, 1.0)[:, None]
        z = z_norm * norms / sw

    # Not in the paper: per-neuron connection weights (always None in validate_tree)
    if connection_weights is not None:
        cw = np.asarray(connection_weights, dtype=z.dtype)
        modeled = cw > 0
        z[:, modeled] = z[:, modeled] / cw[modeled][None, :]
        # Unmodeled neurons (cw == 0) fall back to the real pre-activation.
        if (~modeled).any():
            real_z = act_input @ W.T  # (N, n_out)
            z[:, ~modeled] = real_z[:, ~modeled]

    # Samples zeroed by the tau gate (App. B.1) carry no arbor signal ("inverting the
    # thresholding" of App. B.8 means leaving them out of the evaluation).
    if stimulus_threshold > 0.0 and not uniform:
        cutoff = np.quantile(stimulus_weights, stimulus_threshold)
        # Matches the gate in core.arbors.compute_joint_arbors_normalized (rows with weight <
        # cutoff are zeroed). Ties at the cutoff are kept; zero-weight rows carry no arbor signal.
        active_mask = (stimulus_weights >= cutoff) & (stimulus_weights > 0)
    else:
        active_mask = np.ones(N, dtype=bool)

    return z.astype(np.float32), active_mask


# ── forward passes ─────────────────────────────────────────────────────────────


def _logprobs_from_output(out):
    """Return log-probabilities from a model output of unknown convention (plumbing).

    Handles raw logits (SmallCNN), log_softmax output (TinyViT), and softmax
    probabilities (SimpleMLP).
    """
    lse = out.logsumexp(dim=1)
    if torch.allclose(lse, torch.zeros_like(lse), atol=1e-3):
        return out  # already log_softmax
    row_sums = out.sum(dim=1)
    if out.min() >= 0 and torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3):
        return torch.log(out.clamp_min(1e-12))  # softmax probs
    return F.log_softmax(out, dim=1)  # raw logits


def _model_logits(model, x):
    out = model(x)
    if isinstance(out, tuple):
        out = out[0]
    return out


def _forward_ce(model, images, targets, device, hook_module=None, z_recon=None, batch_size=512):
    """Mean cross-entropy of model(images) vs targets, in row order.

    Paper: App. C.7 ("Causal reconstruction"): a forward hook replaces the layer's output with
    z^ plus the layer bias b^l, and the rest of the model runs unchanged.

    When ``hook_module`` and ``z_recon`` are given, the module's output is replaced
    by ``z_recon + module.bias`` for the corresponding rows (BFT sample order).
    """
    model.eval()
    n = len(images)
    bias = None
    if hook_module is not None and getattr(hook_module, "bias", None) is not None:
        bias = hook_module.bias.detach()

    offset = {"i": 0}

    def hook(mod, inp, out):
        b = out.shape[0]
        z = torch.from_numpy(z_recon[offset["i"] : offset["i"] + b]).to(out.device, out.dtype)
        if bias is not None:
            z = z + bias.to(out.device, out.dtype)
        offset["i"] += b
        return z

    handle = hook_module.register_forward_hook(hook) if hook_module is not None else None
    total = 0.0
    try:
        with torch.no_grad():
            for s in range(0, n, batch_size):
                x = torch.as_tensor(images[s : s + batch_size]).to(device)
                y = torch.as_tensor(targets[s : s + batch_size]).to(device).long()
                logp = _logprobs_from_output(_model_logits(model, x))
                ce = F.nll_loss(logp, y, reduction="sum")
                total += float(ce)
    finally:
        if handle is not None:
            handle.remove()
    return total / max(n, 1)


# ── node-level validation ──────────────────────────────────────────────────────


def validate_node_reconstruction(
    model, images, targets, node, device, top_m=None, real_ce_cache=None, sw_floor=0.5
):
    """Causal reconstruction validation for one BFT node.

    Paper: App. B.8 (Faithfulness) and App. C.7 ("Causal reconstruction").

    Returns None when validation is not applicable (non-fc layer, no model, or the
    layer module cannot be resolved in the model).

    The full reconstruction (all factors) is evaluated on the images that the
    currently traced path routes into this node: at the root / last layer the
    incoming trace weights are uniform, so all active samples are used; at every
    deeper layer only the images with incoming trace weight (``stimulus_weights_in``)
    of at least ``sw_floor`` are used, i.e. with the default 0.5 the images for which
    this node carries the larger share of their trace. The floor also bounds by
    1/sw_floor the amplification of fitted-space errors by the de-normalization.

    App. C.7 evaluates "the top 2,000 stimuli by incoming trace weight" at deeper nodes,
    i.e. sw_floor=0.0, top_m=2000, which the paper's MLP setups pass (VALIDATE in
    src/pipeline/setups/mlp_even_odd.py and mlp_digit.py). The sw_floor criterion is an
    option the paper does not use.

    Parameters
    ----------
    model    : nn.Module — the traced model (primary mode only)
    images   : (N, ...) input stimuli, in BFT sample order
    targets  : (N,) labels, in BFT sample order
    node     : internal node dict from ``_trace_node``
    device   : torch device
    top_m    : optional cap on the number of evaluated images at non-root layers
               (the highest incoming weights among those above the floor); None = no cap
    real_ce_cache : dict mapping a frozenset of row indices -> real CE, reused
                    across nodes to avoid recomputing the real forward pass
    sw_floor : minimum incoming trace weight for an image to be evaluated at
               non-root layers (default 0.5)

    Returns
    -------
    dict with keys loss_ratio_all, loss_ratio_floored, abs_ce_gap, preact_r2,
    preact_r2_weighted, real_ce, recon_ce, n_eval
    """
    if model is None or node.get("layer_type") != "fc":
        return None
    name = node.get("layer_name")
    module = dict(model.named_modules()).get(name)
    if module is None:
        return None
    if real_ce_cache is None:
        real_ce_cache = {}

    W = node["W"]
    act_input = node["act_input"]
    img_f = node["img_factors"]
    con_f = node["connection_factors"]
    sw = node.get("stimulus_weights_in")
    cw = node.get("connection_weights")

    z_recon, active_mask = reconstruct_preactivation(
        W,
        act_input,
        img_f,
        con_f,
        node.get("neg_img_factors"),
        node.get("neg_connection_factors"),
        sw,
        cw,
        node.get("stimulus_threshold", 0.0),
    )

    def ce_on(idx):
        idx = np.asarray(idx)
        key = frozenset(idx.tolist())
        if key not in real_ce_cache:
            real_ce_cache[key] = _forward_ce(model, images[idx], targets[idx], device)
        real = real_ce_cache[key]
        recon = _forward_ce(
            model, images[idx], targets[idx], device, hook_module=module, z_recon=z_recon[idx]
        )
        return real, recon

    # App. C.7: select the images the current path routes into this node. At the root the
    # incoming trace weights are uniform, so all active samples are used; deeper in
    # the tree only images with incoming weight >= sw_floor count (optionally capped
    # at the top_m largest weights).
    active_idx = np.where(active_mask)[0]
    if len(active_idx) == 0:
        return None
    uniform = sw is None or np.allclose(sw, 1.0)
    if uniform:
        eval_idx = active_idx
    else:
        order = np.argsort(sw)[::-1]
        order = order[active_mask[order] & (sw[order] >= sw_floor)]
        eval_idx = order if top_m is None else order[:top_m]
    if len(eval_idx) == 0:
        return None

    # App. C.7: real forward pass vs the forward pass with z^ + b^l injected by the hook
    real_all, recon_all = ce_on(eval_idx)
    loss_ratio_all = recon_all / real_all if real_all > 0 else float("inf")

    # Robust fidelity metrics. The raw ratio blows up when real_ce -> 0 (very
    # confident correct samples), so we also report a floored ratio, the absolute
    # CE gap, and the pre-activation R^2 (how well the factors reconstruct the true
    # pre-activation, independent of any CE amplification).
    loss_ratio_floored = recon_all / max(real_all, CE_FLOOR)
    abs_ce_gap = recon_all - real_all
    # App. B.8: R^2 = 1 - ||z - z^||^2 / ||z - z_bar||^2, pooled over all (stimulus, unit)
    # entries with one grand mean z_bar. Both z and z^ here are bias-free (W a), as in
    # App. B.8; the bias b^l is added only for the injection (recon_ce above).
    z_true = act_input @ W.T  # (N, n_out)
    zt = z_true[eval_idx].ravel()
    zr = z_recon[eval_idx].ravel()
    ss_tot = float(np.sum((zt - zt.mean()) ** 2))
    ss_res = float(np.sum((zt - zr) ** 2))
    preact_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Not in the paper (a recorded diagnostic): weighted pre-activation R^2, the same comparison
    # on the scale the factors were fitted on, i.e. both the true and the reconstructed
    # pre-activation multiplied by sw_s / ||a_s|| (and by the connection weight cw_i when one is
    # used). The de-normalization above divides each stimulus's reconstruction by its trace
    # weight, which magnifies the errors of weakly routed stimuli (small sw_s) and lets them
    # dominate preact_r2; here each stimulus counts in proportion to its weight. Equal to
    # preact_r2 when the trace weights are uniform (root).
    if uniform:
        preact_r2_weighted = preact_r2
    else:
        scale = (sw[eval_idx] / (np.linalg.norm(act_input[eval_idx], axis=1) + 1e-8))[:, None]
        if cw is not None:  # the fitted space also carries cw[i]
            scale = scale * np.asarray(cw, dtype=float)[None, :]
        ztw = (z_true[eval_idx] * scale).ravel()
        zrw = (z_recon[eval_idx] * scale).ravel()
        ss_tot_w = float(np.sum((ztw - ztw.mean()) ** 2))
        ss_res_w = float(np.sum((ztw - zrw) ** 2))
        preact_r2_weighted = 1.0 - ss_res_w / ss_tot_w if ss_tot_w > 0 else float("nan")

    return {
        "loss_ratio_all": loss_ratio_all,
        "loss_ratio_floored": loss_ratio_floored,
        "abs_ce_gap": abs_ce_gap,
        "preact_r2": preact_r2,
        "preact_r2_weighted": preact_r2_weighted,
        "real_ce": real_all,
        "recon_ce": recon_all,
        "n_eval": int(len(eval_idx)),
        "sw_floor": None if uniform else float(sw_floor),
    }


# ── aggregation ────────────────────────────────────────────────────────────────


def _stats(values):
    a = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "std": float("nan"),
        }
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "std": float(a.std()),
    }


def summarize_validation(nodes):
    """Aggregate per-node recon_validation into per-layer and overall statistics.

    Feeds Fig. 6a (median preact_r2 over reconstructable nodes, via analysis.validation).

    Parameters
    ----------
    nodes : iterable of BFTNode (e.g. result.nodes())

    Returns
    -------
    dict with keys 'overall', 'per_layer', and 'individual', or None if no node
    carries validation results.
    """
    # Headline metrics: prefer the floored ratio, absolute CE gap, and pre-activation
    # R^2 over the raw (blow-up-prone) loss_ratio_all.
    METRICS = (
        "loss_ratio_floored",
        "abs_ce_gap",
        "preact_r2",
        "preact_r2_weighted",
        "loss_ratio_all",
    )

    individual = []
    for nd in nodes:
        rv = getattr(nd, "recon_validation", None)
        if rv is None:
            continue
        rec = {"layer_idx": nd.layer_idx, "layer_name": nd.layer_name, "path": nd.path}
        for m in METRICS:
            rec[m] = rv.get(m)
        rec["n_eval"] = rv.get("n_eval")  # size of the evaluation set
        individual.append(rec)
    if not individual:
        return None

    layer_ids = sorted({d["layer_idx"] for d in individual})
    per_layer = {}
    for li in layer_ids:
        rows = [d for d in individual if d["layer_idx"] == li]
        per_layer[li] = {m: _stats([r[m] for r in rows if r[m] is not None]) for m in METRICS}

    overall = {m: _stats([d[m] for d in individual if d[m] is not None]) for m in METRICS}
    return {"overall": overall, "per_layer": per_layer, "individual": individual}


# ── tree-level validation ──────────────────────────────────────────────────────


def validate_tree(result, model, acts, *, top_m=None, sw_floor=0.5, device=None):
    """Causal reconstruction for the nodes of a finished tree.

    Paper: App. B.8 and App. C.7 ("Causal reconstruction"), run on the fully connected nodes
    of the two MLP trees. The paper runs top_m=2000, sw_floor=0.0 (see
    validate_node_reconstruction), not the defaults below.

    Each node's reconstructed pre-activation replaces its layer's real output in the model
    (validate_node_reconstruction); the result is written to node.recon_validation.

    Parameters
    ----------
    result : BFTResult, a tree traced on acts
    model : nn.Module, the model acts was collected from
    acts : Activations, row-aligned with result
    top_m : int or None, cap on the stimuli evaluated at non-root nodes
    sw_floor : float, smallest incoming trace weight for a stimulus to be evaluated at
        non-root nodes
    device : torch device for the forward passes, default the model's

    Returns
    -------
    result, with recon_validation set on every node: the dict of validate_node_reconstruction,
    or None for a node that is not a fully connected layer with a (B, n_in) input or whose
    module is not found in the model.

    Assumes
    -------
    The tree was traced on exactly these activations, with the same stimuli in the same order.
    """
    if acts.n != result.n_samples:
        raise ValueError(f"the tree has {result.n_samples} stimuli, the activations {acts.n}")
    if device is None:
        device = next(model.parameters()).device
    normalization = (result.params or {}).get("normalization", "none")
    if normalization != "none":
        # reconstruct_preactivation inverts the per-stimulus normalization of the arbor but
        # not this outer transform, so the reconstruction is off by a per-row scale
        warnings.warn(
            f"validate_tree on a tree built with normalization={normalization!r}: the "
            "reconstruction does not invert it, so the metrics are biased",
            RuntimeWarning,
        )
    real_ce_cache = {}
    was_training = model.training

    def visit(node):
        # a node before its children, in the order the trace built them
        rec = acts.layers[node.layer_idx]
        node.recon_validation = None
        # App. B.8: only fc layers with a plain activation-vector input (not one token of a
        # sequence, as in the TinyViT); conv and attn nodes are skipped
        if rec.kind == "fc" and rec.token is None:
            node.recon_validation = validate_node_reconstruction(
                model,
                result.images,
                result.targets,
                _node_dict(node, rec),
                device,
                top_m=top_m,
                real_ce_cache=real_ce_cache,
                sw_floor=sw_floor,
            )
        for child in node.children:
            visit(child)

    try:
        visit(result.root)
    finally:
        model.train(was_training)
    return result


def _node_dict(node, rec):
    """A tree node and its layer record in the dict layout validate_node_reconstruction reads.

    Plumbing. connection_weights is None: the paper's trace has no connection weighting.
    """
    return {
        "layer_type": node.layer_type,
        "layer_name": rec.module,
        "W": node.weight,
        "act_input": rec.input,
        "img_factors": node.img_factors,
        "connection_factors": node.connection_factors,
        "neg_img_factors": node.neg_img_factors,
        "neg_connection_factors": node.neg_connection_factors,
        "stimulus_weights_in": node.stimulus_weights,
        "connection_weights": None,
        "stimulus_threshold": node.stimulus_threshold,
    }
