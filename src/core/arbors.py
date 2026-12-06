"""Joint arbor matrices: the weight x activation terms of a layer, one row per stimulus.

Builds the arbor of a fully connected, convolutional or attention layer, the equivalent
reduced arbor, and rebuilds the arbor a fitted node was fit on.

Paper: Sec. 2.1 (arbor, Eq. 1; arbor matrix, Eq. 2) and App. B.1 (Arbor Construction, Eq. 6-8);
conv layers App. B.6, attention App. B.7; the reduced arbor Prop. 1 (App. B.2).
"""

import numpy as np
import torch
import torch.nn.functional as F


# ── Normalization registry ────────────────────────────────────────────────────
# Not in the paper: optional transforms of the whole arbor matrix before the sign split. The paper
# uses 'none' (App. C.4). The per-stimulus input normalization of App. B.1 (Eq. 6) is a different
# step and is built into the arbor functions below.


def _l2_per_stimulus(joint):
    norms = np.linalg.norm(joint, axis=1, keepdims=True)
    return joint / (norms + 1e-8)


def _l1_per_stimulus(joint):
    norms = np.abs(joint).sum(axis=1, keepdims=True)
    return joint / (norms + 1e-8)


def _frobenius_norm(joint):
    return joint / (np.linalg.norm(joint) + 1e-8)


_NORMALIZATIONS: dict = {
    "none": lambda j: j,
    "l2_per_stimulus": _l2_per_stimulus,
    "l1_per_stimulus": _l1_per_stimulus,
    "frobenius": _frobenius_norm,
}


def _resolve_normalization(normalization):
    if callable(normalization):
        return normalization
    if normalization in _NORMALIZATIONS:
        return _NORMALIZATIONS[normalization]
    raise ValueError(
        f"Unknown normalization {normalization!r}. "
        f"Available built-ins: {list(_NORMALIZATIONS)}. Or pass a callable."
    )


# ── BFT core ──────────────────────────────────────────────────────────────────


def compute_joint_arbors_normalized(
    W, act_input, stimulus_weights=None, eps=1e-8, stimulus_threshold=0.0, connection_weights=None
):
    """Compute the normalised, stimulus-weighted joint arbor matrix for an FC layer.

    Paper: Sec. 2.1 (Setup and Notation), Eq. 1-2; row reweighting and the tau gate in Sec. 2.3;
    App. B.1 (Arbor Construction), Eq. 6-8.

    A connection's *arbor* for a given stimulus is the element-wise product of its
    weight row and the (normalised) input activation: W[i] * act_norm[s].
    This quantity represents the synaptic contribution of each input dimension
    to neuron i's pre-activation on stimulus s.

    The *joint* arbor concatenates all neurons' arbors horizontally so that
    a single NMF can discover patterns shared across neurons simultaneously.

    Parameters
    ----------
    W                   : (n_out, n_in) layer weight matrix
    act_input           : (n_samples, n_in) input activations to this layer
    stimulus_weights    : (n_samples,) per-sample importance, the paper's pi; uniform if None
    eps                 : stabiliser for L2 norm division (not exposed externally)
    stimulus_threshold  : fraction in [0, 1), the paper's tau; samples in the lowest
                          stimulus_threshold quantile of weights are zeroed.
                          E.g. 0.1 zeros the bottom 10% of weights.
    connection_weights  : (n_out,) per-output-neuron importance from the layer
                          above; each neuron i's arbor is scaled by this scalar.
                          None = all neurons equally weighted. Not in the paper
                          (the trace never passes it).

    Returns
    -------
    joint_arbor : (n_samples, n_out * n_in), signed — caller clips as needed
    """
    # App. B.1, Eq. 6: v_hat_s = v_s / (||v_s||_2 + eps), which removes per-stimulus energy
    # differences so NMF recovers pattern structure. Skipped where pi = 1 (the root), so the root
    # arbor is exactly W_ij a_sj (Eq. 1) and comparable to the bias-free pre-activation (App. B.8).
    if stimulus_weights is not None and np.allclose(stimulus_weights, 1.0):
        act_norm = act_input
    else:
        norms = np.linalg.norm(act_input, axis=1, keepdims=True)
        act_norm = act_input / (norms + eps)

    # App. B.1, Eq. 7 (without pi, applied below): the arbor of output unit i is the elementwise
    # product of its weight row and the input, W[i, j] * v_hat_s[j] (Sec. 2.1, Eq. 1).
    # Scale by connection_weights when available (importance from layer above; not in the paper).
    if connection_weights is not None:
        arbors = [act_norm * W[i] * connection_weights[i] for i in range(W.shape[0])]
    else:
        arbors = [act_norm * W[i] for i in range(W.shape[0])]

    # App. B.1, Eq. 8 (Sec. 2.1, Eq. 2): concatenate the n_out arbors into the arbor matrix,
    # column (i, j) at i * n_in + j, so one factorization can find patterns across output units.
    joint = np.concatenate(arbors, axis=1)

    # App. B.1, Eq. 7: scale row s by pi[s] (Sec. 2.3, "pi scales the rows of the arbor matrix").
    if stimulus_weights is not None:
        joint = joint * stimulus_weights[:, np.newaxis]

    # App. B.1 / Sec. 2.3: the tau gate zeroes the rows of stimuli whose pi lies below the
    # tau-quantile of pi, so stimuli irrelevant to the traced circuit do not dilute the factors.
    # Inactive at the root (pi uniform) and for tau = 0.
    if (
        stimulus_threshold > 0.0
        and (stimulus_weights is not None)
        and not np.allclose(stimulus_weights, 1.0)
    ):
        cutoff = np.quantile(stimulus_weights, stimulus_threshold)
        # Strict '<': with '<=', a tie at the cutoff (e.g. more than a fraction 1 - threshold of
        # stimuli at the maximum weight 1.0) zeroes the stimuli the threshold is meant to keep.
        joint[stimulus_weights < cutoff] = 0.0

    return joint


def compute_conv_joint_arbors(
    weight,
    input_fmap,
    stimulus_weights=None,
    eps=1e-8,
    stimulus_threshold=0.0,
    connection_weights=None,
    pool_method="avg",
):
    """Compute the normalised, stimulus-weighted joint arbor matrix for a Conv2d layer.

    Paper: App. B.6 (Convolutional Arbor Approximation); the shared steps of App. B.1 (Eq. 6-8)
    and the map phi of Sec. 2.1.

    Analogous to compute_joint_arbors_normalized but handles spatial feature maps.
    The spatial dimension is collapsed via pooling before forming the arbor, so that
    a single (N, C_out * C_in * kH * kW) matrix represents the layer's computation
    in the same format as an FC joint arbor.

    Parameters
    ----------
    weight           : (C_out, C_in, kH, kW) conv weight tensor as numpy array
    input_fmap       : (N, C_in, H, W) input feature map as numpy array
    stimulus_weights : (N,) per-sample importance; uniform if None
    eps              : stabiliser for L2 norm division (internal only)
    stimulus_threshold : fraction in [0, 1) — zeros the lowest-weight stimuli
    connection_weights : (C_out,) per-output-channel importance from the layer above;
                         each output channel c's arbor block is scaled by
                         connection_weights[c]. None = all channels equally weighted.
    pool_method      : str — how to reduce the spatial dimension of extracted patches:
                       'avg'    mean over all spatial positions (default; the paper's choice,
                                App. B.6 and C.4)
                       'max'    max over all spatial positions (not in the paper)
                       'center' single center spatial position only (not in the paper)

    Returns
    -------
    joint_arbor : (N, C_out * C_in * kH * kW), signed — caller clips as needed
    """
    N, C_in, H, W_in = input_fmap.shape
    C_out, _, kH, kW = weight.shape
    W_flat = weight.reshape(C_out, C_in * kH * kW)  # (C_out, C_in*kH*kW)

    # App. B.6: flatten the kernel to (C_out, C_in kH kW) and unfold the input with padding
    # floor(kH/2) x floor(kW/2) into all kH x kW patches, (N, C_in kH kW, positions). The patches
    # are taken at stride 1 whatever the layer's stride: the pooling below discards position anyway.
    pad = (kH // 2, kW // 2)
    fmap_t = torch.from_numpy(input_fmap).float()
    patches = F.unfold(fmap_t, kernel_size=(kH, kW), padding=pad).numpy()

    # App. B.6: reduce over the spatial positions to one (C_in kH kW) vector per stimulus; this is
    # phi for a conv layer (App. B.1). Average pooling is used throughout the paper.
    if pool_method == "avg":
        pooled = patches.mean(axis=2)  # (N, C_in*kH*kW)
    elif pool_method == "max":
        pooled = patches.max(axis=2)  # (N, C_in*kH*kW)
    elif pool_method == "center":
        ctr_idx = (H // 2) * W_in + (W_in // 2)  # flat index of center position
        pooled = patches[:, :, ctr_idx]  # (N, C_in*kH*kW)
    else:
        raise ValueError(f"Unknown pool_method {pool_method!r}. Use 'avg', 'max', or 'center'.")

    # From here on as for an fc layer (App. B.1). Eq. 6: L2-normalize the pooled input, skipped
    # where pi = 1 (the root).
    if stimulus_weights is not None and np.allclose(stimulus_weights, 1.0):
        act_norm = pooled
    else:
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        act_norm = pooled / (norms + eps)

    # Eq. 7 (without pi): per-output-channel arbor W_flat[c] * v_hat_s; connection_weights is not
    # in the paper.
    if connection_weights is not None:
        arbors = [act_norm * W_flat[c] * connection_weights[c] for c in range(C_out)]
    else:
        arbors = [act_norm * W_flat[c] for c in range(C_out)]

    # Eq. 8: the arbor matrix, (N, C_out * C_in * kH * kW)
    joint = np.concatenate(arbors, axis=1)

    # Eq. 7: rows scaled by pi
    if stimulus_weights is not None:
        joint = joint * stimulus_weights[:, np.newaxis]

    # the tau gate (App. B.1), inactive at the root and for tau = 0
    if (
        stimulus_threshold > 0.0
        and (stimulus_weights is not None)
        and not np.allclose(stimulus_weights, 1.0)
    ):
        cutoff = np.quantile(stimulus_weights, stimulus_threshold)
        # Strict '<': with '<=', a tie at the cutoff (e.g. more than a fraction 1 - threshold of
        # stimuli at the maximum weight 1.0) zeroes the stimuli the threshold is meant to keep.
        joint[stimulus_weights < cutoff] = 0.0

    return joint


def compute_attn_joint_arbors(
    W_V,
    x_tokens,
    attn_weights_cls,
    stimulus_weights=None,
    eps=1e-8,
    stimulus_threshold=0.0,
    connection_weights=None,
):
    """Compute the normalised, stimulus-weighted joint arbor matrix for an attention layer.

    Paper: App. B.7 (Attention Arbor); then the fc arbor of App. B.1 (Eq. 6-8).

    Attention mixes token representations using data-dependent weights (the softmax scores),
    making it impossible to form a single fixed weight matrix as in FC or conv layers.  The
    solution used here is to collapse the token sequence into a single *attention-weighted
    effective input* per sample:

        x_eff[n] = sum_j  attn_weights_cls[n, j] * x_tokens[n, j]   # (N, d_model)

    Because attn_weights_cls are non-negative (softmax output), x_eff is a convex combination
    of the token activations.  We then form the joint arbor exactly as for an FC layer with
    W_V as the weight matrix and x_eff as the input.

    Parameters
    ----------
    W_V               : (d_v, d_model) — value-projection weight matrix.
    x_tokens          : (N, T, d_model) — all T token activations entering the attention
                        sublayer (after layer-norm), for each of the N samples.
    attn_weights_cls  : (N, T) — attention scores from the CLS token to every token,
                        already softmax-normalised. For multi-head, pass head-averaged CLS row.
    stimulus_weights  : (N,) per-sample importance propagated from the layer above.
    eps               : stabiliser for L2 norm division (internal only)
    stimulus_threshold : fraction in [0, 1) — zeros the lowest-weight stimuli.
    connection_weights : (d_v,) per-output-dimension importance from the layer above.

    Returns
    -------
    joint_arbor : (N, d_v * d_model), signed — caller clips as needed.
    """
    # App. B.7: x_eff_s = sum_t alpha_{s,t} x_{s,t}, the effective input (phi for an attention
    # layer, App. B.1), with alpha the head-averaged CLS-row attention scores. Then the fc arbor
    # with W_V as the weight (Eq. 6-8). Query and key projections are not factorized.
    x_eff = np.einsum("nt,ntd->nd", attn_weights_cls, x_tokens)  # (N, d_model)

    return compute_joint_arbors_normalized(
        W_V,
        x_eff,
        stimulus_weights,
        eps=eps,
        stimulus_threshold=stimulus_threshold,
        connection_weights=connection_weights,
    )


# ── Reduced arbor: an equivalent, smaller NMF problem ─────────────────────────
# Paper: Prop. 1 (App. B.2). For a fixed W_stim, the NMF of J+ and the NMF of the weight-scaled
# inputs A diag(c), c_j = ||[W]+[:, j]||_2, have the same objective, so the same optimal stimulus
# factors and lambdas. With signed inputs the reduced matrix is [[A]+ diag(c+), [-A]+ diag(c-)].
# Not used for the paper's results (reduce_arbor=False): BFT factorizes J+ itself, and mini-batch
# NMF need not stop at the same point on the two problems (App. B.2).

_REDUCIBLE_NORMALIZATIONS = ("none", "l2_per_stimulus", "l1_per_stimulus", "frobenius")


def _arbor_input(
    W, act_input, stimulus_weights, stimulus_threshold, layer_type, conv_pool_method, attn_weights
):
    """The row-scaled layer input x with joint arbor J[s, (i, j)] = x[s, j] * V[i, j].

    Paper: the matrix A of Prop. 1 (App. B.2): phi of the input after the stimulus weighting,
    normalization and gating of App. B.1.

    Calls the layer's own arbor function with a single all-ones output row, so the
    pooling, per-stimulus normalization, stimulus weighting and threshold are exactly
    those of the full joint arbor.
    """
    if layer_type == "conv":
        ones = np.ones((1,) + W.shape[1:], dtype=W.dtype)
        return compute_conv_joint_arbors(
            ones,
            act_input,
            stimulus_weights,
            stimulus_threshold=stimulus_threshold,
            pool_method=conv_pool_method,
        )
    ones = np.ones((1, W.shape[1]), dtype=W.dtype)
    if layer_type == "attn":
        if attn_weights is None:
            raise ValueError("layer_type='attn' requires attn_weights (N, T) CLS-row scores.")
        return compute_attn_joint_arbors(
            ones,
            act_input,
            attn_weights,
            stimulus_weights=stimulus_weights,
            stimulus_threshold=stimulus_threshold,
        )
    return compute_joint_arbors_normalized(
        ones, act_input, stimulus_weights, stimulus_threshold=stimulus_threshold
    )


def _unit_columns(M: np.ndarray) -> np.ndarray:
    """Divide each column by its L2 norm; all-zero columns stay zero."""
    norms = np.linalg.norm(M, axis=0)
    return np.divide(M, norms, out=np.zeros_like(M), where=norms > 0)


def reduce_joint_arbor(
    W,
    act_input,
    stimulus_weights,
    stimulus_threshold=0.0,
    connection_weights=None,
    layer_type="fc",
    conv_pool_method="avg",
    attn_weights=None,
    normalization="none",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduced positive and negative arbor matrices, without building the joint arbor.

    NMF of pos_reduced (neg_reduced) is equivalent to NMF of the positive (negative)
    part of the joint arbor that trace_single_layer would build from the same
    arguments: same stimulus factors and lambdas; expand_connection_factors maps the
    reduced connection factors back.

    Paper: Prop. 1 (App. B.2) and its signed-input case (the paragraph after the proof).

    Parameters
    ----------
    Same meaning as in trace_single_layer. normalization must be a built-in name
    ('none', 'l2_per_stimulus', 'l1_per_stimulus', 'frobenius'); a callable cannot
    be reduced.

    Returns
    -------
    pos_reduced : (N, 2 n_in) — [ [x]+ diag(c+), [-x]+ diag(c-) ]
    neg_reduced : (N, 2 n_in) — [ [x]+ diag(c-), [-x]+ diag(c+) ]
    V           : (n_out, n_in) effective weight; n_in = C_in kH kW for conv
    """
    if normalization not in _REDUCIBLE_NORMALIZATIONS:
        raise ValueError(
            f"reduce_arbor supports normalization in {_REDUCIBLE_NORMALIZATIONS}, "
            f"got {normalization!r}. Use reduce_arbor=False for a custom normalization."
        )

    # Step 1: factor the joint arbor as J[s, (i, j)] = x[s, j] * V[i, j].
    x = _arbor_input(
        W,
        act_input,
        stimulus_weights,
        stimulus_threshold,
        layer_type,
        conv_pool_method,
        attn_weights,
    )
    V = W.reshape(W.shape[0], -1)
    if connection_weights is not None:
        V = V * connection_weights[:, np.newaxis]

    # Step 2: the outer normalization of the signed joint arbor, as a scaling of x.
    # Row norms of J: ||J_s||_2^2 = sum_j x_sj^2 ||V_:j||_2^2,  ||J_s||_1 = sum_j |x_sj| ||V_:j||_1.
    if normalization == "l2_per_stimulus":
        row_norm = np.sqrt(x**2 @ (V**2).sum(axis=0))
        x = x / (row_norm[:, np.newaxis] + 1e-8)
    elif normalization == "l1_per_stimulus":
        row_norm = np.abs(x) @ np.abs(V).sum(axis=0)
        x = x / (row_norm[:, np.newaxis] + 1e-8)
    elif normalization == "frobenius":
        x = x / (np.sqrt((x**2 @ (V**2).sum(axis=0)).sum()) + 1e-8)

    # Step 3: sign split of inputs and weights, one column per (input sign, input unit).
    # App. B.2: A~ = [[A]+ diag(c+), [-A]+ diag(c-)], c+-_j the column norms of [+-W]+ (for J+);
    # c+ and c- swap for J-.
    x_pos, x_neg = np.clip(x, 0, None), np.clip(-x, 0, None)
    c_pos = np.linalg.norm(np.clip(V, 0, None), axis=0)
    c_neg = np.linalg.norm(np.clip(-V, 0, None), axis=0)
    pos_reduced = np.concatenate([x_pos * c_pos, x_neg * c_neg], axis=1)
    neg_reduced = np.concatenate([x_pos * c_neg, x_neg * c_pos], axis=1)
    return pos_reduced, neg_reduced, V


def expand_connection_factors(G: np.ndarray, V: np.ndarray, sign: str = "pos") -> np.ndarray:
    """Connection factors of the joint arbor from those of the reduced arbor: H = E^T G.

    Paper: Prop. 1 (App. B.2), H[(i,j),k] = P_ij U_jk / c_j (0 where c_j = 0).

    Parameters
    ----------
    G    : (2 n_in, K) connection factors of pos_reduced or neg_reduced
    V    : (n_out, n_in) effective weight returned by reduce_joint_arbor
    sign : 'pos' or 'neg' — which reduced matrix G was fit on

    Returns
    -------
    H : (n_out * n_in, K) in the joint arbor's column order (i * n_in + j), with
        H[(i, j), k] = V+_ij / c+_j G[j, k] + V-_ij / c-_j G[n_in + j, k]   (pos)
        and V+, V- swapped for sign='neg'. Column norms of H equal those of G.
    """
    n_out, n_in = V.shape
    V_pos, V_neg = np.clip(V, 0, None), np.clip(-V, 0, None)
    if sign == "pos":
        U_first, U_second = _unit_columns(V_pos), _unit_columns(V_neg)
    elif sign == "neg":
        U_first, U_second = _unit_columns(V_neg), _unit_columns(V_pos)
    else:
        raise ValueError(f"sign must be 'pos' or 'neg', got {sign!r}")
    H = (
        U_first[:, :, np.newaxis] * G[np.newaxis, :n_in]
        + U_second[:, :, np.newaxis] * G[np.newaxis, n_in:]
    )
    return H.reshape(n_out * n_in, G.shape[1])


# ── Arbors of fitted nodes ────────────────────────────────────────────────────


def node_joint_arbor(node, layer_input, pool_method="avg"):
    """Rebuild a node's *signed* joint arbor, dispatching on layer type.

    Paper: the arbor J the node was factorized on (Alg. 1, line 2; App. B.1), rebuilt from the
    node's stored pi and tau for the analyses that refit it (the held-out rank sweep, App. C.5;
    the stability and rank-sensitivity checks, App. C.7).

    Parameters
    ----------
    node         : BFTNode  (carries weight, layer_type, stimulus_weights, threshold,
                   and for attn nodes attn_weights)
    layer_input  : ndarray  — fc:(N,n_in); conv:(N,C,H,W); attn:(N,T,d_model)
    pool_method  : conv spatial pooling ('avg'|'max'|'center')

    Returns
    -------
    ndarray (N, n_out*n_in) signed — caller clips as needed.
    """
    lt = node.layer_type
    sw = node.stimulus_weights
    st = getattr(node, "stimulus_threshold", 0.0)
    if lt == "conv":
        return compute_conv_joint_arbors(
            node.weight,
            layer_input,
            stimulus_weights=sw,
            stimulus_threshold=st,
            pool_method=pool_method,
        )
    if lt == "attn":
        return compute_attn_joint_arbors(
            node.weight, layer_input, node.attn_weights, stimulus_weights=sw, stimulus_threshold=st
        )
    return compute_joint_arbors_normalized(
        node.weight, layer_input, stimulus_weights=sw, stimulus_threshold=st
    )


def node_pos_arbor(node, layer_input, pool_method="avg"):
    """Positive half of the joint arbor — the matrix BFT's main NMF is fit to (J+, Sec. 2.2)."""
    return np.clip(node_joint_arbor(node, layer_input, pool_method), 0, None)


def activation_matrix(node, layer_input):
    """The activation-only matrix (N, features) matching a node's arbor input.

    Paper: the activation-only factorization of the weight-term control (App. B.8, App. C.7,
    Fig. 6e); also the input of the logits representation reported in App. C.8.

    Used by the weight-term control (arbor vs activations at matched rank) and as
    the per-layer activation baseline. Conv maps are average-pooled over space and
    attention inputs are collapsed by the same CLS weighting the arbor uses, so the
    activation baseline sees the same effective input as the arbor, minus the weight.
    """
    li = layer_input
    if node.layer_type == "attn" and getattr(node, "attn_weights", None) is not None:
        return np.einsum("nt,ntd->nd", node.attn_weights, li)
    if li.ndim == 4:
        return li.mean(axis=(2, 3))
    return li.reshape(len(li), -1)
