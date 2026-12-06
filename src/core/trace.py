"""Backward Factor Tracing: one layer step, the transition to the layer below, the entry point.

Paper: Sec. 2 (Method) and Algorithm 1. Section, equation and appendix numbers in the comments of
this package refer to the extended version of the paper (main text and appendix).
  trace_single_layer        Alg. 1, lines 2-3: arbor (Sec. 2.1, App. B.1), sign split (Sec. 2.2,
                            Eq. 3), AutoNMF rank selection (App. B.3)
  _compute_trace_transition Alg. 1, line 7: the stimulus weights pi of a child (Sec. 2.3, Eq. 4)
  trace                     Alg. 1 as a whole: the recursion from the output layer to the input
  bft                       collect the weights and layer inputs (Sec. 2.1), then trace
"""

import time

import numpy as np
import torch.nn as nn

from ..types import BFTNode, BFTResult
from .arbors import (
    _resolve_normalization,
    compute_attn_joint_arbors,
    compute_conv_joint_arbors,
    compute_joint_arbors_normalized,
    expand_connection_factors,
    reduce_joint_arbor,
)
from .collect import collect
from .factorize import _resolve_factorization, _run_factorization


def _factorize_reduced(reduced, V, sign, factorize_fn, k_fixed, k_max, recon_threshold, **params):
    """Factorize a reduced arbor and return (img_factors, joint connection_factors, lambdas).

    Paper: Prop. 1 (App. B.2). Not used for the paper's results (reduce_arbor=False there, BFT
    factorizes J+ itself): the NMF of the weight-scaled inputs has the same optimal stimulus
    factors and lambdas, and its connection factors map back by H[(i,j),k] = P_ij U_jk / c_j.

    All-zero columns (e.g. the [-x]+ half when the layer input is nonnegative) are
    dropped before the fit and get zero connection factors; an all-zero matrix is fit
    as it is, like the full path. k_fixed and the default k_max are resolved against
    the shape of the matrix that is fit (its kept columns, at most the joint arbor's
    column count), so the rank never exceeds the number of columns.
    """
    keep = reduced.any(axis=0)
    if not keep.any():
        keep[:] = True
    fit_shape = (reduced.shape[0], min(V.size, int(keep.sum())))
    img_f, G_kept, lams = _run_factorization(
        reduced[:, keep], factorize_fn, k_fixed, k_max, recon_threshold, shape=fit_shape, **params
    )
    G = np.zeros((reduced.shape[1], G_kept.shape[1]), dtype=G_kept.dtype)
    G[keep] = G_kept
    return img_f, expand_connection_factors(G, V, sign), lams


def trace_single_layer(
    W,
    act_input,
    stimulus_weights,
    k_max=None,
    stimulus_threshold=0.0,
    connection_weights=None,
    random_state=0,
    max_iter=500,
    init=None,
    l1_ratio=0,
    layer_type="fc",
    conv_pool_method="avg",
    k_fixed=None,
    attn_weights=None,
    recon_threshold=None,
    factorization="nmf",
    factorization_params=None,
    normalization="none",
    reduce_arbor=False,
    verbose=0,
    _layer_tag="",
    **factorizer_kwargs,
):
    """One BFT step: build joint arbors for a layer and factorise.

    Paper: Alg. 1, lines 2-3. The layer-l arbor J reweighted by the stimulus weights pi and
    tau-gated (Sec. 2.1, Eq. 1-2; App. B.1, Eq. 6-8; conv App. B.6, attention App. B.7), its
    sign split J+ = [J]+, J- = [-J]+ (Sec. 2.2, Eq. 3), and AutoNMF of each part (App. B.3).

    Parameters
    ----------
    W                   : (n_out, n_in) for 'fc'; (C_out, C_in, kH, kW) for 'conv';
                          (d_v, d_model) for 'attn' (the value-projection W_V)
    act_input           : (n_samples, n_in) for 'fc'; (N, C_in, H, W) for 'conv';
                          (N, T, d_model) for 'attn' (all token activations, post-LN)
    stimulus_weights    : (n_samples,) per-sample importance from the layer above (the paper's
                          pi, Sec. 2.3, Eq. 4; all ones at the root)
    k_max               : upper bound on factorization rank; None uses auto default.
                          Ignored when k_fixed is set.
    stimulus_threshold  : the gate tau (App. B.1), passed through to the arbor-computation function
    connection_weights  : per-neuron (FC) or per-channel (conv) or per-dim (attn) importance.
                          Not in the paper: trace() never passes it (None)
    random_state, max_iter, init, l1_ratio : NMF defaults; overridden by factorization_params
    layer_type          : 'fc' (default), 'conv', or 'attn' — selects the arbor function
    conv_pool_method    : spatial pooling for conv arbors: 'avg', 'max', 'center'
    k_fixed             : int or None — when set, use exactly this many components
    attn_weights        : (N, T) or None — required when layer_type=='attn'.
    factorization       : str or callable — matrix factorization to apply to the joint
                          arbor matrix. Built-in: 'nmf' (default). A callable must match
                          the interface: fn(X, n_components, **params) -> (W, H, lambdas).
    factorization_params : dict or None — keyword arguments forwarded to the factorization
                          function (e.g. {'l1_ratio': 0.5, 'max_iter': 200}). Overrides
                          the legacy explicit NMF params when both are supplied.
    normalization       : str or callable — transform applied to the raw joint arbor matrix
                          after construction but before factorization. Built-ins: 'none'
                          (default), 'l2_per_stimulus', 'l1_per_stimulus', 'frobenius'.
                          A callable must match: fn(joint) -> joint. The paper uses 'none'
                          ("no transform of the arbor matrix before the sign split", App. C.4);
                          the per-stimulus normalization of App. B.1 (Eq. 6) is applied to the
                          layer input inside the arbor functions, not here.
    reduce_arbor        : bool — factorize the equivalent reduced arbor (2 n_in columns,
                          see reduce_joint_arbor) instead of the joint arbor
                          (n_out * n_in columns), then expand the connection factors back
                          to the joint arbor's layout. Same outputs and shapes; the
                          joint arbor is never built, so pos_joint is returned as None.
                          The factorization parameters (l1_ratio, alpha_*, init, a custom
                          factorization) act on the reduced matrix, not the joint arbor:
                          the equivalence holds for plain Frobenius NMF only (Prop. 1,
                          App. B.2). The paper's results use reduce_arbor=False.

    Returns
    -------
    img_factors            : (n_samples, K*) the stimulus factors W_stim, each column scaled by
                             sqrt(lambda_k) (App. B.4)
    connection_factors     : (n_out * n_in, K*) the connection factors H_conn, scaled by
                             sqrt(lambda_k) — for conv: (C_out * C_in * kH * kW, K*);
                             for attn: (d_v * d_model, K*)
    lambdas                : (K*,) the informativities lambda_k (Sec. 2.2), descending
    pos_joint              : positive joint matrix (pre-NMF); None when reduce_arbor=True
    neg_img_factors        : (n_samples, K*) or None
    neg_connection_factors : same shape as connection_factors, or None
    neg_lambdas            : (K*,) or None
    """
    if reduce_arbor:
        return _trace_single_layer_reduced(
            W,
            act_input,
            stimulus_weights,
            k_max=k_max,
            stimulus_threshold=stimulus_threshold,
            connection_weights=connection_weights,
            random_state=random_state,
            max_iter=max_iter,
            init=init,
            l1_ratio=l1_ratio,
            layer_type=layer_type,
            conv_pool_method=conv_pool_method,
            k_fixed=k_fixed,
            attn_weights=attn_weights,
            recon_threshold=recon_threshold,
            factorization=factorization,
            factorization_params=factorization_params,
            normalization=normalization,
            verbose=verbose,
            _layer_tag=_layer_tag,
            **factorizer_kwargs,
        )

    # Alg. 1, line 2: the signed arbor matrix J (S, n_out * n_in) of this node, built by the
    # per-layer map phi (App. B.1): pooled patches for conv (App. B.6), the attention-weighted token
    # mixture with W_V for attention (App. B.7), the identity for fc; rows scaled by pi and gated
    # by tau inside the arbor functions (App. B.1, Eq. 6-8).
    if layer_type == "conv":
        raw_joint = compute_conv_joint_arbors(
            W,
            act_input,
            stimulus_weights,
            stimulus_threshold=stimulus_threshold,
            connection_weights=connection_weights,
            pool_method=conv_pool_method,
        )
    elif layer_type == "attn":
        if attn_weights is None:
            raise ValueError(
                "layer_type='attn' requires attn_weights (N, T) CLS-row scores. "
                "Add 'attn_weights' to the layer dict."
            )
        raw_joint = compute_attn_joint_arbors(
            W,
            act_input,
            attn_weights,
            stimulus_weights=stimulus_weights,
            stimulus_threshold=stimulus_threshold,
            connection_weights=connection_weights,
        )
    else:
        raw_joint = compute_joint_arbors_normalized(
            W,
            act_input,
            stimulus_weights,
            stimulus_threshold=stimulus_threshold,
            connection_weights=connection_weights,
        )

    # Resolve factorization and normalization callables.
    factorize_fn = _resolve_factorization(factorization)
    normalize_fn = _resolve_normalization(normalization)

    # Build unified params dict; factorization_params overrides legacy explicit params.
    _fp: dict = {
        "random_state": random_state,
        "max_iter": max_iter,
        "init": init,
        "l1_ratio": l1_ratio,
    }
    if factorization_params:
        _fp.update(factorization_params)
    if factorizer_kwargs:
        _fp.update(factorizer_kwargs)

    # Apply normalization to raw joint before the pos/neg split.
    # Not in the paper beyond the default 'none' (identity; App. C.4).
    raw_joint = normalize_fn(raw_joint)

    # Sec. 2.2, Eq. 3 (App. B.1 "Sign split"): J+ = [J]+ (excitatory terms) and J- = [-J]+
    # (inhibitory terms), factorized independently.
    pos_joint = np.clip(raw_joint, 0, None)
    neg_joint = np.clip(-raw_joint, 0, None)

    if verbose >= 2:
        tag = f"[BFT{_layer_tag}]"
        print(
            f"{tag}   joint arbor: {raw_joint.shape}  pos {pos_joint.shape}  neg {neg_joint.shape}"
        )

    # Alg. 1, line 3: AutoNMF of J+ (App. B.3): one fit at k_max, pruned to K* (Eq. 9); returns
    # W_stim and H_conn scaled by sqrt(lambda) and lambda sorted descending (Sec. 2.2, App. B.4).
    # J+ is the factorization the trace follows (Sec. 2.2).
    _t0 = time.perf_counter() if verbose >= 2 else None
    img_f, con_f, lams = _run_factorization(
        pos_joint,
        factorize_fn,
        k_fixed,
        k_max,
        recon_threshold,
        **_fp,
    )
    if verbose >= 2:
        print(f"{tag}   factorize pos  K={len(lams)}  {time.perf_counter() - _t0:.2f} s")

    # AutoNMF of J- with its own K* (App. B.3, last sentence). It is stored on the node and enters
    # the signed reconstruction and the pruning scores, but is not traced (App. B.1 "Sign split").
    # A layer with no negative arbor entry gets no inhibitory factorization (None).
    if neg_joint.max() > 0:
        _t0_neg = time.perf_counter() if verbose >= 2 else None
        neg_img_f, neg_con_f, neg_lams = _run_factorization(
            neg_joint,
            factorize_fn,
            k_fixed,
            k_max,
            recon_threshold,
            **_fp,
        )
        if verbose >= 2:
            print(
                f"{tag}   factorize neg  K={len(neg_lams)}  {time.perf_counter() - _t0_neg:.2f} s"
            )
    else:
        neg_img_f = neg_con_f = neg_lams = None

    return img_f, con_f, lams, pos_joint, neg_img_f, neg_con_f, neg_lams


def _trace_single_layer_reduced(
    W,
    act_input,
    stimulus_weights,
    k_max,
    stimulus_threshold,
    connection_weights,
    random_state,
    max_iter,
    init,
    l1_ratio,
    layer_type,
    conv_pool_method,
    k_fixed,
    attn_weights,
    recon_threshold,
    factorization,
    factorization_params,
    normalization,
    verbose,
    _layer_tag,
    **factorizer_kwargs,
):
    """trace_single_layer with reduce_arbor=True: reduce → factorize → expand.

    Paper: Prop. 1 (App. B.2), including its signed-input case. Not used for the paper's results.
    """
    factorize_fn = _resolve_factorization(factorization)
    _fp: dict = {
        "random_state": random_state,
        "max_iter": max_iter,
        "init": init,
        "l1_ratio": l1_ratio,
    }
    if factorization_params:
        _fp.update(factorization_params)
    if factorizer_kwargs:
        _fp.update(factorizer_kwargs)

    pos_red, neg_red, V = reduce_joint_arbor(
        W,
        act_input,
        stimulus_weights,
        stimulus_threshold=stimulus_threshold,
        connection_weights=connection_weights,
        layer_type=layer_type,
        conv_pool_method=conv_pool_method,
        attn_weights=attn_weights,
        normalization=normalization,
    )
    if verbose >= 2:
        tag = f"[BFT{_layer_tag}]"
        print(
            f"{tag}   reduced arbor: {pos_red.shape} "
            f"(joint arbor would be {(pos_red.shape[0], V.size)})"
        )

    _t0 = time.perf_counter()
    img_f, con_f, lams = _factorize_reduced(
        pos_red, V, "pos", factorize_fn, k_fixed, k_max, recon_threshold, **_fp
    )
    if verbose >= 2:
        print(f"{tag}   factorize pos  K={len(lams)}  {time.perf_counter() - _t0:.2f} s")

    if neg_red.max() > 0:
        _t0 = time.perf_counter()
        neg_img_f, neg_con_f, neg_lams = _factorize_reduced(
            neg_red, V, "neg", factorize_fn, k_fixed, k_max, recon_threshold, **_fp
        )
        if verbose >= 2:
            print(f"{tag}   factorize neg  K={len(neg_lams)}  {time.perf_counter() - _t0:.2f} s")
    else:
        neg_img_f = neg_con_f = neg_lams = None

    return img_f, con_f, lams, None, neg_img_f, neg_con_f, neg_lams


_EPS = 1e-12

_WEIGHTING_OPTIONS = ("img_selectivity", "img_factor")


def _compute_trace_transition(weighting, img_f, lams, fi):
    """Compute (stimulus_weights, connection_weights) to pass into the next lower layer.

    Paper: Sec. 2.3, Eq. 4 (Alg. 1, line 7); the exponent of lambda in App. B.4.

    Parameters
    ----------
    weighting : str — 'img_selectivity' (default, the paper's rule) or 'img_factor' (not in the
                paper: the raw loading on factor fi)
    img_f     : (n_samples, K) NMF img_factors from layer L, stored scaled by sqrt(lambda)
    lams      : (K,) lambda values (descending) from layer L
    fi        : int — factor index to trace

    Returns
    -------
    sw : (n_samples,) stimulus weights for layer L-1's NMF
    cw : None (neither mode produces connection weights)
    """
    if weighting == "img_selectivity":
        # Sec. 2.3: w~[s, k] = lambda_k^{3/2} W_stim[s, k]. The stored loading img_f already carries
        # sqrt(lambda_k), so one more factor lambda_k gives the exponent 3/2 (App. B.4).
        weighted = img_f * lams[np.newaxis, :]  # (n_samples, K)
        # Eq. 4: pi[s] = w~[s, k*] / (sum_k' w~[s, k'] + eps), the share of stimulus s's weighted
        # loading that falls on the followed factor k* = fi (its selectivity for k*).
        total = weighted.sum(axis=1)  # (n_samples,)
        sw = weighted[:, fi] / (total + _EPS)  # (n_samples,) ∈ [0, 1]
        return sw, None

    elif weighting == "img_factor":
        return img_f[:, fi], None

    else:
        raise ValueError(f"Unknown weighting {weighting!r}. Choose one of: {_WEIGHTING_OPTIONS}")


def child_stimulus_weights(weighting, img_f, lams, fi, parent_weights, cumulative):
    """Stimulus weights of the child traced from factor fi of a node.

    Paper: Alg. 1, line 7 (Sec. 2.3, Eq. 4). With cumulative=False (the paper's rule) the child's
    pi is the transition weight of Eq. 4 alone; cumulative=True (not in the paper) also multiplies
    in the parent's weights. Also used to project new stimuli (App. B.5).

    Parameters
    ----------
    weighting : 'img_selectivity' or 'img_factor'
    img_f : array, shape (N, K), the node's stimulus loadings
    lams : array, shape (K,), the node's lambdas
    fi : int, the factor that is followed
    parent_weights : array, shape (N,), the stimulus weights the node itself was traced with
    cumulative : bool, multiply the transition weights by parent_weights

    Returns
    -------
    array, shape (N,): the transition weights of factor fi (_compute_trace_transition), the
    paper's pi; times parent_weights when cumulative.
    """
    transition, _ = _compute_trace_transition(weighting, img_f, lams, fi)
    if cumulative:
        return parent_weights * transition
    return transition


# ── Entry points ──────────────────────────────────────────────────────────────

_FACTORIZATION_DEFAULTS = {"max_iter": 500, "init": None, "l1_ratio": 0}


def trace(
    acts,
    *,
    k_max=5,
    n_branches=2,
    k_fixed=None,
    stimulus_threshold=0.0,
    weighting="img_selectivity",
    cumulative_weights=False,
    reduce_arbor=False,
    conv_pool_method="avg",
    recon_threshold=None,
    normalization="none",
    factorization="nmf",
    factorization_params=None,
    random_state=0,
    verbose=0,
):
    """Backward Factor Tracing on collected activations.

    Paper: Method (Sec. 2) and Algorithm 1. Factorizes the root layer's arbor, then follows the
    top factors toward the input, reweighting the stimuli at each step. Never touches the model.
    The defaults of k_max, n_branches and stimulus_threshold are generic; the per-model values of
    the paper (Table 1, App. C.4-C.5) are set in src/pipeline/setups/.

    Parameters
    ----------
    acts : Activations, the layer records in forward order and the stimuli they are aligned to
    k_max : int, None, or list per layer, upper bound on the rank (k_max^l, App. B.3)
    n_branches : int or list per layer, how many top factors are followed (B_l, Sec. 2.3)
    k_fixed : int, None, or list per layer, fixed rank (not used in the paper: K* is selected)
    stimulus_threshold : float in [0, 1), zeros the lowest-weight stimuli of a node (the
        tau-quantile gate, Sec. 2.3 and App. B.1)
    weighting : 'img_selectivity' or 'img_factor', the transition weights passed to a child
    cumulative_weights : bool, False (default, the paper's rule) passes the transition weights
        alone; True multiplies them by the parent's weights
    reduce_arbor : bool, factorize the equivalent reduced arbor
    conv_pool_method : 'avg', 'max' or 'center', spatial pooling of conv arbors
    recon_threshold : float or None, largest accepted relative reconstruction error in rank
        selection (eps_r, App. B.3; None means the paper's 0.4)
    normalization : str or callable, applied to the joint arbor before the sign split
    factorization : str or callable, fn(X, n_components, **params) -> (W, H, lambdas)
    factorization_params : dict or None, keyword arguments of the factorization on top of
        max_iter=500, init=None, l1_ratio=0 (for example n_jobs)
    random_state : int, seed of the factorization
    verbose : 0, 1 (one line per node) or 2

    Returns
    -------
    BFTResult
        root is the node of the last record, children point toward the input. images, targets,
        confidences and labels_raw are those of acts, so row n of every node's img_factors is
        stimulus n. params holds the arguments above (per-layer ones as lists, callables by
        name), so trace(acts, **result.params) rebuilds the tree for built-in factorizations.

    Assumes
    -------
    The records of acts form a chain in forward order and are row-aligned.
    """
    # 1. per-layer settings: k_max^l and B_l of Alg. 1 (Require line), in forward order
    #    (index 0 nearest the input, so record l_idx is the paper's layer l = l_idx + 1)
    n_layers = len(acts.layers)
    k_list = _per_layer(k_max, n_layers, "k_max")
    nb_list = _per_layer(n_branches, n_layers, "n_branches")
    kf_list = _per_layer(k_fixed, n_layers, "k_fixed")

    # 2. arguments of the factorization (NMF settings of App. C.6, Table 2)
    fp = {"random_state": random_state, **_FACTORIZATION_DEFAULTS}
    fp.update(factorization_params or {})

    # 3. the recursion: factorize a record, then trace each followed factor one record down
    #    Alg. 1, line 1: function Trace(l, pi, p), with l = l_idx + 1, pi = stimulus_weights and
    #    p = path, the factor indices taken from the root (Sec. 2.3)
    def trace_node(l_idx, stimulus_weights, path):
        rec = acts.layers[l_idx]
        layer_tag = f" L{l_idx + 1} {rec.name!r} ({rec.kind})"
        if verbose >= 1:
            print(f"[BFT] Layer {l_idx + 1}/{n_layers} {rec.name!r} ({rec.kind})  path={path}")
        t_start = time.perf_counter()
        # Alg. 1, lines 2-3: the pi-weighted, tau-gated arbor and AutoNMF of J+ and J-
        img_f, con_f, lams, _, neg_img_f, neg_con_f, neg_lams = trace_single_layer(
            rec.weight,
            rec.input,
            stimulus_weights,
            k_max=k_list[l_idx],
            k_fixed=kf_list[l_idx],
            stimulus_threshold=stimulus_threshold,
            layer_type=rec.kind,
            conv_pool_method=conv_pool_method,
            attn_weights=rec.attn_weights,
            recon_threshold=recon_threshold,
            factorization=factorization,
            factorization_params=fp,
            normalization=normalization,
            reduce_arbor=reduce_arbor,
            verbose=verbose,
            _layer_tag=layer_tag,
        )
        if verbose >= 1:
            print(f"[BFT{layer_tag}]   K={len(lams)}  t={time.perf_counter() - t_start:.3f}s")

        # Alg. 1, line 4: the node nu stores p, W^l and both factorizations (and its pi and tau,
        # which the projection of new stimuli and the reconstruction need, App. B.5 and B.8)
        node = BFTNode(
            layer_idx=l_idx,
            layer_name=rec.name,
            layer_type=rec.kind,
            path=tuple(path),
            weight=rec.weight,
            img_factors=img_f,
            connection_factors=con_f,
            lambdas=lams,
            stimulus_weights=stimulus_weights.copy(),
            neg_img_factors=neg_img_f,
            neg_connection_factors=neg_con_f,
            neg_lambdas=neg_lams,
            weighting=weighting,
            stimulus_threshold=stimulus_threshold,
            attn_weights=rec.attn_weights if rec.kind == "attn" else None,
        )
        # Alg. 1, line 5: recurse unless this is the first traced layer (l > 1)
        if l_idx > 0:
            # Alg. 1, line 6: follow the top min(B_l, K*) factors, in order of decreasing lambda;
            # branching is capped at the selected rank (App. B.4)
            for fi in range(min(nb_list[l_idx], len(lams))):
                # Alg. 1, line 7: pi' from the loadings on factor fi (Eq. 4)
                child_weights = child_stimulus_weights(
                    weighting, img_f, lams, fi, stimulus_weights, cumulative_weights
                )
                # Alg. 1, line 8: Trace(l - 1, pi', p || [k]) becomes a child of nu
                node.children.append(trace_node(l_idx - 1, child_weights, path + [fi]))
        # Alg. 1, line 11
        return node

    # Alg. 1, line 12: run Trace(L, 1, []) from the output layer with pi^L = 1 (Sec. 2.3)
    root = trace_node(n_layers - 1, np.ones(acts.n), [])

    # 4. the tree with the stimuli it was traced on and the arguments that reproduce it
    params = {
        "k_max": k_list,
        "n_branches": nb_list,
        "k_fixed": kf_list,
        "stimulus_threshold": stimulus_threshold,
        "weighting": weighting,
        "cumulative_weights": cumulative_weights,
        "reduce_arbor": reduce_arbor,
        "conv_pool_method": conv_pool_method,
        "recon_threshold": recon_threshold,
        "normalization": _by_name(normalization),
        "factorization": _by_name(factorization),
        "factorization_params": dict(factorization_params or {}),
        "random_state": random_state,
    }
    return BFTResult(
        root=root,
        images=acts.images,
        targets=acts.targets,
        confidences=acts.confidences,
        params=params,
        labels_raw=acts.labels_raw,
    )


def _per_layer(value, n_layers, name):
    """A per-layer setting as a list of length n_layers; a scalar is repeated."""
    if not isinstance(value, (list, tuple)):
        return [value] * n_layers
    if len(value) != n_layers:
        raise ValueError(f"{name} has {len(value)} entries for {n_layers} layers")
    return list(value)


def _by_name(option):
    """A string option as it is, a callable by its name."""
    if callable(option):
        return getattr(option, "__name__", repr(option))
    return option


def bft(
    model,
    loader,
    *,
    layers=None,
    only_correct=True,
    label_transform=None,
    token=0,
    device=None,
    validate=False,
    validate_top_m=None,
    validate_sw_floor=0.5,
    validate_device=None,
    **trace_params,
):
    """Backward Factor Tracing of a model on the stimuli of a loader.

    Paper: Sec. 2 and Alg. 1. collect gathers the weights W^l and layer inputs a^{l-1}_s of
    Sec. 2.1 (only correctly classified stimuli by default, App. C.3); trace runs Alg. 1;
    validate_tree is the causal reconstruction of App. B.8 and App. C.7.

    Collects each traced layer's weight and input (collect), traces them (trace) and, when
    validate is set, runs the causal reconstruction on the finished tree (validate_tree). This
    is the only calling mode; to select stimuli between collection and trace, call collect,
    Activations.select and trace.

    Parameters
    ----------
    model : nn.Module, a classifier returning (B, C) class scores
    loader : iterable of (x, y) batches
    layers, only_correct, label_transform, token, device : passed to collect
    validate : bool, run validate_tree on the result
    validate_top_m, validate_sw_floor, validate_device : top_m, sw_floor, device of validate_tree
    **trace_params : passed to trace

    Returns
    -------
    BFTResult, with recon_validation set on its nodes when validate is True
    """
    if not isinstance(model, nn.Module):
        raise TypeError(
            "bft(model, loader) takes a torch module; for activations collected earlier or "
            "built by hand, use collect() and trace()"
        )
    acts = collect(
        model,
        loader,
        layers=layers,
        only_correct=only_correct,
        label_transform=label_transform,
        token=token,
        device=device,
    )
    result = trace(acts, **trace_params)
    if validate:
        from ..analysis.recon_validation import validate_tree

        validate_tree(
            result,
            model,
            acts,
            top_m=validate_top_m,
            sw_floor=validate_sw_floor,
            device=validate_device,
        )
    return result
