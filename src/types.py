"""BFT dataclasses — standardised output types for the Backward Factor Tracing pipeline.

Paper notation (Sec. 2): a LayerRecord holds W^l and the layer inputs a^{l-1}_s of Sec. 2.1; a
BFTNode is one node of Alg. 1 (one factorization, line 4); BFTResult is the circuit tree.
"""

from dataclasses import dataclass, field, replace
from collections import deque
from typing import Optional

import numpy as np


@dataclass
class LayerRecord:
    """One traced layer: its weight and the input it received for every kept stimulus.

    Paper: W^l and a^{l-1}_s of Sec. 2.1 (the bias is left out, Sec. 2.1 footnote); for an
    attention layer W_V, the token activations and the head-averaged CLS row alpha (App. B.7).

    Fields
    ------
    name         : str, unique label of the record; becomes BFTNode.layer_name
    module       : str, path of the module in model.named_modules()
    kind         : 'fc' | 'conv' | 'attn', which arbor is built from the record
    weight       : fc (n_out, n_in); conv (C_out, C_in, kH, kW); attn (d, d) value projection
    input        : fc (N, n_in); conv (N, C_in, H, W); attn (N, T, d)
    attn_weights : (N, T) or None, attn only: attention from the traced token row to every
                   token, averaged over heads
    token        : int or None, the token row an fc input was taken from; None when the
                   module's input was (B, n_in)
    geometry     : dict or None, conv only: stride, padding, dilation as integer pairs
    output       : the module's output for the kept stimuli, or None when not stored
    """

    name: str
    module: str
    kind: str
    weight: np.ndarray
    input: np.ndarray
    attn_weights: Optional[np.ndarray] = None
    token: Optional[int] = None
    geometry: Optional[dict] = None
    output: Optional[np.ndarray] = None


@dataclass
class Activations:
    """The records of one collection pass and the stimuli they are aligned to.

    Fields
    ------
    layers      : list of LayerRecord, in forward order (index 0 nearest the input)
    images      : (N, ...), the kept stimuli as fed to the model
    targets     : (N,), labels used for the correctness check (after label_transform)
    labels_raw  : (N,), the loader's own labels
    confidences : (N,), confidence of the predicted class, see collect
    index       : (N,), position of each kept stimulus in loader order
    """

    layers: list
    images: np.ndarray
    targets: np.ndarray
    labels_raw: np.ndarray
    confidences: np.ndarray
    index: np.ndarray

    @property
    def n(self) -> int:
        """Number of kept stimuli."""
        return len(self.targets)

    def select(self, idx) -> "Activations":
        """Rows idx, in the order given, of every per-stimulus array.

        Parameters
        ----------
        idx : array of int, shape (M,)

        Returns
        -------
        Activations with M stimuli; weights and layer descriptions are shared, not copied.
        """
        idx = np.asarray(idx)
        layers = []
        for rec in self.layers:
            attn_weights = None if rec.attn_weights is None else rec.attn_weights[idx]
            output = None if rec.output is None else rec.output[idx]
            layers.append(
                replace(rec, input=rec.input[idx], attn_weights=attn_weights, output=output)
            )
        return Activations(
            layers=layers,
            images=self.images[idx],
            targets=self.targets[idx],
            labels_raw=self.labels_raw[idx],
            confidences=self.confidences[idx],
            index=self.index[idx],
        )


@dataclass
class BFTNode:
    """Single-layer NMF factorization node in the BFT tree.

    Paper: a node nu of Alg. 1 (line 4): its path p, W^l, and both factorizations (Sec. 2.2).
    img_factors and connection_factors are W_stim and H_conn with each column k scaled by
    sqrt(lambda_k) (App. B.4); the neg_* fields are the inhibitory factorization of J- (App. B.1).

    The tree is rooted at the output layer; children point toward the input.
    Leaves (children=[]) correspond to the input-side layer.

    Fields
    ------
    layer_idx         : int — 0 = input-side layer (leaves), max = output layer (root)
    layer_name        : str — module name from the model
    layer_type        : 'fc' | 'conv' | 'attn'
    path              : tuple — branch path from root, e.g. (0, 1) means first
                        branch at root, second branch from there (the path p, Sec. 2.3)
    weight            : (n_out, n_in) or (C_out, C_in, kH, kW) — layer weight matrix
    img_factors       : (N, K) — per-stimulus NMF loadings (W_stim, sqrt(lambda)-scaled)
    connection_factors: (n_features, K) — arbor-space NMF components (H matrix; H_conn,
                        sqrt(lambda)-scaled);
                        n_features = n_out * n_in for FC, C_out*C_in*kH*kW for conv
    lambdas           : (K,) — component magnitudes, sorted descending (informativity, Sec. 2.2)
    stimulus_weights  : (N,) — per-stimulus relevance weights inherited from parent (pi, Eq. 4)
    neg_img_factors   : (N, K) or None — loadings for the inhibitory factorisation
    neg_connection_factors : (n_features, K) or None — inhibitory NMF components
    neg_lambdas       : (K,) or None — inhibitory component magnitudes
    weighting         : str — weighting strategy used during tracing
    stimulus_threshold: float — stimulus quantile threshold applied during tracing (tau)
    attn_weights      : (N, T) or None — CLS-row attention scores (attn layers only)
    recon_validation  : dict or None — causal reconstruction validation result (App. B.8, C.7)
                        (only populated when bft(..., validate=True); None for conv
                        layers and non-primary modes). Keys: loss_ratio_all, real_ce,
                        recon_ce, n_eval.
    children          : list[BFTNode] — child nodes toward the input; empty at leaves
    """

    layer_idx: int
    layer_name: str
    layer_type: str
    path: tuple
    weight: np.ndarray
    img_factors: np.ndarray
    connection_factors: np.ndarray
    lambdas: np.ndarray
    stimulus_weights: np.ndarray
    neg_img_factors: Optional[np.ndarray] = None
    neg_connection_factors: Optional[np.ndarray] = None
    neg_lambdas: Optional[np.ndarray] = None
    weighting: str = "img_selectivity"
    stimulus_threshold: float = 0.0
    attn_weights: Optional[np.ndarray] = None
    recon_validation: Optional[dict] = None
    children: list = field(default_factory=list)

    @property
    def factor_idx(self) -> int:
        """Which factor of the parent node spawned this branch (path[-1])."""
        return int(self.path[-1]) if self.path else 0


@dataclass
class BFTResult:
    """Full output of bft() and trace(). Contains the factor tree and stimulus metadata.

    Fields
    ------
    root        : BFTNode — root of the BFT tree (output-side layer)
    images      : (N, ...) — input stimuli collected during the trace
    targets     : (N,) — class labels
    confidences : (N,) — model confidence on the predicted class
    params      : dict or None — the arguments of trace() the tree was built with; None for
                  trees pickled before the field existed
    labels_raw  : (N,) or None — the loader's own labels, before any label transform
    """

    root: BFTNode
    images: np.ndarray
    targets: np.ndarray
    confidences: np.ndarray
    params: Optional[dict] = None
    labels_raw: Optional[np.ndarray] = None

    def nodes(self) -> list:
        """Return all BFTNodes in BFS order (root first, leaves last)."""
        out, q = [], deque([self.root])
        while q:
            n = q.popleft()
            out.append(n)
            q.extend(n.children)
        return out

    @property
    def n_samples(self) -> int:
        return len(self.targets)

    def validation_summary(self) -> Optional[dict]:
        """Aggregate causal reconstruction validation across all nodes.

        Returns None when bft() was not run with validate=True. Otherwise a dict
        with 'overall' and 'per_layer' summary statistics of the all-factors loss
        ratio, plus the flat list of 'individual' per-node values.
        """
        from .analysis.recon_validation import summarize_validation

        return summarize_validation(self.nodes())


@dataclass
class AblationResult:
    """Output of ablation_sweep() / ablation_layer_sweep().

    Fields
    ------
    results       : {method: {fraction: {class_id: accuracy}}} — per-class accuracy
                    after ablating each fraction of weights ranked by each method
    baseline      : {class_id: accuracy} — unablated model accuracy
    target_class  : int — which class the circuit was extracted for
    layer_indices : list[int] — which layer_idx values were included in pruning
                    (None means all layers)
    bft_info      : dict from select_class_circuit: k_star, selectivity, warning, etc.
    """

    results: dict
    baseline: dict
    target_class: int
    layer_indices: list
    bft_info: dict
