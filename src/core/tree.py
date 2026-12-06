"""Walking and cutting a traced tree."""

import copy

from ..types import BFTResult


def nodes_by_layer(tree):
    """{layer_idx: representative BFTNode} — first node seen per layer, BFS order."""
    from ..types import BFTResult

    root = tree.root if isinstance(tree, BFTResult) else tree
    out, queue = {}, [root]
    while queue:
        nd = queue.pop(0)
        out.setdefault(nd.layer_idx, nd)
        queue.extend(nd.children)
    return out


def nodes_per_layer(tree, max_nodes=None):
    """{layer_idx: [BFTNodes]} — all nodes per layer (optionally capped), BFS order."""
    from ..types import BFTResult

    root = tree.root if isinstance(tree, BFTResult) else tree
    out, queue = {}, [root]
    while queue:
        nd = queue.pop(0)
        out.setdefault(nd.layer_idx, []).append(nd)
        queue.extend(nd.children)
    if max_nodes is not None:
        out = {li: nds[:max_nodes] for li, nds in out.items()}
    return out


def truncate_tree(tree, depth=2):
    """Copy the top ``depth`` levels of a BFT tree (root = level 1).

    Paper: Sec. 2.4 (Factor Fingerprints): the fingerprint reads the tree's top two levels, the
    output-layer node and its children (depth=2); App. C.5, last paragraph, for why it is cut.

    The publication fingerprint is the fingerprint of the circuit tree's top two
    levels — the output-layer factors plus their immediate sub-circuits — so
    ``extract_fingerprint_matrix(truncate_tree(tree))`` is the single-tree
    fingerprint, and projecting new stimuli onto the truncated tree only solves
    the NNLS at those two levels.

    Nodes are shallow-copied (factor arrays are shared with the source tree, and
    every consumer treats them as read-only; ``project_stimuli_onto_tree`` makes
    its own deep copy before mutating).
    """
    root = tree.root if isinstance(tree, BFTResult) else tree

    def _cut(node, d):
        node = copy.copy(node)
        node.children = [] if d <= 1 else [_cut(c, d - 1) for c in node.children]
        return node

    new_root = _cut(root, depth)
    if isinstance(tree, BFTResult):
        res = copy.copy(tree)
        res.root = new_root
        return res
    return new_root
