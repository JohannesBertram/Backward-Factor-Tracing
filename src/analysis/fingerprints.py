"""Factor fingerprints: a stimulus as its loadings across the nodes of a tree.

Paper: Sec. 2.4 (Factor Fingerprints), Eq. 5.
"""

import numpy as np

from ..types import BFTResult


def extract_fingerprint_matrix(root_node, stimulus_indices):
    """Build a (n_stimuli, fingerprint_dim) fingerprint matrix.

    Paper: Sec. 2.4, Eq. 5, f_s = [W^(1)_stim[s, :] || W^(2)_stim[s, :] || ...].

    Single BFS pass over the tree; all stimuli are indexed at once. Concatenates the excitatory
    loadings W_stim (img_factors) of every node of the tree it is given. Eq. 5 reads only the
    top two levels: pass core.tree.truncate_tree(tree, depth=2), as the pipeline does. On that
    slice the BFS order (root, then its children by factor index) is the order by path p.
    The stored loadings carry the sqrt(lambda) scaling (App. B.4), and a stimulus gated out by
    tau at a node has a zero arbor row there (App. B.1), as Sec. 2.4 describes.

    Parameters
    ----------
    root_node        : BFTNode or BFTResult
    stimulus_indices : array-like of int

    Returns
    -------
    np.ndarray  shape (n_stimuli, fingerprint_dim)
    """
    if isinstance(root_node, BFTResult):
        root_node = root_node.root
    indices = np.asarray(stimulus_indices)
    parts = []
    queue = [root_node]
    while queue:
        node = queue.pop(0)
        # Eq. 5: only the positive factorization enters; K_i is the node's selected rank K*
        parts.append(node.img_factors[indices, :])  # (n_stimuli, K_i)
        queue.extend(node.children)
    return np.concatenate(parts, axis=1)  # (n_stimuli, fingerprint_dim)


def compute_stimulus_similarity(fingerprint_matrix):
    """Pairwise cosine similarity from fingerprint vectors.

    Not a paper step: a helper for pairwise fingerprint comparisons (cf. App. D, Fig. 11f).

    Parameters
    ----------
    fingerprint_matrix : (n_stimuli, fingerprint_dim) array

    Returns
    -------
    np.ndarray  (n_stimuli, n_stimuli) symmetric cosine similarity matrix, range [-1, 1]
    """
    from sklearn.metrics.pairwise import cosine_similarity

    return cosine_similarity(fingerprint_matrix)
