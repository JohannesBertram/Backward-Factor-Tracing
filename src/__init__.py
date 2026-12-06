"""Backward Factor Tracing.

    from src import bft, collect, trace
    tree = bft(model, loader, k_max=5, n_branches=2)

The public names below are imported on first use, so a module that needs only numpy (the
figure bundles, the stats and figures stages) can be imported without loading torch.
"""

import importlib

# name -> (submodule, attribute); attribute None exports the submodule itself
_EXPORTS = {
    # the method
    "bft": ("core.trace", "bft"),
    "trace": ("core.trace", "trace"),
    "collect": ("core.collect", "collect"),
    "validate_tree": ("analysis.recon_validation", "validate_tree"),
    "project_onto_bft": ("analysis.projection", "project_onto_bft"),
    "project_stimuli_onto_tree": ("analysis.projection", "project_stimuli_onto_tree"),
    # types
    "BFTNode": ("types", "BFTNode"),
    "BFTResult": ("types", "BFTResult"),
    "AblationResult": ("types", "AblationResult"),
    "Activations": ("types", "Activations"),
    "LayerRecord": ("types", "LayerRecord"),
    # trees and arbors
    "nodes_per_layer": ("core.tree", "nodes_per_layer"),
    "truncate_tree": ("core.tree", "truncate_tree"),
    "node_pos_arbor": ("core.arbors", "node_pos_arbor"),
    "arbors": ("core.arbors", None),
    # analyses
    "extract_fingerprint_matrix": ("analysis.fingerprints", "extract_fingerprint_matrix"),
    "compute_stimulus_similarity": ("analysis.fingerprints", "compute_stimulus_similarity"),
    "build_scaffold_edges": ("analysis.scaffold", "build_scaffold_edges"),
    "scaffold_loading_from_edges": ("analysis.scaffold", "scaffold_loading_from_edges"),
    "scaffold_layer_sizes_from_edges": ("analysis.scaffold", "scaffold_layer_sizes_from_edges"),
    "select_class_circuit": ("analysis.ablation", "select_class_circuit"),
    "ablation_sweep": ("analysis.ablation", "ablation_sweep"),
    "compute_nmf_stability": ("analysis.robustness", "compute_nmf_stability"),
    "compute_k_sensitivity": ("analysis.robustness", "compute_k_sensitivity"),
    "select_ranks": ("analysis.hp_selection", "select_ranks"),
    "separability_evaluate": ("analysis.separability", "evaluate"),
    "weight_term_control": ("analysis.separability", "weight_term_control"),
    "run_pruning": ("analysis.pruning", "run_pruning"),
    "pruning_results_dict": ("analysis.pruning", "pruning_results_dict"),
    "run_validation": ("analysis.validation", "run_validation"),
    "hp_selection": ("analysis.hp_selection", None),
    "separability": ("analysis.separability", None),
    "pruning": ("analysis.pruning", None),
    # bundles
    "figdata": ("export.figdata", None),
    "figexport": ("export.figexport", None),
    "validation_bundle": ("export.bundles", "validation_bundle"),
    "pruning_bundle": ("export.bundles", "pruning_bundle"),
    # models, data, checkpoints, cache
    "SimpleMLP": ("io.models", "SimpleMLP"),
    "SmallCNN": ("io.models", "SmallCNN"),
    "TinyViT": ("io.models", "TinyViT"),
    "correct": ("io.training", "correct"),
    "label_transform_even_odd": ("io.training", "label_transform_even_odd"),
    "train_epoch": ("io.training", "train_epoch"),
    "evaluate": ("io.training", "evaluate"),
    "get_mnist_loaders": ("io.data", "get_mnist_loaders"),
    "get_cifar10_loaders": ("io.data", "get_cifar10_loaders"),
    "get_imagenet_loaders": ("io.data", "get_imagenet_loaders"),
    "save_experiment": ("io.checkpoint", "save_experiment"),
    "load_experiment": ("io.checkpoint", "load_experiment"),
    "get_transform": ("io.checkpoint", "get_transform"),
    "get_loaders_from_config": ("io.checkpoint", "get_loaders_from_config"),
    "cached_tree": ("io.cache", "cached_tree"),
    "cached_result": ("io.cache", "cached_result"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Import a public name from its submodule on first use."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    submodule, attribute = _EXPORTS[name]
    module = importlib.import_module(f".{submodule}", __name__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value
