"""The stages every experiment runs, from the model to its figure bundles.

Each stage reads artifacts from the run's Context and adds the ones it makes; an artifact that
is missing is made by running its stage. What differs between models lives in the
definitions under setups/.

Paper: collect and trace are Sec. 2 and Alg. 1 on the populations of App. C.3 with the settings of
Table 1; rank_check is the held-out rank sweep of App. C.5; validation, pruning and separability
are the validation suite of App. C.7 (Fig. 6), with the pruning results of Fig. 2e, 4f, 5c, 13d.
"""

import hashlib
import inspect
import json
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..analysis.hp_selection import select_ranks
from ..analysis.pruning import pruning_results_dict, run_pruning
from ..analysis.recon_validation import validate_tree
from ..analysis.separability import evaluate as separability_evaluate
from ..analysis.validation import run_validation
from ..core.arbors import node_pos_arbor
from ..core.collect import collect
from ..core.trace import trace
from ..core.tree import nodes_per_layer, truncate_tree
from ..export import figdata
from ..export.bundles import pruning_bundle, validation_bundle
from ..io.cache import cached_result, cached_tree
from .experiment import BUNDLE_NAMES, Context, pruning_dir, validation_dir

FRAC_STAT = 0.2  # the pruned fraction the pruning statistics are reported at (App. C.8, rho = 0.2)


# ── the model and its activations ─────────────────────────────────────────────


def stage_model(ctx):
    """The trained model of the run's seed and the data it is analyzed on."""
    ctx["model"] = ctx.exp.load_model(ctx.seed, ctx.device)
    ctx["data"] = ctx.exp.load_data(ctx)


def stage_collect(ctx):
    """Collect the traced layers' inputs, then apply the experiment's stimulus selection.

    Paper: Sec. 2.1 (W^l and a^{l-1}_s) on the stimulus population of App. C.3.
    """
    exp = ctx.exp
    acts = collect(
        ctx["model"],
        ctx["data"].trace_loader,
        layers=exp.layers,
        only_correct=exp.only_correct,
        label_transform=exp.label_transform,
        token=exp.token,
        device=ctx.device,
    )
    if exp.select is not None:
        acts = acts.select(exp.select(acts))
    ctx["acts"] = acts
    print(f"  {acts.n} stimuli | layers: {[rec.name for rec in acts.layers]}")


def stage_trace(ctx):
    """The circuit tree (cached), validated when the experiment asks for it, and its top-2 slice.

    Paper: Alg. 1 with the settings of Table 1; the causal reconstruction of App. C.7 on the MLPs;
    the fingerprint slice of Sec. 2.4 (one tree per model, its top two levels).
    """
    exp, acts = ctx.exp, ctx["acts"]
    key_params = tree_key_params(ctx)

    def build():
        tree = trace(acts, verbose=1, **exp.trace)
        if exp.validate is not None:
            validate_tree(tree, ctx["model"], acts, device=ctx.device, **exp.validate)
        return tree

    tree = cached_tree(f"{exp.tag}_circuit", build, params=key_params, force="trace" in ctx.force)
    ctx["tree"] = tree
    ctx["tree_key"] = _digest(json.dumps(key_params, sort_keys=True).encode())
    # single-tree design: the fingerprint is the circuit tree's top two levels
    ctx["tree_fp"] = truncate_tree(tree, depth=2)
    n_dims = sum(n.img_factors.shape[1] for n in ctx["tree_fp"].nodes())
    print(f"  circuit tree: {len(tree.nodes())} nodes | fingerprint (top-2 slice): {n_dims} dims")


def tree_key_params(ctx):
    """Everything that determines the circuit tree, as a JSON-able dict for the cache key.

    Returns
    -------
    dict with the experiment name, the model seed, every argument of trace() (defaults filled
    in), the validation arguments, the record names, a hash of the model's parameters and a
    hash of the kept stimuli's positions in the loader.
    """
    exp, acts, model = ctx.exp, ctx["acts"], ctx["model"]
    defaults = {
        name: p.default
        for name, p in inspect.signature(trace).parameters.items()
        if p.kind is p.KEYWORD_ONLY and name != "verbose"
    }
    trace_args = {**defaults, **exp.trace}
    trace_args = {k: (v.__name__ if callable(v) else v) for k, v in trace_args.items()}
    weights = hashlib.sha1()
    for name, tensor in model.state_dict().items():
        weights.update(name.encode())
        weights.update(tensor.detach().cpu().numpy().tobytes())
    return {
        "exp": exp.name,
        "seed": ctx.seed,
        "trace": trace_args,
        "validate": exp.validate,
        "layers": [rec.name for rec in acts.layers],
        "model": weights.hexdigest(),
        "stimuli": _digest(np.ascontiguousarray(acts.index, dtype=np.int64).tobytes()),
    }


def _digest(blob):
    return hashlib.sha1(blob).hexdigest()[:16]


def layer_inputs(acts):
    """The input array of every record, in forward order."""
    return [rec.input for rec in acts.layers]


def labels_task(ctx):
    """(N,) task labels of the kept stimuli."""
    exp = ctx.exp
    labels = exp.labels_task(ctx) if exp.labels_task is not None else ctx["acts"].targets
    return np.asarray(labels).astype(int)


def labels_fine(ctx):
    """(N,) fine labels of the kept stimuli (digits, classes, categories)."""
    exp = ctx.exp
    labels = exp.labels_fine(ctx) if exp.labels_fine is not None else ctx["acts"].labels_raw
    return np.asarray(labels).astype(int)


# ── the two model-specific bundles ────────────────────────────────────────────


def stage_export_circuits(ctx):
    """Write the circuits bundle."""
    _save_bundle(ctx, BUNDLE_NAMES[ctx.exp.name]["circuits"], ctx.exp.export_circuits(ctx))


def stage_fingerprints(ctx):
    """Project the ID and OOD stimuli onto the fingerprint tree.

    Paper: Sec. 2.4 (Eq. 5) and App. B.5 (NNLS projection onto the fixed factors).
    """
    ctx["projections"] = ctx.exp.fingerprints(ctx)


def stage_export_fingerprints(ctx):
    """Write the fingerprints bundle."""
    _save_bundle(ctx, BUNDLE_NAMES[ctx.exp.name]["fingerprints"], ctx.exp.export_fingerprints(ctx))


def _save_bundle(ctx, name, data):
    figdata.save(name, data)
    ctx.written.append(name)
    print(f"  bundle written: {name}")


# ── the shared analyses ───────────────────────────────────────────────────────


def stage_rank_check(ctx):
    """Held-out rank selection on the circuit tree's arbors, for comparison with the config.

    Paper: App. C.5 (Selecting the Rank Bounds), the consistency check that re-derives the
    selection on the final tree's own arbors; Fig. 6g.
    """
    exp, tree = ctx.exp, ctx["tree"]
    inputs = layer_inputs(ctx["acts"])
    labels = labels_task(ctx)
    k_cap, last_extra = exp.analysis["k_cap"], exp.analysis["last_extra"]

    def compute():
        per_layer = nodes_per_layer(tree, max_nodes=2)
        arbors = {}
        for li, nodes in per_layer.items():
            arbors[li] = [node_pos_arbor(node, inputs[li]) for node in nodes]
        return select_ranks(
            arbors, labels, k_cap=k_cap, n_classes=exp.n_classes, last_extra=last_extra
        )

    hp_sel = cached_result(
        f"{exp.tag}_hpsel",
        compute,
        params=dict(tree=ctx["tree_key"], kcap=k_cap, last_extra=last_extra),
        force="rank_check" in ctx.force,
    )
    ctx["hp_sel"] = hp_sel
    print("  held-out K* per layer:", hp_sel["profile"]["k_from_criterion"])
    print(f"  assembled profile k_max={hp_sel['profile']['k_max']}", end=" ")
    print(f"n_branches={hp_sel['profile']['n_branches']} | config k_max={exp.trace.get('k_max')}")


def stage_validation(ctx):
    """The validation suite: results JSON and the validation bundle.

    Paper: App. C.7 (stability, round trip, rank sensitivity, weight-term control), Fig. 6.
    """
    exp = ctx.exp
    stab_seeds = exp.analysis.get("stab_seeds", 5)
    val = cached_result(
        f"{exp.tag}_validation",
        lambda: run_validation(
            exp.name,
            ctx["tree"],
            ctx["tree_fp"],
            layer_inputs(ctx["acts"]),
            labels_task(ctx),
            labels_fine(ctx),
            stab_seeds=stab_seeds,
        ),
        params=dict(tree=ctx["tree_key"], exp=exp.name, fp="top2", stab_seeds=stab_seeds),
        force="validation" in ctx.force,
    )
    ctx["val"] = val
    validation_dir().mkdir(parents=True, exist_ok=True)
    path = validation_dir() / f"nb09_{exp.name}.json"
    with open(path, "w") as f:
        json.dump(val, f, indent=1)
    bundle = validation_bundle(exp.name, val, source=f"logs/results/{path.name}")
    ctx.written.append(bundle)
    print(f"  validation written: {path.name}, bundle {bundle}")


def stage_pruning(ctx):
    """Causal pruning of each class circuit: results JSON and the pruning bundle.

    Paper: App. C.7 (Causal pruning) and its tests in App. C.8; Fig. 2e, 4f, 5c, 13d.
    """
    exp = ctx.exp
    if exp.pruning is None:
        print("  pruning skipped:", exp.skip_pruning or exp.name)
        ctx["prune"] = None
        return
    # 1. one replicate per seed: a model, its circuit tree and the traced stimuli's labels
    cfg = exp.pruning
    seeds = cfg.get("seeds", (0,))
    replicates = [_replicate(ctx, seed) for seed in seeds]

    # 2. the evaluation set and how labels and predictions are read on it
    loader = cfg["eval_loader"](ctx) if "eval_loader" in cfg else ctx["data"].eval_loader
    label_transform = cfg.get("label_transform", exp.label_transform)
    targets = list(range(exp.n_classes))
    fractions = cfg["fractions"]

    # 3. the sweep (cached)
    prune = cached_result(
        f"{exp.tag}_pruning",
        lambda: run_pruning(
            replicates,
            loader,
            targets,
            fractions=fractions,
            label_transform=label_transform,
            pred_transform=cfg.get("pred_transform"),
            device=ctx.device,
            n_random_repeats=cfg.get("n_random", 5),
            frac_stat=FRAC_STAT,
            verbose=1,
        ),
        params=dict(
            tree=ctx["tree_key"],
            exp=exp.name,
            fractions=list(fractions),
            seeds=list(seeds),
            n_random=cfg.get("n_random", 5),
            n_eval=len(loader.dataset),
        ),
        force="pruning" in ctx.force,
    )
    ctx["prune"] = prune

    # 4. results JSON and bundle
    results = pruning_results_dict(exp.name, prune, fractions=fractions, frac_stat=FRAC_STAT)
    pruning_dir().mkdir(parents=True, exist_ok=True)
    path = pruning_dir() / f"{BUNDLE_NAMES[exp.name]['pruning']}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    bundle = pruning_bundle(exp.name, results)  # None below the observation floor (smoke runs)
    if bundle is not None:
        ctx.written.append(bundle)
    print(f"  pruning written: {path.name}, bundle {bundle or 'not written'}")


def _replicate(ctx, seed):
    """One pruning replicate: the model of a seed, its circuit tree and the traced labels."""
    run = ctx
    if seed != ctx.seed:
        run = Context(exp=ctx.exp, seed=seed, device=ctx.device, force=ctx.force)
    return {
        "seed": seed,
        "model": run["model"],
        "tree": run["tree"],
        "layer_names": [rec.module for rec in run["acts"].layers],
        "targets": labels_task(run),
    }


def stage_separability(ctx):
    """Class separability of the fingerprint against the activation baselines.

    Paper: App. C.7 (Separability), App. D; Fig. 6d, Fig. 11.
    """
    exp = ctx.exp
    sep = cached_result(
        f"{exp.tag}_separability",
        lambda: separability_evaluate(ctx["tree_fp"], labels_fine(ctx), layer_inputs(ctx["acts"])),
        params=dict(tree=ctx["tree_key"], tag="fp", fp="top2"),
        force="separability" in ctx.force,
    )
    ctx["sep"] = sep
    native = sep["native"]
    print(f"  native silhouette: fp_full={native['fp_full']['sil']:.3f}", end=" ")
    print(f"act_penult={native['act_penult']['sil']:.3f} act_full={native['act_full']['sil']:.3f}")


# ── the stage table ───────────────────────────────────────────────────────────


@dataclass
class Stage:
    """A stage function and the artifacts it adds to the context."""

    run: Callable
    makes: tuple = ()


STAGES = {
    "model": Stage(stage_model, ("model", "data")),
    "collect": Stage(stage_collect, ("acts",)),
    "trace": Stage(stage_trace, ("tree", "tree_fp", "tree_key")),
    "export_circuits": Stage(stage_export_circuits),
    "fingerprints": Stage(stage_fingerprints, ("projections",)),
    "export_fingerprints": Stage(stage_export_fingerprints),
    "rank_check": Stage(stage_rank_check, ("hp_sel",)),
    "validation": Stage(stage_validation, ("val",)),
    "pruning": Stage(stage_pruning, ("prune",)),
    "separability": Stage(stage_separability, ("sep",)),
}


def make(ctx, artifact):
    """Run the stage that makes an artifact; fail naming both when it cannot be made."""
    for name, stage in STAGES.items():
        if artifact in stage.makes:
            try:
                run_stage(ctx, name)
            except Exception as err:
                raise RuntimeError(
                    f"cannot make {artifact!r}: stage {name!r} failed ({err})"
                ) from err
            return
    raise KeyError(f"no stage makes {artifact!r}")


def run_stage(ctx, name):
    """Run one stage of the table."""
    print(f"── {ctx.exp.name}: {name}")
    STAGES[name].run(ctx)
