"""Running the stages of an experiment in order.

Nothing heavy is imported here: the stages that need a model import torch when they run, so
the stages that only read bundles (stats, figures) run on a checkout without models or data.
"""

import os


EXPERIMENT_NAMES = ("mlp_even_odd", "mlp_digit", "cnn_cifar", "vit_mnist", "imagenet_cnn")

# stages that need the model, in the order they run
MODEL_STAGES = (
    "model",
    "collect",
    "trace",
    "export_circuits",
    "fingerprints",
    "export_fingerprints",
    "rank_check",
    "validation",
    "pruning",
    "separability",
)
# stages that read bundles only
BUNDLE_STAGES = ("stats", "figures")
ORDER = MODEL_STAGES + BUNDLE_STAGES


def select_stages(stages=None, start=None, figures=True):
    """The stages of a run, in running order.

    Parameters
    ----------
    stages : list of str or None, run only these
    start : str or None, run this stage and every later one
    figures : bool, False drops the figures stage

    Returns
    -------
    list of str; without stages and start, every stage.
    """
    for name in list(stages or []) + ([start] if start else []):
        if name not in ORDER:
            raise ValueError(f"unknown stage {name!r}; stages are {', '.join(ORDER)}")
    selected = list(ORDER)
    if stages:
        selected = [name for name in ORDER if name in stages]
    elif start:
        selected = list(ORDER[ORDER.index(start) :])
    if not figures:
        selected = [name for name in selected if name != "figures"]
    return selected


def run(
    name,
    *,
    stages=None,
    start=None,
    seed=0,
    no_cache=False,
    out=None,
    force=(),
    figures=True,
):
    """Run the selected stages of one experiment.

    Parameters
    ----------
    name : str, an experiment name
    stages, start, figures : see select_stages
    seed : int, the model seed that is traced
    no_cache : bool, read and write no cache
    out : path or None, write bundles and results JSONs under this folder instead of the repo
        (for check runs that must not replace the committed bundles). Whenever results go to
        an output folder (out, or $BFT_OUTPUT_DIR set before the call), the figures stage is
        skipped, since it would redraw the repo's figures from the bundles of that folder
    force : iterable of str, stages whose cache is recomputed and overwritten

    Returns
    -------
    list of str, the names of the bundles written.
    """
    # 1. validate the call before anything runs
    if name not in EXPERIMENT_NAMES:
        raise ValueError(
            f"unknown experiment {name!r}; experiments are {', '.join(EXPERIMENT_NAMES)}"
        )
    selected = select_stages(stages, start, figures)
    for stage in force:
        if stage not in ORDER:
            raise ValueError(f"unknown stage {stage!r} in force")
    if no_cache:
        os.environ["BFT_NOCACHE"] = "1"
    if out:
        os.environ["BFT_OUTPUT_DIR"] = str(out)
    if os.environ.get("BFT_OUTPUT_DIR") and "figures" in selected:
        # render.py would redraw the repo's figures from the bundles of the output folder
        print("  results go to an output folder: the figures stage is skipped")
        selected.remove("figures")
    written = []

    # 2. the stages that need the model
    model_stages = [s for s in selected if s in MODEL_STAGES]
    if model_stages:
        written += _run_model_stages(name, model_stages, seed, set(force))

    # 3. the stages that read bundles only
    if "stats" in selected:
        from .bundle_stages import stage_stats

        written += stage_stats(name)
    if "figures" in selected:
        from .bundle_stages import stage_figures

        stage_figures(written)
    return written


def _run_model_stages(name, stages, seed, force):
    """Run the model stages of an experiment; returns the bundle names written."""
    import torch

    from . import setups  # noqa: F401  (registers the definitions)
    from .experiment import EXPERIMENTS, Context
    from .stages import run_stage

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Context(exp=EXPERIMENTS[name], seed=seed, device=device, force=force)
    print(f"experiment {name} | seed {seed} | device {device} | stages: {', '.join(stages)}")
    for stage in stages:
        run_stage(ctx, stage)
    return ctx.written
