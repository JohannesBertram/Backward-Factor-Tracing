#!/usr/bin/env python3
"""Run the stages of an experiment.

python scripts/run_experiment.py mlp_even_odd
python scripts/run_experiment.py all --stages validation,pruning
python scripts/run_experiment.py cnn_cifar --from fingerprints --no-figures
"""

import argparse

from src.pipeline.run import EXPERIMENT_NAMES, ORDER, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment", help=f"one of {', '.join(EXPERIMENT_NAMES)}, or all")
    parser.add_argument("--stages", help=f"comma-separated, from: {', '.join(ORDER)}")
    parser.add_argument("--from", dest="start", help="run this stage and every later one")
    parser.add_argument("--seed", type=int, default=0, help="model seed that is traced")
    parser.add_argument("--no-cache", action="store_true", help="read and write no cache")
    parser.add_argument("--out", help="write bundles and results under this folder, not the repo")
    parser.add_argument("--force", default="", help="comma-separated stages to recompute")
    parser.add_argument("--no-figures", action="store_true", help="skip the figures stage")
    args = parser.parse_args(argv)

    names = EXPERIMENT_NAMES if args.experiment == "all" else (args.experiment,)
    for name in names:
        run(
            name,
            stages=args.stages.split(",") if args.stages else None,
            start=args.start,
            seed=args.seed,
            no_cache=args.no_cache,
            out=args.out,
            force=[s for s in args.force.split(",") if s],
            figures=not args.no_figures,
        )


if __name__ == "__main__":
    main()
