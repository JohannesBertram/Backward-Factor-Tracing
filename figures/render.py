"""Draw the registered figures from their bundles.

    PYTHONPATH=. python figures/render.py                  # every figure whose bundles exist
    PYTHONPATH=. python figures/render.py fig2_mlp_circuits figP_validation
    PYTHONPATH=. python figures/render.py --reads nb01_circuits,nb01_fingerprints
    PYTHONPATH=. python figures/render.py --list

Every figure function is registered with figures.style.figure(name, reads=[bundles], mode=...);
importing the figure scripts below fills the registry. A figure with a declared bundle missing
is skipped with a message. The experiment runner calls this with --reads <bundles it rewrote>.
"""

from __future__ import annotations

import argparse
import importlib
import sys

from figures import style
from src import figdata

SCRIPTS = (
    "paper_mlp",
    "paper_fingerprints",
    "paper_cnn",
    "paper_imagenet",
    "paper_vit",
    "paper_validation",
    "paper_appendix",
)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw registered figures from their bundles.")
    ap.add_argument("names", nargs="*", help="figure names (default: all)")
    ap.add_argument("--reads", help="comma-separated bundles: draw the figures that read one")
    ap.add_argument("--list", action="store_true", help="list figures, bundles and status")
    args = ap.parse_args(argv)

    for script in SCRIPTS:
        importlib.import_module(f"figures.{script}")
    figures = style.FIGURES
    have = set(figdata.available())

    if args.list:
        for name, fig in figures.items():
            missing = [b for b in fig.reads if b not in have]
            status = "ok     " if not missing else "MISSING"
            print(f"{status} {name:36s} {fig.mode:9s} {', '.join(fig.reads)}")
        return

    names = args.names or list(figures)
    unknown = [n for n in names if n not in figures]
    if unknown:
        sys.exit(f"unknown figure(s): {', '.join(unknown)}\navailable: {', '.join(figures)}")
    if args.reads:
        wanted = set(args.reads.split(","))
        names = [n for n in names if wanted & set(figures[n].reads)]

    done, skipped = [], []
    for name in names:
        missing = [b for b in figures[name].reads if b not in have]
        if missing:
            skipped.append((name, f"bundle(s) {', '.join(missing)} not in figures/figdata/"))
            continue
        style.draw(name)
        done.append(name)

    print(f"\nrendered {len(done)}/{len(names)} figures")
    for name, why in skipped:
        print(f"  skipped {name}: {why}")
    for name, bundles in style.UNDECLARED.items():
        print(f"  {name} loads undeclared bundles: {sorted(bundles)}")


if __name__ == "__main__":
    main()
