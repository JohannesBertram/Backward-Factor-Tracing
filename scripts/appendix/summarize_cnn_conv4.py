"""Print the accuracy drops of the conv4 sub-circuit pruning (cnn_subcircuit_prune.py conv4).

Reads logs/results/appendix/cnn_conv4_prune_*.json. Drops are in percentage points against the
unpruned model, per group. For a mirror pair (a, b) the a-orientation is a + flip(b) and the
b-orientation is b + flip(a): the same pixel sets, so a sub-circuit that codes orientation hurts
its own orientation whatever the image content.

Paper: App. C.10 (Sub-Circuit Pruning, "CNN"), the numbers quoted there and in Fig. 8b: an
orientation's drop is the mean of the original and the mirrored group (a-ori, b-ori), and the
text quotes the groups separately as original / mirrored.
Usage: summarize_cnn_conv4.py [fraction ...] [--out DIR]
"""

import argparse
import json

from common import results_dir, use_output_dir

METHODS = ("own", "sibling", "contrast", "class", "random")


def print_table(path, fractions):
    """The drops of one results file, one row per pruned fraction and ranking."""
    with open(path) as f:
        r = json.load(f)
    base = r["baseline"]
    print(
        f"\n{path.name}: class {r['class']}, f{r['a']} vs f{r['b']}, "
        f"conn cos {r['conn_cos_ab']:.2f}"
    )
    print(
        f"  {'':16s}{'a':>6s}{'b':>6s}{'flip_a':>8s}{'flip_b':>8s}"
        f"{'a-ori':>7s}{'b-ori':>7s}{'other':>7s}"
    )
    for fraction in fractions:
        for method in METHODS:
            acc = r["runs"][method][str(fraction)]
            d = {g: 100 * (base[g] - v) for g, v in acc.items()}
            a_orientation = (d["a"] + d["flip_b"]) / 2
            b_orientation = (d["b"] + d["flip_a"]) / 2
            print(
                f"  {fraction:5.1%} {method:9s} {d['a']:6.0f}{d['b']:6.0f}{d['flip_a']:8.0f}"
                f"{d['flip_b']:8.0f}{a_orientation:7.0f}{b_orientation:7.0f}"
                f"{d['other_classes']:7.1f}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("fractions", nargs="*", type=float, default=[0.01, 0.02, 0.05])
    parser.add_argument("--out", help="read the results under this folder instead of the repo")
    args = parser.parse_args(argv)
    use_output_dir(args.out)
    for path in sorted(results_dir().glob("cnn_conv4_prune_*.json")):
        print_table(path, args.fractions)


if __name__ == "__main__":
    main()
