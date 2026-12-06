"""Per-digit accuracy-drop tables of the MLP sub-circuit pruning (subcircuit_prune_mlp.json).

Paper: App. C.10 (Sub-Circuit Pruning, "MLP"): the numbers quoted there are the test split, layer
set L0 (the paper's L1, the input layer), at 5%. Layer names are 0-based (see
subcircuit_prune_mlp.py).

Usage: summarize_subcircuit.py [split] [layers] [--out DIR]
       split: test (default) or train; layers: L0 (default), L1 or L0+L1
"""

import argparse

from common import read_results, use_output_dir

DIGITS = (0, 1, 3, 4)
SHOWN_FRACTIONS = ("0.05", "0.1", "0.2")


def print_tables(results, split, layers):
    """One block per shown fraction: the accuracy drop on every digit, per pair and ranking."""
    base = results["baseline"]
    for f in SHOWN_FRACTIONS:
        print(
            f"\n##### {split}  layers {layers}  prune {float(f):.0%} per layer"
            " -- accuracy drop on digit"
        )
        for key, runs in results["runs"].items():
            tgt_sib, lname = key.split("|")
            if lname != layers:
                continue
            print(f"  destroy {tgt_sib}")
            for name, run in runs.items():
                if name.endswith("_sd") or split not in run:
                    continue
                acc = run[split][f]
                drops = "  ".join(f"{d}:{base[split][str(d)] - acc[str(d)]:+.2f}" for d in DIGITS)
                print(f"    {name:18s}" + drops)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("split", nargs="?", default="test", choices=("test", "train"))
    parser.add_argument("layers", nargs="?", default="L0", choices=("L0", "L1", "L0+L1"))
    parser.add_argument("--out", help="read the results of a check run under this folder")
    args = parser.parse_args(argv)
    use_output_dir(args.out)
    print_tables(read_results("subcircuit_prune_mlp"), args.split, args.layers)


if __name__ == "__main__":
    main()
