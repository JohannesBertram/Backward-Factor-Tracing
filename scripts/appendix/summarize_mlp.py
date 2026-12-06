"""Compact specificity summary of the MLP link test's pruning measure (M4, even/odd MLP).

Usage: python summarize_mlp.py [--out DIR]

Reads link_mlp1.json and link_mlp0.json (link_mlp.py) and prints, per pruned count, the drop of
every child's own parent factor and its specificity (own drop minus the mean drop of the other
parent factors) for the traced children, their permuted-pi refits, the uniform fit and random
weights.

Paper: App. C.9 (Links Between Layers), the causal measure the paper calls M2 (M4 in the
scripts); the per-link values behind Table 3 and Fig. 7a. Unlike summarize_links.py, which makes
Table 3, this summary does not leave out links with fewer than 20 dominant stimuli.
"""

import argparse

import numpy as np

from common import read_results, use_output_dir

RESULTS = ("link_mlp1", "link_mlp0")


def spec(row, i):
    """Own-parent drop minus the mean drop of the other parent factors."""
    row = np.asarray(row)
    return row[i] - np.delete(row, i).mean()


def print_layer(name, R):
    """Print the M4 summary (positive importance, dominant-set drops) of one child layer."""
    print(f"== {name}  {R['links']}")
    m4 = R["M4"]["pos"]
    for n in m4["counts"]:
        A = np.asarray(m4["actual"][str(n)])
        perm = m4["perm"][str(n)]
        n_links = len(A)
        own = np.diag(A)
        s_act = [spec(A[i], i) for i in range(n_links)]
        s_perm = [np.mean([spec(r, i) for r in perm[i]]) for i in range(n_links)]
        s_perm_sd = [np.std([spec(r, i) for r in perm[i]]) for i in range(n_links)]
        u = np.asarray(m4["uniform"][str(n)])
        rnd = np.asarray(m4["random"][str(n)]["mean"])
        s_unif = [spec(u, i) for i in range(n_links)]
        own_perm = [np.mean([r[i] for r in perm[i]]) for i in range(n_links)]
        print(
            f"  M4 n={n}/{m4['n_weights']}: own drop {np.round(own, 2)}  "
            f"(perm {np.round(own_perm, 2)}, uniform {np.round(u, 2)}, random {np.round(rnd, 3)})"
        )
        print(
            f"      specificity own-other: actual {np.round(s_act, 2)}  perm {np.round(s_perm, 2)}"
            f" ±{np.round(s_perm_sd, 2)}  uniform {np.round(s_unif, 2)}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summary of the MLP link test's M4.")
    parser.add_argument("--out", help="read the results under this folder (check runs)")
    args = parser.parse_args(argv)
    use_output_dir(args.out)
    for results_name in RESULTS:
        for name, R in read_results(results_name).items():
            print_layer(name, R)


if __name__ == "__main__":
    main()
