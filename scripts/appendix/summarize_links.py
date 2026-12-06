"""Link test results aggregated over the links of a layer pair, as markdown table rows.

Paper: App. C.9 (Links Between Layers), Table 3. The rows here use the scripts' measure names;
Table 3 takes
  "M1 held-out AUC, BFT vs perm"            <- 'M2 AUC, dominant vs rest' (BFT child, perm null)
  "M2 own drop, BFT vs perm vs random"      <- 'M4 prune ..., dominant set: own drop' at the first
                                               count (1% of the child layer; 0.5% on the CNN)
  "M2 specificity, BFT vs perm"             <- 'M4 ..., dominant set: specificity' (same count)
The other rows (M1 cosines, M3, uniform fits, pi-weighted drops) are not in the paper.

Usage: python summarize_links.py [--out DIR]

Prints one table per results file that exists (link_mlp{1,0}.json, link_mlp_digit{1,0}.json from
link_mlp.py, link_cnn.json from link_cnn.py). Values are mean [min, max] over the links of the
layer pair; 'k/n' counts links.
"""

import argparse

import numpy as np

from common import read_results, results_dir, use_output_dir

# links whose dominant (argmax-pi) set has fewer stimuli are left out of the set-based rows
# (App. C.9: both reported measures use the links with at least 20 dominant stimuli)
MIN_N = 20
# (results file, table title, layout of the file)
TABLES = [
    ("link_mlp1", "8×4×2 MLP, L3 → L2", "mlp"),
    ("link_mlp0", "8×4×2 MLP, L2 → L1", "mlp"),
    ("link_mlp_digit1", "40×20×10 MLP, L3 → L2", "mlp"),
    ("link_mlp_digit0", "40×20×10 MLP, L2 → L1", "mlp"),
    ("link_cnn", "CIFAR-10 CNN, classifier → conv4", "cnn"),
]


def f(x):
    """'mean [min, max]' of the values that are not NaN ('n/a' when none is), with their count
    when some are missing."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if not ok.any():
        return "n/a"
    s = f"{x[ok].mean():.2f} [{x[ok].min():.2f}, {x[ok].max():.2f}]"
    return s if ok.all() else s + f" (n={ok.sum()})"


def own_minus_other(row, i):
    """Entry i of a row minus the mean of its other entries (NaN entries ignored)."""
    row = np.asarray(row, float)
    return row[i] - np.nanmean(np.delete(row, i))


def masked(x, valid):
    """x as floats with NaN where valid is False."""
    return np.where(valid, np.asarray(x, float), np.nan)


def m4_block(D, n, valid):
    """Per pruned count, the M4 drops of the n links summarized per link.

    Paper: App. C.9, M2: own drop (diagonal) and specificity (own drop minus the mean drop of the
    other valid parent factors), for the traced children and their perm refits.

    Parameters
    ----------
    D : {'actual', 'perm', 'uniform', 'random'}, each keyed by the pruned count; 'actual' holds
        (n, n) drops (rows: pruned child, columns: parent factor), 'perm' per child (n_perm, n),
        'uniform' (n,), 'random' (n,) or {'mean': (n,), ...}
    n : int, number of links
    valid : (n,) bool, the links that enter (the others are NaN)

    Returns
    -------
    {count: dict} with the own-parent drop and the specificity (own minus other parents) of
    the traced children and the controls, and in how many rows the own parent drops most
    """
    out = {}
    for count in D["actual"]:
        A = np.asarray(D["actual"][count], float)
        A[:, ~valid] = np.nan
        P = [np.asarray(x, float) for x in D["perm"][count]]
        U = masked(D["uniform"][count], valid)
        random = D["random"][count]
        if isinstance(random, dict):
            random = random["mean"]
        rows = [i for i in range(n) if valid[i]]
        spec_perm = []
        for i in range(n):
            if valid[i]:
                refits = [own_minus_other(np.where(valid, r, np.nan), i) for r in P[i]]
                spec_perm.append(np.nanmean(refits))
            else:
                spec_perm.append(np.nan)
        out[int(count)] = {
            "own": masked(np.diag(A), valid),
            "own perm": masked([np.nanmean(P[i][:, i]) for i in range(n)], valid),
            "own uniform": U,
            "own random": masked(random, valid),
            "spec": [own_minus_other(A[i], i) for i in range(n)],
            "spec perm": spec_perm,
            "spec uniform": [own_minus_other(U, i) for i in range(n)],
            "row max": sum(int(np.nanargmax(A[i]) == i) for i in rows),
            "n_rows": len(rows),
        }
    return out


def unify(m1, m2, m3, D_hard, D_soft, n_w, n_routed):
    """The table's per-link values from the measures of one layer pair, and the link count.

    M2 rows count links with at least MIN_N held-out dominant stimuli, M4 rows links with at least
    MIN_N dominant stimuli in the whole population (App. C.9).

    Parameters
    ----------
    m1 : dict, M1 with 'own', 'own_perm', 'own_uniform' added (per link)
    m2, m3 : the stored M2 and M3
    D_hard, D_soft : the M4 drops on the dominant sets and pi-weighted, as m4_block reads them
    n_w : int, number of weights of the child layer
    n_routed : per link, the size of its dominant set

    Returns
    -------
    (dict of per-link value lists and the two M4 blocks, n)
    """
    own = np.asarray(m2["mean_fit_basis_x_routed_set"], float)
    n = len(own)
    v2 = np.array([c["n_pos"] >= MIN_N for c in m2["per_child"]])
    v4 = np.asarray(n_routed) >= MIN_N
    own[:, ~v2] = np.nan
    sib = [c["auc_vs_sibling_routed"] for c in m2["per_child"]]
    if any(x is not None for x in sib):
        auc_sib = masked([np.nan if x is None else x for x in sib], v2)
    else:
        auc_sib = []
    out = {
        "M1 own cos": m1["own"],
        "M1 own cos perm": m1["own_perm"],
        "M1 own cos uniform": m1["own_uniform"],
        "M1 spec": m1["specificity"],
        "M1 spec perm": [s["mean"] for s in m1["specificity_perm"]],
        "M1 spec perm max": [s["max"] for s in m1["specificity_perm"]],
        "M1 spec uniform": m1["specificity_uniform"],
        "M2 auc": masked([c["auc"] for c in m2["per_child"]], v2),
        "M2 auc perm": masked([c["auc_perm"]["mean"] for c in m2["per_child"]], v2),
        "M2 auc uniform": masked([c["auc_uniform"] for c in m2["per_child"]], v2),
        "M2 auc sib": auc_sib,
        "M2 fit own": np.diag(own),
        "M2 fit other": [np.nanmean(np.delete(own[i], i)) for i in range(n)],
        "M2 fit uniform": masked(m2["uniform_basis_x_routed_set"], v2),
        "M3 uniform": [c["uniform"] for c in m3],
        "M3 perm": [c["perm"]["mean"] for c in m3],
        "M3 seed": [np.mean(c["seed_refit"]) for c in m3 if c["seed_refit"]],
        "M4": m4_block(D_hard, n, v4),
        "M4w": m4_block(D_soft, n, np.ones(n, bool)),
        "n_w": n_w,
        "n_valid_m2": int(v2.sum()),
        "n_valid_m4": int(v4.sum()),
    }
    return out, n


def rows_mlp(R):
    """unify() for one layer pair of link_mlp.py (positive importance, as in Table 3)."""
    m1, m4 = R["M1"], R["M4"]["pos"]
    m1 = dict(
        m1,
        own=np.diag(np.asarray(m1["matrix_parent_x_child"])),
        own_perm=[s["mean"] for s in m1["perm_null"]],
        own_uniform=m1["uniform"],
    )
    return unify(m1, R["M2"], R["M3"], m4, m4["pi_weighted"], m4["n_weights"], m4["n_routed"])


def rows_cnn(R):
    """unify() for the results of link_cnn.py, whose M4 is keyed by count first."""
    m1 = dict(R["M1"], own=R["M1"]["diag"], own_perm=[s["mean"] for s in R["M1"]["own_perm"]])

    def by_kind(M):
        counts = [str(c) for c in M["counts"]]
        return {
            "actual": {c: M[c]["actual"] for c in counts},
            "perm": {c: M[c]["perm"] for c in counts},
            "uniform": {c: M[c]["uniform"] for c in counts},
            "random": {c: M[c]["random_mean"] for c in counts},
        }

    n_routed = [m["n_routed"] for m in R["M0"]]
    D_hard, D_soft = by_kind(R["M4"]), by_kind(R["M4_pi_weighted"])
    return unify(m1, R["M2"], R["M3"], D_hard, D_soft, R["M4"]["n_weights"], n_routed)


def table(title, o, n, n_m4=2):
    """Print the markdown table of one layer pair: o and n from unify(), the first n_m4 counts."""
    print(
        f"\n**{title}** ({n} links; mean [min, max] over links; set-based rows use links with"
        f" >= {MIN_N} dominant stimuli: M2 {o['n_valid_m2']}/{n}, M4 {o['n_valid_m4']}/{n})\n"
    )
    print("| measure | BFT child | perm null | uniform |")
    print("|---|---|---|---|")
    beat = sum(a > b for a, b in zip(o["M1 spec"], o["M1 spec perm max"]))
    print(
        f"| M1 cos(read, drive), own parent | {f(o['M1 own cos'])} | {f(o['M1 own cos perm'])}"
        f" | {f(o['M1 own cos uniform'])} |"
    )
    print(
        f"| M1 specificity (links above every perm refit: {beat}/{n}) | {f(o['M1 spec'])}"
        f" | {f(o['M1 spec perm'])} | {f(o['M1 spec uniform'])} |"
    )
    print(
        f"| M2 AUC, dominant vs rest | {f(o['M2 auc'])} | {f(o['M2 auc perm'])}"
        f" | {f(o['M2 auc uniform'])} |"
    )
    if len(o["M2 auc sib"]) and not np.allclose(o["M2 auc sib"], o["M2 auc"], equal_nan=True):
        print(f"| M2 AUC, own vs sibling dominant sets | {f(o['M2 auc sib'])} | — | — |")
    if np.all(np.isnan(o["M2 fit uniform"])):
        better = "pending"
    else:
        better = sum(a > b for a, b in zip(o["M2 fit own"], o["M2 fit uniform"]))
        better = f"own > uniform: {better}/{o['n_valid_m2']}"
    print(
        "| M2 held-out fit R² on own dominant set (other children's sets)"
        f" | {f(o['M2 fit own'])} ({f(o['M2 fit other'])}) | —"
        f" | {f(o['M2 fit uniform'])} ({better}) |"
    )
    seed = f" (seed ceiling {f(o['M3 seed'])})" if len(o["M3 seed"]) else ""
    print(
        f"| M3 matched cos of child factors vs control{seed} | — | {f(o['M3 perm'])}"
        f" | {f(o['M3 uniform'])} |"
    )
    for key, label in (("M4", "dominant set"), ("M4w", "π-weighted")):
        for count in list(o[key])[:n_m4]:
            m = o[key][count]
            pct = 100 * count / o["n_w"]
            print(
                f"| M4 prune {count}/{o['n_w']} ({pct:.1f}%), {label}: own drop"
                f" (random {f(m['own random'])}) | {f(m['own'])} | {f(m['own perm'])}"
                f" | {f(m['own uniform'])} |"
            )
            above = sum(x > y for x, y in zip(m["spec"], m["spec perm"]) if not np.isnan(x))
            print(
                f"| M4 {pct:.1f}%, {label}: specificity (own largest in row:"
                f" {m['row max']}/{m['n_rows']}; above perm mean: {above}/{m['n_rows']})"
                f" | {f(m['spec'])} | {f(m['spec perm'])} | {f(m['spec uniform'])} |"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Markdown tables of the link test results.")
    parser.add_argument("--out", help="read the results under this folder (check runs)")
    args = parser.parse_args(argv)
    use_output_dir(args.out)
    for name, title, kind in TABLES:
        if not (results_dir() / f"{name}.json").exists():
            continue
        R = read_results(name)
        if kind == "mlp":
            (R,) = R.values()
            table(title, *rows_mlp(R))
        else:
            table(title, *rows_cnn(R))


if __name__ == "__main__":
    main()
