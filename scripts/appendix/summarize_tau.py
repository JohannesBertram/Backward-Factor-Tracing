"""Tables of the tau sensitivity check (tau_sensitivity_<model>.json).

Paper: App. C.12 (Sensitivity to the Gate tau): the numbers quoted there (target drops,
best-match cosines against the NMF-seed reference, purity, silhouette) and, via prune_drops(),
Fig. 9b. Fig. 9c uses the "fingerprint silhouette (task labels)" row; layers are 0-based here
(L0 is the paper's L1).

Pruning drops are absolute accuracy drops, averaged over the fraction grid and then over target
classes and seeds (summarize_prune_baselines.py reports drops relative to the baseline). The
NMF-seed stability per layer is read from the paper's validation run
(logs/results/nb09_<model>.json) as the noise reference for factor agreement.

Usage: summarize_tau.py [model ...] [--out DIR]   (default: every model with a results file)
"""

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PREFIX = "tau_sensitivity_"


def load(name):
    """The stored tau sweep of a model."""
    # imported here so that prune_drops stays importable without torch (the bundle builder
    # uses it)
    from common import read_results

    return read_results(PREFIX + name)


def layer_mean(rows, key):
    """{layer: mean of key over the nodes of that layer} for one tree's agreement rows."""
    out = {}
    for r in rows:
        out.setdefault(r["layer"], []).append(r[key])
    return {layer: float(np.mean(v)) for layer, v in out.items()}


def prune_drops(run, res):
    """Mean target and bystander accuracy drop of one seed's pruning at one tau.

    Paper: App. C.12, "absolute accuracy drops averaged over a log-spaced grid of pruning
    fractions" (Fig. 9b).

    Parameters
    ----------
    run : dict, one seed of the results JSON (reads baseline, the per-class accuracy)
    res : dict, that seed's measures at one tau (reads prune, one curve per target class)

    Returns
    -------
    (target, bystander): the drop of the target class and the mean drop of the other classes,
    each averaged over the fraction grid and then over target classes
    """
    base = run["baseline"]
    fr = [str(f) for f in sorted(float(f) for f in res["prune"][0]["curve"])]
    tgt, bys = [], []
    for o in res["prune"]:
        d = str(o["target_class"])
        drop = {c: base[c] - np.mean([o["curve"][f][c] for f in fr]) for c in base}
        tgt.append(drop[d])
        bys.append(np.mean([v for c, v in drop.items() if c != d]))
    return np.mean(tgt), np.mean(bys)


def nodes_with_paper_rank(res, layer):
    """Fraction of a layer's aligned nodes whose K* equals that of the paper-tau tree."""
    return np.mean([a["k"] == a["k_ref"] for a in res["agreement"] if a["layer"] == layer])


def table(name):
    """Print the tau table of one model: one row per measure, one column per tau."""
    R = load(name)
    taus, paper = [str(t) for t in R["taus"]], R["paper_tau"]
    with open(REPO / "logs" / "results" / f"nb09_{name}.json") as f:
        stab = json.load(f)["stability"]["per_layer"]
    runs = R["runs"]
    layers = sorted({int(k) for r in runs for k in r["per_tau"][taus[0]]["purity"]}, reverse=True)
    inner = layers[1:]

    print(
        f"\n### {name}  (paper tau = {paper}; {len(runs)} seed(s); layers output-first: "
        + ", ".join(f"L{layer}" for layer in layers)
        + ")\n"
    )
    columns = [f"τ = {t}" + (" (paper)" if float(t) == paper else "") for t in taus]
    print("| measure | " + " | ".join(columns) + " |")
    print("|" + "---|" * (len(taus) + 1))

    def row(label, f, fmt="{:.2f}"):
        vals = []
        for t in taus:
            v = [f(r, r["per_tau"][t]) for r in runs]
            v = [x for x in v if x is not None and not np.isnan(x)]
            vals.append(fmt.format(np.mean(v)) if v else "—")
        print(f"| {label} | " + " | ".join(vals) + " |")

    row("nodes in tree", lambda r, x: x["n_nodes"], "{:.0f}")
    for layer in inner:
        row(
            f"L{layer} stimuli kept by the gate (mean over nodes)",
            lambda r, x, layer=layer: np.mean(x["kept"][str(layer)]),
        )
    for layer in inner:
        row(
            f"L{layer} best-match cos of each paper factor "
            f"(NMF-seed ref {stab[str(layer)]['mean']:.2f})",
            lambda r, x, layer=layer: layer_mean(x["agreement"], "ref_best_cos").get(layer, np.nan),
        )
    for layer in inner:
        row(
            f"L{layer} nodes with the paper K*",
            lambda r, x, layer=layer: nodes_with_paper_rank(x, layer),
        )
    for layer in layers:
        row(
            f"L{layer} λ-weighted class purity",
            lambda r, x, layer=layer: x["purity"][str(layer)],
        )
    if any(x["recon"] for r in runs for x in r["per_tau"].values()):
        for layer in layers:
            row(
                f"L{layer} causal recon R² (median, weighted)",
                lambda r, x, layer=layer: (
                    (x["recon"] or {}).get(str(layer), {}).get("preact_r2_weighted", np.nan)
                ),
            )
    row("fingerprint dim", lambda r, x: x["separability"]["dim"], "{:.0f}")
    row(
        "fingerprint silhouette (fine labels)", lambda r, x: x["separability"]["fine"]["silhouette"]
    )
    row("fingerprint 5-NN acc (fine labels)", lambda r, x: x["separability"]["fine"]["knn_acc"])
    row(
        "fingerprint silhouette (task labels)", lambda r, x: x["separability"]["task"]["silhouette"]
    )
    row("pruning: target drop", lambda r, x: prune_drops(r, x)[0])
    row("pruning: bystander drop", lambda r, x: prune_drops(r, x)[1])
    row("pruning: specificity", lambda r, x: np.subtract(*prune_drops(r, x)))
    rnd = [
        np.mean(
            [
                r["baseline"][c] - np.mean([r["random"][f][c] for f in r["random"]])
                for c in r["baseline"]
            ]
        )
        for r in runs
    ]
    print(
        f"\nRandom pruning (matched count) drops every class by {np.mean(rnd):.2f}. "
        f"Fraction grid: {', '.join(f'{f:g}' for f in R['fractions'])}."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="*", help="default: every model with a results file")
    parser.add_argument("--out", help="read the results of a check run under this folder")
    args = parser.parse_args(argv)
    # imported here so that prune_drops stays importable without torch (the bundle builder
    # uses it)
    from common import results_dir, use_output_dir

    use_output_dir(args.out)
    stored = sorted(results_dir().glob(PREFIX + "*.json"))
    for name in args.models or [path.stem[len(PREFIX) :] for path in stored]:
        table(name)


if __name__ == "__main__":
    main()
